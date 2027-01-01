//! Deterministic simulation & chaos tests for 1-phase uniform config mirroring
//! (`ConfigMirror<D>`, `ConfigPage`, `ArrayMeta`, `force_adopt`, and zero-byte-diff
//! proofs across `ConfigPlacement::{OnDisk, Host}`).
//!
//! Covers:
//! 1. Complete 1-phase uniform consensus & single `parent_hash` failure matrix:
//!    - Clean steady state (zero page writes)
//!    - Torn 1-phase commit (`S` vs `S+1` with `H_S == parent_hash` -> auto roll-forward)
//!    - Uniform equal-`seqno` split-brain (`Disk` vs `Disk` AND `Disk` vs `Host` -> `Diverged`)
//!    - Cross-`seqno` `parent_hash` mismatch (single-step fork -> `LineageDiverged`)
//!    - Active replica lag `>= 2` (both `Disk` AND `Host` OS snapshot rollback -> `LineageDiverged`)
//!    - 1-step `Host` OS snapshot rollback -> auto roll-forward
//!    - Retired (`Failed`) disk lagging by `>= 10` seqnos -> ignored in `read_agree_tagged`
//!    - Degraded boot from `Host(0)` when disk config replicas vanish
//!    - `Host(0)` read `EIO` & corruption tolerated + repaired under `OnDisk`, fatal under `Host`
//!    - `ConfigMirror::force_adopt` resolving both `Diverged` and `LineageDiverged`
//! 2. Exhaustive power-cut crash-point sweeps for `P ∈ {1, 2, 3}` disks + host
//!    (including vanish-`p0` + retire `p0` + `p0` return).
//! 3. Multi-seed randomized 1-phase chaos fuzzer (`ChaCha8Rng`, 64 seeds).
//! 4. Zero-byte-diff proofs for `ConfigPlacement::OnDisk` (including adopted
//!    zero-touch data disk with `meta_part_uuid = None` + Partition 1 slices)
//!    and `ConfigPlacement::Host` (single host replica, zero writes on all disks).
//! 5. Partial-failure edge cases (first disk fail, `InDoubt` flush fail, host
//!    fail, all fail `Aborted`, and mixed transient+fatal priority).

use ferraid_core::blockdev::{AlignedBuf, BlockDev, MaybeFilled};
use ferraid_core::config_store::{
    AssembleReport, ConfigMirror, ConfigStoreError, ConfigUpdateOutcome, FailedReplica, ReplicaId,
    canonical_meta_hash, read_best, read_best_with_slot, write_slot,
};
use ferraid_core::format::config_page::{
    CONFIG_MIN_BYTES, CONFIG_SLOT_BYTES, SlotInspectStatus, inspect_config_device,
};
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Hash128, MemberMeta,
    MemberState, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_sim::testkit::{
    SimMirror, arm_write_trap, clear_write_trap, drive, make_meta_uuid, make_payload_uuid,
    make_pool_guid,
};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;

const CONFIG_BYTES: u64 = CONFIG_MIN_BYTES;
const USABLE_LEN: u64 = 128 * 1024;
const REGION: u64 = 16384;

const _: () = assert!(CONFIG_BYTES == CONFIG_MIN_BYTES);

fn doc_with_placement(
    seed: u64,
    n_data: usize,
    n_parity: usize,
    placement: ConfigPlacement,
    adopt_first_data: bool,
) -> ArrayMeta {
    let mut members = Vec::with_capacity(n_data + n_parity);
    for i in 0..n_data {
        let has_config =
            matches!(placement, ConfigPlacement::OnDisk) && !(adopt_first_data && i == 0);
        members.push(MemberMeta::new_data(
            make_payload_uuid(0xD0, i as u8, seed),
            DataSlot::new(i as u8).expect("valid data slot"),
            MemberState::Ok,
            USABLE_LEN,
            has_config.then(|| make_meta_uuid(0xF0, i as u8, seed)),
        ));
    }
    for j in 0..n_parity {
        let has_config = matches!(placement, ConfigPlacement::OnDisk);
        members.push(MemberMeta::new_parity(
            make_payload_uuid(0xE0, j as u8, seed),
            ParityKind::try_from(j as u8).expect("valid parity kind"),
            MemberState::Ok,
            USABLE_LEN,
            0,
            has_config.then(|| make_meta_uuid(0xF1, j as u8, seed)),
            None,
        ));
    }
    let prefix = match placement {
        ConfigPlacement::OnDisk => "ondisk",
        ConfigPlacement::Host => "host",
    };
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        array_guid: make_pool_guid(0xAA ^ (placement as u8), 0, seed),
        array_name: PoolName::new(format!("{prefix}-{seed}")).expect("valid pool name"),
        region_size: REGION,
        io_align: DEFAULT_IO_ALIGN,
        config_placement: placement,
        members,
    }
}

fn on_disk_doc(seed: u64, n_data: usize, n_parity: usize) -> ArrayMeta {
    doc_with_placement(seed, n_data, n_parity, ConfigPlacement::OnDisk, false)
}

fn adopted_on_disk_doc(seed: u64, n_data: usize, n_parity: usize) -> ArrayMeta {
    doc_with_placement(seed, n_data, n_parity, ConfigPlacement::OnDisk, true)
}

fn host_doc(seed: u64, n_data: usize, n_parity: usize) -> ArrayMeta {
    doc_with_placement(seed, n_data, n_parity, ConfigPlacement::Host, false)
}

fn make_config_devs(seed: u64, count: usize, tag: &str) -> Vec<SimDev> {
    (0..count)
        .map(|j| SimDev::new(CONFIG_BYTES, substream(seed, &format!("{tag}-{j}"))))
        .collect()
}

fn make_host_dev(seed: u64, tag: &str) -> SimDev {
    SimDev::new(CONFIG_BYTES, substream(seed, tag))
}

fn disk_meta_ids(meta: &ArrayMeta) -> Vec<ferraid_core::meta::MetaPartUuid> {
    meta.members
        .iter()
        .filter_map(|m| m.meta_part_uuid)
        .collect()
}

fn disk_only(
    devs: &[SimDev],
    ids: &[ferraid_core::meta::MetaPartUuid],
) -> Vec<(SimDev, ReplicaId)> {
    assert_eq!(devs.len(), ids.len());
    devs.iter()
        .zip(ids.iter())
        .map(|(d, &mu)| (d.clone(), ReplicaId::Disk(mu)))
        .collect()
}

fn host_only(host: &SimDev) -> Vec<(SimDev, ReplicaId)> {
    vec![(host.clone(), ReplicaId::Host(0))]
}

fn disk_and_host(
    disks: &[SimDev],
    ids: &[ferraid_core::meta::MetaPartUuid],
    host: &SimDev,
) -> Vec<(SimDev, ReplicaId)> {
    let mut out = disk_only(disks, ids);
    out.push((host.clone(), ReplicaId::Host(0)));
    out
}

fn assemble_host(
    ex: &mut SimExecutor,
    disks: &[SimDev],
    ids: &[ferraid_core::meta::MetaPartUuid],
    host: &SimDev,
    expect_guid: PoolGuid,
) -> Result<(ConfigMirror<SimDev>, AssembleReport), ConfigStoreError> {
    let replicas = disk_and_host(disks, ids, host);
    drive(ex, async move {
        ConfigMirror::assemble(replicas, Some(&expect_guid)).await
    })
}

fn read_agree_host(
    ex: &mut SimExecutor,
    disks: &[SimDev],
    ids: &[ferraid_core::meta::MetaPartUuid],
    host: &SimDev,
    expect_guid: PoolGuid,
) -> Result<ConfigMirror<SimDev>, ConfigStoreError> {
    let replicas = disk_and_host(disks, ids, host);
    drive(ex, async move {
        ConfigMirror::read_agree(replicas, Some(&expect_guid)).await
    })
}

fn read_agree_disks(
    ex: &mut SimExecutor,
    disks: &[SimDev],
    ids: &[ferraid_core::meta::MetaPartUuid],
    expect_guid: PoolGuid,
) -> Result<ConfigMirror<SimDev>, ConfigStoreError> {
    let replicas = disk_only(disks, ids);
    drive(ex, async move {
        ConfigMirror::read_agree(replicas, Some(&expect_guid)).await
    })
}

// ============================================================================
// 1. 1-Phase Uniform Consensus & Single `parent_hash` Failure Matrix
// ============================================================================

/// Clean steady state — all replicas hold `S`; `read_agree` issues zero writes
/// or flushes, and `assemble` issues zero page writes.
#[test]
fn matrix_clean_steady_state() {
    let _seed = sim_test_seed("matrix_clean_steady_state");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = on_disk_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .expect("format");
    let m_rc = SimMirror::new(mirror);
    let m_ref = m_rc.clone();
    let s2 = drive(&mut ex, async move {
        m_ref
            .update(|m| m.array_name = PoolName::new("steady-v2").expect("valid pool name"))
            .await
    })
    .expect("update");
    assert_eq!(s2, 2);
    drop(m_rc);

    for d in &p_devs {
        arm_write_trap(d);
    }
    arm_write_trap(&host);
    let _ = read_agree_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
        .expect("clean steady read_agree must issue zero writes and zero flushes");
    for d in &p_devs {
        assert_eq!(d.fault_fires().fatal_eio, 0);
        clear_write_trap(d);
    }
    assert_eq!(host.fault_fires().fatal_eio, 0);
    clear_write_trap(&host);

    let disk_snaps: Vec<Vec<u8>> = p_devs.iter().map(SimDev::durable_snapshot).collect();
    let host_snap = host.durable_snapshot();
    for d in &p_devs {
        d.set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    }
    host.set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    let (assembled, report) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
        .expect("clean steady assemble must issue zero writes");
    for (d, snap) in p_devs.iter().zip(&disk_snaps) {
        assert_eq!(d.fault_fires().fatal_eio, 0);
        assert_eq!(&d.durable_snapshot(), snap);
        d.clear_fault_all(OpKind::Write);
    }
    assert_eq!(host.fault_fires().fatal_eio, 0);
    assert_eq!(host.durable_snapshot(), host_snap);
    host.clear_fault_all(OpKind::Write);

    assert_eq!(report.adopted_seqno, 2);
    assert!(report.repropagated.is_empty());
    assert!(!report.torn_adopted);
    assert_eq!(assembled.current().array_name, "steady-v2");
}

/// Torn 1-phase commit: `p0` commits `S+1` while `p1` and `host` stay at `S`
/// (`S.payload_hash == (S+1).parent_hash`) -> assemble adopts `S+1` and rolls
/// `{p1, host}` forward into `1 - live_slot`.
#[test]
fn matrix_torn_single_phase_commit_rolls_forward_peers() {
    let _seed = sim_test_seed("matrix_torn_single_phase_commit_rolls_forward_peers");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = on_disk_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .expect("format");

    p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    host.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    let m_rc = SimMirror::new(mirror);
    let m_ref = m_rc.clone();
    let out = drive(&mut ex, async move {
        m_ref
            .update_reporting_failed(|m| {
                m.array_name = PoolName::new("torn-1p").expect("valid pool name")
            })
            .await
    });
    assert!(matches!(
        out,
        ConfigUpdateOutcome::Committed {
            seqno: 2,
            durable_replicas: 1,
            ref failed,
            ..
        } if failed.len() == 2
    ));
    drop(m_rc);
    p_devs[1].clear_faults();
    host.clear_faults();

    let (assembled, report) =
        assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid).expect("torn roll-forward");
    assert_eq!(report.adopted_seqno, 2);
    assert_eq!(report.repropagated, vec![1, 2]);
    assert!(report.torn_adopted);
    assert_eq!(assembled.current().array_name, "torn-1p");

    for dev in p_devs.iter().chain(std::iter::once(&host)) {
        let best = drive(&mut ex, {
            let d = dev.clone();
            async move { read_best(&d, Some(&array_guid)).await }
        })
        .unwrap()
        .unwrap();
        assert_eq!(best.seqno, 2);
        assert_eq!(best.meta.array_name, "torn-1p");
    }
}

/// Host OS snapshot rollback:
/// - 1-step rollback (`host` at `S`, disks at `S+1` with `parent_hash == H_S`) ->
///   auto rolls `host` forward to `S+1`.
/// - `>= 2`-step rollback (`host` at `S`, disks at `S+4`) -> refused uniformly
///   with `LineageDiverged { older_seq: S, newer_seq: S+4, replicas }`, resolved
///   cleanly via `ConfigMirror::force_adopt`.
#[test]
fn matrix_host_os_snapshot_rollback_one_step_auto_two_steps_refused() {
    let _seed = sim_test_seed("matrix_host_os_snapshot_rollback_one_step_auto_two_steps_refused");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = on_disk_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .expect("format");
    let snap_s1 = host.snapshot();

    // 1. Advance by +1 (S=2), restore OS snapshot at S=1 -> auto rolls forward!
    let m_rc = SimMirror::new(mirror);
    let m_ref = m_rc.clone();
    drive(&mut ex, async move {
        m_ref
            .update(|m| m.array_name = PoolName::new("v2").expect("valid pool name"))
            .await
    })
    .unwrap();
    drop(m_rc);

    host.restore(&snap_s1);
    let (assembled, rep) =
        assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid).expect("1-step rollback");
    assert_eq!(rep.adopted_seqno, 2);
    assert_eq!(rep.repropagated, vec![2]);
    assert_eq!(assembled.current().array_name, "v2");

    // 2. Advance by +3 more (S=5), restore OS snapshot at S=1 (lag 4) -> REFUSED uniformly!
    let m_rc = SimMirror::new(assembled);
    for v in 3..=5u64 {
        let m_ref = m_rc.clone();
        drive(&mut ex, async move {
            m_ref
                .update(|m| m.array_name = PoolName::new(format!("v{v}")).expect("valid pool name"))
                .await
        })
        .unwrap();
    }
    drop(m_rc);

    host.restore(&snap_s1);
    let err = read_agree_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
        .err()
        .expect("host lagging by >= 2 must be refused under uniform replica rule");
    assert!(
        matches!(
            err,
            ConfigStoreError::LineageDiverged {
                older_seq: 1,
                newer_seq: 5,
                ref replicas,
            } if replicas.len() == 3
        ),
        "expected LineageDiverged(1, 5), got {err:?}"
    );

    // Resolve via `force_adopt` accepting disk 0 (`v5`) -> converges to seqno 6!
    let disk0_doc = drive(&mut ex, {
        let d = p_devs[0].clone();
        async move { read_best(&d, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    let forced = drive(&mut ex, {
        let reps: Vec<_> = disk_and_host(&p_devs, &disk_ids, &host)
            .into_iter()
            .map(|(d, id)| (d, id, ()))
            .collect();
        async move { ConfigMirror::force_adopt(reps, &disk0_doc, 0).await }
    })
    .expect("force_adopt resolves >=2 host rollback");
    assert_eq!(forced.seqno(), 6);
    assert_eq!(forced.current().array_name, "v5");

    let host_best = drive(&mut ex, {
        let h = host.clone();
        async move { read_best(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!(
        (host_best.seqno, host_best.meta.array_name.as_str()),
        (6, "v5")
    );
}

/// Uniform split-brain rule: equal-seqno divergence between MemberDisk and
/// HostReplica is ALSO refused with `ConfigStoreError::Diverged` (no silent
/// host overwrite!), and resolved explicitly via `force_adopt`.
#[test]
fn matrix_equal_seqno_member_vs_divergent_host_refused_uniformly() {
    let _seed = sim_test_seed("matrix_equal_seqno_member_vs_divergent_host_refused_uniformly");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = on_disk_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .expect("format");
    let snap_s1 = host.snapshot();

    // Member disks + host advance to seqno 2 ("disk-truth").
    let m_rc = SimMirror::new(mirror);
    let m_ref = m_rc.clone();
    drive(&mut ex, async move {
        m_ref
            .update(|m| m.array_name = PoolName::new("disk-truth").expect("valid pool name"))
            .await
    })
    .unwrap();
    drop(m_rc);

    // OS rolls back to S=1 and commits colliding edit at seqno 2 ("host-edit").
    host.restore(&snap_s1);
    let (host_only_mirror, _) = assemble_host(&mut ex, &[], &[], &host, array_guid).unwrap();
    let h_rc = SimMirror::new(host_only_mirror);
    let h_ref = h_rc.clone();
    drive(&mut ex, async move {
        h_ref
            .update(|m| m.array_name = PoolName::new("host-edit").expect("valid pool name"))
            .await
    })
    .unwrap();
    drop(h_rc);

    // Uniform treatment: same-seqno disagreement between Disk and Host returns Diverged!
    let err = read_agree_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
        .err()
        .expect("equal-seqno disk vs host divergence must be refused");
    assert!(
        matches!(
            err,
            ConfigStoreError::Diverged {
                seqno: 2,
                ref replicas,
            } if replicas.len() == 3
        ),
        "expected Diverged(2), got {err:?}"
    );

    // Operator explicitly accepts disk 0 via `force_adopt`.
    let d0_doc = drive(&mut ex, {
        let d = p_devs[0].clone();
        async move { read_best(&d, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    let forced = drive(&mut ex, {
        let reps: Vec<_> = disk_and_host(&p_devs, &disk_ids, &host)
            .into_iter()
            .map(|(d, id)| (d, id, ()))
            .collect();
        async move { ConfigMirror::force_adopt(reps, &d0_doc, 0).await }
    })
    .unwrap();
    assert_eq!(forced.seqno(), 3);
    assert_eq!(forced.current().array_name, "disk-truth");
    let host_best = drive(&mut ex, {
        let h = host.clone();
        async move { read_best(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!(host_best.meta.array_name, "disk-truth");
}

/// True split-brain: two MemberDisks diverge at equal seqno -> `Diverged` with
/// ZERO writes.
#[test]
fn matrix_split_brain_member_disks_diverged() {
    let _seed = sim_test_seed("matrix_split_brain_member_disks_diverged");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = on_disk_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .unwrap();

    let m0 = read_agree_disks(&mut ex, &p_devs[0..1], &disk_ids[0..1], array_guid).unwrap();
    let m1 = read_agree_disks(&mut ex, &p_devs[1..2], &disk_ids[1..2], array_guid).unwrap();
    let m0_rc = SimMirror::new(m0);
    let m1_rc = SimMirror::new(m1);
    let r0 = m0_rc.clone();
    let r1 = m1_rc.clone();
    drive(&mut ex, async move {
        r0.update(|m| m.array_name = PoolName::new("split-A").expect("valid pool name"))
            .await
    })
    .unwrap();
    drive(&mut ex, async move {
        r1.update(|m| m.array_name = PoolName::new("split-B").expect("valid pool name"))
            .await
    })
    .unwrap();
    drop(m0_rc);
    drop(m1_rc);

    for d in &p_devs {
        arm_write_trap(d);
    }
    arm_write_trap(&host);
    let res = read_agree_host(&mut ex, &p_devs, &disk_ids, &host, array_guid);
    assert!(
        matches!(
            res,
            Err(ConfigStoreError::Diverged {
                seqno: 2,
                ref replicas
            }) if replicas.len() == 3
        ),
        "expected Diverged {{ seqno: 2 }}, got {:?}",
        res.err()
    );
    for d in &p_devs {
        assert_eq!(d.fault_fires().fatal_eio, 0);
        clear_write_trap(d);
    }
    assert_eq!(host.fault_fires().fatal_eio, 0);
    clear_write_trap(&host);
}

/// Cross-seqno single `parent_hash` rule:
/// - Single-step fork (`2A` vs `3B` where `parent(3B) = 2B != 2A`) -> `LineageDiverged`.
/// - Multi-step active lag (`1` vs `12` where disk 1 is still `Ok`) -> `LineageDiverged`.
/// - Multi-step retired lag (`1` vs `12` where disk 1 is `Failed`) -> cleanly ignored!
/// - Older MemberDisk (`2M`) vs newer forked HostReplica (`3H`) AND older forked
///   HostReplica (`3H`) vs newer MemberDisk (`4M`) -> BOTH return `LineageDiverged`
///   uniformly!
#[test]
fn matrix_cross_seqno_single_parent_hash_and_retired_disk_ignoring() {
    let _seed = sim_test_seed("matrix_cross_seqno_single_parent_hash_and_retired_disk_ignoring");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let meta = on_disk_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    // --- Part A: Single-step & multi-step MemberDisk forks ---
    {
        let p_devs = make_config_devs(seed, 2, "disk-a");
        let host = make_host_dev(seed, "host-a");
        drive(
            &mut ex,
            ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta.clone()),
        )
        .unwrap();

        let ma = SimMirror::new(
            read_agree_disks(&mut ex, &p_devs[0..1], &disk_ids[0..1], array_guid).unwrap(),
        );
        let mb = SimMirror::new(
            read_agree_disks(&mut ex, &p_devs[1..2], &disk_ids[1..2], array_guid).unwrap(),
        );
        let r = ma.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = PoolName::new("2A").expect("valid pool name"))
                .await
        })
        .unwrap();
        let r = mb.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = PoolName::new("2B").expect("valid pool name"))
                .await
        })
        .unwrap();
        let r = mb.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = PoolName::new("3B").expect("valid pool name"))
                .await
        })
        .unwrap();
        drop(ma);
        drop(mb);

        let res = read_agree_disks(&mut ex, &p_devs, &disk_ids, array_guid);
        assert!(
            matches!(
                res,
                Err(ConfigStoreError::LineageDiverged {
                    older_seq: 2,
                    newer_seq: 3,
                    ..
                })
            ),
            "expected LineageDiverged(2, 3), got {:?}",
            res.err()
        );
    }

    // --- Part B: Uniform Disk vs Host forks in BOTH directions return LineageDiverged ---
    {
        let p_devs = make_config_devs(seed ^ 1, 2, "disk-b");
        let host = make_host_dev(seed ^ 1, "host-b");
        drive(
            &mut ex,
            ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta.clone()),
        )
        .unwrap();
        let snap_s1 = host.snapshot();

        let md = SimMirror::new(read_agree_disks(&mut ex, &p_devs, &disk_ids, array_guid).unwrap());
        let r = md.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = PoolName::new("2M").expect("valid pool name"))
                .await
        })
        .unwrap();

        host.restore(&snap_s1);
        let mh = SimMirror::new(read_agree_host(&mut ex, &[], &[], &host, array_guid).unwrap());
        for name in ["2H", "3H"] {
            let r = mh.clone();
            drive(&mut ex, async move {
                r.update(|m| m.array_name = PoolName::new(name).expect("valid pool name"))
                    .await
            })
            .unwrap();
        }
        drop(mh);

        // Older MemberDisk(2M) vs newer forked HostReplica(3H) -> LineageDiverged.
        let res = read_agree_host(&mut ex, &p_devs, &disk_ids, &host, array_guid);
        assert!(matches!(
            res,
            Err(ConfigStoreError::LineageDiverged {
                older_seq: 2,
                newer_seq: 3,
                ..
            })
        ));

        // Advance MemberDisks to 4M vs older forked HostReplica(3H) -> ALSO LineageDiverged!
        for name in ["3M", "4M"] {
            let r = md.clone();
            drive(&mut ex, async move {
                r.update(|m| m.array_name = PoolName::new(name).expect("valid pool name"))
                    .await
            })
            .unwrap();
        }
        drop(md);

        let res2 = read_agree_host(&mut ex, &p_devs, &disk_ids, &host, array_guid);
        assert!(matches!(
            res2,
            Err(ConfigStoreError::LineageDiverged {
                older_seq: 3,
                newer_seq: 4,
                ..
            })
        ));
    }

    // --- Part C: Active disk lagging by 11 seqnos refused; Retired (`Failed`) disk ignored ---
    {
        let p_devs = make_config_devs(seed ^ 2, 2, "disk-c");
        let host = make_host_dev(seed ^ 2, "host-c");
        let mut m = drive(
            &mut ex,
            ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
        )
        .unwrap();
        m.retain_replicas(|i| i != 1);
        let m_rc = SimMirror::new(m);
        for k in 2..=11u64 {
            let r = m_rc.clone();
            drive(&mut ex, async move {
                r.update(|doc| {
                    doc.array_name = PoolName::new(format!("seq-{k}")).expect("valid pool name")
                })
                .await
            })
            .unwrap();
        }

        // Still active (`Ok`) at seqno 1 vs seqno 11 -> refused with LineageDiverged!
        let err = read_agree_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
            .err()
            .expect("active disk lagging by 10 must fail closed");
        assert!(matches!(
            err,
            ConfigStoreError::LineageDiverged {
                older_seq: 1,
                newer_seq: 11,
                ..
            }
        ));

        // Mark disk 1 `Failed` at seqno 12 -> now ignored cleanly without touching disk 1!
        let r = m_rc.clone();
        drive(&mut ex, async move {
            r.update(|doc| {
                doc.array_name = PoolName::new("seq-12").expect("valid pool name");
                doc.members[1].state = MemberState::Failed;
            })
            .await
        })
        .unwrap();
        drop(m_rc);

        arm_write_trap(&p_devs[1]);
        let (assembled, rep) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
            .expect("retired stale disk must be ignored cleanly");
        assert_eq!(rep.adopted_seqno, 12);
        assert!(rep.repropagated.is_empty());
        assert_eq!(assembled.current().array_name, "seq-12");
        assert_eq!(p_devs[1].fault_fires().fatal_eio, 0);
        clear_write_trap(&p_devs[1]);
    }
}

/// Missing disk config replicas on degraded boot -> boots cleanly from `Host(0)`.
#[test]
fn matrix_p1_missing_disks_boot_from_host_store() {
    let _seed = sim_test_seed("matrix_p1_missing_disks_boot_from_host_store");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = on_disk_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .expect("format");
    let m_rc = SimMirror::new(mirror);
    let r = m_rc.clone();
    drive(&mut ex, async move {
        r.update(|m| m.array_name = PoolName::new("p1-live-v2").expect("valid pool name"))
            .await
    })
    .unwrap();
    drop(m_rc);

    let (degraded, rep) = assemble_host(&mut ex, &[], &[], &host, array_guid)
        .expect("degraded boot from host replica");
    assert_eq!(rep.adopted_seqno, 2);
    assert_eq!(degraded.current().array_name, "p1-live-v2");
    assert!(rep.repropagated.is_empty());
}

// ============================================================================
// 2. Exhaustive Power-Cut Sweeps (P in {1, 2, 3} + Host)
// ============================================================================

#[test]
fn exhaustive_1p_power_cut_sweeps_p1_p2_p3_with_host_store() {
    let _seed = sim_test_seed("exhaustive_1p_power_cut_sweeps_p1_p2_p3_with_host_store");
    for n_parity in [1usize, 2, 3] {
        let seed = _seed.derived(n_parity as u64);
        let n_disks = 1 + n_parity;
        let init_meta = on_disk_doc(seed, 1, n_parity);
        let disk_ids = disk_meta_ids(&init_meta);
        let array_guid = init_meta.array_guid;

        let mut next_meta = init_meta.clone();
        next_meta.array_name =
            PoolName::new(format!("sweep-p{n_parity}-next-v2")).expect("valid pool name");

        let total_steps = {
            let p_devs = make_config_devs(seed, n_disks, "disk-measure");
            let host = make_host_dev(seed, "host-measure");
            let mut ex = SimExecutor::from_seed(seed);
            let m = SimMirror::new(
                drive(
                    &mut ex,
                    ConfigMirror::format(
                        disk_and_host(&p_devs, &disk_ids, &host),
                        init_meta.clone(),
                    ),
                )
                .unwrap(),
            );
            let start = ex.step_count();
            let r = m.clone();
            let nm = next_meta.clone();
            drive(&mut ex, async move { r.update(|x| *x = nm).await }).unwrap();
            ex.step_count() - start
        };
        assert!(total_steps > 4, "P={n_parity}: expected multi-step commit");

        let mut saw_old = 0usize;
        let mut saw_new = 0usize;

        for cut in 0..=total_steps {
            let cut_seed = seed ^ (cut.wrapping_mul(0x9E37_79B9));
            let p_devs = make_config_devs(cut_seed, n_disks, "disk");
            let host = make_host_dev(cut_seed, "host");
            let mut ex = SimExecutor::from_seed(cut_seed);

            let m = SimMirror::new(
                drive(
                    &mut ex,
                    ConfigMirror::format(
                        disk_and_host(&p_devs, &disk_ids, &host),
                        init_meta.clone(),
                    ),
                )
                .unwrap(),
            );
            {
                let r = m.clone();
                let nm = next_meta.clone();
                ex.spawn(async move {
                    let _ = r.update(|x| *x = nm).await;
                });
            }
            for _ in 0..cut {
                ex.step();
            }
            ex.clear_tasks();
            drop(m);

            for d in &p_devs {
                d.power_cut();
            }
            host.power_cut();

            let (assembled, rep) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
                .unwrap_or_else(|e| panic!("P={n_parity} cut={cut}: full assemble failed: {e}"));

            match rep.adopted_seqno {
                1 => {
                    assert_eq!(assembled.current(), init_meta);
                    saw_old += 1;
                }
                2 => {
                    assert_eq!(assembled.current(), next_meta);
                    saw_new += 1;
                }
                s => panic!("P={n_parity} cut={cut}: impossible seqno {s}"),
            }

            for (idx, dev) in p_devs.iter().chain(std::iter::once(&host)).enumerate() {
                let best = drive(&mut ex, {
                    let d = dev.clone();
                    async move { read_best(&d, Some(&array_guid)).await }
                })
                .unwrap()
                .unwrap_or_else(|| panic!("P={n_parity} cut={cut} replica={idx}: missing slot"));
                assert_eq!(best.seqno, rep.adopted_seqno);
            }
        }
        assert!(
            saw_old > 0 && saw_new > 0,
            "P={n_parity}: sweep must span both old ({saw_old}) and new ({saw_new})"
        );

        // Scenario B: Exhaustive vanish-p0 + survivor retires p0 (`Failed`) + p0 return sweep!
        for cut in 0..=total_steps {
            let cut_seed = seed ^ 0xABCD_0000 ^ (cut.wrapping_mul(0x517C_C1B7));
            let p_devs = make_config_devs(cut_seed, n_disks, "disk-vanish");
            let host = make_host_dev(cut_seed, "host-vanish");
            let mut ex = SimExecutor::from_seed(cut_seed);

            let m = SimMirror::new(
                drive(
                    &mut ex,
                    ConfigMirror::format(
                        disk_and_host(&p_devs, &disk_ids, &host),
                        init_meta.clone(),
                    ),
                )
                .unwrap(),
            );
            {
                let r = m.clone();
                let nm = next_meta.clone();
                ex.spawn(async move {
                    let _ = r.update(|x| *x = nm).await;
                });
            }
            for _ in 0..cut {
                ex.step();
            }
            ex.clear_tasks();
            drop(m);

            for d in &p_devs {
                d.power_cut();
            }
            host.power_cut();

            let (surv, _) = assemble_host(&mut ex, &p_devs[1..], &disk_ids[1..], &host, array_guid)
                .unwrap_or_else(|e| {
                    panic!("P={n_parity} vanish cut={cut}: survivor assemble failed: {e}")
                });
            let s_rc = SimMirror::new(surv);
            let sr = s_rc.clone();
            let post_seq = drive(&mut ex, async move {
                sr.update(|m| {
                    m.array_name =
                        PoolName::new(format!("survivor-edit-cut-{cut}")).expect("valid pool name");
                    m.members[0].state = MemberState::Failed;
                })
                .await
            })
            .unwrap_or_else(|e| {
                panic!("P={n_parity} vanish cut={cut}: survivor commit failed: {e}")
            });
            drop(s_rc);

            // p0 returns after power cut! Note: if p0 committed seqno 2 before vanishing
            // AND survivors didn't see seqno 2 so survivors also committed seqno 2,
            // Step 1 detects the true split-brain (`Diverged { seqno: 2 }`) and
            // `force_adopt` resolves it cleanly; otherwise p0 is retired at seqno < post_seq
            // and `assemble_host` ignores retired p0 cleanly!
            match assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid) {
                Ok((rejoined, rep)) => {
                    assert_eq!(rep.adopted_seqno, post_seq);
                    assert_eq!(
                        rejoined.current().array_name,
                        format!("survivor-edit-cut-{cut}")
                    );
                }
                Err(ConfigStoreError::Diverged { seqno, .. }) if seqno == post_seq => {
                    let surv_doc = drive(&mut ex, {
                        let h = host.clone();
                        async move { read_best(&h, Some(&array_guid)).await }
                    })
                    .unwrap()
                    .unwrap();
                    let forced = drive(&mut ex, {
                        let reps: Vec<_> = disk_and_host(&p_devs, &disk_ids, &host)
                            .into_iter()
                            .map(|(d, id)| (d, id, ()))
                            .collect();
                        async move { ConfigMirror::force_adopt(reps, &surv_doc, 0).await }
                    })
                    .unwrap();
                    assert_eq!(forced.seqno(), post_seq + 1);
                    assert_eq!(
                        forced.current().array_name,
                        format!("survivor-edit-cut-{cut}")
                    );
                }
                Err(e) => {
                    panic!("P={n_parity} vanish cut={cut}: returning p0 hit unexpected error: {e}")
                }
            }
        }
    }
}

// ============================================================================
// 3. Corrupt / EIO HostReplica Handling (OnDisk repair vs Host-only fatal)
// ============================================================================

#[test]
fn corrupt_host_replica_ignored_and_repaired_from_member_disks() {
    let _seed = sim_test_seed("corrupt_host_replica_ignored_and_repaired_from_member_disks");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = on_disk_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .unwrap();
    let m_rc = SimMirror::new(mirror);
    let r = m_rc.clone();
    drive(&mut ex, async move {
        r.update(|m| m.array_name = PoolName::new("v2-truth").expect("valid pool name"))
            .await
    })
    .unwrap();
    drop(m_rc);

    // Tamper 1: corrupt ONLY the live slot holding seqno 2 on host (falls back to seqno 1,
    // which is 1 step behind with matching parent_hash -> auto-repaired from disks).
    let (_, live_slot) = drive(&mut ex, {
        let h = host.clone();
        async move { read_best_with_slot(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    drive(&mut ex, {
        let h = host.clone();
        async move {
            let mut raw = MaybeFilled::new_unfilled(PAGE_SIZE);
            raw.read_from(&h, (live_slot as u64) * CONFIG_SLOT_BYTES)
                .await
                .unwrap();
            let mut raw = raw.into_aligned().unwrap();
            raw.as_mut_slice()[64] ^= 0xFF;
            h.write_at((live_slot as u64) * CONFIG_SLOT_BYTES, &raw)
                .await
                .unwrap();
            h.flush().await.unwrap();
        }
    });

    let (assembled, rep) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
        .expect("corrupt live host slot falls back and gets repaired from member disks");
    assert_eq!(rep.adopted_seqno, 2);
    assert_eq!(rep.repropagated, vec![2]);
    let host_best = drive(&mut ex, {
        let h = host.clone();
        async move { read_best(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!(
        (host_best.seqno, host_best.meta.array_name.as_str()),
        (2, "v2-truth")
    );
    drop(assembled);

    // Tamper 2: overwrite BOTH slots on host with garbage -> repaired cleanly from disks.
    drive(&mut ex, {
        let h = host.clone();
        async move {
            let mut raw = AlignedBuf::new(PAGE_SIZE);
            raw.as_mut_slice().fill(0xA5);
            h.write_at(0, &raw).await.unwrap();
            h.write_at(CONFIG_SLOT_BYTES, &raw).await.unwrap();
            h.flush().await.unwrap();
        }
    });

    let (_, rep) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
        .expect("completely wiped host replica must fall back to member disks and repair");
    assert_eq!(rep.repropagated, vec![2]);
    let host_best = drive(&mut ex, {
        let h = host.clone();
        async move { read_best(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!(
        (host_best.seqno, host_best.meta.array_name.as_str()),
        (2, "v2-truth")
    );

    // Tamper 3: `Host(0)` read EIO under `OnDisk` is tolerated and repaired on `roll_forward`.
    host.push_fault(OpKind::Read, FaultAction::ErrIo { transient: true });
    let mut agreed = read_agree_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
        .expect("OnDisk tolerates Host(0) read EIO");
    host.clear_faults();
    let rep = drive(&mut ex, async move { agreed.roll_forward().await }).unwrap();
    assert_eq!(rep.repropagated, vec![2]);

    // ConfigPlacement::Host with corrupt OR read-EIO sole host replica -> fatal!
    let oa_host = make_host_dev(seed, "oa-host");
    let oa_meta = host_doc(seed, 2, 1);
    let oa_guid = oa_meta.array_guid;
    drive(&mut ex, ConfigMirror::format(host_only(&oa_host), oa_meta)).unwrap();

    oa_host.push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
    let err_io = drive(&mut ex, {
        let h = oa_host.clone();
        async move { ConfigMirror::read_agree(host_only(&h), Some(&oa_guid)).await }
    });
    assert!(
        matches!(err_io, Err(ConfigStoreError::Dev(_))),
        "Host-only read EIO must be fatal, got {:?}",
        err_io.err()
    );
    oa_host.clear_faults();

    drive(&mut ex, {
        let h = oa_host.clone();
        async move {
            let mut raw = AlignedBuf::new(PAGE_SIZE);
            raw.as_mut_slice().fill(0x5A);
            h.write_at(0, &raw).await.unwrap();
            h.write_at(CONFIG_SLOT_BYTES, &raw).await.unwrap();
            h.flush().await.unwrap();
        }
    });
    let res = drive(&mut ex, async move {
        ConfigMirror::read_agree(host_only(&oa_host), Some(&oa_guid)).await
    });
    assert!(matches!(res, Err(ConfigStoreError::NoValidConfig)));
}

// ============================================================================
// 4. Multi-Seed Randomized 1-Phase Chaos Fuzzer (64 seeds, OnDisk & Host)
// ============================================================================

#[test]
fn multi_seed_2pc_config_chaos_with_host_store() {
    let mut agg = ferraid_sim::config_2pc_fuzz::Config2pcSummary::default();
    let _seed = sim_test_seed("multi_seed_2pc_config_chaos_with_host_store");
    for case_idx in 0..64u64 {
        let seed = _seed.derived(case_idx);
        let summary = ferraid_sim::config_2pc_fuzz::fuzz_config_2pc_one(
            seed,
            ferraid_sim::FuzzProfile::Standard,
        )
        .unwrap_or_else(|f| panic!("{f}"));
        agg += summary;
    }
    assert!(agg.on_disk_runs > 0, "expected non-zero on_disk_runs");
    assert!(agg.host_only_runs > 0, "expected non-zero host_only_runs");
    assert!(agg.commits > 0, "expected non-zero commits");
    assert!(agg.fault_rounds > 0, "expected non-zero fault_rounds");
    assert!(agg.in_doubt_rounds > 0, "expected non-zero in_doubt_rounds");
    assert!(agg.power_cuts > 0, "expected non-zero power_cuts");
    assert!(agg.os_rollbacks > 0, "expected non-zero os_rollbacks");
    assert!(
        agg.retired_disk_checks > 0,
        "expected non-zero retired_disk_checks"
    );
    assert!(
        agg.force_adopt_checks > 0,
        "expected non-zero force_adopt_checks"
    );
    assert!(
        agg.member_mutations > 0,
        "expected non-zero member_mutations"
    );
    assert!(
        agg.multi_replica_faults > 0,
        "expected non-zero multi_replica_faults"
    );
    assert!(
        agg.pass_through_checks > 0,
        "expected non-zero pass_through_checks"
    );
}

// ============================================================================
// 5. Zero-Byte-Diff Proofs: ConfigPlacement::{OnDisk (Fresh & Adopted), Host}
// ============================================================================

#[test]
fn zero_byte_diff_proof_on_disk_and_host_placements() {
    let _seed = sim_test_seed("zero_byte_diff_proof_on_disk_and_host_placements");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);

    let fill_random = |dev: &SimDev, len: u64, label: &str, ex: &mut SimExecutor| {
        let mut rng = substream(seed, label);
        let d = dev.clone();
        drive(ex, async move {
            let mut buf = AlignedBuf::new(PAGE_SIZE);
            for off in (0..len).step_by(PAGE_SIZE) {
                rng.fill(buf.as_mut_slice());
                d.write_at(off, &buf).await.unwrap();
            }
            d.flush().await.unwrap();
        });
    };

    // --- Part A: ConfigPlacement::OnDisk with adopted zero-touch d0 + fresh d1/p0/p1 ---
    // Adopted d0 has NO Partition 2 (whole disk untouched); d1, p0, p1 have Partition 1
    // untouched while Partition 2 carries config replicas.
    {
        let adopted_d0 = SimDev::new(USABLE_LEN, substream(seed, "ondisk-adopted-d0"));
        fill_random(&adopted_d0, USABLE_LEN, "ondisk-adopted-d0-bytes", &mut ex);
        let adopted_before = adopted_d0.durable_snapshot();

        let full_disks: Vec<SimDev> = ["ondisk-d1", "ondisk-p0", "ondisk-p1"]
            .into_iter()
            .map(|lbl| {
                let d = SimDev::new(USABLE_LEN + CONFIG_BYTES, substream(seed, lbl));
                fill_random(&d, USABLE_LEN, &format!("{lbl}-p1"), &mut ex);
                d
            })
            .collect();
        let part1s: Vec<SimDev> = full_disks
            .iter()
            .map(|d| d.slice(0, USABLE_LEN).unwrap())
            .collect();
        let part2s: Vec<SimDev> = full_disks
            .iter()
            .map(|d| d.slice(USABLE_LEN, CONFIG_BYTES).unwrap())
            .collect();
        let host = make_host_dev(seed, "ondisk-host");

        let p1_before: Vec<Vec<u8>> = part1s.iter().map(|d| d.durable_snapshot()).collect();

        let meta = adopted_on_disk_doc(seed, 2, 2);
        let disk_ids = disk_meta_ids(&meta);
        assert_eq!(disk_ids.len(), 3, "adopted d0 has meta_part_uuid = None");
        assert_eq!(meta.validate(), Ok(()));
        let array_guid = meta.array_guid;

        let mirror = SimMirror::new(
            drive(
                &mut ex,
                ConfigMirror::format(disk_and_host(&part2s, &disk_ids, &host), meta),
            )
            .unwrap(),
        );
        for k in 2..=11u64 {
            let r = mirror.clone();
            let s = drive(&mut ex, async move {
                r.update(|doc| {
                    doc.array_name = PoolName::new(format!("ondisk-v{k}")).expect("valid pool name")
                })
                .await
            })
            .unwrap();
            assert_eq!(s, k);
        }
        {
            let r = mirror.clone();
            ex.spawn(async move {
                let _ = r
                    .update(|doc| {
                        doc.array_name = PoolName::new("ondisk-crash-12").expect("valid pool name")
                    })
                    .await;
            });
        }
        for _ in 0..5 {
            ex.step();
        }
        ex.clear_tasks();
        drop(mirror);
        for d in &full_disks {
            d.power_cut();
        }
        host.power_cut();

        let (assembled, _) = assemble_host(&mut ex, &part2s, &disk_ids, &host, array_guid).unwrap();
        assert!(assembled.seqno() >= 11);

        assert_eq!(
            adopted_d0.durable_snapshot(),
            adopted_before,
            "ConfigPlacement::OnDisk touched adopted zero-touch d0!"
        );
        for (idx, (p1, before)) in part1s.iter().zip(p1_before.iter()).enumerate() {
            assert_eq!(
                &p1.durable_snapshot(),
                before,
                "ConfigPlacement::OnDisk touched Partition 1 of member {idx}!"
            );
            let inspect = drive(&mut ex, {
                let dev = p1.clone();
                async move { inspect_config_device(&dev).await }
            })
            .unwrap();
            for slot in inspect.slots {
                assert!(!matches!(slot, SlotInspectStatus::Valid(_)));
            }
        }
    }

    // --- Part B: ConfigPlacement::Host (single host 8 KiB SimDev, 0 disk config partitions) ---
    {
        let member_disks: Vec<SimDev> = ["host-d0", "host-d1", "host-p0", "host-p1"]
            .into_iter()
            .map(|lbl| {
                let d = SimDev::new(USABLE_LEN, substream(seed, lbl));
                fill_random(&d, USABLE_LEN, &format!("{lbl}-bytes"), &mut ex);
                d
            })
            .collect();
        let host = make_host_dev(seed, "oa-host");

        let snaps: Vec<Vec<u8>> = member_disks.iter().map(|d| d.durable_snapshot()).collect();

        let meta = host_doc(seed, 2, 2);
        assert_eq!(meta.validate(), Ok(()));
        let array_guid = meta.array_guid;

        let mirror =
            SimMirror::new(drive(&mut ex, ConfigMirror::format(host_only(&host), meta)).unwrap());
        for k in 2..=11u64 {
            let r = mirror.clone();
            let s = drive(&mut ex, async move {
                r.update(|doc| {
                    doc.array_name = PoolName::new(format!("host-v{k}")).expect("valid pool name")
                })
                .await
            })
            .unwrap();
            assert_eq!(s, k);
        }
        {
            let r = mirror.clone();
            ex.spawn(async move {
                let _ = r
                    .update(|doc| {
                        doc.array_name = PoolName::new("host-crash-12").expect("valid pool name")
                    })
                    .await;
            });
        }
        for _ in 0..3 {
            ex.step();
        }
        ex.clear_tasks();
        drop(mirror);
        host.power_cut();

        let (assembled, rep) = drive(&mut ex, {
            let h = host.clone();
            async move { ConfigMirror::assemble(host_only(&h), Some(&array_guid)).await }
        })
        .unwrap();
        assert!(assembled.seqno() == 11 || assembled.seqno() == 12);
        let best = drive(
            &mut ex,
            async move { read_best(&host, Some(&array_guid)).await },
        )
        .unwrap()
        .unwrap();
        assert_eq!(best.seqno, rep.adopted_seqno);

        for (idx, (dev, before)) in member_disks.iter().zip(snaps.iter()).enumerate() {
            assert_eq!(
                &dev.durable_snapshot(),
                before,
                "ConfigPlacement::Host touched member disk {idx}!"
            );
        }
    }
}

/// Verify `write_slot` + `ConfigPage` + `canonical_meta_hash` agree byte-for-byte
/// across disk config slices, host 8 KiB devices, and JSON round-tripped `ArrayMeta`.
#[test]
fn canonical_hash_identical_between_binary_slot_host_and_json_meta() {
    let _seed = sim_test_seed("canonical_hash_identical_between_binary_slot_host_and_json_meta");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let dev = SimDev::new(CONFIG_BYTES, substream(seed, "disk"));
    let host = make_host_dev(seed, "host");
    let meta = on_disk_doc(seed, 1, 1);
    let expected_hash = canonical_meta_hash(&meta).unwrap();

    let d = dev.clone();
    let m = meta.clone();
    drive(&mut ex, async move {
        write_slot(&d, 1, 1, 1, Hash128::ZERO, &m).await
    })
    .unwrap();
    let h = host.clone();
    let m = meta.clone();
    drive(&mut ex, async move {
        write_slot(&h, 0, 1, 1, Hash128::ZERO, &m).await
    })
    .unwrap();

    let disk_doc = drive(&mut ex, {
        let g = meta.array_guid;
        async move { read_best(&dev, Some(&g)).await }
    })
    .unwrap()
    .unwrap();
    let host_doc_decoded = drive(&mut ex, {
        let g = meta.array_guid;
        async move { read_best(&host, Some(&g)).await }
    })
    .unwrap()
    .unwrap();

    let pretty_json = serde_json::to_string_pretty(&meta).unwrap();
    let parsed_meta: ArrayMeta = serde_json::from_str(&pretty_json).unwrap();
    let parsed_hash = canonical_meta_hash(&parsed_meta).unwrap();

    assert_eq!(disk_doc.payload_hash, expected_hash);
    assert_eq!(host_doc_decoded.payload_hash, expected_hash);
    assert_eq!(parsed_hash, expected_hash);
}

// ============================================================================
// 6. 1-Phase Partial Failure Edge Cases
// ============================================================================

/// 1-phase partial failure edge cases:
/// - Subtest A: First disk (`p0`) fails `write_at`; `p1` & `host` commit;
///   retire `p0` (`Failed`), full reload ignores retired `p0` cleanly.
/// - Subtest B: `p0` fails `flush()` AFTER `write_at`, `p1` fails `write_at`
///   -> `InDoubt { seqno: 2 }`; RAM does not advance while `next_seqno` burns past 2;
///   pruning `p0` + committing seqno 3 on `p1` leaves active fork -> `LineageDiverged`
///   on both warm rejoin and power-cut lag 2.
/// - Subtest C: `host` fails after member disks commit -> RAM advances to 2,
///   subsequent update commits to disks + host (or retired disk ignored cleanly).
/// - Subtest D: ALL replicas fail `write_at` -> `Aborted`, RAM stays at 1, `next_seqno == 3`.
/// - Subtest E: Mixed errors (transient on `p0`, fatal on `p1`, `p2 + host` commit)
///   -> both errors reported, `into_strict_result()` prefers fatal `p1`.
#[test]
fn single_phase_partial_failure_edge_cases_first_disk_flush_host_all_fail_and_priority() {
    let _seed = sim_test_seed(
        "single_phase_partial_failure_edge_cases_first_disk_flush_host_all_fail_and_priority",
    );

    // --- Subtest A: First disk `p0` fails write_at; `p1` + `host` commit ---
    {
        let seed = _seed.derived(0);
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_config_devs(seed, 2, "disk-a");
        let host = make_host_dev(seed, "host-a");
        let meta = on_disk_doc(seed, 1, 1);
        let disk_ids = disk_meta_ids(&meta);
        let array_guid = meta.array_guid;
        let d0_guid = meta.members[0].part_uuid;

        let mirror = drive(
            &mut ex,
            ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
        )
        .unwrap();

        p_devs[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });

        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| {
                m.array_name = PoolName::new("first-disk-fail").expect("valid pool name")
            })
            .await
        });
        let mut mirror = m_rc.into_inner();
        assert!(matches!(
            res,
            ConfigUpdateOutcome::Committed {
                seqno: 2,
                durable_replicas: 2,
                ref failed,
                ..
            } if matches!(
                failed.as_slice(),
                [(
                    Some(FailedReplica {
                        index: 0,
                        id: ReplicaId::Disk(_)
                    }),
                    ConfigStoreError::Dev(_)
                )]
            )
        ));
        p_devs[0].clear_faults();

        assert_eq!(mirror.seqno(), 2);
        assert_eq!(mirror.current().array_name, "first-disk-fail");

        mirror.retain_replicas(|i| i != 0);
        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let seq3 = drive(&mut ex, async move {
            r.update(|m| {
                m.members
                    .iter_mut()
                    .find(|mm| mm.part_uuid == d0_guid)
                    .unwrap()
                    .state = MemberState::Failed;
            })
            .await
        })
        .expect("follow-up update on surviving p1 + host");
        assert_eq!(seq3, 3);
        drop(m_rc);

        let (reloaded, rep) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
            .expect("full reload ignores retired p0");
        assert_eq!(rep.adopted_seqno, 3);
        assert!(rep.repropagated.is_empty());
        assert_eq!(reloaded.current().array_name, "first-disk-fail");
        assert_eq!(
            reloaded.current().member(d0_guid).unwrap().state,
            MemberState::Failed
        );
    }

    // --- Subtest B: `p0` fails `flush()` after `write_at`, `p1` fails `write_at` -> InDoubt ---
    for power_cut_p0 in [false, true] {
        let seed = _seed.derived(1 + u64::from(power_cut_p0));
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_config_devs(seed, 2, "disk-b");
        let meta = on_disk_doc(seed, 1, 1);
        let disk_ids = disk_meta_ids(&meta);
        let array_guid = meta.array_guid;

        let init_name = meta.array_name.clone();
        let mirror = drive(
            &mut ex,
            ConfigMirror::format(disk_only(&p_devs, &disk_ids), meta),
        )
        .unwrap();

        p_devs[0].push_fault(OpKind::Flush, FaultAction::ErrIo { transient: false });
        p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });

        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| {
                m.array_name = PoolName::new("flush-after-write").expect("valid pool name")
            })
            .await
        });
        let mut mirror = m_rc.into_inner();
        assert!(matches!(
            res,
            ConfigUpdateOutcome::InDoubt {
                seqno: 2,
                ref failed,
            } if failed.len() == 2
                && matches!(
                    &failed[0],
                    (
                        Some(FailedReplica {
                            index: 0,
                            id: ReplicaId::Disk(_)
                        }),
                        ConfigStoreError::Dev(e)
                    ) if e.is_fatal()
                )
                && matches!(
                    &failed[1],
                    (
                        Some(FailedReplica {
                            index: 1,
                            id: ReplicaId::Disk(_)
                        }),
                        ConfigStoreError::Dev(e)
                    ) if !e.is_fatal()
                )
        ));
        p_devs[0].clear_faults();
        p_devs[1].clear_faults();

        assert_eq!(mirror.seqno(), 1);
        assert_eq!(mirror.next_seqno(), 3);
        assert_eq!(mirror.current().array_name, init_name);

        // Drop `p0` WITHOUT marking it Failed and commit seqno 3 on `p1`.
        mirror.retain_replicas(|i| i != 0);
        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let seq3 = drive(&mut ex, async move {
            r.update(|m| {
                m.array_name = PoolName::new("after-flush-fail-v3").expect("valid pool name")
            })
            .await
        })
        .expect("p1 commits seqno 3");
        assert_eq!(seq3, 3);
        drop(m_rc);

        if power_cut_p0 {
            p_devs[0].power_cut_deterministic(|_| false);
            // `p0` falls back to seqno 1 (lag 2 behind seqno 3) -> refused with LineageDiverged(1, 3).
            let err = drive(&mut ex, {
                let disks = disk_only(&p_devs, &disk_ids);
                async move { ConfigMirror::assemble(disks, Some(&array_guid)).await }
            })
            .err()
            .expect("active disk lagging by 2 after InDoubt must refuse");
            assert!(matches!(
                err,
                ConfigStoreError::LineageDiverged {
                    older_seq: 1,
                    newer_seq: 3,
                    ..
                }
            ));
        } else {
            // Warm rejoin: `p0` holds volatile seqno 2 (`flush-after-write`), `p1` holds
            // seqno 3 (`parent = H1 != H2`) -> refused with LineageDiverged(2, 3).
            let err = drive(&mut ex, {
                let disks = disk_only(&p_devs, &disk_ids);
                async move { ConfigMirror::assemble(disks, Some(&array_guid)).await }
            })
            .err()
            .expect("warm rejoin of surviving InDoubt(2) against seqno 3 must diverge");
            assert!(matches!(
                err,
                ConfigStoreError::LineageDiverged {
                    older_seq: 2,
                    newer_seq: 3,
                    ..
                }
            ));
        }
    }

    // --- Subtest C: `host` fails after member disks committed ---
    {
        let seed = _seed.derived(3);
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_config_devs(seed, 2, "disk-c");
        let host = make_host_dev(seed, "host-c");
        let meta = on_disk_doc(seed, 1, 1);
        let disk_ids = disk_meta_ids(&meta);
        let array_guid = meta.array_guid;
        let d0_guid = meta.members[0].part_uuid;

        let mirror = drive(
            &mut ex,
            ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
        )
        .unwrap();

        host.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| {
                m.array_name = PoolName::new("host-commit-fail-v2").expect("valid pool name")
            })
            .await
        });
        let mirror = m_rc.into_inner();
        assert!(matches!(
            res,
            ConfigUpdateOutcome::Committed {
                seqno: 2,
                durable_replicas: 2,
                ref failed,
                ..
            } if matches!(
                failed.as_slice(),
                [(
                    Some(FailedReplica {
                        index: 2,
                        id: ReplicaId::Host(_)
                    }),
                    ConfigStoreError::Dev(_)
                )]
            )
        ));
        host.clear_faults();

        assert_eq!(mirror.seqno(), 2);
        assert_eq!(mirror.current().array_name, "host-commit-fail-v2");
        let host_best = drive(&mut ex, {
            let h = host.clone();
            async move { read_best(&h, Some(&array_guid)).await }
        })
        .unwrap()
        .unwrap();
        assert_eq!(host_best.seqno, 1);

        // Next update brings all 3 replicas (including host!) directly to seqno 3.
        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let seq3 = drive(&mut ex, async move {
            r.update(|m| {
                m.members
                    .iter_mut()
                    .find(|mm| mm.part_uuid == d0_guid)
                    .unwrap()
                    .usable_bytes = USABLE_LEN - 4096;
            })
            .await
        })
        .expect("follow-up update succeeds");
        assert_eq!(seq3, 3);
        drop(m_rc);

        let (reloaded, rep) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
            .expect("full reload after host commit fail");
        assert_eq!(rep.adopted_seqno, 3);
        assert!(rep.repropagated.is_empty());
        assert_eq!(reloaded.current().array_name, "host-commit-fail-v2");
        assert_eq!(
            reloaded.current().member(d0_guid).unwrap().usable_bytes,
            USABLE_LEN - 4096
        );
    }

    // --- Subtest D: ALL replicas fail write_at -> Aborted ---
    {
        let seed = _seed.derived(4);
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_config_devs(seed, 2, "disk-d");
        let host = make_host_dev(seed, "host-d");
        let meta = on_disk_doc(seed, 1, 1);
        let disk_ids = disk_meta_ids(&meta);
        let array_guid = meta.array_guid;
        let init_name = meta.array_name.clone();

        let mirror = drive(
            &mut ex,
            ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
        )
        .unwrap();

        for d in &p_devs {
            d.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
        }
        host.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });

        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| {
                m.array_name = PoolName::new("all-failed").expect("valid pool name")
            })
            .await
        });
        let mirror = m_rc.into_inner();
        assert!(matches!(
            res,
            ConfigUpdateOutcome::Aborted { ref failed } if failed.len() == 3
        ));
        for d in &p_devs {
            d.clear_faults();
        }
        host.clear_faults();

        assert_eq!(mirror.seqno(), 1);
        assert_eq!(mirror.next_seqno(), 3);
        assert_eq!(mirror.current().array_name, init_name);

        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let seq3 = drive(&mut ex, async move {
            r.update(|m| {
                m.array_name = PoolName::new("clean-after-all-fail").expect("valid pool name")
            })
            .await
        })
        .expect("subsequent update succeeds at seqno 3");
        assert_eq!(seq3, 3);
        drop(m_rc);

        let (reloaded, rep) =
            assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid).unwrap();
        assert_eq!(rep.adopted_seqno, 3);
        assert_eq!(reloaded.current().array_name, "clean-after-all-fail");
    }

    // --- Subtest E: Mixed transient on p0 + fatal on p1 prefers fatal index 1 ---
    {
        let seed = _seed.derived(5);
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_config_devs(seed, 3, "disk-e");
        let host = make_host_dev(seed, "host-e");
        let meta = on_disk_doc(seed, 1, 2);
        let disk_ids = disk_meta_ids(&meta);
        let array_guid = meta.array_guid;
        let p1_guid = meta.members[1].part_uuid;

        let mirror = drive(
            &mut ex,
            ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
        )
        .unwrap();

        p_devs[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
        p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });

        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| {
                m.array_name = PoolName::new("mixed-err").expect("valid pool name")
            })
            .await
        });
        let mut mirror = m_rc.into_inner();
        match res {
            ConfigUpdateOutcome::Committed {
                seqno: 2,
                durable_replicas: 2,
                ref failed,
                ..
            } => {
                assert_eq!(failed.len(), 2, "must report BOTH failed peers: {failed:?}");
                assert!(matches!(
                    &failed[0],
                    (
                        Some(FailedReplica {
                            index: 0,
                            id: ReplicaId::Disk(_)
                        }),
                        ConfigStoreError::Dev(e)
                    ) if !e.is_fatal()
                ));
                assert!(matches!(
                    &failed[1],
                    (
                        Some(FailedReplica {
                            index: 1,
                            id: ReplicaId::Disk(_)
                        }),
                        ConfigStoreError::Dev(e)
                    ) if e.is_fatal()
                ));
                assert!(matches!(
                    res.into_strict_result(),
                    Err(ConfigStoreError::Dev(e)) if e.is_fatal()
                ));
            }
            other => panic!("expected Committed with both failed disks, got {other:?}"),
        }
        p_devs[0].clear_faults();
        p_devs[1].clear_faults();

        assert_eq!(mirror.seqno(), 2);

        // Drop dead p1 and mark it Failed on [p0, p2, host] -> p0 advances to 3, p1 ignored!
        mirror.retain_replicas(|i| i != 1);
        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let seq3 = drive(&mut ex, async move {
            r.update(|m| {
                m.array_name = PoolName::new("after-mixed-drop").expect("valid pool name");
                m.members
                    .iter_mut()
                    .find(|mm| mm.part_uuid == p1_guid)
                    .unwrap()
                    .state = MemberState::Failed;
            })
            .await
        })
        .expect("follow-up update on [p0, p2, host]");
        assert_eq!(seq3, 3);
        drop(m_rc);

        let (reloaded, rep) =
            assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid).unwrap();
        assert_eq!(rep.adopted_seqno, 3);
        assert!(rep.repropagated.is_empty());
        assert_eq!(reloaded.current().array_name, "after-mixed-drop");
    }
}
