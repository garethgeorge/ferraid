//! Deterministic simulation & chaos tests for 2PC config mirroring
//! (`ConfigMirror<D>`, `ConfigPage`, `ArrayMeta`, and zero-byte-diff proofs).
//!
//! Covers:
//! 1. All 11 rows of the 2PC failure-resolution matrix explicitly.
//! 2. Exhaustive power-cut crash-point sweeps across Phase 1 & Phase 2 for
//!    `P ∈ {1, 2, 3}` 8 KiB config-replica `SimDev`s + host 8 KiB `SimDev`
//!    (including vanish-`p0` + survivor commit + `p0` return).
//! 3. OS-snapshot rollback (`SimDev::snapshot` / `restore`) at `S` vs
//!    `S+1`/`S+3`, colliding equal-`seqno` edits (disk-authoritative), and
//!    cross-`seqno` lineage forks (single-step, multi-step within
//!    `MAX_LINEAGE_ENTRIES` ring, beyond window, member vs host).
//! 4. `P=1` missing-parity degraded boot from a host replica (both steady-state
//!    and Phase-2 vanished-parity tentative roll-forward).
//! 5. Corrupt host-replica detection and repair during `roll_forward`.
//! 6. Multi-seed randomized 2PC chaos fuzzer (`ChaCha8Rng`, 64 seeds).
//! 7. Zero-byte-diff proof on `ConfigPlacement::All` Partition 1 payloads
//!    (sliced from unified disks via `SimDev::slice`), `ConfigPlacement::Parity`,
//!    and `ConfigPlacement::Host` whole data + parity disks.

use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError};
use ferraid_core::config_store::{
    AssembleReport, CommitPhase, ConfigMirror, ConfigStoreError, ConfigUpdateOutcome,
    FailedReplica, ReplicaId, canonical_meta_hash, read_best, read_best_with_slot, read_both_slots,
    write_slot,
};
use ferraid_core::format::config_page::{
    CONFIG_MIN_BYTES, SlotInspectStatus, inspect_config_device,
};
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Hash128,
    MAX_LINEAGE_ENTRIES, MemberMeta, MemberState, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_sim::testkit::{
    SimMirror, arm_write_trap, clear_write_trap, drive, make_meta_uuid, make_payload_uuid,
    make_pool_guid,
};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;

const PAGE: u64 = PAGE_SIZE as u64;
/// Unified 2-slot v2 config container size: 2 pages = 8 KiB.
const CONFIG_BYTES: u64 = 2 * PAGE;
/// Logical usable size of each data & parity Partition 1 in sim tests.
const USABLE_LEN: u64 = 128 * 1024;
const GRANULE: u64 = 4096;
const REGION: u64 = 16384;

const _: () = assert!(CONFIG_BYTES == CONFIG_MIN_BYTES);

fn doc_with_placement(
    seed: u64,
    n_data: usize,
    n_parity: usize,
    placement: ConfigPlacement,
) -> ArrayMeta {
    let mut members = Vec::with_capacity(n_data + n_parity);
    for i in 0..n_data {
        let has_config = matches!(placement, ConfigPlacement::All);
        members.push(MemberMeta::new_data(
            make_payload_uuid(0xD0, i as u8, seed),
            DataSlot::new(i as u8).expect("valid data slot"),
            MemberState::Ok,
            USABLE_LEN,
            has_config.then(|| make_meta_uuid(0xF0, i as u8, seed)),
        ));
    }
    for j in 0..n_parity {
        let has_config = matches!(placement, ConfigPlacement::All | ConfigPlacement::Parity);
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
        ConfigPlacement::All => "all",
        ConfigPlacement::Parity => "par",
        ConfigPlacement::Host => "host",
    };
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        array_guid: make_pool_guid(0xAA ^ (placement as u8), 0, seed),
        array_name: PoolName::new(format!("{prefix}-{seed}")).expect("valid pool name"),
        granule_size: GRANULE,
        region_size: REGION,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: 0,
        config_placement: placement,
        members,
        lineage: vec![],
    }
}

fn all_doc(seed: u64, n_data: usize, n_parity: usize) -> ArrayMeta {
    doc_with_placement(seed, n_data, n_parity, ConfigPlacement::All)
}

fn parity_doc(seed: u64, n_data: usize, n_parity: usize) -> ArrayMeta {
    doc_with_placement(seed, n_data, n_parity, ConfigPlacement::Parity)
}

fn host_doc(seed: u64, n_data: usize, n_parity: usize) -> ArrayMeta {
    doc_with_placement(seed, n_data, n_parity, ConfigPlacement::Host)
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

fn strip_lineage(mut m: ArrayMeta) -> ArrayMeta {
    m.lineage.clear();
    m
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
// 1. All 11 Rows of the 2PC Failure-Resolution Matrix
// ============================================================================

/// Row 1: Clean steady state — all replicas hold Committed(S, H_S); assemble
/// adopts S with zero writes in roll_forward().
#[test]
fn matrix_row_01_clean_steady_state() {
    let _seed = sim_test_seed("matrix_row_01_clean_steady_state");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = all_doc(seed, 1, 1);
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

    // Phase 1 (`read_agree`) issues zero writes AND zero flushes.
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

    // Full `assemble` (`read_agree` + `roll_forward`) issues zero page writes
    // and leaves durable snapshots byte-identical while allowing the
    // warm-restart durability `flush()` barrier.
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
    assert!(!report.tentative_discarded);
    assert!(!report.tentative_rolled_forward);
    assert_eq!(assembled.current().array_name, "steady-v2");
}

/// Row 2: Phase 1 crash, all members of meta_S present — subset holds
/// Tentative(S+1, H_A) + Committed(S), rest hold Committed(S), zero hold
/// Committed(S+1). Discard Tentative(S+1), adopt Committed(S), and
/// roll_forward() scrubs lingering Tentative slots cleanly.
#[test]
fn matrix_row_02_phase1_crash_all_members_present_discards_tentative() {
    let _seed = sim_test_seed("matrix_row_02_phase1_crash_all_members_present_discards_tentative");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = all_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .expect("format");

    // Fail host Phase-1 write AFTER both p0 and p1 flushed Phase 1 Tentative(2).
    host.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    let m_rc = SimMirror::new(mirror);
    let m_ref = m_rc.clone();
    let res = drive(&mut ex, async move {
        m_ref
            .update(|m| m.array_name = PoolName::new("aborted-p1").expect("valid pool name"))
            .await
    });
    assert!(
        matches!(
            res,
            Err(ConfigStoreError::Dev(DevError::Io {
                transient: false,
                ..
            }))
        ),
        "Phase 1 must fail when host write fails: {res:?}"
    );
    drop(m_rc);
    host.clear_faults();

    // Stage a durable Tentative(2) on host's non-live slot too so we verify
    // scrubbing of host's Tentative slot alongside disk Tentative slots.
    let p0_slots = drive(&mut ex, {
        let d = p_devs[0].clone();
        async move { read_both_slots(&d, Some(&array_guid)).await }
    })
    .unwrap();
    let tent_doc = p0_slots
        .iter()
        .flatten()
        .find(|d| d.phase == CommitPhase::Tentative)
        .expect("p0 holds Tentative(2)")
        .clone();
    assert_eq!(tent_doc.seqno, 2);

    let (_, host_live_slot) = drive(&mut ex, {
        let h = host.clone();
        async move { read_best_with_slot(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    let host_tent_slot = 1 - host_live_slot;
    drive(&mut ex, {
        let h = host.clone();
        let meta_clone = tent_doc.meta.clone();
        async move {
            write_slot(
                &h,
                host_tent_slot,
                tent_doc.seqno,
                tent_doc.epoch + 1,
                CommitPhase::Tentative,
                tent_doc.parent_hash,
                &meta_clone,
            )
            .await
        }
    })
    .unwrap();

    // All members of meta_1 (d0 & p0 -> p_devs[0..2]) are present and none reached Committed(2).
    let (assembled, report) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
        .expect("Row 2 discard must succeed");
    assert_eq!(report.adopted_seqno, 1);
    assert!(report.tentative_discarded);
    assert!(!report.tentative_rolled_forward);
    assert_eq!(assembled.current().array_name, format!("all-{seed}"));

    // Every replica's discarded Tentative(2) slot must be scrubbed clean.
    for (label, dev) in [("p0", &p_devs[0]), ("p1", &p_devs[1]), ("host", &host)] {
        let slots = drive(&mut ex, {
            let d = dev.clone();
            async move { read_both_slots(&d, Some(&array_guid)).await }
        })
        .unwrap();
        assert!(
            slots
                .iter()
                .flatten()
                .all(|d| d.phase == CommitPhase::Committed && d.seqno == 1),
            "{label}: expected all valid slots scrubbed to Committed(1), got {slots:?}"
        );
    }

    // Next update must allocate past discarded seqno 2 and commit cleanly everywhere.
    let m_rc = SimMirror::new(assembled);
    let m_ref = m_rc.clone();
    let next_s = drive(&mut ex, async move {
        m_ref
            .update(|m| {
                m.array_name = PoolName::new("clean-after-discard").expect("valid pool name")
            })
            .await
    })
    .expect("follow-up update");
    assert_eq!(next_s, 3);
}

/// Row 3: Phase 1 crash, p0 vanishes holding Tentative(S+1, H_A) + Committed(S);
/// survivors {p1, host} boot and commit DIFFERENT Committed(S+1, H_B); p0 returns.
/// Committed(S+1, H_B) strictly outranks Tentative(<= S+1) -> zero false Diverged!
#[test]
fn matrix_row_03_phase1_vanish_survivors_commit_different_return_no_diverged() {
    let _seed =
        sim_test_seed("matrix_row_03_phase1_vanish_survivors_commit_different_return_no_diverged");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = all_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .expect("format");

    // Fault p1 on Write during Phase 1 so ONLY p0 gets Tentative(2, "branch-A").
    p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    let m_rc = SimMirror::new(mirror);
    let m_ref = m_rc.clone();
    assert!(
        drive(&mut ex, async move {
            m_ref
                .update(|m| m.array_name = PoolName::new("branch-A").expect("valid pool name"))
                .await
        })
        .is_err()
    );
    drop(m_rc);
    p_devs[1].clear_faults();

    // Verify p0 has Tentative(2, "branch-A") + Committed(1), while p1 & host have Committed(1).
    let p0_slots = drive(&mut ex, {
        let d = p_devs[0].clone();
        async move { read_both_slots(&d, Some(&array_guid)).await }
    })
    .unwrap();
    assert!(
        p0_slots
            .iter()
            .flatten()
            .any(|d| d.phase == CommitPhase::Tentative && d.seqno == 2)
    );

    // p0 vanishes! Survivors {p1, host} boot (seeing only Committed(1)) and commit
    // DIFFERENT doc "branch-B" at seqno 2!
    let (surv, _) = assemble_host(&mut ex, &p_devs[1..2], &disk_ids[1..2], &host, array_guid)
        .expect("survivors assemble");
    assert_eq!(surv.seqno(), 1);
    let s_rc = SimMirror::new(surv);
    let s_ref = s_rc.clone();
    let s2 = drive(&mut ex, async move {
        s_ref
            .update(|m| m.array_name = PoolName::new("branch-B").expect("valid pool name"))
            .await
    })
    .expect("survivors commit branch-B at seqno 2");
    assert_eq!(s2, 2);
    drop(s_rc);

    // p0 returns holding Tentative(2, "branch-A") + Committed(1)!
    // Row 3: Committed(2, "branch-B") strictly outranks Tentative(2, "branch-A")!
    let (rejoined, report) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
        .expect("Row 3 MUST NOT return Diverged");
    assert_eq!(report.adopted_seqno, 2);
    assert_eq!(rejoined.current().array_name, "branch-B");
    assert_eq!(
        report.repropagated,
        vec![0],
        "p0 rolled forward to branch-B"
    );

    let p0_best = drive(&mut ex, {
        let d = p_devs[0].clone();
        async move { read_best(&d, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!(p0_best.phase, CommitPhase::Committed);
    assert_eq!(p0_best.seqno, 2);
    assert_eq!(p0_best.meta.array_name, "branch-B");
}

/// Row 4: Phase 2 crash — Committed(S+1) visible on >= 1 replica (p0), while
/// {p1, host} hold Tentative(S+1) + Committed(S). Assemble adopts Committed(S+1)
/// and roll_forward() promotes {p1, host} into `1 - committed_slot`.
#[test]
fn matrix_row_04_phase2_crash_visible_committed_promotes_peers() {
    let _seed = sim_test_seed("matrix_row_04_phase2_crash_visible_committed_promotes_peers");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = all_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .expect("format");

    // Let Phase 1 complete on p0, p1, host, and let Phase 2 commit on p0, then
    // fail p1's Phase-2 commit write (2nd write after Phase-1 Tentative) AND host's Phase-2 commit write.
    p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
    p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    host.push_fault(OpKind::Write, FaultAction::DelaySteps(0));
    host.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });

    let m_rc = SimMirror::new(mirror);
    let m_ref = m_rc.clone();
    assert!(
        drive(&mut ex, async move {
            m_ref
                .update(|m| {
                    m.array_name = PoolName::new("phase2-partial").expect("valid pool name")
                })
                .await
        })
        .is_err()
    );
    drop(m_rc);
    p_devs[1].clear_faults();
    host.clear_faults();

    // Confirm state: p0 has Committed(2), p1 has Tentative(2) + Committed(1),
    // host has Tentative(2) + Committed(1).
    let p0_best = drive(&mut ex, {
        let d = p_devs[0].clone();
        async move { read_best(&d, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!((p0_best.phase, p0_best.seqno), (CommitPhase::Committed, 2));
    let p1_best = drive(&mut ex, {
        let d = p_devs[1].clone();
        async move { read_best(&d, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!((p1_best.phase, p1_best.seqno), (CommitPhase::Committed, 1));
    let host_slots = drive(&mut ex, {
        let h = host.clone();
        async move { read_both_slots(&h, Some(&array_guid)).await }
    })
    .unwrap();
    assert!(
        host_slots
            .iter()
            .flatten()
            .any(|d| d.phase == CommitPhase::Committed && d.seqno == 1)
    );
    assert!(
        host_slots
            .iter()
            .flatten()
            .any(|d| d.phase == CommitPhase::Tentative && d.seqno == 2)
    );

    // Assemble adopts Committed(2) and promotes p1 (idx 1) + host (idx 2).
    let (assembled, report) =
        assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid).expect("Row 4 assemble");
    assert_eq!(report.adopted_seqno, 2);
    assert_eq!(report.repropagated, vec![1, 2]);
    assert!(report.torn_adopted);
    assert_eq!(assembled.current().array_name, "phase2-partial");
    let host_slots = drive(&mut ex, {
        let h = host.clone();
        async move { read_both_slots(&h, Some(&array_guid)).await }
    })
    .unwrap();
    assert!(
        host_slots
            .iter()
            .flatten()
            .all(|d| d.phase == CommitPhase::Committed)
    );
    let host_best = drive(&mut ex, {
        let h = host.clone();
        async move { read_best(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!(
        (host_best.phase, host_best.seqno),
        (CommitPhase::Committed, 2)
    );
}

/// Row 5: Phase 2 crash where p0 flipped to Committed(S+1, H_A) and VANISHED
/// before {p1, host} flipped. Present {p1, host} hold Tentative(S+1, H_A) +
/// Committed(S), and p0 is absent -> roll Tentative(S+1, H_A) forward so p0
/// agrees when it later returns!
#[test]
fn matrix_row_05_phase2_vanished_committer_rolls_tentative_forward() {
    let _seed = sim_test_seed("matrix_row_05_phase2_vanished_committer_rolls_tentative_forward");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = all_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .expect("format");

    // p0 flips to Committed(2, "p2-vanish"), crash stops before p1 and host flip.
    p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
    p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    host.push_fault(OpKind::Write, FaultAction::DelaySteps(0));
    host.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    let m_rc = SimMirror::new(mirror);
    let m_ref = m_rc.clone();
    assert!(
        drive(&mut ex, async move {
            m_ref
                .update(|m| m.array_name = PoolName::new("p2-vanish").expect("valid pool name"))
                .await
        })
        .is_err()
    );
    drop(m_rc);
    p_devs[1].clear_faults();
    host.clear_faults();

    // p0 VANISHES! Only {p1, host} assemble.
    let (assembled, report) =
        assemble_host(&mut ex, &p_devs[1..2], &disk_ids[1..2], &host, array_guid)
            .expect("Row 5 roll-forward");
    assert_eq!(report.adopted_seqno, 2);
    assert!(report.tentative_rolled_forward);
    assert!(!report.tentative_discarded);
    assert_eq!(report.repropagated, vec![0, 1]);
    assert_eq!(assembled.current().array_name, "p2-vanish");
    let host_best = drive(&mut ex, {
        let h = host.clone();
        async move { read_best(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!(
        (host_best.phase, host_best.seqno),
        (CommitPhase::Committed, 2)
    );
    drop(assembled);

    // Now p0 returns holding Committed(2, "p2-vanish"): all replicas agree cleanly!
    let (rejoined, rep2) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
        .expect("returning p0 agrees cleanly");
    assert_eq!(rep2.adopted_seqno, 2);
    assert!(rep2.repropagated.is_empty());
    assert_eq!(rejoined.current().array_name, "p2-vanish");
}

/// Row 6: Phase 1 crash where p1 vanished before receiving Tentative(S+1, H_A)
/// (only p0 got Tentative(S+1, H_A)); p1 is absent at boot -> rolls Tentative
/// forward to Committed(S+1, H_A), and when p1 later returns at Committed(S),
/// p1 rolls forward monotonically.
#[test]
fn matrix_row_06_phase1_vanished_peer_rolls_tentative_forward_monotonically() {
    let _seed =
        sim_test_seed("matrix_row_06_phase1_vanished_peer_rolls_tentative_forward_monotonically");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = all_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .expect("format");

    // p0 gets Tentative(2) while p1 fails in Phase 1 (stays at Committed(1)).
    // Then pretend p1 is the one that vanished (only p0 is present at boot!).
    p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    let m_rc = SimMirror::new(mirror);
    let m_ref = m_rc.clone();
    assert!(
        drive(&mut ex, async move {
            m_ref
                .update(|m| {
                    m.array_name = PoolName::new("p1-vanish-roll").expect("valid pool name")
                })
                .await
        })
        .is_err()
    );
    drop(m_rc);
    p_devs[1].clear_faults();

    // Only p0 + host are present (p1 is absent!).
    let (assembled, report) =
        assemble_host(&mut ex, &p_devs[0..1], &disk_ids[0..1], &host, array_guid)
            .expect("Row 6 roll-forward");
    assert_eq!(report.adopted_seqno, 2);
    assert!(report.tentative_rolled_forward);
    assert_eq!(assembled.current().array_name, "p1-vanish-roll");
    drop(assembled);

    // Later p1 returns holding Committed(1): rolls forward cleanly to Committed(2)!
    let (rejoined, rep2) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
        .expect("p1 returns and rolls forward");
    assert_eq!(rep2.adopted_seqno, 2);
    assert_eq!(rep2.repropagated, vec![1]);
    assert_eq!(rejoined.current().array_name, "p1-vanish-roll");
}

/// Row 7: Stale HostReplica (OS VM snapshot rollback: host.seqno < member.seqno)
/// at S+1 and S+3 -> MemberDisk wins after lineage check and roll_forward()
/// overwrites stale HostReplica.
#[test]
fn matrix_row_07_stale_host_os_snapshot_rollback() {
    let _seed = sim_test_seed("matrix_row_07_stale_host_os_snapshot_rollback");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = all_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .expect("format");
    let snap_s1 = host.snapshot();

    // Advance by +1 (S=2), restore OS snapshot at S=1 -> MemberDisk wins!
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
    let host_best = drive(&mut ex, {
        let h = host.clone();
        async move { read_best(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!(host_best.seqno, 1);

    let (assembled, rep) =
        assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid).expect("Row 7 S+1");
    assert_eq!(rep.adopted_seqno, 2);
    assert_eq!(rep.repropagated, vec![2]);
    let host_best = drive(&mut ex, {
        let h = host.clone();
        async move { read_best(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!(host_best.seqno, 2);
    assert_eq!(host_best.meta.array_name, "v2");

    // Advance by +3 more (S=5), restore OS snapshot at S=1 -> MemberDisk wins!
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
    let host_best = drive(&mut ex, {
        let h = host.clone();
        async move { read_best(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!(host_best.seqno, 1);

    let (assembled, rep) =
        assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid).expect("Row 7 S+4");
    assert_eq!(rep.adopted_seqno, 5);
    assert_eq!(rep.repropagated, vec![2]);
    assert_eq!(assembled.current().array_name, "v5");
    let host_best = drive(&mut ex, {
        let h = host.clone();
        async move { read_best(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!(host_best.seqno, 5);
}

/// Row 8: Equal-seqno MemberDisk vs divergent HostReplica (OS rollback +
/// colliding edit). MemberDisk always wins & overwrites HostReplica.
#[test]
fn matrix_row_08_equal_seqno_member_vs_divergent_host() {
    let _seed = sim_test_seed("matrix_row_08_equal_seqno_member_vs_divergent_host");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = all_doc(seed, 1, 1);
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

    // OS rolls back to S=1 and commits a colliding edit at seqno 2 ("host-edit")
    // without member disks attached (e.g. degraded host-only edit after snapshot restore).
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

    // MemberDisk always wins & overwrites divergent HostReplica!
    let (assembled, rep) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
        .expect("Row 8: MemberDisk wins");
    assert_eq!(rep.adopted_seqno, 2);
    assert_eq!(rep.repropagated, vec![2]);
    assert_eq!(assembled.current().array_name, "disk-truth");

    let host_best = drive(&mut ex, {
        let h = host.clone();
        async move { read_best(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!(host_best.meta.array_name, "disk-truth");
    for d in &p_devs {
        let best = drive(&mut ex, {
            let dev = d.clone();
            async move { read_best(&dev, Some(&array_guid)).await }
        })
        .unwrap()
        .unwrap();
        assert_eq!(best.meta.array_name, "disk-truth");
    }
}

/// Row 9: True split-brain — two MemberDisks diverge at equal Committed seqno
/// -> hard error `ConfigStoreError::Diverged { seqno }` with ZERO writes.
#[test]
fn matrix_row_09_split_brain_member_disks_diverged() {
    let _seed = sim_test_seed("matrix_row_09_split_brain_member_disks_diverged");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = all_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .unwrap();

    // Independent partitions mutate p0 vs p1 at seqno 2.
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
        matches!(res, Err(ConfigStoreError::Diverged { seqno: 2 })),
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

/// Row 10: Cross-seqno lineage fork detection:
/// - Single-step fork: MemberDisk A at Committed(2, H_B) vs MemberDisk B at
///   Committed(3, parent=H_A != H_B) -> `LineageDiverged { older_seq: 2, newer_seq: 3 }`.
/// - Multi-step fork within `MAX_LINEAGE_ENTRIES` ring: `1 -> 2A -> 3A` vs
///   `1 -> 2B -> 3B -> 4B -> 5B` -> `LineageDiverged { older_seq: 3, newer_seq: 5 }`.
/// - Older MemberDisk vs newer forked HostReplica -> `LineageDiverged`.
/// - Older forked HostReplica vs newer MemberDisk -> warns & MemberDisk wins.
/// - Valid stale MemberDisk outside `MAX_LINEAGE_ENTRIES` window -> rolls forward cleanly.
#[test]
fn matrix_row_10_cross_seqno_lineage_forks_and_window() {
    let _seed = sim_test_seed("matrix_row_10_cross_seqno_lineage_forks_and_window");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let meta = all_doc(seed, 1, 1);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;

    // --- Part A: Single-step & Multi-step MemberDisk forks ---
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
        // p0 commits 2_A; p1 commits 2_B -> 3_B.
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

        // Single-step fork: p0=2A vs p1=3B (parent=2B != 2A).
        let res = read_agree_disks(&mut ex, &p_devs, &disk_ids, array_guid);
        assert!(
            matches!(
                res,
                Err(ConfigStoreError::LineageDiverged {
                    older_seq: 2,
                    newer_seq: 3
                })
            ),
            "expected LineageDiverged {{ older_seq: 2, newer_seq: 3 }}, got {:?}",
            res.err()
        );

        // Multi-step fork: p0 advances to 3A, p1 advances to 4B -> 5B.
        let r = ma.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = PoolName::new("3A").expect("valid pool name"))
                .await
        })
        .unwrap();
        let r = mb.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = PoolName::new("4B").expect("valid pool name"))
                .await
        })
        .unwrap();
        let r = mb.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = PoolName::new("5B").expect("valid pool name"))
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
                    older_seq: 3,
                    newer_seq: 5
                })
            ),
            "expected multi-step LineageDiverged {{ older_seq: 3, newer_seq: 5 }}, got {:?}",
            res.err()
        );
    }

    // --- Part B: Older MemberDisk vs newer forked HostReplica -> LineageDiverged;
    //     Older forked HostReplica vs newer MemberDisk -> MemberDisk wins! ---
    {
        let p_devs = make_config_devs(seed ^ 1, 2, "disk-b");
        let host = make_host_dev(seed ^ 1, "host-b");
        drive(
            &mut ex,
            ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta.clone()),
        )
        .unwrap();
        let snap_s1 = host.snapshot();

        // Disks advance to 2_M.
        let md = SimMirror::new(read_agree_disks(&mut ex, &p_devs, &disk_ids, array_guid).unwrap());
        let r = md.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = PoolName::new("2M").expect("valid pool name"))
                .await
        })
        .unwrap();

        // Host rolls back to S=1 and independently advances 2_H -> 3_H.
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

        // Older MemberDisk(2M) vs newer forked HostReplica(3H) MUST return LineageDiverged!
        let res = read_agree_host(&mut ex, &p_devs, &disk_ids, &host, array_guid);
        assert!(
            matches!(
                res,
                Err(ConfigStoreError::LineageDiverged {
                    older_seq: 2,
                    newer_seq: 3
                })
            ),
            "forked higher-seqno host must NOT steamroll MemberDisk; got {:?}",
            res.err()
        );

        // Now advance MemberDisks further to 3M -> 4M (MemberDisk is newer, HostReplica
        // at 3H is older forked OS-snapshot branch) -> MemberDisk wins & repairs host!
        for name in ["3M", "4M"] {
            let r = md.clone();
            drive(&mut ex, async move {
                r.update(|m| m.array_name = PoolName::new(name).expect("valid pool name"))
                    .await
            })
            .unwrap();
        }
        drop(md);

        let (assembled, rep) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
            .expect("newer MemberDisk must override older forked HostReplica");
        assert_eq!(rep.adopted_seqno, 4);
        assert_eq!(rep.repropagated, vec![2]);
        assert_eq!(assembled.current().array_name, "4M");
        let host_best = drive(&mut ex, {
            let h = host.clone();
            async move { read_best(&h, Some(&array_guid)).await }
        })
        .unwrap()
        .unwrap();
        assert_eq!(host_best.meta.array_name, "4M");
    }

    // --- Part C: Valid stale MemberDisk older than MAX_LINEAGE_ENTRIES window rolls forward ---
    {
        let p_devs = make_config_devs(seed ^ 2, 2, "disk-c");
        let host = make_host_dev(seed ^ 2, "host-c");
        let mut m = drive(
            &mut ex,
            ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
        )
        .unwrap();
        // Drop p1 (index 1) at seqno 1, advance p0 + host by 11 commits (to seqno 12;
        // MAX_LINEAGE_ENTRIES = 4 retains 8..=11).
        m.retain_replicas(|i| i != 1);
        let m_rc = SimMirror::new(m);
        for k in 2..=12u64 {
            let r = m_rc.clone();
            drive(&mut ex, async move {
                r.update(|doc| {
                    doc.array_name = PoolName::new(format!("seq-{k}")).expect("valid pool name")
                })
                .await
            })
            .unwrap();
        }
        assert_eq!(m_rc.current().lineage.len(), MAX_LINEAGE_ENTRIES);
        assert_eq!(
            m_rc.current().lineage[0].seqno,
            12 - MAX_LINEAGE_ENTRIES as u64
        );
        drop(m_rc);

        let (assembled, rep) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
            .expect("stale disk older than lineage window rolls forward cleanly");
        assert_eq!(rep.adopted_seqno, 12);
        assert_eq!(rep.repropagated, vec![1]);
        assert_eq!(assembled.current().array_name, "seq-12");
    }
}

/// Row 11: Missing parity/member replicas on degraded boot — zero disk replicas
/// present, HostReplica holds Committed(S) (and also Phase-2 vanished disks
/// where HostReplica holds Tentative(S+1) + Committed(S)).
#[test]
fn matrix_row_11_p1_missing_parity_boot_from_host_store() {
    let _seed = sim_test_seed("matrix_row_11_p1_missing_parity_boot_from_host_store");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = all_doc(seed, 1, 1);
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

    // All disk config replicas die/vanish; boot from HostReplica alone!
    let (degraded, rep) = assemble_host(&mut ex, &[], &[], &host, array_guid)
        .expect("Row 11: degraded boot from host replica");
    assert_eq!(rep.adopted_seqno, 2);
    assert_eq!(degraded.current().array_name, "p1-live-v2");
    assert!(rep.repropagated.is_empty());
    drop(degraded);

    // Subcase: Phase-2 crash after disk replicas flipped to Committed(3) and vanished
    // before host flipped -> host holds Tentative(3) + Committed(2) and disks are absent ->
    // Row 5 + Row 11 rolls host's Tentative(3) forward to Committed(3)!
    host.push_fault(OpKind::Write, FaultAction::DelaySteps(0));
    host.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    let r = m_rc.clone();
    assert!(
        drive(&mut ex, async move {
            r.update(|m| m.array_name = PoolName::new("p1-phase2-vanish").expect("valid pool name"))
                .await
        })
        .is_err()
    );
    drop(m_rc);
    host.clear_faults();

    let host_slots = drive(&mut ex, {
        let h = host.clone();
        async move { read_both_slots(&h, Some(&array_guid)).await }
    })
    .unwrap();
    assert!(
        host_slots
            .iter()
            .flatten()
            .any(|d| d.phase == CommitPhase::Committed && d.seqno == 2)
    );
    assert!(
        host_slots
            .iter()
            .flatten()
            .any(|d| d.phase == CommitPhase::Tentative && d.seqno == 3)
    );

    let (degraded, rep) = assemble_host(&mut ex, &[], &[], &host, array_guid)
        .expect("Row 11+5: host rolls Tentative(3) forward when disk replicas are absent");
    assert_eq!(rep.adopted_seqno, 3);
    assert!(rep.tentative_rolled_forward);
    assert_eq!(rep.repropagated, vec![0]);
    assert_eq!(degraded.current().array_name, "p1-phase2-vanish");

    let host_slots = drive(&mut ex, {
        let h = host.clone();
        async move { read_both_slots(&h, Some(&array_guid)).await }
    })
    .unwrap();
    assert!(
        host_slots
            .iter()
            .flatten()
            .all(|d| d.phase == CommitPhase::Committed)
    );
    let host_best = drive(&mut ex, {
        let h = host.clone();
        async move { read_best(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!(host_best.seqno, 3);
}

// ============================================================================
// 2. Exhaustive Power-Cut Sweeps Across Phase 1 & Phase 2 (P in {1, 2, 3})
// ============================================================================

#[test]
fn exhaustive_2pc_power_cut_sweeps_p1_p2_p3_with_host_store() {
    let _seed = sim_test_seed("exhaustive_2pc_power_cut_sweeps_p1_p2_p3_with_host_store");
    for n_parity in [1usize, 2, 3] {
        let seed = _seed.derived(n_parity as u64);
        let n_disks = 1 + n_parity;
        let init_meta = all_doc(seed, 1, n_parity);
        let disk_ids = disk_meta_ids(&init_meta);
        let array_guid = init_meta.array_guid;

        let mut next_meta = init_meta.clone();
        next_meta.array_name =
            PoolName::new(format!("sweep-p{n_parity}-next-v2")).expect("valid pool name");

        // Measure total executor steps for one full 2PC update.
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
        assert!(total_steps > 8, "P={n_parity}: expected multi-step 2PC");

        let mut saw_discard = 0usize;
        let mut saw_commit = 0usize;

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

            // Scenario A: Full-set reboot must adopt cleanly (either seqno 1 or 2).
            let (assembled, rep) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
                .unwrap_or_else(|e| panic!("P={n_parity} cut={cut}: full assemble failed: {e}"));

            match rep.adopted_seqno {
                1 => {
                    assert_eq!(
                        strip_lineage(assembled.current()),
                        strip_lineage(init_meta.clone())
                    );
                    saw_discard += 1;
                }
                2 => {
                    assert_eq!(
                        strip_lineage(assembled.current()),
                        strip_lineage(next_meta.clone())
                    );
                    saw_commit += 1;
                }
                s => panic!("P={n_parity} cut={cut}: impossible seqno {s}"),
            }

            // Host + every disk must agree on Committed(adopted_seqno) with zero leftover Tentative!
            for (idx, dev) in p_devs.iter().chain(std::iter::once(&host)).enumerate() {
                let slots = drive(&mut ex, {
                    let d = dev.clone();
                    async move { read_both_slots(&d, Some(&array_guid)).await }
                })
                .unwrap();
                assert!(
                    slots
                        .iter()
                        .flatten()
                        .all(|s| s.phase == CommitPhase::Committed),
                    "P={n_parity} cut={cut} replica={idx}: leftover Tentative slot: {slots:?}"
                );
                let best = drive(&mut ex, {
                    let d = dev.clone();
                    async move { read_best(&d, Some(&array_guid)).await }
                })
                .unwrap()
                .unwrap_or_else(|| panic!("P={n_parity} cut={cut} replica={idx}: missing slot"));
                assert_eq!(best.phase, CommitPhase::Committed);
                assert_eq!(best.seqno, rep.adopted_seqno);
            }
        }
        assert!(
            saw_discard > 0 && saw_commit > 0,
            "P={n_parity}: sweep must span both Phase 1 (discard={saw_discard}) and Phase 2 (commit={saw_commit})"
        );

        // Scenario B: Exhaustive vanish-p0 + survivor commit + p0 return sweep!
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

            // p0 vanishes; surviving replicas {p1.., host} boot and commit a new edit!
            let (surv, _) = assemble_host(&mut ex, &p_devs[1..], &disk_ids[1..], &host, array_guid)
                .unwrap_or_else(|e| {
                    panic!("P={n_parity} vanish cut={cut}: survivor assemble failed: {e}")
                });
            let s_rc = SimMirror::new(surv);
            let sr = s_rc.clone();
            let post_seq = drive(&mut ex, async move {
                sr.update(|m| {
                    m.array_name =
                        PoolName::new(format!("survivor-edit-cut-{cut}")).expect("valid pool name")
                })
                .await
            })
            .unwrap_or_else(|e| {
                panic!("P={n_parity} vanish cut={cut}: survivor commit failed: {e}")
            });
            drop(s_rc);

            // p0 returns! Reassembling ALL replicas MUST succeed cleanly!
            let (rejoined, rep) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
                .unwrap_or_else(|e| {
                    panic!("P={n_parity} vanish cut={cut}: returning p0 hit error: {e}")
                });
            assert_eq!(rep.adopted_seqno, post_seq);
            assert_eq!(
                rejoined.current().array_name,
                format!("survivor-edit-cut-{cut}")
            );
        }
    }
}

// ============================================================================
// 3. Corrupt HostReplica Handling (All repair & Host-only rejection)
// ============================================================================

#[test]
fn corrupt_host_replica_ignored_and_repaired_from_member_disks() {
    let _seed = sim_test_seed("corrupt_host_replica_ignored_and_repaired_from_member_disks");
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 2, "disk");
    let host = make_host_dev(seed, "host");
    let meta = all_doc(seed, 1, 1);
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

    // Tamper 1: corrupt ONLY the live slot holding seqno 2 on host (falls back to seqno 1).
    let (_, live_slot) = drive(&mut ex, {
        let h = host.clone();
        async move { read_best_with_slot(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    drive(&mut ex, {
        let h = host.clone();
        async move {
            let mut raw = AlignedBuf::new(PAGE_SIZE);
            h.read_at((live_slot as u64) * PAGE, &mut raw)
                .await
                .unwrap();
            raw.as_mut_slice()[64] ^= 0xFF;
            h.write_at((live_slot as u64) * PAGE, &raw).await.unwrap();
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

    // Tamper 2: overwrite BOTH slots on host with garbage -> still repaired cleanly from disks.
    drive(&mut ex, {
        let h = host.clone();
        async move {
            let mut raw = AlignedBuf::new(PAGE_SIZE);
            raw.as_mut_slice().fill(0xA5);
            h.write_at(0, &raw).await.unwrap();
            h.write_at(PAGE, &raw).await.unwrap();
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

    // ConfigPlacement::Host with corrupt sole host replica -> NoValidConfig.
    let oa_host = make_host_dev(seed, "oa-host");
    let oa_meta = host_doc(seed, 2, 1);
    let oa_guid = oa_meta.array_guid;
    drive(&mut ex, ConfigMirror::format(host_only(&oa_host), oa_meta)).unwrap();
    drive(&mut ex, {
        let h = oa_host.clone();
        async move {
            let mut raw = AlignedBuf::new(PAGE_SIZE);
            raw.as_mut_slice().fill(0x5A);
            h.write_at(0, &raw).await.unwrap();
            h.write_at(PAGE, &raw).await.unwrap();
            h.flush().await.unwrap();
        }
    });
    let res = drive(&mut ex, async move {
        ConfigMirror::read_agree(host_only(&oa_host), Some(&oa_guid)).await
    });
    assert!(matches!(res, Err(ConfigStoreError::NoValidConfig)));
}

// ============================================================================
// 4. Multi-Seed Randomized 2PC Chaos Fuzzer (64 seeds, All & Host Multi-Host)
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
    assert!(
        agg.disk_and_host_runs > 0,
        "expected non-zero disk_and_host_runs"
    );
    assert!(
        agg.parity_placement_runs > 0,
        "expected non-zero parity_placement_runs"
    );
    assert!(agg.host_only_runs > 0, "expected non-zero host_only_runs");
    assert!(agg.commits > 0, "expected non-zero commits");
    assert!(agg.fault_rounds > 0, "expected non-zero fault_rounds");
    assert!(agg.power_cuts > 0, "expected non-zero power_cuts");
    assert!(agg.os_rollbacks > 0, "expected non-zero os_rollbacks");
    assert!(
        agg.vanish_rejoin_rounds > 0,
        "expected non-zero vanish_rejoin_rounds"
    );
    assert!(
        agg.stale_failed_subsets > 0,
        "expected non-zero stale_failed_subsets"
    );
    assert!(
        agg.member_mutations > 0,
        "expected non-zero member_mutations"
    );
    assert!(agg.chained_faults > 0, "expected non-zero chained_faults");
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
// 5. Zero-Byte-Diff Proof: ConfigPlacement::{All, Parity, Host}
// ============================================================================

#[test]
fn zero_byte_diff_proof_all_parity_and_host_placements() {
    let _seed = sim_test_seed("zero_byte_diff_proof_all_parity_and_host_placements");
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

    // --- Part A: ConfigPlacement::All via SimDev::slice ---
    // Full member disks [d0, d1, p0, p1] have Partition 1 [0..USABLE_LEN) populated
    // with synthetic XFS/data bytes and Partition 2 [USABLE_LEN..USABLE_LEN+CONFIG_BYTES)
    // sliced out for ConfigMirror. Partition 1 MUST see ZERO modified bytes.
    {
        let full_disks: Vec<SimDev> = ["all-d0", "all-d1", "all-p0", "all-p1"]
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
        let host = make_host_dev(seed, "all-host");

        let p1_before: Vec<Vec<u8>> = part1s.iter().map(|d| d.durable_snapshot()).collect();

        let meta = all_doc(seed, 2, 2);
        let disk_ids = disk_meta_ids(&meta);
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
                    doc.array_name = PoolName::new(format!("all-v{k}")).expect("valid pool name")
                })
                .await
            })
            .unwrap();
            assert_eq!(s, k);
        }
        // Crash mid-update #12 and assemble cleanly.
        {
            let r = mirror.clone();
            ex.spawn(async move {
                let _ = r
                    .update(|doc| {
                        doc.array_name = PoolName::new("all-crash-12").expect("valid pool name")
                    })
                    .await;
            });
        }
        for _ in 0..7 {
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

        // ZERO modified bytes on ALL 4 Partition 1 payload slices!
        for (idx, (p1, before)) in part1s.iter().zip(p1_before.iter()).enumerate() {
            assert_eq!(
                &p1.durable_snapshot(),
                before,
                "ConfigPlacement::All touched Partition 1 of member {idx}!"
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

    // --- Part B: ConfigPlacement::Parity ---
    // Data disks [d0, d1] whole disks AND parity [p0, p1] Partition 1 payloads
    // MUST experience ZERO modified bytes.
    {
        let d_whole: Vec<SimDev> = ["par-d0", "par-d1"]
            .into_iter()
            .map(|lbl| {
                let d = SimDev::new(USABLE_LEN, substream(seed, lbl));
                fill_random(&d, USABLE_LEN, &format!("{lbl}-bytes"), &mut ex);
                d
            })
            .collect();
        let p_full: Vec<SimDev> = ["par-p0", "par-p1"]
            .into_iter()
            .map(|lbl| {
                let d = SimDev::new(USABLE_LEN + CONFIG_BYTES, substream(seed, lbl));
                fill_random(&d, USABLE_LEN, &format!("{lbl}-p1"), &mut ex);
                d
            })
            .collect();
        let p_part1s: Vec<SimDev> = p_full
            .iter()
            .map(|d| d.slice(0, USABLE_LEN).unwrap())
            .collect();
        let p_part2s: Vec<SimDev> = p_full
            .iter()
            .map(|d| d.slice(USABLE_LEN, CONFIG_BYTES).unwrap())
            .collect();
        let host = make_host_dev(seed, "par-host");

        let d_before: Vec<Vec<u8>> = d_whole.iter().map(|d| d.durable_snapshot()).collect();
        let p1_before: Vec<Vec<u8>> = p_part1s.iter().map(|d| d.durable_snapshot()).collect();

        let meta = parity_doc(seed, 2, 2);
        let disk_ids = disk_meta_ids(&meta);
        assert_eq!(meta.validate(), Ok(()));
        let array_guid = meta.array_guid;

        let mirror = SimMirror::new(
            drive(
                &mut ex,
                ConfigMirror::format(disk_and_host(&p_part2s, &disk_ids, &host), meta),
            )
            .unwrap(),
        );
        for k in 2..=6u64 {
            let r = mirror.clone();
            drive(&mut ex, async move {
                r.update(|doc| {
                    doc.array_name = PoolName::new(format!("par-v{k}")).expect("valid pool name")
                })
                .await
            })
            .unwrap();
        }
        drop(mirror);

        let (assembled, _) =
            assemble_host(&mut ex, &p_part2s, &disk_ids, &host, array_guid).unwrap();
        assert_eq!(assembled.seqno(), 6);

        for (idx, (d, before)) in d_whole.iter().zip(d_before.iter()).enumerate() {
            assert_eq!(
                &d.durable_snapshot(),
                before,
                "ConfigPlacement::Parity touched data disk {idx}!"
            );
        }
        for (idx, (p1, before)) in p_part1s.iter().zip(p1_before.iter()).enumerate() {
            assert_eq!(
                &p1.durable_snapshot(),
                before,
                "ConfigPlacement::Parity touched parity Partition 1 {idx}!"
            );
        }
    }

    // --- Part C: ConfigPlacement::Host (3 host 8 KiB SimDevs, 0 disk config partitions) ---
    // ALL 4 disks (d0, d1, p0, p1) MUST have ZERO modified bytes across format,
    // 10 2PC updates, crash sweeps, and assemble!
    {
        let member_disks: Vec<SimDev> = ["host-d0", "host-d1", "host-p0", "host-p1"]
            .into_iter()
            .map(|lbl| {
                let d = SimDev::new(USABLE_LEN, substream(seed, lbl));
                fill_random(&d, USABLE_LEN, &format!("{lbl}-bytes"), &mut ex);
                d
            })
            .collect();
        let hosts = make_config_devs(seed, 3, "oa-host");

        let snaps: Vec<Vec<u8>> = member_disks.iter().map(|d| d.durable_snapshot()).collect();

        let meta = host_doc(seed, 2, 2);
        assert_eq!(meta.validate(), Ok(()));
        let array_guid = meta.array_guid;

        let host_replicas: Vec<(SimDev, ReplicaId)> = hosts
            .iter()
            .enumerate()
            .map(|(j, h)| (h.clone(), ReplicaId::Host(j)))
            .collect();

        let mirror = SimMirror::new(
            drive(&mut ex, ConfigMirror::format(host_replicas.clone(), meta)).unwrap(),
        );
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
        // Mid-update crash on Host placement -> discards or commits cleanly across 3 hosts.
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
        for _ in 0..4 {
            ex.step();
        }
        ex.clear_tasks();
        drop(mirror);
        for h in &hosts {
            h.power_cut();
        }

        let (assembled, rep) = drive(&mut ex, async move {
            ConfigMirror::assemble(host_replicas, Some(&array_guid)).await
        })
        .unwrap();
        assert!(assembled.seqno() == 11 || assembled.seqno() == 12);
        for h in &hosts {
            let slots = drive(&mut ex, {
                let dev = h.clone();
                async move { read_both_slots(&dev, Some(&array_guid)).await }
            })
            .unwrap();
            assert!(
                slots
                    .iter()
                    .flatten()
                    .all(|s| s.phase == CommitPhase::Committed)
            );
            let best = drive(&mut ex, {
                let dev = h.clone();
                async move { read_best(&dev, Some(&array_guid)).await }
            })
            .unwrap()
            .unwrap();
            assert_eq!(best.seqno, rep.adopted_seqno);
        }

        // ZERO modified bytes across ALL 4 data & parity disks!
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
    let meta = all_doc(seed, 1, 1);
    let expected_hash = canonical_meta_hash(&meta).unwrap();

    let d = dev.clone();
    let m = meta.clone();
    drive(&mut ex, async move {
        write_slot(&d, 1, 1, 1, CommitPhase::Committed, Hash128::ZERO, &m).await
    })
    .unwrap();
    let h = host.clone();
    let m = meta.clone();
    drive(&mut ex, async move {
        write_slot(&h, 0, 1, 1, CommitPhase::Committed, Hash128::ZERO, &m).await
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
// 6. Phase-2 Partial Failure + Dropped-Disk Retry Lineage Regressions
// ============================================================================

/// Phase-2 partial failure on middle disk `p1` (3 disk replicas + host):
/// - Phase 2 MUST NOT stop early: `p0`, `p2`, and `host` all commit `Committed(2)`.
/// - Mirror RAM state (`seqno`, `current`, `committed_hash`) MUST
///   advance to seqno 2 before returning `Err((Some(FailedReplica { index: 1, .. }), fatal))`.
/// - Dropping `p1` (via `set_replicas`) and running a retry / subsequent update
///   MUST descend from `(2, H2)` (recording both `(1, H1)` and `(2, H2)` in `lineage`)
///   and preserve v2's edit.
#[test]
fn phase2_partial_failure_completes_healthy_replicas_and_retry_avoids_lineage_diverged() {
    let _seed = sim_test_seed(
        "phase2_partial_failure_completes_healthy_replicas_and_retry_avoids_lineage_diverged",
    );
    let seed = _seed.get();
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_config_devs(seed, 3, "disk");
    let host = make_host_dev(seed, "host");
    let meta = all_doc(seed, 1, 2);
    let disk_ids = disk_meta_ids(&meta);
    let array_guid = meta.array_guid;
    let p1_guid = meta.members[2].part_uuid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
    )
    .expect("format");
    let h1 = mirror.committed_hash();

    // Fail `p1` on its 2nd write (Phase-2 commit) while `p0`, `p2`, `host` are healthy.
    p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
    p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });

    let m_rc = SimMirror::new(mirror);
    let r = m_rc.clone();
    let res = drive(&mut ex, async move {
        r.update_reporting_failed(|m| {
            m.array_name = PoolName::new("p2-partial-v2").expect("valid pool name")
        })
        .await
    });
    let mut mirror = m_rc.into_inner();
    match res {
        ConfigUpdateOutcome::Committed {
            seqno: 2,
            durable_replicas: 3,
            ref failed,
            ..
        } => match failed.as_slice() {
            [
                (
                    Some(FailedReplica {
                        index: 1,
                        id: ReplicaId::Disk(_),
                    }),
                    ConfigStoreError::Dev(e),
                ),
            ] => assert!(e.is_fatal()),
            other => panic!("expected fatal Dev error on disk 1, got {other:?}"),
        },
        other => panic!("expected Committed with disk 1 error, got {other:?}"),
    }
    p_devs[1].clear_faults();

    // Healthy replicas BEFORE (`p0`), AFTER (`p2`), and `host` MUST all have Committed(2)!
    let p0_best = drive(&mut ex, {
        let d = p_devs[0].clone();
        async move { read_best(&d, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    let p1_best = drive(&mut ex, {
        let d = p_devs[1].clone();
        async move { read_best(&d, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    let p2_best = drive(&mut ex, {
        let d = p_devs[2].clone();
        async move { read_best(&d, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    let host_best = drive(&mut ex, {
        let h = host.clone();
        async move { read_best(&h, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();

    assert_eq!((p0_best.phase, p0_best.seqno), (CommitPhase::Committed, 2));
    assert_eq!(p0_best.meta.array_name, "p2-partial-v2");
    assert_eq!((p1_best.phase, p1_best.seqno), (CommitPhase::Committed, 1));
    assert_eq!(
        (p2_best.phase, p2_best.seqno),
        (CommitPhase::Committed, 2),
        "Phase 2 must not stop early and leave healthy p2 at Tentative"
    );
    assert_eq!(p2_best.meta.array_name, "p2-partial-v2");
    assert_eq!(
        (host_best.phase, host_best.seqno),
        (CommitPhase::Committed, 2)
    );
    assert_eq!(host_best.meta.array_name, "p2-partial-v2");

    // Mirror RAM state MUST match Committed(2) so retries descend from (2, H2).
    let h2 = p0_best.payload_hash;
    assert_eq!(mirror.seqno(), 2);
    assert_eq!(mirror.next_seqno(), 3);
    assert_eq!(mirror.committed_hash(), h2);
    assert_eq!(mirror.current().array_name, "p2-partial-v2");

    // Drop `p1` via `set_replicas`, then simulate `p0` failing during Phase 1 of the next update.
    mirror.set_replicas(vec![
        (p_devs[0].clone(), ReplicaId::Disk(disk_ids[0])),
        (p_devs[2].clone(), ReplicaId::Disk(disk_ids[2])),
        (host.clone(), ReplicaId::Host(0)),
    ]);
    p_devs[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });

    let m_rc = SimMirror::new(mirror);
    let r = m_rc.clone();
    let res3 = drive(&mut ex, async move {
        r.update_reporting_failed(|m| {
            // Only mark `p1` Failed without touching `array_name` — v2's name MUST survive!
            if let Some(mm) = m.members.iter_mut().find(|mm| mm.part_uuid == p1_guid) {
                mm.state = MemberState::Failed;
            }
        })
        .await
    });
    let mut mirror = m_rc.into_inner();
    assert!(matches!(
        res3,
        ConfigUpdateOutcome::Aborted { ref failed }
            if matches!(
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

    // Drop `p0` too; retry on `[p2, host]` -> commits seqno 4 with lineage [(1, H1), (2, H2)].
    mirror.retain_replicas(|i| i != 0);
    let m_rc = SimMirror::new(mirror);
    let r = m_rc.clone();
    let (seq4, ()) = drive(&mut ex, async move {
        r.update_reporting_failed(|m| {
            if let Some(mm) = m.members.iter_mut().find(|mm| mm.part_uuid == p1_guid) {
                mm.state = MemberState::Failed;
            }
        })
        .await
    })
    .into_strict_result()
    .expect("retry after dropping p1 & p0 succeeds");
    assert_eq!(seq4, 4);
    assert_eq!(m_rc.current().array_name, "p2-partial-v2");
    assert_eq!(
        m_rc.current().member(p1_guid).unwrap().state,
        MemberState::Failed
    );
    assert!(
        m_rc.current()
            .lineage
            .iter()
            .any(|e| e.seqno == 1 && e.blob_hash == h1)
    );
    assert!(
        m_rc.current()
            .lineage
            .iter()
            .any(|e| e.seqno == 2 && e.blob_hash == h2)
    );
    drop(m_rc);

    // Full reload with ALL disks (`p0` at Committed(2), `p1` at Committed(1)+Tentative(2),
    // `p2` & `host` at Committed(4)) MUST succeed with ZERO `LineageDiverged`!
    let (reloaded, report) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
        .expect("full reload after Phase-2 partial failure + dropped-disk retries");
    assert_eq!(report.adopted_seqno, 4);
    assert_eq!(report.repropagated, vec![0, 1]);
    assert_eq!(reloaded.current().array_name, "p2-partial-v2");
    assert_eq!(
        reloaded.current().member(p1_guid).unwrap().state,
        MemberState::Failed
    );
}

/// Additional Phase-2 partial failure edge cases:
/// - Subtest A: First disk (`p0`) fails Phase-2 `write_at`; `p1` & `host` commit;
///   drop `p0`, update, full reload.
/// - Subtest B: `p0` fails Phase-2 `flush()` AFTER `write_at` already landed
///   `Committed(2)` while `p1` fails Phase-2 `write_at` (disk-only);
///   dropping `p0` + updating `p1` + full reload succeeds both with and without `power_cut()`.
/// - Subtest C: `host` fails in Phase 2 after member disks committed;
///   RAM advances to 2 so next update preserves v2 and full reload never diverges.
/// - Subtest D: ALL replicas fail before writing `Committed` in Phase 2 -> RAM
///   does NOT advance (`seqno == 1`), `next_seqno == 3`, and next update succeeds.
/// - Subtest E: Mixed Phase-2 errors (transient on `p0`, fatal on `p1`, `p2 + host`
///   succeed) -> reports fatal `index: 1` so coordinator drops the dead disk immediately.
#[test]
fn phase2_partial_failure_edge_cases_first_disk_flush_host_all_fail_and_priority() {
    let _seed = sim_test_seed(
        "phase2_partial_failure_edge_cases_first_disk_flush_host_all_fail_and_priority",
    );
    // --- Subtest A: First disk `p0` fails Phase-2 write_at; `p1` + `host` commit ---
    {
        let seed = _seed.derived(0);
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_config_devs(seed, 2, "disk-a");
        let host = make_host_dev(seed, "host-a");
        let meta = all_doc(seed, 1, 1);
        let disk_ids = disk_meta_ids(&meta);
        let array_guid = meta.array_guid;
        let p0_guid = meta.members[1].part_uuid;

        let mirror = drive(
            &mut ex,
            ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
        )
        .unwrap();

        p_devs[0].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
        p_devs[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });

        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| {
                m.array_name = PoolName::new("first-disk-p2-fail").expect("valid pool name")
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

        // `p1` and `host` committed seqno 2 and mirror RAM advanced.
        assert_eq!(mirror.seqno(), 2);
        assert_eq!(mirror.current().array_name, "first-disk-p2-fail");
        let host_best = drive(&mut ex, {
            let h = host.clone();
            async move { read_best(&h, Some(&array_guid)).await }
        })
        .unwrap()
        .unwrap();
        assert_eq!(host_best.seqno, 2);

        mirror.retain_replicas(|i| i != 0);
        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let seq3 = drive(&mut ex, async move {
            r.update(|m| {
                m.members
                    .iter_mut()
                    .find(|mm| mm.part_uuid == p0_guid)
                    .unwrap()
                    .state = MemberState::Failed;
            })
            .await
        })
        .expect("follow-up update on surviving p1 + host");
        assert_eq!(seq3, 3);
        drop(m_rc);

        let (reloaded, rep) = assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid)
            .expect("full reload after p0 Phase-2 fail");
        assert_eq!(rep.adopted_seqno, 3);
        assert_eq!(rep.repropagated, vec![0]);
        assert_eq!(reloaded.current().array_name, "first-disk-p2-fail");
        assert_eq!(
            reloaded.current().member(p0_guid).unwrap().state,
            MemberState::Failed
        );
    }

    // --- Subtest B: `p0` fails Phase-2 `flush()` after `write_at`, `p1` fails Phase-2 `write_at` ---
    for power_cut_p0 in [false, true] {
        let seed = _seed.derived(1 + u64::from(power_cut_p0));
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_config_devs(seed, 2, "disk-b");
        let meta = all_doc(seed, 1, 1);
        let disk_ids = disk_meta_ids(&meta);
        let array_guid = meta.array_guid;

        let init_name = meta.array_name.clone();
        let mirror = drive(
            &mut ex,
            ConfigMirror::format(disk_only(&p_devs, &disk_ids), meta),
        )
        .unwrap();

        // Phase 1 issues 1 flush per disk; fail `p0`'s 2nd flush (Phase 2) AFTER `write_at`!
        p_devs[0].push_fault(OpKind::Flush, FaultAction::DelaySteps(0));
        p_devs[0].push_fault(OpKind::Flush, FaultAction::ErrIo { transient: false });
        // Fail `p1`'s 2nd write (Phase-2 `write_at`) transiently.
        p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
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

        // Zero replicas completed `flush()` (`InDoubt`) -> RAM MUST NOT advance,
        // while `next_seqno` stays burned past 2.
        assert_eq!(mirror.seqno(), 1);
        assert_eq!(mirror.next_seqno(), 3);
        assert_eq!(mirror.current().array_name, init_name);

        // Drop dead `p0` and commit seqno 3 on `p1` (descended from seqno 1).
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
            // After power cut, `p0` lost its unflushed `Committed(2)` and falls
            // back to `Committed(1)` (which IS in seqno 3's lineage).
            let (reloaded, rep) = drive(&mut ex, {
                let disks = disk_only(&p_devs, &disk_ids);
                async move { ConfigMirror::assemble(disks, Some(&array_guid)).await }
            })
            .expect("full reload after power cut on InDoubt replica");
            assert_eq!(rep.adopted_seqno, 3);
            assert_eq!(rep.repropagated, vec![0]);
            assert_eq!(reloaded.current().array_name, "after-flush-fail-v3");
        } else {
            // Without power cut, `p0` still holds volatile `Committed(2)` from the
            // InDoubt commit while `p1` committed `Committed(3)` from seqno 1:
            // lineage verification MUST detect the genuine split-brain fork.
            let err = drive(&mut ex, {
                let disks = disk_only(&p_devs, &disk_ids);
                async move { ConfigMirror::assemble(disks, Some(&array_guid)).await }
            })
            .err()
            .expect("warm rejoin of surviving InDoubt(2) against forked Committed(3) must diverge");
            assert!(matches!(
                err,
                ConfigStoreError::LineageDiverged {
                    older_seq: 2,
                    newer_seq: 3
                }
            ));
        }
    }

    // --- Subtest C: `host` fails in Phase 2 after member disks committed ---
    {
        let seed = _seed.derived(3);
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_config_devs(seed, 2, "disk-c");
        let host = make_host_dev(seed, "host-c");
        let meta = all_doc(seed, 1, 1);
        let disk_ids = disk_meta_ids(&meta);
        let array_guid = meta.array_guid;
        let d0_guid = meta.members[0].part_uuid;

        let mirror = drive(
            &mut ex,
            ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
        )
        .unwrap();

        host.push_fault(OpKind::Write, FaultAction::DelaySteps(0));
        host.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| {
                m.array_name = PoolName::new("host-commit-fail-v2").expect("valid pool name")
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
                        index: 2,
                        id: ReplicaId::Host(_)
                    }),
                    ConfigStoreError::Dev(_)
                )]
            )
        ));
        host.clear_faults();

        // Both member disks committed seqno 2 -> RAM MUST advance to 2.
        assert_eq!(mirror.seqno(), 2);
        assert_eq!(mirror.current().array_name, "host-commit-fail-v2");
        let host_best = drive(&mut ex, {
            let h = host.clone();
            async move { read_best(&h, Some(&array_guid)).await }
        })
        .unwrap()
        .unwrap();
        assert_eq!(host_best.seqno, 1);

        // Drop `p0` (leaving `p0` at Committed(2)) and commit a follow-up edit on `p1 + host`.
        mirror.retain_replicas(|i| i != 0);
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
            .expect("full reload after host Phase-2 fail");
        assert_eq!(rep.adopted_seqno, 3);
        assert_eq!(rep.repropagated, vec![0]);
        assert_eq!(reloaded.current().array_name, "host-commit-fail-v2");
        assert_eq!(
            reloaded.current().member(d0_guid).unwrap().usable_bytes,
            USABLE_LEN - 4096
        );
    }

    // --- Subtest D: ALL replicas fail BEFORE writing Committed in Phase 2 ---
    {
        let seed = _seed.derived(4);
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_config_devs(seed, 2, "disk-d");
        let host = make_host_dev(seed, "host-d");
        let meta = all_doc(seed, 1, 1);
        let disk_ids = disk_meta_ids(&meta);
        let array_guid = meta.array_guid;
        let init_name = meta.array_name.clone();

        let mirror = drive(
            &mut ex,
            ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
        )
        .unwrap();

        for d in &p_devs {
            d.push_fault(OpKind::Write, FaultAction::DelaySteps(0));
            d.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
        }
        host.push_fault(OpKind::Write, FaultAction::DelaySteps(0));
        host.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });

        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| {
                m.array_name = PoolName::new("all-p2-failed").expect("valid pool name")
            })
            .await
        });
        let mirror = m_rc.into_inner();
        assert!(matches!(
            res,
            ConfigUpdateOutcome::Aborted { ref failed }
                if failed.len() == 3
                    && matches!(
                        &failed[0],
                        (
                            Some(FailedReplica {
                                index: 0,
                                id: ReplicaId::Disk(_)
                            }),
                            ConfigStoreError::Dev(_)
                        )
                    )
        ));
        for d in &p_devs {
            d.clear_faults();
        }
        host.clear_faults();

        // ZERO replicas wrote Committed(2) -> RAM MUST stay at seqno 1!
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

    // --- Subtest E: Phase-2 transient error on p0 + fatal error on p1 prefers fatal index 1 ---
    {
        let seed = _seed.derived(5);
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_config_devs(seed, 3, "disk-e");
        let host = make_host_dev(seed, "host-e");
        let meta = all_doc(seed, 1, 2);
        let disk_ids = disk_meta_ids(&meta);
        let array_guid = meta.array_guid;

        let mirror = drive(
            &mut ex,
            ConfigMirror::format(disk_and_host(&p_devs, &disk_ids, &host), meta),
        )
        .unwrap();

        p_devs[0].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
        p_devs[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });

        p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
        p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });

        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| {
                m.array_name = PoolName::new("mixed-p2-err").expect("valid pool name")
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
                // Strict collapse still prioritizes the fatal disk error over transient.
                assert!(matches!(
                    res.into_strict_result(),
                    Err(ConfigStoreError::Dev(e)) if e.is_fatal()
                ));
            }
            other => {
                panic!("expected Committed with both failed disks, got {other:?}")
            }
        }
        p_devs[0].clear_faults();
        p_devs[1].clear_faults();

        assert_eq!(mirror.seqno(), 2);
        let host_best = drive(&mut ex, {
            let h = host.clone();
            async move { read_best(&h, Some(&array_guid)).await }
        })
        .unwrap()
        .unwrap();
        assert_eq!(host_best.seqno, 2);

        mirror.retain_replicas(|i| i != 1);
        let m_rc = SimMirror::new(mirror);
        let r = m_rc.clone();
        let seq3 = drive(&mut ex, async move {
            r.update(|m| m.array_name = PoolName::new("after-mixed-drop").expect("valid pool name"))
                .await
        })
        .expect("follow-up update on [p0, p2, host]");
        assert_eq!(seq3, 3);
        drop(m_rc);

        let (reloaded, rep) =
            assemble_host(&mut ex, &p_devs, &disk_ids, &host, array_guid).unwrap();
        assert_eq!(rep.adopted_seqno, 3);
        assert_eq!(rep.repropagated, vec![1]);
        assert_eq!(reloaded.current().array_name, "after-mixed-drop");
    }
}
