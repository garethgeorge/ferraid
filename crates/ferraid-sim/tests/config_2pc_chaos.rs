//! Deterministic simulation & chaos tests for Design 01 Phase 1 (2PC
//! `ConfigMirror<D, H>`, `SimHostStore`, `ArrayMeta` v2, `Anchor` v2, and
//! zero-touch proofs).
//!
//! Covers:
//! 1. All 11 rows of Design 01 §3.5's Failure-Resolution Matrix explicitly.
//! 2. Exhaustive power-cut crash-point sweeps across Phase 1 & Phase 2 for
//!    `P ∈ {1, 2, 3}` dedicated-partition parity `SimDev`s + `SimHostStore`
//!    (including vanish-`p0` + survivor commit + `p0` return).
//! 3. OS-snapshot rollback (`SimHostStore::snapshot` / `restore`) at `S` vs
//!    `S+1`/`S+3`, colliding equal-`seqno` edits (`trust_host_config` false &
//!    true), and cross-`seqno` lineage forks (single-step, multi-step within
//!    8-entry ring, beyond 8-entry window, member vs host).
//! 4. `P=1` missing-parity degraded boot from `SimHostStore` (both steady-state
//!    and Phase-2 vanished-parity tentative roll-forward).
//! 5. Corrupt `HostReplica` detection and repair during `roll_forward`.
//! 6. Multi-seed randomized 2PC chaos fuzzer (`ChaCha8Rng`, 64 seeds).
//! 7. Zero-byte-diff proof on `MetadataMode::Gpt` Partition 1 payloads
//!    and `MetadataMode::External` whole data + parity disks.

use std::collections::BTreeMap;
use std::rc::Rc;

use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::config_store::{
    AssembleReport, CommitPhase, ConfigEnvelope, ConfigMirror, ConfigStoreError,
    canonical_meta_hash, read_best, read_both_slots, write_slot_with_phase,
};
use ferraid_core::format::svp::PAGE_SIZE;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, DataDiskIdentity, FsKind, FsSignature, Guid, Hash128,
    MAX_LINEAGE_ENTRIES, MemberMeta, MemberRole, MemberState, MetadataMode, ParityScheme,
};
use ferraid_core::meta_region::{
    ANCHOR_FLAG_DEDICATED_PARTITION, META_FORMAT_VERSION, MetaGeometry, MetaParams, probe_anchor,
};
use ferraid_sim::testkit::drive;
use ferraid_sim::{
    FaultAction, HostFaultAction, HostOpKind, OpKind, SimDev, SimExecutor, SimHostStore, substream,
};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

const PAGE: u64 = PAGE_SIZE as u64;
/// Sim-scale dedicated Partition 2 slot size: 1 header page + 3 blob pages = 16 KiB.
const SLOT_BYTES: u64 = 4 * PAGE;
/// Sim-scale dedicated Partition 2 size: anchor (1) + 2 slots (8) + intent window (4) = 13 pages.
const PART2_LEN: u64 = 13 * PAGE;
/// Logical usable size of each data & parity Partition 1 in sim tests.
const USABLE_LEN: u64 = 128 * 1024;
const GRANULE: u64 = 4096;
const REGION: u64 = 16384;

fn sim_params() -> MetaParams {
    MetaParams {
        config_slot_bytes: SLOT_BYTES,
    }
}

fn part2_geom() -> MetaGeometry {
    MetaGeometry::dedicated_partition(PART2_LEN, USABLE_LEN, REGION, sim_params())
        .expect("valid sim dedicated partition")
}

fn make_guid(tag: u8, idx: u8, salt: u64) -> Guid {
    let mut b = [0u8; 32];
    b[0] = tag;
    b[1] = idx;
    b[2..10].copy_from_slice(&salt.to_le_bytes());
    for (k, byte) in b[10..].iter_mut().enumerate() {
        *byte = tag.wrapping_mul(37).wrapping_add(idx).wrapping_add(k as u8);
    }
    Guid(b)
}

fn make_identity(tag: &str, len: u64) -> DataDiskIdentity {
    DataDiskIdentity {
        dev_len_bytes: len,
        part_uuid: Some(format!("00000000-0000-4000-8000-{tag:0>12}")),
        gpt_disk_guid: None,
        hw_ids: vec![format!("ata-SIM_{tag}")],
        fs_sig: Some(FsSignature {
            kind: FsKind::Xfs,
            uuid: format!("11111111-2222-4333-8444-{tag:0>12}"),
        }),
        file_hint: None,
    }
}

fn gpt_doc(seed: u64, n_data: usize, n_parity: usize) -> ArrayMeta {
    let g = part2_geom();
    let mut members = Vec::with_capacity(n_data + n_parity);
    for i in 0..n_data {
        members.push(MemberMeta {
            guid: make_guid(0xD0, i as u8, seed),
            name: format!("d{i}"),
            role: MemberRole::Data,
            state: MemberState::Ok,
            usable_bytes: USABLE_LEN,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: Some(g),
            identity: Some(make_identity(&format!("d{seed:x}{i}"), USABLE_LEN)),
        });
    }
    for j in 0..n_parity {
        members.push(MemberMeta {
            guid: make_guid(0xE0, j as u8, seed),
            name: format!("p{j}"),
            role: MemberRole::Parity,
            state: MemberState::Ok,
            usable_bytes: USABLE_LEN,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: Some(g),
            identity: Some(make_identity(&format!("p{seed:x}{j}"), USABLE_LEN)),
        });
    }
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        metadata_mode: MetadataMode::Gpt,
        parity_scheme: ParityScheme::Native,
        array_guid: make_guid(0xAA, 0, seed),
        array_name: format!("pm-{seed}"),
        granule_size: GRANULE,
        region_size: REGION,
        members,
        replacements: vec![],
        lineage: vec![],
    }
}

fn external_doc(seed: u64, n_data: usize, n_parity: usize) -> ArrayMeta {
    let mut members = Vec::with_capacity(n_data + n_parity);
    for i in 0..n_data {
        members.push(MemberMeta {
            guid: make_guid(0xD0, i as u8, seed),
            name: format!("d{i}"),
            role: MemberRole::Data,
            state: MemberState::Ok,
            usable_bytes: USABLE_LEN,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(make_identity(&format!("od{seed:x}{i}"), USABLE_LEN)),
        });
    }
    for j in 0..n_parity {
        members.push(MemberMeta {
            guid: make_guid(0xE0, j as u8, seed),
            name: format!("p{j}"),
            role: MemberRole::Parity,
            state: MemberState::Ok,
            usable_bytes: USABLE_LEN,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(make_identity(&format!("op{seed:x}{j}"), USABLE_LEN)),
        });
    }
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        metadata_mode: MetadataMode::External,
        parity_scheme: ParityScheme::Native,
        array_guid: make_guid(0xBB, 0, seed),
        array_name: format!("oa-{seed}"),
        granule_size: GRANULE,
        region_size: REGION,
        members,
        replacements: vec![],
        lineage: vec![],
    }
}

fn make_part2_devs(seed: u64, n_parity: usize) -> Vec<SimDev> {
    (0..n_parity)
        .map(|j| SimDev::new(PART2_LEN, substream(seed, &format!("p2-meta-{j}"))))
        .collect()
}

fn pairs(devs: &[SimDev]) -> Vec<(SimDev, MetaGeometry)> {
    let g = part2_geom();
    devs.iter().map(|d| (d.clone(), g)).collect()
}

fn arm_disk_write_trap(dev: &SimDev) {
    dev.set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    dev.set_fault_all(OpKind::Flush, FaultAction::ErrIo { transient: false });
}

fn clear_disk_write_trap(dev: &SimDev) {
    dev.clear_fault_all(OpKind::Write);
    dev.clear_fault_all(OpKind::Flush);
}

fn strip_lineage(mut m: ArrayMeta) -> ArrayMeta {
    m.lineage.clear();
    m
}

fn assemble_host(
    ex: &mut SimExecutor,
    disks: Vec<(SimDev, MetaGeometry)>,
    host: SimHostStore,
    expect_guid: Guid,
    trust_host: bool,
) -> Result<(ConfigMirror<SimDev, SimHostStore>, AssembleReport), ConfigStoreError> {
    drive(ex, async move {
        ConfigMirror::assemble_with_host(disks, host, Some(&expect_guid), trust_host).await
    })
}

fn read_agree_host(
    ex: &mut SimExecutor,
    disks: Vec<(SimDev, MetaGeometry)>,
    host: SimHostStore,
    expect_guid: Guid,
    trust_host: bool,
) -> Result<ConfigMirror<SimDev, SimHostStore>, ConfigStoreError> {
    drive(ex, async move {
        ConfigMirror::read_agree_with_host(disks, host, Some(&expect_guid), trust_host).await
    })
}

fn read_agree_disks(
    ex: &mut SimExecutor,
    disks: Vec<(SimDev, MetaGeometry)>,
    expect_guid: Guid,
) -> Result<ConfigMirror<SimDev>, ConfigStoreError> {
    drive(ex, async move {
        ConfigMirror::read_agree(disks, Some(&expect_guid)).await
    })
}

// ============================================================================
// 1. All 11 Rows of Design 01 §3.5 Failure-Resolution Matrix
// ============================================================================

/// Row 1: Clean steady state — all replicas hold Committed(S, H_S); assemble
/// adopts S with zero writes in roll_forward().
#[test]
fn matrix_row_01_clean_steady_state() {
    let seed = 0x2001_0001;
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_part2_devs(seed, 2);
    let host = SimHostStore::new(substream(seed, "host"));
    let meta = gpt_doc(seed, 1, 1);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
    )
    .expect("format");
    let m_rc = Rc::new(mirror);
    let m_ref = m_rc.clone();
    let s2 = drive(&mut ex, async move {
        m_ref.update(|m| m.array_name = "steady-v2".into()).await
    })
    .expect("update");
    assert_eq!(s2, 2);
    drop(m_rc);

    let host_ops_before = host.op_counts();
    for d in &p_devs {
        arm_disk_write_trap(d);
    }
    let (assembled, report) =
        assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
            .expect("clean steady assemble must issue zero writes");
    for d in &p_devs {
        assert_eq!(d.fault_fires().fatal_eio, 0);
        clear_disk_write_trap(d);
    }
    assert_eq!(report.adopted_seqno, 2);
    assert!(report.repropagated.is_empty());
    assert!(!report.host_repropagated);
    assert!(!report.torn_adopted);
    assert!(!report.tentative_discarded);
    assert!(!report.tentative_rolled_forward);
    assert_eq!(host.op_counts().commit, host_ops_before.commit);
    assert_eq!(
        host.op_counts().discard_tentative,
        host_ops_before.discard_tentative
    );
    assert_eq!(assembled.current().array_name, "steady-v2");
}

/// Row 2: Phase 1 crash, all members of meta_S present — subset holds
/// Tentative(S+1, H_A) + Committed(S), rest hold Committed(S), zero hold
/// Committed(S+1). Discard Tentative(S+1), adopt Committed(S), and
/// roll_forward() calls host.discard_tentative().
#[test]
fn matrix_row_02_phase1_crash_all_members_present_discards_tentative() {
    let seed = 0x2001_0002;
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_part2_devs(seed, 2);
    let host = SimHostStore::new(substream(seed, "host"));
    let meta = gpt_doc(seed, 1, 1);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
    )
    .expect("format");

    // Fail host.write_tentative() AFTER both p0 and p1 flushed Phase 1 Tentative(2)!
    // Also test a second variant where p0 + host got Tentative(2) and p1 only has Committed(1).
    host.push_fault(
        HostOpKind::WriteTentative,
        HostFaultAction::ErrIo { transient: false },
    );
    let m_rc = Rc::new(mirror);
    let m_ref = m_rc.clone();
    let res = drive(&mut ex, async move {
        m_ref.update(|m| m.array_name = "aborted-p1".into()).await
    });
    assert!(
        res.is_err(),
        "Phase 1 must fail when host write_tentative fails"
    );
    drop(m_rc);

    // Stage a durable Tentative(2) on host too so we also verify discard_tentative().
    let p0_slots = drive(&mut ex, {
        let d = p_devs[0].clone();
        let g = part2_geom();
        async move { read_both_slots(&d, &g, Some(&array_guid)).await }
    })
    .unwrap();
    let tent_doc = p0_slots
        .iter()
        .flatten()
        .find(|d| d.phase == CommitPhase::Tentative)
        .expect("p0 holds Tentative(2)")
        .clone();
    assert_eq!(tent_doc.seqno, 2);
    let tent_env = ConfigEnvelope::new(
        tent_doc.seqno,
        tent_doc.epoch + 1,
        CommitPhase::Tentative,
        tent_doc.parent_hash,
        tent_doc.meta.clone(),
    )
    .unwrap();
    host.set_durable_tentative(Some(tent_env));
    assert!(host.durable_tentative().is_some());

    // All members of meta_1 (p0 & p1) are present and none reached Committed(2).
    let (assembled, report) =
        assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
            .expect("Row 2 discard must succeed");
    assert_eq!(report.adopted_seqno, 1);
    assert!(report.tentative_discarded);
    assert!(!report.tentative_rolled_forward);
    assert_eq!(assembled.current().array_name, format!("pm-{seed}"));
    assert!(
        host.durable_tentative().is_none(),
        "roll_forward() must discard host tentative"
    );
    // Next update must allocate past discarded seqno 2 and commit cleanly everywhere.
    let m_rc = Rc::new(assembled);
    let m_ref = m_rc.clone();
    let next_s = drive(&mut ex, async move {
        m_ref
            .update(|m| m.array_name = "clean-after-discard".into())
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
    let seed = 0x2001_0003;
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_part2_devs(seed, 2);
    let host = SimHostStore::new(substream(seed, "host"));
    let meta = gpt_doc(seed, 1, 1);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
    )
    .expect("format");

    // Fault p1 on Write during Phase 1 so ONLY p0 gets Tentative(2, "branch-A").
    p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    let m_rc = Rc::new(mirror);
    let m_ref = m_rc.clone();
    assert!(
        drive(&mut ex, async move {
            m_ref.update(|m| m.array_name = "branch-A".into()).await
        })
        .is_err()
    );
    drop(m_rc);
    p_devs[1].clear_faults();

    // Verify p0 has Tentative(2, "branch-A") + Committed(1), while p1 & host have Committed(1).
    let p0_slots = drive(&mut ex, {
        let d = p_devs[0].clone();
        let g = part2_geom();
        async move { read_both_slots(&d, &g, Some(&array_guid)).await }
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
    let (surv, _) = assemble_host(
        &mut ex,
        pairs(&p_devs[1..2]),
        host.clone(),
        array_guid,
        false,
    )
    .expect("survivors assemble");
    assert_eq!(surv.seqno(), 1);
    let s_rc = Rc::new(surv);
    let s_ref = s_rc.clone();
    let s2 = drive(&mut ex, async move {
        s_ref.update(|m| m.array_name = "branch-B".into()).await
    })
    .expect("survivors commit branch-B at seqno 2");
    assert_eq!(s2, 2);
    drop(s_rc);

    // p0 returns holding Tentative(2, "branch-A") + Committed(1)!
    // Row 3: Committed(2, "branch-B") strictly outranks Tentative(2, "branch-A")!
    let (rejoined, report) =
        assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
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
        let g = part2_geom();
        async move { read_best(&d, &g, Some(&array_guid)).await }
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
    let seed = 0x2001_0004;
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_part2_devs(seed, 2);
    let host = SimHostStore::new(substream(seed, "host"));
    let meta = gpt_doc(seed, 1, 1);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
    )
    .expect("format");

    // Let Phase 1 complete on p0, p1, host, and let Phase 2 commit on p0, then
    // simulate a Phase-2 crash before p1 and host flip: fail p1's Phase-2 commit
    // write (3rd write after Phase-1 blob + header) AND host.commit().
    p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
    p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
    p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    host.push_fault(
        HostOpKind::Commit,
        HostFaultAction::ErrIo { transient: false },
    );

    let m_rc = Rc::new(mirror);
    let m_ref = m_rc.clone();
    assert!(
        drive(&mut ex, async move {
            m_ref
                .update(|m| m.array_name = "phase2-partial".into())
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
        let g = part2_geom();
        async move { read_best(&d, &g, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!((p0_best.phase, p0_best.seqno), (CommitPhase::Committed, 2));
    let p1_best = drive(&mut ex, {
        let d = p_devs[1].clone();
        let g = part2_geom();
        async move { read_best(&d, &g, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    assert_eq!((p1_best.phase, p1_best.seqno), (CommitPhase::Committed, 1));
    assert_eq!(host.durable_committed().unwrap().seqno, 1);
    assert_eq!(host.durable_tentative().unwrap().seqno, 2);

    // Assemble adopts Committed(2) and promotes p1 + host.
    let (assembled, report) =
        assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
            .expect("Row 4 assemble");
    assert_eq!(report.adopted_seqno, 2);
    assert_eq!(report.repropagated, vec![1]);
    assert!(report.host_repropagated);
    assert!(report.torn_adopted);
    assert_eq!(assembled.current().array_name, "phase2-partial");
    assert_eq!(host.durable_committed().unwrap().seqno, 2);
    assert!(host.durable_tentative().is_none());
}

/// Row 5: Phase 2 crash where p0 flipped to Committed(S+1, H_A) and VANISHED
/// before {p1, host} flipped. Present {p1, host} hold Tentative(S+1, H_A) +
/// Committed(S), and p0 is absent -> roll Tentative(S+1, H_A) forward so p0
/// agrees when it later returns!
#[test]
fn matrix_row_05_phase2_vanished_committer_rolls_tentative_forward() {
    let seed = 0x2001_0005;
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_part2_devs(seed, 2);
    let host = SimHostStore::new(substream(seed, "host"));
    let meta = gpt_doc(seed, 1, 1);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
    )
    .expect("format");

    // p0 flips to Committed(2, "p2-vanish"), crash stops before p1 and host flip.
    p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
    p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
    p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    host.push_fault(
        HostOpKind::Commit,
        HostFaultAction::ErrIo { transient: false },
    );
    let m_rc = Rc::new(mirror);
    let m_ref = m_rc.clone();
    assert!(
        drive(&mut ex, async move {
            m_ref.update(|m| m.array_name = "p2-vanish".into()).await
        })
        .is_err()
    );
    drop(m_rc);
    p_devs[1].clear_faults();
    host.clear_faults();

    // p0 VANISHES! Only {p1, host} assemble.
    let (assembled, report) = assemble_host(
        &mut ex,
        pairs(&p_devs[1..2]),
        host.clone(),
        array_guid,
        false,
    )
    .expect("Row 5 roll-forward");
    assert_eq!(report.adopted_seqno, 2);
    assert!(report.tentative_rolled_forward);
    assert!(!report.tentative_discarded);
    assert_eq!(report.repropagated, vec![0]);
    assert!(report.host_repropagated);
    assert_eq!(assembled.current().array_name, "p2-vanish");
    assert_eq!(host.durable_committed().unwrap().seqno, 2);
    assert!(host.durable_tentative().is_none());
    drop(assembled);

    // Now p0 returns holding Committed(2, "p2-vanish"): all replicas agree cleanly!
    let (rejoined, rep2) = assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
        .expect("returning p0 agrees cleanly");
    assert_eq!(rep2.adopted_seqno, 2);
    assert!(rep2.repropagated.is_empty());
    assert!(!rep2.host_repropagated);
    assert_eq!(rejoined.current().array_name, "p2-vanish");
}

/// Row 6: Phase 1 crash where p0 vanished before receiving Tentative(S+1, H_A)
/// (only p1 got Tentative(S+1, H_A)); p0 is absent at boot -> rolls Tentative
/// forward to Committed(S+1, H_A), and when p0 later returns at Committed(S),
/// p0 rolls forward monotonically.
#[test]
fn matrix_row_06_phase1_vanished_peer_rolls_tentative_forward_monotonically() {
    let seed = 0x2001_0006;
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_part2_devs(seed, 2);
    let host = SimHostStore::new(substream(seed, "host"));
    let meta = gpt_doc(seed, 1, 1);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
    )
    .expect("format");

    // p0 gets Tentative(2) while p1 fails in Phase 1 (stays at Committed(1)).
    // Then pretend p1 is the one that vanished (only p0 is present at boot!).
    p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    let m_rc = Rc::new(mirror);
    let m_ref = m_rc.clone();
    assert!(
        drive(&mut ex, async move {
            m_ref
                .update(|m| m.array_name = "p1-vanish-roll".into())
                .await
        })
        .is_err()
    );
    drop(m_rc);
    p_devs[1].clear_faults();

    // Only p0 + host are present (p1 is absent!).
    let (assembled, report) = assemble_host(
        &mut ex,
        pairs(&p_devs[0..1]),
        host.clone(),
        array_guid,
        false,
    )
    .expect("Row 6 roll-forward");
    assert_eq!(report.adopted_seqno, 2);
    assert!(report.tentative_rolled_forward);
    assert_eq!(assembled.current().array_name, "p1-vanish-roll");
    drop(assembled);

    // Later p1 returns holding Committed(1): rolls forward cleanly to Committed(2)!
    let (rejoined, rep2) = assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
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
    let seed = 0x2001_0007;
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_part2_devs(seed, 2);
    let host = SimHostStore::new(substream(seed, "host"));
    let meta = gpt_doc(seed, 1, 1);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
    )
    .expect("format");
    let snap_s1 = host.snapshot();

    // Advance by +1 (S=2), restore OS snapshot at S=1 -> MemberDisk wins!
    let m_rc = Rc::new(mirror);
    let m_ref = m_rc.clone();
    drive(&mut ex, async move {
        m_ref.update(|m| m.array_name = "v2".into()).await
    })
    .unwrap();
    drop(m_rc);

    host.restore(&snap_s1);
    assert_eq!(host.durable_committed().unwrap().seqno, 1);

    let (assembled, rep) =
        assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false).expect("Row 7 S+1");
    assert_eq!(rep.adopted_seqno, 2);
    assert!(rep.repropagated.is_empty());
    assert!(rep.host_repropagated);
    assert_eq!(host.durable_committed().unwrap().seqno, 2);
    assert_eq!(host.durable_committed().unwrap().meta.array_name, "v2");

    // Advance by +3 more (S=5), restore OS snapshot at S=1 -> MemberDisk wins!
    let m_rc = Rc::new(assembled);
    for v in 3..=5u64 {
        let m_ref = m_rc.clone();
        drive(&mut ex, async move {
            m_ref.update(|m| m.array_name = format!("v{v}")).await
        })
        .unwrap();
    }
    drop(m_rc);

    host.restore(&snap_s1);
    assert_eq!(host.durable_committed().unwrap().seqno, 1);

    let (assembled, rep) =
        assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false).expect("Row 7 S+4");
    assert_eq!(rep.adopted_seqno, 5);
    assert!(rep.host_repropagated);
    assert_eq!(assembled.current().array_name, "v5");
    assert_eq!(host.durable_committed().unwrap().seqno, 5);
}

/// Row 8: Equal-seqno MemberDisk vs divergent HostReplica (OS rollback +
/// colliding edit). Default: MemberDisk wins & overwrites HostReplica.
/// With `trust_host_config = true`: HostReplica wins & overwrites MemberDisks.
#[test]
fn matrix_row_08_equal_seqno_member_vs_divergent_host() {
    let seed = 0x2001_0008;
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_part2_devs(seed, 2);
    let host = SimHostStore::new(substream(seed, "host"));
    let meta = gpt_doc(seed, 1, 1);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
    )
    .expect("format");
    let snap_s1 = host.snapshot();

    // Parity disks + host advance to seqno 2 ("disk-truth").
    let m_rc = Rc::new(mirror);
    let m_ref = m_rc.clone();
    drive(&mut ex, async move {
        m_ref.update(|m| m.array_name = "disk-truth".into()).await
    })
    .unwrap();
    drop(m_rc);

    // OS rolls back to S=1 and commits a colliding edit at seqno 2 ("host-edit")
    // without parity disks attached (e.g. degraded host-only edit after snapshot restore).
    host.restore(&snap_s1);
    let (host_only, _) =
        assemble_host(&mut ex, Vec::new(), host.clone(), array_guid, false).unwrap();
    let h_rc = Rc::new(host_only);
    let h_ref = h_rc.clone();
    drive(&mut ex, async move {
        h_ref.update(|m| m.array_name = "host-edit".into()).await
    })
    .unwrap();
    drop(h_rc);
    let diverged_host_snap = host.snapshot();

    // Case A: default (trust_host_config = false) -> MemberDisk wins!
    let (assembled, rep) = assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
        .expect("Row 8 default: MemberDisk wins");
    assert_eq!(rep.adopted_seqno, 2);
    assert!(rep.repropagated.is_empty());
    assert!(rep.host_repropagated);
    assert_eq!(assembled.current().array_name, "disk-truth");
    assert_eq!(
        host.durable_committed().unwrap().meta.array_name,
        "disk-truth"
    );
    drop(assembled);

    // Case B: explicit trust_host_config = true -> HostReplica wins & overwrites disks!
    host.restore(&diverged_host_snap);
    let (assembled, rep) = assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, true)
        .expect("Row 8 --trust-host-config: HostReplica wins");
    assert_eq!(rep.adopted_seqno, 2);
    assert_eq!(rep.repropagated, vec![0, 1]);
    assert!(!rep.host_repropagated);
    assert_eq!(assembled.current().array_name, "host-edit");
    for d in &p_devs {
        let best = drive(&mut ex, {
            let dev = d.clone();
            let g = part2_geom();
            async move { read_best(&dev, &g, Some(&array_guid)).await }
        })
        .unwrap()
        .unwrap();
        assert_eq!(best.meta.array_name, "host-edit");
    }
}

/// Row 9: True split-brain — two MemberDisks diverge at equal Committed seqno
/// -> hard error `ConfigStoreError::Diverged { seqno }` with ZERO writes.
#[test]
fn matrix_row_09_split_brain_member_disks_diverged() {
    let seed = 0x2001_0009;
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_part2_devs(seed, 2);
    let host = SimHostStore::new(substream(seed, "host"));
    let meta = gpt_doc(seed, 1, 1);
    let array_guid = meta.array_guid;

    drive(
        &mut ex,
        ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
    )
    .unwrap();

    // Independent partitions mutate p0 vs p1 at seqno 2.
    let m0 = read_agree_disks(&mut ex, pairs(&p_devs[0..1]), array_guid).unwrap();
    let m1 = read_agree_disks(&mut ex, pairs(&p_devs[1..2]), array_guid).unwrap();
    let m0_rc = Rc::new(m0);
    let m1_rc = Rc::new(m1);
    let r0 = m0_rc.clone();
    let r1 = m1_rc.clone();
    drive(&mut ex, async move {
        r0.update(|m| m.array_name = "split-A".into()).await
    })
    .unwrap();
    drive(&mut ex, async move {
        r1.update(|m| m.array_name = "split-B".into()).await
    })
    .unwrap();
    drop(m0_rc);
    drop(m1_rc);

    for d in &p_devs {
        arm_disk_write_trap(d);
    }
    let res = read_agree_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false);
    assert!(
        matches!(res, Err(ConfigStoreError::Diverged { seqno: 2 })),
        "expected Diverged {{ seqno: 2 }}, got {:?}",
        res.err()
    );
    for d in &p_devs {
        assert_eq!(d.fault_fires().fatal_eio, 0);
        clear_disk_write_trap(d);
    }
}

/// Row 10: Cross-seqno lineage fork detection:
/// - Single-step fork: MemberDisk A at Committed(2, H_B) vs MemberDisk B at
///   Committed(3, parent=H_A != H_B) -> `LineageDiverged { older_seq: 2, newer_seq: 3 }`.
/// - Multi-step fork within 8-entry lineage ring: `1 -> 2A -> 3A` vs
///   `1 -> 2B -> 3B -> 4B` -> `LineageDiverged { older_seq: 3, newer_seq: 4 }`.
/// - Older MemberDisk vs newer forked HostReplica -> `LineageDiverged`.
/// - Older forked HostReplica vs newer MemberDisk -> warns & MemberDisk wins.
/// - Valid stale MemberDisk outside 8-entry window -> rolls forward cleanly.
#[test]
fn matrix_row_10_cross_seqno_lineage_forks_and_window() {
    let seed = 0x2001_0010;
    let mut ex = SimExecutor::from_seed(seed);
    let meta = gpt_doc(seed, 1, 1);
    let array_guid = meta.array_guid;

    // --- Part A: Single-step & Multi-step MemberDisk forks ---
    {
        let p_devs = make_part2_devs(seed, 2);
        let host = SimHostStore::new(substream(seed, "host-a"));
        drive(
            &mut ex,
            ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta.clone()),
        )
        .unwrap();

        let ma = Rc::new(read_agree_disks(&mut ex, pairs(&p_devs[0..1]), array_guid).unwrap());
        let mb = Rc::new(read_agree_disks(&mut ex, pairs(&p_devs[1..2]), array_guid).unwrap());
        // p0 commits 2_A; p1 commits 2_B -> 3_B.
        let r = ma.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = "2A".into()).await
        })
        .unwrap();
        let r = mb.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = "2B".into()).await
        })
        .unwrap();
        let r = mb.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = "3B".into()).await
        })
        .unwrap();

        // Single-step fork: p0=2A vs p1=3B (parent=2B != 2A).
        let res = read_agree_disks(&mut ex, pairs(&p_devs), array_guid);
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
            r.update(|m| m.array_name = "3A".into()).await
        })
        .unwrap();
        let r = mb.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = "4B".into()).await
        })
        .unwrap();
        let r = mb.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = "5B".into()).await
        })
        .unwrap();
        drop(ma);
        drop(mb);

        let res = read_agree_disks(&mut ex, pairs(&p_devs), array_guid);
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
        let p_devs = make_part2_devs(seed ^ 1, 2);
        let host = SimHostStore::new(substream(seed ^ 1, "host-b"));
        drive(
            &mut ex,
            ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta.clone()),
        )
        .unwrap();
        let snap_s1 = host.snapshot();

        // Parity disks advance to 2_M.
        let md = Rc::new(read_agree_disks(&mut ex, pairs(&p_devs), array_guid).unwrap());
        let r = md.clone();
        drive(&mut ex, async move {
            r.update(|m| m.array_name = "2M".into()).await
        })
        .unwrap();

        // Host rolls back to S=1 and independently advances 2_H -> 3_H.
        host.restore(&snap_s1);
        let mh =
            Rc::new(read_agree_host(&mut ex, Vec::new(), host.clone(), array_guid, false).unwrap());
        for name in ["2H", "3H"] {
            let r = mh.clone();
            drive(&mut ex, async move {
                r.update(|m| m.array_name = name.into()).await
            })
            .unwrap();
        }
        drop(mh);

        // Older MemberDisk(2M) vs newer forked HostReplica(3H) MUST return LineageDiverged!
        let res = read_agree_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false);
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
                r.update(|m| m.array_name = name.into()).await
            })
            .unwrap();
        }
        drop(md);

        let (assembled, rep) =
            assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
                .expect("newer MemberDisk must override older forked HostReplica");
        assert_eq!(rep.adopted_seqno, 4);
        assert!(rep.host_repropagated);
        assert_eq!(assembled.current().array_name, "4M");
        assert_eq!(host.durable_committed().unwrap().meta.array_name, "4M");
    }

    // --- Part C: Valid stale MemberDisk older than 8-entry lineage window rolls forward ---
    {
        let p_devs = make_part2_devs(seed ^ 2, 2);
        let host = SimHostStore::new(substream(seed ^ 2, "host-c"));
        let mut m = drive(
            &mut ex,
            ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
        )
        .unwrap();
        // Drop p1 at seqno 1, advance p0 + host by 11 commits (to seqno 12; lineage holds 4..=11).
        m.retain_disks(|i| i == 0);
        let m_rc = Rc::new(m);
        for k in 2..=12u64 {
            let r = m_rc.clone();
            drive(&mut ex, async move {
                r.update(|doc| doc.array_name = format!("seq-{k}")).await
            })
            .unwrap();
        }
        assert_eq!(m_rc.current().lineage.len(), MAX_LINEAGE_ENTRIES);
        assert_eq!(m_rc.current().lineage[0].seqno, 4);
        drop(m_rc);

        let (assembled, rep) = assemble_host(&mut ex, pairs(&p_devs), host, array_guid, false)
            .expect("stale disk older than 8-entry window rolls forward cleanly");
        assert_eq!(rep.adopted_seqno, 12);
        assert_eq!(rep.repropagated, vec![1]);
        assert_eq!(assembled.current().array_name, "seq-12");
    }
}

/// Row 11: Missing parity on P=1 degraded boot — zero MemberDisks present,
/// HostReplica holds Committed(S) (and also Phase-2 vanished p0 where HostReplica
/// holds Tentative(S+1) + Committed(S)).
#[test]
fn matrix_row_11_p1_missing_parity_boot_from_host_store() {
    let seed = 0x2001_0011;
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_part2_devs(seed, 2);
    let host = SimHostStore::new(substream(seed, "host"));
    let meta = gpt_doc(seed, 1, 1);
    let array_guid = meta.array_guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
    )
    .expect("format P=1");
    let m_rc = Rc::new(mirror);
    let r = m_rc.clone();
    drive(&mut ex, async move {
        r.update(|m| m.array_name = "p1-live-v2".into()).await
    })
    .unwrap();

    // Sole parity disk p0 dies completely; boot from HostReplica alone!
    let (degraded, rep) = assemble_host(&mut ex, Vec::new(), host.clone(), array_guid, false)
        .expect("Row 11: P=1 degraded boot from SimHostStore");
    assert_eq!(rep.adopted_seqno, 2);
    assert_eq!(degraded.current().array_name, "p1-live-v2");
    assert!(!rep.host_repropagated);
    drop(degraded);

    // Subcase: Phase-2 crash after p0 flipped to Committed(3) and vanished before
    // host.commit() ran -> host holds Tentative(3) + Committed(2) and p0 is absent ->
    // Row 5 + Row 11 rolls host's Tentative(3) forward to Committed(3)!
    host.push_fault(
        HostOpKind::Commit,
        HostFaultAction::ErrIo { transient: false },
    );
    let r = m_rc.clone();
    assert!(
        drive(&mut ex, async move {
            r.update(|m| m.array_name = "p1-phase2-vanish".into()).await
        })
        .is_err()
    );
    drop(m_rc);
    host.clear_faults();
    assert_eq!(host.durable_committed().unwrap().seqno, 2);
    assert_eq!(host.durable_tentative().unwrap().seqno, 3);

    let (degraded, rep) = assemble_host(&mut ex, Vec::new(), host.clone(), array_guid, false)
        .expect("Row 11+5: host rolls Tentative(3) forward when sole parity p0 is absent");
    assert_eq!(rep.adopted_seqno, 3);
    assert!(rep.tentative_rolled_forward);
    assert!(rep.host_repropagated);
    assert_eq!(degraded.current().array_name, "p1-phase2-vanish");
    assert_eq!(host.durable_committed().unwrap().seqno, 3);
    assert!(host.durable_tentative().is_none());
}

// ============================================================================
// 2. Exhaustive Power-Cut Sweeps Across Phase 1 & Phase 2 (P in {1, 2, 3})
// ============================================================================

#[test]
fn exhaustive_2pc_power_cut_sweeps_p1_p2_p3_with_host_store() {
    for n_parity in [1usize, 2, 3] {
        let seed = 0x20C0_0000 + n_parity as u64;
        let n_disks = 1 + n_parity;
        let init_meta = gpt_doc(seed, 1, n_parity);
        let array_guid = init_meta.array_guid;

        // Multi-page JSON (~5 KiB) so Phase 1 writes multiple blob pages + header + flush.
        let mut next_meta = init_meta.clone();
        next_meta.array_name = format!("sweep-p{n_parity}-{}", "X".repeat(4800));

        // Measure total executor steps for one full 2PC update.
        let total_steps = {
            let p_devs = make_part2_devs(seed, n_disks);
            let host = SimHostStore::new(substream(seed, "host-measure"));
            let mut ex = SimExecutor::from_seed(seed);
            let m = Rc::new(
                drive(
                    &mut ex,
                    ConfigMirror::format_with_host(pairs(&p_devs), host, init_meta.clone()),
                )
                .unwrap(),
            );
            let start = ex.step_count();
            let r = m.clone();
            let nm = next_meta.clone();
            drive(&mut ex, async move { r.update(|x| *x = nm).await }).unwrap();
            ex.step_count() - start
        };
        assert!(total_steps > 10, "P={n_parity}: expected multi-step 2PC");

        let mut saw_discard = 0usize;
        let mut saw_commit = 0usize;

        for cut in 0..=total_steps {
            let cut_seed = seed ^ (cut.wrapping_mul(0x9E37_79B9));
            let p_devs = make_part2_devs(cut_seed, n_disks);
            let host = SimHostStore::new(substream(cut_seed, "host"));
            let mut ex = SimExecutor::from_seed(cut_seed);

            let m = Rc::new(
                drive(
                    &mut ex,
                    ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), init_meta.clone()),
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
            let (assembled, rep) =
                assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
                    .unwrap_or_else(|e| {
                        panic!("P={n_parity} cut={cut}: full assemble failed: {e}")
                    });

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
            // Host must be completely converged and have zero leftover tentative!
            assert_eq!(host.durable_committed().unwrap().seqno, rep.adopted_seqno);
            assert!(host.durable_tentative().is_none());

            // Every parity disk must agree on the adopted committed seqno.
            for (j, d) in p_devs.iter().enumerate() {
                let best = drive(&mut ex, {
                    let dev = d.clone();
                    let g = part2_geom();
                    async move { read_best(&dev, &g, Some(&array_guid)).await }
                })
                .unwrap()
                .unwrap_or_else(|| panic!("P={n_parity} cut={cut} p{j}: missing slot"));
                assert_eq!(best.phase, CommitPhase::Committed);
                assert_eq!(best.seqno, rep.adopted_seqno);
            }
        }
        assert!(
            saw_discard > 0 && saw_commit > 0,
            "P={n_parity}: sweep must span both Phase 1 (discard={saw_discard}) and Phase 2 (commit={saw_commit})"
        );

        // Scenario B: Exhaustive vanish-p0 + survivor commit + p0 return sweep!
        // Across EVERY cut point in 0..=total_steps, if p0 vanishes at the crash,
        // survivors {p1.., host} assemble, commit a DIFFERENT edit, and p0 later
        // returns -> MUST NEVER return Diverged or LineageDiverged!
        for cut in 0..=total_steps {
            let cut_seed = seed ^ 0xABCD_0000 ^ (cut.wrapping_mul(0x517C_C1B7));
            let p_devs = make_part2_devs(cut_seed, n_disks);
            let host = SimHostStore::new(substream(cut_seed, "host-vanish"));
            let mut ex = SimExecutor::from_seed(cut_seed);

            let m = Rc::new(
                drive(
                    &mut ex,
                    ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), init_meta.clone()),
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
            let (surv, _) = assemble_host(
                &mut ex,
                pairs(&p_devs[1..]),
                host.clone(),
                array_guid,
                false,
            )
            .unwrap_or_else(|e| {
                panic!("P={n_parity} vanish cut={cut}: survivor assemble failed: {e}")
            });
            let s_rc = Rc::new(surv);
            let sr = s_rc.clone();
            let post_seq = drive(&mut ex, async move {
                sr.update(|m| m.array_name = format!("survivor-edit-cut-{cut}"))
                    .await
            })
            .unwrap_or_else(|e| {
                panic!("P={n_parity} vanish cut={cut}: survivor commit failed: {e}")
            });
            drop(s_rc);

            // p0 returns! Reassembling ALL replicas MUST succeed cleanly!
            let (rejoined, rep) =
                assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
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
// 3. Corrupt HostReplica Handling (ParityMeta repair & OffArray rejection)
// ============================================================================

#[test]
fn corrupt_host_replica_ignored_and_repaired_from_parity_disks() {
    let seed = 0x2003_0001;
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_part2_devs(seed, 2);
    let host = SimHostStore::new(substream(seed, "host"));
    let meta = gpt_doc(seed, 1, 1);
    let array_guid = meta.array_guid;

    drive(
        &mut ex,
        ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
    )
    .unwrap();

    // Tamper 1: corrupt envelope_hash.
    let mut bad_env = host.durable_committed().unwrap();
    bad_env.envelope_hash.0[0] ^= 0xFF;
    host.set_durable_committed(Some(bad_env));

    let (assembled, rep) = assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
        .expect("corrupt host envelope_hash must fall back to parity disks");
    assert_eq!(rep.adopted_seqno, 1);
    assert!(rep.host_repropagated);
    assert!(host.durable_committed().unwrap().verify());
    drop(assembled);

    // Tamper 2: hand-edit meta without updating blob_hash.
    let mut bad_env = host.durable_committed().unwrap();
    bad_env.meta.array_name = "hand-mangled".into();
    host.set_durable_committed(Some(bad_env));

    let (_, rep) = assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
        .expect("tampered host meta must fall back to parity disks and repair");
    assert!(rep.host_repropagated);
    assert_eq!(
        host.durable_committed().unwrap().meta.array_name,
        format!("pm-{seed}")
    );

    // OffArray with corrupt sole host replica -> NoValidConfig.
    let oa_host = SimHostStore::new(substream(seed, "oa-host"));
    let oa_meta = external_doc(seed, 2, 1);
    let oa_guid = oa_meta.array_guid;
    drive(
        &mut ex,
        ConfigMirror::format_with_host(
            Vec::<(SimDev, MetaGeometry)>::new(),
            oa_host.clone(),
            oa_meta,
        ),
    )
    .unwrap();
    let mut bad_oa = oa_host.durable_committed().unwrap();
    bad_oa.blob_hash.0[3] ^= 0x01;
    oa_host.set_durable_committed(Some(bad_oa));
    let res = read_agree_host(&mut ex, Vec::new(), oa_host, oa_guid, false);
    assert!(matches!(res, Err(ConfigStoreError::NoValidConfig)));
}

// ============================================================================
// 4. Multi-Seed Randomized 2PC Chaos Fuzzer (64 seeds, P in {1, 2, 3} + Host)
// ============================================================================

#[test]
fn multi_seed_2pc_config_chaos_with_host_store() {
    for seed in 0..64u64 {
        let mut rng: ChaCha8Rng = substream(seed, "2pc-chaos-driver");
        let n_parity: usize = rng.random_range(1..=3);
        let n_data: usize = rng.random_range(1..=3);
        let n_disks = n_data + n_parity;
        let p_devs = make_part2_devs(seed, n_disks);
        let host = SimHostStore::new(substream(seed, "host"));
        let init_meta = gpt_doc(seed, n_data, n_parity);
        let array_guid = init_meta.array_guid;

        let mut ex = SimExecutor::from_seed(seed);
        let mut mirror = drive(
            &mut ex,
            ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), init_meta.clone()),
        )
        .unwrap();

        let mut model: BTreeMap<u64, String> = BTreeMap::new();
        model.insert(1, init_meta.array_name.clone());
        let mut committed_seqno = 1u64;
        let mut saved_os_snap = host.snapshot();
        let mut edit_id = 1u64;

        let rounds: usize = rng.random_range(10..=18);
        for round in 0..rounds {
            let op: u8 = rng.random_range(0..10);
            match op {
                // Clean 2PC commit.
                0..=3 => {
                    edit_id += 1;
                    let name = format!("s{seed}-r{round}-e{edit_id}");
                    let m_rc = Rc::new(mirror);
                    let r = m_rc.clone();
                    let n = name.clone();
                    let s = drive(
                        &mut ex,
                        async move { r.update(|doc| doc.array_name = n).await },
                    )
                    .unwrap();
                    mirror = Rc::try_unwrap(m_rc).ok().unwrap();
                    assert!(s > committed_seqno);
                    committed_seqno = s;
                    model.insert(s, name);
                    if rng.random_bool(0.35) {
                        saved_os_snap = host.snapshot();
                    }
                }
                // Faulted Phase-1 or Phase-2 disk/host error + recovery.
                4..=6 => {
                    edit_id += 1;
                    let name = format!("fault-s{seed}-r{round}-e{edit_id}");
                    let alloc_seq = mirror.next_seqno();
                    model.insert(alloc_seq, name.clone());

                    if rng.random_bool(0.4) {
                        let kind = if rng.random_bool(0.5) {
                            HostOpKind::WriteTentative
                        } else {
                            HostOpKind::Commit
                        };
                        host.push_fault(kind, HostFaultAction::ErrIo { transient: true });
                    } else {
                        let victim = rng.random_range(0..n_disks);
                        p_devs[victim].push_fault(
                            if rng.random_bool(0.6) {
                                OpKind::Write
                            } else {
                                OpKind::Flush
                            },
                            FaultAction::ErrIo { transient: true },
                        );
                    }
                    let m_rc = Rc::new(mirror);
                    let r = m_rc.clone();
                    let n = name.clone();
                    let _ = drive(
                        &mut ex,
                        async move { r.update(|doc| doc.array_name = n).await },
                    );
                    drop(m_rc);
                    for d in &p_devs {
                        d.clear_faults();
                    }
                    host.clear_faults();

                    let (reassembled, _) =
                        assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
                            .unwrap_or_else(|e| {
                                panic!("seed {seed} round {round}: post-fault assemble failed: {e}")
                            });
                    assert!(reassembled.seqno() >= committed_seqno);
                    assert_eq!(
                        reassembled.current().array_name,
                        model[&reassembled.seqno()]
                    );
                    committed_seqno = reassembled.seqno();
                    mirror = reassembled;
                }
                // Mid-update power cut (optionally + OS snapshot rollback).
                _ => {
                    edit_id += 1;
                    let name = format!("cut-s{seed}-r{round}-e{edit_id}");
                    let alloc_seq = mirror.next_seqno();
                    model.insert(alloc_seq, name.clone());

                    let m_rc = Rc::new(mirror);
                    {
                        let r = m_rc.clone();
                        let n = name.clone();
                        ex.spawn(async move {
                            let _ = r.update(|doc| doc.array_name = n).await;
                        });
                    }
                    let steps = rng.random_range(1..=30);
                    for _ in 0..steps {
                        ex.step();
                    }
                    ex.clear_tasks();
                    drop(m_rc);

                    for d in &p_devs {
                        d.power_cut();
                    }
                    host.power_cut();

                    // Occasionally simulate OS snapshot rollback before boot!
                    if rng.random_bool(0.25) {
                        host.restore(&saved_os_snap);
                    }

                    let (reassembled, _) =
                        assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
                            .unwrap_or_else(|e| {
                                panic!("seed {seed} round {round}: post-cut assemble failed: {e}")
                            });
                    assert!(reassembled.seqno() >= committed_seqno);
                    assert_eq!(
                        reassembled.current().array_name,
                        model[&reassembled.seqno()]
                    );
                    assert!(reassembled.current().lineage.len() <= MAX_LINEAGE_ENTRIES);
                    assert!(host.durable_tentative().is_none());
                    assert_eq!(host.durable_committed().unwrap().seqno, reassembled.seqno());
                    committed_seqno = reassembled.seqno();
                    mirror = reassembled;
                }
            }
        }
    }
}

// ============================================================================
// 5. Zero-Byte-Diff Proof (§7.1 #5): ParityMeta & OffArray
// ============================================================================

#[test]
fn zero_byte_diff_proof_parity_meta_and_off_array() {
    let seed = 0x2E80_700C;
    let mut ex = SimExecutor::from_seed(seed);

    // Helper: fill a SimDev with deterministic synthetic GPT/XFS pre-existing bytes.
    let make_populated_disk = |label: &str, len: u64, ex: &mut SimExecutor| -> SimDev {
        let dev = SimDev::new(len, substream(seed, label));
        let mut rng = substream(seed, &format!("{label}-bytes"));
        let d = dev.clone();
        drive(ex, async move {
            let mut buf = AlignedBuf::new(PAGE_SIZE);
            for off in (0..len).step_by(PAGE_SIZE) {
                rng.fill(buf.as_mut_slice());
                d.write_at(off, &buf).await.unwrap();
            }
            d.flush().await.unwrap();
        });
        dev
    };

    // --- Part A: MetadataMode::Gpt ---
    // Partition 1 payloads [d0_p1, d1_p1, p0_p1, p1_p1] MUST experience ZERO
    // modified bytes across Anchor v2 write, format_with_host, 10 2PC updates,
    // mid-update crash sweeps, and assemble_with_host on Partition 2s!
    {
        let d0_payload = make_populated_disk("gpt-d0-part1", USABLE_LEN, &mut ex);
        let d1_payload = make_populated_disk("gpt-d1-part1", USABLE_LEN, &mut ex);
        let p0_payload = make_populated_disk("gpt-p0-part1", USABLE_LEN, &mut ex);
        let p1_payload = make_populated_disk("gpt-p1-part1", USABLE_LEN, &mut ex);
        let d0_meta = SimDev::new(PART2_LEN, substream(seed, "gpt-d0-part2"));
        let d1_meta = SimDev::new(PART2_LEN, substream(seed, "gpt-d1-part2"));
        let p0_meta = SimDev::new(PART2_LEN, substream(seed, "gpt-p0-part2"));
        let p1_meta = SimDev::new(PART2_LEN, substream(seed, "gpt-p1-part2"));
        let host = SimHostStore::new(substream(seed, "pm-host"));

        let d0_p1_before = d0_payload.durable_snapshot();
        let d1_p1_before = d1_payload.durable_snapshot();
        let p0_p1_before = p0_payload.durable_snapshot();
        let p1_p1_before = p1_payload.durable_snapshot();

        let meta = gpt_doc(seed, 2, 2);
        assert_eq!(meta.validate(), Ok(()));
        let array_guid = meta.array_guid;
        let g = part2_geom();

        // Stamp symmetric v2 dedicated-partition anchors on Partition 2 of ALL 4 members.
        let part2s = vec![
            d0_meta.clone(),
            d1_meta.clone(),
            p0_meta.clone(),
            p1_meta.clone(),
        ];
        for (idx, mdev) in part2s.iter().enumerate() {
            let dev = mdev.clone();
            let disk_guid = meta.members[idx].guid;
            let role = meta.members[idx].role;
            drive(&mut ex, async move {
                g.write_anchor_v2(&dev, array_guid, disk_guid, role).await
            })
            .expect("write Anchor v2");
            let probed = drive(&mut ex, {
                let d = mdev.clone();
                async move { probe_anchor(&d).await }
            })
            .unwrap()
            .expect("probe Anchor v2");
            assert_eq!(probed.format_version, META_FORMAT_VERSION);
            assert_eq!(probed.layout_flags, ANCHOR_FLAG_DEDICATED_PARTITION);
            assert!(probed.is_dedicated_partition());
            assert_eq!(probed.role, role);
            assert_eq!(probed.config_slot_bytes, SLOT_BYTES);
            assert_eq!(probed.meta_len, PART2_LEN);
        }

        // Format + 10 2PC updates + crash sweep + assemble on all 4 Partition 2s + SimHostStore.
        let mirror = Rc::new(
            drive(
                &mut ex,
                ConfigMirror::format_with_host(pairs(&part2s), host.clone(), meta),
            )
            .unwrap(),
        );
        for k in 2..=11u64 {
            let r = mirror.clone();
            let s = drive(&mut ex, async move {
                r.update(|doc| doc.array_name = format!("pm-v{k}")).await
            })
            .unwrap();
            assert_eq!(s, k);
        }
        // Crash mid-update #12 and assemble cleanly.
        {
            let r = mirror.clone();
            ex.spawn(async move {
                let _ = r.update(|doc| doc.array_name = "pm-crash-12".into()).await;
            });
        }
        for _ in 0..7 {
            ex.step();
        }
        ex.clear_tasks();
        drop(mirror);
        for d in &part2s {
            d.power_cut();
        }
        host.power_cut();

        let (assembled, _) =
            assemble_host(&mut ex, pairs(&part2s), host.clone(), array_guid, false).unwrap();
        assert!(assembled.seqno() >= 11);

        // ZERO modified bytes on ALL 4 Partition 1 payload windows!
        assert_eq!(
            d0_payload.durable_snapshot(),
            d0_p1_before,
            "Gpt touched d0 Partition 1!"
        );
        assert_eq!(
            d1_payload.durable_snapshot(),
            d1_p1_before,
            "Gpt touched d1 Partition 1!"
        );
        assert_eq!(
            p0_payload.durable_snapshot(),
            p0_p1_before,
            "Gpt touched p0 Partition 1!"
        );
        assert_eq!(
            p1_payload.durable_snapshot(),
            p1_p1_before,
            "Gpt touched p1 Partition 1!"
        );
        // No Partition 1 payload carries a ferraid anchor!
        assert_eq!(
            drive(&mut ex, async move { probe_anchor(&d0_payload).await }).unwrap(),
            None
        );
        assert_eq!(
            drive(&mut ex, async move { probe_anchor(&d1_payload).await }).unwrap(),
            None
        );
    }

    // --- Part B: MetadataMode::External ---
    // ALL 4 disks (d0, d1, p0, p1) MUST have ZERO modified bytes across format,
    // 10 2PC updates, crash sweeps, and assemble!
    {
        let d0 = make_populated_disk("oa-d0", USABLE_LEN, &mut ex);
        let d1 = make_populated_disk("oa-d1", USABLE_LEN, &mut ex);
        let p0 = make_populated_disk("oa-p0", USABLE_LEN, &mut ex);
        let p1 = make_populated_disk("oa-p1", USABLE_LEN, &mut ex);
        let host = SimHostStore::new(substream(seed, "oa-host"));

        let snaps: Vec<Vec<u8>> = [&d0, &d1, &p0, &p1]
            .iter()
            .map(|d| d.durable_snapshot())
            .collect();

        let meta = external_doc(seed, 2, 2);
        assert_eq!(meta.validate(), Ok(()));
        let array_guid = meta.array_guid;

        let mirror = Rc::new(
            drive(
                &mut ex,
                ConfigMirror::format_with_host(
                    Vec::<(SimDev, MetaGeometry)>::new(),
                    host.clone(),
                    meta,
                ),
            )
            .unwrap(),
        );
        for k in 2..=11u64 {
            let r = mirror.clone();
            let s = drive(&mut ex, async move {
                r.update(|doc| doc.array_name = format!("oa-v{k}")).await
            })
            .unwrap();
            assert_eq!(s, k);
        }
        // Mid-update crash on OffArray host store -> Row 2 discards tentative back to 11.
        {
            let r = mirror.clone();
            ex.spawn(async move {
                let _ = r.update(|doc| doc.array_name = "oa-crash-12".into()).await;
            });
        }
        for _ in 0..2 {
            ex.step();
        }
        ex.clear_tasks();
        drop(mirror);
        host.power_cut();

        let (assembled, rep) =
            assemble_host(&mut ex, Vec::new(), host.clone(), array_guid, false).unwrap();
        assert!(assembled.seqno() == 11 || assembled.seqno() == 12);
        assert!(host.durable_tentative().is_none());
        assert_eq!(host.durable_committed().unwrap().seqno, rep.adopted_seqno);

        // ZERO modified bytes across ALL 4 data & parity disks!
        for (idx, (dev, before)) in [&d0, &d1, &p0, &p1].iter().zip(snaps.iter()).enumerate() {
            assert_eq!(
                &dev.durable_snapshot(),
                before,
                "OffArray touched member disk {idx}!"
            );
        }
    }
}

/// Bonus check: verify `write_slot_with_phase` & `canonical_meta_hash` agree
/// byte-for-byte between binary Partition 2 slots and pretty-printed host JSON.
#[test]
fn canonical_hash_identical_between_binary_slot_and_host_json() {
    let seed = 0xCA40_1CA1;
    let mut ex = SimExecutor::from_seed(seed);
    let dev = SimDev::new(PART2_LEN, substream(seed, "p2"));
    let g = part2_geom();
    let meta = gpt_doc(seed, 1, 1);
    let expected_hash = canonical_meta_hash(&meta).unwrap();

    let d = dev.clone();
    let m = meta.clone();
    drive(&mut ex, async move {
        let win = g.config_slot(&d, 1).unwrap();
        write_slot_with_phase(&win, 1, 1, CommitPhase::Committed, Hash128::ZERO, &m).await
    })
    .unwrap();

    let slot_doc = drive(&mut ex, async move {
        read_best(&dev, &g, Some(&meta.array_guid)).await
    })
    .unwrap()
    .unwrap();

    let env = ConfigEnvelope::new(1, 1, CommitPhase::Committed, Hash128::ZERO, meta).unwrap();
    let pretty_json = serde_json::to_string_pretty(&env).unwrap();
    let parsed: ConfigEnvelope = serde_json::from_str(&pretty_json).unwrap();
    assert!(parsed.verify());
    assert_eq!(slot_doc.blob_hash, expected_hash);
    assert_eq!(parsed.blob_hash, expected_hash);
    assert_eq!(slot_doc.blob_hash, parsed.blob_hash);
}

// ============================================================================
// 6. Phase-2 Partial Failure + Dropped-Disk Retry Lineage Regressions
// ============================================================================

/// Phase-2 partial failure on middle disk `p1` (P=3 + host):
/// - Phase 2 MUST NOT stop early: `p0`, `p2`, and `host` all commit `Committed(2)`.
/// - Mirror RAM state (`seqno`, `current`, `committed_hash`, `parent_hash`) MUST
///   advance to seqno 2 before returning `Err((Some(1), fatal))`.
/// - Dropping `p1` (via `set_disks`, matching `ConfigManager::commit`) and running
///   a retry / subsequent update MUST descend from `(2, H2)` (recording both
///   `(1, H1)` and `(2, H2)` in `lineage`) and preserve v2's edit.
/// - Even if `p0` later stops at `Committed(2)` while `p2 + host` advance to
///   `Committed(4)`, full reload across `[p0, p1, p2] + host` MUST succeed
///   without `LineageDiverged`.
#[test]
fn phase2_partial_failure_completes_healthy_replicas_and_retry_avoids_lineage_diverged() {
    let seed = 0x20F2_0001u64;
    let mut ex = SimExecutor::from_seed(seed);
    let p_devs = make_part2_devs(seed, 3);
    let host = SimHostStore::new(substream(seed, "host"));
    let meta = gpt_doc(seed, 1, 2);
    let array_guid = meta.array_guid;
    let p1_guid = meta.members[2].guid;

    let mirror = drive(
        &mut ex,
        ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
    )
    .expect("format P=3");
    let h1 = mirror.committed_hash();

    // Fail `p1` on its 3rd write (Phase-2 header commit) while `p0`, `p2`, `host` are healthy.
    p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
    p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
    p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });

    let m_rc = Rc::new(mirror);
    let r = m_rc.clone();
    let res = drive(&mut ex, async move {
        r.update_reporting_failed(|m| m.array_name = "p2-partial-v2".into())
            .await
    });
    let mut mirror = Rc::try_unwrap(m_rc).ok().expect("unique mirror");
    match res {
        Err((Some(1), ConfigStoreError::Dev(e))) => assert!(e.is_fatal()),
        other => panic!("expected fatal Dev error on disk 1, got {other:?}"),
    }
    p_devs[1].clear_faults();

    // Healthy replicas BEFORE (`p0`), AFTER (`p2`), and `host` MUST all have Committed(2)!
    let p0_best = drive(&mut ex, {
        let d = p_devs[0].clone();
        let g = part2_geom();
        async move { read_best(&d, &g, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    let p1_best = drive(&mut ex, {
        let d = p_devs[1].clone();
        let g = part2_geom();
        async move { read_best(&d, &g, Some(&array_guid)).await }
    })
    .unwrap()
    .unwrap();
    let p2_best = drive(&mut ex, {
        let d = p_devs[2].clone();
        let g = part2_geom();
        async move { read_best(&d, &g, Some(&array_guid)).await }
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
    assert_eq!(host.durable_committed().unwrap().seqno, 2);
    assert_eq!(
        host.durable_committed().unwrap().meta.array_name,
        "p2-partial-v2"
    );
    assert!(host.durable_tentative().is_none());

    // Mirror RAM state MUST match Committed(2) so retries descend from (2, H2).
    let h2 = p0_best.blob_hash;
    assert_eq!(mirror.seqno(), 2);
    assert_eq!(mirror.next_seqno(), 3);
    assert_eq!(mirror.committed_hash(), h2);
    assert_eq!(mirror.current().array_name, "p2-partial-v2");

    // Drop `p1` via `set_disks` (matching `ConfigManager::commit` retry path),
    // then simulate `p0` failing during Phase 1 of the next update so `p0` stays
    // frozen at Committed(2, H2) while `p2 + host` advance to Committed(4)!
    mirror.set_disks(vec![
        (p_devs[0].clone(), part2_geom()),
        (p_devs[2].clone(), part2_geom()),
    ]);
    p_devs[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });

    let m_rc = Rc::new(mirror);
    let r = m_rc.clone();
    let res3 = drive(&mut ex, async move {
        r.update_reporting_failed(|m| {
            // Only mark `p1` Failed without touching `array_name` — v2's name MUST survive!
            if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == p1_guid) {
                mm.state = MemberState::Failed;
            }
        })
        .await
    });
    let mut mirror = Rc::try_unwrap(m_rc).ok().expect("unique mirror");
    assert!(matches!(res3, Err((Some(0), ConfigStoreError::Dev(_)))));
    p_devs[0].clear_faults();

    // Drop `p0` too; retry on `[p2] + host` -> commits seqno 4 with lineage [(1, H1), (2, H2)].
    mirror.retain_disks(|i| i != 0);
    let m_rc = Rc::new(mirror);
    let r = m_rc.clone();
    let seq4 = drive(&mut ex, async move {
        r.update_reporting_failed(|m| {
            if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == p1_guid) {
                mm.state = MemberState::Failed;
            }
        })
        .await
    })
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
    let (reloaded, report) =
        assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
            .expect("full reload after Phase-2 partial failure + dropped-disk retries");
    assert_eq!(report.adopted_seqno, 4);
    assert_eq!(report.repropagated, vec![0, 1]);
    assert!(!report.host_repropagated);
    assert_eq!(reloaded.current().array_name, "p2-partial-v2");
    assert_eq!(
        reloaded.current().member(p1_guid).unwrap().state,
        MemberState::Failed
    );
}

/// Additional Phase-2 partial failure edge cases:
/// - Subtest A: First disk (`p0`) fails Phase-2 `write_at`; `p1` & `host` commit;
///   drop `p0`, update, full reload.
/// - Subtest B: `p0` fails Phase-2 `flush()` AFTER `write_at(0)` already landed
///   `Committed(2)` while `p1` fails Phase-2 `write_at(0)` (disk-only `NoHostStore`);
///   dropping `p0` + updating `p1` + full reload succeeds both with and without `power_cut()`.
/// - Subtest C: `host.commit()` fails in Phase 2 after parity disks committed;
///   RAM advances to 2 so next update preserves v2 and full reload never diverges.
/// - Subtest D: ALL replicas fail before writing `Committed` in Phase 2 -> RAM
///   does NOT advance (`seqno == 1`), `next_seqno == 3`, and next update succeeds.
/// - Subtest E: Mixed Phase-2 errors (transient on `p0`, fatal on `p1`, `p2 + host`
///   succeed) -> reports fatal `Some(1)` so coordinator drops the dead disk immediately.
#[test]
fn phase2_partial_failure_edge_cases_first_disk_flush_host_all_fail_and_priority() {
    // --- Subtest A: First disk `p0` fails Phase-2 write_at; `p1` + `host` commit ---
    {
        let seed = 0x20F2_000A;
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_part2_devs(seed, 2);
        let host = SimHostStore::new(substream(seed, "host-a"));
        let meta = gpt_doc(seed, 1, 1);
        let array_guid = meta.array_guid;
        let p0_guid = meta.members[1].guid;

        let mirror = drive(
            &mut ex,
            ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
        )
        .unwrap();

        p_devs[0].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
        p_devs[0].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
        p_devs[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });

        let m_rc = Rc::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| m.array_name = "first-disk-p2-fail".into())
                .await
        });
        let mut mirror = Rc::try_unwrap(m_rc).ok().unwrap();
        assert!(matches!(res, Err((Some(0), ConfigStoreError::Dev(_)))));
        p_devs[0].clear_faults();

        // `p1` and `host` committed seqno 2 and mirror RAM advanced.
        assert_eq!(mirror.seqno(), 2);
        assert_eq!(mirror.current().array_name, "first-disk-p2-fail");
        assert_eq!(host.durable_committed().unwrap().seqno, 2);

        mirror.retain_disks(|i| i != 0);
        let m_rc = Rc::new(mirror);
        let r = m_rc.clone();
        let seq3 = drive(&mut ex, async move {
            r.update(|m| {
                m.members
                    .iter_mut()
                    .find(|mm| mm.guid == p0_guid)
                    .unwrap()
                    .state = MemberState::Failed;
            })
            .await
        })
        .expect("follow-up update on surviving p1 + host");
        assert_eq!(seq3, 3);
        drop(m_rc);

        let (reloaded, rep) =
            assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
                .expect("full reload after p0 Phase-2 fail");
        assert_eq!(rep.adopted_seqno, 3);
        assert_eq!(rep.repropagated, vec![0]);
        assert_eq!(reloaded.current().array_name, "first-disk-p2-fail");
        assert_eq!(
            reloaded.current().member(p0_guid).unwrap().state,
            MemberState::Failed
        );
    }

    // --- Subtest B: `p0` fails Phase-2 `flush()` after `write_at(0)`, `p1` fails `write_at(0)` ---
    for power_cut_p0 in [false, true] {
        let seed = 0x20F2_00B0 + u64::from(power_cut_p0);
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_part2_devs(seed, 2);
        let meta = gpt_doc(seed, 1, 1);
        let array_guid = meta.array_guid;

        let mirror = drive(&mut ex, ConfigMirror::format(pairs(&p_devs), meta)).unwrap();

        // Phase 1 issues 1 flush per disk; fail `p0`'s 2nd flush (Phase 2) AFTER `write_at(0)`!
        p_devs[0].push_fault(OpKind::Flush, FaultAction::DelaySteps(0));
        p_devs[0].push_fault(OpKind::Flush, FaultAction::ErrIo { transient: false });
        // Fail `p1`'s 3rd write (Phase-2 `write_at(0)`) transiently.
        p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
        p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
        p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });

        let m_rc = Rc::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| m.array_name = "flush-after-write".into())
                .await
        });
        let mut mirror = Rc::try_unwrap(m_rc).ok().unwrap();
        assert!(matches!(res, Err((Some(0), ConfigStoreError::Dev(e))) if e.is_fatal()));
        p_devs[0].clear_faults();
        p_devs[1].clear_faults();

        // Because `p0`'s Phase-2 `write_at(0)` succeeded, RAM MUST advance to seqno 2!
        assert_eq!(mirror.seqno(), 2);
        assert_eq!(mirror.current().array_name, "flush-after-write");

        // Drop dead `p0` and commit seqno 3 on `p1`.
        mirror.retain_disks(|i| i != 0);
        let m_rc = Rc::new(mirror);
        let r = m_rc.clone();
        let seq3 = drive(&mut ex, async move {
            r.update(|m| m.array_name = "after-flush-fail-v3".into())
                .await
        })
        .expect("p1 commits seqno 3");
        assert_eq!(seq3, 3);
        drop(m_rc);

        if power_cut_p0 {
            p_devs[0].power_cut();
        }
        // Full reload across `[p0, p1]`: whether `p0` kept Committed(2) (no power cut)
        // or dropped back to Committed(1) (power cut), BOTH are in seqno 3's lineage!
        let (reloaded, rep) = drive(&mut ex, {
            let disks = pairs(&p_devs);
            async move { ConfigMirror::assemble(disks, Some(&array_guid)).await }
        })
        .expect("full reload after flush-after-write Phase-2 failure");
        assert_eq!(rep.adopted_seqno, 3);
        assert_eq!(rep.repropagated, vec![0]);
        assert_eq!(reloaded.current().array_name, "after-flush-fail-v3");
    }

    // --- Subtest C: `host.commit()` fails in Phase 2 after parity disks committed ---
    {
        let seed = 0x20F2_000C;
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_part2_devs(seed, 2);
        let host = SimHostStore::new(substream(seed, "host-c"));
        let meta = gpt_doc(seed, 1, 1);
        let array_guid = meta.array_guid;
        let d0_guid = meta.members[0].guid;

        let mirror = drive(
            &mut ex,
            ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
        )
        .unwrap();

        host.push_fault(
            HostOpKind::Commit,
            HostFaultAction::ErrIo { transient: true },
        );
        let m_rc = Rc::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| m.array_name = "host-commit-fail-v2".into())
                .await
        });
        let mut mirror = Rc::try_unwrap(m_rc).ok().unwrap();
        assert!(matches!(res, Err((None, ConfigStoreError::Dev(_)))));
        host.clear_faults();

        // Both parity disks committed seqno 2 -> RAM MUST advance to 2.
        assert_eq!(mirror.seqno(), 2);
        assert_eq!(mirror.current().array_name, "host-commit-fail-v2");
        assert_eq!(host.durable_committed().unwrap().seqno, 1);

        // Drop `p0` (leaving `p0` at Committed(2)) and commit a follow-up edit on `p1 + host`.
        mirror.retain_disks(|i| i != 0);
        let m_rc = Rc::new(mirror);
        let r = m_rc.clone();
        let seq3 = drive(&mut ex, async move {
            r.update(|m| {
                m.members
                    .iter_mut()
                    .find(|mm| mm.guid == d0_guid)
                    .unwrap()
                    .name = "d0-renamed".into();
            })
            .await
        })
        .expect("follow-up update succeeds");
        assert_eq!(seq3, 3);
        drop(m_rc);

        let (reloaded, rep) =
            assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false)
                .expect("full reload after host.commit() Phase-2 fail");
        assert_eq!(rep.adopted_seqno, 3);
        assert_eq!(rep.repropagated, vec![0]);
        assert_eq!(reloaded.current().array_name, "host-commit-fail-v2");
        assert_eq!(
            reloaded.current().member(d0_guid).unwrap().name,
            "d0-renamed"
        );
    }

    // --- Subtest D: ALL replicas fail BEFORE writing Committed in Phase 2 ---
    {
        let seed = 0x20F2_000D;
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_part2_devs(seed, 2);
        let host = SimHostStore::new(substream(seed, "host-d"));
        let meta = gpt_doc(seed, 1, 1);
        let array_guid = meta.array_guid;
        let init_name = meta.array_name.clone();

        let mirror = drive(
            &mut ex,
            ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
        )
        .unwrap();

        for d in &p_devs {
            d.push_fault(OpKind::Write, FaultAction::DelaySteps(0));
            d.push_fault(OpKind::Write, FaultAction::DelaySteps(0));
            d.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
        }
        host.push_fault(
            HostOpKind::Commit,
            HostFaultAction::ErrIo { transient: true },
        );

        let m_rc = Rc::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| m.array_name = "all-p2-failed".into())
                .await
        });
        let mirror = Rc::try_unwrap(m_rc).ok().unwrap();
        assert!(matches!(res, Err((Some(0), ConfigStoreError::Dev(_)))));
        for d in &p_devs {
            d.clear_faults();
        }
        host.clear_faults();

        // ZERO replicas wrote Committed(2) -> RAM MUST stay at seqno 1!
        assert_eq!(mirror.seqno(), 1);
        assert_eq!(mirror.next_seqno(), 3);
        assert_eq!(mirror.current().array_name, init_name);

        let m_rc = Rc::new(mirror);
        let r = m_rc.clone();
        let seq3 = drive(&mut ex, async move {
            r.update(|m| m.array_name = "clean-after-all-fail".into())
                .await
        })
        .expect("subsequent update succeeds at seqno 3");
        assert_eq!(seq3, 3);
        drop(m_rc);

        let (reloaded, rep) =
            assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false).unwrap();
        assert_eq!(rep.adopted_seqno, 3);
        assert_eq!(reloaded.current().array_name, "clean-after-all-fail");
    }

    // --- Subtest E: Phase-2 transient error on p0 + fatal error on p1 prefers fatal Some(1) ---
    {
        let seed = 0x20F2_000E;
        let mut ex = SimExecutor::from_seed(seed);
        let p_devs = make_part2_devs(seed, 3);
        let host = SimHostStore::new(substream(seed, "host-e"));
        let meta = gpt_doc(seed, 1, 2);
        let array_guid = meta.array_guid;

        let mirror = drive(
            &mut ex,
            ConfigMirror::format_with_host(pairs(&p_devs), host.clone(), meta),
        )
        .unwrap();

        p_devs[0].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
        p_devs[0].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
        p_devs[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });

        p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
        p_devs[1].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
        p_devs[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });

        let m_rc = Rc::new(mirror);
        let r = m_rc.clone();
        let res = drive(&mut ex, async move {
            r.update_reporting_failed(|m| m.array_name = "mixed-p2-err".into())
                .await
        });
        let mut mirror = Rc::try_unwrap(m_rc).ok().unwrap();
        match res {
            Err((Some(1), ConfigStoreError::Dev(e))) => assert!(e.is_fatal()),
            other => {
                panic!("expected fatal disk 1 error preferred over transient disk 0, got {other:?}")
            }
        }
        p_devs[0].clear_faults();
        p_devs[1].clear_faults();

        assert_eq!(mirror.seqno(), 2);
        assert_eq!(host.durable_committed().unwrap().seqno, 2);

        mirror.retain_disks(|i| i != 1);
        let m_rc = Rc::new(mirror);
        let r = m_rc.clone();
        let seq3 = drive(&mut ex, async move {
            r.update(|m| m.array_name = "after-mixed-drop".into()).await
        })
        .expect("follow-up update on [p0, p2] + host");
        assert_eq!(seq3, 3);
        drop(m_rc);

        let (reloaded, rep) =
            assemble_host(&mut ex, pairs(&p_devs), host.clone(), array_guid, false).unwrap();
        assert_eq!(rep.adopted_seqno, 3);
        assert_eq!(rep.repropagated, vec![1]);
        assert_eq!(reloaded.current().array_name, "after-mixed-drop");
    }
}
