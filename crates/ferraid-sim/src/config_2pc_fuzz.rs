//! Deterministic 1-phase uniform config-mirror chaos fuzzer covering both
//! placements: [`ConfigPlacement::OnDisk`] (member disk 8 KiB metadata
//! partitions + `0..=1` host 8 KiB replica, including optional zero-touch
//! adopted data disks without Partition 2) and [`ConfigPlacement::Host`]
//! (`0` disk replicas + `1` host 8 KiB replica).
//!
//! Determinism: strictly `ChaCha8Rng` via [`crate::substream`]; zero wall
//! clock, zero OS entropy, zero `SmallRng`.

use std::collections::{BTreeMap, BTreeSet};

use ferraid_core::config_store::{
    AssembleReport, ConfigMirror, ConfigStoreError, ConfigUpdateOutcome, FailedReplica, ReplicaId,
    read_best,
};
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta,
    MemberRoleSpec, MemberState, MetaPartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::fuzz::{Failure, FuzzProfile};
use crate::testkit::{drive, make_meta_uuid, make_payload_uuid, make_pool_guid};
use crate::{FaultAction, OpKind, SimDev, SimDevSnapshot, SimExecutor, substream};

const PAGE: u64 = PAGE_SIZE as u64;
const CONFIG_DEV_BYTES: u64 = 2 * PAGE;
const USABLE_LEN: u64 = 128 * 1024;
const ALIGN_STEP: u64 = 4096;
const REGION: u64 = 16384;

crate::define_fuzz_summary! {
    /// Aggregate coverage counters produced by [`fuzz_config_2pc_one`].
    pub struct Config2pcSummary {
        pub on_disk_runs: u64 => "on_disk",
        pub host_only_runs: u64 => "host",
        pub commits: u64 => "commits",
        pub member_mutations: u64 => "member_mut",
        pub fault_rounds: u64 => "fault_rounds",
        pub in_doubt_rounds: u64 => "in_doubt",
        pub multi_replica_faults: u64 => "multi_rep",
        pub retired_disk_checks: u64 => "retired_disk",
        pub force_adopt_checks: u64 => "force_adopt",
        pub pass_through_checks: u64 => "pass_through",
        pub power_cuts: u64 => "power_cuts",
        pub os_rollbacks: u64 => "os_rollbacks",
    }
}

fn make_doc(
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
            has_config.then(|| make_meta_uuid(0xF8, j as u8, seed)),
            None,
        ));
    }
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: placement,
        array_guid: make_pool_guid(
            match placement {
                ConfigPlacement::OnDisk => 0xAA,
                ConfigPlacement::Host => 0xBB,
            },
            0,
            seed,
        ),
        array_name: PoolName::new(format!(
            "{}-{seed}",
            match placement {
                ConfigPlacement::OnDisk => "ondisk",
                ConfigPlacement::Host => "host",
            }
        ))
        .expect("valid pool name"),
        region_size: REGION,
        io_align: DEFAULT_IO_ALIGN,
        members,
    }
}

fn make_config_devs(seed: u64, prefix: &str, count: usize) -> Vec<SimDev> {
    (0..count)
        .map(|j| SimDev::new(CONFIG_DEV_BYTES, substream(seed, &format!("{prefix}-{j}"))))
        .collect()
}

fn disk_meta_ids(meta: &ArrayMeta) -> Vec<MetaPartUuid> {
    meta.members
        .iter()
        .filter_map(|m| m.meta_part_uuid)
        .collect()
}

fn tagged_replicas(
    disks: &[SimDev],
    disk_ids: &[MetaPartUuid],
    host: Option<&SimDev>,
) -> Vec<(SimDev, ReplicaId)> {
    assert_eq!(disks.len(), disk_ids.len());
    let mut out: Vec<(SimDev, ReplicaId)> = disks
        .iter()
        .zip(disk_ids.iter())
        .map(|(d, &meta_uuid)| (d.clone(), ReplicaId::Disk(meta_uuid)))
        .collect();
    if let Some(h) = host {
        out.push((h.clone(), ReplicaId::Host(0)));
    }
    out
}

fn assemble_all(
    ex: &mut SimExecutor,
    disks: &[SimDev],
    disk_ids: &[MetaPartUuid],
    host: Option<&SimDev>,
    expect_guid: PoolGuid,
) -> Result<(ConfigMirror<SimDev>, AssembleReport), ConfigStoreError> {
    let replicas = tagged_replicas(disks, disk_ids, host);
    drive(ex, async move {
        ConfigMirror::assemble(replicas, Some(&expect_guid)).await
    })
}

struct VerifyTarget<'a> {
    seed: u64,
    profile: FuzzProfile,
    array_guid: PoolGuid,
    disks: &'a [SimDev],
    disk_ids: &'a [MetaPartUuid],
    host: Option<&'a SimDev>,
}

fn verify_converged_state(
    target: &VerifyTarget<'_>,
    context: &str,
    ex: &mut SimExecutor,
    mirror: &ConfigMirror<SimDev>,
    committed_seqno: u64,
    committed_model: &BTreeMap<u64, PoolName>,
    known_names: &BTreeSet<PoolName>,
) -> Result<(), Failure> {
    let seed = target.seed;
    let profile = Some(target.profile);
    let seq = mirror.seqno();
    if seq < committed_seqno {
        return Err(Failure::config_2pc(
            seed,
            profile,
            format!("{context}: seqno regressed {seq} < {committed_seqno}"),
        ));
    }
    let current = mirror.current();
    if !known_names.contains(&current.array_name) {
        return Err(Failure::config_2pc(
            seed,
            profile,
            format!(
                "{context}: seqno {seq} converged to unknown name {:?}",
                current.array_name
            ),
        ));
    }
    if let Some(expected_name) = committed_model.get(&seq)
        && &current.array_name != expected_name
    {
        return Err(Failure::config_2pc(
            seed,
            profile,
            format!(
                "{context}: seqno {seq} name mismatch: got {:?}, expected {:?}",
                current.array_name, expected_name
            ),
        ));
    }
    let active_disk_uuids: BTreeSet<MetaPartUuid> = current
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok)
        .filter_map(|m| m.meta_part_uuid)
        .collect();
    for (idx, (dev, origin)) in tagged_replicas(target.disks, target.disk_ids, target.host)
        .into_iter()
        .enumerate()
    {
        if let ReplicaId::Disk(mpu) = origin
            && !active_disk_uuids.contains(&mpu)
        {
            continue;
        }
        let best = drive(ex, {
            let d = dev;
            let guid = target.array_guid;
            async move { read_best(&d, Some(&guid)).await }
        })
        .map_err(|e| {
            Failure::config_2pc(
                seed,
                profile,
                format!("{context}: {origin:?} {idx} read_best err: {e}"),
            )
        })?
        .ok_or_else(|| {
            Failure::config_2pc(
                seed,
                profile,
                format!("{context}: {origin:?} {idx} missing config slot"),
            )
        })?;
        if best.seqno != seq || best.meta != current {
            return Err(Failure::config_2pc(
                seed,
                profile,
                format!(
                    "{context}: {origin:?} {idx} slot mismatch (seq={}, expected={seq})",
                    best.seqno
                ),
            ));
        }
    }
    Ok(())
}

/// Apply a valid member mutation that keeps all config-bearing disks `Ok`
/// (bumping `parity_epoch`, toggling non-config data disks `Ok <-> Failed`, or
/// growing `usable_bytes` uniformly).
fn apply_member_mutation(doc: &mut ArrayMeta, rng: &mut ChaCha8Rng, new_name: PoolName) {
    doc.array_name = new_name;
    let choice = rng.random_range(0..3u8);
    match choice {
        // Bump parity_epoch on one parity member.
        0 => {
            let parity_indices: Vec<usize> = doc
                .members
                .iter()
                .enumerate()
                .filter_map(|(i, m)| {
                    matches!(m.role_spec, MemberRoleSpec::Parity { .. }).then_some(i)
                })
                .collect();
            if !parity_indices.is_empty() {
                let idx = parity_indices[rng.random_range(0..parity_indices.len())];
                if let MemberRoleSpec::Parity {
                    ref mut parity_epoch,
                    ..
                } = doc.members[idx].role_spec
                    && let Some(next) = parity_epoch.checked_add(1)
                {
                    *parity_epoch = next;
                }
            }
        }
        // Toggle a non-config data member Ok <-> Failed if one exists (adopted zero-touch disk).
        1 => {
            let non_cfg_data: Vec<usize> = doc
                .members
                .iter()
                .enumerate()
                .filter_map(|(i, m)| {
                    (matches!(m.role_spec, MemberRoleSpec::Data { .. })
                        && m.meta_part_uuid.is_none())
                    .then_some(i)
                })
                .collect();
            if !non_cfg_data.is_empty() {
                let idx = non_cfg_data[rng.random_range(0..non_cfg_data.len())];
                doc.members[idx].state = match doc.members[idx].state {
                    MemberState::Ok => MemberState::Failed,
                    MemberState::Failed | MemberState::Clearing | MemberState::Syncing => {
                        MemberState::Ok
                    }
                };
            }
        }
        // Grow parity usable_bytes by one aligned step (always satisfies parity >= max data).
        _ => {
            for m in &mut doc.members {
                if matches!(m.role_spec, MemberRoleSpec::Parity { .. }) {
                    m.usable_bytes = m.usable_bytes.saturating_add(ALIGN_STEP);
                }
            }
        }
    }
}

/// Clear all faults on every replica in `disks` and `host`.
fn clear_all_faults(disks: &[SimDev], host: Option<&SimDev>) {
    for d in disks {
        d.clear_faults();
    }
    if let Some(h) = host {
        h.clear_faults();
    }
}

/// Exercise `InDoubt` seqno monotonicity + `read_agree_tagged` retired-disk
/// ignoring + active-disk `InDoubt` `LineageDiverged` barrier + `force_adopt`:
///
/// 1. Sub-check A (retired disk — catches `canary-config-reuse-seqno`!):
///    - Fault `d0` on `Flush` (writes volatile `seq = S+1` `"indoubt-ret"`,
///      then fails flush) and fault all remaining replicas on `Write` ->
///      `ConfigUpdateOutcome::InDoubt { seqno: S+1 }`.
///    - Prune `d0` and commit `"eject-d0"` marking `d0`'s member `Failed`.
///    - Under real code: survivors commit `S+2`, marking `d0` `Failed`; full
///      `assemble` ignores retired `d0` cleanly and converges to `S+2`!
///    - Under `canary-config-reuse-seqno`: survivors reuse `S+1` for
///      `"eject-d0"`; full `assemble` sees two different hashes at `S+1` and
///      fails with `ConfigStoreError::Diverged` ("has divergent content across
///      replicas")!
/// 2. Sub-check B (active disk `InDoubt` barrier + `force_adopt` recovery):
///    - Same `InDoubt` on `d0` (`volatile S+1`), prune `d0`, commit `"active-b"`
///      leaving `d0` `Ok` -> survivors commit `S+2` (`parent_hash = H_S != H_A`).
///    - Full `read_agree` MUST refuse with `LineageDiverged { older_seq: S+1,
///      newer_seq: S+2, replicas }` (never silently dropping an active fork!).
///    - `ConfigMirror::force_adopt` accepting survivor disk 1 resolves the
///      conflict cleanly to `S+3` across all replicas.
fn check_in_doubt_and_retired_disk_invariants(
    seed: u64,
    profile: FuzzProfile,
    ex: &mut SimExecutor,
) -> Result<(), Failure> {
    let fail = |ctx: String| Failure::config_2pc(seed, Some(profile), ctx);
    let sub_seed = seed ^ 0x14D0_0B70_0000_0001;

    // --- Sub-check A: InDoubt + mark retired Failed (catches canary-config-reuse-seqno) ---
    {
        let init_meta = make_doc(sub_seed, 2, 1, ConfigPlacement::OnDisk, false);
        let disk_ids = disk_meta_ids(&init_meta);
        let disks = make_config_devs(sub_seed, "id-a-disk", disk_ids.len());
        let host = make_config_devs(sub_seed, "id-a-host", 1).pop().unwrap();
        let guid = init_meta.array_guid;
        let d0_meta_uuid = disk_ids[0];

        let mirror = drive(
            ex,
            ConfigMirror::format(tagged_replicas(&disks, &disk_ids, Some(&host)), init_meta),
        )
        .map_err(|e| fail(format!("in-doubt-A format: {e}")))?;

        // Fault d0 on Flush (volatile seqno 2 lands, flush fails) and every other replica on Write.
        disks[0].push_fault(OpKind::Flush, FaultAction::ErrIo { transient: false });
        for d in disks.iter().skip(1) {
            d.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
        }
        host.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });

        let (mut surv, out_a) = drive(ex, async move {
            let mut m = mirror;
            let r = m
                .update_reporting_failed(|doc| {
                    doc.array_name = PoolName::new("indoubt-ret").expect("valid pool name");
                })
                .await;
            (m, r)
        });
        clear_all_faults(&disks, Some(&host));

        if !matches!(out_a, ConfigUpdateOutcome::InDoubt { seqno: 2, .. }) {
            return Err(fail(format!(
                "in-doubt-A expected InDoubt {{ seqno: 2 }}, got {out_a:?}"
            )));
        }
        if surv.seqno() != 1 {
            return Err(fail(format!(
                "in-doubt-A must not advance RAM seqno (got {})",
                surv.seqno()
            )));
        }

        // Prune dead d0 and mark d0 Failed on survivors.
        surv.retain_replicas(|i| i != 0);
        let (surv_after, s_eject) = drive(ex, async move {
            let r = surv
                .update(|doc| {
                    doc.array_name = PoolName::new("eject-d0").expect("valid pool name");
                    if let Some(mem) = doc
                        .members
                        .iter_mut()
                        .find(|m| m.meta_part_uuid == Some(d0_meta_uuid))
                    {
                        mem.state = MemberState::Failed;
                    }
                })
                .await;
            (surv, r)
        });
        let s_eject = s_eject.map_err(|e| fail(format!("in-doubt-A eject update: {e}")))?;
        drop(surv_after);

        // Full reassemble including stale volatile d0:
        // - Real code: s_eject == 3, d0 is Failed in best.meta -> cleanly ignored, converges to 3!
        // - canary-config-reuse-seqno: s_eject == 2 -> Diverged { seqno: 2 } ("has divergent content across replicas")!
        let (rejoined, rep) = assemble_all(ex, &disks, &disk_ids, Some(&host), guid)
            .map_err(|e| fail(format!("in-doubt-A reassemble: {e}")))?;
        if rejoined.seqno() != s_eject || rejoined.current().array_name != "eject-d0" {
            return Err(fail(format!(
                "in-doubt-A unexpected converged state: seq={} name={:?} rep={rep:?}",
                rejoined.seqno(),
                rejoined.current().array_name
            )));
        }
    }

    // --- Sub-check B: InDoubt on active disk -> LineageDiverged -> force_adopt ---
    {
        let sub_b = sub_seed ^ 0xBBBB;
        let init_meta = make_doc(sub_b, 2, 1, ConfigPlacement::OnDisk, false);
        let disk_ids = disk_meta_ids(&init_meta);
        let disks = make_config_devs(sub_b, "id-b-disk", disk_ids.len());
        let host = make_config_devs(sub_b, "id-b-host", 1).pop().unwrap();
        let guid = init_meta.array_guid;

        let mirror = drive(
            ex,
            ConfigMirror::format(tagged_replicas(&disks, &disk_ids, Some(&host)), init_meta),
        )
        .map_err(|e| fail(format!("in-doubt-B format: {e}")))?;

        disks[0].push_fault(OpKind::Flush, FaultAction::ErrIo { transient: false });
        for d in disks.iter().skip(1) {
            d.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
        }
        host.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });

        let (mut surv, out_a) = drive(ex, async move {
            let mut m = mirror;
            let r = m
                .update_reporting_failed(|doc| {
                    doc.array_name = PoolName::new("indoubt-active").expect("valid pool name");
                })
                .await;
            (m, r)
        });
        clear_all_faults(&disks, Some(&host));

        if !matches!(out_a, ConfigUpdateOutcome::InDoubt { seqno: 2, .. }) {
            return Err(fail(format!(
                "in-doubt-B expected InDoubt {{ seqno: 2 }}, got {out_a:?}"
            )));
        }

        // Prune d0 WITHOUT marking it Failed, then commit branch-B on survivors.
        surv.retain_replicas(|i| i != 0);
        let s_b = drive(ex, async move {
            surv.update(|doc| {
                doc.array_name = PoolName::new("active-branch-b").expect("valid pool name");
            })
            .await
        })
        .map_err(|e| fail(format!("in-doubt-B branch-B commit: {e}")))?;

        // Warm reassemble with active d0 still at volatile seqno 2 MUST refuse!
        let err = assemble_all(ex, &disks, &disk_ids, Some(&host), guid)
            .err()
            .ok_or_else(|| fail("in-doubt-B active fork unexpectedly succeeded".into()))?;
        match err {
            ConfigStoreError::LineageDiverged {
                older_seq: 2,
                newer_seq,
                ref replicas,
            } if newer_seq == s_b && replicas.len() >= 2 => {}
            other => {
                return Err(fail(format!(
                    "in-doubt-B expected LineageDiverged(2, {s_b}), got: {other}"
                )));
            }
        }

        // Resolve via `force_adopt` accepting survivor disk 1.
        let adopted_doc = drive(ex, {
            let d = disks[1].clone();
            async move { read_best(&d, Some(&guid)).await }
        })
        .map_err(|e| fail(format!("in-doubt-B read_best d1: {e}")))?
        .ok_or_else(|| fail("in-doubt-B d1 missing".into()))?;

        let all_reps: Vec<_> = tagged_replicas(&disks, &disk_ids, Some(&host))
            .into_iter()
            .map(|(d, id)| (d, id, ()))
            .collect();
        let forced = drive(ex, async move {
            ConfigMirror::force_adopt(all_reps, &adopted_doc, 0).await
        })
        .map_err(|e| fail(format!("in-doubt-B force_adopt: {e}")))?;
        if forced.seqno() != s_b + 1 || forced.current().array_name != "active-branch-b" {
            return Err(fail(format!(
                "in-doubt-B force_adopt wrong state: seq={} name={:?}",
                forced.seqno(),
                forced.current().array_name
            )));
        }
        // Clean pass-through assemble after force_adopt must succeed with 0 repairs.
        let (_, rep) = assemble_all(ex, &disks, &disk_ids, Some(&host), guid)
            .map_err(|e| fail(format!("in-doubt-B post-force_adopt assemble: {e}")))?;
        if !rep.repropagated.is_empty() || rep.adopted_seqno != s_b + 1 {
            return Err(fail(format!(
                "in-doubt-B post-force_adopt not converged: {rep:?}"
            )));
        }
    }

    Ok(())
}

/// Run one deterministic multi-round 1-phase uniform config-mirror chaos scenario.
///
/// Deterministically chooses [`ConfigPlacement::OnDisk`] (member disk 8 KiB
/// metadata partitions + `0..=1` host 8 KiB replica, optionally with an adopted
/// zero-touch data disk) or [`ConfigPlacement::Host`] (`0` disks + `1` host
/// 8 KiB replica), exercising clean commits, member mutations, single-phase
/// disk/host faults (including `InDoubt` and multi-replica faults), retired-disk
/// ignoring with `canary-config-reuse-seqno` detection, active-fork `LineageDiverged`
/// with `force_adopt`, mid-update power cuts, and OS snapshot rollbacks (1-step
/// auto roll-forward vs `>= 2`-step refusal with `force_adopt`).
pub fn fuzz_config_2pc_one(seed: u64, profile: FuzzProfile) -> Result<Config2pcSummary, Failure> {
    let fail = |ctx: String| Failure::config_2pc(seed, Some(profile), ctx);
    let mut rng: ChaCha8Rng = substream(seed, "2pc-chaos-driver");
    let mut summary = Config2pcSummary::default();

    let placement = if rng.random_bool(0.75) {
        ConfigPlacement::OnDisk
    } else {
        ConfigPlacement::Host
    };
    let n_parity: usize = rng.random_range(1..=3);
    let n_data: usize = rng.random_range(1..=3);

    let (disks, has_host, init_meta) = match placement {
        ConfigPlacement::Host => {
            summary.host_only_runs += 1;
            (
                Vec::new(),
                true,
                make_doc(seed, n_data, n_parity, ConfigPlacement::Host, false),
            )
        }
        ConfigPlacement::OnDisk => {
            summary.on_disk_runs += 1;
            let adopt_first_data = rng.random_bool(0.35);
            let meta = make_doc(
                seed,
                n_data,
                n_parity,
                ConfigPlacement::OnDisk,
                adopt_first_data,
            );
            let n_disks = disk_meta_ids(&meta).len();
            let hh = if n_disks == 1 {
                true
            } else {
                rng.random_bool(0.8)
            };
            (make_config_devs(seed, "p2-meta", n_disks), hh, meta)
        }
    };
    let is_host_only = matches!(placement, ConfigPlacement::Host);
    let disk_ids = disk_meta_ids(&init_meta);
    let host_dev = has_host.then(|| make_config_devs(seed, "host", 1).pop().unwrap());
    let host = host_dev.as_ref();
    let array_guid = init_meta.array_guid;

    let mut ex = SimExecutor::from_seed(seed);
    let mut mirror = drive(
        &mut ex,
        ConfigMirror::format(tagged_replicas(&disks, &disk_ids, host), init_meta.clone()),
    )
    .map_err(|e| fail(format!("initial format failed: {e}")))?;

    let target = VerifyTarget {
        seed,
        profile,
        array_guid,
        disks: &disks,
        disk_ids: &disk_ids,
        host,
    };
    let mut committed_model: BTreeMap<u64, PoolName> = BTreeMap::new();
    committed_model.insert(1, init_meta.array_name.clone());
    let mut known_names: BTreeSet<PoolName> = BTreeSet::new();
    known_names.insert(init_meta.array_name.clone());
    let mut committed_seqno = 1u64;
    // Track both a 1-step-behind host snapshot and a >=2-step-behind stale snapshot.
    let mut prev_host_snap: Option<(u64, SimDevSnapshot)> = host.map(|h| (1, h.snapshot()));
    let mut stale_host_snap: Option<(u64, SimDevSnapshot)> = host.map(|h| (1, h.snapshot()));
    let mut edit_id = 1u64;

    let rounds: usize = match profile {
        FuzzProfile::Smoke => rng.random_range(8..=12),
        FuzzProfile::Standard => rng.random_range(14..=22),
        FuzzProfile::Deep => rng.random_range(22..=34),
    };
    for round in 0..rounds {
        let op: u8 = rng.random_range(0..12);
        match op {
            // Clean 1-phase commit.
            0..=3 => {
                summary.commits += 1;
                if let Some(h) = host {
                    prev_host_snap = Some((committed_seqno, h.snapshot()));
                }
                edit_id += 1;
                let name =
                    PoolName::new(format!("s{seed}-r{round}-e{edit_id}")).expect("valid pool name");
                let n = name.clone();
                let (m_out, res) = drive(&mut ex, async move {
                    let mut m = mirror;
                    let r = m.update(|doc| doc.array_name = n).await;
                    (m, r)
                });
                mirror = m_out;
                let s = res.map_err(|e| fail(format!("round {round} clean update failed: {e}")))?;
                if s <= committed_seqno {
                    return Err(fail(format!(
                        "round {round} seqno did not advance: {s} <= {committed_seqno}"
                    )));
                }
                committed_seqno = s;
                committed_model.insert(s, name.clone());
                known_names.insert(name);
                verify_converged_state(
                    &target,
                    &format!("round {round} post-commit"),
                    &mut ex,
                    &mirror,
                    committed_seqno,
                    &committed_model,
                    &known_names,
                )?;
                if let Some(h) = host
                    && rng.random_bool(0.2)
                {
                    stale_host_snap = Some((committed_seqno, h.snapshot()));
                }
            }
            // Member mutation (parity_epoch bump, non-config state toggle, parity grow).
            4 => {
                summary.member_mutations += 1;
                summary.commits += 1;
                if let Some(h) = host {
                    prev_host_snap = Some((committed_seqno, h.snapshot()));
                }
                edit_id += 1;
                let name = PoolName::new(format!("mut-s{seed}-r{round}-e{edit_id}"))
                    .expect("valid pool name");
                let mut m_rng = substream(seed, &format!("1p-mut-{round}"));
                let n = name.clone();
                let (m_out, res) = drive(&mut ex, async move {
                    let mut m = mirror;
                    let r = m
                        .update(|doc| apply_member_mutation(doc, &mut m_rng, n))
                        .await;
                    (m, r)
                });
                mirror = m_out;
                let s =
                    res.map_err(|e| fail(format!("round {round} member mutation failed: {e}")))?;
                if s <= committed_seqno {
                    return Err(fail(format!(
                        "round {round} member mutation seqno did not advance: {s} <= {committed_seqno}"
                    )));
                }
                committed_seqno = s;
                committed_model.insert(s, name.clone());
                known_names.insert(name);
                verify_converged_state(
                    &target,
                    &format!("round {round} post-member-mutation"),
                    &mut ex,
                    &mirror,
                    committed_seqno,
                    &committed_model,
                    &known_names,
                )?;
            }
            // Faulted 1-phase disk/host write or flush error + optional host read EIO + roll_forward.
            5..=8 => {
                summary.fault_rounds += 1;
                edit_id += 1;
                let name = PoolName::new(format!("fault-s{seed}-r{round}-e{edit_id}"))
                    .expect("valid pool name");
                known_names.insert(name.clone());

                let transient = rng.random_bool(0.6);
                let all_reps_len = disks.len() + usize::from(has_host);
                let hit_host = disks.is_empty() || (has_host && rng.random_bool(0.4));
                let (victim_dev, expected_victim) = if hit_host {
                    (
                        host.expect("host present"),
                        FailedReplica {
                            index: disks.len(),
                            id: ReplicaId::Host(0),
                        },
                    )
                } else {
                    let i = rng.random_range(0..disks.len());
                    (
                        &disks[i],
                        FailedReplica {
                            index: i,
                            id: ReplicaId::Disk(disk_ids[i]),
                        },
                    )
                };

                let fault_op = if rng.random_bool(0.55) {
                    OpKind::Write
                } else {
                    OpKind::Flush
                };
                victim_dev.push_fault(fault_op, FaultAction::ErrIo { transient });

                let mut armed_multi = false;
                if all_reps_len >= 3 && rng.random_bool(0.35) {
                    let other_idx = (expected_victim.index + 1) % all_reps_len;
                    let other_dev = if other_idx < disks.len() {
                        &disks[other_idx]
                    } else {
                        host.expect("host present")
                    };
                    other_dev.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
                    armed_multi = true;
                    summary.multi_replica_faults += 1;
                }

                let n = name.clone();
                let (surviving, res) = drive(&mut ex, async move {
                    let mut m = mirror;
                    let r = m.update_reporting_failed(|doc| doc.array_name = n).await;
                    (m, r)
                });
                let reported_victim = res
                    .failed()
                    .iter()
                    .find_map(|(rep, _)| (*rep).filter(|r| armed_multi || *r == expected_victim));
                if reported_victim.is_none() {
                    return Err(fail(format!(
                        "round {round} expected failed replica {expected_victim:?}, got {res:?}"
                    )));
                }
                committed_seqno = committed_seqno.max(surviving.seqno());
                clear_all_faults(&disks, host);

                // On `OnDisk` with a host replica, occasionally inject a read EIO
                // on `Host(0)` during `read_agree` when at least one disk replica
                // holds the latest commit (faulting every disk on write AND the
                // sole surviving host on read would destroy every copy of the
                // new seqno).
                let any_disk_succeeded = (0..disks.len()).any(|i| {
                    !res.failed()
                        .iter()
                        .any(|(rep, _)| rep.is_some_and(|r| r.index == i))
                });
                let read_fault_host =
                    !is_host_only && has_host && any_disk_succeeded && rng.random_bool(0.35);
                if read_fault_host {
                    host.expect("host present")
                        .push_fault(OpKind::Read, FaultAction::ErrIo { transient: true });
                }

                let mirror_ro = drive(&mut ex, {
                    let replicas = tagged_replicas(&disks, &disk_ids, host);
                    async move { ConfigMirror::read_agree(replicas, Some(&array_guid)).await }
                })
                .map_err(|e| fail(format!("round {round} post-fault read_agree failed: {e}")))?;

                clear_all_faults(&disks, host);

                let (reassembled, report) = drive(&mut ex, async move {
                    let mut m = mirror_ro;
                    let rep = m.roll_forward().await;
                    (m, rep)
                });
                let report = report.map_err(|e| {
                    fail(format!("round {round} post-fault roll_forward failed: {e}"))
                })?;

                if read_fault_host {
                    let host_idx = disks.len();
                    if !report.repropagated.contains(&host_idx) {
                        return Err(fail(format!(
                            "round {round} host (replica {host_idx}) read-errored during read_agree but was not repropagated: {:?}",
                            report.repropagated
                        )));
                    }
                }

                verify_converged_state(
                    &target,
                    &format!("round {round} post-fault"),
                    &mut ex,
                    &reassembled,
                    committed_seqno,
                    &committed_model,
                    &known_names,
                )?;
                committed_model
                    .entry(reassembled.seqno())
                    .or_insert_with(|| reassembled.current().array_name);
                // Pass-through check: immediate clean re-assemble does zero repairs.
                summary.pass_through_checks += 1;
                let (pt_mirror, pt_report) =
                    assemble_all(&mut ex, &disks, &disk_ids, host, array_guid)
                        .map_err(|e| fail(format!("round {round} pass-through assemble: {e}")))?;
                if !pt_report.repropagated.is_empty()
                    || pt_report.torn_adopted
                    || pt_mirror.seqno() != reassembled.seqno()
                {
                    return Err(fail(format!(
                        "round {round} post-fault pass-through assemble was not a no-op: {pt_report:?}"
                    )));
                }
                committed_seqno = pt_mirror.seqno();
                mirror = pt_mirror;
            }
            // Mid-update power cut (optionally + host OS snapshot rollback).
            _ => {
                summary.power_cuts += 1;
                if let Some(h) = host {
                    prev_host_snap = Some((committed_seqno, h.snapshot()));
                }
                edit_id += 1;
                let name = PoolName::new(format!("cut-s{seed}-r{round}-e{edit_id}"))
                    .expect("valid pool name");
                known_names.insert(name.clone());

                {
                    let mut m = mirror;
                    ex.spawn(async move {
                        let _ = m.update(|doc| doc.array_name = name).await;
                    });
                }
                let steps = if is_host_only {
                    rng.random_range(1..=10)
                } else {
                    rng.random_range(1..=20)
                };
                for _ in 0..steps {
                    ex.step();
                }
                ex.clear_tasks();

                for d in &disks {
                    d.power_cut();
                }
                if let Some(h) = host {
                    h.power_cut();
                }

                // On `OnDisk` with a host replica, test OS snapshot rollback:
                // - Rolling back `Host(0)` to `prev_host_snap` (1 step behind
                //   pre-cut seqno): auto rolls forward if disks stayed at pre-cut
                //   seqno, or refuses with `LineageDiverged` if disks advanced to
                //   pre-cut + 1 (lag 2!), which `force_adopt` resolves cleanly.
                // - Rolling back `Host(0)` to `stale_host_snap` (`>= 2` behind):
                //   MUST refuse with `LineageDiverged` (uniform replica rule!),
                //   then `force_adopt` repairs `Host(0)`.
                let mut rolled_host_seq: Option<u64> = None;
                if !is_host_only
                    && let Some(h) = host
                    && rng.random_bool(0.35)
                {
                    let use_stale = stale_host_snap
                        .as_ref()
                        .is_some_and(|(s, _)| committed_seqno.saturating_sub(*s) >= 2)
                        && rng.random_bool(0.5);
                    if use_stale {
                        let (s, ref snap) = *stale_host_snap.as_ref().unwrap();
                        h.restore(snap);
                        rolled_host_seq = Some(s);
                        summary.os_rollbacks += 1;
                    } else if let Some((s, ref snap)) = prev_host_snap {
                        h.restore(snap);
                        rolled_host_seq = Some(s);
                        summary.os_rollbacks += 1;
                    }
                }

                let reassembled = match assemble_all(&mut ex, &disks, &disk_ids, host, array_guid) {
                    Ok((m, _)) => {
                        if let Some(rs) = rolled_host_seq
                            && m.seqno().saturating_sub(rs) >= 2
                        {
                            return Err(fail(format!(
                                "round {round} host rolled back by >=2 ({rs} vs {}) was NOT refused!",
                                m.seqno()
                            )));
                        }
                        m
                    }
                    Err(ConfigStoreError::LineageDiverged {
                        older_seq,
                        newer_seq,
                        ref replicas,
                    }) if rolled_host_seq == Some(older_seq)
                        && newer_seq.saturating_sub(older_seq) >= 2
                        && !replicas.is_empty() =>
                    {
                        // Expected lag >= 2 refusal! Resolve cleanly via `force_adopt`
                        // adopting the highest-seqno disk replica.
                        summary.force_adopt_checks += 1;
                        let mut best_disk_doc = None;
                        for d in &disks {
                            if let Some(doc) = drive(&mut ex, {
                                let dev = d.clone();
                                async move { read_best(&dev, Some(&array_guid)).await }
                            })
                            .map_err(|e| fail(format!("round {round} read_best disk: {e}")))?
                                && best_disk_doc.as_ref().is_none_or(
                                    |b: &ferraid_core::config_store::DecodedConfigPage| {
                                        doc.seqno > b.seqno
                                    },
                                )
                            {
                                best_disk_doc = Some(doc);
                            }
                        }
                        let adopted_doc = best_disk_doc
                            .ok_or_else(|| fail(format!("round {round} no readable disk doc")))?;
                        let chosen_name = adopted_doc.meta.array_name.clone();
                        let reps: Vec<_> = tagged_replicas(&disks, &disk_ids, host)
                            .into_iter()
                            .map(|(d, id)| (d, id, ()))
                            .collect();
                        let forced = drive(&mut ex, async move {
                            ConfigMirror::force_adopt(reps, &adopted_doc, 0).await
                        })
                        .map_err(|e| fail(format!("round {round} force_adopt failed: {e}")))?;
                        committed_model.insert(forced.seqno(), chosen_name.clone());
                        known_names.insert(chosen_name);
                        forced
                    }
                    Err(e) => {
                        return Err(fail(format!("round {round} post-cut assemble failed: {e}")));
                    }
                };
                verify_converged_state(
                    &target,
                    &format!("round {round} post-cut"),
                    &mut ex,
                    &reassembled,
                    committed_seqno,
                    &committed_model,
                    &known_names,
                )?;
                committed_seqno = reassembled.seqno();
                committed_model
                    .entry(committed_seqno)
                    .or_insert_with(|| reassembled.current().array_name);
                mirror = reassembled;
            }
        }
    }

    // Exercise `InDoubt` seqno monotonicity (`canary-config-reuse-seqno`),
    // retired-disk ignoring, active-fork `LineageDiverged`, and `force_adopt`.
    summary.in_doubt_rounds += 1;
    summary.retired_disk_checks += 1;
    summary.force_adopt_checks += 1;
    check_in_doubt_and_retired_disk_invariants(seed, profile, &mut ex)?;

    Ok(summary)
}

/// Assert that the default config fuzzer ([`FuzzProfile::Standard`]) catches
/// the named canary bug within `max_seeds` deterministic seeds, with failure
/// context containing `expect_substr`.
pub fn assert_2pc_fuzzer_catches_canary(name: &str, max_seeds: u64, expect_substr: &str) {
    for k in 0..max_seeds {
        let seed = 0xCA4A_0000 + k;
        if let Err(f) = fuzz_config_2pc_one(seed, FuzzProfile::Standard) {
            assert!(
                f.context.contains(expect_substr),
                "canary '{name}' failed on seed {seed:#x} (iter {k}) with unexpected context \
                 (expected substring {expect_substr:?}): {f}"
            );
            eprintln!("canary '{name}' caught on seed {seed:#x} (iter {k}): {f}");
            return;
        }
    }
    panic!("default config fuzzer (Standard) failed to catch canary '{name}' in {max_seeds} seeds");
}
