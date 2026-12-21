//! Deterministic 2PC config-mirror chaos fuzzer covering all three placements:
//! [`ConfigPlacement::All`] (member disk 8 KiB metadata partitions + 1..=2
//! host 8 KiB replicas), [`ConfigPlacement::Parity`] (parity disk 8 KiB
//! metadata partitions + 0..=2 host 8 KiB replicas), and
//! [`ConfigPlacement::Host`] (0 disk replicas + 2..=3 host 8 KiB replicas).
//!
//! Determinism: strictly `ChaCha8Rng` via [`crate::substream`]; zero wall
//! clock, zero OS entropy, zero `SmallRng`.

use std::collections::{BTreeMap, BTreeSet};

use ferraid_core::config_store::{
    AssembleReport, CommitPhase, ConfigMirror, ConfigStoreError, FailedReplica, ReplicaId,
    read_best, read_both_slots,
};
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid,
    MAX_LINEAGE_ENTRIES, MemberMeta, MemberRoleSpec, MemberState, MetaPartUuid, PayloadPartUuid,
    PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::fuzz::{Failure, FuzzProfile};
use crate::testkit::drive;
use crate::{FaultAction, OpKind, SimDev, SimDevSnapshot, SimExecutor, substream};

const PAGE: u64 = PAGE_SIZE as u64;
const CONFIG_DEV_BYTES: u64 = 2 * PAGE;
const USABLE_LEN: u64 = 128 * 1024;
const GRANULE: u64 = 4096;
const REGION: u64 = 16384;

/// Aggregate coverage counters produced by [`fuzz_config_2pc_one`].
#[derive(Debug, Default, Clone, Copy)]
pub struct Config2pcSummary {
    pub commits: u64,
    pub fault_rounds: u64,
    pub power_cuts: u64,
    pub os_rollbacks: u64,
    pub disk_and_host_runs: u64,
    pub parity_placement_runs: u64,
    pub host_only_runs: u64,
    pub vanish_rejoin_rounds: u64,
    pub stale_failed_subsets: u64,
    pub member_mutations: u64,
    pub chained_faults: u64,
    pub multi_replica_faults: u64,
    pub pass_through_checks: u64,
}

impl std::ops::AddAssign for Config2pcSummary {
    fn add_assign(&mut self, rhs: Self) {
        self.commits += rhs.commits;
        self.fault_rounds += rhs.fault_rounds;
        self.power_cuts += rhs.power_cuts;
        self.os_rollbacks += rhs.os_rollbacks;
        self.disk_and_host_runs += rhs.disk_and_host_runs;
        self.parity_placement_runs += rhs.parity_placement_runs;
        self.host_only_runs += rhs.host_only_runs;
        self.vanish_rejoin_rounds += rhs.vanish_rejoin_rounds;
        self.stale_failed_subsets += rhs.stale_failed_subsets;
        self.member_mutations += rhs.member_mutations;
        self.chained_faults += rhs.chained_faults;
        self.multi_replica_faults += rhs.multi_replica_faults;
        self.pass_through_checks += rhs.pass_through_checks;
    }
}

fn make_guid(tag: u8, idx: u8, salt: u64) -> Guid {
    let mut b = [0u8; 16];
    b[0] = tag;
    b[1] = idx;
    b[2..10].copy_from_slice(&salt.to_le_bytes());
    for (k, byte) in b[10..].iter_mut().enumerate() {
        *byte = tag.wrapping_mul(37).wrapping_add(idx).wrapping_add(k as u8);
    }
    Guid(b)
}

fn make_payload_uuid(tag: u8, idx: u8, salt: u64) -> PayloadPartUuid {
    PayloadPartUuid::try_new(make_guid(tag, idx, salt)).expect("non-zero payload part uuid")
}

fn make_meta_uuid(tag: u8, idx: u8, salt: u64) -> MetaPartUuid {
    MetaPartUuid::try_new(make_guid(tag, idx, salt)).expect("non-zero meta part uuid")
}

fn make_pool_guid(tag: u8, idx: u8, salt: u64) -> PoolGuid {
    PoolGuid::try_new(make_guid(tag, idx, salt)).expect("non-zero pool guid")
}

fn make_doc(
    seed: u64,
    n_data: usize,
    n_parity: usize,
    n_hosts: usize,
    placement: ConfigPlacement,
) -> ArrayMeta {
    let data_has_config = matches!(placement, ConfigPlacement::All);
    let parity_has_config = matches!(placement, ConfigPlacement::All | ConfigPlacement::Parity);
    let mut members = Vec::with_capacity(n_data + n_parity);
    for i in 0..n_data {
        members.push(MemberMeta::new_data(
            make_payload_uuid(0xD0, i as u8, seed),
            DataSlot::new(i as u8).expect("valid data slot"),
            MemberState::Ok,
            USABLE_LEN,
            data_has_config.then(|| make_meta_uuid(0xF0, i as u8, seed)),
        ));
    }
    for j in 0..n_parity {
        members.push(MemberMeta::new_parity(
            make_payload_uuid(0xE0, j as u8, seed),
            ParityKind::try_from(j as u8).expect("valid parity kind"),
            MemberState::Ok,
            USABLE_LEN,
            0,
            parity_has_config.then(|| make_meta_uuid(0xF8, j as u8, seed)),
            None,
        ));
    }
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: placement,
        array_guid: make_pool_guid(
            match placement {
                ConfigPlacement::All => 0xAA,
                ConfigPlacement::Parity => 0xAB,
                ConfigPlacement::Host => 0xBB,
            },
            0,
            seed,
        ),
        array_name: PoolName::new(format!(
            "{}-{seed}",
            match placement {
                ConfigPlacement::All => "all",
                ConfigPlacement::Parity => "par",
                ConfigPlacement::Host => "host",
            }
        ))
        .expect("valid pool name"),
        granule_size: GRANULE,
        region_size: REGION,
        io_align: DEFAULT_IO_ALIGN,
        expected_host_replicas: if matches!(placement, ConfigPlacement::Host) {
            n_hosts as u16
        } else {
            0
        },
        members,
        lineage: vec![],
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
    hosts: &[SimDev],
) -> Vec<(SimDev, ReplicaId)> {
    assert_eq!(disks.len(), disk_ids.len());
    disks
        .iter()
        .zip(disk_ids.iter())
        .map(|(d, &meta_uuid)| (d.clone(), ReplicaId::Disk(meta_uuid)))
        .chain(
            hosts
                .iter()
                .enumerate()
                .map(|(j, h)| (h.clone(), ReplicaId::Host(j))),
        )
        .collect()
}

fn assemble_all(
    ex: &mut SimExecutor,
    disks: &[SimDev],
    disk_ids: &[MetaPartUuid],
    hosts: &[SimDev],
    expect_guid: PoolGuid,
) -> Result<(ConfigMirror<SimDev>, AssembleReport), ConfigStoreError> {
    let replicas = tagged_replicas(disks, disk_ids, hosts);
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
    hosts: &'a [SimDev],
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
    if current.lineage.len() > MAX_LINEAGE_ENTRIES {
        return Err(Failure::config_2pc(
            seed,
            profile,
            format!(
                "{context}: lineage length {} exceeds max {MAX_LINEAGE_ENTRIES}",
                current.lineage.len()
            ),
        ));
    }
    for (idx, (dev, origin)) in tagged_replicas(target.disks, target.disk_ids, target.hosts)
        .into_iter()
        .enumerate()
    {
        let slots = drive(ex, {
            let d = dev.clone();
            let guid = target.array_guid;
            async move { read_both_slots(&d, Some(&guid)).await }
        })
        .map_err(|e| {
            Failure::config_2pc(
                seed,
                profile,
                format!("{context}: {origin:?} {idx} read_both_slots err: {e}"),
            )
        })?;
        for (slot_idx, doc_opt) in slots.iter().enumerate() {
            if let Some(doc) = doc_opt
                && doc.phase == CommitPhase::Tentative
            {
                return Err(Failure::config_2pc(
                    seed,
                    profile,
                    format!(
                        "{context}: {origin:?} {idx} slot {slot_idx} still has Tentative seqno {}",
                        doc.seqno
                    ),
                ));
            }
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
        if best.phase != CommitPhase::Committed || best.seqno != seq || best.meta != current {
            return Err(Failure::config_2pc(
                seed,
                profile,
                format!(
                    "{context}: {origin:?} {idx} slot mismatch (phase={:?}, seq={}, expected={seq})",
                    best.phase, best.seqno
                ),
            ));
        }
    }
    Ok(())
}

/// Apply a valid member/lineage mutation to `doc` for `member_mutations` rounds.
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
        // Toggle a data member Ok <-> Failed while keeping >= 1 Ok data member.
        1 => {
            let data_indices: Vec<usize> = doc
                .members
                .iter()
                .enumerate()
                .filter_map(|(i, m)| {
                    matches!(m.role_spec, MemberRoleSpec::Data { .. }).then_some(i)
                })
                .collect();
            let ok_data = data_indices
                .iter()
                .filter(|&&i| doc.members[i].state == MemberState::Ok)
                .count();
            if !data_indices.is_empty() {
                let idx = data_indices[rng.random_range(0..data_indices.len())];
                match doc.members[idx].state {
                    MemberState::Ok if ok_data >= 2 => doc.members[idx].state = MemberState::Failed,
                    MemberState::Failed => doc.members[idx].state = MemberState::Ok,
                    _ => {}
                }
            }
        }
        // Toggle a parity member Ok <-> Failed while keeping >= 1 Ok parity member.
        _ => {
            let parity_indices: Vec<usize> = doc
                .members
                .iter()
                .enumerate()
                .filter_map(|(i, m)| {
                    matches!(m.role_spec, MemberRoleSpec::Parity { .. }).then_some(i)
                })
                .collect();
            let ok_par = parity_indices
                .iter()
                .filter(|&&i| doc.members[i].state == MemberState::Ok)
                .count();
            if !parity_indices.is_empty() {
                let idx = parity_indices[rng.random_range(0..parity_indices.len())];
                match doc.members[idx].state {
                    MemberState::Ok if ok_par >= 2 => doc.members[idx].state = MemberState::Failed,
                    MemberState::Failed => doc.members[idx].state = MemberState::Ok,
                    _ => {}
                }
            }
        }
    }
}

/// Exercise `P0-3`: a stale `Failed` disk holding `Committed(S)` alongside a
/// missing `Ok` disk and a `Tentative(S+1)` replica MUST NOT discard
/// `Tentative(S+1)`.
fn check_stale_failed_subset(
    seed: u64,
    profile: FuzzProfile,
    ex: &mut SimExecutor,
    placement: ConfigPlacement,
) -> Result<(), Failure> {
    let fail = |ctx: String| Failure::config_2pc(seed, Some(profile), ctx);
    let sub_seed = seed ^ 0x57A1_EFA1_1ED0_0001;
    let init_meta = match placement {
        ConfigPlacement::Parity => make_doc(sub_seed, 2, 3, 1, ConfigPlacement::Parity),
        _ => make_doc(sub_seed, 2, 1, 1, ConfigPlacement::All),
    };
    let disk_ids = disk_meta_ids(&init_meta);
    let n_disks = disk_ids.len();
    assert!(n_disks >= 2);
    let disks = make_config_devs(sub_seed, "p03-disk", n_disks);
    let hosts = make_config_devs(sub_seed, "p03-host", 1);
    let guid = init_meta.array_guid;

    let mut mirror = drive(
        ex,
        ConfigMirror::format(tagged_replicas(&disks, &disk_ids, &hosts), init_meta),
    )
    .map_err(|e| fail(format!("stale-failed subset format: {e}")))?;

    // Commit seqno 2 marking disk 0 (first config-bearing member) as Failed.
    let failed_meta_uuid = disk_ids[0];
    let s2 = drive(ex, async move {
        let mut m = mirror;
        let r = m
            .update(|doc| {
                doc.array_name = PoolName::new("p03-committed").expect("valid pool name");
                if let Some(mem) = doc
                    .members
                    .iter_mut()
                    .find(|mem| mem.meta_part_uuid == Some(failed_meta_uuid))
                {
                    mem.state = MemberState::Failed;
                }
            })
            .await;
        (m, r)
    });
    mirror = s2.0;
    let c_seq =
        s2.1.map_err(|e| fail(format!("stale-failed subset commit S={e}")))?;

    // Start seqno S+1 while faulting disk 1 on Write so ONLY disk 0? No:
    // keep disk 1 healthy and fault host 0 so disk 0 (Failed, kept at S) is
    // pruned after writing Tentative(S+1) to... better: mark a config-bearing
    // disk Failed at c_seq, then prune the Failed disk and an absent Ok disk
    // after Tentative(S+1) lands on a surviving Ok disk.
    let surviving_ok_idx = 1;
    let absent_ok_idx = (n_disks >= 3).then_some(2);
    let mut active_disks: Vec<(SimDev, ReplicaId)> = vec![(
        disks[surviving_ok_idx].clone(),
        ReplicaId::Disk(disk_ids[surviving_ok_idx]),
    )];
    if let Some(ai) = absent_ok_idx {
        active_disks.push((disks[ai].clone(), ReplicaId::Disk(disk_ids[ai])));
    }
    let _ = mirror;
    let mut m2 = drive(ex, {
        let reps = active_disks.clone();
        async move { ConfigMirror::assemble(reps, Some(&guid)).await }
    })
    .map_err(|e| fail(format!("stale-failed subset sub-assemble: {e}")))?
    .0;

    // Fault the last replica in active_disks (or host if only 1 ok disk) so
    // surviving_ok_idx receives Tentative(S+1) while remaining replicas stay at S.
    if active_disks.len() >= 2 {
        active_disks[1]
            .0
            .push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    } else {
        let host_rep = (hosts[0].clone(), ReplicaId::Host(0));
        host_rep
            .0
            .push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
        active_disks.push(host_rep);
        m2 = drive(ex, {
            let reps = active_disks.clone();
            async move { ConfigMirror::assemble(reps, Some(&guid)).await }
        })
        .map_err(|e| fail(format!("stale-failed subset host sub-assemble: {e}")))?
        .0;
    }

    let want_name = PoolName::new("p03-tentative").expect("valid pool name");
    let wn = want_name.clone();
    let _ = drive(
        ex,
        async move { m2.update(|doc| doc.array_name = wn).await },
    );
    for (d, _) in &active_disks {
        d.clear_faults();
    }

    // Now assemble with [stale Failed disk 0 at c_seq, surviving Ok disk 1 with
    // Tentative(c_seq + 1), host 0 at c_seq] — omitting the absent Ok disk!
    // Under P0-3 bug, disk 0's count substitutes for the missing Ok disk and
    // falsely discards Tentative(c_seq + 1).
    let subset = vec![
        (disks[0].clone(), ReplicaId::Disk(disk_ids[0])),
        (disks[1].clone(), ReplicaId::Disk(disk_ids[1])),
        (hosts[0].clone(), ReplicaId::Host(0)),
    ];
    let (reopened, report) = drive(ex, async move {
        ConfigMirror::assemble(subset, Some(&guid)).await
    })
    .map_err(|e| fail(format!("stale-failed subset final assemble: {e}")))?;

    if absent_ok_idx.is_some()
        && (!report.tentative_rolled_forward
            || reopened.seqno() != c_seq + 1
            || reopened.current().array_name != want_name)
    {
        return Err(fail(format!(
            "P0-3 violated: stale Failed disk at c_seq={c_seq} discarded Tentative({}): seq={} name={:?} report={report:?}",
            c_seq + 1,
            reopened.seqno(),
            reopened.current().array_name
        )));
    }
    Ok(())
}

/// Clear all faults on every replica in `disks` and `hosts`.
fn clear_all_faults(disks: &[SimDev], hosts: &[SimDev]) {
    for d in disks {
        d.clear_faults();
    }
    for h in hosts {
        h.clear_faults();
    }
}

/// Run one deterministic multi-round 2PC config-mirror chaos scenario.
///
/// Deterministically chooses [`ConfigPlacement::All`] (member disk 8 KiB
/// metadata partitions + 1..=2 host 8 KiB replicas), [`ConfigPlacement::Parity`]
/// (parity disk 8 KiB metadata partitions + 0..=2 host 8 KiB replicas), or
/// [`ConfigPlacement::Host`] (0 disks + 2..=3 host 8 KiB replicas), exercising
/// clean commits, member/lineage mutations, Phase-1/Phase-2 disk and host
/// faults (with chained post-prune faults and multi-replica faults),
/// vanish-commit-rejoin rounds (catching `canary-2pc-skip-prepare` and
/// `canary-config-reuse-seqno`), `P0-3` stale-`Failed`-disk-at-`c_seq` subsets,
/// mid-update power cuts, and OS snapshot rollbacks.
pub fn fuzz_config_2pc_one(seed: u64, profile: FuzzProfile) -> Result<Config2pcSummary, Failure> {
    let fail = |ctx: String| Failure::config_2pc(seed, Some(profile), ctx);
    let mut rng: ChaCha8Rng = substream(seed, "2pc-chaos-driver");
    let mut summary = Config2pcSummary::default();

    let placement = match rng.random_range(0..3u8) {
        0 => ConfigPlacement::All,
        1 => ConfigPlacement::Parity,
        _ => ConfigPlacement::Host,
    };
    let n_parity: usize = rng.random_range(1..=3);
    let n_data: usize = rng.random_range(1..=3);

    let (disks, n_hosts, init_meta) = match placement {
        ConfigPlacement::Host => {
            summary.host_only_runs += 1;
            let nh: usize = rng.random_range(2..=3);
            (
                Vec::new(),
                nh,
                make_doc(seed, n_data, n_parity, nh, ConfigPlacement::Host),
            )
        }
        ConfigPlacement::Parity => {
            summary.parity_placement_runs += 1;
            let nh: usize = if n_parity == 1 {
                rng.random_range(1..=2)
            } else {
                rng.random_range(0..=2)
            };
            (
                make_config_devs(seed, "p-meta", n_parity),
                nh,
                make_doc(seed, n_data, n_parity, nh, ConfigPlacement::Parity),
            )
        }
        ConfigPlacement::All => {
            summary.disk_and_host_runs += 1;
            let n_disks = n_data + n_parity;
            let nh: usize = rng.random_range(1..=2);
            (
                make_config_devs(seed, "p2-meta", n_disks),
                nh,
                make_doc(seed, n_data, n_parity, nh, ConfigPlacement::All),
            )
        }
    };
    let is_host_only = matches!(placement, ConfigPlacement::Host);
    let disk_ids = disk_meta_ids(&init_meta);
    let hosts = make_config_devs(seed, "host", n_hosts);
    let array_guid = init_meta.array_guid;

    let mut ex = SimExecutor::from_seed(seed);
    let mut mirror = drive(
        &mut ex,
        ConfigMirror::format(
            tagged_replicas(&disks, &disk_ids, &hosts),
            init_meta.clone(),
        ),
    )
    .map_err(|e| fail(format!("initial format failed: {e}")))?;

    let target = VerifyTarget {
        seed,
        profile,
        array_guid,
        disks: &disks,
        disk_ids: &disk_ids,
        hosts: &hosts,
    };
    let mut committed_model: BTreeMap<u64, PoolName> = BTreeMap::new();
    committed_model.insert(1, init_meta.array_name.clone());
    let mut known_names: BTreeSet<PoolName> = BTreeSet::new();
    known_names.insert(init_meta.array_name.clone());
    let mut committed_seqno = 1u64;
    let mut saved_os_snaps: Vec<SimDevSnapshot> = hosts.iter().map(|h| h.snapshot()).collect();
    let mut edit_id = 1u64;

    let rounds: usize = match profile {
        FuzzProfile::Smoke => rng.random_range(8..=12),
        FuzzProfile::Standard => rng.random_range(14..=22),
        FuzzProfile::Deep => rng.random_range(22..=34),
    };
    for round in 0..rounds {
        let op: u8 = rng.random_range(0..14);
        match op {
            // Clean 2PC commit.
            0..=2 => {
                summary.commits += 1;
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
                if !hosts.is_empty() && rng.random_bool(0.35) {
                    saved_os_snaps = hosts.iter().map(|h| h.snapshot()).collect();
                }
            }
            // Member/lineage mutation (state Ok<->Failed, parity_epoch bump).
            3 => {
                summary.member_mutations += 1;
                summary.commits += 1;
                edit_id += 1;
                let name = PoolName::new(format!("mut-s{seed}-r{round}-e{edit_id}"))
                    .expect("valid pool name");
                let mut m_rng = substream(seed, &format!("2pc-mut-{round}"));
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
            // Faulted Phase-1 or Phase-2 disk/host error + optional peer drop/chained fault + recovery.
            4..=6 => {
                summary.fault_rounds += 1;
                edit_id += 1;
                let name = PoolName::new(format!("fault-s{seed}-r{round}-e{edit_id}"))
                    .expect("valid pool name");
                known_names.insert(name.clone());

                let transient = rng.random_bool(0.6);
                let hit_host = disks.is_empty() || (n_hosts > 0 && rng.random_bool(0.45));
                let (victim_dev, expected_victim) = if hit_host {
                    let j = rng.random_range(0..n_hosts);
                    (
                        &hosts[j],
                        FailedReplica {
                            index: disks.len() + j,
                            id: ReplicaId::Host(j),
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

                // Use DelaySteps(1) (never fragile DelaySteps(0)) when targeting Phase 2.
                let hit_phase2 = rng.random_bool(0.5);
                if rng.random_bool(0.6) {
                    if hit_phase2 {
                        victim_dev.push_fault(OpKind::Write, FaultAction::DelaySteps(1));
                    }
                    victim_dev.push_fault(OpKind::Write, FaultAction::ErrIo { transient });
                } else {
                    if hit_phase2 {
                        victim_dev.push_fault(OpKind::Flush, FaultAction::DelaySteps(1));
                    }
                    victim_dev.push_fault(OpKind::Flush, FaultAction::ErrIo { transient });
                }

                // Multi-replica fault: occasionally arm a second peer too.
                let all_reps_len = disks.len() + n_hosts;
                let mut armed_multi = false;
                if all_reps_len >= 3 && rng.random_bool(0.3) {
                    let other_idx = (expected_victim.index + 1) % all_reps_len;
                    let other_dev = if other_idx < disks.len() {
                        &disks[other_idx]
                    } else {
                        &hosts[other_idx - disks.len()]
                    };
                    other_dev.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
                    armed_multi = true;
                    summary.multi_replica_faults += 1;
                }

                let n = name.clone();
                let (mut surviving, res) = drive(&mut ex, async move {
                    let mut m = mirror;
                    let r = m.update_reporting_failed(|doc| doc.array_name = n).await;
                    (m, r)
                });
                match res {
                    Err((Some(rep), _)) if armed_multi || rep == expected_victim => {}
                    other => {
                        return Err(fail(format!(
                            "round {round} expected failed replica {expected_victim:?}, got {other:?}"
                        )));
                    }
                }
                committed_seqno = committed_seqno.max(surviving.seqno());
                clear_all_faults(&disks, &hosts);

                // When a peer fails in a multi-replica mirror, exercise peer
                // pruning + follow-up commit (optionally chained with a second
                // fault to catch `canary-config-reuse-seqno`!).
                let mut dropped_host: Option<usize> = None;
                let mut dropped_any = false;
                let total_remaining = surviving.disk_count() + surviving.host_count();
                if (!transient || armed_multi) && total_remaining >= 2 && rng.random_bool(0.6) {
                    let failed_idx = match res {
                        Err((Some(rep), _)) => rep.index,
                        _ => expected_victim.index,
                    };
                    if let ReplicaId::Host(_) = expected_victim.id
                        && surviving.host_count() >= 2
                        && failed_idx >= disks.len()
                    {
                        surviving.retain_replicas(|idx| idx != failed_idx);
                        dropped_host = Some(failed_idx - disks.len());
                        dropped_any = true;
                    } else if failed_idx < disks.len() && surviving.disk_count() >= 2 {
                        surviving.retain_replicas(|idx| idx != failed_idx);
                        dropped_any = true;
                    }
                    if dropped_any {
                        // Track physical indices corresponding to surviving replicas.
                        let active_phys: Vec<usize> =
                            (0..all_reps_len).filter(|&p| p != failed_idx).collect();
                        edit_id += 1;
                        let retry_name =
                            PoolName::new(format!("retry-s{seed}-r{round}-e{edit_id}"))
                                .expect("valid pool name");
                        let rn = retry_name.clone();
                        let chain_second = active_phys.len() >= 2 && rng.random_bool(0.5);
                        if chain_second {
                            summary.chained_faults += 1;
                            let target_phys = active_phys[1];
                            let d2 = if target_phys < disks.len() {
                                &disks[target_phys]
                            } else {
                                &hosts[target_phys - disks.len()]
                            };
                            d2.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
                            known_names.insert(retry_name);
                            let (m_after, r2) = drive(&mut ex, async move {
                                let mut m = surviving;
                                let r = m.update_reporting_failed(|doc| doc.array_name = rn).await;
                                (m, r)
                            });
                            clear_all_faults(&disks, &hosts);
                            if !matches!(r2, Err((Some(rep), _)) if rep.index == 1) {
                                return Err(fail(format!(
                                    "round {round} chained fault expected failed replica index 1, got {r2:?}"
                                )));
                            }
                            committed_seqno = committed_seqno.max(m_after.seqno());
                        } else {
                            let s2 = drive(&mut ex, async move {
                                let mut m = surviving;
                                m.update(|doc| doc.array_name = rn).await
                            })
                            .map_err(|e| {
                                fail(format!("round {round} post-prune retry update failed: {e}"))
                            })?;
                            committed_seqno = s2;
                            committed_model.insert(s2, retry_name.clone());
                            known_names.insert(retry_name);
                        }
                    }
                }

                // Occasionally inject a single-host read fault during `read_agree`
                // and verify recovery still succeeds and repropagates that host.
                let read_fault_host = if n_hosts == 0 {
                    None
                } else if let Some(v) = dropped_host {
                    if rng.random_bool(0.5) { Some(v) } else { None }
                } else if disks.len() + n_hosts >= 3 && rng.random_bool(0.35) {
                    Some(rng.random_range(0..n_hosts))
                } else {
                    None
                };

                if let Some(rh) = read_fault_host {
                    hosts[rh].push_fault(OpKind::Read, FaultAction::ErrIo { transient: true });
                }

                let mirror_ro = drive(&mut ex, {
                    let replicas = tagged_replicas(&disks, &disk_ids, &hosts);
                    async move { ConfigMirror::read_agree(replicas, Some(&array_guid)).await }
                })
                .map_err(|e| fail(format!("round {round} post-fault read_agree failed: {e}")))?;

                clear_all_faults(&disks, &hosts);

                let (reassembled, report) = drive(&mut ex, async move {
                    let mut m = mirror_ro;
                    let rep = m.roll_forward().await;
                    (m, rep)
                });
                let report = report.map_err(|e| {
                    fail(format!("round {round} post-fault roll_forward failed: {e}"))
                })?;

                if let Some(rh) = read_fault_host {
                    let replica_idx = disks.len() + rh;
                    if !report.repropagated.contains(&replica_idx) {
                        return Err(fail(format!(
                            "round {round} host {rh} (replica {replica_idx}) read-errored during read_agree but was not repropagated: {:?}",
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
                // PassThrough assertion: a second clean assemble immediately
                // after convergence must do zero repairs.
                summary.pass_through_checks += 1;
                let (pt_mirror, pt_report) =
                    assemble_all(&mut ex, &disks, &disk_ids, &hosts, array_guid)
                        .map_err(|e| fail(format!("round {round} pass-through assemble: {e}")))?;
                if !pt_report.repropagated.is_empty()
                    || pt_report.tentative_rolled_forward
                    || pt_report.tentative_discarded
                    || pt_mirror.seqno() != reassembled.seqno()
                {
                    return Err(fail(format!(
                        "round {round} post-fault pass-through assemble was not a no-op: {pt_report:?}"
                    )));
                }
                committed_seqno = pt_mirror.seqno();
                mirror = pt_mirror;
            }
            // Vanish-commit-rejoin (exercises BOTH `canary-2pc-skip-prepare` AND
            // `canary-config-reuse-seqno`).
            7..=9 => {
                let all_reps = tagged_replicas(&disks, &disk_ids, &hosts);
                if all_reps.len() >= 2 {
                    summary.vanish_rejoin_rounds += 1;
                    let use_reuse_seqno_pattern = all_reps.len() >= 3 && rng.random_bool(0.5);
                    if use_reuse_seqno_pattern {
                        // Pattern B (`canary-config-reuse-seqno`):
                        // 1. Write branch-A hitting replicas [0, 1], faulting
                        //    replica 2 (last/third) in Phase 1.
                        // 2. Prune replica 2.
                        // 3. Write branch-B faulting replica 1 in Phase 1 so
                        //    replica 0 receives Tentative(seq_B, branch-B) while
                        //    replica 1 still holds Tentative(seq_A, branch-A).
                        // 4. Reassemble ALL replicas: under real 2PC seq_B > seq_A
                        //    converges cleanly; under canary seq_B == seq_A -> Diverged!
                        summary.chained_faults += 1;
                        edit_id += 1;
                        let name_a = PoolName::new(format!("vr-a-s{seed}-r{round}-e{edit_id}"))
                            .expect("valid pool name");
                        known_names.insert(name_a.clone());
                        all_reps[2]
                            .0
                            .push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
                        let (mut surv, r_a) = drive(&mut ex, async move {
                            let mut m = mirror;
                            let r = m
                                .update_reporting_failed(|doc| doc.array_name = name_a)
                                .await;
                            (m, r)
                        });
                        clear_all_faults(&disks, &hosts);
                        if !matches!(r_a, Err((Some(rep), _)) if rep.index == 2 && rep.id == all_reps[2].1)
                        {
                            return Err(fail(format!(
                                "round {round} vanish-rejoin reuse-seqno step 1 expected failed replica {:?} at index 2, got {r_a:?}",
                                all_reps[2].1
                            )));
                        }
                        surv.retain_replicas(|i| i != 2);

                        edit_id += 1;
                        let name_b = PoolName::new(format!("vr-b-s{seed}-r{round}-e{edit_id}"))
                            .expect("valid pool name");
                        known_names.insert(name_b.clone());
                        all_reps[1]
                            .0
                            .push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
                        let (_, r_b) = drive(&mut ex, async move {
                            let mut m = surv;
                            let r = m
                                .update_reporting_failed(|doc| doc.array_name = name_b)
                                .await;
                            (m, r)
                        });
                        clear_all_faults(&disks, &hosts);
                        if !matches!(r_b, Err((Some(rep), _)) if rep.index == 1 && rep.id == all_reps[1].1)
                        {
                            return Err(fail(format!(
                                "round {round} vanish-rejoin reuse-seqno step 3 expected failed replica {:?} at index 1, got {r_b:?}",
                                all_reps[1].1
                            )));
                        }

                        let (reassembled, _) = assemble_all(
                            &mut ex, &disks, &disk_ids, &hosts, array_guid,
                        )
                        .map_err(|e| {
                            fail(format!(
                                "round {round} vanish-rejoin reuse-seqno assemble failed: {e}"
                            ))
                        })?;
                        verify_converged_state(
                            &target,
                            &format!("round {round} post-vanish-rejoin-reuse"),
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
                    } else {
                        // Pattern A (`canary-2pc-skip-prepare`):
                        // Re-assemble cleanly first so `mirror.next_seqno() ==
                        // seqno + 1` (if a prior round scrubbed a discarded
                        // `Tentative` on a replica, keeping `next_seqno >
                        // seqno + 1` intentionally triggers Row 10
                        // `LineageDiverged` when replica 0 vanishes).
                        // 1. Write branch-A hitting replica 0, faulting all
                        //    `all_reps[1..]`. Real 2PC leaves
                        //    Tentative(S+1, branch-A) on replica 0; canary
                        //    leaves Committed(S+1, branch-A) on replica 0!
                        // 2. Replica 0 vanishes! Survivors assemble (seeing S)
                        //    and commit branch-B at S+1.
                        // 3. Replica 0 returns! Real 2PC Row 3 converges to
                        //    Committed(S+1, branch-B); canary returns Diverged
                        //    whenever `K >= 2` disks or host-only!
                        let (mirror_clean, _) = assemble_all(
                            &mut ex, &disks, &disk_ids, &hosts, array_guid,
                        )
                        .map_err(|e| {
                            fail(format!(
                                "round {round} vanish-rejoin pre-assemble failed: {e}"
                            ))
                        })?;
                        edit_id += 1;
                        let name_a = PoolName::new(format!("sp-a-s{seed}-r{round}-e{edit_id}"))
                            .expect("valid pool name");
                        known_names.insert(name_a.clone());
                        for (d, _) in all_reps.iter().skip(1) {
                            d.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
                        }
                        let (_, r_a) = drive(&mut ex, async move {
                            let mut m = mirror_clean;
                            let r = m
                                .update_reporting_failed(|doc| doc.array_name = name_a)
                                .await;
                            (m, r)
                        });
                        clear_all_faults(&disks, &hosts);
                        if !matches!(r_a, Err((Some(rep), _)) if rep.index == 1 && rep.id == all_reps[1].1)
                        {
                            return Err(fail(format!(
                                "round {round} vanish-rejoin step 1 expected failed replica {:?} at index 1, got {r_a:?}",
                                all_reps[1].1
                            )));
                        }

                        let surv_reps: Vec<(SimDev, ReplicaId)> =
                            all_reps.iter().skip(1).cloned().collect();
                        let (mut surv, _) = drive(&mut ex, async move {
                            ConfigMirror::assemble(surv_reps, Some(&array_guid)).await
                        })
                        .map_err(|e| {
                            fail(format!(
                                "round {round} vanish-rejoin survivors assemble failed: {e}"
                            ))
                        })?;

                        edit_id += 1;
                        let name_b = PoolName::new(format!("sp-b-s{seed}-r{round}-e{edit_id}"))
                            .expect("valid pool name");
                        known_names.insert(name_b.clone());
                        let s_b = drive(&mut ex, async move {
                            surv.update(|doc| doc.array_name = name_b).await
                        })
                        .map_err(|e| {
                            fail(format!(
                                "round {round} vanish-rejoin survivors commit failed: {e}"
                            ))
                        })?;
                        committed_seqno = committed_seqno.max(s_b);

                        let (reassembled, _) = assemble_all(
                            &mut ex, &disks, &disk_ids, &hosts, array_guid,
                        )
                        .map_err(|e| {
                            fail(format!(
                                "round {round} vanish-rejoin return assemble failed: {e}"
                            ))
                        })?;
                        verify_converged_state(
                            &target,
                            &format!("round {round} post-vanish-rejoin"),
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
            // Mid-update power cut (optionally + OS snapshot rollback).
            _ => {
                summary.power_cuts += 1;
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
                    rng.random_range(1..=16)
                } else {
                    rng.random_range(1..=30)
                };
                for _ in 0..steps {
                    ex.step();
                }
                ex.clear_tasks();

                for d in &disks {
                    d.power_cut();
                }
                for h in &hosts {
                    h.power_cut();
                }

                // Simulate OS snapshot rollback before boot. In Host-only mode
                // (no disks), at least one peer host survives without rolling
                // back so recovery can repair the rolled-back host(s); in
                // Disk+Host / Parity+Host mode, member disks are independent of
                // the OS snapshot.
                if !hosts.is_empty() && rng.random_bool(0.25) {
                    summary.os_rollbacks += 1;
                    if is_host_only {
                        let keep = rng.random_range(0..n_hosts);
                        let mut rolled_any = false;
                        for (j, h) in hosts.iter().enumerate() {
                            if j != keep && (!rolled_any || rng.random_bool(0.5)) {
                                h.restore(&saved_os_snaps[j]);
                                rolled_any = true;
                            }
                        }
                    } else if rng.random_bool(0.5) {
                        let victim = rng.random_range(0..n_hosts);
                        hosts[victim].restore(&saved_os_snaps[victim]);
                    } else {
                        for (j, h) in hosts.iter().enumerate() {
                            h.restore(&saved_os_snaps[j]);
                        }
                    }
                }

                let (reassembled, _) = assemble_all(&mut ex, &disks, &disk_ids, &hosts, array_guid)
                    .map_err(|e| fail(format!("round {round} post-cut assemble failed: {e}")))?;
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

    // Run `P0-3` stale-`Failed`-disk-at-`c_seq` subset check on disk-bearing runs
    // (or deterministically on half of all runs so it is heavily covered).
    if rng.random_bool(0.65) {
        summary.stale_failed_subsets += 1;
        check_stale_failed_subset(seed, profile, &mut ex, placement)?;
    }

    Ok(summary)
}

/// Assert that the default 2PC config fuzzer ([`FuzzProfile::Standard`])
/// catches the named canary bug within `max_seeds` deterministic seeds, with
/// failure context containing `expect_substr`.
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
    panic!("default 2pc fuzzer (Standard) failed to catch canary '{name}' in {max_seeds} seeds");
}
