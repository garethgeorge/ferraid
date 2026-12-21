//! Deterministic 2PC config-mirror chaos fuzzer covering both
//! [`ConfigPlacement::All`] (member disk 8 KiB metadata partitions + 1..=2
//! host 8 KiB replicas) and [`ConfigPlacement::Host`] (0 disk replicas +
//! 2..=3 host 8 KiB replicas).
//!
//! Determinism: strictly `ChaCha8Rng` via [`crate::substream`]; zero wall
//! clock, zero OS entropy, zero `SmallRng`.

use std::collections::BTreeMap;

use ferraid_core::config_store::{
    AssembleReport, CommitPhase, ConfigMirror, ConfigStoreError, FailedReplica, ReplicaId,
    read_best, read_both_slots,
};
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid,
    MAX_LINEAGE_ENTRIES, MemberMeta, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid,
    PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::fuzz::Failure;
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
    pub host_only_runs: u64,
}

impl std::ops::AddAssign for Config2pcSummary {
    fn add_assign(&mut self, rhs: Self) {
        self.commits += rhs.commits;
        self.fault_rounds += rhs.fault_rounds;
        self.power_cuts += rhs.power_cuts;
        self.os_rollbacks += rhs.os_rollbacks;
        self.disk_and_host_runs += rhs.disk_and_host_runs;
        self.host_only_runs += rhs.host_only_runs;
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

fn make_doc(seed: u64, n_data: usize, n_parity: usize, placement: ConfigPlacement) -> ArrayMeta {
    let has_config = matches!(placement, ConfigPlacement::All);
    let mut members = Vec::with_capacity(n_data + n_parity);
    for i in 0..n_data {
        members.push(MemberMeta::new_data(
            make_payload_uuid(0xD0, i as u8, seed),
            DataSlot::new(i as u8).expect("valid data slot"),
            MemberState::Ok,
            USABLE_LEN,
            has_config.then(|| make_meta_uuid(0xF0, i as u8, seed)),
        ));
    }
    for j in 0..n_parity {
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
        expected_host_replicas: 0,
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
    array_guid: PoolGuid,
    disks: &'a [SimDev],
    disk_ids: &'a [MetaPartUuid],
    hosts: &'a [SimDev],
    model: &'a BTreeMap<u64, PoolName>,
}

fn verify_converged_state(
    target: &VerifyTarget<'_>,
    context: &str,
    ex: &mut SimExecutor,
    mirror: &ConfigMirror<SimDev>,
    committed_seqno: u64,
) -> Result<(), Failure> {
    let seed = target.seed;
    let seq = mirror.seqno();
    if seq < committed_seqno {
        return Err(Failure {
            suite: "config-2pc",
            profile: None,
            seed,
            context: format!("{context}: seqno regressed {seq} < {committed_seqno}"),
        });
    }
    let expected_name = target.model.get(&seq).ok_or_else(|| Failure {
        suite: "config-2pc",
        profile: None,
        seed,
        context: format!("{context}: seqno {seq} missing from model"),
    })?;
    let current = mirror.current();
    if &current.array_name != expected_name {
        return Err(Failure {
            suite: "config-2pc",
            profile: None,
            seed,
            context: format!(
                "{context}: seqno {seq} name mismatch: got {:?}, expected {:?}",
                current.array_name, expected_name
            ),
        });
    }
    if current.lineage.len() > MAX_LINEAGE_ENTRIES {
        return Err(Failure {
            suite: "config-2pc",
            profile: None,
            seed,
            context: format!(
                "{context}: lineage length {} exceeds max {MAX_LINEAGE_ENTRIES}",
                current.lineage.len()
            ),
        });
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
        .map_err(|e| Failure {
            suite: "config-2pc",
            profile: None,
            seed,
            context: format!("{context}: {origin:?} {idx} read_both_slots err: {e}"),
        })?;
        for (slot_idx, doc_opt) in slots.iter().enumerate() {
            if let Some(doc) = doc_opt
                && doc.phase == CommitPhase::Tentative
            {
                return Err(Failure {
                    suite: "config-2pc",
                    profile: None,
                    seed,
                    context: format!(
                        "{context}: {origin:?} {idx} slot {slot_idx} still has Tentative seqno {}",
                        doc.seqno
                    ),
                });
            }
        }
        let best = drive(ex, {
            let d = dev;
            let guid = target.array_guid;
            async move { read_best(&d, Some(&guid)).await }
        })
        .map_err(|e| Failure {
            suite: "config-2pc",
            profile: None,
            seed,
            context: format!("{context}: {origin:?} {idx} read_best err: {e}"),
        })?
        .ok_or_else(|| Failure {
            suite: "config-2pc",
            profile: None,
            seed,
            context: format!("{context}: {origin:?} {idx} missing config slot"),
        })?;
        if best.phase != CommitPhase::Committed || best.seqno != seq || best.meta != current {
            return Err(Failure {
                suite: "config-2pc",
                profile: None,
                seed,
                context: format!(
                    "{context}: {origin:?} {idx} slot mismatch (phase={:?}, seq={}, expected={seq})",
                    best.phase, best.seqno
                ),
            });
        }
    }
    Ok(())
}

/// Run one deterministic multi-round 2PC config-mirror chaos scenario.
///
/// Deterministically chooses either [`ConfigPlacement::All`] (member disk 8 KiB
/// Partition 2s + 1..=2 host 8 KiB replicas) or [`ConfigPlacement::Host`]
/// (0 disks + 2..=3 host 8 KiB replicas), exercising clean commits,
/// Phase-1/Phase-2 disk and host faults (with peer pruning/retry and read-error
/// recovery), mid-update power cuts, and OS snapshot rollbacks.
pub fn fuzz_config_2pc_one(seed: u64) -> Result<Config2pcSummary, Failure> {
    let mut rng: ChaCha8Rng = substream(seed, "2pc-chaos-driver");
    let mut summary = Config2pcSummary::default();

    let is_host_only = rng.random_bool(0.5);
    let n_parity: usize = rng.random_range(1..=3);
    let n_data: usize = rng.random_range(1..=3);

    let (disks, n_hosts, init_meta) = if is_host_only {
        summary.host_only_runs += 1;
        let nh: usize = rng.random_range(2..=3);
        (
            Vec::new(),
            nh,
            make_doc(seed, n_data, n_parity, ConfigPlacement::Host),
        )
    } else {
        summary.disk_and_host_runs += 1;
        let n_disks = n_data + n_parity;
        let nh: usize = rng.random_range(1..=2);
        (
            make_config_devs(seed, "p2-meta", n_disks),
            nh,
            make_doc(seed, n_data, n_parity, ConfigPlacement::All),
        )
    };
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
    .map_err(|e| Failure {
        suite: "config-2pc",
        profile: None,
        seed,
        context: format!("initial format failed: {e}"),
    })?;

    let mut model: BTreeMap<u64, PoolName> = BTreeMap::new();
    model.insert(1, init_meta.array_name.clone());
    let mut committed_seqno = 1u64;
    let mut saved_os_snaps: Vec<SimDevSnapshot> = hosts.iter().map(|h| h.snapshot()).collect();
    let mut edit_id = 1u64;

    let rounds: usize = rng.random_range(10..=18);
    for round in 0..rounds {
        let op: u8 = rng.random_range(0..10);
        match op {
            // Clean 2PC commit.
            0..=3 => {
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
                let s = res.map_err(|e| Failure {
                    suite: "config-2pc",
                    profile: None,
                    seed,
                    context: format!("round {round} clean update failed: {e}"),
                })?;
                if s <= committed_seqno {
                    return Err(Failure {
                        suite: "config-2pc",
                        profile: None,
                        seed,
                        context: format!(
                            "round {round} seqno did not advance: {s} <= {committed_seqno}"
                        ),
                    });
                }
                committed_seqno = s;
                model.insert(s, name);
                verify_converged_state(
                    &VerifyTarget {
                        seed,
                        array_guid,
                        disks: &disks,
                        disk_ids: &disk_ids,
                        hosts: &hosts,
                        model: &model,
                    },
                    &format!("round {round} post-commit"),
                    &mut ex,
                    &mirror,
                    committed_seqno,
                )?;
                if rng.random_bool(0.35) {
                    saved_os_snaps = hosts.iter().map(|h| h.snapshot()).collect();
                }
            }
            // Faulted Phase-1 or Phase-2 disk/host error + optional peer drop/retry + recovery.
            4..=6 => {
                summary.fault_rounds += 1;
                edit_id += 1;
                let name = PoolName::new(format!("fault-s{seed}-r{round}-e{edit_id}"))
                    .expect("valid pool name");
                let alloc_seq = mirror.next_seqno();
                model.insert(alloc_seq, name.clone());

                let transient = rng.random_bool(0.7);
                let hit_host = disks.is_empty() || rng.random_bool(0.45);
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

                let hit_phase2 = rng.random_bool(0.5);
                if rng.random_bool(0.6) {
                    if hit_phase2 {
                        victim_dev.push_fault(OpKind::Write, FaultAction::DelaySteps(0));
                    }
                    victim_dev.push_fault(OpKind::Write, FaultAction::ErrIo { transient });
                } else {
                    if hit_phase2 {
                        victim_dev.push_fault(OpKind::Flush, FaultAction::DelaySteps(0));
                    }
                    victim_dev.push_fault(OpKind::Flush, FaultAction::ErrIo { transient });
                }

                let n = name.clone();
                let (mut surviving, res) = drive(&mut ex, async move {
                    let mut m = mirror;
                    let r = m.update_reporting_failed(|doc| doc.array_name = n).await;
                    (m, r)
                });
                match res {
                    Err((Some(rep), _)) if rep == expected_victim => {}
                    other => {
                        return Err(Failure {
                            suite: "config-2pc",
                            profile: None,
                            seed,
                            context: format!(
                                "round {round} expected failed replica {expected_victim:?}, got {other:?}"
                            ),
                        });
                    }
                }
                committed_seqno = committed_seqno.max(surviving.seqno());

                for d in &disks {
                    d.clear_faults();
                }
                for h in &hosts {
                    h.clear_faults();
                }

                // When a fatal error hits one peer in a multi-replica mirror,
                // exercise peer pruning + follow-up commit before the failed
                // peer rejoins at next assembly.
                let mut dropped_host: Option<usize> = None;
                let mut dropped_any = false;
                if !transient && rng.random_bool(0.5) {
                    match expected_victim.id {
                        ReplicaId::Host(_) if surviving.host_count() >= 2 => {
                            let drop_idx = expected_victim.index;
                            surviving.retain_replicas(|idx| idx != drop_idx);
                            dropped_host = Some(drop_idx - disks.len());
                            dropped_any = true;
                        }
                        ReplicaId::Disk(_) if surviving.disk_count() >= 2 => {
                            let drop_idx = expected_victim.index;
                            surviving.retain_replicas(|idx| idx != drop_idx);
                            dropped_any = true;
                        }
                        _ => {}
                    }
                    if dropped_any {
                        edit_id += 1;
                        let retry_name =
                            PoolName::new(format!("retry-s{seed}-r{round}-e{edit_id}"))
                                .expect("valid pool name");
                        let rn = retry_name.clone();
                        let s2 = drive(&mut ex, async move {
                            let mut m = surviving;
                            m.update(|doc| doc.array_name = rn).await
                        })
                        .map_err(|e| Failure {
                            suite: "config-2pc",
                            profile: None,
                            seed,
                            context: format!("round {round} post-prune retry update failed: {e}"),
                        })?;
                        committed_seqno = s2;
                        model.insert(s2, retry_name);
                    }
                }

                // Occasionally inject a single-host read fault during `read_agree`
                // and verify recovery still succeeds and repropagates that host.
                let read_fault_host = if let Some(v) = dropped_host {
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
                .map_err(|e| Failure {
                    suite: "config-2pc",
                    profile: None,
                    seed,
                    context: format!("round {round} post-fault read_agree failed: {e}"),
                })?;

                for h in &hosts {
                    h.clear_faults();
                }

                let (reassembled, report) = drive(&mut ex, async move {
                    let mut m = mirror_ro;
                    let rep = m.roll_forward().await;
                    (m, rep)
                });
                let report = report.map_err(|e| Failure {
                    suite: "config-2pc",
                    profile: None,
                    seed,
                    context: format!("round {round} post-fault roll_forward failed: {e}"),
                })?;

                if let Some(rh) = read_fault_host {
                    let replica_idx = disks.len() + rh;
                    if !report.repropagated.contains(&replica_idx) {
                        return Err(Failure {
                            suite: "config-2pc",
                            profile: None,
                            seed,
                            context: format!(
                                "round {round} host {rh} (replica {replica_idx}) read-errored during read_agree but was not repropagated: {:?}",
                                report.repropagated
                            ),
                        });
                    }
                }

                verify_converged_state(
                    &VerifyTarget {
                        seed,
                        array_guid,
                        disks: &disks,
                        disk_ids: &disk_ids,
                        hosts: &hosts,
                        model: &model,
                    },
                    &format!("round {round} post-fault"),
                    &mut ex,
                    &reassembled,
                    committed_seqno,
                )?;
                committed_seqno = reassembled.seqno();
                mirror = reassembled;
            }
            // Mid-update power cut (optionally + OS snapshot rollback).
            _ => {
                summary.power_cuts += 1;
                edit_id += 1;
                let name = PoolName::new(format!("cut-s{seed}-r{round}-e{edit_id}"))
                    .expect("valid pool name");
                let alloc_seq = mirror.next_seqno();
                model.insert(alloc_seq, name.clone());

                {
                    let n = name.clone();
                    let mut m = mirror;
                    ex.spawn(async move {
                        let _ = m.update(|doc| doc.array_name = n).await;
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
                // Disk+Host mode, member disks are independent of the OS snapshot.
                if rng.random_bool(0.25) {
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
                    .map_err(|e| Failure {
                        suite: "config-2pc",
                        profile: None,
                        seed,
                        context: format!("round {round} post-cut assemble failed: {e}"),
                    })?;
                verify_converged_state(
                    &VerifyTarget {
                        seed,
                        array_guid,
                        disks: &disks,
                        disk_ids: &disk_ids,
                        hosts: &hosts,
                        model: &model,
                    },
                    &format!("round {round} post-cut"),
                    &mut ex,
                    &reassembled,
                    committed_seqno,
                )?;
                committed_seqno = reassembled.seqno();
                mirror = reassembled;
            }
        }
    }

    Ok(summary)
}
