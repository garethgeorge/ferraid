//! Deterministic 2PC config-mirror chaos fuzzer covering both
//! [`MetadataMode::Gpt`] (member disks + 1..=2 peer `SimHostStore`s) and
//! [`MetadataMode::External`] (0 disks + 2..=3 peer `SimHostStore`s).
//!
//! Determinism: strictly `ChaCha8Rng` via [`crate::substream`]; zero wall
//! clock, zero OS entropy, zero `SmallRng`.

use std::collections::BTreeMap;
use std::rc::Rc;

use ferraid_core::config_store::{
    AssembleReport, CommitPhase, ConfigMirror, ConfigStoreError, FailedReplica, read_best,
};
use ferraid_core::format::svp::PAGE_SIZE;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, DataDiskIdentity, Guid, MAX_LINEAGE_ENTRIES, MemberMeta,
    MemberRole, MemberState, MetadataMode, ParityScheme,
};
use ferraid_core::meta_region::{MetaGeometry, MetaParams};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::fuzz::Failure;
use crate::testkit::drive;
use crate::{
    FaultAction, HostFaultAction, HostOpKind, HostStoreSnapshot, OpKind, SimDev, SimExecutor,
    SimHostStore, substream,
};

const PAGE: u64 = PAGE_SIZE as u64;
const SLOT_BYTES: u64 = 4 * PAGE;
const PART2_LEN: u64 = 13 * PAGE;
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
    pub gpt_runs: u64,
    pub external_multi_host_runs: u64,
}

impl std::ops::AddAssign for Config2pcSummary {
    fn add_assign(&mut self, rhs: Self) {
        self.commits += rhs.commits;
        self.fault_rounds += rhs.fault_rounds;
        self.power_cuts += rhs.power_cuts;
        self.os_rollbacks += rhs.os_rollbacks;
        self.gpt_runs += rhs.gpt_runs;
        self.external_multi_host_runs += rhs.external_multi_host_runs;
    }
}

fn sim_params() -> MetaParams {
    MetaParams {
        config_slot_bytes: SLOT_BYTES,
    }
}

fn part2_geom() -> MetaGeometry {
    MetaGeometry::for_parity(PART2_LEN, USABLE_LEN, REGION, sim_params())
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

fn make_identity(tag: &str) -> DataDiskIdentity {
    DataDiskIdentity::from_part_uuid(format!("00000000-0000-4000-8000-{tag:0>12}"))
}

fn make_doc(seed: u64, n_data: usize, n_parity: usize, mode: MetadataMode) -> ArrayMeta {
    let tail_geom = match mode {
        MetadataMode::Gpt => Some(part2_geom()),
        MetadataMode::External => None,
    };
    let tag_prefix = match mode {
        MetadataMode::Gpt => "g",
        MetadataMode::External => "e",
    };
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
            tail_geom,
            identity: Some(make_identity(&format!("{tag_prefix}d{seed:x}{i}"))),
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
            tail_geom,
            identity: Some(make_identity(&format!("{tag_prefix}p{seed:x}{j}"))),
        });
    }
    ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        metadata_mode: mode,
        parity_scheme: ParityScheme::Native,
        array_guid: make_guid(
            match mode {
                MetadataMode::Gpt => 0xAA,
                MetadataMode::External => 0xBB,
            },
            0,
            seed,
        ),
        array_name: format!(
            "{}-{seed}",
            match mode {
                MetadataMode::Gpt => "pm",
                MetadataMode::External => "oa",
            }
        ),
        granule_size: GRANULE,
        region_size: REGION,
        members,
        replacements: vec![],
        lineage: vec![],
    }
}

fn make_part2_devs(seed: u64, n_disks: usize) -> Vec<SimDev> {
    (0..n_disks)
        .map(|j| SimDev::new(PART2_LEN, substream(seed, &format!("p2-meta-{j}"))))
        .collect()
}

fn pairs(devs: &[SimDev]) -> Vec<(SimDev, MetaGeometry)> {
    let g = part2_geom();
    devs.iter().map(|d| (d.clone(), g)).collect()
}

fn assemble_all(
    ex: &mut SimExecutor,
    disks: Vec<(SimDev, MetaGeometry)>,
    hosts: Vec<SimHostStore>,
    expect_guid: Guid,
) -> Result<(ConfigMirror<SimDev, SimHostStore>, AssembleReport), ConfigStoreError> {
    drive(ex, async move {
        ConfigMirror::assemble(disks, hosts, Some(&expect_guid)).await
    })
}

struct VerifyTarget<'a> {
    seed: u64,
    array_guid: Guid,
    p_devs: &'a [SimDev],
    hosts: &'a [SimHostStore],
    model: &'a BTreeMap<u64, String>,
}

fn verify_converged_state(
    target: &VerifyTarget<'_>,
    context: &str,
    ex: &mut SimExecutor,
    mirror: &ConfigMirror<SimDev, SimHostStore>,
    committed_seqno: u64,
) -> Result<(), Failure> {
    let seed = target.seed;
    let seq = mirror.seqno();
    if seq < committed_seqno {
        return Err(Failure {
            seed,
            context: format!("{context}: seqno regressed {seq} < {committed_seqno}"),
        });
    }
    let expected_name = target.model.get(&seq).ok_or_else(|| Failure {
        seed,
        context: format!("{context}: seqno {seq} missing from model"),
    })?;
    let current = mirror.current();
    if &current.array_name != expected_name {
        return Err(Failure {
            seed,
            context: format!(
                "{context}: seqno {seq} name mismatch: got {:?}, expected {:?}",
                current.array_name, expected_name
            ),
        });
    }
    if current.lineage.len() > MAX_LINEAGE_ENTRIES {
        return Err(Failure {
            seed,
            context: format!(
                "{context}: lineage length {} exceeds max {MAX_LINEAGE_ENTRIES}",
                current.lineage.len()
            ),
        });
    }
    for (j, host) in target.hosts.iter().enumerate() {
        if let Some(tent) = host.durable_tentative() {
            return Err(Failure {
                seed,
                context: format!(
                    "{context}: host {j} still has durable tentative seqno {}",
                    tent.seqno
                ),
            });
        }
        let comm = host.durable_committed().ok_or_else(|| Failure {
            seed,
            context: format!("{context}: host {j} missing durable committed"),
        })?;
        if comm.seqno != seq || comm.meta != current {
            return Err(Failure {
                seed,
                context: format!(
                    "{context}: host {j} committed seqno/meta mismatch (got {}, expected {seq})",
                    comm.seqno
                ),
            });
        }
        if !comm.verify() {
            return Err(Failure {
                seed,
                context: format!("{context}: host {j} envelope failed verification"),
            });
        }
    }
    for (i, dev) in target.p_devs.iter().enumerate() {
        let best = drive(ex, {
            let d = dev.clone();
            let g = part2_geom();
            let guid = target.array_guid;
            async move { read_best(&d, &g, Some(&guid)).await }
        })
        .map_err(|e| Failure {
            seed,
            context: format!("{context}: disk {i} read_best err: {e}"),
        })?
        .ok_or_else(|| Failure {
            seed,
            context: format!("{context}: disk {i} missing config slot"),
        })?;
        if best.phase != CommitPhase::Committed || best.seqno != seq || best.meta != current {
            return Err(Failure {
                seed,
                context: format!(
                    "{context}: disk {i} slot mismatch (phase={:?}, seq={}, expected={seq})",
                    best.phase, best.seqno
                ),
            });
        }
    }
    Ok(())
}

/// Run one deterministic multi-round 2PC config-mirror chaos scenario.
///
/// Deterministically chooses either [`MetadataMode::Gpt`] (member disks +
/// 1..=2 peer `SimHostStore`s) or [`MetadataMode::External`] (0 disks + 2..=3
/// peer `SimHostStore`s), exercising clean commits, Phase-1/Phase-2 disk and
/// host faults (with peer pruning/retry and read-error recovery), mid-update
/// power cuts, and OS snapshot rollbacks.
pub fn fuzz_config_2pc_one(seed: u64) -> Result<Config2pcSummary, Failure> {
    let mut rng: ChaCha8Rng = substream(seed, "2pc-chaos-driver");
    let mut summary = Config2pcSummary::default();

    let is_external = rng.random_bool(0.5);
    let n_parity: usize = rng.random_range(1..=3);
    let n_data: usize = rng.random_range(1..=3);

    let (p_devs, n_hosts, init_meta) = if is_external {
        summary.external_multi_host_runs += 1;
        let nh: usize = rng.random_range(2..=3);
        (
            Vec::new(),
            nh,
            make_doc(seed, n_data, n_parity, MetadataMode::External),
        )
    } else {
        summary.gpt_runs += 1;
        let n_disks = n_data + n_parity;
        let nh: usize = rng.random_range(1..=2);
        (
            make_part2_devs(seed, n_disks),
            nh,
            make_doc(seed, n_data, n_parity, MetadataMode::Gpt),
        )
    };
    let hosts: Vec<SimHostStore> = (0..n_hosts)
        .map(|j| SimHostStore::new(substream(seed, &format!("host-{j}"))))
        .collect();
    let array_guid = init_meta.array_guid;

    let mut ex = SimExecutor::from_seed(seed);
    let mut mirror = drive(
        &mut ex,
        ConfigMirror::format(pairs(&p_devs), hosts.clone(), init_meta.clone()),
    )
    .map_err(|e| Failure {
        seed,
        context: format!("initial format failed: {e}"),
    })?;

    let mut model: BTreeMap<u64, String> = BTreeMap::new();
    model.insert(1, init_meta.array_name.clone());
    let mut committed_seqno = 1u64;
    let mut saved_os_snaps: Vec<HostStoreSnapshot> = hosts.iter().map(|h| h.snapshot()).collect();
    let mut edit_id = 1u64;

    let rounds: usize = rng.random_range(10..=18);
    for round in 0..rounds {
        let op: u8 = rng.random_range(0..10);
        match op {
            // Clean 2PC commit.
            0..=3 => {
                summary.commits += 1;
                edit_id += 1;
                let name = format!("s{seed}-r{round}-e{edit_id}");
                let m_rc = Rc::new(mirror);
                let r = m_rc.clone();
                let n = name.clone();
                let s = drive(
                    &mut ex,
                    async move { r.update(|doc| doc.array_name = n).await },
                )
                .map_err(|e| Failure {
                    seed,
                    context: format!("round {round} clean update failed: {e}"),
                })?;
                mirror = Rc::try_unwrap(m_rc).ok().expect("unique mirror");
                if s <= committed_seqno {
                    return Err(Failure {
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
                        p_devs: &p_devs,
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
                let name = format!("fault-s{seed}-r{round}-e{edit_id}");
                let alloc_seq = mirror.next_seqno();
                model.insert(alloc_seq, name.clone());

                let transient = rng.random_bool(0.7);
                let expected_victim = if p_devs.is_empty() || rng.random_bool(0.45) {
                    let victim = rng.random_range(0..n_hosts);
                    let kind = if rng.random_bool(0.5) {
                        HostOpKind::WriteTentative
                    } else {
                        HostOpKind::Commit
                    };
                    hosts[victim].push_fault(kind, HostFaultAction::ErrIo { transient });
                    FailedReplica::Host(victim)
                } else {
                    let victim = rng.random_range(0..p_devs.len());
                    let hit_phase2 = rng.random_bool(0.5);
                    if rng.random_bool(0.6) {
                        if hit_phase2 {
                            p_devs[victim].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
                            p_devs[victim].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
                        }
                        p_devs[victim].push_fault(OpKind::Write, FaultAction::ErrIo { transient });
                    } else {
                        if hit_phase2 {
                            p_devs[victim].push_fault(OpKind::Flush, FaultAction::DelaySteps(0));
                        }
                        p_devs[victim].push_fault(OpKind::Flush, FaultAction::ErrIo { transient });
                    }
                    FailedReplica::Disk(victim)
                };

                let m_rc = Rc::new(mirror);
                let r = m_rc.clone();
                let n = name.clone();
                let res = drive(&mut ex, async move {
                    r.update_reporting_failed(|doc| doc.array_name = n).await
                });
                let mut surviving = Rc::try_unwrap(m_rc).ok().expect("unique mirror");
                match res {
                    Err((Some(rep), _)) if rep == expected_victim => {}
                    other => {
                        return Err(Failure {
                            seed,
                            context: format!(
                                "round {round} expected failed replica {expected_victim:?}, got {other:?}"
                            ),
                        });
                    }
                }
                committed_seqno = committed_seqno.max(surviving.seqno());

                for d in &p_devs {
                    d.clear_faults();
                }
                for h in &hosts {
                    h.clear_faults();
                }

                // When a fatal error hits one peer in a multi-replica mirror,
                // exercise Wave 3.2 peer pruning + follow-up commit before the
                // failed peer rejoins at next assembly.
                let mut dropped_host: Option<usize> = None;
                if !transient && rng.random_bool(0.5) {
                    match expected_victim {
                        FailedReplica::Host(v) if surviving.host_count() >= 2 => {
                            surviving.retain_hosts(|j| j != v);
                            dropped_host = Some(v);
                        }
                        FailedReplica::Disk(v) if surviving.disk_count() >= 2 => {
                            surviving.retain_disks(|i| i != v);
                        }
                        _ => {}
                    }
                    if dropped_host.is_some() || surviving.disk_count() < p_devs.len() {
                        edit_id += 1;
                        let retry_name = format!("retry-s{seed}-r{round}-e{edit_id}");
                        let m_rc = Rc::new(surviving);
                        let r = m_rc.clone();
                        let rn = retry_name.clone();
                        let s2 =
                            drive(
                                &mut ex,
                                async move { r.update(|doc| doc.array_name = rn).await },
                            )
                            .map_err(|e| Failure {
                                seed,
                                context: format!(
                                    "round {round} post-prune retry update failed: {e}"
                                ),
                            })?;
                        drop(m_rc);
                        committed_seqno = s2;
                        model.insert(s2, retry_name);
                    }
                }

                // Occasionally inject a single-host read fault during `read_agree`
                // and verify recovery still succeeds and repropagates that host.
                let read_fault_host = if let Some(v) = dropped_host {
                    if rng.random_bool(0.5) { Some(v) } else { None }
                } else if p_devs.len() + n_hosts >= 3 && rng.random_bool(0.35) {
                    Some(rng.random_range(0..n_hosts))
                } else {
                    None
                };

                if let Some(rh) = read_fault_host {
                    let kind = if rng.random_bool(0.5) {
                        HostOpKind::ReadCommitted
                    } else {
                        HostOpKind::ReadTentative
                    };
                    hosts[rh].push_fault(kind, HostFaultAction::ErrIo { transient: true });
                }

                let mirror_ro = drive(&mut ex, {
                    let disks = pairs(&p_devs);
                    let hs = hosts.clone();
                    async move { ConfigMirror::read_agree(disks, hs, Some(&array_guid)).await }
                })
                .map_err(|e| Failure {
                    seed,
                    context: format!("round {round} post-fault read_agree failed: {e}"),
                })?;

                for h in &hosts {
                    h.clear_faults();
                }

                let report = drive(&mut ex, {
                    let m = Rc::new(mirror_ro);
                    let mr = m.clone();
                    async move {
                        let rep = mr.roll_forward().await;
                        (m, rep)
                    }
                });
                let reassembled = Rc::try_unwrap(report.0).ok().expect("unique mirror");
                let report = report.1.map_err(|e| Failure {
                    seed,
                    context: format!("round {round} post-fault roll_forward failed: {e}"),
                })?;

                if let Some(rh) = read_fault_host
                    && !report.hosts_repropagated.contains(&rh)
                {
                    return Err(Failure {
                        seed,
                        context: format!(
                            "round {round} host {rh} read-errored during read_agree but was not repropagated: {:?}",
                            report.hosts_repropagated
                        ),
                    });
                }

                verify_converged_state(
                    &VerifyTarget {
                        seed,
                        array_guid,
                        p_devs: &p_devs,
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
                let steps = if is_external {
                    rng.random_range(1..=16)
                } else {
                    rng.random_range(1..=30)
                };
                for _ in 0..steps {
                    ex.step();
                }
                ex.clear_tasks();
                drop(m_rc);

                for d in &p_devs {
                    d.power_cut();
                }
                for h in &hosts {
                    h.power_cut();
                }

                // Simulate OS snapshot rollback before boot. In External mode
                // (no disks), at least one peer host survives without rolling
                // back so recovery can repair the rolled-back host(s); in Gpt
                // mode, member disks are independent of the OS snapshot.
                if rng.random_bool(0.25) {
                    summary.os_rollbacks += 1;
                    if is_external {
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

                let (reassembled, _) =
                    assemble_all(&mut ex, pairs(&p_devs), hosts.clone(), array_guid).map_err(
                        |e| Failure {
                            seed,
                            context: format!("round {round} post-cut assemble failed: {e}"),
                        },
                    )?;
                verify_converged_state(
                    &VerifyTarget {
                        seed,
                        array_guid,
                        p_devs: &p_devs,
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
