//! Boot-time config roll-forward, degraded parity fencing, member-device
//! initialization, checkpoint reconciliation, and [`assemble_core`].

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_core::array::{ArrayCore, DataMemberInit, DiskHealth, ParityMemberInit};
use ferraid_core::checkpoints::{
    BootCheckpointGeometry, BootMemberPresence, TaskCheckpoints, reconcile_boot_checkpoints,
};
use ferraid_core::config_store::{
    ConfigMirror, ConfigStoreError, ConfigUpdateOutcome, FailedReplica, ReplicaId,
};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::IntentLog;
use ferraid_core::meta::{ArrayMeta, Guid, MemberState, PayloadPartUuid};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_proto::status::{FailureReason, LastSweepSummary};
use ferraid_proto::telemetry::IoClass;

use super::super::config::{
    ConfigManager, EjectedReplica, MirrorOutcomeAction, host_path_or_unknown,
    resolve_config_update_outcome,
};
use super::super::mailbox::{CoordMsg, DoorbellChannel};
use super::super::replace::ReplaceParams;
use super::super::{BootContext, Core, Dev, MemberRuntime};
use super::intents::{OpenedIntents, open_boot_parity_intents};
use super::{
    AssembledInfo, BootAssembly, BootDriver, ClearTargetPlan, DEFAULT_REBUILD_CHECKPOINT_BYTES,
    DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS, FERRAID_REBUILD_CHECKPOINT_BYTES_ENV,
    FERRAID_REBUILD_CHECKPOINT_INTERVAL_SECS_ENV, StartOptions, SyncParityTargetPlan, VdevSpec,
    resolve_u64_opt_with_env,
};
use crate::disk::assemble::{MemberDisk, MirrorReplicaTag, ResumeCandidate, assemble_for_daemon};
use crate::disk::checkpoints::{
    checkpoints_path, read_checkpoints, remove_checkpoints, write_checkpoints,
};
use crate::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
use crate::io::uring_dev::{UringDev, UringReactor};

/// Generate a random non-zero per-boot identifier from `getrandom(2)` so
/// rapid restarts or backward wall-clock jumps never collide.
pub(super) fn generate_boot_id() -> Result<u64> {
    let mut buf = [0u8; 8];
    crate::disk::device::fill_random_bytes(&mut buf).context("generate random boot_id")?;
    let id = u64::from_ne_bytes(buf);
    Ok(if id == 0 { 1 } else { id })
}

fn record_degraded_boot_host(
    boot_degraded_host: &mut Option<String>,
    path: &Path,
    op_label: &str,
    err: &dyn std::fmt::Display,
    remaining: usize,
) {
    log::warn!(
        "dropping unreachable/failed config host replica {} during {op_label} ({err}); \
         continuing with {remaining} active replica(s)",
        path.display(),
    );
    if boot_degraded_host.is_none() {
        *boot_degraded_host = Some(format!("{}: {err}", path.display()));
    }
}

/// Outcome returned by a boot-time [`ConfigMirror`] operation driven through
/// [`drive_boot_mirror_op`].
pub(super) enum BootMirrorOutcome<T> {
    RollForward(Result<T, (Option<FailedReplica>, ConfigStoreError)>),
    Update(ConfigUpdateOutcome<T>),
}

/// Drive a boot-time [`ConfigMirror`] operation (roll-forward or fencing
/// update) on `driver`, retrying after ejecting failed replicas while at least
/// one replica survives.
pub(super) fn drive_boot_mirror_op<T: 'static, F, Fut>(
    driver: &mut BootDriver<'_>,
    mut mirror: ConfigMirror<UringDev, MirrorReplicaTag>,
    boot_degraded_host: &mut Option<String>,
    op_label: &str,
    mut run_op: F,
) -> Result<(ConfigMirror<UringDev, MirrorReplicaTag>, T)>
where
    F: FnMut(ConfigMirror<UringDev, MirrorReplicaTag>) -> Fut,
    Fut: std::future::Future<
            Output = (
                ConfigMirror<UringDev, MirrorReplicaTag>,
                BootMirrorOutcome<T>,
            ),
        > + 'static,
{
    loop {
        let (m, outcome) = driver.drive(run_op(mirror))?;
        mirror = m;
        match outcome {
            BootMirrorOutcome::RollForward(Ok(val)) => return Ok((mirror, val)),
            BootMirrorOutcome::RollForward(Err((
                Some(FailedReplica {
                    id: id @ ReplicaId::Host(_),
                    ..
                }),
                ConfigStoreError::Dev(e),
            ))) if mirror.total_replicas() > 1 => {
                let path = host_path_or_unknown(mirror.remove_replica_by_id(id));
                record_degraded_boot_host(
                    boot_degraded_host,
                    &path,
                    op_label,
                    &e,
                    mirror.total_replicas(),
                );
            }
            BootMirrorOutcome::RollForward(Err((_, err))) => anyhow::bail!("{op_label}: {err}"),
            BootMirrorOutcome::Update(outcome) => {
                match resolve_config_update_outcome(
                    &mut mirror,
                    op_label,
                    outcome,
                    |mirror, ejected| match ejected {
                        EjectedReplica::Disk { id, err, .. } => {
                            log::warn!(
                                "{op_label}: dropped fatally failed disk config replica {id:?} ({err}), \
                                 {} active replica(s) remaining",
                                mirror.total_replicas()
                            );
                        }
                        EjectedReplica::Host { path, err } => {
                            record_degraded_boot_host(
                                boot_degraded_host,
                                path,
                                op_label,
                                err,
                                mirror.total_replicas(),
                            );
                        }
                    },
                ) {
                    Ok(MirrorOutcomeAction::Committed { value, .. }) => return Ok((mirror, value)),
                    Ok(MirrorOutcomeAction::Retry) => continue,
                    Err(msg) => anyhow::bail!("{msg}"),
                }
            }
        }
    }
}

struct FenceBootOutcome {
    mirror: ConfigMirror<UringDev, MirrorReplicaTag>,
    meta: Option<ArrayMeta>,
    seqno: Option<u64>,
}

struct BootMemberInits {
    data: Vec<DataMemberInit<Dev>>,
    parity: Vec<ParityMemberInit<Dev>>,
}

fn fence_absent_parity_at_boot(
    driver: &mut BootDriver<'_>,
    mirror: ConfigMirror<UringDev, MirrorReplicaTag>,
    data: &mut [MemberDisk<UringDev>],
    parity: &mut [MemberDisk<UringDev>],
    opts: &StartOptions,
    boot_degraded_host: &mut Option<String>,
) -> Result<FenceBootOutcome> {
    // When starting R/W degraded with an absent `Ok` or `Syncing` parity member,
    // durably mark it Failed and increment its `parity_epoch` before any guest
    // write can occur, preventing a stale replugged parity disk from later
    // claiming a clean log or resuming a stale sync cursor.
    let absent_active_parity: Vec<PayloadPartUuid> = if opts.allow_missing_disks {
        parity
            .iter()
            .filter(|md| {
                md.absent_ok && matches!(md.member.state, MemberState::Ok | MemberState::Syncing)
            })
            .map(|md| md.member.part_uuid)
            .collect()
    } else {
        Vec::new()
    };
    if absent_active_parity.is_empty() {
        return Ok(FenceBootOutcome {
            mirror,
            meta: None,
            seqno: None,
        });
    }
    if opts.read_only {
        log::info!(
            "read-only boot: skipping degraded parity fencing ({} absent)",
            absent_active_parity.len()
        );
        return Ok(FenceBootOutcome {
            mirror,
            meta: None,
            seqno: None,
        });
    }

    let mut preview = mirror.current();
    preview
        .fence_absent_parity_for_rw_degraded(&absent_active_parity)
        .context("fence absent parity members")?;
    let (mirror, _) = drive_boot_mirror_op(
        driver,
        mirror,
        boot_degraded_host,
        "pre-write boot config commit",
        |mut mirror| {
            let fence_guids = absent_active_parity.clone();
            async move {
                let res = mirror
                    .try_update_reporting_failed(|m| {
                        m.fence_absent_parity_for_rw_degraded(&fence_guids)
                    })
                    .await;
                (mirror, BootMirrorOutcome::Update(res))
            }
        },
    )?;
    let meta = mirror.current();
    let seqno = mirror.seqno();
    log::warn!(
        "fenced {} absent parity member(s) for degraded R/W boot (committed config seqno {seqno})",
        absent_active_parity.len()
    );
    for md in data.iter_mut() {
        if let Some(updated) = meta.member(md.member.part_uuid) {
            md.member = updated.clone();
        }
    }
    for md in parity.iter_mut() {
        if let Some(updated) = meta.member(md.member.part_uuid) {
            md.member = updated.clone();
            if md.member.state == MemberState::Failed {
                md.absent_ok = false;
            }
        }
    }
    Ok(FenceBootOutcome {
        mirror,
        meta: Some(meta),
        seqno: Some(seqno),
    })
}

fn build_boot_member_inits(
    data: &[MemberDisk<UringDev>],
    parity: &[MemberDisk<UringDev>],
    data_devs: Vec<Option<Dev>>,
    parity_devs: Vec<Option<Dev>>,
    intents: Vec<Option<IntentLog<Dev>>>,
    io_align: u32,
    read_only: bool,
) -> Result<BootMemberInits> {
    let mut data_inits: Vec<DataMemberInit<Dev>> = Vec::with_capacity(data.len());
    for (md, dev) in data.iter().zip(data_devs) {
        let slot = DataSlot::new(md.member.slot())
            .map_err(|e| anyhow::anyhow!("invalid data member slot {}: {e}", md.member.slot()))?;
        let init = match (md.member.state, dev) {
            (MemberState::Clearing, Some(dev)) => DataMemberInit::Clearing { slot, dev },
            (MemberState::Clearing, None) => DataMemberInit::ClearingFailed {
                slot,
                len_bytes: md.payload_len,
                io_align,
            },
            (MemberState::Failed, _) => DataMemberInit::Failed {
                slot,
                len_bytes: md.payload_len,
                io_align,
            },
            (_, None) => DataMemberInit::Absent {
                slot,
                len_bytes: md.payload_len,
                io_align,
            },
            (_, Some(dev)) => DataMemberInit::Healthy { slot, dev },
        };
        data_inits.push(init);
    }

    let mut parity_inits: Vec<ParityMemberInit<Dev>> = Vec::with_capacity(parity.len());
    for ((md, dev), intent) in parity.iter().zip(parity_devs).zip(intents) {
        let kind = ParityKind::try_from(md.member.slot())
            .map_err(|e| anyhow::anyhow!("invalid parity member slot {}: {e}", md.member.slot()))?;
        let is_absent = md.dev.is_none();
        let init = if is_absent
            && matches!(md.member.state, MemberState::Ok | MemberState::Syncing)
            && read_only
        {
            ParityMemberInit::Absent {
                kind,
                len_bytes: md.payload_len,
                io_align,
            }
        } else if md.member.state == MemberState::Failed || is_absent {
            ParityMemberInit::Failed {
                kind,
                len_bytes: md.payload_len,
                io_align,
            }
        } else if md.member.state == MemberState::Syncing {
            match (dev, intent) {
                (Some(dev), Some(intent)) => ParityMemberInit::Syncing { kind, dev, intent },
                _ => ParityMemberInit::Failed {
                    kind,
                    len_bytes: md.payload_len,
                    io_align,
                },
            }
        } else {
            match (dev, intent) {
                (Some(dev), Some(intent)) => ParityMemberInit::Healthy { kind, dev, intent },
                _ => ParityMemberInit::Failed {
                    kind,
                    len_bytes: md.payload_len,
                    io_align,
                },
            }
        };
        parity_inits.push(init);
    }
    Ok(BootMemberInits {
        data: data_inits,
        parity: parity_inits,
    })
}

pub(super) fn aligned_vdev_size_or_warn(
    label: &str,
    raw_size: u64,
    vdev_align: u32,
) -> (u64, Option<String>) {
    debug_assert!(vdev_align.is_power_of_two());
    let size_bytes = ferraid_core::layout::align_down(raw_size, u64::from(vdev_align));
    let warning = (size_bytes < raw_size).then(|| {
        format!(
            "vdev {label}: hiding {} trailing unaligned byte(s) \
             (raw={raw_size}, exposed={size_bytes}, io_align={vdev_align})",
            raw_size - size_bytes
        )
    });
    (size_bytes, warning)
}

/// Assemble the pool across GPT Partition 2 and host `config.img` replicas,
/// wrap every member and intent log in [`MeteredUringDev`] sharing one
/// `Arc<AtomicDiskTelemetry>` per physical disk, and build the live [`Core`],
/// [`ConfigManager`], and [`BootContext`].
///
/// Leaves `channel`'s eventfd armed on `reactor` with `doorbell_buf` so the
/// coordinator service loop can enter immediately upon return.
pub(in crate::coordinator) fn assemble_core(
    opts: &StartOptions,
    reactor: &UringReactor,
    exe: &Rc<smol::LocalExecutor<'static>>,
    channel: &Arc<DoorbellChannel<CoordMsg>>,
    doorbell_buf: &mut Box<u64>,
) -> Result<BootAssembly> {
    let started_at = Instant::now();
    let boot_id = generate_boot_id()?;
    let reactor_rc = Rc::new(reactor.clone());
    let mut assembly = assemble_for_daemon(&opts.to_open_pool_options(), &reactor_rc)?;

    // Arm the coordinator's wakeup eventfd now so offloaded host-config futures
    // driven during boot wake `UringReactor::submit_and_drain` immediately.
    reactor.arm_doorbell(
        channel.eventfd_raw(),
        &mut **doorbell_buf as *mut u64 as *mut u8,
    )?;
    let mut driver = BootDriver {
        exe,
        reactor,
        channel,
        doorbell_buf,
    };

    let mut meta = assembly.meta.clone();
    let mut seqno = assembly.seqno;
    let mut mirror = assembly.mirror;
    let mut boot_degraded_host: Option<String> = None;

    if !opts.read_only {
        let (m, _) = drive_boot_mirror_op(
            &mut driver,
            mirror,
            &mut boot_degraded_host,
            "roll forward config",
            |mut mirror| async move {
                let res = mirror.roll_forward_reporting_failed().await;
                (mirror, BootMirrorOutcome::RollForward(res))
            },
        )?;
        mirror = m;
    }

    let FenceBootOutcome {
        mirror,
        meta: fenced_meta,
        seqno: fenced_seqno,
    } = fence_absent_parity_at_boot(
        &mut driver,
        mirror,
        &mut assembly.data,
        &mut assembly.parity,
        opts,
        &mut boot_degraded_host,
    )?;
    if let (Some(m), Some(s)) = (fenced_meta, fenced_seqno) {
        meta = m;
        seqno = s;
    }

    let layout = meta.to_layout().context("config geometry")?;
    let array_guid = meta.array_guid.as_guid();

    // Per-member lock-free OS latency blocks (keyed by DiskRef, shared across
    // payload + intent + config handles for each physical disk and peeked by
    // `ferraid-obs` across threads).
    let mut dev_telemetry: BTreeMap<DiskRef, Arc<AtomicDiskTelemetry>> = BTreeMap::new();

    // Data members: pre-sliced payload devices wrapped in MeteredUringDev(IoClass::Data).
    let mut data_devs: Vec<Option<Dev>> = Vec::with_capacity(assembly.data.len());
    for (i, md) in assembly.data.iter().enumerate() {
        let telem = Arc::new(AtomicDiskTelemetry::new(started_at));
        dev_telemetry.insert(DiskRef::Data(i as u32), Arc::clone(&telem));
        let dev = md
            .dev
            .as_ref()
            .map(|d| MeteredUringDev::with_telemetry(d.clone(), telem, IoClass::Data));
        data_devs.push(dev);
    }
    let vdev_sizes: Vec<u64> = assembly.data.iter().map(|md| md.payload_len).collect();

    // Parity members: pre-sliced payload devices wrapped in MeteredUringDev(IoClass::Parity).
    let mut parity_devs: Vec<Option<Dev>> = Vec::with_capacity(assembly.parity.len());
    let mut parity_telems: Vec<Arc<AtomicDiskTelemetry>> =
        Vec::with_capacity(assembly.parity.len());
    for (j, md) in assembly.parity.iter().enumerate() {
        let telem = Arc::new(AtomicDiskTelemetry::new(started_at));
        dev_telemetry.insert(DiskRef::Parity(j as u32), Arc::clone(&telem));
        parity_telems.push(Arc::clone(&telem));
        let dev = md
            .dev
            .as_ref()
            .map(|d| MeteredUringDev::with_telemetry(d.clone(), telem, IoClass::Parity));
        parity_devs.push(dev);
    }

    // Derive parity coverage from the persisted `ArrayMeta.io_align` so a
    // degraded 512 B boot can never shrink coverage below a 4 KiB member's tail.
    let io_align = meta.io_align;
    let parity_cover =
        layout.required_parity_len_aligned(vdev_sizes.iter().copied(), u64::from(io_align));

    let OpenedIntents {
        intents,
        locations,
        read_only_was_clean,
    } = open_boot_parity_intents(
        &mut driver,
        &assembly.parity,
        &assembly.intent_log_dir,
        &parity_telems,
        &meta,
        parity_cover,
        opts.read_only,
    )?;

    let intent_missing: Vec<bool> = intents.iter().map(Option::is_none).collect();
    let BootMemberInits {
        data: data_inits,
        parity: parity_inits,
    } = build_boot_member_inits(
        &assembly.data,
        &assembly.parity,
        data_devs,
        parity_devs,
        intents,
        io_align,
        opts.read_only,
    )?;

    let core: Rc<Core> = ArrayCore::new(layout, io_align, data_inits, parity_inits)
        .context("array assembly failed")?;
    core.set_read_only(opts.read_only);
    let scratch_budget = crate::io::mem_budget::coord_scratch_budget_bytes(
        crate::io::mem_budget::effective_ram_bytes(),
        assembly.data.len() + assembly.parity.len(),
    );
    core.set_scratch_max_bytes(scratch_budget);
    log::debug!(
        "coordinator ScratchPool budget set to {} MiB",
        scratch_budget / (1024 * 1024)
    );

    for (j, loc) in locations.into_iter().enumerate() {
        if let Some(loc) = loc {
            core.set_parity_intent_location(j, loc);
        }
    }

    // Symmetric per-member runtime table owned by CoordState (EVERY member).
    let mut members: BTreeMap<Guid, MemberRuntime> = assembly
        .data
        .iter()
        .chain(assembly.parity.iter())
        .map(|md| {
            (
                md.member.part_uuid.as_guid(),
                MemberRuntime {
                    dev_path: md.path.display().to_string(),
                    dev_inode: md.dev.as_ref().and_then(UringDev::dev_inode),
                    failure_reason: None,
                },
            )
        })
        .collect();

    for md in &assembly.data {
        if md.member.state == MemberState::Clearing && md.dev.is_none() {
            log::warn!(
                "clearing data member {} is absent — keeping it ClearingFailed without \
                 consuming parity tolerance (reconnect it or run offline `disk remove`)",
                md.member.label()
            );
            if let Some(rt) = members.get_mut(&md.member.part_uuid.as_guid()) {
                rt.failure_reason = Some(FailureReason::AbsentOnBoot);
            }
        } else if md.dev.is_none() {
            log::warn!(
                "data member {} is absent — reads reconstruct via parity; \
                 `replace` it to restore redundancy",
                md.member.label()
            );
            if let Some(rt) = members.get_mut(&md.member.part_uuid.as_guid()) {
                rt.failure_reason = Some(FailureReason::AbsentOnBoot);
            }
        } else if md.member.state == MemberState::Failed {
            log::warn!(
                "holding data member {} failed — reads reconstruct via parity; \
                 `replace`/`reattach` it to restore redundancy",
                md.member.label()
            );
            if let Some(rt) = members.get_mut(&md.member.part_uuid.as_guid()) {
                rt.failure_reason = Some(FailureReason::ConfigFailed);
            }
        }
    }
    for (j, md) in assembly.parity.iter().enumerate() {
        let is_absent = md.dev.is_none();
        if is_absent
            && matches!(md.member.state, MemberState::Ok | MemberState::Syncing)
            && opts.read_only
        {
            if let Some(rt) = members.get_mut(&md.member.part_uuid.as_guid()) {
                rt.failure_reason = Some(FailureReason::AbsentOnBoot);
            }
        } else if md.member.state == MemberState::Failed || is_absent || intent_missing[j] {
            let reason = if is_absent {
                FailureReason::AbsentOnBoot
            } else {
                FailureReason::ConfigFailed
            };
            if let Some(rt) = members.get_mut(&md.member.part_uuid.as_guid()) {
                rt.failure_reason = Some(reason);
            }
        }
    }

    let has_parity_witness = (0..assembly.parity.len())
        .any(|j| core.disk_health(DiskRef::Parity(j as u32)) == Some(DiskHealth::Healthy));
    let boot_dirty_regions: Option<Vec<u64>> =
        has_parity_witness.then(|| core.healthy_dirty_region_union().ones().collect());

    let region_size = layout.region_size();
    let parity_cover = core.parity_cover();
    let existing_cover = core.existing_data_cover();
    let data_clearing: Vec<bool> = (0..assembly.data.len())
        .map(|i| core.disk_health(DiskRef::Data(i as u32)) == Some(DiskHealth::Clearing))
        .collect();
    let parity_syncing: Vec<bool> = (0..assembly.parity.len())
        .map(|j| core.disk_health(DiskRef::Parity(j as u32)) == Some(DiskHealth::Syncing))
        .collect();
    let vdevs: Vec<VdevSpec> = assembly
        .data
        .iter()
        .enumerate()
        .map(|(i, md)| {
            let label = md.member.label();
            let vdev_align = core.vdev_io_align(i).unwrap_or(512);
            let (size_bytes, trunc_warn) =
                aligned_vdev_size_or_warn(&label, vdev_sizes[i], vdev_align);
            if let Some(msg) = trunc_warn {
                log::warn!("{msg}");
            }
            VdevSpec {
                dref: DiskRef::Data(i as u32),
                label,
                guid: md.member.part_uuid.as_guid(),
                size_bytes,
                io_align: vdev_align,
                expose_at_boot: md.member.state != MemberState::Clearing,
            }
        })
        .collect();
    let cp_path = checkpoints_path(&assembly.intent_log_dir, &array_guid.to_hex());
    let loaded_checkpoints = match read_checkpoints(&cp_path) {
        Ok(opt) => opt,
        Err(e) if opts.read_only => {
            log::warn!("failed to read {}: {e:#}", cp_path.display());
            None
        }
        Err(e) => return Err(e),
    };
    let cp_geom = BootCheckpointGeometry {
        region_size,
        io_align: u64::from(core.io_align()),
        existing_cover,
        parity_cover,
    };
    let resolved = if opts.read_only {
        // Pure read-only bypass: never modify or unlink `checkpoints.state`
        // and never schedule rebuild/clear/sync jobs.
        let last_sweep =
            loaded_checkpoints.and_then(|cp| match cp.into_matching_guid(meta.array_guid) {
                Ok(cp) => cp.last_sweep,
                Err(_) => {
                    log::warn!(
                        "discarding task checkpoints {} with mismatched array_guid",
                        cp_path.display()
                    );
                    None
                }
            });
        ResolvedBootCheckpoints {
            last_sweep,
            ..Default::default()
        }
    } else {
        let cp_members = BootCheckpointMembers {
            resume_candidates: &assembly.resume_candidates,
            data: &assembly.data,
            data_clearing: &data_clearing,
            parity: &assembly.parity,
            parity_syncing: &parity_syncing,
        };
        resolve_boot_checkpoints_loaded(
            &cp_path,
            loaded_checkpoints,
            &meta,
            boot_dirty_regions.as_deref(),
            cp_geom,
            &cp_members,
        )?
    };

    let dev_telemetry = Rc::new(RefCell::new(dev_telemetry));
    let config = Rc::new(ConfigManager::new(
        mirror,
        boot_degraded_host,
        meta.clone(),
        seqno,
    ));

    let checkpoint_bytes = resolve_u64_opt_with_env(
        opts.rebuild_checkpoint_bytes,
        FERRAID_REBUILD_CHECKPOINT_BYTES_ENV,
        std::env::var_os(FERRAID_REBUILD_CHECKPOINT_BYTES_ENV),
        DEFAULT_REBUILD_CHECKPOINT_BYTES,
        u64::from(core.io_align()),
    );
    let checkpoint_interval = Duration::from_secs(resolve_u64_opt_with_env(
        opts.rebuild_checkpoint_interval_secs,
        FERRAID_REBUILD_CHECKPOINT_INTERVAL_SECS_ENV,
        std::env::var_os(FERRAID_REBUILD_CHECKPOINT_INTERVAL_SECS_ENV),
        DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS,
        1,
    ));

    let boot_ctx = BootContext {
        array_guid,
        boot_id,
        started_at,
        vdevs: vdevs.clone(),
        region_size,
        parity_cover,
        read_only: opts.read_only,
        read_only_was_clean,
        intent_log_dir: assembly.intent_log_dir,
        rebuild_checkpoint_bytes: checkpoint_bytes,
        rebuild_checkpoint_interval: checkpoint_interval,
        #[cfg(any(test, feature = "test-utils"))]
        test_rebuild_gate: opts.test_rebuild_gate.clone(),
    };

    let info = AssembledInfo {
        vdevs,
        boot_id,
        meta,
        seqno,
        read_only: opts.read_only,
    };

    Ok(BootAssembly {
        core,
        config,
        members,
        boot_ctx,
        info,
        dev_telemetry,
        resume_rebuild: resolved.resume_rebuild,
        clear_data_plans: resolved.clear_data_plans,
        sync_parity_plans: resolved.sync_parity_plans,
        last_sweep: resolved.last_sweep,
    })
}

#[derive(Default)]
pub(super) struct ResolvedBootCheckpoints {
    pub(super) last_sweep: Option<LastSweepSummary>,
    pub(super) resume_rebuild: Option<ReplaceParams>,
    pub(super) clear_data_plans: Vec<ClearTargetPlan>,
    pub(super) sync_parity_plans: Vec<SyncParityTargetPlan>,
}

#[derive(Default)]
pub(super) struct BootCheckpointMembers<'a> {
    pub(super) resume_candidates: &'a [ResumeCandidate],
    pub(super) data: &'a [MemberDisk<UringDev>],
    pub(super) data_clearing: &'a [bool],
    pub(super) parity: &'a [MemberDisk<UringDev>],
    pub(super) parity_syncing: &'a [bool],
}

pub(super) fn resolve_boot_checkpoints_loaded(
    cp_path: &Path,
    loaded: Option<TaskCheckpoints>,
    meta: &ArrayMeta,
    boot_dirty_regions: Option<&[u64]>,
    geom: BootCheckpointGeometry,
    members: &BootCheckpointMembers<'_>,
) -> Result<ResolvedBootCheckpoints> {
    let member_presence = |dref: DiskRef| -> Option<BootMemberPresence> {
        let (md, active_population) = match dref {
            DiskRef::Data(i) => (
                members.data.get(i as usize)?,
                members
                    .data_clearing
                    .get(i as usize)
                    .copied()
                    .unwrap_or(false),
            ),
            DiskRef::Parity(j) => (
                members.parity.get(j as usize)?,
                members
                    .parity_syncing
                    .get(j as usize)
                    .copied()
                    .unwrap_or(false),
            ),
        };
        Some(BootMemberPresence {
            has_dev: md.dev.is_some(),
            has_path: !md.path.as_os_str().is_empty(),
            payload_len: md.payload_len,
            active_population,
        })
    };
    let spare_uuids: Vec<Option<Guid>> = members
        .resume_candidates
        .iter()
        .map(|c| c.part_uuid)
        .collect();

    let out = reconcile_boot_checkpoints(
        loaded,
        meta,
        boot_dirty_regions,
        geom,
        member_presence,
        &spare_uuids,
    );
    if out.discard_foreign {
        let _ = remove_checkpoints(cp_path);
    } else if let Some(ref rewritten) = out.rewritten {
        write_checkpoints(cp_path, rewritten).context("update checkpoints.state on boot")?;
    }

    let resume_rebuild = out.resume_rebuild.map(|plan| {
        let (old_m, _) = meta
            .members_with_refs()
            .find(|(_, r)| *r == plan.dref)
            .expect("reconciled rebuild dref must exist in meta");
        let (self_replace, spare_path_buf) = match plan.spare_idx {
            Some(idx) => (false, members.resume_candidates[idx].spare_path.clone()),
            None => (
                true,
                match plan.dref {
                    DiskRef::Data(i) => members.data[i as usize].path.clone(),
                    DiskRef::Parity(j) => members.parity[j as usize].path.clone(),
                },
            ),
        };
        ReplaceParams {
            disk: old_m.label(),
            resolved: (plan.dref, old_m.part_uuid.as_guid(), old_m.role()),
            spare_path_buf,
            self_replace,
            start_bytes: plan.cursor_bytes,
            recompute_regions: plan.recompute_regions,
            expected_payload_uuid: Some(plan.expected_payload_uuid),
            expected_meta_uuid: plan.expected_meta_uuid,
            target_intent_part_uuid: plan.new_intent_part_uuid,
            resuming: true,
        }
    });

    let clear_data_plans = out
        .clear_plans
        .into_iter()
        .map(|plan| {
            let md = &members.data[plan.data_idx];
            ClearTargetPlan {
                data_idx: plan.data_idx,
                label: md.member.label(),
                part_uuid: md.member.part_uuid,
                meta_part_uuid: md.member.meta_part_uuid,
                meta_dev: md.meta_dev.clone(),
                start_phase: plan.start_phase,
                start_cursor_bytes: plan.start_cursor_bytes,
            }
        })
        .collect();

    let sync_parity_plans = out
        .sync_parity_plans
        .into_iter()
        .map(|plan| {
            let md = &members.parity[plan.parity_idx];
            SyncParityTargetPlan {
                parity_idx: plan.parity_idx,
                label: md.member.label(),
                part_uuid: md.member.part_uuid,
                meta_part_uuid: md.member.meta_part_uuid,
                meta_dev: md.meta_dev.clone(),
                intent_part_uuid: md.member.intent_part_uuid(),
                parity_epoch: md.member.parity_epoch(),
                start_bytes: plan.start_bytes,
                recompute_regions: plan.recompute_regions,
            }
        })
        .collect();

    Ok(ResolvedBootCheckpoints {
        last_sweep: out.last_sweep,
        resume_rebuild,
        clear_data_plans,
        sync_parity_plans,
    })
}
