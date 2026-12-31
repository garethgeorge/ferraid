//! One in-flight disk replacement, from offloaded spare preparation through
//! off-array checkpointed background rebuild and the single completing config commit.
//!
//! Contracts & invariants:
//! - Blocking spare syscalls (single-pass spare preparation via
//!   [`crate::disk::member_format::prepare_spare_disk`], host intent file
//!   sizing, and atomic `checkpoints.state` writes/unlinks) all execute via
//!   `smol::unblock` so live disk replacement never stalls guest IO or
//!   `CoordMsg::Heartbeat` on `ferraid-coord`.
//! - Wraps the replacement device and (for parity) its intent log in
//!   [`MeteredUringDev`] sharing one `Arc<AtomicDiskTelemetry>` anchored to the
//!   array's shared `started_at`.
//! - Zero intermediate config commits occur during start, checkpointing,
//!   pause, resume, shutdown, or cancel. Checkpoints write `<intent_dir>/<pool_id>/checkpoints.state`
//!   after flushing the spare; only completion commits the single config update
//!   swapping the replacement `part_uuid` / identity into `ArrayMeta`, followed by
//!   removing its entry from `checkpoints.state`.
//! - Clean pause / clean shutdown flush all data + parity + spare and set `clean_pause = true`
//!   so restarted parity syncs resume cleanly without recomputation, while crashed replacements
//!   (`clean_pause == false`) fence against `(parity_epoch, boot_dirty_regions)` and run
//!   [`ferraid_core::array::ArrayCore::data_rebuild_regions`] /
//!   [`ferraid_core::array::ArrayCore::parity_sync_regions`] before resuming.

use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use ferraid_core::array::{
    DataRebuildReport, IntentLocation, OpKind, OpUnit, ParitySyncReport, Progress,
};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::checkpoints::{TaskCheckpoint, TaskKind};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::config_page::{SlotInspectStatus, inspect_config_device};
use ferraid_core::intent::{IntentLog, IntentParams};
use ferraid_core::layout::align_down;
use ferraid_core::meta::{
    ConfigPlacement, Guid, IntentPartUuid, IntentPlacement, MemberMeta, MemberRole, MemberRoleSpec,
    MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid,
};
use ferraid_proto::status::{JobHandle, JobOutcome, JobTerminalState, LiveJobSnapshot};
use ferraid_proto::telemetry::IoClass;

use super::admin_ops::check_member_failed_health;
use super::boot::{IntentOpenMode, open_or_format_intent_dev};
use super::jobs::{
    BackgroundJob, CheckpointAction, CheckpointCadence, JobTarget, StepJobOutcome,
    drive_step_job_with_hook, resolve_extra_replica,
};
use super::{CoordState, Dev};
use crate::disk::checkpoints::checkpoints_path;
use crate::disk::device::{ReadWrite, open_exclusive_backing};
use crate::disk::fs_atomic::{CreatedPathsGuard, remove_file_synced};
use crate::disk::host_config::pool_intent_path;
use crate::disk::intent_resolve::{resolve_on_held_spare, verify_intent_header_owner};
use crate::disk::member_format::{
    PreparedSpareLayout, SparePrepSpec, ensure_external_intent_file, intent_params_with_epoch,
    prepare_spare_disk,
};
use crate::disk::preflight::VerifiedTarget;
use crate::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
use crate::io::uring_dev::UringDev;

struct ClearRebuildTargetOnDrop {
    state: Rc<CoordState>,
    dref: DiskRef,
}

impl ClearRebuildTargetOnDrop {
    fn set(state: Rc<CoordState>, dref: DiskRef, dev_path: String) -> Self {
        *state.rebuild_target.borrow_mut() = Some((dref, dev_path));
        Self { state, dref }
    }
}

impl Drop for ClearRebuildTargetOnDrop {
    fn drop(&mut self) {
        let mut guard = self.state.rebuild_target.borrow_mut();
        if guard.as_ref().is_some_and(|(d, _)| *d == self.dref) {
            *guard = None;
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum ReplaceReport {
    Data(DataRebuildReport),
    Parity(ParitySyncReport),
}

impl ReplaceReport {
    fn cursor(&self) -> u64 {
        match self {
            Self::Data(r) => r.progress.cursor,
            Self::Parity(r) => r.progress.cursor,
        }
    }

    fn done(&self) -> bool {
        match self {
            Self::Data(r) => r.progress.done,
            Self::Parity(r) => r.progress.done,
        }
    }

    fn live_snapshot(&self) -> LiveJobSnapshot {
        match *self {
            Self::Data(r) => LiveJobSnapshot::Rebuild(r),
            Self::Parity(r) => LiveJobSnapshot::SyncParity(r),
        }
    }

    fn into_outcome(self, disk: String, guid: Option<Guid>, dev_path: String) -> JobOutcome {
        match self {
            Self::Data(report) => JobOutcome::Rebuild {
                disk,
                guid,
                dev_path,
                report,
            },
            Self::Parity(report) => JobOutcome::SyncParity {
                disks: disk,
                guid,
                dev_path: Some(dev_path),
                report,
            },
        }
    }
}

struct PreparedSpare {
    dev: UringDev,
    fanout_meta: Option<UringDev>,
    new_intent_part_uuid: Option<IntentPartUuid>,
    intent_location: IntentLocation,
    new_intent_path: Option<PathBuf>,
    /// True iff `ensure_external_intent_file` atomically created `new_intent_path`
    /// during this `ReplaceJob` (via `O_CREAT | O_EXCL`).
    intent_created: bool,
    new_part_uuid: PayloadPartUuid,
    new_meta_part_uuid: Option<MetaPartUuid>,
    new_payload_len: u64,
}

pub(crate) struct ReplaceParams {
    pub(crate) disk: String,
    pub(crate) resolved: (DiskRef, Guid, MemberRole),
    pub(crate) spare_path_buf: PathBuf,
    pub(crate) self_replace: bool,
    pub(crate) start_bytes: u64,
    pub(crate) recompute_regions: Vec<u64>,
    pub(crate) expected_payload_uuid: Option<PayloadPartUuid>,
    pub(crate) expected_meta_uuid: Option<MetaPartUuid>,
    pub(crate) target_intent_part_uuid: Option<IntentPartUuid>,
    pub(crate) resuming: bool,
}

pub(crate) struct ReplaceJob {
    state: Rc<CoordState>,
    disk: String,
    dref: DiskRef,
    role: MemberRole,
    old_guid: Guid,
    old_member: MemberMeta,
    spare_telem: Arc<AtomicDiskTelemetry>,
    spare_path: String,
    self_replace: bool,
    start_bytes: u64,
    /// Last byte offset durably flushed on `prepared.dev`. Never advances when
    /// `prepared.dev.flush()` fails so periodic, pause, resume, and shutdown
    /// checkpoints never point past unflushed volatile spare writes.
    flushed_cursor: Cell<u64>,
    recompute_regions: Vec<u64>,
    expected_payload_uuid: Option<PayloadPartUuid>,
    expected_meta_uuid: Option<MetaPartUuid>,
    target_intent_part_uuid: Option<IntentPartUuid>,
    resuming: bool,
    config_placement: ConfigPlacement,
    intent_placement: IntentPlacement,
    array_name: String,
    required_len: u64,
    checkpoints_file: PathBuf,
}

impl ReplaceJob {
    pub(crate) fn new(state: Rc<CoordState>, params: ReplaceParams) -> Result<Self, String> {
        let spare_path = params.spare_path_buf.display().to_string();
        let (dref, old_guid, role) = params.resolved;
        let (doc, _) = state.config.current();
        let old_member = PayloadPartUuid::try_new(old_guid)
            .and_then(|p| doc.member(p))
            .cloned()
            .ok_or_else(|| {
                format!(
                    "replace target '{}' ({old_guid}) not in config",
                    params.disk
                )
            })?;
        let required_len = match dref {
            DiskRef::Data(i) => state.boot.vdevs[i as usize].size_bytes,
            DiskRef::Parity(_) => state.boot.parity_cover,
        };
        let io_align = u64::from(state.core.io_align());
        let start_bytes = if params.start_bytes >= required_len {
            required_len
        } else {
            align_down(params.start_bytes, io_align)
        };
        let spare_telem = Arc::new(AtomicDiskTelemetry::new(state.boot.started_at));
        let checkpoints_file =
            checkpoints_path(&state.boot.intent_log_dir, &state.boot.array_guid.to_hex());
        Ok(Self {
            state,
            disk: params.disk,
            dref,
            role,
            old_guid,
            old_member,
            spare_telem,
            spare_path,
            self_replace: params.self_replace,
            start_bytes,
            flushed_cursor: Cell::new(start_bytes),
            recompute_regions: params.recompute_regions,
            expected_payload_uuid: params.expected_payload_uuid,
            expected_meta_uuid: params.expected_meta_uuid,
            target_intent_part_uuid: params.target_intent_part_uuid,
            resuming: params.resuming,
            config_placement: doc.config_placement,
            intent_placement: doc.intent_placement(),
            array_name: doc.array_name.into_string(),
            required_len,
            checkpoints_file,
        })
    }

    fn member_iparams(&self, parity_part_uuid: Guid) -> IntentParams {
        intent_params_with_epoch(
            self.state.boot.array_guid.0,
            parity_part_uuid.0,
            self.state.boot.region_size,
            self.state.boot.parity_cover,
            self.old_member.parity_epoch(),
        )
    }

    fn metered_payload(&self, dev: &UringDev, base: u64, len: u64) -> Result<Dev, String> {
        let class = match self.role {
            MemberRole::Data => IoClass::Data,
            MemberRole::Parity => IoClass::Parity,
        };
        let sliced = dev.slice(base, len).map_err(|e| e.to_string())?;
        Ok(MeteredUringDev::with_telemetry(
            sliced,
            Arc::clone(&self.spare_telem),
            class,
        ))
    }

    fn build_checkpoint(
        &self,
        new_part_uuid: PayloadPartUuid,
        new_meta_part_uuid: Option<MetaPartUuid>,
        new_intent_part_uuid: Option<IntentPartUuid>,
        cursor_bytes: u64,
        clean_pause: bool,
    ) -> TaskCheckpoint {
        let (task_kind, intent_uuid, parity_epoch) = match self.role {
            MemberRole::Data => (TaskKind::RebuildData, None, 0),
            MemberRole::Parity => (
                TaskKind::ReplaceParity,
                new_intent_part_uuid,
                self.old_member.parity_epoch(),
            ),
        };
        TaskCheckpoint {
            task_kind,
            clean_pause,
            phase: 0,
            old_part_uuid: self.old_member.part_uuid,
            new_part_uuid,
            new_meta_part_uuid,
            new_intent_part_uuid: intent_uuid,
            cursor_bytes,
            parity_epoch,
        }
    }

    async fn persist_checkpoints(&self, entry: TaskCheckpoint) -> Result<(), String> {
        let array_guid = PoolGuid::try_new(self.state.boot.array_guid)
            .expect("boot array_guid must be non-zero");
        self.state
            .persist_checkpoints_offload(
                &self.checkpoints_file,
                array_guid,
                vec![entry],
                &self.disk,
            )
            .await
    }

    fn check_target_failed(&self) -> Result<(), String> {
        check_member_failed_health(self.state.core.disk_health(self.dref), &self.disk)
    }

    async fn check_foreign_config_on<D: BlockDev>(&self, dev: &D) -> Result<(), String> {
        let rep = inspect_config_device(dev)
            .await
            .map_err(|e| format!("probe replacement config partition: {e}"))?;
        for slot in &rep.slots {
            if let SlotInspectStatus::Valid(decoded) = slot
                && decoded.meta.array_guid.as_guid() != self.state.boot.array_guid
            {
                return Err(format!(
                    "replacement device {} already carries ferraid config metadata for another pool \
                     ({} / {}); refusing to overwrite it. Wipe the disk explicitly first if you really \
                     intend to reuse it.",
                    self.spare_path, decoded.meta.array_name, decoded.meta.array_guid
                ));
            }
        }
        Ok(())
    }

    async fn prepare_parity_intent(
        &self,
        dev: &UringDev,
        member_iparams: &IntentParams,
        spare_part_uuid: PayloadPartUuid,
        same_disk_intent: Option<(IntentPartUuid, u64, u64, bool)>,
    ) -> Result<
        (
            IntentLog<Dev>,
            Option<IntentPartUuid>,
            IntentLocation,
            Option<PathBuf>,
            bool,
            CreatedPathsGuard,
        ),
        String,
    > {
        let req_intent_len = member_iparams.device_len_required();
        let resolved_same_disk = match same_disk_intent {
            Some((intent_uuid, off, len, check_owner)) => {
                if check_owner {
                    let spare_file = dev
                        .try_clone_file()
                        .map_err(|e| format!("clone spare fd for intent verify: {e:#}"))?;
                    let spare_lbs = u64::from(dev.io_align()).max(512);
                    let array_guid = self.state.boot.array_guid;
                    let member_label = self.disk.clone();
                    self.state
                        .run_offload(move || {
                            verify_intent_header_owner(
                                &spare_file,
                                spare_lbs,
                                off,
                                len,
                                array_guid,
                                spare_part_uuid,
                                &member_label,
                            )
                            .map_err(|e| format!("{e:#}"))
                        })
                        .await
                        .map_err(|e| format!("offload dedicated intent verify failed: {e}"))??;
                }
                Some((intent_uuid, off, len))
            }
            None => {
                let desired_uuid = if self.resuming {
                    self.target_intent_part_uuid
                } else if self.self_replace {
                    self.old_member.intent_part_uuid()
                } else {
                    None
                };
                if let Some(desired_uuid) = desired_uuid {
                    let spare_file = dev
                        .try_clone_file()
                        .map_err(|e| format!("clone spare fd for intent lookup: {e:#}"))?;
                    let spare_lbs = u64::from(dev.io_align()).max(512);
                    let spare_len = dev.len_bytes();
                    let array_guid = self.state.boot.array_guid;
                    let member_label = self.disk.clone();
                    let found = self
                        .state
                        .run_offload(move || -> Result<(u64, u64), String> {
                            let slice = resolve_on_held_spare(
                                &member_label,
                                desired_uuid,
                                &spare_file,
                                spare_len,
                                spare_lbs,
                            )
                            .map_err(|e| format!("{e:#}"))?;
                            verify_intent_header_owner(
                                &spare_file,
                                spare_lbs,
                                slice.off,
                                slice.len,
                                array_guid,
                                spare_part_uuid,
                                &member_label,
                            )
                            .map_err(|e| format!("{e:#}"))?;
                            Ok((slice.off, slice.len))
                        })
                        .await
                        .map_err(|e| format!("offload dedicated intent probe failed: {e}"))??;
                    Some((desired_uuid, found.0, found.1))
                } else if self.intent_placement == IntentPlacement::OnDisk {
                    return Err(format!(
                        "parity member '{}' requires an on-disk dedicated intent partition on the \
                         replacement spare disk (dedicated intent partitions must reside on the same \
                         physical disk as the parity member)",
                        self.disk
                    ));
                } else {
                    None
                }
            }
        };

        if let Some((intent_uuid, off, len)) = resolved_same_disk {
            if len < req_intent_len {
                return Err(format!(
                    "parity member '{}' dedicated intent partition ({len} bytes) is smaller than \
                     required ({req_intent_len} bytes)",
                    self.disk
                ));
            }
            let log = self
                .open_or_format_intent(
                    dev.clone(),
                    off,
                    len,
                    "parity intent partition",
                    member_iparams,
                )
                .await?;
            return Ok((
                log,
                Some(intent_uuid),
                IntentLocation::OnDisk,
                None,
                false,
                CreatedPathsGuard::new(),
            ));
        }

        let intent_path = pool_intent_path(
            &self.state.boot.intent_log_dir,
            &self.state.boot.array_guid.to_hex(),
            &spare_part_uuid.to_hex(),
        );
        let intent_path_bg = intent_path.clone();

        let (backing, intent_created, intent_guard) = self
            .state
            .run_offload(move || {
                let ensure_res = ensure_external_intent_file(&intent_path_bg, req_intent_len)
                    .map_err(|e| format!("{e:#}"))?;
                let created = ensure_res.created;
                let mut guard = CreatedPathsGuard::new();
                guard.record(&intent_path_bg, ensure_res);
                let backing = open_exclusive_backing::<ReadWrite>(&intent_path_bg)
                    .map_err(|e| format!("open {}: {e:#}", intent_path_bg.display()))?;
                Ok::<_, String>((backing, created, guard))
            })
            .await
            .map_err(|e| format!("offload host intent open failed: {e}"))??;

        let ilen = backing.len_bytes();
        let idev = UringDev::from_exclusive(backing, self.state.reactor.clone());
        let log = match self
            .open_or_format_intent(idev, 0, ilen, "host parity intent log", member_iparams)
            .await
        {
            Ok(log) => log,
            Err(e) => {
                let _ = self.state.run_offload(move || drop(intent_guard)).await;
                return Err(e);
            }
        };
        Ok((
            log,
            None,
            IntentLocation::External,
            Some(intent_path),
            intent_created,
            intent_guard,
        ))
    }

    async fn open_or_format_intent(
        &self,
        idev: UringDev,
        base: u64,
        len: u64,
        label: &str,
        member_iparams: &IntentParams,
    ) -> Result<IntentLog<MeteredUringDev>, String> {
        let win = idev.slice(base, len).map_err(|e| e.to_string())?;
        let mode = if self.resuming {
            IntentOpenMode::OpenOrFormat
        } else {
            IntentOpenMode::FormatFresh
        };
        open_or_format_intent_dev(
            win,
            Arc::clone(&self.spare_telem),
            *self.state.boot.array_guid.as_bytes(),
            member_iparams,
            label,
            mode,
        )
        .await
        .map_err(|e| format!("{e:#}"))?
        .ok_or_else(|| format!("format {label}: intent log unavailable"))
    }

    async fn prep_and_swap(
        &self,
        target: VerifiedTarget<ReadWrite>,
    ) -> Result<(PreparedSpare, ClearRebuildTargetOnDrop), String> {
        self.check_target_failed()?;

        let has_config = if self.resuming {
            self.expected_meta_uuid.is_some()
        } else if self.self_replace && !self.old_member.has_config() {
            false
        } else {
            self.config_placement.has_disk_config()
        };
        let has_disk_intent = self.intent_placement.has_disk_intent();
        let (expected_payload_uuid, expected_meta_uuid, expected_intent_uuid) = if self.resuming {
            (
                self.expected_payload_uuid,
                self.expected_meta_uuid,
                if self.role == MemberRole::Parity && has_disk_intent {
                    self.target_intent_part_uuid
                } else {
                    None
                },
            )
        } else if self.self_replace {
            (
                Some(self.old_member.part_uuid),
                self.old_member.meta_part_uuid,
                if self.role == MemberRole::Parity && has_disk_intent {
                    self.old_member.intent_part_uuid()
                } else {
                    None
                },
            )
        } else {
            (None, None, None)
        };
        let required_intent_len = if self.role == MemberRole::Parity && has_disk_intent {
            self.member_iparams(Guid::ZERO).device_len_required()
        } else {
            0
        };
        let spec = SparePrepSpec {
            role: self.role,
            required_len: self.required_len,
            required_intent_len,
            config_placement: self.config_placement,
            has_config,
            has_disk_intent,
            self_replace: self.self_replace,
            resuming: self.resuming,
            expected_payload_uuid,
            expected_meta_uuid,
            expected_intent_uuid,
            array_name: self.array_name.clone(),
        };
        let (target, layout) = self
            .state
            .run_offload(move || {
                let layout = prepare_spare_disk(&target, &spec).map_err(|e| format!("{e:#}"))?;
                Ok::<_, String>((target, layout))
            })
            .await
            .map_err(|e| format!("offload spare prep failed: {e}"))??;

        let dev = UringDev::from_exclusive(target.into_backing(), self.state.reactor.clone());

        let (part_uuid, meta_part_uuid, payload_start, payload_len, fanout_meta, same_disk_intent) =
            match layout {
                PreparedSpareLayout::WholeDisk {
                    reused_existing,
                    part_uuid,
                    meta_part_uuid,
                    intent_part_uuid,
                    payload_start,
                    payload_len,
                    meta_range,
                    intent_range,
                } => {
                    let fanout_meta = if let Some((meta_start, meta_len)) = meta_range {
                        let meta_dev = dev
                            .slice(meta_start, meta_len)
                            .map_err(|e| format!("member metadata slice: {e}"))?;
                        if reused_existing {
                            self.check_foreign_config_on(&meta_dev).await?;
                        }
                        Some(meta_dev)
                    } else {
                        None
                    };
                    let same_disk_intent = match (intent_part_uuid, intent_range) {
                        (Some(iu), Some((off, len))) => Some((iu, off, len, reused_existing)),
                        _ => None,
                    };
                    (
                        part_uuid,
                        meta_part_uuid,
                        payload_start,
                        payload_len,
                        fanout_meta,
                        same_disk_intent,
                    )
                }
                PreparedSpareLayout::PartitionNode {
                    part_uuid,
                    payload_len,
                } => (part_uuid, None, 0, payload_len, None, None),
            };
        let member_dev = self.metered_payload(&dev, payload_start, self.required_len)?;
        let mut prepared = PreparedSpare {
            dev,
            fanout_meta,
            new_intent_part_uuid: None,
            intent_location: IntentLocation::External,
            new_intent_path: None,
            intent_created: false,
            new_part_uuid: part_uuid,
            new_meta_part_uuid: meta_part_uuid,
            new_payload_len: payload_len,
        };
        let mut intent_guard = CreatedPathsGuard::new();
        let intent = match self.dref {
            DiskRef::Data(_) => None,
            DiskRef::Parity(_) => {
                let member_iparams = self.member_iparams(prepared.new_part_uuid.as_guid());
                let (log, intent_uuid, intent_loc, intent_path, intent_created, guard) = self
                    .prepare_parity_intent(
                        &prepared.dev,
                        &member_iparams,
                        prepared.new_part_uuid,
                        same_disk_intent,
                    )
                    .await?;
                prepared.new_intent_part_uuid = intent_uuid;
                prepared.intent_location = intent_loc;
                prepared.new_intent_path = intent_path;
                prepared.intent_created = intent_created;
                intent_guard = guard;
                Some(log)
            }
        };

        // Preempt any active `ClearJob` strictly BEFORE writing `ReplaceJob`'s
        // `checkpoints.state` entry so the two jobs never race or mutually wipe
        // `TaskCheckpoints`'s mutually exclusive Rebuild vs Clear/Sync slots.
        self.state.preempt_clear_for_replace().await;

        if !self.resuming {
            if let Err(e) = self
                .state
                .ensure_member_failed_persisted(&self.disk, self.old_guid)
                .await
            {
                drop(intent);
                let _ = self.state.run_offload(move || drop(intent_guard)).await;
                return Err(e);
            }
            let init_state = self.build_checkpoint(
                prepared.new_part_uuid,
                prepared.new_meta_part_uuid,
                prepared.new_intent_part_uuid,
                self.start_bytes,
                false,
            );
            if let Err(e) = self.persist_checkpoints(init_state).await {
                drop(intent);
                let _ = self.state.run_offload(move || drop(intent_guard)).await;
                return Err(e);
            }
        }

        let swap_res = match (self.dref, intent) {
            (DiskRef::Data(i), None) => self.state.core.replace_data_disk_at_cursor(
                i as usize,
                member_dev,
                self.start_bytes,
            ),
            (DiskRef::Parity(j), Some(intent)) => self.state.core.replace_parity_disk_at_cursor(
                j as usize,
                member_dev,
                intent,
                self.start_bytes,
            ),
            _ => unreachable!("role and intent presence match by construction"),
        };
        if let Err(e) = swap_res {
            if !self.resuming {
                let created_intent = prepared
                    .intent_created
                    .then(|| prepared.new_intent_path.clone())
                    .flatten();
                cleanup_rebuild_artifacts(
                    &self.state,
                    self.checkpoints_file.clone(),
                    self.old_member.part_uuid,
                    &self.disk,
                    created_intent,
                )
                .await;
            }
            let _ = self.state.run_offload(move || drop(intent_guard)).await;
            return Err(e.to_string());
        }
        intent_guard.disarm();

        self.state
            .config
            .lock()
            .await
            .remove_replica(self.old_member.part_uuid);

        if let DiskRef::Parity(j) = self.dref {
            self.state
                .core
                .set_parity_intent_location(j as usize, prepared.intent_location);
        }

        self.state
            .dev_telemetry
            .borrow_mut()
            .insert(self.dref, Arc::clone(&self.spare_telem));

        let rebuild_target_guard = ClearRebuildTargetOnDrop::set(
            Rc::clone(&self.state),
            self.dref,
            self.spare_path.clone(),
        );

        Ok((prepared, rebuild_target_guard))
    }

    async fn write_checkpoint(
        &self,
        prepared: &PreparedSpare,
        cursor: u64,
        clean_pause: bool,
    ) -> bool {
        let entry = self.build_checkpoint(
            prepared.new_part_uuid,
            prepared.new_meta_part_uuid,
            prepared.new_intent_part_uuid,
            cursor,
            clean_pause,
        );
        self.persist_checkpoints(entry).await.is_ok()
    }

    async fn flush_and_checkpoint(&self, prepared: &PreparedSpare, cursor: u64) -> bool {
        if let Err(e) = prepared.dev.flush().await {
            log::warn!(
                "rebuild checkpoint flush of {} at offset {cursor} failed: {e}",
                self.disk
            );
            return false;
        }
        self.flushed_cursor.set(cursor);
        self.write_checkpoint(prepared, cursor, false).await
    }

    async fn flush_all_for_clean_pause(&self, prepared: &PreparedSpare) -> (bool, bool) {
        let core_ok = self.state.flush_all_for_pause(&self.disk).await;
        let spare_ok = match prepared.dev.flush().await {
            Ok(()) => true,
            Err(e) => {
                log::warn!("clean-pause spare flush for {} failed: {e}", self.disk);
                false
            }
        };
        (core_ok, spare_ok)
    }

    /// Flush array + spare for pause or shutdown and persist a checkpoint that
    /// never advances past `self.flushed_cursor` if `prepared.dev.flush()` fails.
    /// Returns `(fresh_and_persisted, ckpt_cursor, clean_pause)`.
    async fn flush_and_checkpoint_pause(
        &self,
        prepared: &PreparedSpare,
        cursor: u64,
    ) -> (bool, u64, bool) {
        let (core_ok, spare_ok) = self.flush_all_for_clean_pause(prepared).await;
        let (ckpt_cursor, clean_pause) = if spare_ok {
            self.flushed_cursor.set(cursor);
            (cursor, core_ok)
        } else {
            (self.flushed_cursor.get(), false)
        };
        let persisted = self
            .write_checkpoint(prepared, ckpt_cursor, clean_pause)
            .await;
        (spare_ok && persisted, ckpt_cursor, clean_pause)
    }

    fn job_slot(&self) -> &BackgroundJob {
        self.state.replace_job_slot(self.role)
    }

    fn op_kind(&self) -> OpKind {
        match self.role {
            MemberRole::Data => OpKind::Rebuild,
            MemberRole::Parity => OpKind::SyncParity,
        }
    }

    fn cancel_core_job(&self) -> Option<ReplaceReport> {
        match self.role {
            MemberRole::Data => self
                .state
                .core
                .cancel_data_rebuild()
                .map(ReplaceReport::Data),
            MemberRole::Parity => self
                .state
                .core
                .cancel_parity_sync()
                .map(ReplaceReport::Parity),
        }
    }

    fn initial_report(&self) -> ReplaceReport {
        match self.dref {
            DiskRef::Data(_) => ReplaceReport::Data(DataRebuildReport {
                target: self.dref,
                progress: Progress {
                    kind: OpKind::Rebuild,
                    unit: OpUnit::Bytes,
                    cursor: self.start_bytes,
                    total: self.required_len,
                    done: false,
                },
                read_errors: 0,
            }),
            DiskRef::Parity(j) => ReplaceReport::Parity(ParitySyncReport {
                progress: Progress {
                    kind: OpKind::SyncParity,
                    unit: OpUnit::Bytes,
                    cursor: self.start_bytes,
                    total: self.required_len,
                    done: false,
                },
                read_errors: 0,
                active_disks: 1,
                promoted_disks: 0,
                failed_disks: 0,
                active_slot_mask: 1u8 << j,
            }),
        }
    }

    async fn drive_rebuild(&self, prepared: &PreparedSpare) -> StepJobOutcome<ReplaceReport> {
        let cadence = CheckpointCadence::new(
            self.start_bytes,
            self.state.boot.rebuild_checkpoint_bytes,
            self.state.boot.rebuild_checkpoint_interval,
        );
        let pacer = self.state.job_pacer();
        let job_slot = self.job_slot();
        drive_step_job_with_hook(
            job_slot,
            &self.state.shutdown_flag,
            Some(&pacer),
            |step_bytes| {
                let cadence = &cadence;
                async move {
                    if cadence.take_resumed_from_pause() {
                        let _ = self
                            .write_checkpoint(prepared, self.flushed_cursor.get(), false)
                            .await;
                    }
                    match self.role {
                        MemberRole::Data => self
                            .state
                            .core
                            .data_rebuild_step(step_bytes)
                            .await
                            .map(ReplaceReport::Data),
                        MemberRole::Parity => self
                            .state
                            .core
                            .parity_sync_step(step_bytes)
                            .await
                            .map(ReplaceReport::Parity),
                    }
                }
            },
            || self.cancel_core_job(),
            ReplaceReport::live_snapshot,
            ReplaceReport::done,
            |r| {
                let cursor = r.cursor();
                let action = cadence.evaluate(cursor, job_slot, &self.state.shutdown_flag);
                let cadence = &cadence;
                async move {
                    match action {
                        CheckpointAction::DeferShutdown | CheckpointAction::None => {}
                        CheckpointAction::Pause => {
                            let (ok, ckpt_cursor, clean) =
                                self.flush_and_checkpoint_pause(prepared, cursor).await;
                            if ok {
                                cadence.mark_checkpointed(ckpt_cursor, clean);
                            } else {
                                if clean {
                                    cadence.mark_paused();
                                }
                                cadence.mark_attempt_failed();
                            }
                        }
                        CheckpointAction::Periodic => {
                            if self.flush_and_checkpoint(prepared, cursor).await {
                                cadence.mark_checkpointed(self.flushed_cursor.get(), false);
                            } else {
                                cadence.mark_attempt_failed();
                            }
                        }
                    }
                }
            },
        )
        .await
    }

    /// Run the whole replacement, invoking `on_accept` as soon as
    /// `prep_and_swap` accepts or rejects (BEFORE driving the background
    /// rebuild/parity-sync loop).
    pub(crate) async fn run(
        self,
        target: VerifiedTarget<ReadWrite>,
        on_accept: impl FnOnce(Result<JobHandle, String>),
    ) {
        let (prepared, rebuild_target_guard) = match self.prep_and_swap(target).await {
            Err(e) => {
                let state = Rc::clone(&self.state);
                let role = self.role;
                drop(self);
                state.replace_job_slot(role).abort();
                on_accept(Err(e));
                state.maybe_start_next_pending_boot_job();
                return;
            }
            Ok((prepared, guard)) => {
                let job_slot = self.job_slot();
                let handle =
                    JobHandle::new(self.op_kind(), self.state.boot.boot_id, job_slot.job_id());
                self.state.publish_job_started(
                    job_slot,
                    Some(JobTarget {
                        disk: self.disk.clone(),
                        guid: Some(self.old_member.part_uuid.as_guid()),
                    }),
                    self.initial_report().live_snapshot(),
                );
                on_accept(Ok(handle));
                (prepared, guard)
            }
        };

        let fallback_report = self.initial_report();
        let outcome = if !self.recompute_regions.is_empty() {
            let reg_res = match self.role {
                MemberRole::Data => {
                    self.state
                        .core
                        .data_rebuild_regions(&self.recompute_regions)
                        .await
                }
                MemberRole::Parity => {
                    self.state
                        .core
                        .parity_sync_regions(&self.recompute_regions)
                        .await
                }
            };
            match reg_res {
                Ok(()) => self.drive_rebuild(&prepared).await,
                Err(e) => StepJobOutcome::Failed(Some(fallback_report), e),
            }
        } else {
            self.drive_rebuild(&prepared).await
        };

        let old_part_uuid = self.old_member.part_uuid;
        let dev_path = self.spare_path.clone();
        let spare_inode = prepared.dev.dev_inode();
        let new_part_guid = prepared.new_part_uuid.as_guid();
        let (report, terminal) = match outcome {
            StepJobOutcome::Done(report) => {
                let new_part_typed = prepared.new_part_uuid;
                let new_part_uuid = new_part_typed.as_guid();
                let new_meta_part_uuid = prepared.new_meta_part_uuid;
                let new_intent_part_uuid = prepared.new_intent_part_uuid;
                let extra_replica = resolve_extra_replica(
                    new_part_typed,
                    prepared.fanout_meta.as_ref(),
                    new_meta_part_uuid,
                    &self.disk,
                    "replacement",
                );
                let err = match extra_replica {
                    Err(e) => {
                        log::error!(
                            "rebuild of {} complete but adding spare config replica failed: {e}",
                            ferraid_core::meta::format_member_display(&self.disk, new_part_uuid)
                        );
                        Some(format!(
                            "rebuild completed but adding spare config replica failed: {e}"
                        ))
                    }
                    Ok(extra_replica) => {
                        let new_meta_typed = extra_replica.as_ref().map(|&(_, meta_pu, _)| meta_pu);
                        let new_payload_len = prepared.new_payload_len;
                        let old_guid = self.old_guid;
                        let role = self.role;
                        let required_len = self.required_len;
                        let commit = self
                            .state
                            .commit_config_adding_replica(extra_replica, |m| {
                                let io_align = u64::from(m.io_align);
                                if let Some(mm) = m
                                    .members
                                    .iter_mut()
                                    .find(|mm| mm.part_uuid.as_guid() == old_guid)
                                {
                                    mm.part_uuid = new_part_typed;
                                    mm.state = MemberState::Ok;
                                    mm.usable_bytes = match role {
                                        MemberRole::Data => required_len,
                                        MemberRole::Parity => {
                                            align_down(new_payload_len, io_align).max(required_len)
                                        }
                                    };
                                    mm.meta_part_uuid = new_meta_typed;
                                    if let MemberRoleSpec::Parity {
                                        ref mut intent_part_uuid,
                                        ..
                                    } = mm.role_spec
                                    {
                                        *intent_part_uuid = new_intent_part_uuid;
                                    }
                                }
                            })
                            .await;
                        match commit {
                            Ok(seqno) => {
                                self.state.replace_member_runtime(
                                    self.old_guid,
                                    new_part_uuid,
                                    self.spare_path.clone(),
                                    spare_inode,
                                );
                                let old_intent_file =
                                    (self.role == MemberRole::Parity).then(|| {
                                        pool_intent_path(
                                            &self.state.boot.intent_log_dir,
                                            &self.state.boot.array_guid.to_hex(),
                                            &self.old_guid.to_hex(),
                                        )
                                    });
                                let stale_intent = old_intent_file.filter(|old_ip| {
                                    prepared.new_intent_path.as_ref() != Some(old_ip)
                                });
                                cleanup_rebuild_artifacts(
                                    &self.state,
                                    self.checkpoints_file.clone(),
                                    old_part_uuid,
                                    &self.disk,
                                    stale_intent,
                                )
                                .await;
                                log::info!(
                                    "rebuild of {} complete (config seqno {seqno})",
                                    ferraid_core::meta::format_member_display(
                                        &self.disk,
                                        new_part_uuid
                                    )
                                );
                                None
                            }
                            Err(e) => {
                                log::error!(
                                    "rebuild of {} complete but the config commit failed: {e}",
                                    ferraid_core::meta::format_member_display(
                                        &self.disk,
                                        new_part_uuid
                                    )
                                );
                                Some(format!(
                                    "rebuild completed but the config commit failed: {e}"
                                ))
                            }
                        }
                    }
                };
                let terminal = match err {
                    None => JobTerminalState::Succeeded,
                    Some(message) => JobTerminalState::Failed { message },
                };
                (report, terminal)
            }
            StepJobOutcome::Cancelled(last) => {
                let removable_intent = if prepared.intent_created
                    || (self.resuming && prepared.new_part_uuid.as_guid() != self.old_guid)
                {
                    prepared.new_intent_path.clone()
                } else {
                    None
                };
                drop(prepared);
                cleanup_rebuild_artifacts(
                    &self.state,
                    self.checkpoints_file.clone(),
                    old_part_uuid,
                    &self.disk,
                    removable_intent,
                )
                .await;
                log::info!(
                    "rebuild of {} cancelled; member remains failed",
                    ferraid_core::meta::format_member_display(&self.disk, self.old_guid)
                );
                (last.unwrap_or(fallback_report), JobTerminalState::Cancelled)
            }
            StepJobOutcome::Interrupted(last) => {
                let cursor = last
                    .as_ref()
                    .map_or(self.start_bytes, ReplaceReport::cursor);
                let _ = self.flush_and_checkpoint_pause(&prepared, cursor).await;
                drop(prepared);
                log::info!(
                    "rebuild of {} interrupted by shutdown; resumes from checkpoints.state on next start",
                    ferraid_core::meta::format_member_display(&self.disk, self.old_guid)
                );
                (
                    last.unwrap_or(fallback_report),
                    JobTerminalState::Interrupted,
                )
            }
            StepJobOutcome::Failed(last, e) => {
                let _ = self.cancel_core_job();
                let removable_intent = if prepared.intent_created
                    || (self.resuming && prepared.new_part_uuid.as_guid() != self.old_guid)
                {
                    prepared.new_intent_path.clone()
                } else {
                    None
                };
                drop(prepared);
                cleanup_rebuild_artifacts(
                    &self.state,
                    self.checkpoints_file.clone(),
                    old_part_uuid,
                    &self.disk,
                    removable_intent,
                )
                .await;
                log::error!(
                    "rebuild of {} failed: {e} (run replace again with a fresh device)",
                    ferraid_core::meta::format_member_display(&self.disk, self.old_guid)
                );
                (
                    last.unwrap_or(fallback_report),
                    JobTerminalState::Failed {
                        message: e.to_string(),
                    },
                )
            }
        };
        let ReplaceJob {
            state,
            disk,
            role,
            old_guid,
            ..
        } = self;
        let final_guid = if matches!(terminal, JobTerminalState::Succeeded) {
            new_part_guid
        } else {
            old_guid
        };
        let job_slot = state.replace_job_slot(role);
        let completed = job_slot.complete(
            report.into_outcome(disk, Some(final_guid), dev_path),
            terminal,
        );
        drop(rebuild_target_guard);
        state.finish_job(job_slot, completed);
        state.maybe_start_next_pending_boot_job();
    }
}

async fn cleanup_rebuild_artifacts(
    state: &CoordState,
    checkpoints_file: PathBuf,
    old_part_uuid: PayloadPartUuid,
    label: &str,
    intent_file: Option<PathBuf>,
) {
    if let Some(pg) = PoolGuid::try_new(state.boot.array_guid) {
        state
            .remove_checkpoint_offload(&checkpoints_file, pg, old_part_uuid, label)
            .await;
    }
    if let Some(ip) = intent_file {
        let _ = state
            .run_offload(move || {
                let _ = remove_file_synced(&ip);
            })
            .await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::DiskHealth;
    use std::cell::{Cell, RefCell};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use ferraid_core::checkpoints::TaskCheckpoints;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Hash128,
        MemberMeta, MemberState, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use ferraid_proto::status::ArrayState;

    use crate::coordinator::boot::{StartOptions, assemble_core};
    use crate::coordinator::config;
    use crate::coordinator::jobs::{JobRegistry, TestRebuildGate};
    use crate::coordinator::mailbox::{CoordMsg, DoorbellChannel};
    use crate::coordinator::peek::{CoreSnapshot, PeekHandle, TransitionTracker};
    use crate::coordinator::tests::{create_gpt_fixture_sized, create_sealable_memfd};
    use crate::disk::checkpoints::write_checkpoints;
    use crate::disk::host_config::{CONFIG_IMG_FILENAME, pool_intent_path};
    use crate::disk::member_format::{
        commit_gpt_member, find_member_gpt_layout, format_host_intent_file, generate_guid,
        plan_gpt_member,
    };
    use crate::io::uring_dev::UringReactor;
    use crate::test_support::{make_sparse, tempdir};
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
    use ferraid_core::file_dev::FileDev;
    use std::os::unix::fs::symlink;
    use std::os::unix::io::{AsRawFd, OwnedFd};

    type TestCoordHarness = (
        Rc<CoordState>,
        Rc<smol::LocalExecutor<'static>>,
        UringReactor,
        Arc<DoorbellChannel<CoordMsg>>,
        Box<u64>,
    );

    fn make_state(fx: &crate::coordinator::tests::GptFixture) -> TestCoordHarness {
        let mut opts = StartOptions::for_pool("reppool");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = crate::disk::probe::ScanConfig::only_dir(fx._dir.path());
        let mut doorbell_buf = Box::new(0u64);
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let boot = assemble_core(&opts, &reactor, &exe, &channel, &mut doorbell_buf).unwrap();
        let n_parity = boot.info.meta.members_of(MemberRole::Parity).count();
        let r = boot.core.layout().region_size();
        let hp = boot.config.host_path();
        let md = config::compute_metadata_status(
            boot.info.meta.config_placement,
            boot.config.disk_replica_count(),
            hp.as_deref(),
            &boot.boot_ctx.intent_log_dir,
        );
        let peek = PeekHandle::new(CoreSnapshot::placeholder(
            boot.boot_ctx.boot_id,
            boot.boot_ctx.started_at,
            &boot.info.meta,
            boot.info.seqno,
            boot.core.stats(),
            r,
            boot.boot_ctx.parity_cover,
            md,
            boot.boot_ctx.read_only,
        ));
        let transitions =
            TransitionTracker::new(ArrayState::Healthy, boot.core.failed_disk_count(), n_parity);
        let jobs = JobRegistry::new(boot.boot_ctx.boot_id, r);
        jobs.recovery.abort();
        let state = Rc::new(CoordState {
            core: boot.core,
            exe: Rc::clone(&exe),
            reactor: reactor.clone(),
            doorbell: channel.doorbell(),
            inflight: Rc::new(Cell::new(0usize)),
            config: boot.config,
            members: RefCell::new(boot.members),
            jobs,
            transitions,
            boot: boot.boot_ctx,
            peek,
            dev_telemetry: boot.dev_telemetry,
            shutdown_flag: Rc::new(Cell::new(false)),
            attached_vdevs: RefCell::new(Vec::new()),
            user_recovery_unavailable: Cell::new(false),
            ublk_json_path: RefCell::new(None),
            late_attach_tx: Arc::new(DoorbellChannel::new_nonblock().unwrap()),
            telemetry_sampler: RefCell::new(ferraid_proto::telemetry::TelemetrySampler::new()),
            rebuild_target: RefCell::new(None),
            pending_clear_data: RefCell::new(Vec::new()),
            pending_sync_parity: RefCell::new(Vec::new()),
            last_sweep: RefCell::new(None),
        });
        (state, exe, reactor, channel, doorbell_buf)
    }

    fn drive_local<T: 'static>(
        exe: &Rc<smol::LocalExecutor<'static>>,
        reactor: &UringReactor,
        channel: &Arc<DoorbellChannel<CoordMsg>>,
        doorbell_buf: &mut Box<u64>,
        fut: impl std::future::Future<Output = T> + 'static,
    ) -> T {
        let (tx, rx) = mpsc::channel();
        exe.spawn(async move {
            let _ = tx.send(fut.await);
        })
        .detach();
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            assert!(Instant::now() < deadline, "local future timed out");
            while exe.try_tick() {}
            if let Ok(v) = rx.try_recv() {
                return v;
            }
            if reactor.submit_and_drain().unwrap() {
                reactor
                    .arm_doorbell(
                        channel.eventfd_raw(),
                        &mut **doorbell_buf as *mut u64 as *mut u8,
                    )
                    .unwrap();
            }
        }
    }

    #[test]
    fn replace_job_new_clamps_and_aligns_start_bytes_and_rejects_missing_member() {
        let fx = create_gpt_fixture_sized("rep_new", "reppool", 4 << 20, 16 << 10);
        let (state, _exe, reactor, _channel, _buf) = make_state(&fx);
        let spare = fx._dir.path().join("sp.img");

        // Missing old_guid -> Err.
        let missing = ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "data-0".into(),
                resolved: (DiskRef::Data(0), generate_guid().unwrap(), MemberRole::Data),
                spare_path_buf: spare.clone(),
                self_replace: false,
                start_bytes: 0,
                recompute_regions: Vec::new(),
                expected_payload_uuid: None,
                expected_meta_uuid: None,
                target_intent_part_uuid: None,
                resuming: false,
            },
        );
        let missing_err = missing.err().expect("missing old_guid must fail");
        assert!(
            missing_err.contains("not in config"),
            "unexpected ReplaceJob::new error: {missing_err}"
        );

        // Huge start_bytes clamps to required_len.
        let resolved = state.resolve("data-0").unwrap();
        let job = ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "data-0".into(),
                resolved,
                spare_path_buf: spare.clone(),
                self_replace: false,
                start_bytes: u64::MAX,
                recompute_regions: Vec::new(),
                expected_payload_uuid: None,
                expected_meta_uuid: None,
                target_intent_part_uuid: None,
                resuming: false,
            },
        )
        .unwrap();
        assert_eq!(job.start_bytes, job.required_len);

        // Unaligned sub-EOF start_bytes aligns down to io_align.
        let aligned_job = ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "data-0".into(),
                resolved,
                spare_path_buf: spare,
                self_replace: false,
                start_bytes: 8192 + 123,
                recompute_regions: Vec::new(),
                expected_payload_uuid: None,
                expected_meta_uuid: None,
                target_intent_part_uuid: None,
                resuming: false,
            },
        )
        .unwrap();
        assert_eq!(aligned_job.start_bytes, 8192);
        reactor.cancel_and_drain();
    }

    #[test]
    fn check_foreign_config_on_accepts_blank_and_same_pool_rejects_foreign() {
        let fx = create_gpt_fixture_sized("rep_foreign", "reppool", 4 << 20, 16 << 10);
        let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
        let spare = fx._dir.path().join("cfg_sp.img");
        make_sparse(&spare, ferraid_core::format::config_page::CONFIG_MIN_BYTES);
        let resolved = state.resolve("data-0").unwrap();
        let make_job = || {
            ReplaceJob::new(
                Rc::clone(&state),
                ReplaceParams {
                    disk: "data-0".into(),
                    resolved,
                    spare_path_buf: spare.clone(),
                    self_replace: false,
                    start_bytes: 0,
                    recompute_regions: Vec::new(),
                    expected_payload_uuid: None,
                    expected_meta_uuid: None,
                    target_intent_part_uuid: None,
                    resuming: false,
                },
            )
            .unwrap()
        };

        let dev = UringDev::open(&spare, reactor.clone()).unwrap();

        // 1. Blank -> Ok.
        let r_blank = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
            let job = make_job();
            let d = dev.clone();
            async move { job.check_foreign_config_on(&d).await }
        });
        assert!(r_blank.is_ok());

        // 2. Same pool -> Ok.
        let (same_doc, _) = state.config.current();
        let page = ferraid_core::format::config_page::DecodedConfigPage::encode_slot(
            &same_doc,
            1,
            1,
            Hash128::ZERO,
        )
        .unwrap();
        let mut ab = vec![0u8; ferraid_core::format::config_page::CONFIG_MIN_BYTES as usize];
        ab[..page.len()].copy_from_slice(&page);
        std::fs::write(&spare, &ab).unwrap();
        let r_same = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
            let job = make_job();
            let d = dev.clone();
            async move { job.check_foreign_config_on(&d).await }
        });
        assert!(r_same.is_ok(), "unexpected error: {r_same:?}");

        // 3. Foreign pool -> Err.
        let foreign_doc = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::Host,
            array_guid: PoolGuid::try_from(generate_guid().unwrap()).unwrap(),
            array_name: PoolName::new("otherpool").unwrap(),
            region_size: 16384,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    4096,
                    None,
                ),
                MemberMeta::new_parity(
                    PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    4096,
                    0,
                    None,
                    None,
                ),
            ],
        };
        let fpage = ferraid_core::format::config_page::DecodedConfigPage::encode_slot(
            &foreign_doc,
            1,
            1,
            Hash128::ZERO,
        )
        .unwrap();
        let mut fab = vec![0u8; ferraid_core::format::config_page::CONFIG_MIN_BYTES as usize];
        fab[..fpage.len()].copy_from_slice(&fpage);
        std::fs::write(&spare, &fab).unwrap();
        let r_foreign = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
            let job = make_job();
            async move { job.check_foreign_config_on(&dev).await }
        });
        assert!(
            r_foreign
                .unwrap_err()
                .contains("already carries ferraid config metadata")
        );
        reactor.cancel_and_drain();
    }

    #[test]
    fn cleanup_rebuild_artifacts_removes_state_and_intent_file() {
        let fx = create_gpt_fixture_sized("rep_clean", "reppool", 4 << 20, 16 << 10);
        let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
        let rstate = fx._dir.path().join("checkpoints.state");
        let intent = fx._dir.path().join("intent_test.img");
        let old_pu = state.config.current().0.members[0].part_uuid;
        let cp = TaskCheckpoints::single(
            PoolGuid::try_from(state.boot.array_guid).unwrap(),
            TaskCheckpoint {
                task_kind: TaskKind::RebuildData,
                clean_pause: false,
                phase: 0,
                old_part_uuid: old_pu,
                new_part_uuid: old_pu,
                new_meta_part_uuid: None,
                new_intent_part_uuid: None,
                cursor_bytes: 0,
                parity_epoch: 0,
            },
        );
        write_checkpoints(&rstate, &cp).unwrap();
        std::fs::write(&intent, b"intent").unwrap();

        drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
            let st = Rc::clone(&state);
            let rs = rstate.clone();
            let ip = intent.clone();
            async move { cleanup_rebuild_artifacts(&st, rs, old_pu, "data-0", Some(ip)).await }
        });
        assert!(
            crate::disk::checkpoints::read_checkpoints(&rstate)
                .unwrap()
                .is_none_or(|c| c.entries.is_empty())
        );
        assert!(!intent.exists());
        reactor.cancel_and_drain();
    }

    #[test]
    fn clear_rebuild_target_guard_displays_spare_while_rebuilding_and_clears_on_drop() {
        let fx = create_gpt_fixture_sized("rep_tgt", "reppool", 4 << 20, 16 << 10);
        let (state, _exe, reactor, _channel, _doorbell_buf) = make_state(&fx);
        let orig_path = fx.d0.display().to_string();
        let spare = fx._dir.path().join("spare_display.img");
        let spare_str = spare.display().to_string();
        make_sparse(&spare, 4 << 20);

        // Healthy member rejects replace with human-readable lowercase health name.
        let resolved = state.resolve("data-0").unwrap();
        let check_err = ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "data-0".into(),
                resolved,
                spare_path_buf: spare.clone(),
                self_replace: false,
                start_bytes: 0,
                recompute_regions: Vec::new(),
                expected_payload_uuid: None,
                expected_meta_uuid: None,
                target_intent_part_uuid: None,
                resuming: false,
            },
        )
        .unwrap()
        .check_target_failed()
        .unwrap_err();
        assert!(
            check_err.contains("(health: healthy)"),
            "expected lowercase health name, got: {check_err}"
        );

        // Guard does not override dev_path when member is Healthy.
        {
            let _guard = ClearRebuildTargetOnDrop::set(
                Rc::clone(&state),
                DiskRef::Data(0),
                spare_str.clone(),
            );
            state.publish_snapshot();
            assert_eq!(state.peek.array_status().members[0].dev_path, orig_path);
        }
        assert!(state.rebuild_target.borrow().is_none());

        // Fail data-0 and swap in a spare so DiskHealth becomes Rebuilding.
        state.core.fail_disk(DiskRef::Data(0));
        let spare_dev = UringDev::open(&spare, reactor.clone()).unwrap();
        let metered = MeteredUringDev::with_telemetry(
            spare_dev,
            Arc::new(AtomicDiskTelemetry::new(state.boot.started_at)),
            IoClass::Data,
        );
        state
            .core
            .replace_data_disk_at_cursor(0, metered, 0)
            .unwrap();

        // While guard is alive and health == Rebuilding, snapshot exposes spare_str.
        let unwind_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = ClearRebuildTargetOnDrop::set(
                Rc::clone(&state),
                DiskRef::Data(0),
                spare_str.clone(),
            );
            state.publish_snapshot();
            let st = state.peek.array_status();
            assert_eq!(st.members[0].health, DiskHealth::Rebuilding);
            assert_eq!(st.members[0].dev_path, spare_str);
            panic!("simulated exit");
        }));
        assert!(unwind_res.is_err());
        assert!(
            state.rebuild_target.borrow().is_none(),
            "RAII guard must clear rebuild_target even on unwind"
        );
        state.publish_snapshot();
        assert_eq!(state.peek.array_status().members[0].dev_path, orig_path);

        reactor.cancel_and_drain();
    }

    /// Deterministic `{FreshSpare, SelfReplace, Resuming} × {CommitOk, CommitErr, StepFailed, Cancelled}`
    /// postcondition matrix (`24-N2`) asserting exact post-state of:
    /// - `rebuild.state` presence,
    /// - `intent_<new>.img` and `intent_<old>.img` presence,
    /// - `ConfigManager` disk/host replica counts & `contains_disk_replica`,
    /// - `ArrayMeta` member `part_uuid` / `state` / `meta_part_uuid`,
    /// - `JobTerminalState` in `last_job(OpKind::Rebuild)`.
    #[test]
    fn replace_job_postcondition_matrix_fresh_self_resuming_x_outcomes() {
        #[derive(Clone, Copy, Debug)]
        enum Mode {
            FreshSpare,
            SelfReplace,
            Resuming,
        }
        #[derive(Clone, Copy, Debug)]
        enum Outcome {
            CommitOk,
            CommitErr,
            StepFailed,
            Cancelled,
        }

        fn make_memfd_file(
            dir: &std::path::Path,
            file_name: &str,
            size: u64,
        ) -> (PathBuf, OwnedFd) {
            let memfd = create_sealable_memfd(file_name);
            let f = std::fs::File::from(memfd.try_clone().unwrap());
            f.set_len(size).unwrap();
            let path = dir.join(file_name);
            symlink(format!("/proc/self/fd/{}", memfd.as_raw_fd()), &path).unwrap();
            (path, memfd)
        }

        let data_disk_len = 4u64 << 20;
        let parity_disk_len = 5u64 << 20;
        let region_size = 16u64 << 10;

        for mode in [Mode::FreshSpare, Mode::SelfReplace, Mode::Resuming] {
            for outcome in [
                Outcome::CommitOk,
                Outcome::CommitErr,
                Outcome::StepFailed,
                Outcome::Cancelled,
            ] {
                let tag = format!("{mode:?}/{outcome:?}");
                let dir = tempdir();
                let pools_dir = dir.path().join("pools");
                let d0 = dir.path().join("d0.img");
                let d1 = dir.path().join("d1.img");
                let p0 = dir.path().join("p0.img");
                make_sparse(&d0, data_disk_len);
                make_sparse(&d1, data_disk_len);
                make_sparse(&p0, parity_disk_len);

                let array_guid = generate_guid().unwrap();
                let mut members = Vec::with_capacity(3);
                let mut replicas = Vec::new();
                // Format data disks without P2 (like adopted data disks) and parity-0 with P2
                // under ConfigPlacement::OnDisk so ONLY parity-0 + host carry config replicas:
                // this exercises real `extra_replica = Some(...)` in `commit_adding_replica`
                // while allowing deterministic `CommitErr` via sealing host + P2-truncating spare.
                for (i, path) in [&d0, &d1].iter().enumerate() {
                    let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
                    let plan = plan_gpt_member(
                        path,
                        lock.as_backing_ref(),
                        MemberRole::Data,
                        false,
                        false,
                        "matpool",
                    )
                    .unwrap();
                    let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
                    members.push(MemberMeta::new_data(
                        fmt.part_uuid,
                        DataSlot::new(i as u8).unwrap(),
                        MemberState::Ok,
                        fmt.usable_bytes,
                        fmt.meta_part_uuid,
                    ));
                }
                let p_lock = open_exclusive_backing::<ReadWrite>(&p0).unwrap();
                let has_p_cfg = ConfigPlacement::OnDisk.has_disk_config();
                let p_plan = plan_gpt_member(
                    &p0,
                    p_lock.as_backing_ref(),
                    MemberRole::Parity,
                    has_p_cfg,
                    false,
                    "matpool",
                )
                .unwrap();
                let p_fmt = commit_gpt_member(&p0, &p_lock, &p_plan).unwrap();
                drop(p_lock);
                let old_pu = p_fmt.part_uuid;
                let old_mu = p_fmt.meta_part_uuid.unwrap();
                let parity_cover = p_fmt.usable_bytes;
                let iparams = intent_params_with_epoch(
                    *array_guid.as_bytes(),
                    *old_pu.as_bytes(),
                    region_size,
                    parity_cover,
                    0,
                );
                let old_intent_path =
                    pool_intent_path(&pools_dir, &array_guid.to_hex(), &old_pu.to_hex());
                format_host_intent_file(&old_intent_path, &iparams).unwrap();
                replicas.push((p_fmt.meta_slice.unwrap(), ReplicaId::Disk(old_mu)));
                members.push(MemberMeta::new_parity(
                    old_pu,
                    ParityKind::P,
                    MemberState::Failed,
                    parity_cover,
                    0,
                    Some(old_mu),
                    None,
                ));

                let meta = ArrayMeta {
                    format_version: ARRAY_META_FORMAT_VERSION,
                    config_placement: ConfigPlacement::OnDisk,
                    array_guid: PoolGuid::try_from(array_guid).unwrap(),
                    array_name: PoolName::new("matpool").unwrap(),
                    region_size,
                    io_align: DEFAULT_IO_ALIGN,
                    members,
                };

                let host_pool_dir = pools_dir.join(array_guid.to_hex());
                std::fs::create_dir_all(&host_pool_dir).unwrap();
                let boot_cfg_img = host_pool_dir.join(CONFIG_IMG_FILENAME);
                make_sparse(
                    &boot_cfg_img,
                    ferraid_core::format::config_page::CONFIG_MIN_BYTES,
                );
                replicas.push((
                    FileDev::open(&boot_cfg_img, true).unwrap(),
                    ReplicaId::Host(0),
                ));
                smol::block_on(ConfigMirror::format(replicas, meta)).unwrap();

                let gate = TestRebuildGate::new_held();
                let mut opts = StartOptions::for_pool("matpool");
                opts.allow_missing_disks = true;
                opts.host_config_dir = Some(pools_dir.clone());
                opts.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
                opts.test_rebuild_gate = Some(gate.clone());

                let mut doorbell_buf = Box::new(0u64);
                let reactor = UringReactor::new(64).unwrap();
                let exe = Rc::new(smol::LocalExecutor::new());
                let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
                let boot =
                    assemble_core(&opts, &reactor, &exe, &channel, &mut doorbell_buf).unwrap();

                // Swap ConfigManager's single host replica to a sealable memfd seeded
                // with the exact formatted config image so CommitErr seals it cleanly.
                let (host_memfd_link, host_memfd) = make_memfd_file(
                    dir.path(),
                    "host_config_memfd.img",
                    ferraid_core::format::config_page::CONFIG_MIN_BYTES,
                );
                {
                    let bytes = std::fs::read(&boot_cfg_img).unwrap();
                    let mut f = std::fs::File::from(host_memfd.try_clone().unwrap());
                    std::io::Write::write_all(&mut f, &bytes).unwrap();
                    f.sync_all().unwrap();
                }
                let host_uring = UringDev::open(&host_memfd_link, reactor.clone()).unwrap();
                let pool_guid = PoolGuid::try_from(array_guid).unwrap();
                let host_tag = host_memfd_link.clone();
                let (memfd_mirror, _) =
                    drive_local(&exe, &reactor, &channel, &mut doorbell_buf, async move {
                        ConfigMirror::assemble_tagged(
                            vec![(
                                host_uring,
                                ReplicaId::Host(0),
                                crate::disk::assemble::MirrorReplicaTag::Host(host_tag),
                            )],
                            Some(&pool_guid),
                        )
                        .await
                        .unwrap()
                    });
                let config_mgr = Rc::new(config::ConfigManager::new(
                    memfd_mirror,
                    None,
                    boot.info.meta.clone(),
                    boot.info.seqno,
                ));

                let n_parity = boot.info.meta.members_of(MemberRole::Parity).count();
                let r = boot.core.layout().region_size();
                let hp = config_mgr.host_path();
                let md = config::compute_metadata_status(
                    boot.info.meta.config_placement,
                    config_mgr.disk_replica_count(),
                    hp.as_deref(),
                    &boot.boot_ctx.intent_log_dir,
                );
                let peek = PeekHandle::new(CoreSnapshot::placeholder(
                    boot.boot_ctx.boot_id,
                    boot.boot_ctx.started_at,
                    &boot.info.meta,
                    boot.info.seqno,
                    boot.core.stats(),
                    r,
                    boot.boot_ctx.parity_cover,
                    md,
                    boot.boot_ctx.read_only,
                ));
                let transitions = TransitionTracker::new(
                    ArrayState::Degraded,
                    boot.core.failed_disk_count(),
                    n_parity,
                );
                let jobs = JobRegistry::new(boot.boot_ctx.boot_id, r);
                jobs.recovery.abort();
                jobs.rebuild
                    .set_test_step_gate(Some((gate.clone(), channel.doorbell())));
                jobs.sync_parity
                    .set_test_step_gate(Some((gate.clone(), channel.doorbell())));
                let state = Rc::new(CoordState {
                    core: boot.core,
                    exe: Rc::clone(&exe),
                    reactor: reactor.clone(),
                    doorbell: channel.doorbell(),
                    inflight: Rc::new(Cell::new(0usize)),
                    config: config_mgr,
                    members: RefCell::new(boot.members),
                    jobs,
                    transitions,
                    boot: boot.boot_ctx,
                    peek,
                    dev_telemetry: boot.dev_telemetry,
                    shutdown_flag: Rc::new(Cell::new(false)),
                    attached_vdevs: RefCell::new(Vec::new()),
                    user_recovery_unavailable: Cell::new(false),
                    ublk_json_path: RefCell::new(None),
                    telemetry_sampler: RefCell::new(
                        ferraid_proto::telemetry::TelemetrySampler::new(),
                    ),
                    rebuild_target: RefCell::new(None),
                    pending_clear_data: RefCell::new(Vec::new()),
                    pending_sync_parity: RefCell::new(Vec::new()),
                    late_attach_tx: Arc::new(DoorbellChannel::new_nonblock().unwrap()),
                    last_sweep: RefCell::new(None),
                });

                // Initial failed parity-0 has zero disk config replicas and 1 host replica.
                assert_eq!(state.config.disk_replica_count(), 0, "{tag}");
                assert_eq!(state.config.host_replica_count(), 1, "{tag}");
                let init_seqno = state.config.current().1;
                let rstate_file = checkpoints_path(&pools_dir, &array_guid.to_hex());

                // Prepare target device + ReplaceParams per mode.
                let (spare_path, spare_memfd, params, target, expected_new_pu_opt) = match mode {
                    Mode::FreshSpare => {
                        let (sp, sp_fd) = make_memfd_file(dir.path(), "spare.img", parity_disk_len);
                        let backing = open_exclusive_backing::<ReadWrite>(&sp).unwrap();
                        let vt = VerifiedTarget::for_existing_member(sp.clone(), backing).unwrap();
                        let resolved = state.resolve("parity-0").unwrap();
                        (
                            sp.clone(),
                            sp_fd,
                            ReplaceParams {
                                disk: "parity-0".into(),
                                resolved,
                                spare_path_buf: sp,
                                self_replace: false,
                                start_bytes: 0,
                                recompute_regions: Vec::new(),
                                expected_payload_uuid: None,
                                expected_meta_uuid: None,
                                target_intent_part_uuid: None,
                                resuming: false,
                            },
                            vt,
                            None,
                        )
                    }
                    Mode::SelfReplace => {
                        // Copy p0's formatted GPT image into a sealable memfd so
                        // CommitErr/StepFailed can seal/truncate it while reusing p0's
                        // exact payload & meta PARTUUIDs (`self_replace = true`).
                        let (sp, sp_fd) =
                            make_memfd_file(dir.path(), "self_p0.img", parity_disk_len);
                        {
                            let bytes = std::fs::read(&p0).unwrap();
                            let mut f = std::fs::File::from(sp_fd.try_clone().unwrap());
                            std::io::Write::write_all(&mut f, &bytes).unwrap();
                            f.sync_all().unwrap();
                        }
                        let backing = open_exclusive_backing::<ReadWrite>(&sp).unwrap();
                        let vt = VerifiedTarget::for_existing_member(sp.clone(), backing).unwrap();
                        let resolved = state.resolve("parity-0").unwrap();
                        (
                            sp.clone(),
                            sp_fd,
                            ReplaceParams {
                                disk: "parity-0".into(),
                                resolved,
                                spare_path_buf: sp,
                                self_replace: true,
                                start_bytes: 0,
                                recompute_regions: Vec::new(),
                                expected_payload_uuid: None,
                                expected_meta_uuid: None,
                                target_intent_part_uuid: None,
                                resuming: false,
                            },
                            vt,
                            Some(old_pu),
                        )
                    }
                    Mode::Resuming => {
                        let (sp, sp_fd) =
                            make_memfd_file(dir.path(), "resume_spare.img", parity_disk_len);
                        let (sp_pu, sp_mu) = {
                            let lock = open_exclusive_backing::<ReadWrite>(&sp).unwrap();
                            let plan = plan_gpt_member(
                                &sp,
                                lock.as_backing_ref(),
                                MemberRole::Parity,
                                has_p_cfg,
                                false,
                                "matpool",
                            )
                            .unwrap();
                            let fmt = commit_gpt_member(&sp, &lock, &plan).unwrap();
                            (fmt.part_uuid, fmt.meta_part_uuid.unwrap())
                        };
                        let sp_iparams = intent_params_with_epoch(
                            *array_guid.as_bytes(),
                            *sp_pu.as_bytes(),
                            region_size,
                            parity_cover,
                            0,
                        );
                        let sp_intent_path =
                            pool_intent_path(&pools_dir, &array_guid.to_hex(), &sp_pu.to_hex());
                        format_host_intent_file(&sp_intent_path, &sp_iparams).unwrap();
                        write_checkpoints(
                            &rstate_file,
                            &TaskCheckpoints::single(
                                PoolGuid::try_from(array_guid).unwrap(),
                                TaskCheckpoint {
                                    task_kind: TaskKind::ReplaceParity,
                                    clean_pause: true,
                                    phase: 0,
                                    old_part_uuid: old_pu,
                                    new_part_uuid: sp_pu,
                                    new_meta_part_uuid: Some(sp_mu),
                                    new_intent_part_uuid: None,
                                    cursor_bytes: 16 * 4096,
                                    parity_epoch: 0,
                                },
                            ),
                        )
                        .unwrap();
                        let backing = open_exclusive_backing::<ReadWrite>(&sp).unwrap();
                        let vt = VerifiedTarget::for_existing_member(sp.clone(), backing).unwrap();
                        let resolved = state.resolve("parity-0").unwrap();
                        (
                            sp.clone(),
                            sp_fd,
                            ReplaceParams {
                                disk: "parity-0".into(),
                                resolved,
                                spare_path_buf: sp,
                                self_replace: false,
                                start_bytes: 16 * 4096,
                                recompute_regions: Vec::new(),
                                expected_payload_uuid: Some(sp_pu),
                                expected_meta_uuid: Some(sp_mu),
                                target_intent_part_uuid: None,
                                resuming: true,
                            },
                            vt,
                            Some(sp_pu),
                        )
                    }
                };

                assert!(
                    state.claim_replace_slot(MemberRole::Parity).is_ok(),
                    "{tag}"
                );
                let job = ReplaceJob::new(Rc::clone(&state), params).unwrap();
                let (acc_tx, acc_rx) = mpsc::channel();
                exe.spawn(async move {
                    job.run(target, move |r| {
                        let _ = acc_tx.send(r);
                    })
                    .await;
                })
                .detach();

                // Drive until `on_accept` fires (prep_and_swap complete; rebuild parked at gate).
                let accept_deadline = Instant::now() + Duration::from_secs(15);
                let accept_res = loop {
                    assert!(Instant::now() < accept_deadline, "{tag}: accept timed out");
                    while exe.try_tick() {}
                    if let Ok(r) = acc_rx.try_recv() {
                        break r;
                    }
                    if reactor.submit_and_drain().unwrap() {
                        reactor
                            .arm_doorbell(
                                channel.eventfd_raw(),
                                &mut *doorbell_buf as *mut u64 as *mut u8,
                            )
                            .unwrap();
                    }
                };
                accept_res.unwrap_or_else(|e| panic!("{tag}: prep_and_swap failed: {e}"));
                while exe.try_tick() {}

                // Discover the spare's exact payload UUID & P2 meta offset from its GPT now.
                let sp_layout = find_member_gpt_layout(&spare_path)
                    .unwrap()
                    .expect("prepared spare must carry GPT layout");
                let new_pu = sp_layout.payload_part_uuid;
                if let Some(exp) = expected_new_pu_opt {
                    assert_eq!(new_pu, exp, "{tag}: spare payload UUID mismatch");
                }
                let new_intent_path =
                    pool_intent_path(&pools_dir, &array_guid.to_hex(), &new_pu.to_hex());
                assert!(
                    rstate_file.exists(),
                    "{tag}: rebuild.state must exist mid-rebuild"
                );
                assert!(
                    new_intent_path.exists(),
                    "{tag}: new intent file must exist mid-rebuild"
                );

                // Inject deterministic outcome fault while rebuild is parked at gate.
                match outcome {
                    Outcome::CommitOk => {
                        gate.release();
                    }
                    Outcome::CommitErr => {
                        // Seal host config memfd read-only AND truncate spare memfd to
                        // `meta_start` + F_SEAL_GROW so P1 payload writes succeed during
                        // rebuild while P2 config writes fail with EPERM in Phase 1!
                        unsafe {
                            assert_eq!(
                                libc::fcntl(
                                    host_memfd.as_raw_fd(),
                                    libc::F_ADD_SEALS,
                                    libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
                                ),
                                0
                            );
                        }
                        let meta_start = sp_layout.meta_start.expect("parity spare has P2");
                        let sp_file = std::fs::File::from(spare_memfd.try_clone().unwrap());
                        sp_file.set_len(meta_start).unwrap();
                        unsafe {
                            assert_eq!(
                                libc::fcntl(
                                    spare_memfd.as_raw_fd(),
                                    libc::F_ADD_SEALS,
                                    libc::F_SEAL_GROW,
                                ),
                                0
                            );
                        }
                        gate.release();
                    }
                    Outcome::StepFailed => {
                        // Seal spare memfd read-only so rebuild_step write fails fatally.
                        unsafe {
                            assert_eq!(
                                libc::fcntl(
                                    spare_memfd.as_raw_fd(),
                                    libc::F_ADD_SEALS,
                                    libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
                                ),
                                0
                            );
                        }
                        gate.release();
                    }
                    Outcome::Cancelled => {
                        assert!(state.jobs.sync_parity.request_cancel(), "{tag}");
                        gate.release();
                    }
                }

                // Drive until parity replace job finishes.
                let finish_deadline = Instant::now() + Duration::from_secs(30);
                loop {
                    assert!(
                        Instant::now() < finish_deadline,
                        "{tag}: parity replace timed out"
                    );
                    while exe.try_tick() {}
                    if !state.jobs.sync_parity.running() {
                        break;
                    }
                    if reactor.submit_and_drain().unwrap() {
                        reactor
                            .arm_doorbell(
                                channel.eventfd_raw(),
                                &mut *doorbell_buf as *mut u64 as *mut u8,
                            )
                            .unwrap();
                    }
                }
                while exe.try_tick() {}

                let (final_doc, final_seqno) = state.config.current();
                let parity_member = final_doc
                    .members_of(MemberRole::Parity)
                    .next()
                    .expect("parity-0 member");
                let completed = state
                    .peek
                    .array_status()
                    .last_job(OpKind::SyncParity)
                    .cloned()
                    .expect("completed parity sync job");

                match outcome {
                    Outcome::CommitOk => {
                        assert_eq!(completed.terminal, JobTerminalState::Succeeded, "{tag}");
                        assert!(
                            crate::disk::checkpoints::read_checkpoints(&rstate_file)
                                .unwrap()
                                .is_none_or(|c| c.entries.is_empty()),
                            "{tag}: rebuild checkpoint entry must be removed"
                        );
                        assert!(new_intent_path.exists(), "{tag}: active intent must remain");
                        if matches!(mode, Mode::SelfReplace) {
                            assert!(
                                old_intent_path.exists(),
                                "{tag}: self_replace shares intent"
                            );
                        } else {
                            assert!(
                                !old_intent_path.exists(),
                                "{tag}: stale old intent must be removed"
                            );
                        }
                        assert_eq!(state.config.disk_replica_count(), 1, "{tag}");
                        assert_eq!(state.config.host_replica_count(), 1, "{tag}");
                        assert!(state.config.contains_disk_replica(new_pu), "{tag}");
                        assert!(final_seqno > init_seqno, "{tag}");
                        assert_eq!(parity_member.part_uuid, new_pu, "{tag}");
                        assert_eq!(parity_member.state, MemberState::Ok, "{tag}");
                        assert_eq!(
                            parity_member.meta_part_uuid, sp_layout.meta_part_uuid,
                            "{tag}"
                        );
                    }
                    Outcome::CommitErr => {
                        assert!(
                            matches!(
                                &completed.terminal,
                                JobTerminalState::Failed { message }
                                    if message.contains("config commit failed")
                            ),
                            "{tag}: unexpected terminal {:?}",
                            completed.terminal
                        );
                        assert!(
                            rstate_file.exists(),
                            "{tag}: rebuild.state MUST remain on CommitErr (including self_replace!)"
                        );
                        assert!(
                            new_intent_path.exists(),
                            "{tag}: intent must remain on CommitErr"
                        );
                        assert!(old_intent_path.exists(), "{tag}: old intent must remain");
                        assert_eq!(
                            state.config.disk_replica_count(),
                            0,
                            "{tag}: failed commit must roll back added disk replica"
                        );
                        assert!(!state.config.contains_disk_replica(new_pu), "{tag}");
                        assert_eq!(state.config.host_replica_count(), 1, "{tag}");
                        assert_eq!(final_seqno, init_seqno, "{tag}");
                        assert_eq!(parity_member.part_uuid, old_pu, "{tag}");
                        assert_eq!(parity_member.state, MemberState::Failed, "{tag}");
                    }
                    Outcome::StepFailed => {
                        assert!(
                            matches!(completed.terminal, JobTerminalState::Failed { .. }),
                            "{tag}: expected Failed, got {:?}",
                            completed.terminal
                        );
                        assert!(
                            crate::disk::checkpoints::read_checkpoints(&rstate_file)
                                .unwrap()
                                .is_none_or(|c| c.entries.is_empty()),
                            "{tag}: rebuild checkpoint entry must be cleaned"
                        );
                        if matches!(mode, Mode::SelfReplace) {
                            assert!(
                                old_intent_path.exists(),
                                "{tag}: pre-existing self-replace intent must not be unlinked"
                            );
                        } else {
                            assert!(
                                !new_intent_path.exists(),
                                "{tag}: new intent must be cleaned"
                            );
                            assert!(
                                old_intent_path.exists(),
                                "{tag}: old intent stays untouched"
                            );
                        }
                        assert_eq!(state.config.disk_replica_count(), 0, "{tag}");
                        assert!(!state.config.contains_disk_replica(new_pu), "{tag}");
                        assert_eq!(state.config.host_replica_count(), 1, "{tag}");
                        assert_eq!(final_seqno, init_seqno, "{tag}");
                        assert_eq!(parity_member.part_uuid, old_pu, "{tag}");
                        assert_eq!(parity_member.state, MemberState::Failed, "{tag}");
                    }
                    Outcome::Cancelled => {
                        assert_eq!(completed.terminal, JobTerminalState::Cancelled, "{tag}");
                        assert!(
                            crate::disk::checkpoints::read_checkpoints(&rstate_file)
                                .unwrap()
                                .is_none_or(|c| c.entries.is_empty()),
                            "{tag}: rebuild checkpoint entry must be cleaned"
                        );
                        if matches!(mode, Mode::SelfReplace) {
                            assert!(
                                old_intent_path.exists(),
                                "{tag}: pre-existing self-replace intent must not be unlinked"
                            );
                        } else {
                            assert!(
                                !new_intent_path.exists(),
                                "{tag}: new intent must be cleaned"
                            );
                            assert!(
                                old_intent_path.exists(),
                                "{tag}: old intent stays untouched"
                            );
                        }
                        assert_eq!(state.config.disk_replica_count(), 0, "{tag}");
                        assert!(!state.config.contains_disk_replica(new_pu), "{tag}");
                        assert_eq!(state.config.host_replica_count(), 1, "{tag}");
                        assert_eq!(final_seqno, init_seqno, "{tag}");
                        assert_eq!(parity_member.part_uuid, old_pu, "{tag}");
                        assert_eq!(parity_member.state, MemberState::Failed, "{tag}");
                    }
                }

                // Keep `host_memfd` and `spare_memfd` alive until after reactor cleanup.
                reactor.cancel_and_drain();
                drop(host_memfd);
                drop(spare_memfd);
            }
        }
    }

    #[test]
    fn prepare_parity_intent_rolls_back_created_file_and_preserves_preexisting_on_failure() {
        let fx = create_gpt_fixture_sized("rep_intent_p7", "reppool", 4 << 20, 16 << 10);
        let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
        let resolved = state.resolve("parity-0").unwrap();
        let dummy_spare = fx._dir.path().join("dummy_sp.img");
        make_sparse(&dummy_spare, 4 << 20);
        let spare_uring = UringDev::open(&dummy_spare, reactor.clone()).unwrap();

        let make_job = |self_replace: bool| {
            ReplaceJob::new(
                Rc::clone(&state),
                ReplaceParams {
                    disk: "parity-0".into(),
                    resolved,
                    spare_path_buf: dummy_spare.clone(),
                    self_replace,
                    start_bytes: 0,
                    recompute_regions: Vec::new(),
                    expected_payload_uuid: None,
                    expected_meta_uuid: None,
                    target_intent_part_uuid: None,
                    resuming: false,
                },
            )
            .unwrap()
        };

        // 1. Fresh path + post-create format error (`region_size = 0` fails `IntentLog::create`
        //    strictly AFTER `ensure_external_intent_file` creates and sizes the file):
        //    zero leaked `intent_*.img` must remain on disk.
        let fresh_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let fresh_intent_path = pool_intent_path(
            &state.boot.intent_log_dir,
            &state.boot.array_guid.to_hex(),
            &fresh_pu.to_hex(),
        );
        assert!(!fresh_intent_path.exists());
        let bad_iparams = IntentParams::new(
            *state.boot.array_guid.as_bytes(),
            *fresh_pu.as_bytes(),
            0, // invalid region_size -> passes device_len_required, fails IntentLog::create
            4,
        );
        let err1 = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
            let job = make_job(false);
            let dev = spare_uring.clone();
            async move {
                job.prepare_parity_intent(&dev, &bad_iparams, fresh_pu, None)
                    .await
                    .map(|_| ())
            }
        });
        assert!(
            err1.is_err(),
            "format_parity_intent with invalid params must fail"
        );
        assert!(
            !fresh_intent_path.exists(),
            "post-create_new format failure must unlink newly created {}",
            fresh_intent_path.display()
        );

        // 2. Pre-existing intent file + open failure (held flock): MUST NOT be unlinked
        //    and its contents MUST remain intact.
        let existing_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let existing_intent_path = pool_intent_path(
            &state.boot.intent_log_dir,
            &state.boot.array_guid.to_hex(),
            &existing_pu.to_hex(),
        );
        let good_iparams = IntentParams::new(
            *state.boot.array_guid.as_bytes(),
            *existing_pu.as_bytes(),
            16 << 10,
            4,
        );
        format_host_intent_file(&existing_intent_path, &good_iparams).unwrap();
        let orig_bytes = std::fs::read(&existing_intent_path).unwrap();
        let held_lock = open_exclusive_backing::<ReadWrite>(&existing_intent_path).unwrap();
        let err2 = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
            let job = make_job(false);
            let dev = spare_uring.clone();
            async move {
                job.prepare_parity_intent(&dev, &good_iparams, existing_pu, None)
                    .await
                    .map(|_| ())
            }
        });
        assert!(
            err2.is_err(),
            "open_exclusive_backing on flocked pre-existing intent must fail"
        );
        drop(held_lock);
        assert!(
            existing_intent_path.exists(),
            "pre-existing intent file must not be unlinked on open failure"
        );
        assert_eq!(std::fs::read(&existing_intent_path).unwrap(), orig_bytes);

        // 3. Pre-existing intent file + format failure: MUST NOT be unlinked.
        let bad_existing_iparams = IntentParams::new(
            *state.boot.array_guid.as_bytes(),
            *existing_pu.as_bytes(),
            0,
            4,
        );
        let err3 = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
            let job = make_job(false);
            let dev = spare_uring.clone();
            async move {
                job.prepare_parity_intent(&dev, &bad_existing_iparams, existing_pu, None)
                    .await
                    .map(|_| ())
            }
        });
        assert!(err3.is_err(), "format failure must propagate");
        assert!(
            existing_intent_path.exists(),
            "pre-existing intent file must not be unlinked on format failure"
        );
        assert_eq!(std::fs::read(&existing_intent_path).unwrap(), orig_bytes);

        // 4. `prep_and_swap` failure after `prepare_parity_intent` (induced by placing a
        //    non-empty directory at `rebuild.state` so `persist_rebuild_state` fails):
        //    fresh spare cleans up its newly created `intent_*.img`, while pre-existing
        //    `old_intent_path` (self_replace) stays intact.
        state.core.fail_disk(DiskRef::Parity(0));
        let rstate_dir =
            checkpoints_path(&state.boot.intent_log_dir, &state.boot.array_guid.to_hex());
        std::fs::create_dir_all(&rstate_dir).unwrap();
        std::fs::write(rstate_dir.join("blocker"), b"x").unwrap();

        let pool_dir = state
            .boot
            .intent_log_dir
            .join(state.boot.array_guid.to_hex());
        let list_intents = || -> Vec<PathBuf> {
            let mut v: Vec<PathBuf> = std::fs::read_dir(&pool_dir)
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("intent_") && n.ends_with(".img"))
                })
                .collect();
            v.sort();
            v
        };
        let intents_before = list_intents();

        let fresh_spare = fx._dir.path().join("fresh_sp_p7.img");
        make_sparse(&fresh_spare, 4 << 20);
        let fresh_backing = open_exclusive_backing::<ReadWrite>(&fresh_spare).unwrap();
        let fresh_vt =
            VerifiedTarget::for_existing_member(fresh_spare.clone(), fresh_backing).unwrap();
        let fresh_job = ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "parity-0".into(),
                resolved,
                spare_path_buf: fresh_spare,
                self_replace: false,
                start_bytes: 0,
                recompute_regions: Vec::new(),
                expected_payload_uuid: None,
                expected_meta_uuid: None,
                target_intent_part_uuid: None,
                resuming: false,
            },
        )
        .unwrap();
        let swap_err = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, async move {
            fresh_job.prep_and_swap(fresh_vt).await.map(|_| ())
        });
        assert!(
            swap_err.is_err(),
            "prep_and_swap must fail when rebuild.state is a non-empty directory"
        );
        assert_eq!(
            list_intents(),
            intents_before,
            "failed prep_and_swap must not leak newly created intent_*.img"
        );

        reactor.cancel_and_drain();
    }

    #[test]
    fn replace_parity_reuses_same_spare_intent_partition_and_rejects_foreign_owner() {
        use crate::disk::gpt::{
            FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition,
            generate_gpt_uuid, guid_to_gpt_bytes, write_gpt_layout,
        };
        use crate::disk::member_format::intent_params_with_epoch;
        use ferraid_core::intent::IntentParams;
        use ferraid_core::meta::IntentPartUuid;

        let fx = create_gpt_fixture_sized("rep_same_intent", "reppool", 4 << 20, 16 << 10);
        let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
        let resolved = state.resolve("parity-0").unwrap();
        let array_guid = state.boot.array_guid;
        let spare_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let foreign_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let intent_uuid = IntentPartUuid::try_from(generate_guid().unwrap()).unwrap();

        let dev_len = 8u64 << 20;
        let lbs = 512u64;
        let spare_path = fx._dir.path().join("parity_with_intent.img");
        make_sparse(&spare_path, dev_len);
        let p_off = 1u64 << 20;
        let p_len = 4u64 << 20;
        let i_off = 5u64 << 20;
        let i_len = 1u64 << 20;
        {
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&spare_path)
                .unwrap();
            write_gpt_layout(
                &f,
                dev_len,
                lbs,
                generate_gpt_uuid().unwrap(),
                &[
                    GptPartition {
                        part_num: 1,
                        type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
                        part_uuid: guid_to_gpt_bytes(spare_pu.as_guid()),
                        first_lba: p_off / lbs,
                        last_lba: (p_off + p_len) / lbs - 1,
                        attributes: 0,
                        name: "ferraid-parity".into(),
                    },
                    GptPartition {
                        part_num: 3,
                        type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
                        part_uuid: guid_to_gpt_bytes(intent_uuid.as_guid()),
                        first_lba: i_off / lbs,
                        last_lba: (i_off + i_len) / lbs - 1,
                        attributes: 0,
                        name: "ferraid-intent".into(),
                    },
                ],
            )
            .unwrap();
            f.sync_all().unwrap();
        }
        let spare_uring = UringDev::open(&spare_path, reactor.clone()).unwrap();
        let make_resuming_job = || {
            ReplaceJob::new(
                Rc::clone(&state),
                ReplaceParams {
                    disk: "parity-0".into(),
                    resolved,
                    spare_path_buf: spare_path.clone(),
                    self_replace: false,
                    start_bytes: 0,
                    recompute_regions: Vec::new(),
                    expected_payload_uuid: Some(spare_pu),
                    expected_meta_uuid: None,
                    target_intent_part_uuid: Some(intent_uuid),
                    resuming: true,
                },
            )
            .unwrap()
        };

        // 1. Blank dedicated intent partition on the spare is reused as OnDisk with no host file created.
        let good_iparams =
            IntentParams::new(*array_guid.as_bytes(), *spare_pu.as_bytes(), 16 << 10, 4);
        let pool_dir = state
            .boot
            .intent_log_dir
            .join(state.boot.array_guid.to_hex());
        let expected_host_intent = pool_intent_path(
            &state.boot.intent_log_dir,
            &state.boot.array_guid.to_hex(),
            &spare_pu.to_hex(),
        );
        let (_log, got_uuid, loc, got_path, created, _guard) =
            drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
                let job = make_resuming_job();
                let dev = spare_uring.clone();
                let ip = good_iparams.clone();
                async move { job.prepare_parity_intent(&dev, &ip, spare_pu, None).await }
            })
            .unwrap();
        assert_eq!(got_uuid, Some(intent_uuid));
        assert_eq!(loc, IntentLocation::OnDisk);
        assert_eq!(got_path, None);
        assert!(!created);
        assert!(!expected_host_intent.exists());
        assert!(pool_dir.exists());

        // 2. Formatting that partition for a foreign parity owner fails loudly before claim.
        let slice = FileDev::open(&spare_path, true)
            .unwrap()
            .slice(i_off, i_len)
            .unwrap();
        let foreign_ip = intent_params_with_epoch(
            *array_guid.as_bytes(),
            *foreign_pu.as_bytes(),
            16 << 10,
            4,
            0,
        );
        smol::block_on(ferraid_core::intent::IntentLog::create(slice, foreign_ip)).unwrap();
        let foreign_err = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
            let job = make_resuming_job();
            let dev = spare_uring.clone();
            let ip = good_iparams.clone();
            async move {
                job.prepare_parity_intent(&dev, &ip, spare_pu, None)
                    .await
                    .map(|_| ())
            }
        })
        .unwrap_err();
        assert!(
            foreign_err.contains("is owned by parity member"),
            "unexpected foreign intent owner error: {foreign_err}"
        );

        // 3. A matching FERRAID_INTENT_TYPE_GUID partition on a *different* physical disk
        //    is rejected during replace — dedicated intent MUST reside on the spare itself.
        let cross_disk_uuid = IntentPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let other_disk = fx._dir.path().join("other_intent_disk.img");
        make_sparse(&other_disk, dev_len);
        {
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&other_disk)
                .unwrap();
            write_gpt_layout(
                &f,
                dev_len,
                lbs,
                generate_gpt_uuid().unwrap(),
                &[GptPartition {
                    part_num: 1,
                    type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
                    part_uuid: guid_to_gpt_bytes(cross_disk_uuid.as_guid()),
                    first_lba: (1 << 20) / lbs,
                    last_lba: (2 << 20) / lbs - 1,
                    attributes: 0,
                    name: "ferraid-intent-other".into(),
                }],
            )
            .unwrap();
            f.sync_all().unwrap();
        }
        let cross_disk_job = ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "parity-0".into(),
                resolved,
                spare_path_buf: spare_path.clone(),
                self_replace: false,
                start_bytes: 0,
                recompute_regions: Vec::new(),
                expected_payload_uuid: Some(spare_pu),
                expected_meta_uuid: None,
                target_intent_part_uuid: Some(cross_disk_uuid),
                resuming: true,
            },
        )
        .unwrap();
        let cross_err = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
            let dev = spare_uring;
            async move {
                cross_disk_job
                    .prepare_parity_intent(&dev, &good_iparams, spare_pu, None)
                    .await
                    .map(|_| ())
            }
        })
        .unwrap_err();
        assert!(
            cross_err.contains("same physical disk"),
            "expected same-physical-disk refusal for cross-disk intent, got: {cross_err}"
        );

        reactor.cancel_and_drain();
    }

    #[test]
    fn prep_and_swap_cleans_artifacts_on_fresh_cursor_error_and_preserves_on_resume() {
        let fx = create_gpt_fixture_sized("rep_cursor_err", "reppool", 4 << 20, 16 << 10);
        let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
        let resolved = state.resolve("parity-0").unwrap();
        let rstate_path =
            checkpoints_path(&state.boot.intent_log_dir, &state.boot.array_guid.to_hex());
        let pool_dir = state
            .boot
            .intent_log_dir
            .join(state.boot.array_guid.to_hex());
        let list_intents = || -> Vec<PathBuf> {
            let mut v: Vec<PathBuf> = std::fs::read_dir(&pool_dir)
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("intent_") && n.ends_with(".img"))
                })
                .collect();
            v.sort();
            v
        };
        let intents_before = list_intents();

        // Fail `parity-0` so `check_target_failed()` passes, and start an active
        // core-level rebuild on `data-0` so `replace_disk_at_cursor(Parity(0), ...)`
        // deterministically returns Err("another rebuild is in progress") AFTER
        // `prepare_spare_disk`, `prepare_parity_intent`, and `persist_rebuild_state` ran.
        state.core.fail_disk(DiskRef::Parity(0));
        state.core.fail_disk(DiskRef::Data(0));
        let d0_dummy_path = fx._dir.path().join("d0_blocking_rebuild.img");
        make_sparse(&d0_dummy_path, state.boot.vdevs[0].size_bytes);
        let d0_dummy_dev = MeteredUringDev::with_telemetry(
            UringDev::open(&d0_dummy_path, reactor.clone())
                .unwrap()
                .slice(0, state.boot.vdevs[0].size_bytes)
                .unwrap(),
            Arc::new(AtomicDiskTelemetry::new(state.boot.started_at)),
            IoClass::Data,
        );
        state
            .core
            .replace_data_disk(0, d0_dummy_dev)
            .expect("blocking core rebuild on data-0 must start");

        let spare_fresh = fx._dir.path().join("fresh_cursor_err.img");
        make_sparse(&spare_fresh, 4 << 20);
        let vt_fresh = VerifiedTarget::for_existing_member(
            spare_fresh.clone(),
            open_exclusive_backing::<ReadWrite>(&spare_fresh).unwrap(),
        )
        .unwrap();
        let fresh_job = ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "parity-0".into(),
                resolved,
                spare_path_buf: spare_fresh.clone(),
                self_replace: false,
                start_bytes: 0,
                recompute_regions: Vec::new(),
                expected_payload_uuid: None,
                expected_meta_uuid: None,
                target_intent_part_uuid: None,
                resuming: false,
            },
        )
        .unwrap();
        let err_fresh = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, async move {
            fresh_job.prep_and_swap(vt_fresh).await.map(|_| ())
        })
        .unwrap_err();
        assert!(
            err_fresh.contains("another rebuild or parity sync is in progress"),
            "unexpected non-resuming cursor error: {err_fresh}"
        );
        assert!(
            find_member_gpt_layout(&spare_fresh).unwrap().is_some(),
            "prepare_spare_disk must have run before replace_disk_at_cursor failed"
        );
        assert!(
            crate::disk::checkpoints::read_checkpoints(&rstate_path)
                .unwrap()
                .is_none_or(|c| c.entries.is_empty()),
            "non-resuming replace_disk_at_cursor error must clean rebuild checkpoint entry"
        );
        assert_eq!(
            list_intents(),
            intents_before,
            "non-resuming replace_disk_at_cursor error must clean newly created intent_*.img"
        );

        // Resuming path: pre-create a valid `rebuild.state` and host intent for a spare GPT
        // and verify `replace_disk_at_cursor` failure PRESERVES both artifacts.
        let spare_res = fx._dir.path().join("resume_cursor_err.img");
        make_sparse(&spare_res, 4 << 20);
        let (res_part_uuid, res_meta_uuid) = {
            let b = open_exclusive_backing::<ReadWrite>(&spare_res).unwrap();
            let has_c = state.config.current().0.config_placement.has_disk_config();
            let plan = plan_gpt_member(
                &spare_res,
                b.as_backing_ref(),
                MemberRole::Parity,
                has_c,
                false,
                "reppool",
            )
            .unwrap();
            let fmt = commit_gpt_member(&spare_res, &b, &plan).unwrap();
            (fmt.part_uuid, fmt.meta_part_uuid)
        };
        let res_intent_path = pool_intent_path(
            &state.boot.intent_log_dir,
            &state.boot.array_guid.to_hex(),
            &res_part_uuid.to_hex(),
        );
        let res_iparams = ferraid_core::intent::IntentParams::new(
            *state.boot.array_guid.as_bytes(),
            *res_part_uuid.as_bytes(),
            state.core.layout().region_size(),
            (state.core.parity_cover() + state.core.layout().region_size() - 1)
                / state.core.layout().region_size(),
        );
        format_host_intent_file(&res_intent_path, &res_iparams).unwrap();
        let st = TaskCheckpoints::single(
            PoolGuid::try_from(state.boot.array_guid).unwrap(),
            TaskCheckpoint {
                task_kind: TaskKind::ReplaceParity,
                clean_pause: false,
                phase: 0,
                old_part_uuid: PayloadPartUuid::try_from(resolved.1).unwrap(),
                new_part_uuid: res_part_uuid,
                new_meta_part_uuid: res_meta_uuid,
                new_intent_part_uuid: None,
                cursor_bytes: 0,
                parity_epoch: 0,
            },
        );
        write_checkpoints(&rstate_path, &st).unwrap();
        let vt_res = VerifiedTarget::for_existing_member(
            spare_res.clone(),
            open_exclusive_backing::<ReadWrite>(&spare_res).unwrap(),
        )
        .unwrap();
        let res_job = ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "parity-0".into(),
                resolved,
                spare_path_buf: spare_res.clone(),
                self_replace: false,
                start_bytes: 0,
                recompute_regions: Vec::new(),
                expected_payload_uuid: Some(res_part_uuid),
                expected_meta_uuid: res_meta_uuid,
                target_intent_part_uuid: None,
                resuming: true,
            },
        )
        .unwrap();
        let err_res = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, async move {
            res_job.prep_and_swap(vt_res).await.map(|_| ())
        })
        .unwrap_err();
        assert!(
            err_res.contains("another rebuild or parity sync is in progress"),
            "unexpected resuming cursor error: {err_res}"
        );
        assert!(
            find_member_gpt_layout(&spare_res).unwrap().is_some(),
            "resuming spare GPT must remain intact"
        );
        assert!(
            rstate_path.exists(),
            "resuming replace_disk_at_cursor error must preserve rebuild.state"
        );
        assert!(
            res_intent_path.exists(),
            "resuming replace_disk_at_cursor error must preserve existing intent_*.img"
        );

        reactor.cancel_and_drain();
    }

    #[test]
    fn replace_parity_with_larger_spare_updates_usable_bytes_and_preserves_data_size() {
        let fx = create_gpt_fixture_sized("rep_cap_upgrade", "reppool", 4 << 20, 16 << 10);
        let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
        let initial_cover = state.boot.parity_cover;
        assert_eq!(initial_cover, 1 << 20);

        let run_replace = |state: &Rc<CoordState>,
                           exe: &Rc<smol::LocalExecutor<'static>>,
                           reactor: &UringReactor,
                           channel: &Arc<DoorbellChannel<CoordMsg>>,
                           doorbell_buf: &mut Box<u64>,
                           disk: &str,
                           spare_path: PathBuf,
                           expected_payload_uuid: Option<PayloadPartUuid>,
                           expected_meta_uuid: Option<MetaPartUuid>,
                           resuming: bool| {
            let resolved = state.resolve(disk).unwrap();
            let role = resolved.2;
            let op_kind = match role {
                MemberRole::Data => OpKind::Rebuild,
                MemberRole::Parity => OpKind::SyncParity,
            };
            let backing = open_exclusive_backing::<ReadWrite>(&spare_path).unwrap();
            let target = VerifiedTarget::for_existing_member(spare_path.clone(), backing).unwrap();
            assert!(state.claim_replace_slot(role).is_ok());
            let job = ReplaceJob::new(
                Rc::clone(state),
                ReplaceParams {
                    disk: disk.into(),
                    resolved,
                    spare_path_buf: spare_path,
                    self_replace: false,
                    start_bytes: 0,
                    recompute_regions: Vec::new(),
                    expected_payload_uuid,
                    expected_meta_uuid,
                    target_intent_part_uuid: None,
                    resuming,
                },
            )
            .unwrap();
            let (acc_tx, acc_rx) = mpsc::channel();
            exe.spawn(async move {
                job.run(target, move |r| {
                    let _ = acc_tx.send(r);
                })
                .await;
            })
            .detach();
            let deadline = Instant::now() + Duration::from_secs(30);
            let mut accepted = false;
            loop {
                assert!(Instant::now() < deadline, "replace {disk} timed out");
                while exe.try_tick() {}
                if !accepted && let Ok(res) = acc_rx.try_recv() {
                    res.unwrap_or_else(|e| panic!("replace {disk} rejected: {e}"));
                    accepted = true;
                }
                if accepted && !state.replace_job_slot(role).running() {
                    break;
                }
                if reactor.submit_and_drain().unwrap() {
                    reactor
                        .arm_doorbell(
                            channel.eventfd_raw(),
                            &mut **doorbell_buf as *mut u64 as *mut u8,
                        )
                        .unwrap();
                }
            }
            while exe.try_tick() {}
            let completed = state
                .peek
                .array_status()
                .last_job(op_kind)
                .cloned()
                .expect("completed replace job");
            assert_eq!(completed.terminal, JobTerminalState::Succeeded);
        };

        // 1. Replace failed parity-0 (1 MiB usable) with an 8 MiB fresh spare (5 MiB usable).
        state.core.fail_disk(DiskRef::Parity(0));
        let bigger_parity = fx._dir.path().join("p0_bigger.img");
        make_sparse(&bigger_parity, 8 << 20);
        run_replace(
            &state,
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "parity-0",
            bigger_parity.clone(),
            None,
            None,
            false,
        );

        let sp_layout = find_member_gpt_layout(&bigger_parity)
            .unwrap()
            .expect("bigger parity GPT layout");
        assert_eq!(sp_layout.payload_len, 5 << 20);
        let (doc_after_p, _) = state.config.current();
        doc_after_p
            .validate()
            .expect("upgraded parity meta must validate");
        let p0_meta = doc_after_p
            .members_of(MemberRole::Parity)
            .next()
            .expect("parity-0");
        assert_eq!(p0_meta.part_uuid, sp_layout.payload_part_uuid);
        assert_eq!(p0_meta.usable_bytes, 5 << 20);
        assert!(p0_meta.usable_bytes > initial_cover);

        // 2. Replacing failed parity-0 with a reused GPT carrying a 512-ragged
        //    payload `(6 MiB + 512 B)` on a 4096-aligned pool commits `6 MiB`
        //    (aligned down to `io_align`, never invalidating `ArrayMeta::validate`).
        {
            use crate::disk::gpt::{
                FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, GptPartition,
                generate_gpt_uuid, guid_to_gpt_bytes, write_gpt_layout,
            };

            state.core.fail_disk(DiskRef::Parity(0));
            let ragged_parity = fx._dir.path().join("p0_ragged.img");
            let dev_len = 10u64 << 20;
            let lbs = 512u64;
            make_sparse(&ragged_parity, dev_len);
            let ragged_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
            let ragged_mu = MetaPartUuid::try_from(generate_guid().unwrap()).unwrap();
            let p_off = 1u64 << 20;
            let p_len = (6u64 << 20) + 512;
            let m_off = 8u64 << 20;
            let m_len = 1u64 << 20;
            {
                let f = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&ragged_parity)
                    .unwrap();
                write_gpt_layout(
                    &f,
                    dev_len,
                    lbs,
                    generate_gpt_uuid().unwrap(),
                    &[
                        GptPartition {
                            part_num: 1,
                            type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
                            part_uuid: guid_to_gpt_bytes(ragged_pu.as_guid()),
                            first_lba: p_off / lbs,
                            last_lba: (p_off + p_len) / lbs - 1,
                            attributes: 0,
                            name: "ferraid-parity".into(),
                        },
                        GptPartition {
                            part_num: 2,
                            type_guid: FERRAID_META_TYPE_GUID_BYTES,
                            part_uuid: guid_to_gpt_bytes(ragged_mu.as_guid()),
                            first_lba: m_off / lbs,
                            last_lba: (m_off + m_len) / lbs - 1,
                            attributes: 0,
                            name: "ferraid-meta".into(),
                        },
                    ],
                )
                .unwrap();
                f.sync_all().unwrap();
            }
            run_replace(
                &state,
                &exe,
                &reactor,
                &channel,
                &mut doorbell_buf,
                "parity-0",
                ragged_parity.clone(),
                Some(ragged_pu),
                Some(ragged_mu),
                true,
            );
            let (doc_ragged, _) = state.config.current();
            doc_ragged
                .validate()
                .expect("aligned ragged parity meta must validate");
            let p0_ragged = doc_ragged
                .members_of(MemberRole::Parity)
                .next()
                .expect("parity-0");
            assert_eq!(p0_ragged.part_uuid, ragged_pu);
            assert_eq!(p0_ragged.usable_bytes, 6 << 20);
        }

        // 3. Replacing failed data-0 (1 MiB usable) with an 8 MiB spare MUST
        //    keep `data-0.usable_bytes == 1 MiB` (live vdev size invariant).
        state.core.fail_disk(DiskRef::Data(0));
        let bigger_data = fx._dir.path().join("d0_bigger.img");
        make_sparse(&bigger_data, 8 << 20);
        run_replace(
            &state,
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "data-0",
            bigger_data,
            None,
            None,
            false,
        );
        let (doc_after_d, _) = state.config.current();
        doc_after_d
            .validate()
            .expect("data replace meta must validate");
        let d0_meta = doc_after_d
            .members_of(MemberRole::Data)
            .next()
            .expect("data-0");
        assert_eq!(d0_meta.usable_bytes, initial_cover);

        reactor.cancel_and_drain();
    }

    #[test]
    fn replace_job_failed_spare_flush_holds_flushed_cursor_across_pause_resume_and_shutdown() {
        use crate::disk::checkpoints::read_checkpoints;
        use std::os::fd::FromRawFd;

        let fx = create_gpt_fixture_sized("rep_flush_hold", "reppool", 4 << 20, 16 << 10);
        let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);

        state.core.fail_disk(DiskRef::Data(0));
        let (doc, _) = state.config.current();
        let old_d0 = doc.members_of(MemberRole::Data).next().unwrap().clone();
        let spare_path = fx._dir.path().join("d0_spare_flush_test.img");
        let spare_len = state.boot.vdevs[0].size_bytes;
        make_sparse(&spare_path, spare_len);
        let good_dev = UringDev::from_exclusive(
            open_exclusive_backing::<ReadWrite>(&spare_path).unwrap(),
            reactor.clone(),
        );

        // Open a regular file through `open_exclusive_backing`, then atomically
        // `dup2` an eventfd onto its fd so `io_uring` `fdatasync` fails with
        // EINVAL while `File::drop` still owns and closes the fd cleanly.
        let bad_path = fx._dir.path().join("bad_flush_backing.img");
        make_sparse(&bad_path, 4096);
        let bad_backing = open_exclusive_backing::<ReadWrite>(&bad_path).unwrap();
        let bad_raw_fd = bad_backing.as_file().as_raw_fd();
        let bad_dev = UringDev::from_exclusive(bad_backing, reactor.clone());
        let raw_efd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
        assert!(raw_efd >= 0, "eventfd creation failed");
        let _efd_owner = unsafe { OwnedFd::from_raw_fd(raw_efd) };
        assert_eq!(
            unsafe { libc::dup3(raw_efd, bad_raw_fd, libc::O_CLOEXEC) },
            bad_raw_fd,
            "dup3 onto bad_dev fd failed"
        );

        let new_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let job = Rc::new(
            ReplaceJob::new(
                Rc::clone(&state),
                ReplaceParams {
                    disk: "data-0".into(),
                    resolved: (
                        DiskRef::Data(0),
                        old_d0.part_uuid.as_guid(),
                        MemberRole::Data,
                    ),
                    spare_path_buf: spare_path,
                    self_replace: false,
                    start_bytes: 0,
                    recompute_regions: Vec::new(),
                    expected_payload_uuid: None,
                    expected_meta_uuid: None,
                    target_intent_part_uuid: None,
                    resuming: false,
                },
            )
            .unwrap(),
        );
        let member_dev = job.metered_payload(&good_dev, 0, spare_len).unwrap();
        state
            .core
            .replace_data_disk_at_cursor(0, member_dev, 0)
            .unwrap();

        let mk_prepared = |dev: UringDev| PreparedSpare {
            dev,
            fanout_meta: None,
            new_intent_part_uuid: None,
            intent_location: IntentLocation::External,
            new_intent_path: None,
            intent_created: false,
            new_part_uuid: new_pu,
            new_meta_part_uuid: None,
            new_payload_len: spare_len,
        };

        let mut pump_until = |cond: &dyn Fn() -> bool| {
            let deadline = Instant::now() + Duration::from_secs(10);
            while !cond() {
                assert!(Instant::now() < deadline, "timed out pumping coordinator");
                while exe.try_tick() {}
                if cond() {
                    break;
                }
                if reactor.submit_and_drain().unwrap() {
                    reactor
                        .arm_doorbell(
                            channel.eventfd_raw(),
                            &mut *doorbell_buf as *mut u64 as *mut u8,
                        )
                        .unwrap();
                }
            }
        };

        let read_entry = || {
            read_checkpoints(&job.checkpoints_file)
                .unwrap()
                .expect("checkpoints.state present")
                .entries
                .into_iter()
                .find(|e| e.old_part_uuid == old_d0.part_uuid)
                .expect("data-0 checkpoint entry")
        };

        // 1. Seed initial durable checkpoint at 0; failed periodic flush must hold 0.
        let t_init = {
            let job_c = Rc::clone(&job);
            let good_p = mk_prepared(good_dev.clone());
            let bad_p = mk_prepared(bad_dev.clone());
            exe.spawn(async move {
                assert!(job_c.write_checkpoint(&good_p, 0, false).await);
                assert!(!job_c.flush_and_checkpoint(&bad_p, 256 << 10).await);
            })
        };
        pump_until(&|| t_init.is_finished());
        assert_eq!(job.flushed_cursor.get(), 0);
        assert_eq!(read_entry().cursor_bytes, 0);

        // 2. Drive `drive_rebuild` with failing spare flush gated via `TestRebuildGate`:
        //    request Pause while step 1 is in-flight so `after_step` executes
        //    `CheckpointAction::Pause` deterministically, then trigger shutdown.
        assert!(state.jobs.try_begin(&state.jobs.rebuild).is_some());
        state.jobs.rebuild.set_test_step_gate(Some((
            TestRebuildGate::new_with_steps(1),
            channel.doorbell(),
        )));
        let outcome_slot: Rc<RefCell<Option<StepJobOutcome<ReplaceReport>>>> =
            Rc::new(RefCell::new(None));
        let drive_bad = {
            let job_c = Rc::clone(&job);
            let bad_p = mk_prepared(bad_dev.clone());
            let out_c = Rc::clone(&outcome_slot);
            exe.spawn(async move {
                *out_c.borrow_mut() = Some(job_c.drive_rebuild(&bad_p).await);
            })
        };

        while exe.try_tick() {}
        let ver_before_pause = state.peek.snapshot().snapshot_version;
        assert!(state.jobs.rebuild.request_pause());
        pump_until(&|| state.peek.snapshot().snapshot_version > ver_before_pause);
        assert!(!drive_bad.is_finished());
        assert_eq!(
            job.flushed_cursor.get(),
            0,
            "failed spare flush on pause must hold flushed_cursor"
        );
        let e_pause = read_entry();
        assert_eq!(e_pause.cursor_bytes, 0);
        assert!(!e_pause.clean_pause);

        state.shutdown_flag.set(true);
        state.jobs.wake_all_for_shutdown();
        pump_until(&|| drive_bad.is_finished());
        let interrupted_cursor = match outcome_slot.borrow_mut().take().unwrap() {
            StepJobOutcome::Interrupted(Some(r)) => r.cursor(),
            other => panic!("expected Interrupted(Some(_)), got {other:?}"),
        };
        assert!(interrupted_cursor >= (256 << 10));

        // Shutdown checkpoint with failing spare flush STILL holds `flushed_cursor == 0`.
        let t_sd = {
            let job_c = Rc::clone(&job);
            let bad_p = mk_prepared(bad_dev);
            exe.spawn(async move {
                let (ok, ckpt_cur, clean) = job_c
                    .flush_and_checkpoint_pause(&bad_p, interrupted_cursor)
                    .await;
                assert!(!ok);
                assert_eq!(ckpt_cur, 0);
                assert!(!clean);
            })
        };
        pump_until(&|| t_sd.is_finished());
        let e_sd = read_entry();
        assert_eq!(e_sd.cursor_bytes, 0);
        assert!(!e_sd.clean_pause);

        // 3. Healthy spare clean-pause sets `clean_pause = true` and advances
        //    `flushed_cursor`; resuming (`take_resumed_from_pause`) writes
        //    `flushed_cursor.get()` (not live `last_cursor`) with `clean_pause = false`.
        state.shutdown_flag.set(false);
        assert!(state.jobs.rebuild.request_resume());
        state.jobs.rebuild.set_test_step_gate(Some((
            TestRebuildGate::new_with_steps(1),
            channel.doorbell(),
        )));
        let drive_good = {
            let job_c = Rc::clone(&job);
            let good_p = mk_prepared(good_dev);
            let out_c = Rc::clone(&outcome_slot);
            exe.spawn(async move {
                *out_c.borrow_mut() = Some(job_c.drive_rebuild(&good_p).await);
            })
        };
        while exe.try_tick() {}
        assert!(state.jobs.rebuild.request_pause());
        pump_until(&|| read_entry().clean_pause);
        let paused_cursor = state.core.data_rebuild_report().unwrap().progress.cursor;
        assert!(paused_cursor > interrupted_cursor);
        assert_eq!(job.flushed_cursor.get(), paused_cursor);
        assert_eq!(read_entry().cursor_bytes, paused_cursor);

        // Pin `flushed_cursor` to a strictly smaller sentinel and gate to 1 step
        // before resuming: proves `take_resumed_from_pause()` writes `flushed_cursor`.
        let sentinel_flushed = 64u64 << 10;
        assert!(sentinel_flushed < paused_cursor);
        job.flushed_cursor.set(sentinel_flushed);
        state.jobs.rebuild.set_test_step_gate(Some((
            TestRebuildGate::new_with_steps(1),
            channel.doorbell(),
        )));
        assert!(state.jobs.rebuild.request_resume());
        pump_until(&|| !read_entry().clean_pause);
        assert_eq!(read_entry().cursor_bytes, sentinel_flushed);

        state.shutdown_flag.set(true);
        state.jobs.wake_all_for_shutdown();
        pump_until(&|| drive_good.is_finished());

        state.jobs.rebuild.abort();
        reactor.cancel_and_drain();
    }

    #[test]
    fn job_lifecycle_events_emit_guid_for_single_target_and_none_for_multi_target() {
        use ferraid_core::array::{ClearReport, ScrubReport};
        use ferraid_proto::rpc::JobAction;
        use ferraid_proto::status::EventKind;

        let fx = create_gpt_fixture_sized("rep_events", "reppool", 4 << 20, 16 << 10);
        let (state, _exe, reactor, _channel, _doorbell_buf) = make_state(&fx);

        let g1 = Guid([0xA1; 16]);
        let g2 = Guid([0xB2; 16]);
        let g_new = Guid([0xC3; 16]);
        let prog = |kind| Progress {
            kind,
            unit: OpUnit::Bytes,
            cursor: 0,
            total: 4096,
            done: true,
        };
        let clear_rep = ClearReport {
            progress: prog(OpKind::Clear),
            active_disks: 0,
            promoted_disks: 1,
            failed_disks: 0,
        };
        let sync_rep = ParitySyncReport {
            progress: prog(OpKind::SyncParity),
            read_errors: 0,
            active_disks: 0,
            promoted_disks: 1,
            failed_disks: 0,
            active_slot_mask: 0,
        };
        let rebuild_rep = DataRebuildReport {
            target: DiskRef::Data(0),
            progress: prog(OpKind::Rebuild),
            read_errors: 0,
        };
        let scrub_rep = ScrubReport {
            progress: prog(OpKind::Scrub),
            clean_bytes: 4096,
            repaired_bytes: 0,
            repaired_parity: 0,
            aborted: false,
            repairs: Default::default(),
        };

        let mut cursor = state.peek.events(None, None).1;
        let mut check_lifecycle =
            |op: OpKind,
             job: &crate::coordinator::jobs::BackgroundJob,
             target: Option<JobTarget>,
             initial: LiveJobSnapshot,
             outcome: JobOutcome,
             expected_disk: Option<&str>,
             expected_start_guid: Option<Guid>,
             expected_finish_guid: Option<Guid>| {
                assert!(state.jobs.try_begin(job).is_some());
                state.publish_job_started(job, target, initial);
                state
                    .jobs
                    .apply_control(op, JobAction::Pause, &state.peek)
                    .unwrap();
                state
                    .jobs
                    .apply_control(op, JobAction::Resume, &state.peek)
                    .unwrap();
                let done = job.complete(outcome, JobTerminalState::Succeeded);
                state.finish_job(job, done);

                let (ev, latest, _) = state.peek.events(Some(cursor), None);
                cursor = latest;
                let kinds: Vec<_> = ev.into_iter().map(|e| e.kind).collect();
                let disk = expected_disk.map(str::to_string);
                assert_eq!(
                    kinds,
                    vec![
                        EventKind::JobStarted {
                            op,
                            disk: disk.clone(),
                            guid: expected_start_guid,
                        },
                        EventKind::JobPaused {
                            op,
                            disk: disk.clone(),
                            guid: expected_start_guid,
                        },
                        EventKind::JobResumed {
                            op,
                            disk: disk.clone(),
                            guid: expected_start_guid,
                        },
                        EventKind::JobFinished {
                            op,
                            disk,
                            guid: expected_finish_guid,
                            error: None,
                            aborted: false,
                        },
                    ]
                );
            };

        // Single-target & multi-target Clear (including 1-disk Clear JobFinished guid).
        check_lifecycle(
            OpKind::Clear,
            &state.jobs.clear,
            Some(JobTarget {
                disk: "data-2".into(),
                guid: Some(g1),
            }),
            LiveJobSnapshot::Clear(clear_rep),
            JobOutcome::Clear {
                disks: "data-2".into(),
                report: clear_rep,
            },
            Some("data-2"),
            Some(g1),
            Some(g1),
        );
        check_lifecycle(
            OpKind::Clear,
            &state.jobs.clear,
            Some(JobTarget {
                disk: "data-2,data-3".into(),
                guid: None,
            }),
            LiveJobSnapshot::Clear(clear_rep),
            JobOutcome::Clear {
                disks: "data-2,data-3".into(),
                report: clear_rep,
            },
            Some("data-2,data-3"),
            None,
            None,
        );

        // Single-target & multi-target SyncParity (newly added).
        for (disk, guid) in [("parity-1", Some(g2)), ("parity-1,parity-2", None)] {
            check_lifecycle(
                OpKind::SyncParity,
                &state.jobs.sync_parity,
                Some(JobTarget {
                    disk: disk.into(),
                    guid,
                }),
                LiveJobSnapshot::SyncParity(sync_rep),
                JobOutcome::SyncParity {
                    disks: disk.into(),
                    guid: None,
                    dev_path: None,
                    report: sync_rep,
                },
                Some(disk),
                guid,
                guid,
            );
        }

        // Parity replacement emits `new_part_guid` override on Succeeded.
        check_lifecycle(
            OpKind::SyncParity,
            &state.jobs.sync_parity,
            Some(JobTarget {
                disk: "parity-0".into(),
                guid: Some(g1),
            }),
            LiveJobSnapshot::SyncParity(sync_rep),
            JobOutcome::SyncParity {
                disks: "parity-0".into(),
                guid: Some(g_new),
                dev_path: Some("/dev/spare-p".into()),
                report: sync_rep,
            },
            Some("parity-0"),
            Some(g1),
            Some(g_new),
        );

        // Rebuild preserves `new_part_guid` override on Succeeded.
        check_lifecycle(
            OpKind::Rebuild,
            &state.jobs.rebuild,
            Some(JobTarget {
                disk: "data-0".into(),
                guid: Some(g1),
            }),
            LiveJobSnapshot::Rebuild(rebuild_rep),
            JobOutcome::Rebuild {
                disk: "data-0".into(),
                guid: Some(g_new),
                dev_path: "/dev/spare".into(),
                report: rebuild_rep,
            },
            Some("data-0"),
            Some(g1),
            Some(g_new),
        );

        // Diskless Scrub emits `disk: None, guid: None`.
        check_lifecycle(
            OpKind::Scrub,
            &state.jobs.scrub,
            None,
            LiveJobSnapshot::Scrub(scrub_rep.clone()),
            JobOutcome::Scrub { report: scrub_rep },
            None,
            None,
            None,
        );

        reactor.cancel_and_drain();
    }

    #[test]
    fn sync_parity_cancel_allowed_for_replacement_and_rejected_for_newly_added() {
        use ferraid_proto::rpc::{JobAction, RpcErrorCode};

        let fx = create_gpt_fixture_sized("rep_cancel_sync", "reppool", 4 << 20, 16 << 10);
        let (state, _exe, reactor, _channel, _doorbell_buf) = make_state(&fx);
        let sync_rep = ParitySyncReport {
            progress: Progress {
                kind: OpKind::SyncParity,
                unit: OpUnit::Bytes,
                cursor: 0,
                total: 4096,
                done: false,
            },
            read_errors: 0,
            active_disks: 1,
            promoted_disks: 0,
            failed_disks: 0,
            active_slot_mask: 1,
        };

        // 1. Parity replacement claims `jobs.sync_parity` with `cancellable = true`.
        assert!(state.claim_replace_slot(MemberRole::Parity).is_ok());
        state.publish_job_started(
            &state.jobs.sync_parity,
            Some(JobTarget {
                disk: "parity-0".into(),
                guid: Some(Guid([0x11; 16])),
            }),
            LiveJobSnapshot::SyncParity(sync_rep),
        );
        let active = state
            .jobs
            .sync_parity
            .op_progress(state.boot.region_size)
            .expect("active parity replace progress");
        assert!(active.cancellable);
        // Mutual exclusion blocks concurrent data rebuild while parity replace runs.
        assert!(state.claim_replace_slot(MemberRole::Data).is_err());
        // Cancel succeeds on parity replacement.
        assert!(
            state
                .jobs
                .apply_control(OpKind::SyncParity, JobAction::Cancel, &state.peek)
                .is_ok()
        );
        assert!(state.jobs.sync_parity.is_cancelled());
        let done = state.jobs.sync_parity.complete(
            JobOutcome::SyncParity {
                disks: "parity-0".into(),
                guid: Some(Guid([0x11; 16])),
                dev_path: Some("/dev/spare".into()),
                report: sync_rep,
            },
            JobTerminalState::Cancelled,
        );
        state.finish_job(&state.jobs.sync_parity, done);

        // 2. Subsequent newly-added parity sync resets `cancellable = false` and
        //    rejects `Cancel` with `InvalidRequest`.
        assert!(state.jobs.try_begin(&state.jobs.sync_parity).is_some());
        state.publish_job_started(
            &state.jobs.sync_parity,
            Some(JobTarget {
                disk: "parity-1".into(),
                guid: Some(Guid([0x22; 16])),
            }),
            LiveJobSnapshot::SyncParity(sync_rep),
        );
        let active_added = state
            .jobs
            .sync_parity
            .op_progress(state.boot.region_size)
            .expect("active added sync progress");
        assert!(!active_added.cancellable);
        let err = state
            .jobs
            .apply_control(OpKind::SyncParity, JobAction::Cancel, &state.peek)
            .unwrap_err();
        assert!(
            matches!(
                err,
                crate::coordinator::mailbox::CoordRpcError::Error {
                    code: RpcErrorCode::InvalidRequest,
                    ref message,
                } if message.contains("newly added parity")
            ),
            "expected InvalidRequest explaining newly added parity sync, got {err:?}"
        );
        state.jobs.sync_parity.abort();
        reactor.cancel_and_drain();
    }

    #[test]
    fn replace_drive_rebuild_retries_failed_periodic_and_pause_checkpoints_and_preserves_resume_clear()
     {
        use crate::coordinator::jobs::TestRebuildGate;
        use crate::disk::checkpoints::read_checkpoints;
        use std::sync::atomic::{AtomicBool, Ordering};

        let fx = create_gpt_fixture_sized("rep_cad_err", "reppool", 8 << 20, 64 << 10);
        let mut opts = StartOptions::for_pool("reppool");
        opts.host_config_dir = Some(fx.pools_dir.clone());
        opts.scan = crate::disk::probe::ScanConfig::only_dir(fx._dir.path());
        opts.rebuild_checkpoint_bytes = Some(64 << 10);
        let gate1 = TestRebuildGate::new_with_steps(1);
        opts.test_rebuild_gate = Some(gate1.clone());

        let mut doorbell_buf = Box::new(0u64);
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let boot = crate::coordinator::boot::assemble_core(
            &opts,
            &reactor,
            &exe,
            &channel,
            &mut doorbell_buf,
        )
        .unwrap();
        let n_parity = boot.info.meta.members_of(MemberRole::Parity).count();
        let region_size = boot.core.layout().region_size();
        let boot_host_path = boot.config.host_path();
        let placeholder_metadata = crate::coordinator::config::compute_metadata_status(
            boot.info.meta.config_placement,
            boot.config.disk_replica_count(),
            boot_host_path.as_deref(),
            &boot.boot_ctx.intent_log_dir,
        );
        let peek = crate::coordinator::peek::PeekHandle::new(
            crate::coordinator::peek::CoreSnapshot::placeholder(
                boot.boot_ctx.boot_id,
                boot.boot_ctx.started_at,
                &boot.info.meta,
                boot.info.seqno,
                boot.core.stats(),
                region_size,
                boot.boot_ctx.parity_cover,
                placeholder_metadata,
                boot.boot_ctx.read_only,
            ),
        );
        let transitions = crate::coordinator::peek::TransitionTracker::new(
            ferraid_proto::status::ArrayState::Healthy,
            boot.core.failed_disk_count(),
            n_parity,
        );
        let jobs = crate::coordinator::jobs::JobRegistry::new(boot.boot_ctx.boot_id, region_size);
        jobs.rebuild
            .set_test_step_gate(Some((gate1.clone(), channel.doorbell())));
        jobs.recovery.abort();
        let state = Rc::new(CoordState {
            core: boot.core,
            exe: Rc::clone(&exe),
            reactor: reactor.clone(),
            doorbell: channel.doorbell(),
            inflight: Rc::new(Cell::new(0usize)),
            config: boot.config,
            members: RefCell::new(boot.members),
            jobs,
            transitions,
            boot: boot.boot_ctx,
            peek,
            dev_telemetry: boot.dev_telemetry,
            shutdown_flag: Rc::new(Cell::new(false)),
            attached_vdevs: RefCell::new(Vec::new()),
            user_recovery_unavailable: Cell::new(false),
            ublk_json_path: RefCell::new(None),
            late_attach_tx: Arc::new(DoorbellChannel::new_nonblock().unwrap()),
            telemetry_sampler: RefCell::new(ferraid_proto::telemetry::TelemetrySampler::new()),
            rebuild_target: RefCell::new(None),
            pending_clear_data: RefCell::new(Vec::new()),
            pending_sync_parity: RefCell::new(Vec::new()),
            last_sweep: RefCell::new(None),
        });

        state.core.fail_disk(DiskRef::Data(0));
        let (doc, _) = state.config.current();
        let old_d0 = doc.members_of(MemberRole::Data).next().unwrap().clone();
        let spare_path = fx._dir.path().join("d0_cadence_spare.img");
        let spare_len = state.boot.vdevs[0].size_bytes;
        make_sparse(&spare_path, spare_len);
        let spare_dev = UringDev::from_exclusive(
            open_exclusive_backing::<ReadWrite>(&spare_path).unwrap(),
            reactor.clone(),
        );

        assert!(state.claim_replace_slot(MemberRole::Data).is_ok());
        let new_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let job = Rc::new(
            ReplaceJob::new(
                Rc::clone(&state),
                ReplaceParams {
                    disk: "data-0".into(),
                    resolved: (
                        DiskRef::Data(0),
                        old_d0.part_uuid.as_guid(),
                        MemberRole::Data,
                    ),
                    spare_path_buf: spare_path,
                    self_replace: false,
                    start_bytes: 0,
                    recompute_regions: Vec::new(),
                    expected_payload_uuid: None,
                    expected_meta_uuid: None,
                    target_intent_part_uuid: None,
                    resuming: false,
                },
            )
            .unwrap(),
        );
        let member_dev = job.metered_payload(&spare_dev, 0, spare_len).unwrap();
        state
            .core
            .replace_data_disk_at_cursor(0, member_dev, 0)
            .unwrap();
        let prepared = PreparedSpare {
            dev: spare_dev,
            fanout_meta: None,
            new_intent_part_uuid: None,
            intent_location: IntentLocation::External,
            new_intent_path: None,
            intent_created: false,
            new_part_uuid: new_pu,
            new_meta_part_uuid: None,
            new_payload_len: spare_len,
        };

        // Obstruct `checkpoints.state` with a non-empty directory so `write_checkpoint`
        // fails while `core.flush_all()` and `prepared.dev.flush()` both succeed (`clean = true`,
        // `ok = false`).
        let cp_file = job.checkpoints_file.clone();
        let _ = std::fs::remove_file(&cp_file);
        std::fs::create_dir_all(cp_file.join("blocker")).unwrap();

        let job_task = {
            let job_c = Rc::clone(&job);
            exe.spawn(async move { job_c.drive_rebuild(&prepared).await })
        };

        let mut pump_until = |label: &str, cond: &dyn Fn() -> bool| {
            let timeout = Duration::from_secs(10);
            let deadline = Instant::now() + timeout;
            let done = Arc::new(AtomicBool::new(false));
            let done_bg = Arc::clone(&done);
            let db = channel.doorbell();
            let _wd = smol::spawn(async move {
                smol::Timer::after(timeout).await;
                while !done_bg.load(Ordering::Relaxed) {
                    db.ring();
                    smol::Timer::after(Duration::from_millis(100)).await;
                }
            });
            struct Guard(Arc<AtomicBool>);
            impl Drop for Guard {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::Relaxed);
                }
            }
            let _g = Guard(done);
            while !cond() {
                assert!(Instant::now() < deadline, "timed out waiting for {label}");
                while exe.try_tick() {}
                if cond() {
                    break;
                }
                if reactor.submit_and_drain().unwrap() {
                    reactor
                        .arm_doorbell(
                            channel.eventfd_raw(),
                            &mut *doorbell_buf as *mut u64 as *mut u8,
                        )
                        .unwrap();
                }
            }
        };

        // 1. Step 1: Periodic checkpoint write fails -> `cadence.mark_attempt_failed()`.
        let ver0 = state.peek.snapshot().snapshot_version;
        pump_until("replace periodic checkpoint failure", &|| {
            state.peek.snapshot().snapshot_version > ver0
        });
        assert!(job.flushed_cursor.get() > 0);

        // 2. Step 2: Pause checkpoint write fails with `clean = true, ok = false` ->
        //    hits `if clean { cadence.mark_paused(); } cadence.mark_attempt_failed();`.
        let gate2 = TestRebuildGate::new_held();
        state
            .jobs
            .rebuild
            .set_test_step_gate(Some((gate2.clone(), channel.doorbell())));
        let ver1 = state.peek.snapshot().snapshot_version;
        gate1.release();
        while exe.try_tick() {}
        assert!(state.jobs.rebuild.request_pause());
        pump_until("replace pause checkpoint failure", &|| {
            state.peek.snapshot().snapshot_version > ver1
        });

        // 3. Remove the obstructing directory and resume: `cadence.mark_paused()` ensures
        //    `take_resumed_from_pause()` writes `clean_pause = false` before step 3!
        std::fs::remove_dir_all(&cp_file).unwrap();
        let gate3 = TestRebuildGate::new_with_steps(1);
        state
            .jobs
            .rebuild
            .set_test_step_gate(Some((gate3.clone(), channel.doorbell())));
        let ver2 = state.peek.snapshot().snapshot_version;
        assert!(state.jobs.rebuild.request_resume());
        pump_until(
            "replace resume clears clean_pause after mark_paused",
            &|| {
                state.peek.snapshot().snapshot_version > ver2
                    && read_checkpoints(&cp_file)
                        .ok()
                        .flatten()
                        .and_then(|c| {
                            c.entries
                                .into_iter()
                                .find(|e| e.old_part_uuid == old_d0.part_uuid)
                        })
                        .is_some_and(|e| !e.clean_pause)
            },
        );

        // Release gate and let rebuild complete cleanly.
        state.jobs.rebuild.set_test_step_gate(None);
        gate3.release();
        pump_until("replace drive_rebuild completes", &|| {
            job_task.is_finished()
        });
        state.jobs.rebuild.abort();
        reactor.cancel_and_drain();
    }
}
