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
    ArrayError, DataRebuildReport, IntentLocation, OpKind, OpUnit, ParitySyncReport, Progress,
};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::checkpoints::{TaskCheckpoint, TaskKind};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::config_page::{SlotInspectStatus, inspect_config_device};
use ferraid_core::intent::{IntentLog, IntentParams};
use ferraid_core::layout::align_down;
use ferraid_core::meta::{
    ConfigPlacement, Guid, IntentPartUuid, IntentPlacement, MemberMeta, MemberRole, MemberRoleSpec,
    MemberState, MetaPartUuid, PayloadPartUuid,
};
use ferraid_proto::status::{JobHandle, JobOutcome, JobTerminalState, LiveJobSnapshot};
use ferraid_proto::telemetry::IoClass;

use super::boot::{IntentOpenMode, open_or_format_intent_dev};
use super::faults::check_member_failed_health;
use super::jobs::{
    BackgroundJob, CheckpointFlushResult, CheckpointedStepper, JobTarget, StepJobOutcome,
    resolve_extra_replica,
};
use super::{CoordState, Dev};
use crate::disk::device::{ReadWrite, open_exclusive_backing};
use crate::disk::fs_atomic::{CreatedPathsGuard, remove_file_synced};
use crate::disk::host_config::pool_intent_path;
use crate::disk::intent_resolve::verify_intent_header_owner;
use crate::disk::member_format::{
    PreparedSpareLayout, SparePrepSpec, ensure_external_intent_file, intent_params_with_epoch,
    prepare_spare_disk,
};
use crate::disk::preflight::VerifiedTarget;
use crate::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
use crate::io::uring_dev::UringDev;

mod launch;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(super) use launch::classify_and_verify_exclusive;
pub(super) use launch::{
    PreparedReplaceTarget, ReplaceMode, file_dev_inode, verify_classified_target,
};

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

#[derive(Debug, Clone)]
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
        self.state
            .persist_checkpoints_offload(vec![entry], &self.disk)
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
        match self.intent_placement {
            IntentPlacement::OnDisk => {
                let Some((intent_uuid, off, len, check_owner)) = same_disk_intent else {
                    return Err(format!(
                        "internal error: parity member '{}' requires a prepared same-disk intent \
                         partition on the replacement spare",
                        self.disk
                    ));
                };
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
                Ok((
                    log,
                    Some(intent_uuid),
                    IntentLocation::OnDisk,
                    None,
                    false,
                    CreatedPathsGuard::new(),
                ))
            }
            IntentPlacement::Host => {
                let intent_path = pool_intent_path(
                    &self.state.boot.intent_log_dir,
                    &self.state.boot.array_guid.to_hex(),
                    &spare_part_uuid.to_hex(),
                );
                let intent_path_bg = intent_path.clone();

                let (backing, intent_created, intent_guard) = self
                    .state
                    .run_offload(move || {
                        let ensure_res =
                            ensure_external_intent_file(&intent_path_bg, req_intent_len)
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
        }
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

    /// Flush spare (plus `core.flush_all()` when `clean_pause` is true) and
    /// persist `checkpoints.state`, never advancing `flushed_cursor` if
    /// `prepared.dev.flush()` fails.
    async fn flush_and_checkpoint(
        &self,
        prepared: &PreparedSpare,
        cursor: u64,
        clean_pause: bool,
    ) -> CheckpointFlushResult {
        let core_ok = if clean_pause {
            self.state.flush_all_for_pause(&self.disk).await
        } else {
            false
        };
        let spare_ok = match prepared.dev.flush().await {
            Ok(()) => true,
            Err(e) => {
                log::warn!(
                    "rebuild checkpoint flush of {} at offset {cursor} failed: {e}",
                    self.disk
                );
                false
            }
        };
        if !clean_pause && !spare_ok {
            return CheckpointFlushResult {
                persisted_all_targets: false,
                cadence_cursor: self.flushed_cursor.get(),
                wrote_clean_pause: false,
            };
        }
        let (ckpt_cursor, entry_clean) = if spare_ok {
            self.flushed_cursor.set(cursor);
            (cursor, clean_pause && core_ok)
        } else {
            (self.flushed_cursor.get(), false)
        };
        let persisted = self
            .write_checkpoint(prepared, ckpt_cursor, entry_clean)
            .await;
        CheckpointFlushResult {
            persisted_all_targets: spare_ok && persisted,
            cadence_cursor: ckpt_cursor,
            wrote_clean_pause: entry_clean,
        }
    }

    fn removable_intent_on_abort(&self, prepared: &PreparedSpare) -> Option<PathBuf> {
        (prepared.intent_created
            || (self.resuming && prepared.new_part_uuid.as_guid() != self.old_guid))
            .then(|| prepared.new_intent_path.clone())
            .flatten()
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
        let stepper = ReplaceStepper {
            job: self,
            prepared,
        };
        self.state
            .drive_checkpointed(&stepper, self.job_slot(), self.start_bytes)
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
                let removable_intent = self.removable_intent_on_abort(&prepared);
                drop(prepared);
                cleanup_rebuild_artifacts(&self.state, old_part_uuid, &self.disk, removable_intent)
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
                let _ = self.flush_and_checkpoint(&prepared, cursor, true).await;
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
                let removable_intent = self.removable_intent_on_abort(&prepared);
                drop(prepared);
                cleanup_rebuild_artifacts(&self.state, old_part_uuid, &self.disk, removable_intent)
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

struct ReplaceStepper<'a> {
    job: &'a ReplaceJob,
    prepared: &'a PreparedSpare,
}

impl CheckpointedStepper for ReplaceStepper<'_> {
    type Report = ReplaceReport;

    fn cancel_core(&self) -> Option<ReplaceReport> {
        self.job.cancel_core_job()
    }

    fn to_snapshot(&self, report: &ReplaceReport) -> LiveJobSnapshot {
        report.live_snapshot()
    }

    async fn clear_clean_pause_on_resume(&self) {
        let _ = self
            .job
            .write_checkpoint(self.prepared, self.job.flushed_cursor.get(), false)
            .await;
    }

    async fn step_core(&self, step_bytes: u64) -> Result<ReplaceReport, ArrayError> {
        match self.job.role {
            MemberRole::Data => self
                .job
                .state
                .core
                .data_rebuild_step(step_bytes)
                .await
                .map(ReplaceReport::Data),
            MemberRole::Parity => self
                .job
                .state
                .core
                .parity_sync_step(step_bytes)
                .await
                .map(ReplaceReport::Parity),
        }
    }

    async fn flush_and_checkpoint(&self, cursor: u64, clean_pause: bool) -> CheckpointFlushResult {
        self.job
            .flush_and_checkpoint(self.prepared, cursor, clean_pause)
            .await
    }
}

async fn cleanup_rebuild_artifacts(
    state: &CoordState,
    old_part_uuid: PayloadPartUuid,
    label: &str,
    intent_file: Option<PathBuf>,
) {
    state.remove_checkpoint_offload(old_part_uuid, label).await;
    if let Some(ip) = intent_file {
        let _ = state
            .run_offload(move || {
                let _ = remove_file_synced(&ip);
            })
            .await;
    }
}
