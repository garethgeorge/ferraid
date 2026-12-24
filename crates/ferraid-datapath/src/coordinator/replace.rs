//! One in-flight disk replacement, from offloaded spare preparation through
//! off-array checkpointed background rebuild and the single completing config commit.
//!
//! Contracts & invariants:
//! - Blocking spare syscalls (single-pass spare preparation via
//!   [`crate::disk::member_format::prepare_spare_disk`], host intent file
//!   sizing, and atomic `rebuild.state` writes/unlinks) all execute via
//!   `smol::unblock` so live disk replacement never stalls guest IO or
//!   `CoordMsg::Heartbeat` on `ferraid-coord`.
//! - Wraps the replacement device and (for parity) its intent log in
//!   [`MeteredUringDev`] sharing one `Arc<AtomicDiskTelemetry>` anchored to the
//!   array's shared `started_at`.
//! - Zero intermediate 2PC config commits occur during start, checkpointing,
//!   pause, resume, shutdown, or cancel. Checkpoints write `<intent_dir>/<pool_id>/rebuild.state`
//!   after flushing the spare; only completion commits the single 2PC config update
//!   swapping the replacement `part_uuid` / identity into `ArrayMeta`, followed by
//!   unlinking `rebuild.state`.
//! - Clean pause / clean shutdown flush all data + parity + spare and set `clean_pause = true`
//!   so restarted parity rebuilds resume cleanly without recomputation, while crashed parity
//!   rebuilds (`clean_pause == false`) fence against `(parity_epoch, boot_dirty_regions)` and
//!   run [`ArrayCore::rebuild_regions`] before resuming.

use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use ferraid_core::array::{DiskHealth, IntentLocation, OpKind, OpUnit, Progress, RebuildReport};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::config_page::{SlotInspectStatus, inspect_config_device};
use ferraid_core::intent::{IntentLog, IntentParams};
use ferraid_core::meta::{
    ConfigPlacement, Guid, IntentPartUuid, MemberMeta, MemberRole, MemberRoleSpec, MemberState,
    MetaPartUuid, PayloadPartUuid, PoolGuid,
};
use ferraid_core::rebuild_state::RebuildState;
use ferraid_proto::status::{
    CompletedJob, EventKind, JobOutcome, JobTerminalState, LiveJobSnapshot, Severity,
};
use ferraid_proto::telemetry::IoClass;

use super::jobs::{StepJobOutcome, drive_step_job_with_hook, now_unix_ms};
use super::{CoordState, Dev};
use crate::disk::device::{ExclusiveBacking, ReadWrite, open_exclusive_backing};
use crate::disk::fs_atomic::remove_file_synced;
use crate::disk::host_config::pool_intent_path;
use crate::disk::intent_resolve::{
    SpareIntentResolution, resolve_on_held_spare_or_partuuid, verify_intent_header_owner,
};
use crate::disk::member_format::{
    PreparedSpareLayout, SparePrepSpec, ensure_external_intent_file, format_parity_intent,
    intent_params_with_epoch, open_parity_intent, placement_tail_policy, prepare_spare_disk,
};
use crate::disk::preflight::VerifiedTarget;
use crate::disk::rebuild_state::{rebuild_state_path, remove_rebuild_state, write_rebuild_state};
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

struct PreparedSpare {
    dev: UringDev,
    fanout_meta: Option<UringDev>,
    new_intent_part_uuid: Option<IntentPartUuid>,
    intent_location: IntentLocation,
    new_intent_path: Option<PathBuf>,
    new_part_uuid: PayloadPartUuid,
    new_meta_part_uuid: Option<MetaPartUuid>,
}

pub(crate) struct ReplaceParams {
    pub(crate) disk: String,
    pub(crate) resolved: (DiskRef, Guid, MemberRole),
    pub(crate) spare_path_buf: PathBuf,
    pub(crate) self_replace: bool,
    pub(crate) start_granule: u64,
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
    start_granule: u64,
    recompute_regions: Vec<u64>,
    expected_payload_uuid: Option<PayloadPartUuid>,
    expected_meta_uuid: Option<MetaPartUuid>,
    target_intent_part_uuid: Option<IntentPartUuid>,
    resuming: bool,
    config_placement: ConfigPlacement,
    array_name: String,
    granule_size: u64,
    required_len: u64,
    total_granules: u64,
    rebuild_state_file: PathBuf,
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
        let granule_size = state.core.layout().granule_size();
        let (required_len, total_granules) = match dref {
            DiskRef::Data(i) => {
                let len = state.boot.vdevs[i as usize].size_bytes;
                (len, len.div_ceil(granule_size))
            }
            DiskRef::Parity(_) => (
                state.boot.parity_cover,
                state.boot.parity_cover.div_ceil(granule_size),
            ),
        };
        let spare_telem = Arc::new(AtomicDiskTelemetry::new(state.boot.started_at));
        let rebuild_state_file =
            rebuild_state_path(&state.boot.intent_log_dir, &state.boot.array_guid.to_hex());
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
            start_granule: params.start_granule.min(total_granules),
            recompute_regions: params.recompute_regions,
            expected_payload_uuid: params.expected_payload_uuid,
            expected_meta_uuid: params.expected_meta_uuid,
            target_intent_part_uuid: params.target_intent_part_uuid,
            resuming: params.resuming,
            config_placement: doc.config_placement,
            array_name: doc.array_name.into_string(),
            granule_size,
            required_len,
            total_granules,
            rebuild_state_file,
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

    fn metered_intent(&self, dev: UringDev, base: u64, len: u64) -> Result<Dev, String> {
        let sliced = dev.slice(base, len).map_err(|e| e.to_string())?;
        Ok(MeteredUringDev::with_telemetry(
            sliced,
            Arc::clone(&self.spare_telem),
            IoClass::Intent,
        ))
    }

    fn build_rebuild_state(
        &self,
        new_part_uuid: PayloadPartUuid,
        new_meta_part_uuid: Option<MetaPartUuid>,
        new_intent_part_uuid: Option<IntentPartUuid>,
        cursor_granule: u64,
        clean_pause: bool,
    ) -> RebuildState {
        RebuildState {
            array_guid: PoolGuid::try_new(self.state.boot.array_guid)
                .expect("boot array_guid must be non-zero"),
            member_role: self.role,
            clean_pause,
            old_part_uuid: self.old_member.part_uuid,
            new_part_uuid,
            new_meta_part_uuid,
            new_intent_part_uuid,
            cursor_granule,
            parity_epoch: self.old_member.parity_epoch(),
        }
    }

    async fn persist_rebuild_state(&self, st: RebuildState) -> Result<(), String> {
        let path = self.rebuild_state_file.clone();
        self.state
            .run_offload(move || write_rebuild_state(&path, &st).map_err(|e| format!("{e:#}")))
            .await
            .map_err(|e| format!("offload write rebuild.state failed: {e}"))?
    }

    async fn check_target_failed(&self) -> Result<(), String> {
        let health = self
            .state
            .core
            .health()
            .into_iter()
            .find(|&(d, _)| d == self.dref)
            .map(|(_, h)| h);
        if !matches!(health, Some(DiskHealth::Failed | DiskHealth::Absent)) {
            let health_label = health.map_or("unknown", |h| h.name());
            return Err(format!(
                "replace target '{}' is not failed (health: {health_label})",
                self.disk
            ));
        }
        Ok(())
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
    ) -> Result<
        (
            IntentLog<Dev>,
            Option<IntentPartUuid>,
            IntentLocation,
            Option<PathBuf>,
        ),
        String,
    > {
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
            enum FoundPart {
                SameSpareSlice {
                    off: u64,
                    len: u64,
                },
                ExternalDev {
                    backing: ExclusiveBacking<ReadWrite>,
                    loc: IntentLocation,
                },
            }
            let probe = self
                .state
                .run_offload(move || -> Result<Option<FoundPart>, String> {
                    let resolved = resolve_on_held_spare_or_partuuid(
                        &member_label,
                        desired_uuid,
                        &spare_file,
                        spare_len,
                        spare_lbs,
                    )
                    .map_err(|e| format!("{e:#}"))?;
                    match resolved {
                        Some(SpareIntentResolution::SameSpareSlice { off, len }) => {
                            verify_intent_header_owner(
                                &spare_file,
                                spare_lbs,
                                off,
                                len,
                                array_guid,
                                spare_part_uuid,
                                &member_label,
                            )
                            .map_err(|e| format!("{e:#}"))?;
                            Ok(Some(FoundPart::SameSpareSlice { off, len }))
                        }
                        Some(SpareIntentResolution::ExternalPath(target)) => {
                            let backing = open_exclusive_backing::<ReadWrite>(&target.path)
                                .map_err(|e| format!("open {}: {e:#}", target.path.display()))?;
                            if backing.key() != target.key {
                                return Err(format!(
                                    "intent partition {} device identity changed before claim \
                                     (expected {}, opened {})",
                                    target.path.display(),
                                    target.key,
                                    backing.key()
                                ));
                            }
                            verify_intent_header_owner(
                                backing.as_file(),
                                u64::from(backing.logical_bs()),
                                0,
                                backing.len_bytes(),
                                array_guid,
                                spare_part_uuid,
                                &member_label,
                            )
                            .map_err(|e| format!("{e:#}"))?;
                            Ok(Some(FoundPart::ExternalDev {
                                backing,
                                loc: target.location,
                            }))
                        }
                        None => Ok(None),
                    }
                })
                .await
                .map_err(|e| format!("offload dedicated intent probe failed: {e}"))??;

            if let Some(found) = probe {
                let (idev, base, len, loc) = match found {
                    FoundPart::SameSpareSlice { off, len } => {
                        (dev.clone(), off, len, IntentLocation::OnDisk)
                    }
                    FoundPart::ExternalDev { backing, loc } => {
                        let len = backing.len_bytes();
                        let d = UringDev::from_exclusive(backing, self.state.reactor.clone());
                        (d, 0, len, loc)
                    }
                };
                let log = self
                    .open_or_format_intent(
                        idev,
                        base,
                        len,
                        "parity intent partition",
                        member_iparams,
                    )
                    .await?;
                return Ok((log, Some(desired_uuid), loc, None));
            }
        }

        let intent_path = pool_intent_path(
            &self.state.boot.intent_log_dir,
            &self.state.boot.array_guid.to_hex(),
            &spare_part_uuid.to_hex(),
        );
        let req_intent_len = member_iparams.device_len_required();
        let intent_path_bg = intent_path.clone();

        let backing = self
            .state
            .run_offload(move || {
                ensure_external_intent_file(&intent_path_bg, req_intent_len)
                    .map_err(|e| format!("{e:#}"))?;
                open_exclusive_backing::<ReadWrite>(&intent_path_bg)
                    .map_err(|e| format!("open {}: {e:#}", intent_path_bg.display()))
            })
            .await
            .map_err(|e| format!("offload host intent open failed: {e}"))??;

        let ilen = backing.len_bytes();
        let idev = UringDev::from_exclusive(backing, self.state.reactor.clone());
        let log = self
            .open_or_format_intent(idev, 0, ilen, "host parity intent log", member_iparams)
            .await?;
        Ok((log, None, IntentLocation::External, Some(intent_path)))
    }

    async fn open_or_format_intent(
        &self,
        idev: UringDev,
        base: u64,
        len: u64,
        label: &str,
        member_iparams: &IntentParams,
    ) -> Result<IntentLog<MeteredUringDev>, String> {
        if self.resuming {
            let open_win = self.metered_intent(idev.clone(), base, len)?;
            if let Some(existing) = open_parity_intent(
                open_win,
                *self.state.boot.array_guid.as_bytes(),
                Some(member_iparams),
            )
            .await
            .map_err(|e| format!("open resumed {label}: {e}"))?
            {
                return Ok(existing);
            }
        }
        let fmt_win = self.metered_intent(idev, base, len)?;
        format_parity_intent(fmt_win, member_iparams)
            .await
            .map_err(|e| format!("format {label}: {e}"))
    }

    async fn prep_and_swap(
        &self,
        target: VerifiedTarget<ReadWrite>,
    ) -> Result<(PreparedSpare, ClearRebuildTargetOnDrop), String> {
        self.check_target_failed().await?;

        let (has_config, reserve_tail_bytes) =
            placement_tail_policy(self.config_placement, self.role);
        let (expected_payload_uuid, expected_meta_uuid) = if self.resuming {
            (self.expected_payload_uuid, self.expected_meta_uuid)
        } else if self.self_replace {
            (
                Some(self.old_member.part_uuid),
                self.old_member.meta_part_uuid,
            )
        } else {
            (None, None)
        };
        let spec = SparePrepSpec {
            role: self.role,
            required_len: self.required_len,
            has_config,
            reserve_tail_bytes,
            self_replace: self.self_replace,
            resuming: self.resuming,
            expected_payload_uuid,
            expected_meta_uuid,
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

        let (part_uuid, meta_part_uuid, payload_start, fanout_meta) = match layout {
            PreparedSpareLayout::WholeDisk {
                reused_existing,
                part_uuid,
                meta_part_uuid,
                payload_start,
                payload_len: _,
                meta_range,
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
                (part_uuid, meta_part_uuid, payload_start, fanout_meta)
            }
            PreparedSpareLayout::PartitionNode {
                part_uuid,
                payload_len: _,
            } => (part_uuid, None, 0, None),
        };
        let member_dev = self.metered_payload(&dev, payload_start, self.required_len)?;
        let prepared = PreparedSpare {
            dev,
            fanout_meta,
            new_intent_part_uuid: None,
            intent_location: IntentLocation::External,
            new_intent_path: None,
            new_part_uuid: part_uuid,
            new_meta_part_uuid: meta_part_uuid,
        };

        let mut prepared = prepared;
        let intent = match self.dref {
            DiskRef::Data(_) => None,
            DiskRef::Parity(_) => {
                let member_iparams = self.member_iparams(prepared.new_part_uuid.as_guid());
                let (log, intent_uuid, intent_loc, intent_path) = self
                    .prepare_parity_intent(&prepared.dev, &member_iparams, prepared.new_part_uuid)
                    .await?;
                prepared.new_intent_part_uuid = intent_uuid;
                prepared.intent_location = intent_loc;
                prepared.new_intent_path = intent_path;
                Some(log)
            }
        };

        if !self.resuming {
            self.state
                .ensure_member_failed_persisted(&self.disk, self.old_guid)
                .await?;
            let init_state = self.build_rebuild_state(
                prepared.new_part_uuid,
                prepared.new_meta_part_uuid,
                prepared.new_intent_part_uuid,
                self.start_granule,
                false,
            );
            self.persist_rebuild_state(init_state).await?;
        }

        if let Err(e) = self.state.core.replace_disk_at_cursor(
            self.dref,
            member_dev,
            intent,
            self.start_granule,
        ) {
            if !self.resuming {
                cleanup_rebuild_artifacts(
                    &self.state,
                    self.rebuild_state_file.clone(),
                    prepared.new_intent_path.clone(),
                )
                .await;
            }
            return Err(e.to_string());
        }

        self.state
            .config
            .lock()
            .await
            .remove_replica(self.old_member.part_uuid);

        if let DiskRef::Parity(j) = self.dref {
            self.state.core.set_parity_intent_location(
                j as usize,
                prepared.intent_location,
                self.state.boot.external_intent_policy,
            );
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

    async fn write_checkpoint(&self, prepared: &PreparedSpare, cursor: u64, clean_pause: bool) {
        let st = self.build_rebuild_state(
            prepared.new_part_uuid,
            prepared.new_meta_part_uuid,
            prepared.new_intent_part_uuid,
            cursor,
            clean_pause,
        );
        if let Err(e) = self.persist_rebuild_state(st).await {
            log::warn!(
                "persisting rebuild.state for {} at granule {cursor} failed: {e}",
                self.disk
            );
        }
        self.state.publish_snapshot();
    }

    async fn flush_and_checkpoint(&self, prepared: &PreparedSpare, cursor: u64) {
        if let Err(e) = prepared.dev.flush().await {
            log::warn!(
                "rebuild checkpoint flush of {} at granule {cursor} failed: {e}",
                self.disk
            );
            return;
        }
        self.write_checkpoint(prepared, cursor, false).await;
    }

    async fn flush_all_for_clean_pause(&self, prepared: &PreparedSpare) -> bool {
        let core_ok = match self.state.core.flush_all().await {
            Ok(()) => true,
            Err(e) => {
                log::warn!("clean-pause array flush for {} failed: {e}", self.disk);
                false
            }
        };
        let spare_ok = match prepared.dev.flush().await {
            Ok(()) => true,
            Err(e) => {
                log::warn!("clean-pause spare flush for {} failed: {e}", self.disk);
                false
            }
        };
        core_ok && spare_ok
    }

    fn initial_report(&self) -> RebuildReport {
        RebuildReport {
            target: self.dref,
            progress: Progress {
                kind: OpKind::Rebuild,
                unit: OpUnit::Granules,
                cursor: self.start_granule,
                total: self.total_granules,
                done: false,
            },
            read_errors: 0,
        }
    }

    async fn drive_rebuild(&self, prepared: &PreparedSpare) -> StepJobOutcome<RebuildReport> {
        let last_ckpt = Cell::new((self.start_granule, Instant::now()));
        let last_cursor = Cell::new(self.start_granule);
        let was_paused = Cell::new(false);
        drive_step_job_with_hook(
            &self.state.jobs.rebuild,
            &self.state.shutdown_flag,
            || {
                let was_paused = &was_paused;
                let last_cursor = &last_cursor;
                async move {
                    if was_paused.replace(false) {
                        self.write_checkpoint(prepared, last_cursor.get(), false)
                            .await;
                    }
                    self.state.core.rebuild_step(16).await
                }
            },
            || self.state.core.cancel_rebuild(),
            |r| LiveJobSnapshot::Rebuild(*r),
            |r| r.progress.done,
            |r| {
                let cursor = r.progress.cursor;
                last_cursor.set(cursor);
                let paused_now =
                    self.state.jobs.rebuild.is_paused() && !self.state.jobs.rebuild.is_cancelled();
                let shutdown_now = self.state.shutdown_flag.get();
                let (prev_cursor, prev_at) = last_ckpt.get();
                let should_ckpt = cursor > prev_cursor
                    && (cursor
                        .saturating_sub(prev_cursor)
                        .saturating_mul(self.granule_size)
                        >= self.state.boot.rebuild_checkpoint_bytes
                        || prev_at.elapsed() >= self.state.boot.rebuild_checkpoint_interval);
                let last_ckpt = &last_ckpt;
                let was_paused = &was_paused;
                async move {
                    if paused_now || shutdown_now {
                        let clean = self.flush_all_for_clean_pause(prepared).await;
                        self.write_checkpoint(prepared, cursor, clean).await;
                        last_ckpt.set((cursor, Instant::now()));
                        if paused_now {
                            was_paused.set(true);
                        }
                    } else if should_ckpt {
                        self.flush_and_checkpoint(prepared, cursor).await;
                        last_ckpt.set((cursor, Instant::now()));
                    }
                }
            },
        )
        .await
    }

    /// Run the whole replacement, invoking `on_accept` as soon as
    /// `prep_and_swap` accepts or rejects (BEFORE driving the background
    /// rebuild loop).
    pub(crate) async fn run(
        self,
        target: VerifiedTarget<ReadWrite>,
        on_accept: impl FnOnce(Result<(), String>),
    ) {
        let (prepared, rebuild_target_guard) = match self.prep_and_swap(target).await {
            Err(e) => {
                let state = Rc::clone(&self.state);
                drop(self);
                state.jobs.rebuild.abort();
                on_accept(Err(e));
                return;
            }
            Ok((prepared, guard)) => {
                self.state
                    .jobs
                    .rebuild
                    .publish_snapshot(LiveJobSnapshot::Rebuild(self.initial_report()));
                self.state.sync_array_state();
                self.state.publish_snapshot();
                self.state.peek.emit_event(
                    Severity::Info,
                    EventKind::JobStarted {
                        op: OpKind::Rebuild,
                    },
                );
                on_accept(Ok(()));
                (prepared, guard)
            }
        };

        let fallback_report = self.initial_report();
        let outcome = if !self.recompute_regions.is_empty() {
            match self
                .state
                .core
                .rebuild_regions(&self.recompute_regions)
                .await
            {
                Ok(()) => self.drive_rebuild(&prepared).await,
                Err(e) => StepJobOutcome::Failed(Some(fallback_report), e),
            }
        } else {
            self.drive_rebuild(&prepared).await
        };

        if let StepJobOutcome::Interrupted(ref last) = outcome {
            let clean = self.flush_all_for_clean_pause(&prepared).await;
            let cursor = last
                .as_ref()
                .map_or(self.start_granule, |r| r.progress.cursor);
            self.write_checkpoint(&prepared, cursor, clean).await;
        }

        let ReplaceJob {
            state,
            disk,
            role,
            old_guid,
            spare_path,
            required_len,
            start_granule,
            rebuild_state_file,
            ..
        } = self;
        let dev_path = spare_path.clone();
        let spare_inode = prepared.dev.dev_inode();
        let (report, terminal) = match outcome {
            StepJobOutcome::Done(report) => {
                let new_part_typed = prepared.new_part_uuid;
                let new_part_uuid = new_part_typed.as_guid();
                let new_meta_part_uuid = prepared.new_meta_part_uuid;
                let new_intent_part_uuid = prepared.new_intent_part_uuid;
                let prep_meta: Result<_, String> =
                    match (prepared.fanout_meta.as_ref(), new_meta_part_uuid) {
                        (Some(meta_dev), Some(meta_pu)) => Ok((
                            Some((new_part_typed, meta_pu, meta_dev.clone())),
                            Some(meta_pu),
                        )),
                        (Some(_), None) => {
                            Err("missing replacement meta_part_uuid for config replica".into())
                        }
                        (None, _) => Ok((None, None)),
                    };
                let err = match prep_meta {
                    Err(e) => {
                        log::error!(
                            "rebuild of {disk} complete but adding spare config replica failed: {e}"
                        );
                        Some(format!(
                            "rebuild completed but adding spare config replica failed: {e}"
                        ))
                    }
                    Ok((extra_replica, new_meta_typed)) => {
                        let commit = state
                            .commit_config_adding_replica(extra_replica, |m| {
                                if let Some(mm) = m
                                    .members
                                    .iter_mut()
                                    .find(|mm| mm.part_uuid.as_guid() == old_guid)
                                {
                                    mm.part_uuid = new_part_typed;
                                    mm.state = MemberState::Ok;
                                    mm.usable_bytes = required_len;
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
                                state.replace_member_runtime(
                                    old_guid,
                                    new_part_uuid,
                                    spare_path,
                                    spare_inode,
                                );
                                let old_intent_file = (role == MemberRole::Parity).then(|| {
                                    pool_intent_path(
                                        &state.boot.intent_log_dir,
                                        &state.boot.array_guid.to_hex(),
                                        &old_guid.to_hex(),
                                    )
                                });
                                let stale_intent = old_intent_file.filter(|old_ip| {
                                    prepared.new_intent_path.as_ref() != Some(old_ip)
                                });
                                cleanup_rebuild_artifacts(
                                    &state,
                                    rebuild_state_file.clone(),
                                    stale_intent,
                                )
                                .await;
                                log::info!("rebuild of {disk} complete (config seqno {seqno})");
                                None
                            }
                            Err(e) => {
                                if state.config.current().0.member(new_part_typed).is_some() {
                                    state.replace_member_runtime(
                                        old_guid,
                                        new_part_uuid,
                                        spare_path,
                                        spare_inode,
                                    );
                                    cleanup_rebuild_artifacts(
                                        &state,
                                        rebuild_state_file.clone(),
                                        None,
                                    )
                                    .await;
                                }
                                log::error!(
                                    "rebuild of {disk} complete but the config commit failed: {e}"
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
                let ipath = prepared.new_intent_path.clone();
                drop(prepared);
                cleanup_rebuild_artifacts(&state, rebuild_state_file, ipath).await;
                log::info!("rebuild of {disk} cancelled; member remains failed");
                (last.unwrap_or(fallback_report), JobTerminalState::Cancelled)
            }
            StepJobOutcome::Interrupted(last) => {
                let _ = start_granule;
                drop(prepared);
                log::info!(
                    "rebuild of {disk} interrupted by shutdown; resumes from rebuild.state on next start"
                );
                (
                    last.unwrap_or(fallback_report),
                    JobTerminalState::Interrupted,
                )
            }
            StepJobOutcome::Failed(last, e) => {
                let ipath = prepared.new_intent_path.clone();
                drop(prepared);
                cleanup_rebuild_artifacts(&state, rebuild_state_file, ipath).await;
                log::error!(
                    "rebuild of {disk} failed: {e} (run replace again with a fresh device)"
                );
                (
                    last.unwrap_or(fallback_report),
                    JobTerminalState::Failed {
                        message: e.to_string(),
                    },
                )
            }
        };
        let completed = CompletedJob {
            outcome: JobOutcome::Rebuild {
                disk,
                dev_path,
                report,
            },
            terminal,
            duration_ms: state.jobs.rebuild.elapsed_ms(),
            finished_at_unix_ms: now_unix_ms(),
        };
        drop(rebuild_target_guard);
        state.finish_job(&state.jobs.rebuild, completed);
    }
}

async fn cleanup_rebuild_artifacts(
    state: &CoordState,
    rebuild_state_file: PathBuf,
    intent_file: Option<PathBuf>,
) {
    let _ = state
        .run_offload(move || {
            let _ = remove_rebuild_state(&rebuild_state_file);
            if let Some(ip) = intent_file {
                let _ = remove_file_synced(&ip);
            }
        })
        .await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use ferraid_core::format::config_page::{CommitPhase, ConfigPage};
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Hash128,
        MemberMeta, MemberState, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use ferraid_proto::status::ArrayState;

    use crate::coordinator::boot::{StartOptions, assemble_core};
    use crate::coordinator::config;
    use crate::coordinator::jobs::JobRegistry;
    use crate::coordinator::mailbox::{CoordMsg, DoorbellChannel};
    use crate::coordinator::peek::{CoreSnapshot, PeekHandle, TransitionTracker};
    use crate::coordinator::tests::create_gpt_fixture_sized;
    use crate::disk::member_format::generate_guid;
    use crate::io::uring_dev::UringReactor;
    use crate::test_support::make_sparse;

    type TestCoordHarness = (
        Rc<CoordState>,
        Rc<smol::LocalExecutor<'static>>,
        UringReactor,
        Arc<DoorbellChannel<CoordMsg>>,
        Box<u64>,
    );

    fn make_state(fx: &crate::coordinator::tests::GptFixture) -> TestCoordHarness {
        let mut opts = StartOptions::for_pool("reppool");
        opts.host_config_dirs = vec![fx.pools_dir.clone()];
        let mut doorbell_buf = Box::new(0u64);
        let reactor = UringReactor::new(64).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let boot = assemble_core(
            &[fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            &opts,
            &reactor,
            &exe,
            &channel,
            &mut doorbell_buf,
        )
        .unwrap();
        let n_parity = boot.info.meta.members_of(MemberRole::Parity).count();
        let g = boot.core.layout().granule_size();
        let r = boot.core.layout().region_size();
        let hp = boot.config.host_paths();
        let md = config::compute_metadata_status(
            boot.info.meta.config_placement,
            boot.config.disk_replica_count(),
            &hp,
            &boot.boot_ctx.intent_log_dir,
        );
        let peek = PeekHandle::new(CoreSnapshot::placeholder(
            boot.boot_ctx.boot_id,
            boot.boot_ctx.started_at,
            &boot.info.meta,
            boot.info.seqno,
            boot.core.stats(),
            g,
            r,
            boot.boot_ctx.parity_cover,
            md,
            boot.boot_ctx.read_only,
        ));
        let transitions = TransitionTracker::new(
            ArrayState::Healthy,
            boot.core.failed_disk_count(),
            n_parity,
            boot.core.intent_degraded_count(),
        );
        let jobs = JobRegistry::new(g, r);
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
            telemetry_sampler: RefCell::new(ferraid_proto::telemetry::TelemetrySampler::new()),
            rebuild_target: RefCell::new(None),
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
    fn replace_job_new_clamps_start_granule_and_rejects_missing_member() {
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
                start_granule: 0,
                recompute_regions: Vec::new(),
                expected_payload_uuid: None,
                expected_meta_uuid: None,
                target_intent_part_uuid: None,
                resuming: false,
            },
        );
        assert!(missing.is_err());

        // Huge start_granule clamps to total_granules.
        let resolved = state.resolve("data-0").unwrap();
        let job = ReplaceJob::new(
            Rc::clone(&state),
            ReplaceParams {
                disk: "data-0".into(),
                resolved,
                spare_path_buf: spare,
                self_replace: false,
                start_granule: u64::MAX,
                recompute_regions: Vec::new(),
                expected_payload_uuid: None,
                expected_meta_uuid: None,
                target_intent_part_uuid: None,
                resuming: false,
            },
        )
        .unwrap();
        assert_eq!(job.start_granule, job.total_granules);
        reactor.cancel_and_drain();
    }

    #[test]
    fn check_foreign_config_on_accepts_blank_and_same_pool_rejects_foreign() {
        let fx = create_gpt_fixture_sized("rep_foreign", "reppool", 4 << 20, 16 << 10);
        let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
        let spare = fx._dir.path().join("cfg_sp.img");
        make_sparse(&spare, 8192);
        let resolved = state.resolve("data-0").unwrap();
        let make_job = || {
            ReplaceJob::new(
                Rc::clone(&state),
                ReplaceParams {
                    disk: "data-0".into(),
                    resolved,
                    spare_path_buf: spare.clone(),
                    self_replace: false,
                    start_granule: 0,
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
        let page = ConfigPage::encode_page(&same_doc, 1, 1, CommitPhase::Committed, Hash128::ZERO)
            .unwrap();
        let mut ab = [0u8; 8192];
        ab[..4096].copy_from_slice(&page);
        std::fs::write(&spare, ab).unwrap();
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
            granule_size: 4096,
            region_size: 16384,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 1,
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
            lineage: Vec::new(),
        };
        let fpage =
            ConfigPage::encode_page(&foreign_doc, 1, 1, CommitPhase::Committed, Hash128::ZERO)
                .unwrap();
        let mut fab = [0u8; 8192];
        fab[..4096].copy_from_slice(&fpage);
        std::fs::write(&spare, fab).unwrap();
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
        let rstate = fx._dir.path().join("rebuild.state");
        let intent = fx._dir.path().join("intent_test.img");
        std::fs::write(&rstate, b"state").unwrap();
        std::fs::write(&intent, b"intent").unwrap();

        drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
            let st = Rc::clone(&state);
            let rs = rstate.clone();
            let ip = intent.clone();
            async move { cleanup_rebuild_artifacts(&st, rs, Some(ip)).await }
        });
        assert!(!rstate.exists());
        assert!(!intent.exists());
        reactor.cancel_and_drain();
    }

    #[test]
    fn clear_rebuild_target_guard_displays_spare_while_rebuilding_and_clears_on_drop() {
        let fx = create_gpt_fixture_sized("rep_tgt", "reppool", 4 << 20, 16 << 10);
        let (state, exe, reactor, channel, mut doorbell_buf) = make_state(&fx);
        let orig_path = fx.d0.display().to_string();
        let spare = fx._dir.path().join("spare_display.img");
        let spare_str = spare.display().to_string();
        make_sparse(&spare, 4 << 20);

        // Healthy member rejects replace with human-readable lowercase health name.
        let resolved = state.resolve("data-0").unwrap();
        let check_err = drive_local(&exe, &reactor, &channel, &mut doorbell_buf, {
            let job = ReplaceJob::new(
                Rc::clone(&state),
                ReplaceParams {
                    disk: "data-0".into(),
                    resolved,
                    spare_path_buf: spare.clone(),
                    self_replace: false,
                    start_granule: 0,
                    recompute_regions: Vec::new(),
                    expected_payload_uuid: None,
                    expected_meta_uuid: None,
                    target_intent_part_uuid: None,
                    resuming: false,
                },
            )
            .unwrap();
            async move { job.check_target_failed().await }
        })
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
            .replace_disk_at_cursor(DiskRef::Data(0), metered, None, 0)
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
}
