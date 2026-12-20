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
//!   swapping `spare_guid` / identity into `ArrayMeta`, followed by unlinking `rebuild.state`.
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
    ConfigPlacement, Guid, MemberMeta, MemberRole, MemberRoleSpec, MemberState, PartUuid,
};
use ferraid_core::rebuild_state::RebuildState;
use ferraid_proto::status::{CompletedJob, EventKind, JobOutcome, LiveJobSnapshot, Severity};
use ferraid_proto::telemetry::IoClass;

use super::jobs::{StepJobOutcome, drive_step_job_with_hook, now_unix_ms};
use super::{CoordState, Dev};
use crate::disk::device::{
    DEFAULT_PARTUUID_DIR, ExclusiveBacking, ReadWrite, device_key_for,
    lookup_kernel_partition_table_by_path, open_exclusive_backing, resolve_parent_dev_num,
};
use crate::disk::fs_atomic::remove_file_synced;
use crate::disk::gpt::{
    FERRAID_INTENT_TYPE_GUID, FERRAID_INTENT_TYPE_GUID_BYTES, try_read_gpt_any_lbs,
};
use crate::disk::host_config::pool_intent_path;
use crate::disk::member_format::{
    PreparedSpareLayout, SparePrepSpec, ensure_external_intent_file, format_parity_intent,
    intent_params_with_epoch, open_parity_intent, placement_tail_policy, prepare_spare_disk,
};
use crate::disk::preflight::VerifiedTarget;
use crate::disk::rebuild_state::{
    member_part_uuid, rebuild_state_path, remove_rebuild_state, write_rebuild_state,
};
use crate::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
use crate::io::uring_dev::UringDev;

struct PreparedSpare {
    dev: UringDev,
    fanout_meta: Option<UringDev>,
    has_config: bool,
    meta_path: Option<PathBuf>,
    new_intent_part_uuid: Guid,
    intent_location: IntentLocation,
    new_intent_path: Option<PathBuf>,
    new_part_uuid: PartUuid,
    new_meta_part_uuid: Option<PartUuid>,
}

pub(crate) struct ReplaceParams {
    pub(crate) disk: String,
    pub(crate) resolved: (DiskRef, Guid, MemberRole),
    pub(crate) spare_path_buf: PathBuf,
    pub(crate) self_replace: bool,
    pub(crate) start_granule: u64,
    pub(crate) recompute_regions: Vec<u64>,
    pub(crate) expected_payload_uuid: Option<PartUuid>,
    pub(crate) expected_meta_uuid: Option<PartUuid>,
    pub(crate) target_intent_part_uuid: Guid,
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
    expected_payload_uuid: Option<PartUuid>,
    expected_meta_uuid: Option<PartUuid>,
    target_intent_part_uuid: Guid,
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
        let old_member = PartUuid::try_new(old_guid)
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
        new_part_uuid: PartUuid,
        new_meta_part_uuid: Option<PartUuid>,
        new_intent_part_uuid: Guid,
        cursor_granule: u64,
        clean_pause: bool,
    ) -> RebuildState {
        RebuildState {
            array_guid: self.state.boot.array_guid,
            member_role: self.role,
            clean_pause,
            old_part_uuid: member_part_uuid(&self.old_member),
            new_part_uuid: new_part_uuid.as_guid(),
            new_meta_part_uuid: new_meta_part_uuid.map_or(Guid::ZERO, PartUuid::as_guid),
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
            return Err(format!(
                "replace target '{}' is not failed (health: {health:?})",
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
        spare_part_uuid: Guid,
    ) -> Result<(IntentLog<Dev>, Guid, IntentLocation, Option<PathBuf>), String> {
        let desired_uuid = if self.resuming {
            self.target_intent_part_uuid
        } else if self.self_replace {
            self.old_member
                .intent_part_uuid()
                .map_or(Guid::ZERO, PartUuid::as_guid)
        } else {
            Guid::ZERO
        };

        if !desired_uuid.is_zero() {
            let spare_file = dev
                .try_clone_file()
                .map_err(|e| format!("clone spare fd for intent lookup: {e:#}"))?;
            let spare_lbs = u64::from(dev.io_align()).max(512);
            let spare_len = dev.len_bytes();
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
                    let spare_md = spare_file.metadata().ok();
                    let spare_id = spare_md.as_ref().and_then(device_key_for);
                    let spare_is_block = spare_id.is_some_and(|(_, _, is_blk)| is_blk);
                    if let Some(tbl) =
                        try_read_gpt_any_lbs(&spare_file, spare_len, spare_lbs, spare_is_block)
                        && let Some(part) = tbl.partitions.iter().find(|p| {
                            p.type_guid == FERRAID_INTENT_TYPE_GUID_BYTES
                                && p.part_uuid_guid() == desired_uuid
                        })
                    {
                        let off = part.start_bytes(tbl.logical_bs);
                        let len = part.len_bytes(tbl.logical_bs);
                        if off.checked_add(len).is_some_and(|e| e <= spare_len) {
                            return Ok(Some(FoundPart::SameSpareSlice { off, len }));
                        }
                    }
                    let link = PathBuf::from(DEFAULT_PARTUUID_DIR).join(desired_uuid.to_string());
                    if let Ok(canon) = std::fs::canonicalize(&link)
                        && let Ok(md) = std::fs::metadata(&canon)
                        && let Some((key, dev_num, is_block)) = device_key_for(&md)
                    {
                        let spare_key = spare_id.map(|x| x.0);
                        let spare_dev = spare_id.map(|x| x.1);
                        let spare_parent = spare_dev.and_then(|d| resolve_parent_dev_num(d.0, d.1));
                        let parent = if is_block {
                            resolve_parent_dev_num(dev_num.0, dev_num.1)
                        } else {
                            None
                        };
                        if is_block
                            && let Some(id) = lookup_kernel_partition_table_by_path(&canon)
                            && !id
                                .gpt_type_guid
                                .eq_ignore_ascii_case(FERRAID_INTENT_TYPE_GUID)
                        {
                            return Err(format!(
                                "dedicated intent partition {} has wrong type {}",
                                canon.display(),
                                id.gpt_type_guid
                            ));
                        }
                        let same_disk = spare_key == Some(key)
                            || (spare_parent.is_some() && spare_parent == parent)
                            || (spare_dev.is_some() && parent == spare_dev);
                        let loc = if same_disk {
                            IntentLocation::OnDisk
                        } else {
                            IntentLocation::External
                        };
                        let backing = open_exclusive_backing::<ReadWrite>(&canon)
                            .map_err(|e| format!("open {}: {e:#}", canon.display()))?;
                        return Ok(Some(FoundPart::ExternalDev { backing, loc }));
                    }
                    Ok(None)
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
                let log = if self.resuming {
                    let open_win = self.metered_intent(idev.clone(), base, len)?;
                    match open_parity_intent(
                        open_win,
                        *self.state.boot.array_guid.as_bytes(),
                        Some(member_iparams),
                    )
                    .await
                    .map_err(|e| format!("open resumed parity intent partition: {e}"))?
                    {
                        Some(existing) => existing,
                        None => {
                            let fmt_win = self.metered_intent(idev, base, len)?;
                            format_parity_intent(fmt_win, member_iparams)
                                .await
                                .map_err(|e| format!("format parity intent partition: {e}"))?
                        }
                    }
                } else {
                    let fmt_win = self.metered_intent(idev, base, len)?;
                    format_parity_intent(fmt_win, member_iparams)
                        .await
                        .map_err(|e| format!("format parity intent partition: {e}"))?
                };
                return Ok((log, desired_uuid, loc, None));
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
        let log = if self.resuming {
            let open_win = self.metered_intent(idev.clone(), 0, ilen)?;
            match open_parity_intent(
                open_win,
                *self.state.boot.array_guid.as_bytes(),
                Some(member_iparams),
            )
            .await
            .map_err(|e| format!("open resumed host parity intent log: {e}"))?
            {
                Some(existing) => existing,
                None => {
                    let fmt_win = self.metered_intent(idev, 0, ilen)?;
                    format_parity_intent(fmt_win, member_iparams)
                        .await
                        .map_err(|e| format!("format host parity intent log: {e}"))?
                }
            }
        } else {
            let fmt_win = self.metered_intent(idev, 0, ilen)?;
            format_parity_intent(fmt_win, member_iparams)
                .await
                .map_err(|e| format!("format host parity intent log: {e}"))?
        };
        Ok((log, Guid::ZERO, IntentLocation::External, Some(intent_path)))
    }

    async fn prep_and_swap(
        &self,
        target: VerifiedTarget<ReadWrite>,
    ) -> Result<PreparedSpare, String> {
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
            separate_meta_path: self.state.meta_path(self.old_guid),
        };
        let (target, layout) = self
            .state
            .run_offload(move || {
                let layout = prepare_spare_disk(&target, &spec)?;
                Ok::<_, String>((target, layout))
            })
            .await
            .map_err(|e| format!("offload spare prep failed: {e}"))??;

        let dev = UringDev::from_exclusive(target.into_backing(), self.state.reactor.clone());

        let (member_dev, prepared): (Dev, PreparedSpare) = match layout {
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
                let member_dev = self.metered_payload(&dev, payload_start, self.required_len)?;
                let prepared = PreparedSpare {
                    dev,
                    has_config: fanout_meta.is_some(),
                    fanout_meta,
                    meta_path: None,
                    new_intent_part_uuid: Guid::ZERO,
                    intent_location: IntentLocation::External,
                    new_intent_path: None,
                    new_part_uuid: part_uuid,
                    new_meta_part_uuid: meta_part_uuid,
                };
                (member_dev, prepared)
            }
            PreparedSpareLayout::PartitionNode {
                part_uuid,
                meta_part_uuid,
                payload_len: _,
                separate_meta,
            } => {
                let (fanout_meta, meta_path) = if let Some((m_path, m_backing)) = separate_meta {
                    let meta_dev = UringDev::from_exclusive(m_backing, self.state.reactor.clone());
                    self.check_foreign_config_on(&meta_dev).await?;
                    (Some(meta_dev), Some(m_path))
                } else {
                    (None, None)
                };
                let member_dev = self.metered_payload(&dev, 0, self.required_len)?;
                let prepared = PreparedSpare {
                    dev,
                    has_config: fanout_meta.is_some(),
                    fanout_meta,
                    meta_path,
                    new_intent_part_uuid: Guid::ZERO,
                    intent_location: IntentLocation::External,
                    new_intent_path: None,
                    new_part_uuid: part_uuid,
                    new_meta_part_uuid: meta_part_uuid,
                };
                (member_dev, prepared)
            }
        };

        let mut prepared = prepared;
        let intent = match self.dref {
            DiskRef::Data(_) => None,
            DiskRef::Parity(_) => {
                let member_iparams = self.member_iparams(prepared.new_part_uuid.as_guid());
                let (log, intent_uuid, intent_loc, intent_path) = self
                    .prepare_parity_intent(
                        &prepared.dev,
                        &member_iparams,
                        prepared.new_part_uuid.as_guid(),
                    )
                    .await?;
                prepared.new_intent_part_uuid = intent_uuid;
                prepared.intent_location = intent_loc;
                prepared.new_intent_path = intent_path;
                Some(log)
            }
        };

        self.state.config.remove_replica(self.old_guid);
        if !self.resuming {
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
                let path = self.rebuild_state_file.clone();
                let ipath = prepared.new_intent_path.clone();
                let _ = self
                    .state
                    .run_offload(move || {
                        let _ = remove_rebuild_state(&path);
                        if let Some(ip) = ipath {
                            let _ = remove_file_synced(&ip);
                        }
                    })
                    .await;
            }
            return Err(e.to_string());
        }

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

        Ok(prepared)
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
        let prepared = match self.prep_and_swap(target).await {
            Err(e) => {
                let state = Rc::clone(&self.state);
                drop(self);
                state.jobs.rebuild.abort();
                on_accept(Err(e));
                return;
            }
            Ok(prepared) => {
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
                prepared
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
        let (report, error, aborted) = match outcome {
            StepJobOutcome::Done(report) => {
                let new_part_typed = prepared.new_part_uuid;
                let new_part_uuid = new_part_typed.as_guid();
                let has_config = prepared.has_config;
                let new_meta_part_uuid = prepared.new_meta_part_uuid;
                let new_intent_part_uuid = prepared.new_intent_part_uuid;
                let add_res = if let Some(ref meta_dev) = prepared.fanout_meta {
                    match new_meta_part_uuid {
                        Some(meta_pu) => {
                            state
                                .config
                                .add_replica(new_part_uuid, meta_pu, meta_dev.clone())
                        }
                        None => Err("missing replacement meta_part_uuid for config replica".into()),
                    }
                } else {
                    Ok(())
                };
                let err = if let Err(e) = add_res {
                    log::error!(
                        "rebuild of {disk} complete but adding spare config replica failed: {e}"
                    );
                    Some(format!(
                        "rebuild completed but adding spare config replica failed: {e}"
                    ))
                } else {
                    let new_meta_res = if has_config {
                        new_meta_part_uuid
                            .map(Some)
                            .ok_or_else(|| "missing replacement meta_part_uuid".to_string())
                    } else {
                        Ok(None)
                    };
                    let new_intent_part = PartUuid::try_new(new_intent_part_uuid);
                    let commit = match new_meta_res {
                        Ok(new_meta_typed) => {
                            state
                                .commit_config(|m| {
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
                                            *intent_part_uuid = new_intent_part;
                                        }
                                    }
                                })
                                .await
                        }
                        Err(e) => Err(e),
                    };
                    match commit {
                        Ok(seqno) => {
                            state.replace_member_runtime(
                                old_guid,
                                new_part_uuid,
                                spare_path,
                                prepared.meta_path,
                                spare_inode,
                            );
                            let old_intent_file = (role == MemberRole::Parity).then(|| {
                                pool_intent_path(
                                    &state.boot.intent_log_dir,
                                    &state.boot.array_guid.to_hex(),
                                    &old_guid.to_hex(),
                                )
                            });
                            let new_intent_file = prepared.new_intent_path;
                            let rstate_rm = rebuild_state_file.clone();
                            let _ = state
                                .run_offload(move || {
                                    let _ = remove_rebuild_state(&rstate_rm);
                                    if let Some(old_ip) = old_intent_file
                                        && new_intent_file.as_ref() != Some(&old_ip)
                                    {
                                        let _ = remove_file_synced(&old_ip);
                                    }
                                })
                                .await;
                            log::info!("rebuild of {disk} complete (config seqno {seqno})");
                            None
                        }
                        Err(e) => {
                            if PartUuid::try_new(new_part_uuid)
                                .is_some_and(|p| state.config.current().0.member(p).is_some())
                            {
                                state.replace_member_runtime(
                                    old_guid,
                                    new_part_uuid,
                                    spare_path,
                                    prepared.meta_path,
                                    spare_inode,
                                );
                                let rstate_rm = rebuild_state_file.clone();
                                let _ = state
                                    .run_offload(move || {
                                        let _ = remove_rebuild_state(&rstate_rm);
                                    })
                                    .await;
                            } else {
                                state.config.remove_replica(new_part_uuid);
                            }
                            log::error!(
                                "rebuild of {disk} complete but the config commit failed: {e}"
                            );
                            Some(format!(
                                "rebuild completed but the config commit failed: {e}"
                            ))
                        }
                    }
                };
                (report, err, false)
            }
            StepJobOutcome::Cancelled(last) => {
                let ipath = prepared.new_intent_path.clone();
                drop(prepared);
                let _ = state
                    .run_offload(move || {
                        let _ = remove_rebuild_state(&rebuild_state_file);
                        if let Some(ip) = ipath {
                            let _ = remove_file_synced(&ip);
                        }
                    })
                    .await;
                log::info!("rebuild of {disk} cancelled; member remains failed");
                (
                    last.unwrap_or(fallback_report),
                    Some("rebuild cancelled".into()),
                    true,
                )
            }
            StepJobOutcome::Interrupted(last) => {
                let _ = start_granule;
                drop(prepared);
                log::info!(
                    "rebuild of {disk} interrupted by shutdown; resumes from rebuild.state on next start"
                );
                (
                    last.unwrap_or(fallback_report),
                    Some("rebuild interrupted by shutdown".into()),
                    true,
                )
            }
            StepJobOutcome::Failed(last, e) => {
                let ipath = prepared.new_intent_path.clone();
                drop(prepared);
                let _ = state
                    .run_offload(move || {
                        let _ = remove_rebuild_state(&rebuild_state_file);
                        if let Some(ip) = ipath {
                            let _ = remove_file_synced(&ip);
                        }
                    })
                    .await;
                log::error!(
                    "rebuild of {disk} failed: {e} (run replace again with a fresh device)"
                );
                (last.unwrap_or(fallback_report), Some(e.to_string()), false)
            }
        };
        let completed = CompletedJob {
            outcome: JobOutcome::Rebuild {
                disk,
                dev_path,
                report,
            },
            duration_ms: state.jobs.rebuild.elapsed_ms(),
            finished_at_unix_ms: now_unix_ms(),
            error,
        };
        state.finish_job(&state.jobs.rebuild, completed, aborted);
    }
}
