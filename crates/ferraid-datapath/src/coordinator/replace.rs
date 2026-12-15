//! One in-flight disk replacement, from offloaded spare preparation through
//! checkpointed background rebuild and the completing config commit.
//!
//! Contracts & invariants:
//! - Blocking spare syscalls (single-pass spare preparation via
//!   [`crate::disk::member_format::prepare_spare_disk`] and external intent file
//!   sizing) all execute via `smol::unblock` so live disk replacement never
//!   stalls guest IO or `CoordMsg::Heartbeat` on `ferraid-coord`.
//! - Wraps the replacement device and (for parity) its intent log in
//!   [`MeteredUringDev`] sharing one `Arc<AtomicDiskTelemetry>` anchored to the
//!   array's shared `started_at`.
//! - Supports cooperative `Pause` / `Resume` / `Cancel` between `rebuild_step`
//!   batches (never holding stripe locks while paused). On `Cancel`, calls
//!   `ArrayCore::cancel_rebuild`, rolls back `ReplacementMeta` via
//!   `ConfigManager::commit`, releases the replacement fd, and emits
//!   `EventKind::JobFinished { aborted: true }` via `PeekHandle`.
//! - Persists `ReplacementMeta.cursor_granule` checkpoints (flushing the spare
//!   BEFORE committing `ConfigMirror`) every `1 GiB` written or `60 s` elapsed
//!   (configurable for tests), and supports resuming from `cursor_granule` on
//!   boot via `ArrayCore::replace_disk_at_cursor`.

use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use ferraid_core::array::{DiskHealth, OpKind, OpUnit, Progress, RebuildReport};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::{IntentLog, IntentParams};
use ferraid_core::meta::{
    DataDiskIdentity, Guid, MemberMeta, MemberRole, MemberState, MetadataMode, ReplacementMeta,
};
use ferraid_core::meta_region::{MetaGeometry, probe_anchor};
use ferraid_proto::status::{CompletedJob, EventKind, JobOutcome, LiveJobSnapshot, Severity};
use ferraid_proto::telemetry::IoClass;

use super::jobs::{StepJobOutcome, drive_step_job_with_hook, now_unix_ms};
use super::{CoordState, Dev};
use crate::disk::discovery::UringSlice;
use crate::disk::member_format::{
    PreparedSpareLayout, SparePrepRequest, ensure_external_intent_file, external_intent_path,
    format_parity_intent, intent_params_with_epoch, open_parity_intent, prepare_spare_disk,
    write_member_anchor,
};
use crate::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
use crate::io::uring_dev::UringDev;

struct PreparedSpare {
    fanout_meta: Option<(UringSlice, MetaGeometry)>,
    new_tail_geom: Option<MetaGeometry>,
    new_identity: Option<DataDiskIdentity>,
    new_io_offset: u64,
    meta_path: Option<PathBuf>,
}

pub(crate) struct ReplaceParams {
    pub(crate) disk: String,
    pub(crate) resolved: (DiskRef, Guid, MemberRole),
    pub(crate) spare_guid: Guid,
    pub(crate) dev: UringDev,
    pub(crate) spare_path_buf: PathBuf,
    pub(crate) self_replace: bool,
    pub(crate) start_granule: u64,
    pub(crate) resuming: bool,
}

pub(crate) struct ReplaceJob {
    state: Rc<CoordState>,
    // Per-replacement state:
    disk: String,
    dref: DiskRef,
    role: MemberRole,
    old_guid: Guid,
    old_member: MemberMeta,
    spare_guid: Guid,
    dev: UringDev,
    spare_telem: Arc<AtomicDiskTelemetry>,
    spare_path_buf: PathBuf,
    spare_path: String,
    self_replace: bool,
    /// Starting granule cursor (`0` for fresh replaces; `r.cursor_granule` when
    /// resumed from a flushed checkpoint on boot).
    start_granule: u64,
    /// True when resuming an existing `ReplacementMeta` already persisted on disk.
    resuming: bool,
    // Ambient array facts captured at job creation:
    metadata_mode: MetadataMode,
    array_name: String,
    granule_size: u64,
    region_size: u64,
    required_len: u64,
    total_granules: u64,
}

impl ReplaceJob {
    pub(crate) fn new(state: Rc<CoordState>, params: ReplaceParams) -> Result<Self, String> {
        let spare_path = params.spare_path_buf.display().to_string();
        let (dref, old_guid, role) = params.resolved;
        let (doc, _) = state.config.current();
        let old_member = doc.member(old_guid).cloned().ok_or_else(|| {
            format!(
                "replace target '{}' ({old_guid}) not in config",
                params.disk
            )
        })?;
        let granule_size = state.core.layout().granule_size();
        let region_size = state.core.layout().region_size();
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
        Ok(Self {
            state,
            disk: params.disk,
            dref,
            role,
            old_guid,
            old_member,
            spare_guid: params.spare_guid,
            dev: params.dev,
            spare_telem,
            spare_path_buf: params.spare_path_buf,
            spare_path,
            self_replace: params.self_replace,
            start_granule: params.start_granule.min(total_granules),
            resuming: params.resuming,
            metadata_mode: doc.metadata_mode,
            array_name: doc.array_name,
            granule_size,
            region_size,
            required_len,
            total_granules,
        })
    }

    fn member_iparams(&self) -> IntentParams {
        intent_params_with_epoch(
            *self.state.boot.iparams.array_uuid(),
            self.region_size,
            self.state.boot.parity_cover,
            self.old_member.parity_epoch,
        )
    }

    fn spare_logical_bs(&self) -> u64 {
        u64::from(self.dev.io_align()).max(512)
    }

    fn metered_payload(&self, base: u64, len: u64) -> Result<Dev, String> {
        let class = match self.role {
            MemberRole::Data => IoClass::Data,
            MemberRole::Parity => IoClass::Parity,
        };
        let mdev =
            MeteredUringDev::with_telemetry(self.dev.clone(), Arc::clone(&self.spare_telem), class);
        WindowedDev::new(mdev, base, len).map_err(|e| e.to_string())
    }

    fn metered_intent(&self, dev: UringDev, base: u64, len: u64) -> Result<Dev, String> {
        let mdev =
            MeteredUringDev::with_telemetry(dev, Arc::clone(&self.spare_telem), IoClass::Intent);
        WindowedDev::new(mdev, base, len).map_err(|e| e.to_string())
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

    async fn check_anchor_on<D: BlockDev>(&self, dev: &D) -> Result<(), String> {
        let anchor = probe_anchor(dev)
            .await
            .map_err(|e| format!("probe replacement device anchor: {e}"))?;
        let Some(a) = anchor else {
            return Ok(());
        };
        if a.array_guid == self.state.boot.array_guid {
            if a.disk_guid == self.old_guid {
                return Ok(());
            }
            if self.resuming && a.disk_guid == self.spare_guid {
                return Ok(());
            }
            let (doc, _) = self.state.config.current();
            if doc
                .replacements
                .iter()
                .any(|r| r.old == self.old_guid && r.new == a.disk_guid)
            {
                return Ok(());
            }
            // Reattaching the same physical device (`target_inode == old_inode`)
            // after an earlier cancelled reattach leaves the cancelled spare's
            // anchor GUID on disk; allow overwriting as long as it does not
            // match another member or another member's replacement.
            if self.self_replace
                && !doc
                    .members
                    .iter()
                    .any(|m| m.guid == a.disk_guid && m.guid != self.old_guid)
                && !doc
                    .replacements
                    .iter()
                    .any(|r| r.old != self.old_guid && r.new == a.disk_guid)
            {
                return Ok(());
            }
        }
        let whose = if a.array_guid == self.state.boot.array_guid {
            "another member of this pool"
        } else {
            "another pool"
        };
        Err(format!(
            "replacement device {} already carries a ferraid member anchor for {whose} \
             (array {}, disk {}); refusing to overwrite it. Wipe the disk explicitly first \
             if you really intend to reuse it.",
            self.spare_path, a.array_guid, a.disk_guid
        ))
    }

    async fn prep_and_swap(&self) -> Result<PreparedSpare, String> {
        self.check_target_failed().await?;

        let parity_intent_on_disk =
            self.role == MemberRole::Parity && self.state.boot.intent_log_dir.is_none();
        let req = SparePrepRequest {
            metadata_mode: self.metadata_mode,
            role: self.role,
            spare_path: self.spare_path_buf.clone(),
            dev_len: self.dev.len_bytes(),
            logical_bs: self.spare_logical_bs(),
            required_len: self.required_len,
            region_size: self.region_size,
            self_replace: self.self_replace,
            resuming: self.resuming,
            old_io_offset: self.old_member.io_offset,
            old_identity: self.old_member.identity.clone(),
            array_name: self.array_name.clone(),
            separate_meta_path: self.state.meta_path(self.old_guid),
            parity_intent_on_disk,
        };
        let layout = self
            .state
            .run_offload(move || prepare_spare_disk(&req))
            .await
            .map_err(|e| format!("offload spare prep failed: {e}"))??;

        let (member_dev, intent, prepared): (Dev, Option<IntentLog<Dev>>, PreparedSpare) =
            match layout {
                PreparedSpareLayout::GptSeparateMeta {
                    p2_path,
                    p2_file,
                    p2_len,
                    p2_align,
                    p2_geom,
                    io_offset,
                    identity,
                } => {
                    let p2_dev = UringDev::from_opened(
                        p2_file,
                        p2_len,
                        p2_align,
                        self.state.reactor.clone(),
                    );
                    self.check_anchor_on(&p2_dev).await?;
                    let intent = self
                        .prepare_gpt_parity_intent(
                            p2_dev.clone(),
                            0,
                            p2_geom.intent_window_len(),
                            false,
                        )
                        .await?;
                    write_member_anchor(
                        &p2_dev,
                        &p2_geom,
                        self.state.boot.array_guid,
                        self.spare_guid,
                        self.role,
                    )
                    .await
                    .map_err(|e| format!("write anchor: {e}"))?;
                    let member_dev = self.metered_payload(io_offset, self.required_len)?;
                    let prepared = PreparedSpare {
                        fanout_meta: Some((UringSlice::whole(p2_dev), p2_geom)),
                        new_tail_geom: Some(p2_geom),
                        new_identity: identity,
                        new_io_offset: io_offset,
                        meta_path: Some(p2_path),
                    };
                    (member_dev, intent, prepared)
                }
                PreparedSpareLayout::GptWholeDisk {
                    reused_existing,
                    p1_start,
                    p1_len: _,
                    p2_start,
                    p2_len,
                    p2_geom,
                    identity,
                } => {
                    let p2_win = WindowedDev::new(self.dev.clone(), p2_start, p2_len)
                        .map_err(|e| format!("member P2 window: {e}"))?;
                    if reused_existing {
                        self.check_anchor_on(&p2_win).await?;
                    }
                    let intent = self
                        .prepare_gpt_parity_intent(
                            self.dev.clone(),
                            p2_start,
                            p2_geom.intent_window_len(),
                            self.resuming,
                        )
                        .await?;
                    if !self.resuming {
                        write_member_anchor(
                            &p2_win,
                            &p2_geom,
                            self.state.boot.array_guid,
                            self.spare_guid,
                            self.role,
                        )
                        .await
                        .map_err(|e| format!("write anchor: {e}"))?;
                    }
                    let member_dev = self.metered_payload(p1_start, self.required_len)?;
                    let prepared = PreparedSpare {
                        fanout_meta: Some((
                            UringSlice::new(self.dev.clone(), p2_start, p2_len),
                            p2_geom,
                        )),
                        new_tail_geom: Some(p2_geom),
                        new_identity: Some(identity),
                        new_io_offset: 0,
                        meta_path: None,
                    };
                    (member_dev, intent, prepared)
                }
                PreparedSpareLayout::External {
                    payload_offset,
                    new_io_offset,
                    identity,
                } => {
                    let member_dev = self.metered_payload(payload_offset, self.required_len)?;
                    let intent = match self.dref {
                        DiskRef::Data(_) => None,
                        DiskRef::Parity(j) => {
                            let member_iparams = self.member_iparams();
                            Some(self.prepare_external_intent(j, &member_iparams).await?)
                        }
                    };
                    let prepared = PreparedSpare {
                        fanout_meta: None,
                        new_tail_geom: None,
                        new_identity: Some(identity),
                        new_io_offset,
                        meta_path: None,
                    };
                    (member_dev, intent, prepared)
                }
            };

        self.state.config.remove_replica(self.old_guid);
        if !self.resuming {
            self.state
                .commit_config(|m| {
                    m.replacements.retain(|r| r.old != self.old_guid);
                    m.replacements.push(ReplacementMeta {
                        old: self.old_guid,
                        new: self.spare_guid,
                        role: self.role,
                        cursor_granule: self.start_granule,
                    });
                })
                .await?;
        }

        if let Err(e) = self.state.core.replace_disk_at_cursor(
            self.dref,
            member_dev,
            intent,
            self.start_granule,
        ) {
            if !self.resuming
                && let Err(re) = self
                    .state
                    .commit_config(|m| m.replacements.retain(|r| r.new != self.spare_guid))
                    .await
            {
                log::error!(
                    "replace of {} rejected by the core AND the record rollback failed: {re}",
                    self.disk
                );
            }
            return Err(e.to_string());
        }

        // Bind the spare's atomic OS latency handle to this DiskRef slot so
        // live rebuild IOPS/latency surface immediately in `ferraid-obs`.
        self.state
            .dev_telemetry
            .borrow_mut()
            .insert(self.dref, Arc::clone(&self.spare_telem));

        Ok(prepared)
    }

    async fn prepare_external_intent(
        &self,
        parity_idx: u32,
        member_iparams: &IntentParams,
    ) -> Result<IntentLog<Dev>, String> {
        let meta_dir =
            self.state.boot.intent_log_dir.as_ref().ok_or_else(|| {
                "pool missing external intent_log_dir for parity replace".to_string()
            })?;
        let intent_path = external_intent_path(meta_dir, parity_idx as usize);
        let req_intent_len = member_iparams.device_len_required();
        let intent_path_bg = intent_path.clone();

        let (ifile, ilen, ialign) = self
            .state
            .run_offload(move || {
                ensure_external_intent_file(&intent_path_bg, req_intent_len)
                    .map_err(|e| format!("{e:#}"))?;
                UringDev::open_backing(&intent_path_bg)
                    .map_err(|e| format!("open {}: {e:#}", intent_path_bg.display()))
            })
            .await
            .map_err(|e| format!("offload external intent open failed: {e}"))??;

        let idev = UringDev::from_opened(ifile, ilen, ialign, self.state.reactor.clone());
        let win = self.metered_intent(idev, 0, ilen)?;
        format_parity_intent(win, member_iparams)
            .await
            .map_err(|e| format!("format external spare intent log: {e}"))
    }

    async fn prepare_gpt_parity_intent(
        &self,
        dev: UringDev,
        intent_start: u64,
        intent_len: u64,
        try_reopen: bool,
    ) -> Result<Option<IntentLog<Dev>>, String> {
        let DiskRef::Parity(j) = self.dref else {
            return Ok(None);
        };
        let member_iparams = self.member_iparams();
        let parity_intent_on_disk = self.state.boot.intent_log_dir.is_none();
        let log = if parity_intent_on_disk {
            if try_reopen {
                let open_win = self.metered_intent(dev.clone(), intent_start, intent_len)?;
                match open_parity_intent(
                    open_win,
                    self.state.boot.array_guid.uuid16(),
                    Some(&member_iparams),
                )
                .await
                .map_err(|e| format!("open resumed parity spare intent log: {e}"))?
                {
                    Some(existing) => existing,
                    None => {
                        let fmt_win = self.metered_intent(dev, intent_start, intent_len)?;
                        format_parity_intent(fmt_win, &member_iparams)
                            .await
                            .map_err(|e| format!("format parity spare intent log: {e}"))?
                    }
                }
            } else {
                let intent_win = self.metered_intent(dev, intent_start, intent_len)?;
                format_parity_intent(intent_win, &member_iparams)
                    .await
                    .map_err(|e| format!("format parity spare intent log: {e}"))?
            }
        } else {
            self.prepare_external_intent(j, &member_iparams).await?
        };
        Ok(Some(log))
    }

    async fn flush_and_checkpoint(&self, cursor: u64) {
        if let Err(e) = self.dev.flush().await {
            log::warn!(
                "rebuild checkpoint flush of {} at granule {cursor} failed: {e}",
                self.disk
            );
            return;
        }
        let spare_guid = self.spare_guid;
        match self
            .state
            .commit_config(|m| {
                if let Some(r) = m.replacements.iter_mut().find(|r| r.new == spare_guid) {
                    r.cursor_granule = cursor;
                }
            })
            .await
        {
            Ok(seqno) => {
                log::info!(
                    "persisted rebuild checkpoint for {} at granule {cursor} (config seqno {seqno})",
                    self.disk
                );
                self.state.publish_snapshot();
            }
            Err(e) => {
                log::warn!(
                    "rebuild checkpoint config commit for {} at granule {cursor} failed: {e}",
                    self.disk
                );
                self.state.publish_snapshot();
            }
        }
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

    /// Background rebuild driver: steps `ArrayCore::rebuild_step(16)` through
    /// the shared [`drive_step_job_with_hook`] loop and flushes + checkpoints
    /// `ReplacementMeta.cursor_granule` every `checkpoint_bytes` written or
    /// `checkpoint_interval` elapsed.
    async fn drive_rebuild(&self) -> StepJobOutcome<RebuildReport> {
        let last_ckpt = Cell::new((self.start_granule, Instant::now()));
        drive_step_job_with_hook(
            &self.state.jobs.rebuild,
            &self.state.shutdown_flag,
            || self.state.core.rebuild_step(16),
            || self.state.core.cancel_rebuild(),
            |r| LiveJobSnapshot::Rebuild(*r),
            |r| r.progress.done,
            |r| {
                let cursor = r.progress.cursor;
                let (prev_cursor, prev_at) = last_ckpt.get();
                let should_ckpt = cursor > prev_cursor
                    && (cursor
                        .saturating_sub(prev_cursor)
                        .saturating_mul(self.granule_size)
                        >= self.state.boot.rebuild_checkpoint_bytes
                        || prev_at.elapsed() >= self.state.boot.rebuild_checkpoint_interval);
                let last_ckpt = &last_ckpt;
                async move {
                    if should_ckpt {
                        self.flush_and_checkpoint(cursor).await;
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
    pub(crate) async fn run(self, on_accept: impl FnOnce(Result<(), String>)) {
        let prepared = match self.prep_and_swap().await {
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
        let outcome = self.drive_rebuild().await;
        let ReplaceJob {
            state,
            disk,
            old_guid,
            spare_guid,
            dev,
            spare_path,
            required_len,
            ..
        } = self;
        let dev_path = spare_path.clone();
        let spare_inode = dev.dev_inode();
        let (report, error, aborted) = match outcome {
            StepJobOutcome::Done(report) => {
                let add_res = if let Some((ref slice, geom)) = prepared.fanout_meta {
                    state.config.add_replica(spare_guid, slice, geom)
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
                    let new_tail_geom = prepared.new_tail_geom;
                    let new_identity = prepared.new_identity;
                    let new_io_offset = prepared.new_io_offset;
                    let commit = state
                        .commit_config(|m| {
                            if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == old_guid) {
                                mm.guid = spare_guid;
                                mm.state = MemberState::Ok;
                                mm.tail_geom = new_tail_geom;
                                mm.usable_bytes = required_len;
                                mm.io_offset = new_io_offset;
                                mm.identity = new_identity.clone();
                            }
                            m.replacements.retain(|r| r.new != spare_guid);
                        })
                        .await;
                    match commit {
                        Ok(seqno) => {
                            state.replace_member_runtime(
                                old_guid,
                                spare_guid,
                                spare_path,
                                prepared.meta_path,
                                spare_inode,
                            );
                            log::info!("rebuild of {disk} complete (config seqno {seqno})");
                            None
                        }
                        Err(e) => {
                            // If Phase 2 already committed `spare_guid` on at least
                            // one replica before returning a non-fatal error, keep
                            // runtime member metadata aligned with the refreshed cache.
                            if state.config.current().0.member(spare_guid).is_some() {
                                state.replace_member_runtime(
                                    old_guid,
                                    spare_guid,
                                    spare_path,
                                    prepared.meta_path,
                                    spare_inode,
                                );
                            } else {
                                state.config.remove_replica(spare_guid);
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
                // Drop spare fd and roll back ReplacementMeta via ConfigMirror.
                drop(dev);
                drop(prepared);
                if let Err(e) = state
                    .commit_config(|m| m.replacements.retain(|r| r.new != spare_guid))
                    .await
                {
                    log::error!(
                        "rebuild of {disk} cancelled but ReplacementMeta rollback failed: {e}"
                    );
                }
                log::info!("rebuild of {disk} cancelled; member remains failed");
                (
                    last.unwrap_or(fallback_report),
                    Some("rebuild cancelled".into()),
                    true,
                )
            }
            StepJobOutcome::Interrupted(last) => {
                drop(dev);
                drop(prepared);
                log::info!(
                    "rebuild of {disk} interrupted by shutdown; resumes from checkpoint on next start"
                );
                (
                    last.unwrap_or(fallback_report),
                    Some("rebuild interrupted by shutdown".into()),
                    true,
                )
            }
            StepJobOutcome::Failed(last, e) => {
                drop(dev);
                drop(prepared);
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
