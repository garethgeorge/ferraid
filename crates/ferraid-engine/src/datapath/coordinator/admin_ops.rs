//! Administrative mutations, stateless compare-and-swap plan checks,
//! cooperative background job control, and runtime member-failure
//! reconciliation on `ferraid-coord`.
//!
//! Blocking spare preflight and device-open syscalls run on `OffloadPool` so
//! admin commands never stall guest IO or `CoordMsg::Heartbeat`. Every state,
//! config, or job lifecycle transition publishes a fresh [`CoreStateSnapshot`]
//! BEFORE sending the RPC reply and emits a rare [`TransitionEvent`] to
//! `ferraid-obs`.

use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc;

use ferraid_core::array::{DiskHealth, OpKind, OpUnit, Progress, ScrubReport, VerifyReport};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{Guid, MemberRole, MemberState, MetadataMode};
use ferraid_proto::rpc::{
    ActionPlan, ConfirmFlags, ConflictReason, JobAction, PlanAction, RpcErrorCode,
};
use ferraid_proto::status::{
    EventKind, FailureReason, LiveJobSnapshot, ScrubSummary, Severity, VerifySummary,
};

use super::CoordState;
use super::boot::PendingResumeRebuild;
use super::jobs::{BackgroundJob, ScrubRunOutcome, VerifyRunOutcome, run_scrub, run_verify};
use super::mailbox::{CoordRpcError, ExecuteOutcome};
use super::replace::ReplaceJob;
use crate::datapath::io::uring_dev::UringDev;
use crate::storage::planner::{
    DerivedPlan, OnlinePoolContext, PlanVerifyError, derive_online_plan, verify_stateless_plan,
};
use crate::storage::pool_lock::{ensure_member_symlink, remove_member_symlink, validate_safe_name};

fn empty_scrub_report(total: u64) -> ScrubReport {
    ScrubReport {
        progress: Progress {
            kind: OpKind::Scrub,
            unit: OpUnit::Granules,
            cursor: 0,
            total,
            done: false,
        },
        clean: 0,
        repaired_parity: 0,
        repairs: Default::default(),
        aborted: false,
    }
}

fn empty_verify_report(total: u64) -> VerifyReport {
    VerifyReport {
        progress: Progress {
            kind: OpKind::Verify,
            unit: OpUnit::Granules,
            cursor: 0,
            total,
            done: false,
        },
        clean_granules: 0,
        mismatched_granules: 0,
        mismatches: Default::default(),
        aborted: false,
    }
}

impl CoordState {
    pub(super) fn on_disk_fail(
        self: &Rc<Self>,
        disk: String,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        if self.read_only {
            reply(Err("array is mounted read-only; `fail` is disabled".into()));
            return;
        }
        if self.recovery.running() {
            reply(Err("array is recovering".into()));
            return;
        }
        let (dref, guid, _role) = match self.config.resolve(&disk) {
            Ok(r) => r,
            Err(e) => {
                reply(Err(e));
                return;
            }
        };
        let member_name = self
            .config
            .current()
            .0
            .member(guid)
            .map(|m| m.name.clone())
            .unwrap_or(disk);
        self.core.fail_disk(dref);
        self.config.drop_from_fanout(guid);
        self.failure_reasons
            .borrow_mut()
            .insert(guid, FailureReason::AdminFail);
        self.check_state_transition();
        self.publish_core_snapshot();
        self.peek.record_transition(
            Severity::Warn,
            EventKind::DiskFailed {
                disk: member_name.clone(),
                reason: FailureReason::AdminFail,
                error: None,
            },
            true,
        );

        let state = Rc::clone(self);
        self.spawn(async move {
            let res = state
                .config
                .commit(|m| {
                    if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == guid) {
                        mm.state = MemberState::Failed;
                    }
                })
                .await;
            state.publish_core_snapshot();
            match res {
                Ok(seqno) => {
                    state.peek.record_transition(
                        Severity::Info,
                        EventKind::FailurePersisted {
                            disk: member_name,
                            seqno,
                        },
                        true,
                    );
                    reply(Ok(()));
                }
                Err(e) => reply(Err(e)),
            }
        });
    }

    pub(super) fn on_replace(
        self: &Rc<Self>,
        disk: String,
        path: PathBuf,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        if self.read_only {
            reply(Err(
                "array is mounted read-only; `replace` is disabled".into()
            ));
            return;
        }
        if self.recovery.running() {
            reply(Err("array is recovering".into()));
            return;
        }
        if !self.rebuild.try_begin() {
            reply(Err("a replace/rebuild is already running".into()));
            return;
        }
        let resolved = match self.config.resolve(&disk) {
            Ok(r) => r,
            Err(e) => {
                self.rebuild.abort();
                reply(Err(e));
                return;
            }
        };
        self.spawn_replace_with_offloaded_prep(disk, resolved, path, reply);
    }

    pub(super) fn on_disk_reattach(
        self: &Rc<Self>,
        disk: String,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        if self.read_only {
            reply(Err(
                "array is mounted read-only; `reattach` is disabled".into()
            ));
            return;
        }
        if self.recovery.running() {
            reply(Err("array is recovering".into()));
            return;
        }
        if !self.rebuild.try_begin() {
            reply(Err("a replace/rebuild is already running".into()));
            return;
        }
        let resolved = match self.config.resolve(&disk) {
            Ok(r) => r,
            Err(e) => {
                self.rebuild.abort();
                reply(Err(e));
                return;
            }
        };
        let path = match self.recorded_dev_path(&disk) {
            Ok(p) => p,
            Err(e) => {
                self.rebuild.abort();
                reply(Err(e));
                return;
            }
        };
        self.spawn_replace_with_offloaded_prep(disk, resolved, path, reply);
    }

    /// Offload blocking spare preflight, `stat`, and backing-device open +
    /// `flock` onto `OffloadPool`, then drive [`ReplaceJob::run`] cleanly on
    /// the coordinator executor.
    fn spawn_replace_with_offloaded_prep(
        self: &Rc<Self>,
        disk: String,
        resolved: (DiskRef, Guid, MemberRole),
        path: PathBuf,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        let state = Rc::clone(self);
        self.spawn(async move {
            let (_dref, old_guid, role) = resolved;
            let (doc, _) = state.config.current();
            let metadata_mode = doc.metadata_mode;
            let old_inode = state.config.dev_inode(old_guid);
            let path_bg = path.clone();

            let open_res = state
                .run_offload(move || {
                    let target_inode = std::fs::metadata(&path_bg)
                        .ok()
                        .map(|md| (md.dev(), md.ino()));
                    let self_replace = target_inode.is_some() && target_inode == old_inode;

                    if !self_replace && metadata_mode != MetadataMode::TailAll {
                        let target_role = match role {
                            MemberRole::Data => crate::storage::preflight::TargetRole::DataReplace,
                            MemberRole::Parity => crate::storage::preflight::TargetRole::Parity,
                        };
                        let pf_opts = crate::storage::preflight::PreflightOpts {
                            off_array: metadata_mode == MetadataMode::OffArray,
                            ..Default::default()
                        };
                        crate::storage::preflight::preflight_check_target(
                            &path_bg,
                            target_role,
                            pf_opts,
                        )
                        .map_err(|e| format!("{e:#}"))?;
                    }

                    let (file, len, io_align) = UringDev::open_backing(&path_bg, !self_replace)
                        .map_err(|e| format!("{e:#}"))?;
                    let spare_guid = crate::storage::member_format::generate_guid()
                        .map_err(|e| format!("{e:#}"))?;
                    Ok::<_, String>((file, len, io_align, spare_guid, self_replace))
                })
                .await
                .map_err(|e| format!("offload spare preflight failed: {e}"));

            let (file, len, io_align, spare_guid, self_replace) = match open_res {
                Ok(Ok(v)) => v,
                Ok(Err(e)) | Err(e) => {
                    state.rebuild.abort();
                    reply(Err(e));
                    return;
                }
            };

            let dev = UringDev::from_opened(file, len, io_align, state.reactor.clone());
            let spare_path = path.display().to_string();
            let job = match ReplaceJob::new(
                Rc::clone(&state),
                disk,
                resolved,
                spare_guid,
                dev,
                path,
                spare_path,
                self_replace,
            ) {
                Ok(j) => j,
                Err(e) => {
                    state.rebuild.abort();
                    reply(Err(e));
                    return;
                }
            };
            job.run(reply).await;
        });
    }

    pub(super) fn start_resumed_rebuild(self: &Rc<Self>, plan: PendingResumeRebuild) {
        if self.read_only || self.shutdown_flag.get() {
            return;
        }
        if !self.rebuild.try_begin() {
            log::warn!(
                "skipping boot resume rebuild for {}: another rebuild is already running",
                plan.member_name
            );
            return;
        }
        let state = Rc::clone(self);
        self.spawn(async move {
            let spare_path = plan.spare_path.clone();
            let open_res = state
                .run_offload(move || {
                    UringDev::open_backing(&spare_path, true).map_err(|e| format!("{e:#}"))
                })
                .await
                .map_err(|e| format!("{e}"));
            let (file, len, io_align) = match open_res {
                Ok(Ok(v)) => v,
                Ok(Err(e)) | Err(e) => {
                    state.rebuild.abort();
                    log::error!(
                        "could not open resumed rebuild spare {} for {}: {e}",
                        plan.spare_path.display(),
                        plan.member_name
                    );
                    return;
                }
            };
            let dev = UringDev::from_opened(file, len, io_align, state.reactor.clone());
            let job = match ReplaceJob::new_resumed(Rc::clone(&state), &plan, dev) {
                Ok(j) => j,
                Err(e) => {
                    state.rebuild.abort();
                    log::error!(
                        "could not initialize resumed rebuild for {}: {e}",
                        plan.member_name
                    );
                    return;
                }
            };
            log::info!(
                "resuming checkpointed rebuild for {} from granule {} onto {}",
                plan.member_name,
                plan.cursor_granule,
                plan.spare_path.display()
            );
            let disk_name = plan.member_name;
            job.run(move |res| {
                if let Err(e) = res {
                    log::error!("resumed rebuild of {disk_name} failed to start: {e}");
                }
            })
            .await;
        });
    }

    fn recorded_dev_path(&self, disk: &str) -> Result<PathBuf, String> {
        let (_dref, guid, _role) = self.config.resolve(disk)?;
        self.config
            .dev_path(guid)
            .map(PathBuf::from)
            .ok_or_else(|| {
                format!(
                    "member '{disk}' has no recorded device path (it was assembled with a \
                     stand-in for the missing disk); use `replace` with an explicit device"
                )
            })
    }

    pub(super) fn on_scrub(
        self: &Rc<Self>,
        verify_only: bool,
        done: mpsc::Sender<Result<OpKind, CoordRpcError>>,
    ) {
        if !verify_only && self.read_only {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is mounted read-only; `scrub` is disabled",
            )));
            return;
        }
        if self.recovery.running() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is recovering",
            )));
            return;
        }

        if verify_only {
            if self.scrub.running() {
                let _ = done.send(Err(CoordRpcError::err(
                    RpcErrorCode::AlreadyRunning,
                    "a scrub is already running",
                )));
                return;
            }
            if !self.verify.try_begin() {
                let _ = done.send(Err(CoordRpcError::err(
                    RpcErrorCode::AlreadyRunning,
                    "a verify sweep is already running",
                )));
                return;
            }
            if self
                .core
                .health()
                .iter()
                .any(|&(_, h)| h != DiskHealth::Healthy)
            {
                self.verify.abort();
                let _ = done.send(Err(CoordRpcError::err(
                    RpcErrorCode::InvalidState,
                    "verify requires a healthy array (rebuild first)",
                )));
                return;
            }
            let total = self.scrub_total_granules;
            self.verify
                .publish_snapshot(LiveJobSnapshot::Verify(empty_verify_report(total)));
            self.publish_core_snapshot();
            self.peek.record_transition(
                Severity::Info,
                EventKind::JobStarted { op: OpKind::Verify },
                true,
            );
            let _ = done.send(Ok(OpKind::Verify));

            let state = Rc::clone(self);
            self.spawn(async move {
                let peek_mm = state.peek.clone();
                let (report, error, aborted) = match run_verify(
                    &state.core,
                    &state.verify,
                    &state.shutdown_flag,
                    |granule| {
                        peek_mm.record_transition(
                            Severity::Warn,
                            EventKind::VerifyMismatch { granule },
                            false,
                        );
                    },
                )
                .await
                {
                    VerifyRunOutcome::Done(report) => {
                        log::info!("verify complete: {report:?}");
                        (report, None, false)
                    }
                    VerifyRunOutcome::Cancelled(last) => {
                        log::info!("verify cancelled");
                        let mut rep = last.unwrap_or_else(|| empty_verify_report(total));
                        rep.aborted = true;
                        (rep, None, true)
                    }
                    VerifyRunOutcome::Interrupted(last) => {
                        log::info!("verify interrupted by shutdown");
                        let mut rep = last.unwrap_or_else(|| empty_verify_report(total));
                        rep.aborted = true;
                        (rep, Some("verify interrupted by shutdown".into()), true)
                    }
                    VerifyRunOutcome::Failed(last, e) => {
                        log::error!("verify failed: {e}");
                        (
                            last.unwrap_or_else(|| empty_verify_report(total)),
                            Some(e.to_string()),
                            false,
                        )
                    }
                };
                let event_err = if aborted { None } else { error.clone() };
                state.verify.finish(Some(VerifySummary {
                    report,
                    duration_ms: state.verify.elapsed_ms(),
                    error,
                }));
                state.check_state_transition();
                state.publish_core_snapshot();
                state.peek.record_transition(
                    if event_err.is_some() {
                        Severity::Error
                    } else if aborted {
                        Severity::Warn
                    } else {
                        Severity::Info
                    },
                    EventKind::JobFinished {
                        op: OpKind::Verify,
                        error: event_err,
                        aborted,
                    },
                    true,
                );
            });
            return;
        }

        if self.verify.running() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::AlreadyRunning,
                "a verify sweep is already running",
            )));
            return;
        }
        if !self.scrub.try_begin() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::AlreadyRunning,
                "a scrub is already running",
            )));
            return;
        }
        if self
            .core
            .health()
            .iter()
            .any(|&(_, h)| h != DiskHealth::Healthy)
        {
            self.scrub.abort();
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "scrub requires a healthy array (rebuild first)",
            )));
            return;
        }
        let total = self.scrub_total_granules;
        self.scrub
            .publish_snapshot(LiveJobSnapshot::Scrub(empty_scrub_report(total)));
        self.publish_core_snapshot();
        self.peek.record_transition(
            Severity::Info,
            EventKind::JobStarted { op: OpKind::Scrub },
            true,
        );
        let _ = done.send(Ok(OpKind::Scrub));

        let state = Rc::clone(self);
        self.spawn(async move {
            let peek_rep = state.peek.clone();
            let (report, error, aborted) =
                match run_scrub(&state.core, &state.scrub, &state.shutdown_flag, |granule| {
                    peek_rep.record_transition(
                        Severity::Warn,
                        EventKind::ScrubRepaired { granule },
                        false,
                    );
                })
                .await
                {
                    ScrubRunOutcome::Done(report) => {
                        log::info!("scrub complete: {report:?}");
                        (report, None, false)
                    }
                    ScrubRunOutcome::Cancelled(last) => {
                        log::info!("scrub cancelled");
                        let mut rep = last.unwrap_or_else(|| empty_scrub_report(total));
                        rep.aborted = true;
                        (rep, None, true)
                    }
                    ScrubRunOutcome::Interrupted(last) => {
                        log::info!("scrub interrupted by shutdown");
                        let mut rep = last.unwrap_or_else(|| empty_scrub_report(total));
                        rep.aborted = true;
                        (rep, Some("scrub interrupted by shutdown".into()), true)
                    }
                    ScrubRunOutcome::Failed(last, e) => {
                        log::error!("scrub failed: {e}");
                        (
                            last.unwrap_or_else(|| empty_scrub_report(total)),
                            Some(e.to_string()),
                            false,
                        )
                    }
                };
            let event_err = if aborted { None } else { error.clone() };
            state.scrub.finish(Some(ScrubSummary {
                report,
                duration_ms: state.scrub.elapsed_ms(),
                error,
            }));
            state.check_state_transition();
            state.publish_core_snapshot();
            state.peek.record_transition(
                if event_err.is_some() {
                    Severity::Error
                } else if aborted {
                    Severity::Warn
                } else {
                    Severity::Info
                },
                EventKind::JobFinished {
                    op: OpKind::Scrub,
                    error: event_err,
                    aborted,
                },
                true,
            );
        });
    }

    pub(super) fn on_job_control(
        &self,
        op: OpKind,
        action: JobAction,
        done: mpsc::Sender<Result<(), CoordRpcError>>,
    ) {
        let res = match op {
            OpKind::Recovery | OpKind::IdleClear => Err(CoordRpcError::err(
                RpcErrorCode::InvalidRequest,
                format!("{} cannot be paused or cancelled", op.name()),
            )),
            OpKind::Scrub => self.apply_job_control(op, action, &self.scrub),
            OpKind::Verify => self.apply_job_control(op, action, &self.verify),
            OpKind::Rebuild => self.apply_job_control(op, action, &self.rebuild),
        };
        if res.is_ok() {
            self.publish_core_snapshot();
        }
        let _ = done.send(res);
    }

    fn apply_job_control<O>(
        &self,
        op: OpKind,
        action: JobAction,
        job: &BackgroundJob<O>,
    ) -> Result<(), CoordRpcError> {
        if !job.running() {
            return Err(CoordRpcError::err(
                RpcErrorCode::NotFound,
                format!("no {} job is currently running", op.name()),
            ));
        }
        match action {
            JobAction::Pause => {
                if job.request_pause() {
                    self.peek
                        .record_transition(Severity::Info, EventKind::JobPaused { op }, true);
                    Ok(())
                } else {
                    Err(CoordRpcError::err(
                        RpcErrorCode::InvalidState,
                        format!("{} job is already paused or cancelling", op.name()),
                    ))
                }
            }
            JobAction::Resume => {
                if job.request_resume() {
                    self.peek
                        .record_transition(Severity::Info, EventKind::JobResumed { op }, true);
                    Ok(())
                } else {
                    Err(CoordRpcError::err(
                        RpcErrorCode::InvalidState,
                        format!("{} job is not paused", op.name()),
                    ))
                }
            }
            JobAction::Cancel => {
                if job.request_cancel() {
                    Ok(())
                } else {
                    Err(CoordRpcError::err(
                        RpcErrorCode::InvalidRequest,
                        format!("{} job is not cancellable", op.name()),
                    ))
                }
            }
        }
    }

    pub(super) fn on_disk_rename(
        self: &Rc<Self>,
        disk: String,
        new_name: String,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        if self.read_only {
            reply(Err(
                "array is mounted read-only; `disk rename` is disabled".into()
            ));
            return;
        }
        if self.recovery.running() {
            reply(Err("array is recovering".into()));
            return;
        }
        if let Err(e) = validate_safe_name(&new_name) {
            reply(Err(format!("{e:#}")));
            return;
        }
        let (dref, guid, role) = match self.config.resolve(&disk) {
            Ok(r) => r,
            Err(e) => {
                reply(Err(e));
                return;
            }
        };
        let (doc, _) = self.config.current();
        if doc
            .members
            .iter()
            .any(|m| m.guid != guid && m.name == new_name)
        {
            reply(Err(format!("member name '{new_name}' is already in use")));
            return;
        }
        let old_name = doc
            .member(guid)
            .map(|m| m.name.clone())
            .unwrap_or_else(|| disk.clone());
        if old_name == new_name {
            reply(Ok(()));
            return;
        }
        let state = Rc::clone(self);
        self.spawn(async move {
            let new_name_commit = new_name.clone();
            let res = state
                .config
                .commit(|m| {
                    if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == guid) {
                        mm.name = new_name_commit.clone();
                    }
                })
                .await;
            match res {
                Ok(seqno) => {
                    log::info!("renamed disk '{old_name}' -> '{new_name}' (config seqno {seqno})");
                    let pool_name = state.config.current().0.array_name;
                    if role == MemberRole::Data
                        && let DiskRef::Data(idx) = dref
                    {
                        let bdev_path_opt = {
                            let mut vdevs = state.attached_vdevs.borrow_mut();
                            if let Some(v) = vdevs.get_mut(idx as usize) {
                                v.name = new_name.clone();
                                Some(PathBuf::from(&v.bdev_path))
                            } else {
                                None
                            }
                        };
                        if let (Some(base), Some(bdev_path)) =
                            (state.symlink_base_dir.clone(), bdev_path_opt)
                        {
                            let old_n = old_name.clone();
                            let new_n = new_name.clone();
                            let link_res = state
                                .run_offload(move || {
                                    let link = ensure_member_symlink(
                                        &base, &pool_name, &new_n, &bdev_path,
                                    )
                                    .map_err(|e| format!("{e:#}"))?;
                                    if let Err(e) = remove_member_symlink(&base, &pool_name, &old_n)
                                    {
                                        log::warn!("remove old symlink {old_n} failed: {e:#}");
                                    }
                                    Ok::<_, String>(link)
                                })
                                .await;
                            match link_res {
                                Ok(Ok(new_link)) => {
                                    if let Some(v) =
                                        state.attached_vdevs.borrow_mut().get_mut(idx as usize)
                                    {
                                        v.symlink_path = Some(new_link.display().to_string());
                                    }
                                }
                                Ok(Err(e)) => {
                                    log::warn!(
                                        "update member symlink {old_name} -> {new_name} failed: {e}"
                                    );
                                }
                                Err(e) => {
                                    log::warn!(
                                        "offload symlink {old_name} -> {new_name} failed: {e}"
                                    );
                                }
                            }
                        }
                    }
                    state.publish_core_snapshot();
                    state.peek.notify_snapshot_changed();
                    reply(Ok(()));
                }
                Err(e) => {
                    state.publish_core_snapshot();
                    reply(Err(e));
                }
            }
        });
    }

    fn derive_live_plan(&self, action: &PlanAction) -> Result<DerivedPlan, CoordRpcError> {
        if self.read_only {
            return Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is mounted read-only; mutations are disabled",
            ));
        }
        if self.recovery.running() {
            return Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is recovering",
            ));
        }
        if !action.is_online() {
            return Err(CoordRpcError::err(
                RpcErrorCode::InvalidRequest,
                "offline actions cannot be planned or executed on pool.sock",
            ));
        }

        let (doc, seqno) = self.config.current();
        let target_disk_spec = match action {
            PlanAction::DiskFail { disk }
            | PlanAction::DiskReplace { disk, .. }
            | PlanAction::DiskReattach { disk }
            | PlanAction::DiskRename { disk, .. } => Some(disk.as_str()),
            _ => None,
        };

        let target_member = if let Some(spec) = target_disk_spec {
            match self.config.resolve(spec) {
                Ok((_dref, guid, role)) => {
                    let name = doc
                        .member(guid)
                        .map(|m| m.name.clone())
                        .unwrap_or_else(|| spec.to_string());
                    let rec_path = self.config.dev_path(guid).map(PathBuf::from);
                    if let PlanAction::DiskRename { new_name, .. } = action
                        && doc
                            .members
                            .iter()
                            .any(|m| m.guid != guid && m.name == *new_name)
                    {
                        return Err(CoordRpcError::err(
                            RpcErrorCode::InvalidRequest,
                            format!("member name '{new_name}' is already in use"),
                        ));
                    }
                    Some((name, role, rec_path))
                }
                Err(e) => return Err(CoordRpcError::err(RpcErrorCode::NotFound, e)),
            }
        } else {
            None
        };

        let health = self.core.health();
        let healthy_parity_count = health
            .iter()
            .filter(|&&(d, h)| matches!(d, DiskRef::Parity(_)) && h == DiskHealth::Healthy)
            .count() as u32;
        let degraded_member_count = health
            .iter()
            .filter(|&&(_, h)| h != DiskHealth::Healthy)
            .count() as u32;

        let ctx = OnlinePoolContext {
            pool_name: &doc.array_name,
            pool_guid: doc.array_guid,
            config_seqno: seqno,
            parity_cover: self.parity_cover,
            healthy_parity_count,
            degraded_member_count,
            target_member,
        };

        derive_online_plan(action, &ctx)
            .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidRequest, e))
    }

    pub(super) fn on_preview_plan(
        &self,
        action: PlanAction,
        done: mpsc::Sender<Result<ActionPlan, CoordRpcError>>,
    ) {
        let _ = done.send(self.derive_live_plan(&action).map(|d| d.plan));
    }

    pub(super) fn on_execute(
        self: &Rc<Self>,
        action: PlanAction,
        expected_fingerprint: String,
        expected_seqno: u64,
        confirm: ConfirmFlags,
        done: mpsc::Sender<Result<ExecuteOutcome, CoordRpcError>>,
    ) {
        if self.read_only {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is mounted read-only; mutations are disabled",
            )));
            return;
        }
        if self.recovery.running() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is recovering",
            )));
            return;
        }
        if !action.is_online() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidRequest,
                "offline actions cannot execute on pool.sock",
            )));
            return;
        }

        // Check config_seqno before member resolution so a concurrent rename
        // or topology change reliably reports StalePlan rather than NotFound.
        let (_doc, live_seqno) = self.config.current();
        if live_seqno != expected_seqno {
            let _ = done.send(Err(CoordRpcError::Conflict(ConflictReason::StalePlan {
                expected: format!("{expected_fingerprint} (seqno {expected_seqno})"),
                current: format!("seqno {live_seqno}"),
            })));
            return;
        }

        let derived = match self.derive_live_plan(&action) {
            Ok(d) => d,
            Err(err) => {
                let _ = done.send(Err(err));
                return;
            }
        };

        if let Err(err) = verify_stateless_plan(
            &derived.plan,
            &expected_fingerprint,
            expected_seqno,
            &confirm,
        ) {
            let rpc_err = match err {
                PlanVerifyError::Stale(reason) => CoordRpcError::Conflict(reason),
                PlanVerifyError::MissingConfirmation(msg) => {
                    CoordRpcError::err(RpcErrorCode::InvalidRequest, msg)
                }
            };
            let _ = done.send(Err(rpc_err));
            return;
        }

        match action {
            PlanAction::DiskRename { disk, new_name } => {
                self.on_disk_rename(disk, new_name, move |res| {
                    let _ = done.send(
                        res.map(|()| ExecuteOutcome::Ok)
                            .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
            PlanAction::DiskFail { disk } => {
                self.on_disk_fail(disk, move |res| {
                    let _ = done.send(
                        res.map(|()| ExecuteOutcome::Ok)
                            .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
            PlanAction::DiskReplace { disk, new_dev } => {
                self.on_replace(disk, PathBuf::from(new_dev), move |res| {
                    let _ = done.send(
                        res.map(|()| ExecuteOutcome::Accepted {
                            job: Some(OpKind::Rebuild),
                        })
                        .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
            PlanAction::DiskReattach { disk } => {
                self.on_disk_reattach(disk, move |res| {
                    let _ = done.send(
                        res.map(|()| ExecuteOutcome::Accepted {
                            job: Some(OpKind::Rebuild),
                        })
                        .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
            _ => {
                let _ = done.send(Err(CoordRpcError::err(
                    RpcErrorCode::InvalidRequest,
                    "offline action cannot execute on pool.sock",
                )));
            }
        }
    }

    /// Reconcile runtime disk failures detected by `ArrayCore` into durable
    /// `ConfigMirror` `MemberState::Failed` entries.
    pub(super) fn reconcile_failed_members(self: &Rc<Self>) {
        if self.config.commit_in_flight() {
            return;
        }
        let health = self.core.health();
        let disk_metrics = self.core.disk_metrics();
        let stale: Vec<(Guid, String, Option<String>)> = self
            .config
            .member_statuses()
            .into_iter()
            .filter(|m| {
                m.state == MemberState::Ok
                    && health
                        .iter()
                        .any(|&(d, h)| d == m.dref && h == DiskHealth::Failed)
            })
            .map(|m| {
                let err_str = disk_metrics
                    .iter()
                    .find(|&&(d, _)| d == m.dref)
                    .and_then(|&(_, mm)| mm.last_error)
                    .map(|ce| format!("{ce:?}"));
                (m.guid, m.name, err_str)
            })
            .collect();
        if stale.is_empty() {
            return;
        }
        for (g, name, err_str) in &stale {
            self.config.drop_from_fanout(*g);
            let mut reasons = self.failure_reasons.borrow_mut();
            if !reasons.contains_key(g) {
                reasons.insert(*g, FailureReason::IoError);
                drop(reasons);
                self.peek.record_transition(
                    Severity::Error,
                    EventKind::DiskFailed {
                        disk: name.clone(),
                        reason: FailureReason::IoError,
                        error: err_str.clone(),
                    },
                    true,
                );
            }
        }
        let stale_guids: Vec<Guid> = stale.into_iter().map(|(g, _, _)| g).collect();
        let state = Rc::clone(self);
        self.spawn(async move {
            let (doc, _) = state.config.current();
            let stale: Vec<Guid> = stale_guids
                .into_iter()
                .filter(|g| {
                    doc.members
                        .iter()
                        .any(|m| m.guid == *g && m.state == MemberState::Ok)
                })
                .collect();
            if stale.is_empty() {
                return;
            }
            let named: Vec<String> = doc
                .members
                .iter()
                .filter(|m| stale.contains(&m.guid))
                .map(|m| m.name.clone())
                .collect();
            let res = state
                .config
                .commit(|m| {
                    for g in &stale {
                        if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == *g) {
                            mm.state = MemberState::Failed;
                        }
                    }
                })
                .await;
            state.publish_core_snapshot();
            match res {
                Ok(seqno) => {
                    log::warn!(
                        "persisted runtime failure of member(s) {named:?} to the config \
                         (seqno {seqno})"
                    );
                    for disk in named {
                        state.peek.record_transition(
                            Severity::Info,
                            EventKind::FailurePersisted { disk, seqno },
                            true,
                        );
                    }
                }
                Err(e) => log::warn!(
                    "could not persist runtime failure of member(s) {named:?}: {e} \
                     (retrying on the next tick)"
                ),
            }
        });
    }
}
