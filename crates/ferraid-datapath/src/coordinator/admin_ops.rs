//! Administrative mutations, stateless compare-and-swap plan checks,
//! cooperative background job control, and runtime member-failure
//! reconciliation on `ferraid-coord`.
//!
//! Blocking spare preflight, device-open syscalls, and `Execute` device
//! probing run off-loop via `smol::unblock` so admin commands never stall guest
//! IO or `CoordMsg::Heartbeat`. `PreviewPlan` reads directly from the latest
//! published [`CoreSnapshot`] without touching `ferraid-coord`'s mailbox. Every
//! state, config, or job lifecycle transition publishes a fresh
//! [`CoreSnapshot`] BEFORE sending the RPC reply and emits an [`ArrayEvent`] to
//! [`PeekHandle`].

use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use ferraid_core::array::{DiskHealth, OpKind, OpUnit, Progress, ScrubReport, VerifyReport};
use ferraid_core::disk::CoreDiskError;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{Guid, MemberRole, MemberState, PayloadPartUuid};
use ferraid_proto::rpc::{
    ActionPlan, ConfirmFlags, ConflictReason, JobAction, PlanAction, RpcErrorCode,
};
use ferraid_proto::status::{
    CompletedJob, EventKind, FailureReason, JobOutcome, JobTerminalState, LiveJobSnapshot, Severity,
};

use super::CoordState;
use super::boot::MatchedResumeSpare;
use super::jobs::{
    BackgroundJob, JobRegistry, StepJobOutcome, drive_step_job_with_hook, now_unix_ms,
};
use super::mailbox::{AuthorizedAction, CoordRpcError, ExecuteOutcome, wake_doorbell};
use super::peek::CoreSnapshot;
use super::replace::{ReplaceJob, ReplaceParams};
use crate::disk::device::{ReadWrite, open_exclusive_backing};
use crate::disk::planner::{
    OnlinePoolContext, PlanError, derive_online_plan, derive_online_plan_with_probed,
    probe_device_from_locked, verify_stateless_plan,
};
use crate::disk::preflight::{
    PreflightOpts, TargetRole, VerifiedTarget, preflight_locked_backing,
    preflight_locked_with_signatures,
};

#[derive(Clone, Copy)]
enum SweepKind {
    Scrub,
    Verify,
}

impl SweepKind {
    fn op(self) -> OpKind {
        match self {
            Self::Scrub => OpKind::Scrub,
            Self::Verify => OpKind::Verify,
        }
    }

    fn job(self, jobs: &JobRegistry) -> &BackgroundJob {
        match self {
            Self::Scrub => &jobs.scrub,
            Self::Verify => &jobs.verify,
        }
    }

    fn other_running(self, jobs: &JobRegistry) -> bool {
        match self {
            Self::Scrub => jobs.verify.running(),
            Self::Verify => jobs.scrub.running(),
        }
    }

    fn self_running_msg(self) -> &'static str {
        match self {
            Self::Scrub => "a scrub is already running",
            Self::Verify => "a verify sweep is already running",
        }
    }

    fn other_running_msg(self) -> &'static str {
        match self {
            Self::Scrub => "a verify sweep is already running",
            Self::Verify => "a scrub is already running",
        }
    }

    fn empty_snapshot(self, total: u64) -> LiveJobSnapshot {
        match self {
            Self::Scrub => LiveJobSnapshot::Scrub(empty_scrub_report(total)),
            Self::Verify => LiveJobSnapshot::Verify(empty_verify_report(total)),
        }
    }
}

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

fn resolve_sweep_outcome<R: std::fmt::Debug>(
    label: &str,
    outcome: StepJobOutcome<R>,
    empty: impl FnOnce() -> R,
    mark_aborted: impl FnOnce(&mut R),
    to_outcome: impl FnOnce(R) -> JobOutcome,
) -> (JobOutcome, JobTerminalState) {
    let (report, terminal) = match outcome {
        StepJobOutcome::Done(report) => {
            log::info!("{label} complete: {report:?}");
            (report, JobTerminalState::Succeeded)
        }
        StepJobOutcome::Cancelled(last) => {
            log::info!("{label} cancelled");
            let mut rep = last.unwrap_or_else(empty);
            mark_aborted(&mut rep);
            (rep, JobTerminalState::Cancelled)
        }
        StepJobOutcome::Interrupted(last) => {
            log::info!("{label} interrupted by shutdown");
            let mut rep = last.unwrap_or_else(empty);
            mark_aborted(&mut rep);
            (rep, JobTerminalState::Interrupted)
        }
        StepJobOutcome::Failed(last, e) => {
            log::error!("{label} failed: {e}");
            (
                last.unwrap_or_else(empty),
                JobTerminalState::Failed {
                    message: e.to_string(),
                },
            )
        }
    };
    (to_outcome(report), terminal)
}

impl CoordState {
    /// Single unified entry point for authorized online disk mutations
    /// (`DiskFail`, `DiskReplace`, `DiskReattach`), reached both from stateless
    /// `Execute` verification and from direct internal `CoordHandle` wrappers.
    pub(super) fn dispatch_authorized_action(
        self: &Rc<Self>,
        action: AuthorizedAction,
        done: mpsc::Sender<Result<ExecuteOutcome, CoordRpcError>>,
    ) {
        match action {
            AuthorizedAction::DiskFail { disk } => {
                self.on_disk_fail(disk, move |res| {
                    let _ = done.send(
                        res.map(|()| ExecuteOutcome::Ok)
                            .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
            AuthorizedAction::DiskReplace { disk, path, force } => {
                self.on_replace(disk, path, force, move |res| {
                    let _ = done.send(
                        res.map(|()| ExecuteOutcome::Accepted {
                            job: Some(OpKind::Rebuild),
                        })
                        .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
            AuthorizedAction::DiskReattach { disk } => {
                self.on_disk_reattach(disk, move |res| {
                    let _ = done.send(
                        res.map(|()| ExecuteOutcome::Accepted {
                            job: Some(OpKind::Rebuild),
                        })
                        .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
        }
    }

    fn begin_online_mutation(&self, op: &str, claim_rebuild: bool) -> Result<(), String> {
        if self.boot.read_only {
            return Err(format!("array is mounted read-only; `{op}` is disabled"));
        }
        if self.jobs.recovery.running() {
            return Err("array is recovering".into());
        }
        if claim_rebuild && !self.jobs.rebuild.try_begin() {
            return Err("a replace/rebuild is already running".into());
        }
        Ok(())
    }

    fn on_disk_fail(
        self: &Rc<Self>,
        disk: String,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        if let Err(e) = self.begin_online_mutation("fail", false) {
            reply(Err(e));
            return;
        }
        let (dref, guid, _role) = match self.resolve(&disk) {
            Ok(r) => r,
            Err(e) => {
                reply(Err(e));
                return;
            }
        };
        let member_name = ferraid_core::meta::PayloadPartUuid::try_new(guid)
            .and_then(|p| {
                let doc = self.config.current().0;
                doc.member(p).map(|m| m.label())
            })
            .unwrap_or(disk);
        self.core.fail_disk(dref);
        self.set_failure_reason(guid, FailureReason::AdminFail);
        self.sync_array_state();
        self.publish_snapshot();
        self.peek.emit_event(
            Severity::Warn,
            EventKind::DiskFailed {
                disk: member_name,
                reason: FailureReason::AdminFail,
                error: None,
            },
        );

        let state = Rc::clone(self);
        self.spawn(async move {
            let res = match state.persist_failed_members(vec![guid], false).await {
                Ok(_) => Ok(()),
                Err((_, e)) => {
                    state.transitions.set_pending_failure_persist(true);
                    Err(e)
                }
            };
            reply(res);
        });
    }

    fn on_replace(
        self: &Rc<Self>,
        disk: String,
        path: PathBuf,
        force: bool,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        self.on_replace_with_preverified(disk, path, force, None, reply);
    }

    fn on_replace_with_preverified(
        self: &Rc<Self>,
        disk: String,
        path: PathBuf,
        force: bool,
        pre_verified: Option<VerifiedTarget<ReadWrite>>,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        if let Err(e) = self.begin_online_mutation("replace", true) {
            reply(Err(e));
            return;
        }
        let resolved = match self.resolve(&disk) {
            Ok(r) => r,
            Err(e) => {
                self.jobs.rebuild.abort();
                reply(Err(e));
                return;
            }
        };
        self.spawn_replace_with_offloaded_prep(
            disk,
            resolved,
            path,
            force,
            false,
            pre_verified,
            reply,
        );
    }

    fn on_disk_reattach(
        self: &Rc<Self>,
        disk: String,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        if let Err(e) = self.begin_online_mutation("reattach", true) {
            reply(Err(e));
            return;
        }
        let resolved = match self.resolve(&disk) {
            Ok(r) => r,
            Err(e) => {
                self.jobs.rebuild.abort();
                reply(Err(e));
                return;
            }
        };
        let path = match self.recorded_dev_path(&disk) {
            Ok(p) => p,
            Err(e) => {
                self.jobs.rebuild.abort();
                reply(Err(e));
                return;
            }
        };
        self.spawn_replace_with_offloaded_prep(disk, resolved, path, false, true, None, reply);
    }

    /// Offload blocking spare preflight, `stat`, and backing-device open +
    /// `flock` via `smol::unblock`, then drive [`ReplaceJob::run`] cleanly on
    /// the coordinator executor.
    #[allow(clippy::too_many_arguments)]
    fn spawn_replace_with_offloaded_prep(
        self: &Rc<Self>,
        disk: String,
        resolved: (DiskRef, Guid, MemberRole),
        path: PathBuf,
        force: bool,
        is_reattach: bool,
        pre_verified: Option<VerifiedTarget<ReadWrite>>,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        let state = Rc::clone(self);
        self.spawn(async move {
            let (dref, old_guid, role) = resolved;
            let health = state
                .core
                .health()
                .into_iter()
                .find(|&(d, _)| d == dref)
                .map(|(_, h)| h);
            if !matches!(health, Some(DiskHealth::Failed | DiskHealth::Absent)) {
                state.jobs.rebuild.abort();
                let health_label = health.map_or("unknown", |h| h.name());
                reply(Err(format!(
                    "replace target '{disk}' is not failed (health: {health_label})"
                )));
                return;
            }
            let (target, self_replace) = if let Some(verified) = pre_verified {
                (verified, false)
            } else {
                let old_inode = state.dev_inode(old_guid);
                let is_self_target = if is_reattach {
                    true
                } else if old_inode.is_some() {
                    let probe_path = path.clone();
                    state
                        .run_offload(move || {
                            std::fs::metadata(&probe_path)
                                .ok()
                                .map(|md| (md.dev(), md.ino()))
                        })
                        .await
                        .ok()
                        .flatten()
                        == old_inode
                } else {
                    false
                };
                if is_self_target {
                    if let Err(e) = state.ensure_member_failed_persisted(&disk, old_guid).await {
                        state.jobs.rebuild.abort();
                        reply(Err(e));
                        return;
                    }
                    if let Some(old_pu) = PayloadPartUuid::try_new(old_guid) {
                        state.config.lock().await.remove_replica(old_pu);
                    }
                    state.drain_failed_disk_inflight(dref).await;
                }
                let path_bg = path.clone();

                let open_res = state
                    .run_offload(move || {
                        let backing = open_exclusive_backing::<ReadWrite>(&path_bg)
                            .map_err(|e| format!("{e:#}"))?;
                        let target_inode = backing
                            .as_file()
                            .metadata()
                            .ok()
                            .map(|md| (md.dev(), md.ino()));
                        if is_reattach && old_inode.is_some() && target_inode != old_inode {
                            return Err(format!(
                                "reattach target {} changed identity (device/inode drift); \
                                 refusing replacement",
                                path_bg.display()
                            ));
                        }
                        let self_replace = target_inode.is_some() && target_inode == old_inode;

                        let verified = if self_replace {
                            VerifiedTarget::for_existing_member(path_bg, backing)
                        } else {
                            let target_role = match role {
                                MemberRole::Data => TargetRole::DataReplace,
                                MemberRole::Parity => TargetRole::Parity,
                            };
                            preflight_locked_backing(
                                &path_bg,
                                backing,
                                target_role,
                                PreflightOpts {
                                    adopt: false,
                                    force,
                                },
                            )
                        }
                        .map_err(|e| format!("{e:#}"))?;
                        Ok::<_, String>((verified, self_replace))
                    })
                    .await
                    .map_err(|e| format!("offload spare preflight failed: {e}"));

                match open_res {
                    Ok(Ok(v)) => v,
                    Ok(Err(e)) | Err(e) => {
                        state.jobs.rebuild.abort();
                        reply(Err(e));
                        return;
                    }
                }
            };

            let path_for_display = path.clone();
            let friendly_path = state
                .run_offload(move || crate::disk::device::friendly_display_path(&path_for_display))
                .await
                .unwrap_or(path);

            let job = match ReplaceJob::new(
                Rc::clone(&state),
                ReplaceParams {
                    disk,
                    resolved,
                    spare_path_buf: friendly_path,
                    self_replace,
                    start_granule: 0,
                    recompute_regions: Vec::new(),
                    expected_payload_uuid: None,
                    expected_meta_uuid: None,
                    target_intent_part_uuid: None,
                    resuming: false,
                },
            ) {
                Ok(j) => j,
                Err(e) => {
                    state.jobs.rebuild.abort();
                    reply(Err(e));
                    return;
                }
            };
            job.run(target, reply).await;
        });
    }

    pub(super) fn start_resumed_rebuild(self: &Rc<Self>, plan: MatchedResumeSpare) {
        if self.boot.read_only || self.shutdown_flag.get() {
            return;
        }
        if !self.jobs.rebuild.try_begin() {
            log::warn!(
                "skipping boot resume rebuild for {}: another rebuild is already running",
                plan.member_label
            );
            return;
        }
        let state = Rc::clone(self);
        self.spawn(async move {
            let spare_path = plan.spare_path.clone();
            let open_res = state
                .run_offload(move || {
                    let backing = open_exclusive_backing::<ReadWrite>(&spare_path)
                        .map_err(|e| format!("{e:#}"))?;
                    VerifiedTarget::for_existing_member(spare_path, backing)
                        .map_err(|e| format!("{e:#}"))
                })
                .await
                .map_err(|e| format!("{e}"));
            let target = match open_res {
                Ok(Ok(v)) => v,
                Ok(Err(e)) | Err(e) => {
                    state.jobs.rebuild.abort();
                    log::error!(
                        "could not open resumed rebuild spare {} for {}: {e}",
                        plan.spare_path.display(),
                        plan.member_label
                    );
                    return;
                }
            };
            let disk_name = plan.member_label.clone();
            let spare_display = plan.spare_path.clone();
            let cursor_granule = plan.cursor_granule;
            let job = match ReplaceJob::new(
                Rc::clone(&state),
                ReplaceParams {
                    disk: plan.member_label,
                    resolved: (plan.dref, plan.old_guid, plan.role),
                    spare_path_buf: plan.spare_path,
                    self_replace: plan.self_replace,
                    start_granule: cursor_granule,
                    recompute_regions: plan.recompute_regions,
                    expected_payload_uuid: Some(plan.expected_payload_uuid),
                    expected_meta_uuid: plan.expected_meta_uuid,
                    target_intent_part_uuid: plan.new_intent_part_uuid,
                    resuming: true,
                },
            ) {
                Ok(j) => j,
                Err(e) => {
                    state.jobs.rebuild.abort();
                    log::error!(
                        "could not initialize resumed rebuild for {disk_name}: {e}"
                    );
                    return;
                }
            };
            log::info!(
                "resuming checkpointed rebuild for {disk_name} from granule {cursor_granule} onto {}",
                spare_display.display()
            );
            job.run(target, move |res| {
                if let Err(e) = res {
                    log::error!("resumed rebuild of {disk_name} failed to start: {e}");
                }
            })
            .await;
        });
    }

    fn recorded_dev_path(&self, disk: &str) -> Result<PathBuf, String> {
        let (_dref, guid, _role) = self.resolve(disk)?;
        self.dev_path(guid).map(PathBuf::from).ok_or_else(|| {
            format!(
                "member '{disk}' has no recorded device path (it was assembled absent); \
                 use `replace` with an explicit device"
            )
        })
    }

    pub(super) fn on_scrub(
        self: &Rc<Self>,
        verify_only: bool,
        done: mpsc::Sender<Result<OpKind, CoordRpcError>>,
    ) {
        if !verify_only && self.boot.read_only {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is mounted read-only; `scrub` is disabled",
            )));
            return;
        }
        if self.jobs.recovery.running() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is recovering",
            )));
            return;
        }
        let kind = if verify_only {
            SweepKind::Verify
        } else {
            SweepKind::Scrub
        };
        self.start_sweep(kind, done);
    }

    fn start_sweep(
        self: &Rc<Self>,
        kind: SweepKind,
        done: mpsc::Sender<Result<OpKind, CoordRpcError>>,
    ) {
        if kind.other_running(&self.jobs) {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::AlreadyRunning,
                kind.other_running_msg(),
            )));
            return;
        }
        let job = kind.job(&self.jobs);
        if !job.try_begin() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::AlreadyRunning,
                kind.self_running_msg(),
            )));
            return;
        }
        let op = kind.op();
        if self
            .core
            .health()
            .iter()
            .any(|&(_, h)| h != DiskHealth::Healthy)
        {
            job.abort();
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                format!("{} requires a healthy array (rebuild first)", op.name()),
            )));
            return;
        }
        let total = self.boot.scrub_total_granules;
        job.publish_snapshot(kind.empty_snapshot(total));
        self.publish_snapshot();
        self.peek
            .emit_event(Severity::Info, EventKind::JobStarted { op });
        let _ = done.send(Ok(op));

        let state = Rc::clone(self);
        self.spawn(async move {
            let label = op.name();
            let (outcome, terminal) = match kind {
                SweepKind::Scrub => {
                    let step_out = drive_step_job_with_hook(
                        &state.jobs.scrub,
                        &state.shutdown_flag,
                        || state.core.scrub_step(32),
                        || state.core.cancel_scrub(),
                        |r| LiveJobSnapshot::Scrub(r.clone()),
                        |r| r.progress.done,
                        |_| std::future::ready(()),
                    )
                    .await;
                    resolve_sweep_outcome(
                        label,
                        step_out,
                        || empty_scrub_report(total),
                        |r| r.aborted = true,
                        |report| JobOutcome::Scrub { report },
                    )
                }
                SweepKind::Verify => {
                    let step_out = drive_step_job_with_hook(
                        &state.jobs.verify,
                        &state.shutdown_flag,
                        || state.core.verify_step(32),
                        || state.core.cancel_verify(),
                        |r| LiveJobSnapshot::Verify(r.clone()),
                        |r| r.progress.done,
                        |_| std::future::ready(()),
                    )
                    .await;
                    resolve_sweep_outcome(
                        label,
                        step_out,
                        || empty_verify_report(total),
                        |r| r.aborted = true,
                        |report| JobOutcome::Verify { report },
                    )
                }
            };
            let job = kind.job(&state.jobs);
            let completed = CompletedJob {
                outcome,
                terminal,
                duration_ms: job.elapsed_ms(),
                finished_at_unix_ms: now_unix_ms(),
            };
            state.finish_job(job, completed);
        });
    }

    pub(super) fn on_job_control(
        &self,
        op: OpKind,
        action: JobAction,
        done: mpsc::Sender<Result<(), CoordRpcError>>,
    ) {
        let res = self.jobs.apply_control(op, action, &self.peek);
        if res.is_ok() {
            self.publish_snapshot();
        }
        let _ = done.send(res);
    }

    fn check_online_mutation_preconditions(
        &self,
        action: &PlanAction,
    ) -> Result<(), CoordRpcError> {
        check_online_preconditions(self.boot.read_only, self.jobs.recovery.running(), action)
    }

    fn check_expected_seqno(
        &self,
        expected_fingerprint: &str,
        expected_seqno: u64,
    ) -> Result<(), CoordRpcError> {
        let (_doc, live_seqno) = self.config.current();
        if live_seqno != expected_seqno {
            return Err(CoordRpcError::Conflict(ConflictReason::StalePlan {
                expected: format!("{expected_fingerprint} (seqno {expected_seqno})"),
                current: format!("seqno {live_seqno}"),
            }));
        }
        Ok(())
    }

    fn capture_online_plan_inputs(
        &self,
        action: &PlanAction,
    ) -> Result<OwnedOnlinePlanInputs, CoordRpcError> {
        self.check_online_mutation_preconditions(action)?;

        let (doc, seqno) = self.config.current();
        let target_member = if let Some(spec) = online_action_target_disk(action) {
            match self.resolve(spec) {
                Ok((_dref, guid, role)) => {
                    let name = ferraid_core::meta::PayloadPartUuid::try_new(guid)
                        .and_then(|p| doc.member(p))
                        .map(|m| m.label())
                        .unwrap_or_else(|| spec.to_string());
                    let rec_path = self.dev_path(guid).map(PathBuf::from);
                    Some((name, role, rec_path))
                }
                Err(e) => return Err(CoordRpcError::err(RpcErrorCode::NotFound, e)),
            }
        } else {
            None
        };

        let (healthy_parity_count, degraded_member_count) =
            count_health_summary(self.core.health().into_iter().map(|(d, h)| {
                let role = match d {
                    DiskRef::Parity(_) => MemberRole::Parity,
                    DiskRef::Data(_) => MemberRole::Data,
                };
                (role, h)
            }));

        Ok(OwnedOnlinePlanInputs {
            pool_name: doc.array_name.into_string(),
            pool_guid: doc.array_guid.as_guid(),
            config_seqno: seqno,
            healthy_parity_count,
            degraded_member_count,
            target_member,
        })
    }

    pub(super) fn on_execute(
        self: &Rc<Self>,
        action: PlanAction,
        expected_fingerprint: String,
        expected_seqno: u64,
        confirm: ConfirmFlags,
        done: mpsc::Sender<Result<ExecuteOutcome, CoordRpcError>>,
    ) {
        if let Err(err) = self.check_online_mutation_preconditions(&action) {
            let _ = done.send(Err(err));
            return;
        }

        // Check config_seqno before member resolution so a concurrent topology
        // change reliably reports StalePlan rather than NotFound.
        if let Err(err) = self.check_expected_seqno(&expected_fingerprint, expected_seqno) {
            let _ = done.send(Err(err));
            return;
        }

        let inputs = match self.capture_online_plan_inputs(&action) {
            Ok(inputs) => inputs,
            Err(err) => {
                let _ = done.send(Err(err));
                return;
            }
        };

        let replace_target_info = match &action {
            PlanAction::DiskReplace { disk, new_dev } => self
                .resolve(disk)
                .ok()
                .map(|(_, g, r)| (PathBuf::from(new_dev), self.dev_inode(g), r)),
            _ => None,
        };

        let state = Rc::clone(self);
        self.spawn(async move {
            let action_bg = action.clone();
            let expected_fp_bg = expected_fingerprint.clone();
            let force = confirm.force;
            let verify_res = state
                .run_offload(move || {
                    let ctx = OnlinePoolContext {
                        pool_name: &inputs.pool_name,
                        pool_guid: inputs.pool_guid,
                        config_seqno: inputs.config_seqno,
                        healthy_parity_count: inputs.healthy_parity_count,
                        degraded_member_count: inputs.degraded_member_count,
                        target_member: inputs.target_member,
                    };
                    let map_plan_err = |err: PlanError| match err {
                        PlanError::StalePlan(reason) => CoordRpcError::Conflict(reason),
                        other => {
                            CoordRpcError::err(RpcErrorCode::InvalidRequest, other.to_string())
                        }
                    };
                    // Reuse a single locked `probe_foreign_signatures` pass on non-self
                    // `DiskReplace` targets so `Execute` does not double-probe.
                    if let Some((path, old_inode, role)) = replace_target_info {
                        let maybe_self = old_inode.is_some()
                            && std::fs::metadata(&path).ok().map(|md| (md.dev(), md.ino()))
                                == old_inode;
                        if !maybe_self
                            && let Ok(backing) = open_exclusive_backing::<ReadWrite>(&path)
                            && let Ok((probed, sigs)) = probe_device_from_locked(&path, &backing)
                        {
                            let derived =
                                derive_online_plan_with_probed(&action_bg, &ctx, Some(probed))
                                    .map_err(|e| {
                                        CoordRpcError::err(
                                            RpcErrorCode::InvalidRequest,
                                            e.to_string(),
                                        )
                                    })?;
                            verify_stateless_plan(
                                &derived.plan,
                                &expected_fp_bg,
                                expected_seqno,
                                &confirm,
                            )
                            .map_err(map_plan_err)?;
                            let target_role = match role {
                                MemberRole::Data => TargetRole::DataReplace,
                                MemberRole::Parity => TargetRole::Parity,
                            };
                            let verified = preflight_locked_with_signatures(
                                &path,
                                backing,
                                sigs,
                                target_role,
                                PreflightOpts {
                                    adopt: false,
                                    force,
                                },
                            )
                            .map_err(|e| {
                                CoordRpcError::err(RpcErrorCode::InvalidState, format!("{e:#}"))
                            })?;
                            return Ok(Some(verified));
                        }
                    }
                    let derived = derive_online_plan(&action_bg, &ctx).map_err(|e| {
                        CoordRpcError::err(RpcErrorCode::InvalidRequest, e.to_string())
                    })?;
                    verify_stateless_plan(&derived.plan, &expected_fp_bg, expected_seqno, &confirm)
                        .map_err(map_plan_err)?;
                    Ok(None)
                })
                .await;

            let pre_verified = match verify_res {
                Err(offload_err) => {
                    let _ = done.send(Err(CoordRpcError::err(
                        RpcErrorCode::Internal,
                        format!("offload plan verification failed: {offload_err}"),
                    )));
                    return;
                }
                Ok(Err(rpc_err)) => {
                    let _ = done.send(Err(rpc_err));
                    return;
                }
                Ok(Ok(pv)) => pv,
            };

            // Re-check preconditions and config_seqno after offload in case
            // coordinator state or topology changed while probing target devices.
            if let Err(err) = state.check_online_mutation_preconditions(&action) {
                let _ = done.send(Err(err));
                return;
            }
            if let Err(err) = state.check_expected_seqno(&expected_fingerprint, expected_seqno) {
                let _ = done.send(Err(err));
                return;
            }

            if let (PlanAction::DiskReplace { disk, new_dev }, Some(verified)) =
                (&action, pre_verified)
            {
                state.on_replace_with_preverified(
                    disk.clone(),
                    PathBuf::from(new_dev),
                    force,
                    Some(verified),
                    move |res| {
                        let _ = done.send(
                            res.map(|()| ExecuteOutcome::Accepted {
                                job: Some(OpKind::Rebuild),
                            })
                            .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                        );
                    },
                );
                return;
            }

            let authorized = match action {
                PlanAction::DiskFail { disk } => AuthorizedAction::DiskFail { disk },
                PlanAction::DiskReplace { disk, new_dev } => AuthorizedAction::DiskReplace {
                    disk,
                    path: PathBuf::from(new_dev),
                    force,
                },
                PlanAction::DiskReattach { disk } => AuthorizedAction::DiskReattach { disk },
                _ => {
                    let _ = done.send(Err(CoordRpcError::err(
                        RpcErrorCode::InvalidRequest,
                        "offline actions cannot be planned or executed on admin.sock",
                    )));
                    return;
                }
            };
            state.dispatch_authorized_action(authorized, done);
        });
    }

    /// Persist `MemberState::Failed` for `guids`, publish a fresh snapshot,
    /// and emit `EventKind::FailurePersisted` for every persisted member.
    pub(super) async fn persist_failed_members(
        &self,
        guids: Vec<Guid>,
        only_if_ok: bool,
    ) -> Result<Option<(Vec<String>, u64)>, (Vec<String>, String)> {
        let (doc, _) = self.config.current();
        let target: Vec<Guid> = if only_if_ok {
            guids
                .into_iter()
                .filter(|g| {
                    doc.members
                        .iter()
                        .any(|m| m.part_uuid.as_guid() == *g && m.state == MemberState::Ok)
                })
                .collect()
        } else {
            guids
        };
        if target.is_empty() {
            return Ok(None);
        }
        let named: Vec<String> = doc
            .members
            .iter()
            .filter(|m| target.contains(&m.part_uuid.as_guid()))
            .map(|m| m.label())
            .collect();
        let res = self
            .commit_config(|m| {
                for g in &target {
                    if let Some(mm) = m.members.iter_mut().find(|mm| mm.part_uuid.as_guid() == *g) {
                        mm.state = MemberState::Failed;
                    }
                }
            })
            .await;
        self.publish_snapshot();
        match res {
            Ok(seqno) => {
                for disk in &named {
                    self.peek.emit_event(
                        Severity::Info,
                        EventKind::FailurePersisted {
                            disk: disk.clone(),
                            seqno,
                        },
                    );
                }
                Ok(Some((named, seqno)))
            }
            Err(e) => Err((named, e)),
        }
    }

    /// Ensure `guid` is durably marked `MemberState::Failed` before dropping
    /// its config replica or writing `rebuild.state`.
    pub(super) async fn ensure_member_failed_persisted(
        &self,
        disk: &str,
        guid: Guid,
    ) -> Result<(), String> {
        match self.persist_failed_members(vec![guid], true).await {
            Ok(_) => Ok(()),
            Err((_, e)) if self.config.total_replica_count() > 0 => Err(format!(
                "could not persist failed state for '{disk}' before rebuild: {e}"
            )),
            Err((_, e)) => {
                log::warn!(
                    "could not persist failed state for '{disk}' with zero remaining config replicas (proceeding): {e}"
                );
                Ok(())
            }
        }
    }

    /// Wait briefly for any in-flight IO on a newly failed member to release
    /// its cloned `UringDev` handle before reopening the device exclusively.
    async fn drain_failed_disk_inflight(&self, dref: DiskRef) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let inflight = self
                .core
                .disk_metrics()
                .into_iter()
                .find(|&(d, _)| d == dref)
                .map_or(0, |(_, m)| m.inflight);
            if inflight == 0 {
                break;
            }
            wake_doorbell(
                Arc::clone(&self.doorbell),
                smol::Timer::after(Duration::from_millis(5)),
            )
            .await;
        }
    }

    /// Reconcile runtime disk failures detected by `ArrayCore` into durable
    /// `ConfigMirror` `MemberState::Failed` entries.
    ///
    /// Gated behind `needs_failure_reconcile` (`failed_count_changed` or a
    /// pending retry from a failed `config.commit`) so healthy 1 s housekeeping
    /// ticks perform zero heap allocations.
    pub(super) fn reconcile_failed_members(self: &Rc<Self>) {
        let failed_count = self.core.failed_disk_count();
        if !self.transitions.needs_failure_reconcile(failed_count) {
            return;
        }
        if self.config.commit_in_flight() {
            return;
        }
        let health = self.core.health();
        let disk_metrics = self.core.disk_metrics();
        let stale: Vec<(Guid, String, Option<String>)> = self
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
                    .map(format_core_disk_error);
                let label = m.label();
                (m.guid, label, err_str)
            })
            .collect();
        self.transitions
            .record_reconciled_failed_count(failed_count);
        if stale.is_empty() {
            self.transitions.set_pending_failure_persist(false);
            return;
        }
        for (g, name, err_str) in &stale {
            if self.failure_reason(*g).is_none() {
                self.set_failure_reason(*g, FailureReason::IoError);
                self.peek.emit_event(
                    Severity::Error,
                    EventKind::DiskFailed {
                        disk: name.clone(),
                        reason: FailureReason::IoError,
                        error: err_str.clone(),
                    },
                );
            }
        }
        let stale_guids: Vec<Guid> = stale.into_iter().map(|(g, _, _)| g).collect();
        self.transitions.set_pending_failure_persist(true);
        let state = Rc::clone(self);
        self.spawn(async move {
            match state.persist_failed_members(stale_guids, true).await {
                Ok(Some((named, seqno))) => {
                    state.transitions.set_pending_failure_persist(false);
                    log::warn!(
                        "persisted runtime failure of member(s) {named:?} to the config \
                         (seqno {seqno})"
                    );
                }
                Ok(None) => {
                    state.transitions.set_pending_failure_persist(false);
                }
                Err((named, e)) => {
                    state.transitions.set_pending_failure_persist(true);
                    log::warn!(
                        "could not persist runtime failure of member(s) {named:?}: {e} \
                         (retrying on the next tick)"
                    );
                }
            }
        });
    }
}

/// Format a [`CoreDiskError`] for operator-facing events, attaching the OS
/// error string via safe [`std::io::Error::from_raw_os_error`] when an errno is
/// present.
fn format_core_disk_error(ce: CoreDiskError) -> String {
    let Some(code) = ce.errno else {
        return ce.to_string();
    };
    let os_err = std::io::Error::from_raw_os_error(code);
    let base = ce.to_string();
    let suffix = format!(" (errno {code})");
    let prefix = base.strip_suffix(&suffix).unwrap_or(&base);
    format!("{prefix}: {os_err}")
}

struct OwnedOnlinePlanInputs {
    pool_name: String,
    pool_guid: Guid,
    config_seqno: u64,
    healthy_parity_count: u32,
    degraded_member_count: u32,
    target_member: Option<(String, MemberRole, Option<PathBuf>)>,
}

fn check_online_preconditions(
    read_only: bool,
    recovering: bool,
    action: &PlanAction,
) -> Result<(), CoordRpcError> {
    if read_only {
        return Err(CoordRpcError::err(
            RpcErrorCode::InvalidState,
            "array is mounted read-only; mutations are disabled",
        ));
    }
    if recovering {
        return Err(CoordRpcError::err(
            RpcErrorCode::InvalidState,
            "array is recovering",
        ));
    }
    if !action.is_online() {
        return Err(CoordRpcError::err(
            RpcErrorCode::InvalidRequest,
            "offline actions cannot be planned or executed on admin.sock",
        ));
    }
    Ok(())
}

fn online_action_target_disk(action: &PlanAction) -> Option<&str> {
    match action {
        PlanAction::DiskFail { disk }
        | PlanAction::DiskReplace { disk, .. }
        | PlanAction::DiskReattach { disk } => Some(disk.as_str()),
        _ => None,
    }
}

fn count_health_summary(iter: impl IntoIterator<Item = (MemberRole, DiskHealth)>) -> (u32, u32) {
    let mut healthy_parity = 0u32;
    let mut degraded = 0u32;
    for (role, h) in iter {
        if role == MemberRole::Parity && h == DiskHealth::Healthy {
            healthy_parity += 1;
        }
        if h != DiskHealth::Healthy {
            degraded += 1;
        }
    }
    (healthy_parity, degraded)
}

/// Derive a stateless [`ActionPlan`] for an online mutation strictly from the
/// latest published [`CoreSnapshot`] without touching `ferraid-coord`'s mailbox.
pub(crate) fn preview_online_plan(
    snap: &CoreSnapshot,
    action: &PlanAction,
) -> Result<ActionPlan, CoordRpcError> {
    let recovering = snap.status.op(OpKind::Recovery).is_some();
    check_online_preconditions(snap.status.read_only, recovering, action)?;

    let target_member = if let Some(spec) = online_action_target_disk(action) {
        let m = super::resolve_member_by_spec(
            &snap.status.members,
            spec,
            |m| m.label(),
            |m| m.guid,
            |m| m.dev_path.as_str(),
        )
        .map_err(|e| CoordRpcError::err(RpcErrorCode::NotFound, e))?;
        let rec_path = (!m.dev_path.is_empty()).then(|| PathBuf::from(&m.dev_path));
        Some((m.label(), m.role, rec_path))
    } else {
        None
    };

    let (healthy_parity_count, degraded_member_count) =
        count_health_summary(snap.status.members.iter().map(|m| (m.role, m.health)));

    let ctx = OnlinePoolContext {
        pool_name: &snap.status.array_name,
        pool_guid: snap.status.array_guid,
        config_seqno: snap.status.config_seqno,
        healthy_parity_count,
        degraded_member_count,
        target_member,
    };

    derive_online_plan(action, &ctx)
        .map(|d| d.plan)
        .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidRequest, e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::{ArrayStats, RecoveryReport};
    use ferraid_core::disk::DiskMetrics;
    use ferraid_proto::status::{
        ArrayState, ArrayStatus, MemberStatus, MetadataStatus, OpProgress, WindowedRate,
    };
    use std::time::Instant;

    fn sample_snapshot(read_only: bool, recovering: bool) -> CoreSnapshot {
        let ops = if recovering {
            vec![OpProgress {
                snapshot: LiveJobSnapshot::Recovery(RecoveryReport {
                    progress: Progress {
                        kind: OpKind::Recovery,
                        unit: OpUnit::Regions,
                        cursor: 0,
                        total: 4,
                        done: false,
                    },
                    granules_rewritten: 0,
                    unrecoverable_granules: 0,
                    total_granules: 0,
                    was_clean: false,
                }),
                elapsed_ms: 10,
                rate: WindowedRate::default(),
                paused: false,
                cancellable: false,
            }]
        } else {
            Vec::new()
        };
        CoreSnapshot {
            snapshot_version: 1,
            boot_id: 1,
            started_at: Instant::now(),
            status: ArrayStatus {
                array_name: "tank".into(),
                array_guid: Guid([0x55; 16]),
                config_seqno: 7,
                state: if recovering {
                    ArrayState::Recovering
                } else {
                    ArrayState::Healthy
                },
                stats: ArrayStats::default(),
                dirty_regions: 0,
                members: vec![
                    MemberStatus {
                        guid: Guid([0xaa; 16]),
                        role: MemberRole::Data,
                        state: MemberState::Ok,
                        dref: DiskRef::Data(0),
                        dev_path: "/tmp/d0.img".into(),
                        health: DiskHealth::Healthy,
                        size_bytes: 1 << 20,
                        metrics: DiskMetrics::default(),
                        slot: 0,
                        failure_reason: None,
                    },
                    MemberStatus {
                        guid: {
                            let mut b = [0xab; 16];
                            b[15] = 0x01;
                            Guid(b)
                        },
                        role: MemberRole::Data,
                        state: MemberState::Ok,
                        dref: DiskRef::Data(1),
                        dev_path: "/tmp/d1.img".into(),
                        health: DiskHealth::Healthy,
                        size_bytes: 1 << 20,
                        metrics: DiskMetrics::default(),
                        slot: 1,
                        failure_reason: None,
                    },
                    MemberStatus {
                        guid: {
                            let mut b = [0xab; 16];
                            b[15] = 0x02;
                            Guid(b)
                        },
                        role: MemberRole::Parity,
                        state: MemberState::Ok,
                        dref: DiskRef::Parity(0),
                        dev_path: String::new(),
                        health: DiskHealth::Healthy,
                        size_bytes: 1 << 20,
                        metrics: DiskMetrics::default(),
                        slot: 0,
                        failure_reason: None,
                    },
                ],
                ops,
                recent_jobs: Vec::new(),
                granule_size: 4096,
                region_size: 65536,
                parity_cover: 1 << 20,
                metadata: MetadataStatus::default(),
                read_only,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
            },
            disk_telemetry: Vec::new(),
            vdevs: Vec::new(),
            user_recovery_unavailable: false,
        }
    }

    #[test]
    fn preview_online_plan_resolves_name_guid_and_dev_path_and_checks_preconditions() {
        let snap = sample_snapshot(false, false);

        // Name, 8-hex GUID prefix, full GUID, and dev_path all produce identical plans for data-0.
        let p_name = preview_online_plan(
            &snap,
            &PlanAction::DiskFail {
                disk: "data-0".into(),
            },
        )
        .unwrap();
        let p_prefix = preview_online_plan(
            &snap,
            &PlanAction::DiskFail {
                disk: "aaaaaaaa".into(),
            },
        )
        .unwrap();
        let p_full = preview_online_plan(
            &snap,
            &PlanAction::DiskFail {
                disk: Guid([0xaa; 16]).to_hex().to_uppercase(),
            },
        )
        .unwrap();
        let p_path = preview_online_plan(
            &snap,
            &PlanAction::DiskFail {
                disk: "/tmp/d0.img".into(),
            },
        )
        .unwrap();
        assert_eq!(p_name.config_seqno, 7);
        assert_eq!(p_name.target_fingerprint, p_prefix.target_fingerprint);
        assert_eq!(p_name.target_fingerprint, p_full.target_fingerprint);
        assert_eq!(p_name.target_fingerprint, p_path.target_fingerprint);

        // Ambiguous GUID prefix (`abababab`) and unknown member map to NotFound.
        assert!(matches!(
            preview_online_plan(
                &snap,
                &PlanAction::DiskFail {
                    disk: "abababab".into()
                }
            ),
            Err(CoordRpcError::Error {
                code: RpcErrorCode::NotFound,
                ..
            })
        ));
        assert!(matches!(
            preview_online_plan(
                &snap,
                &PlanAction::DiskFail {
                    disk: "missing".into()
                }
            ),
            Err(CoordRpcError::Error {
                code: RpcErrorCode::NotFound,
                ..
            })
        ));

        // Reattach without recorded dev_path maps to InvalidRequest.
        assert!(matches!(
            preview_online_plan(
                &snap,
                &PlanAction::DiskReattach {
                    disk: "parity-0".into()
                }
            ),
            Err(CoordRpcError::Error {
                code: RpcErrorCode::InvalidRequest,
                ..
            })
        ));

        // Offline action maps to InvalidRequest.
        assert!(matches!(
            preview_online_plan(
                &snap,
                &PlanAction::PoolRename {
                    pool: "tank".into(),
                    new_name: "vault".into()
                }
            ),
            Err(CoordRpcError::Error {
                code: RpcErrorCode::InvalidRequest,
                ..
            })
        ));

        // Read-only and recovering states map to InvalidState.
        let ro_snap = sample_snapshot(true, false);
        assert!(matches!(
            preview_online_plan(
                &ro_snap,
                &PlanAction::DiskFail {
                    disk: "data-0".into()
                }
            ),
            Err(CoordRpcError::Error {
                code: RpcErrorCode::InvalidState,
                ..
            })
        ));
        let rec_snap = sample_snapshot(false, true);
        assert!(matches!(
            preview_online_plan(
                &rec_snap,
                &PlanAction::DiskFail {
                    disk: "data-0".into()
                }
            ),
            Err(CoordRpcError::Error {
                code: RpcErrorCode::InvalidState,
                ..
            })
        ));
    }

    #[test]
    fn online_plan_helpers_and_health_summary_cover_edge_cases() {
        assert_eq!(
            online_action_target_disk(&PlanAction::DiskFail {
                disk: "data-0".into()
            }),
            Some("data-0")
        );
        assert_eq!(
            online_action_target_disk(&PlanAction::DiskReplace {
                disk: "data-0".into(),
                new_dev: "/dev/sdc".into(),
            }),
            Some("data-0")
        );
        assert_eq!(
            online_action_target_disk(&PlanAction::DiskReattach {
                disk: "data-0".into()
            }),
            Some("data-0")
        );
        assert_eq!(
            online_action_target_disk(&PlanAction::PoolRename {
                pool: "tank".into(),
                new_name: "vault".into(),
            }),
            None
        );

        let (healthy_parity, degraded) = count_health_summary([
            (MemberRole::Data, DiskHealth::Healthy),
            (MemberRole::Data, DiskHealth::Failed),
            (MemberRole::Parity, DiskHealth::Healthy),
            (MemberRole::Parity, DiskHealth::Absent),
        ]);
        assert_eq!(healthy_parity, 1);
        assert_eq!(degraded, 2);

        let snap = sample_snapshot(false, false);
        let reattach = preview_online_plan(
            &snap,
            &PlanAction::DiskReattach {
                disk: "data-0".into(),
            },
        )
        .expect("reattach with recorded dev_path should plan cleanly");
        assert_eq!(reattach.config_seqno, 7);
    }

    #[test]
    fn format_core_disk_error_uses_os_error_for_errno_and_display_without_errno() {
        use ferraid_core::disk::metrics::{DevErrorClass, IoOpKind};

        let eio = format_core_disk_error(CoreDiskError {
            op: IoOpKind::Read,
            offset: 64 * 1024,
            errno: Some(libc::EIO),
            class: DevErrorClass::Fatal,
        });
        assert!(
            eio.starts_with("read error @ 64 KiB: "),
            "unexpected EIO text: {eio}"
        );
        assert!(
            eio.contains("os error 5"),
            "missing OS errno detail in: {eio}"
        );
        assert!(
            !eio.contains("CoreDiskError {"),
            "must not emit Debug syntax: {eio}"
        );

        let eagain = format_core_disk_error(CoreDiskError {
            op: IoOpKind::Write,
            offset: 4096,
            errno: Some(libc::EAGAIN),
            class: DevErrorClass::Transient,
        });
        assert!(
            eagain.starts_with("transient write error @ 4 KiB: "),
            "unexpected EAGAIN text: {eagain}"
        );

        let dead = format_core_disk_error(CoreDiskError {
            op: IoOpKind::Read,
            offset: 64 * 1024,
            errno: None,
            class: DevErrorClass::Fatal,
        });
        assert_eq!(dead, "read error @ 64 KiB (device dead)");

        let invalid = format_core_disk_error(CoreDiskError {
            op: IoOpKind::Flush,
            offset: 512,
            errno: None,
            class: DevErrorClass::InvalidRange,
        });
        assert_eq!(invalid, "flush error @ 512 B (invalid range)");
    }
}
