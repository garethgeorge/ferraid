//! Administrative mutations, stateless compare-and-swap plan checks,
//! cooperative background job control, and runtime member-failure
//! reconciliation on `ferraid-coord`.
//!
//! Blocking spare preflight and device-open syscalls run on `OffloadPool` so
//! admin commands never stall guest IO or `CoordMsg::Heartbeat`. Every state,
//! config, or job lifecycle transition publishes a fresh [`CoreStateSnapshot`]
//! BEFORE sending the RPC reply and emits a rare [`TransitionEvent`] to
//! `ferraid-obs`.

use std::cell::Cell;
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

use super::boot::PendingResumeRebuild;
use super::jobs::{BackgroundJob, JobRegistry, StepJobOutcome, run_scrub, run_verify};
use super::mailbox::{CoordRpcError, ExecuteOutcome};
use super::replace::ReplaceJob;
use super::{CoordState, Core};
use crate::datapath::io::uring_dev::UringDev;
use crate::storage::planner::{
    DerivedPlan, OnlinePoolContext, PlanVerifyError, derive_online_plan, verify_stateless_plan,
};

trait SweepSpec: 'static {
    type Report: std::fmt::Debug + 'static;
    type Summary: 'static;

    const OP: OpKind;
    const SELF_RUNNING_MSG: &'static str;
    const OTHER_RUNNING_MSG: &'static str;

    fn job(jobs: &JobRegistry) -> &BackgroundJob<Self::Summary>;
    fn other_running(jobs: &JobRegistry) -> bool;
    fn empty_report(total: u64) -> Self::Report;
    fn mark_aborted(report: &mut Self::Report);
    fn to_snapshot(report: Self::Report) -> LiveJobSnapshot;
    fn to_summary(report: Self::Report, duration_ms: u64, error: Option<String>) -> Self::Summary;
    fn item_event(granule: u64) -> EventKind;
    async fn drive(
        core: &Core,
        job: &BackgroundJob<Self::Summary>,
        shutdown: &Cell<bool>,
        on_item: impl FnMut(u64),
    ) -> StepJobOutcome<Self::Report>;
}

struct ScrubSweep;

impl SweepSpec for ScrubSweep {
    type Report = ScrubReport;
    type Summary = ScrubSummary;

    const OP: OpKind = OpKind::Scrub;
    const SELF_RUNNING_MSG: &'static str = "a scrub is already running";
    const OTHER_RUNNING_MSG: &'static str = "a verify sweep is already running";

    fn job(jobs: &JobRegistry) -> &BackgroundJob<Self::Summary> {
        &jobs.scrub
    }

    fn other_running(jobs: &JobRegistry) -> bool {
        jobs.verify.running()
    }

    fn empty_report(total: u64) -> Self::Report {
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

    fn mark_aborted(report: &mut Self::Report) {
        report.aborted = true;
    }

    fn to_snapshot(report: Self::Report) -> LiveJobSnapshot {
        LiveJobSnapshot::Scrub(report)
    }

    fn to_summary(report: Self::Report, duration_ms: u64, error: Option<String>) -> Self::Summary {
        ScrubSummary {
            report,
            duration_ms,
            error,
        }
    }

    fn item_event(granule: u64) -> EventKind {
        EventKind::ScrubRepaired { granule }
    }

    async fn drive(
        core: &Core,
        job: &BackgroundJob<Self::Summary>,
        shutdown: &Cell<bool>,
        on_item: impl FnMut(u64),
    ) -> StepJobOutcome<Self::Report> {
        run_scrub(core, job, shutdown, on_item).await
    }
}

struct VerifySweep;

impl SweepSpec for VerifySweep {
    type Report = VerifyReport;
    type Summary = VerifySummary;

    const OP: OpKind = OpKind::Verify;
    const SELF_RUNNING_MSG: &'static str = "a verify sweep is already running";
    const OTHER_RUNNING_MSG: &'static str = "a scrub is already running";

    fn job(jobs: &JobRegistry) -> &BackgroundJob<Self::Summary> {
        &jobs.verify
    }

    fn other_running(jobs: &JobRegistry) -> bool {
        jobs.scrub.running()
    }

    fn empty_report(total: u64) -> Self::Report {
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

    fn mark_aborted(report: &mut Self::Report) {
        report.aborted = true;
    }

    fn to_snapshot(report: Self::Report) -> LiveJobSnapshot {
        LiveJobSnapshot::Verify(report)
    }

    fn to_summary(report: Self::Report, duration_ms: u64, error: Option<String>) -> Self::Summary {
        VerifySummary {
            report,
            duration_ms,
            error,
        }
    }

    fn item_event(granule: u64) -> EventKind {
        EventKind::VerifyMismatch { granule }
    }

    async fn drive(
        core: &Core,
        job: &BackgroundJob<Self::Summary>,
        shutdown: &Cell<bool>,
        on_item: impl FnMut(u64),
    ) -> StepJobOutcome<Self::Report> {
        run_verify(core, job, shutdown, on_item).await
    }
}

impl CoordState {
    pub(super) fn on_disk_fail(
        self: &Rc<Self>,
        disk: String,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        if self.boot.read_only {
            reply(Err("array is mounted read-only; `fail` is disabled".into()));
            return;
        }
        if self.jobs.recovery.running() {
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
        if self.boot.read_only {
            reply(Err(
                "array is mounted read-only; `replace` is disabled".into()
            ));
            return;
        }
        if self.jobs.recovery.running() {
            reply(Err("array is recovering".into()));
            return;
        }
        if !self.jobs.rebuild.try_begin() {
            reply(Err("a replace/rebuild is already running".into()));
            return;
        }
        let resolved = match self.config.resolve(&disk) {
            Ok(r) => r,
            Err(e) => {
                self.jobs.rebuild.abort();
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
        if self.boot.read_only {
            reply(Err(
                "array is mounted read-only; `reattach` is disabled".into()
            ));
            return;
        }
        if self.jobs.recovery.running() {
            reply(Err("array is recovering".into()));
            return;
        }
        if !self.jobs.rebuild.try_begin() {
            reply(Err("a replace/rebuild is already running".into()));
            return;
        }
        let resolved = match self.config.resolve(&disk) {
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

                    if !self_replace {
                        let target_role = match role {
                            MemberRole::Data => crate::storage::preflight::TargetRole::DataReplace,
                            MemberRole::Parity => crate::storage::preflight::TargetRole::Parity,
                        };
                        let pf_opts = crate::storage::preflight::PreflightOpts {
                            external_mode: metadata_mode == MetadataMode::External,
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
                    state.jobs.rebuild.abort();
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
                    state.jobs.rebuild.abort();
                    reply(Err(e));
                    return;
                }
            };
            job.run(reply).await;
        });
    }

    pub(super) fn start_resumed_rebuild(self: &Rc<Self>, plan: PendingResumeRebuild) {
        if self.boot.read_only || self.shutdown_flag.get() {
            return;
        }
        if !self.jobs.rebuild.try_begin() {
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
                    state.jobs.rebuild.abort();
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
                    state.jobs.rebuild.abort();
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
        if verify_only {
            self.start_sweep::<VerifySweep>(done);
        } else {
            self.start_sweep::<ScrubSweep>(done);
        }
    }

    fn start_sweep<S: SweepSpec>(
        self: &Rc<Self>,
        done: mpsc::Sender<Result<OpKind, CoordRpcError>>,
    ) {
        if S::other_running(&self.jobs) {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::AlreadyRunning,
                S::OTHER_RUNNING_MSG,
            )));
            return;
        }
        let job = S::job(&self.jobs);
        if !job.try_begin() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::AlreadyRunning,
                S::SELF_RUNNING_MSG,
            )));
            return;
        }
        if self
            .core
            .health()
            .iter()
            .any(|&(_, h)| h != DiskHealth::Healthy)
        {
            job.abort();
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                format!("{} requires a healthy array (rebuild first)", S::OP.name()),
            )));
            return;
        }
        let total = self.boot.scrub_total_granules;
        job.publish_snapshot(S::to_snapshot(S::empty_report(total)));
        self.publish_core_snapshot();
        self.peek
            .record_transition(Severity::Info, EventKind::JobStarted { op: S::OP }, true);
        let _ = done.send(Ok(S::OP));

        let state = Rc::clone(self);
        self.spawn(async move {
            let label = S::OP.name();
            let peek_item = state.peek.clone();
            let (report, error, aborted) = match S::drive(
                &state.core,
                S::job(&state.jobs),
                &state.shutdown_flag,
                |granule| {
                    peek_item.record_transition(Severity::Warn, S::item_event(granule), false);
                },
            )
            .await
            {
                StepJobOutcome::Done(report) => {
                    log::info!("{label} complete: {report:?}");
                    (report, None, false)
                }
                StepJobOutcome::Cancelled(last) => {
                    log::info!("{label} cancelled");
                    let mut rep = last.unwrap_or_else(|| S::empty_report(total));
                    S::mark_aborted(&mut rep);
                    (rep, None, true)
                }
                StepJobOutcome::Interrupted(last) => {
                    log::info!("{label} interrupted by shutdown");
                    let mut rep = last.unwrap_or_else(|| S::empty_report(total));
                    S::mark_aborted(&mut rep);
                    (rep, Some(format!("{label} interrupted by shutdown")), true)
                }
                StepJobOutcome::Failed(last, e) => {
                    log::error!("{label} failed: {e}");
                    (
                        last.unwrap_or_else(|| S::empty_report(total)),
                        Some(e.to_string()),
                        false,
                    )
                }
            };
            let job = S::job(&state.jobs);
            let summary = S::to_summary(report, job.elapsed_ms(), error.clone());
            state.finish_job(job, S::OP, summary, error, aborted);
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
            self.publish_core_snapshot();
        }
        let _ = done.send(res);
    }

    fn check_online_mutation_preconditions(
        &self,
        action: &PlanAction,
    ) -> Result<(), CoordRpcError> {
        if self.boot.read_only {
            return Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is mounted read-only; mutations are disabled",
            ));
        }
        if self.jobs.recovery.running() {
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
        Ok(())
    }

    fn derive_live_plan(&self, action: &PlanAction) -> Result<DerivedPlan, CoordRpcError> {
        self.check_online_mutation_preconditions(action)?;

        let (doc, seqno) = self.config.current();
        let target_disk_spec = match action {
            PlanAction::DiskFail { disk }
            | PlanAction::DiskReplace { disk, .. }
            | PlanAction::DiskReattach { disk } => Some(disk.as_str()),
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
            parity_cover: self.boot.parity_cover,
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
        if let Err(err) = self.check_online_mutation_preconditions(&action) {
            let _ = done.send(Err(err));
            return;
        }

        // Check config_seqno before member resolution so a concurrent topology
        // change reliably reports StalePlan rather than NotFound.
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
                    "offline actions cannot be planned or executed on pool.sock",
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
