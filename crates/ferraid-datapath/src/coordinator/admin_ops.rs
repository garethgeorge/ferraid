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
use ferraid_core::meta::{Guid, MemberRole, MemberState, PayloadPartUuid, PoolGuid};
use ferraid_proto::rpc::{
    ActionPlan, ConfirmFlags, ConflictReason, JobAction, PlanAction, RpcErrorCode,
};
use ferraid_proto::status::{
    EventKind, FailureReason, JobHandle, JobOutcome, JobTerminalState, LiveJobSnapshot, Severity,
};

use super::CoordState;
use super::boot::MatchedResumeSpare;
use super::jobs::{BackgroundJob, JobRegistry, StepJobOutcome, drive_step_job_with_hook};
use super::mailbox::{CoordRpcError, ExecuteOutcome, wake_doorbell};
use super::peek::CoreSnapshot;
use super::replace::{ReplaceJob, ReplaceParams};
use crate::disk::checkpoints::{checkpoints_path, write_last_sweep};
use crate::disk::device::{
    BackingOpenError, ExclusiveBacking, ReadWrite, open_exclusive_backing, open_inspect_backing,
};
use crate::disk::planner::{
    OnlinePoolContext, PlanError, plan_online_action, verify_stateless_plan,
};
use crate::disk::preflight::{
    PreflightOpts, TargetRole, VerifiedTarget, inspect_backing, preflight_locked_backing,
    verify_locked_inspected,
};

/// Exclusively opened and classified replacement target, witnessed strictly
/// from the held fd's `(st_dev, st_ino)` (zero pre-open `stat` TOCTOU).
enum PreparedReplaceTarget {
    /// Held fd matches the failed member's recorded `(st_dev, st_ino)`.
    SelfMember(VerifiedTarget<ReadWrite>),
    /// Held fd is a distinct spare device that passed preflight.
    Spare(VerifiedTarget<ReadWrite>),
}

/// Outcome of the initial offloaded open in `spawn_replace_with_offloaded_prep`.
enum InitialReplaceOpen {
    /// Exclusively opened and verified on the first attempt.
    Ready(PreparedReplaceTarget),
    /// Exclusive open hit lock contention while this coordinator still holds
    /// the failed member's config replica or draining inflight handle, and
    /// lockless `open_inspect_backing` confirmed from the held fd that `path`
    /// matches `old_inode`. Caller persists `Failed`, drops `old_pu`'s
    /// replica, drains inflight, and reopens exclusively (re-verifying the
    /// reopened fd's `(st_dev, st_ino)`).
    NeedsSelfRelease,
}

fn file_dev_inode(file: &std::fs::File) -> Option<(u64, u64)> {
    file.metadata().ok().map(|md| (md.dev(), md.ino()))
}

fn classify_and_verify_exclusive(
    path: PathBuf,
    backing: ExclusiveBacking<ReadWrite>,
    old_inode: Option<(u64, u64)>,
    role: MemberRole,
    force: bool,
    is_reattach: bool,
) -> Result<PreparedReplaceTarget, String> {
    let target_inode = file_dev_inode(backing.as_file());
    if is_reattach && old_inode.is_some() && target_inode != old_inode {
        return Err(format!(
            "reattach target {} changed identity (device/inode drift); \
             refusing replacement",
            path.display()
        ));
    }
    let is_self = target_inode.is_some() && target_inode == old_inode;
    if is_self {
        let verified =
            VerifiedTarget::for_existing_member(path, backing).map_err(|e| format!("{e:#}"))?;
        Ok(PreparedReplaceTarget::SelfMember(verified))
    } else {
        let target_role = match role {
            MemberRole::Data => TargetRole::DataReplace,
            MemberRole::Parity => TargetRole::Parity,
        };
        let verified = preflight_locked_backing(
            &path,
            backing,
            target_role,
            PreflightOpts {
                adopt: false,
                force,
            },
        )
        .map_err(|e| format!("{e:#}"))?;
        Ok(PreparedReplaceTarget::Spare(verified))
    }
}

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
            unit: OpUnit::Bytes,
            cursor: 0,
            total,
            done: false,
        },
        clean_bytes: 0,
        repaired_parity: 0,
        repaired_bytes: 0,
        repairs: Default::default(),
        aborted: false,
    }
}

fn empty_verify_report(total: u64) -> VerifyReport {
    VerifyReport {
        progress: Progress {
            kind: OpKind::Verify,
            unit: OpUnit::Bytes,
            cursor: 0,
            total,
            done: false,
        },
        clean_bytes: 0,
        mismatched_bytes: 0,
        mismatches: Default::default(),
        aborted: false,
    }
}

fn resolve_sweep_outcome<R: std::fmt::Debug>(
    label: &str,
    outcome: StepJobOutcome<R>,
    empty: impl FnOnce() -> R,
    mark_aborted: impl FnOnce(&mut R),
    cancel_core_slot: impl FnOnce() -> Option<R>,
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
            let _ = cancel_core_slot();
            log::info!("{label} interrupted by shutdown");
            let mut rep = last.unwrap_or_else(empty);
            mark_aborted(&mut rep);
            (rep, JobTerminalState::Interrupted)
        }
        StepJobOutcome::Failed(last, e) => {
            let _ = cancel_core_slot();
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

enum ReplaceMode {
    Replace {
        path: PathBuf,
        force: bool,
        pre_verified: Option<Box<PreparedReplaceTarget>>,
    },
    Reattach,
}

impl CoordState {
    /// Single unified entry point for authorized online disk mutations
    /// (`DiskFail`, `DiskReplace`, `DiskReattach`), reached both from stateless
    /// `Execute` verification and from direct internal `CoordHandle` wrappers.
    pub(super) fn dispatch_action(
        self: &Rc<Self>,
        action: PlanAction,
        force: bool,
        done: mpsc::Sender<Result<ExecuteOutcome, CoordRpcError>>,
    ) {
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
                self.start_replace(
                    disk,
                    ReplaceMode::Replace {
                        path: PathBuf::from(new_dev),
                        force,
                        pre_verified: None,
                    },
                    move |res| {
                        let _ = done.send(
                            res.map(|job| ExecuteOutcome::Accepted { job })
                                .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                        );
                    },
                );
            }
            PlanAction::DiskReattach { disk } => {
                self.start_replace(disk, ReplaceMode::Reattach, move |res| {
                    let _ = done.send(
                        res.map(|job| ExecuteOutcome::Accepted { job })
                            .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
        }
    }

    pub(super) fn abort_rebuild_and_resume_boot_chain(self: &Rc<Self>) {
        self.jobs.rebuild.abort();
        self.maybe_start_next_pending_boot_job();
    }

    fn begin_online_mutation(&self, op: &str, claim_rebuild: bool) -> Result<(), String> {
        if self.boot.read_only {
            return Err(format!("array is mounted read-only; `{op}` is disabled"));
        }
        if self.jobs.recovery.running() {
            return Err("array is resyncing".into());
        }
        if claim_rebuild {
            if self.jobs.sync_parity.running() {
                return Err("cannot start replace/rebuild while parity sync is running".into());
            }
            if self.jobs.try_begin(&self.jobs.rebuild).is_none() {
                return Err("a replace/rebuild is already running".into());
            }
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
        let member_meta = ferraid_core::meta::PayloadPartUuid::try_new(guid)
            .and_then(|p| self.config.current().0.member(p).cloned());
        let member_name = member_meta
            .as_ref()
            .map(ferraid_core::meta::MemberMeta::label)
            .unwrap_or(disk);
        let live_health = self
            .core
            .health()
            .into_iter()
            .find(|&(d, _)| d == dref)
            .map(|(_, h)| h);
        if member_meta
            .as_ref()
            .is_some_and(|m| m.state == MemberState::Clearing)
            || matches!(
                live_health,
                Some(DiskHealth::Clearing | DiskHealth::ClearingFailed)
            )
        {
            reply(Err(format!(
                "cannot fail clearing data member '{member_name}': stop the pool and run \
                 `ferraid disk remove` to drop it without parity resync"
            )));
            return;
        }
        self.core.fail_disk(dref);
        self.set_failure_reason(guid, FailureReason::AdminFail);
        self.sync_array_state();
        self.publish_snapshot();
        self.peek.emit_event(
            Severity::Warn,
            EventKind::DiskFailed {
                disk: member_name,
                guid: Some(guid),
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

    fn start_replace(
        self: &Rc<Self>,
        disk: String,
        mode: ReplaceMode,
        reply: impl FnOnce(Result<JobHandle, String>) + 'static,
    ) {
        let is_reattach = matches!(mode, ReplaceMode::Reattach);
        let op = if is_reattach { "reattach" } else { "replace" };
        if let Err(e) = self.begin_online_mutation(op, true) {
            reply(Err(e));
            return;
        }
        let resolved = match self.resolve(&disk) {
            Ok(r) => r,
            Err(e) => {
                self.abort_rebuild_and_resume_boot_chain();
                reply(Err(e));
                return;
            }
        };
        let (path, force, pre_verified) = match mode {
            ReplaceMode::Replace {
                path,
                force,
                pre_verified,
            } => (path, force, pre_verified.map(|v| *v)),
            ReplaceMode::Reattach => match self.dev_path(resolved.1).map(PathBuf::from) {
                Some(p) => (p, false, None),
                None => {
                    self.abort_rebuild_and_resume_boot_chain();
                    reply(Err(format!(
                        "member '{disk}' has no recorded device path (it was assembled absent); \
                         use `replace` with an explicit device"
                    )));
                    return;
                }
            },
        };
        self.spawn_replace_with_offloaded_prep(
            disk,
            resolved,
            path,
            force,
            is_reattach,
            pre_verified,
            reply,
        );
    }

    /// Persist `MemberState::Failed`, drop the failed member's config replica,
    /// and drain any remaining failed-disk inflight I/O before reusing its own
    /// backing device.
    async fn prepare_self_member_release(
        &self,
        disk: &str,
        dref: DiskRef,
        old_guid: Guid,
    ) -> Result<(), String> {
        self.ensure_member_failed_persisted(disk, old_guid).await?;
        if let Some(old_pu) = PayloadPartUuid::try_new(old_guid) {
            self.config.lock().await.remove_replica(old_pu);
        }
        self.drain_failed_disk_inflight(dref).await;
        Ok(())
    }

    /// Offload blocking backing-device open + `flock` and spare preflight via
    /// `smol::unblock`, classify [`PreparedReplaceTarget`] strictly from the
    /// held fd's `(st_dev, st_ino)`, and drive [`ReplaceJob::run`] cleanly on
    /// the coordinator executor.
    #[allow(clippy::too_many_arguments)]
    fn spawn_replace_with_offloaded_prep(
        self: &Rc<Self>,
        disk: String,
        resolved: (DiskRef, Guid, MemberRole),
        path: PathBuf,
        force: bool,
        is_reattach: bool,
        pre_verified: Option<PreparedReplaceTarget>,
        reply: impl FnOnce(Result<JobHandle, String>) + 'static,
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
                state.abort_rebuild_and_resume_boot_chain();
                let health_label = health.map_or("unknown", |h| h.name());
                reply(Err(format!(
                    "replace target '{disk}' is not failed (health: {health_label})"
                )));
                return;
            }
            let prepared = if let Some(verified) = pre_verified {
                if matches!(verified, PreparedReplaceTarget::SelfMember(_))
                    && let Err(e) = state
                        .prepare_self_member_release(&disk, dref, old_guid)
                        .await
                {
                    state.abort_rebuild_and_resume_boot_chain();
                    reply(Err(e));
                    return;
                }
                verified
            } else {
                let old_inode = state.dev_inode(old_guid);
                let old_pu = PayloadPartUuid::try_new(old_guid);
                let self_holds_old = (state.config.disk_replica_count() > 0
                    && old_pu.is_some_and(|pu| {
                        state
                            .config
                            .current()
                            .0
                            .member(pu)
                            .is_some_and(|m| m.meta_part_uuid.is_some())
                    }))
                    || state
                        .core
                        .disk_metrics()
                        .into_iter()
                        .find(|&(d, _)| d == dref)
                        .is_some_and(|(_, m)| m.inflight > 0);
                let path_bg = path.clone();

                let initial_open = state
                    .run_offload(move || -> Result<InitialReplaceOpen, String> {
                        match open_exclusive_backing::<ReadWrite>(&path_bg) {
                            Ok(backing) => classify_and_verify_exclusive(
                                path_bg,
                                backing,
                                old_inode,
                                role,
                                force,
                                is_reattach,
                            )
                            .map(InitialReplaceOpen::Ready),
                            Err(open_err) => {
                                let is_contention = open_err.chain().any(|c| {
                                    c.downcast_ref::<BackingOpenError>()
                                        .is_some_and(BackingOpenError::is_lock_contention)
                                });
                                if is_contention
                                    && old_inode.is_some()
                                    && let Ok(inspect) = open_inspect_backing(&path_bg)
                                {
                                    let target_inode = file_dev_inode(inspect.as_file());
                                    if target_inode == old_inode && self_holds_old {
                                        return Ok(InitialReplaceOpen::NeedsSelfRelease);
                                    }
                                    if is_reattach && target_inode != old_inode {
                                        return Err(format!(
                                            "reattach target {} changed identity (device/inode drift); \
                                             refusing replacement",
                                            path_bg.display()
                                        ));
                                    }
                                }
                                Err(format!("{open_err:#}"))
                            }
                        }
                    })
                    .await
                    .map_err(|e| format!("offload spare preflight failed: {e}"));

                let initial = match initial_open {
                    Ok(Ok(v)) => v,
                    Ok(Err(e)) | Err(e) => {
                        state.abort_rebuild_and_resume_boot_chain();
                        reply(Err(e));
                        return;
                    }
                };

                match initial {
                    InitialReplaceOpen::Ready(prepared) => {
                        if matches!(prepared, PreparedReplaceTarget::SelfMember(_))
                            && let Err(e) = state
                                .prepare_self_member_release(&disk, dref, old_guid)
                                .await
                        {
                            state.abort_rebuild_and_resume_boot_chain();
                            reply(Err(e));
                            return;
                        }
                        prepared
                    }
                    InitialReplaceOpen::NeedsSelfRelease => {
                        if let Err(e) = state
                            .prepare_self_member_release(&disk, dref, old_guid)
                            .await
                        {
                            state.abort_rebuild_and_resume_boot_chain();
                            reply(Err(e));
                            return;
                        }
                        let path_reopen = path.clone();
                        let reopen_res = state
                            .run_offload(move || -> Result<PreparedReplaceTarget, String> {
                                let backing = open_exclusive_backing::<ReadWrite>(&path_reopen)
                                    .map_err(|e| format!("{e:#}"))?;
                                classify_and_verify_exclusive(
                                    path_reopen,
                                    backing,
                                    old_inode,
                                    role,
                                    force,
                                    is_reattach,
                                )
                            })
                            .await
                            .map_err(|e| format!("offload spare preflight failed: {e}"));
                        match reopen_res {
                            Ok(Ok(prepared)) => prepared,
                            Ok(Err(e)) | Err(e) => {
                                state.abort_rebuild_and_resume_boot_chain();
                                reply(Err(e));
                                return;
                            }
                        }
                    }
                }
            };
            let (target, self_replace) = match prepared {
                PreparedReplaceTarget::SelfMember(t) => (t, true),
                PreparedReplaceTarget::Spare(t) => (t, false),
            };

            let job = match ReplaceJob::new(
                Rc::clone(&state),
                ReplaceParams {
                    disk,
                    resolved,
                    spare_path_buf: path,
                    self_replace,
                    start_bytes: 0,
                    recompute_regions: Vec::new(),
                    expected_payload_uuid: None,
                    expected_meta_uuid: None,
                    target_intent_part_uuid: None,
                    resuming: false,
                },
            ) {
                Ok(j) => j,
                Err(e) => {
                    state.abort_rebuild_and_resume_boot_chain();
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
        if self.jobs.sync_parity.running() || self.jobs.try_begin(&self.jobs.rebuild).is_none() {
            log::warn!(
                "skipping boot resume rebuild for {}: another rebuild or parity sync is already running",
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
                    log::error!(
                        "could not open resumed rebuild spare {} for {}: {e}",
                        plan.spare_path.display(),
                        plan.member_label
                    );
                    state.abort_rebuild_and_resume_boot_chain();
                    return;
                }
            };
            let disk_name = plan.member_label.clone();
            let spare_display = plan.spare_path.clone();
            let cursor_bytes = plan.cursor_bytes;
            let job = match ReplaceJob::new(
                Rc::clone(&state),
                ReplaceParams {
                    disk: plan.member_label,
                    resolved: (plan.dref, plan.old_guid, plan.role),
                    spare_path_buf: plan.spare_path,
                    self_replace: plan.self_replace,
                    start_bytes: cursor_bytes,
                    recompute_regions: plan.recompute_regions,
                    expected_payload_uuid: Some(plan.expected_payload_uuid),
                    expected_meta_uuid: plan.expected_meta_uuid,
                    target_intent_part_uuid: plan.new_intent_part_uuid,
                    resuming: true,
                },
            ) {
                Ok(j) => j,
                Err(e) => {
                    log::error!("could not initialize resumed rebuild for {disk_name}: {e}");
                    state.abort_rebuild_and_resume_boot_chain();
                    return;
                }
            };
            log::info!(
                "resuming checkpointed rebuild for {disk_name} from offset {cursor_bytes} onto {}",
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

    pub(super) fn on_scrub(
        self: &Rc<Self>,
        verify_only: bool,
        done: mpsc::Sender<Result<JobHandle, CoordRpcError>>,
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
                "array is resyncing",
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
        done: mpsc::Sender<Result<JobHandle, CoordRpcError>>,
    ) {
        if kind.other_running(&self.jobs) {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::AlreadyRunning,
                kind.other_running_msg(),
            )));
            return;
        }
        let job = kind.job(&self.jobs);
        let Some(job_id) = self.jobs.try_begin(job) else {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::AlreadyRunning,
                kind.self_running_msg(),
            )));
            return;
        };
        let op = kind.op();
        let allowed = match kind {
            SweepKind::Scrub => self.core.can_scrub(),
            SweepKind::Verify => self.core.can_verify(),
        };
        if !allowed {
            job.abort();
            let msg = match kind {
                SweepKind::Scrub => "scrub requires a healthy array (rebuild first)",
                SweepKind::Verify => {
                    "verify requires at least missing_data + 1 healthy parity disks (rebuild first)"
                }
            };
            let _ = done.send(Err(CoordRpcError::err(RpcErrorCode::InvalidState, msg)));
            return;
        }
        let total = self.boot.parity_cover;
        job.publish_snapshot(kind.empty_snapshot(total));
        self.publish_snapshot();
        self.peek.emit_event(
            Severity::Info,
            EventKind::JobStarted {
                op,
                disk: None,
                guid: None,
            },
        );
        let _ = done.send(Ok(JobHandle::new(op, self.boot.boot_id, job_id)));

        let state = Rc::clone(self);
        self.spawn(async move {
            let label = op.name();
            let pacer = state.job_pacer();
            let (outcome, terminal) = match kind {
                SweepKind::Scrub => {
                    let step_out = drive_step_job_with_hook(
                        &state.jobs.scrub,
                        &state.shutdown_flag,
                        Some(&pacer),
                        |step_bytes| state.core.scrub_step(step_bytes),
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
                        || state.core.cancel_scrub(),
                        |report| JobOutcome::Scrub { report },
                    )
                }
                SweepKind::Verify => {
                    let step_out = drive_step_job_with_hook(
                        &state.jobs.verify,
                        &state.shutdown_flag,
                        Some(&pacer),
                        |step_bytes| state.core.verify_step(step_bytes),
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
                        || state.core.cancel_verify(),
                        |report| JobOutcome::Verify { report },
                    )
                }
            };
            let job = kind.job(&state.jobs);
            debug_assert_eq!(job.job_id(), job_id);
            let completed = job.complete(outcome, terminal);
            if let Some(summary) = completed.last_sweep_summary() {
                if !state.boot.read_only
                    && let Ok(pool_guid) = PoolGuid::try_from(state.boot.array_guid)
                {
                    let path = checkpoints_path(
                        &state.boot.intent_log_dir,
                        &state.boot.array_guid.to_hex(),
                    );
                    let summary_disk = summary.clone();
                    match state
                        .run_offload(move || write_last_sweep(&path, pool_guid, &summary_disk))
                        .await
                    {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            log::warn!("failed to persist last_sweep in checkpoints.state: {e:#}");
                        }
                        Err(e) => {
                            log::warn!("failed to persist last_sweep in checkpoints.state: {e}");
                        }
                    }
                }
                *state.last_sweep.borrow_mut() = Some(summary);
            }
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

    fn check_online_mutation_preconditions(&self) -> Result<(), CoordRpcError> {
        check_online_preconditions(self.boot.read_only, self.jobs.recovery.running())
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
        self.check_online_mutation_preconditions()?;

        let (doc, seqno) = self.config.current();
        let spec = online_action_target_disk(action);
        let target_member = match self.resolve(spec) {
            Ok((dref, guid, role)) => {
                let member_meta =
                    ferraid_core::meta::PayloadPartUuid::try_new(guid).and_then(|p| doc.member(p));
                let name = member_meta
                    .map(|m| m.label())
                    .unwrap_or_else(|| spec.to_string());
                if matches!(
                    action,
                    PlanAction::DiskFail { .. }
                        | PlanAction::DiskReplace { .. }
                        | PlanAction::DiskReattach { .. }
                ) {
                    let live_clearing = self.core.health().into_iter().any(|(d, h)| {
                        d == dref && matches!(h, DiskHealth::Clearing | DiskHealth::ClearingFailed)
                    });
                    if member_meta.is_some_and(|m| m.state == MemberState::Clearing)
                        || live_clearing
                    {
                        let verb = match action {
                            PlanAction::DiskFail { .. } => "fail",
                            PlanAction::DiskReplace { .. } => "replace",
                            PlanAction::DiskReattach { .. } => "reattach",
                        };
                        return Err(CoordRpcError::err(
                            RpcErrorCode::InvalidState,
                            format!(
                                "cannot {verb} clearing data member '{name}': stop the pool and run \
                                 `ferraid disk remove` to drop it without parity resync"
                            ),
                        ));
                    }
                }
                let rec_path = self.dev_path(guid).map(PathBuf::from);
                Some((name, guid, role, rec_path))
            }
            Err(e) => return Err(CoordRpcError::err(RpcErrorCode::NotFound, e)),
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
        if let Err(err) = self.check_online_mutation_preconditions() {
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
                    // Reuse a single locked `inspect_backing` pass on
                    // `DiskReplace` targets by opening exclusively FIRST and
                    // classifying `SelfMember` vs `Spare` strictly from the held
                    // fd's `(st_dev, st_ino)` (zero pre-open `stat` TOCTOU).
                    if let Some((path, old_inode, role)) = replace_target_info
                        && let Ok(backing) = open_exclusive_backing::<ReadWrite>(&path)
                        && let Ok(inspected) = inspect_backing(&path, backing.as_backing_ref())
                    {
                        let target_inode = file_dev_inode(backing.as_file());
                        let is_self = target_inode.is_some() && target_inode == old_inode;
                        let plan = plan_online_action(&action_bg, &ctx, Some(&inspected)).map_err(
                            |e| CoordRpcError::err(RpcErrorCode::InvalidRequest, e.to_string()),
                        )?;
                        verify_stateless_plan(&plan, &expected_fp_bg, expected_seqno, &confirm)
                            .map_err(map_plan_err)?;
                        let verified = if is_self {
                            VerifiedTarget::for_existing_member(path, backing)
                                .map(PreparedReplaceTarget::SelfMember)
                        } else {
                            let target_role = match role {
                                MemberRole::Data => TargetRole::DataReplace,
                                MemberRole::Parity => TargetRole::Parity,
                            };
                            verify_locked_inspected(
                                backing,
                                inspected,
                                target_role,
                                PreflightOpts {
                                    adopt: false,
                                    force,
                                },
                            )
                            .map(PreparedReplaceTarget::Spare)
                        }
                        .map_err(|e| {
                            CoordRpcError::err(RpcErrorCode::InvalidState, format!("{e:#}"))
                        })?;
                        return Ok(Some(verified));
                    }
                    // Fallback (including open failure on non-self DiskReplace):
                    // verify locklessly so StalePlan / MissingConfirmation take
                    // precedence over transient open errors.
                    let plan = plan_online_action(&action_bg, &ctx, None).map_err(|e| {
                        CoordRpcError::err(RpcErrorCode::InvalidRequest, e.to_string())
                    })?;
                    verify_stateless_plan(&plan, &expected_fp_bg, expected_seqno, &confirm)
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
            if let Err(err) = state.check_online_mutation_preconditions() {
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
                state.start_replace(
                    disk.clone(),
                    ReplaceMode::Replace {
                        path: PathBuf::from(new_dev),
                        force,
                        pre_verified: Some(Box::new(verified)),
                    },
                    move |res| {
                        let _ = done.send(
                            res.map(|job| ExecuteOutcome::Accepted { job })
                                .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                        );
                    },
                );
                return;
            }

            state.dispatch_action(action, force, done);
        });
    }

    /// Persist `MemberState::Failed` for `guids`, publish a fresh snapshot,
    /// and emit `EventKind::FailurePersisted` for every persisted member.
    ///
    /// When a `MemberState::Syncing` parity member transitions to `Failed`,
    /// its `parity_epoch` is incremented atomically in the same config commit
    /// and any stale `SyncParity` checkpoint entry in `checkpoints.state` is
    /// removed.
    ///
    /// When `only_if_active` is true, re-checks `Ok | Syncing` strictly UNDER
    /// `self.config.lock()` so concurrent flush barriers or housekeeping ticks
    /// wait for any in-flight commit and never issue redundant commits.
    pub(super) async fn persist_failed_members(
        &self,
        guids: Vec<Guid>,
        only_if_active: bool,
    ) -> Result<Option<(Vec<String>, u64)>, (Vec<String>, String)> {
        let matches_persistable =
            |s: MemberState| matches!(s, MemberState::Ok | MemberState::Syncing);
        if only_if_active {
            let (doc, _) = self.config.current();
            if !guids.iter().any(|g| {
                doc.members
                    .iter()
                    .any(|m| m.part_uuid.as_guid() == *g && matches_persistable(m.state))
            }) {
                return Ok(None);
            }
        }
        let (named, failed_syncing_pus, res) = {
            let mut guard = self.config.lock().await;
            let (doc, _) = self.config.current();
            let target: Vec<Guid> = if only_if_active {
                guids
                    .into_iter()
                    .filter(|g| {
                        doc.members
                            .iter()
                            .any(|m| m.part_uuid.as_guid() == *g && matches_persistable(m.state))
                    })
                    .collect()
            } else {
                guids
            };
            if target.is_empty() {
                return Ok(None);
            }
            let named: Vec<(String, Guid)> = doc
                .members
                .iter()
                .filter(|m| target.contains(&m.part_uuid.as_guid()))
                .map(|m| (m.label(), m.part_uuid.as_guid()))
                .collect();
            let failed_syncing_pus: Vec<PayloadPartUuid> = doc
                .members
                .iter()
                .filter(|m| {
                    m.state == MemberState::Syncing && target.contains(&m.part_uuid.as_guid())
                })
                .map(|m| m.part_uuid)
                .collect();
            let parity_pus: Vec<PayloadPartUuid> = doc
                .members
                .iter()
                .filter(|m| {
                    m.role() == MemberRole::Parity
                        && matches!(m.state, MemberState::Ok | MemberState::Syncing)
                        && target.contains(&m.part_uuid.as_guid())
                })
                .map(|m| m.part_uuid)
                .collect();
            if let Err(msg) = super::jobs::check_parity_epoch_overflow(&doc, &parity_pus) {
                return Err((named.into_iter().map(|(d, _)| d).collect(), msg));
            }
            let res = self
                .commit_config_locked(&mut guard, |m| {
                    if !parity_pus.is_empty() {
                        m.fail_parity_members_bumping_epoch(&parity_pus)
                            .expect("pre-checked parity_epoch overflow");
                    }
                    for g in &target {
                        if let Some(mm) =
                            m.members.iter_mut().find(|mm| mm.part_uuid.as_guid() == *g)
                        {
                            mm.state = MemberState::Failed;
                        }
                    }
                })
                .await;
            (named, failed_syncing_pus, res)
        };
        if res.is_ok()
            && !failed_syncing_pus.is_empty()
            && let Some(pool_guid) = PoolGuid::try_new(self.boot.array_guid)
        {
            let cp_path = crate::disk::checkpoints::checkpoints_path(
                &self.boot.intent_log_dir,
                &self.boot.array_guid.to_hex(),
            );
            let _ = self
                .run_offload(move || {
                    for pu in failed_syncing_pus {
                        let _ = crate::disk::checkpoints::remove_checkpoint_for_member(
                            &cp_path, pool_guid, pu,
                        );
                    }
                })
                .await;
        }
        self.publish_snapshot();
        match res {
            Ok(seqno) => {
                for (disk, guid) in &named {
                    self.peek.emit_event(
                        Severity::Info,
                        EventKind::FailurePersisted {
                            disk: disk.clone(),
                            guid: Some(*guid),
                            seqno,
                        },
                    );
                }
                Ok(Some((named.into_iter().map(|(d, _)| d).collect(), seqno)))
            }
            Err(e) => Err((named.into_iter().map(|(d, _)| d).collect(), e)),
        }
    }

    /// Record `FailureReason::IoError` and emit `EventKind::DiskFailed` once
    /// for each runtime-failed member in `guids`.
    pub(super) fn record_runtime_disk_failures(&self, guids: &[Guid]) {
        if guids.is_empty() {
            return;
        }
        let disk_metrics = self.core.disk_metrics();
        for m in self.member_statuses() {
            if !guids.contains(&m.guid) || self.failure_reason(m.guid).is_some() {
                continue;
            }
            let err_str = disk_metrics
                .iter()
                .find(|&&(d, _)| d == m.dref)
                .and_then(|&(_, mm)| mm.last_error)
                .map(format_core_disk_error);
            self.set_failure_reason(m.guid, FailureReason::IoError);
            self.peek.emit_event(
                Severity::Error,
                EventKind::DiskFailed {
                    disk: m.label(),
                    guid: Some(m.guid),
                    reason: FailureReason::IoError,
                    error: err_str,
                },
            );
        }
    }

    /// Return member GUIDs of data disks that are `Failed`/`Absent` in
    /// `ArrayCore` while `self.config` still records `MemberState::Ok`.
    /// Zero-allocation in steady state (when all failures are persisted).
    pub(super) fn unpersisted_failed_data_guids(&self) -> Vec<Guid> {
        self.config.unpersisted_failed_data_guids(|idx| {
            matches!(
                self.core.data_health(idx),
                Some(DiskHealth::Failed | DiskHealth::Absent)
            )
        })
    }

    /// Failed-parity persistence barrier for `ClearJob`'s `ParityTail`
    /// checkpoints: if any `Ok | Syncing` parity member is `Failed` or `Absent`
    /// in `ArrayCore` while `self.config` still records `Ok | Syncing`, persist
    /// `MemberState::Failed` + `parity_epoch += 1` to `ConfigMirror` BEFORE
    /// advancing a `ParityTail` checkpoint past `existing_cover`, so a power
    /// cut cannot let a stale unzeroed parity return `Ok` with a clean tail.
    pub(super) async fn ensure_failed_parity_persisted(&self) -> Result<(), String> {
        let stale_guids: Vec<Guid> = {
            let (doc, _) = self.config.current();
            let health = self.core.health();
            doc.members_with_refs()
                .filter(|(m, dref)| {
                    m.role() == MemberRole::Parity
                        && matches!(m.state, MemberState::Ok | MemberState::Syncing)
                        && health.iter().any(|&(d, h)| {
                            d == *dref && matches!(h, DiskHealth::Failed | DiskHealth::Absent)
                        })
                })
                .map(|(m, _)| m.part_uuid.as_guid())
                .collect()
        };
        if stale_guids.is_empty() {
            return Ok(());
        }
        self.record_runtime_disk_failures(&stale_guids);
        match self.persist_failed_members(stale_guids, true).await {
            Ok(_) => Ok(()),
            Err((named, e)) if self.config.total_replica_count() > 0 => {
                self.transitions.set_pending_failure_persist(true);
                Err(format!(
                    "could not persist failed parity member(s) {named:?}: {e}"
                ))
            }
            Err((named, e)) => {
                log::warn!(
                    "could not persist failed parity member(s) {named:?} with zero remaining \
                     config replicas (proceeding): {e}"
                );
                Ok(())
            }
        }
    }

    /// Failed-data persistence barrier for `VdevOp::Flush` and clean-shutdown
    /// `on_settle`: if any data vdev is `Failed` or `Absent` in `ArrayCore`
    /// while `self.config.current().0` still shows `MemberState::Ok`, flush
    /// `MemberState::Failed` to `ConfigMirror` BEFORE acknowledging the flush
    /// or clearing dirty bits via `core.settle()`, so a degraded write cannot
    /// be wiped if a stale failed disk returns after power loss or clean reboot.
    ///
    /// Zero allocations and zero locks once persisted (or while all data disks
    /// are healthy). Returns `Err` iff persistence fails while at least one
    /// config replica remains (`total_replica_count() > 0`).
    pub(super) async fn ensure_failed_data_persisted(&self) -> Result<(), String> {
        let stale_guids = self.unpersisted_failed_data_guids();
        if stale_guids.is_empty() {
            return Ok(());
        }
        self.record_runtime_disk_failures(&stale_guids);
        match self.persist_failed_members(stale_guids, true).await {
            Ok(_) => Ok(()),
            Err((named, e)) if self.config.total_replica_count() > 0 => {
                self.transitions.set_pending_failure_persist(true);
                Err(format!(
                    "could not persist failed data member(s) {named:?}: {e}"
                ))
            }
            Err((named, e)) => {
                log::warn!(
                    "could not persist failed data member(s) {named:?} with zero remaining \
                     config replicas (proceeding): {e}"
                );
                Ok(())
            }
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
    /// Gated behind `needs_failure_reconcile` (monotonic `ArrayCore`
    /// `health_transition_gen` or a pending retry from a failed `config.commit`)
    /// so healthy 1 s housekeeping ticks perform zero heap allocations while
    /// equal-count `fail -> replace -> fail` sequences can never alias.
    pub(super) fn reconcile_failed_members(self: &Rc<Self>) {
        let health_gen = self.core.health_transition_gen();
        if !self.transitions.needs_failure_reconcile(health_gen) {
            return;
        }
        if self.config.commit_in_flight() {
            return;
        }
        let health = self.core.health();
        let stale_guids: Vec<Guid> = self
            .member_statuses()
            .into_iter()
            .filter(|m| {
                matches!(m.state, MemberState::Ok | MemberState::Syncing)
                    && health
                        .iter()
                        .any(|&(d, h)| d == m.dref && h == DiskHealth::Failed)
            })
            .map(|m| m.guid)
            .collect();
        self.transitions.record_reconciled_health_gen(health_gen);
        if stale_guids.is_empty() {
            self.transitions.set_pending_failure_persist(false);
            return;
        }
        self.record_runtime_disk_failures(&stale_guids);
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
    target_member: Option<(String, Guid, MemberRole, Option<PathBuf>)>,
}

fn check_online_preconditions(read_only: bool, resyncing: bool) -> Result<(), CoordRpcError> {
    if read_only {
        return Err(CoordRpcError::err(
            RpcErrorCode::InvalidState,
            "array is mounted read-only; mutations are disabled",
        ));
    }
    if resyncing {
        return Err(CoordRpcError::err(
            RpcErrorCode::InvalidState,
            "array is resyncing",
        ));
    }
    Ok(())
}

fn online_action_target_disk(action: &PlanAction) -> &str {
    match action {
        PlanAction::DiskFail { disk }
        | PlanAction::DiskReplace { disk, .. }
        | PlanAction::DiskReattach { disk } => disk.as_str(),
    }
}

fn count_health_summary(iter: impl IntoIterator<Item = (MemberRole, DiskHealth)>) -> (u32, u32) {
    let mut healthy_parity = 0u32;
    let mut degraded = 0u32;
    for (role, h) in iter {
        if role == MemberRole::Parity && h == DiskHealth::Healthy {
            healthy_parity += 1;
        }
        if matches!(
            h,
            DiskHealth::Failed | DiskHealth::Absent | DiskHealth::Rebuilding
        ) {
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
    let resyncing = snap.status.op(OpKind::Resync).is_some();
    check_online_preconditions(snap.status.read_only, resyncing)?;

    let spec = online_action_target_disk(action);
    let m = super::resolve_member_by_spec(
        &snap.status.members,
        spec,
        |m| m.label(),
        |m| m.guid,
        |m| m.dev_path.as_str(),
    )
    .map_err(|e| CoordRpcError::err(RpcErrorCode::NotFound, e))?;
    if matches!(
        action,
        PlanAction::DiskFail { .. }
            | PlanAction::DiskReplace { .. }
            | PlanAction::DiskReattach { .. }
    ) && (m.state == MemberState::Clearing
        || matches!(m.health, DiskHealth::Clearing | DiskHealth::ClearingFailed))
    {
        let verb = match action {
            PlanAction::DiskFail { .. } => "fail",
            PlanAction::DiskReplace { .. } => "replace",
            PlanAction::DiskReattach { .. } => "reattach",
        };
        return Err(CoordRpcError::err(
            RpcErrorCode::InvalidState,
            format!(
                "cannot {verb} clearing data member '{}': stop the pool and run \
                 `ferraid disk remove` to drop it without parity resync",
                m.label()
            ),
        ));
    }
    let rec_path = (!m.dev_path.is_empty()).then(|| PathBuf::from(&m.dev_path));
    let target_member = Some((m.label(), m.guid, m.role, rec_path));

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

    plan_online_action(action, &ctx, None)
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
                boot_id: 1,
                job_id: 1,
                snapshot: LiveJobSnapshot::Resync(RecoveryReport {
                    progress: Progress {
                        kind: OpKind::Resync,
                        unit: OpUnit::Regions,
                        cursor: 0,
                        total: 4,
                        done: false,
                    },
                    bytes_rewritten: 0,
                    unrecoverable_bytes: 0,
                    total_bytes: 0,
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
                    ArrayState::Resyncing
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
            last_sweep: None,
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

        // Distinct members at the same seqno produce distinct DiskFail fingerprints.
        let p_data1 = preview_online_plan(
            &snap,
            &PlanAction::DiskFail {
                disk: "data-1".into(),
            },
        )
        .unwrap();
        assert_ne!(p_name.target_fingerprint, p_data1.target_fingerprint);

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
            "data-0"
        );
        assert_eq!(
            online_action_target_disk(&PlanAction::DiskReplace {
                disk: "data-0".into(),
                new_dev: "/dev/sdc".into(),
            }),
            "data-0"
        );
        assert_eq!(
            online_action_target_disk(&PlanAction::DiskReattach {
                disk: "data-0".into(),
            }),
            "data-0"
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

    #[test]
    fn reconcile_failed_members_persists_second_failure_after_first_enters_rebuilding() {
        use crate::coordinator::boot::{StartOptions, assemble_core};
        use crate::coordinator::config;
        use crate::coordinator::jobs::JobRegistry;
        use crate::coordinator::mailbox::{CoordMsg, DoorbellChannel};
        use crate::coordinator::peek::{CoreSnapshot, PeekHandle, TransitionTracker};
        use crate::disk::host_config::{
            CONFIG_IMG_FILENAME, create_or_ensure_config_img, pool_intent_path,
        };
        use crate::disk::member_format::{
            commit_gpt_member, format_host_intent_file, generate_guid, intent_params_with_epoch,
            plan_gpt_member,
        };
        use crate::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
        use crate::io::uring_dev::{UringDev, UringReactor};
        use crate::test_support::{make_sparse, tempdir};
        use ferraid_core::config_store::{ConfigMirror, ReplicaId};
        use ferraid_core::file_dev::FileDev;
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta,
            PoolGuid, PoolName,
        };
        use ferraid_core::parity::{DataSlot, ParityKind};
        use ferraid_proto::telemetry::IoClass;
        use std::cell::{Cell, RefCell};

        // Build a 2-parity (N=2, P=2) pool so failing data-0 -> replacing data-0
        // (Rebuilding) -> failing data-1 keeps the array operable while aliasing
        // `failed_disk_count() == 1` across two distinct failed members.
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let disk_len = 4u64 << 20;
        let region_size = 16u64 << 10;
        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let p0 = dir.path().join("p0.img");
        let p1 = dir.path().join("p1.img");
        let spare0 = dir.path().join("spare0.img");
        for p in [&d0, &d1, &p0, &p1, &spare0] {
            make_sparse(p, disk_len);
        }

        let array_guid = generate_guid().unwrap();
        let mut members = Vec::with_capacity(4);
        let mut replicas = Vec::new();
        let has_cfg = ConfigPlacement::OnDisk.has_disk_config();
        for (i, path) in [&d0, &d1].iter().enumerate() {
            let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
            let plan = plan_gpt_member(
                path,
                lock.as_backing_ref(),
                MemberRole::Data,
                has_cfg,
                "p2p",
            )
            .unwrap();
            let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
            replicas.push((
                fmt.meta_slice.unwrap(),
                ReplicaId::Disk(fmt.meta_part_uuid.unwrap()),
            ));
            members.push(MemberMeta::new_data(
                fmt.part_uuid,
                DataSlot::new(i as u8).unwrap(),
                MemberState::Ok,
                fmt.usable_bytes,
                fmt.meta_part_uuid,
            ));
        }
        let parity_cover = members[0].usable_bytes;
        for (kind, path) in [(ParityKind::P, &p0), (ParityKind::Q, &p1)] {
            let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
            let plan = plan_gpt_member(
                path,
                lock.as_backing_ref(),
                MemberRole::Parity,
                has_cfg,
                "p2p",
            )
            .unwrap();
            let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
            let iparams = intent_params_with_epoch(
                *array_guid.as_bytes(),
                *fmt.part_uuid.as_bytes(),
                region_size,
                parity_cover,
                0,
            );
            format_host_intent_file(
                &pool_intent_path(&pools_dir, &array_guid.to_hex(), &fmt.part_uuid.to_hex()),
                &iparams,
            )
            .unwrap();
            replicas.push((
                fmt.meta_slice.unwrap(),
                ReplicaId::Disk(fmt.meta_part_uuid.unwrap()),
            ));
            members.push(MemberMeta::new_parity(
                fmt.part_uuid,
                kind,
                MemberState::Ok,
                fmt.usable_bytes,
                0,
                fmt.meta_part_uuid,
                None,
            ));
        }
        let d0_pu = members[0].part_uuid;
        let d1_pu = members[1].part_uuid;

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: PoolGuid::try_from(array_guid).unwrap(),
            array_name: PoolName::new("p2p").unwrap(),
            region_size,
            io_align: DEFAULT_IO_ALIGN,
            members,
        };
        let cfg_img = pools_dir
            .join(array_guid.to_hex())
            .join(CONFIG_IMG_FILENAME);
        create_or_ensure_config_img(&cfg_img).unwrap();
        replicas.push((FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0)));
        smol::block_on(ConfigMirror::format(replicas, meta)).unwrap();

        let mut opts = StartOptions::for_pool("p2p");
        opts.host_config_dir = Some(pools_dir);
        opts.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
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

        let drive_idle = |exe: &Rc<smol::LocalExecutor<'static>>,
                          reactor: &UringReactor,
                          channel: &Arc<DoorbellChannel<CoordMsg>>,
                          doorbell_buf: &mut Box<u64>,
                          state: &Rc<CoordState>| {
            let deadline = Instant::now() + Duration::from_secs(15);
            loop {
                assert!(Instant::now() < deadline, "reconcile timed out");
                while exe.try_tick() {}
                if !state.config.commit_in_flight() {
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
        };

        // 1. Fail data-0 -> housekeeping reconcile persists MemberState::Failed + emits DiskFailed.
        state.core.fail_disk(DiskRef::Data(0));
        assert_eq!(state.core.failed_disk_count(), 1);
        state.reconcile_failed_members();
        drive_idle(&exe, &reactor, &channel, &mut doorbell_buf, &state);
        assert_eq!(
            state.config.current().0.member(d0_pu).unwrap().state,
            MemberState::Failed
        );

        // 2. Replace data-0 (Failed -> Rebuilding: failed_disk_count drops 1 -> 0).
        let spare_dev = UringDev::open(&spare0, reactor.clone())
            .unwrap()
            .slice(0, parity_cover)
            .unwrap();
        let metered_spare = MeteredUringDev::with_telemetry(
            spare_dev,
            Arc::new(AtomicDiskTelemetry::new(state.boot.started_at)),
            IoClass::Data,
        );
        state
            .core
            .replace_disk_at_cursor(DiskRef::Data(0), metered_spare, None, 0)
            .unwrap();
        assert_eq!(state.core.failed_disk_count(), 0);

        // 3. Before any housekeeping tick runs, fail data-1 (failed_disk_count returns to 1!).
        state.core.fail_disk(DiskRef::Data(1));
        assert_eq!(state.core.failed_disk_count(), 1);

        // 4. Housekeeping tick MUST NOT alias failed_disk_count == 1: data-1 MUST be
        //    persisted MemberState::Failed and emit EventKind::DiskFailed.
        state.reconcile_failed_members();
        drive_idle(&exe, &reactor, &channel, &mut doorbell_buf, &state);

        assert_eq!(
            state.config.current().0.member(d1_pu).unwrap().state,
            MemberState::Failed,
            "data-1 must be persisted Failed despite equal failed_disk_count == 1"
        );
        let (events, _, _) = state.peek.events(None, None);
        assert!(
            events
                .iter()
                .any(|e| matches!(&e.kind, EventKind::DiskFailed { disk, .. } if disk == "data-1")),
            "expected DiskFailed event for data-1, got {events:?}"
        );
        assert!(
            events.iter().any(
                |e| matches!(&e.kind, EventKind::FailurePersisted { disk, .. } if disk == "data-1")
            ),
            "expected FailurePersisted event for data-1, got {events:?}"
        );

        reactor.cancel_and_drain();
    }

    #[test]
    fn failed_reattach_open_and_inode_drift_preserve_config_replica_and_classify_held_fd() {
        use crate::coordinator::boot::{StartOptions, assemble_core};
        use crate::coordinator::config;
        use crate::coordinator::jobs::JobRegistry;
        use crate::coordinator::mailbox::{CoordMsg, DoorbellChannel};
        use crate::coordinator::peek::{CoreSnapshot, PeekHandle, TransitionTracker};
        use crate::coordinator::tests::create_gpt_fixture_sized;
        use crate::io::uring_dev::UringReactor;
        use crate::test_support::make_sparse;
        use std::cell::{Cell, RefCell};

        let fx = create_gpt_fixture_sized("reattach_p6", "reapool", 4 << 20, 16 << 10);
        let mut opts = StartOptions::for_pool("reapool");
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

        let (_, d0_guid, _) = state.resolve("data-0").unwrap();
        let d0_pu = PayloadPartUuid::try_new(d0_guid).unwrap();
        let d0_inode = state.dev_inode(d0_guid).expect("d0 dev_inode recorded");
        assert!(state.config.contains_disk_replica(d0_pu));
        let replicas_before = state.config.disk_replica_count();
        assert_eq!(replicas_before, 3);

        // Fail data-0; its config replica remains intact until an actual replacement opens it.
        state.core.fail_disk(DiskRef::Data(0));

        let drive_rx = |exe: &Rc<smol::LocalExecutor<'static>>,
                        reactor: &UringReactor,
                        channel: &Arc<DoorbellChannel<CoordMsg>>,
                        doorbell_buf: &mut Box<u64>,
                        rx: &mpsc::Receiver<Result<JobHandle, String>>| {
            let deadline = Instant::now() + Duration::from_secs(15);
            loop {
                assert!(Instant::now() < deadline, "reattach reply timed out");
                while exe.try_tick() {}
                if let Ok(res) = rx.try_recv() {
                    return res;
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
        };

        // 1. Missing backing file on reattach: open fails and MUST NOT drop d0's config replica.
        let parked_d0 = fx._dir.path().join("d0_parked.img");
        std::fs::rename(&fx.d0, &parked_d0).unwrap();
        let (tx, rx) = mpsc::channel();
        state.start_replace("data-0".into(), ReplaceMode::Reattach, move |r| {
            let _ = tx.send(r);
        });
        let missing_err = drive_rx(&exe, &reactor, &channel, &mut doorbell_buf, &rx)
            .expect_err("reattach on missing file must fail");
        assert!(
            !missing_err.is_empty(),
            "expected error detail on missing reattach target"
        );
        assert!(
            state.config.contains_disk_replica(d0_pu),
            "failed reattach open must not prematurely drop config replica"
        );
        assert_eq!(state.config.disk_replica_count(), replicas_before);

        // 2. Path swap to a different file (inode drift) on reattach: rejected without dropping replica.
        make_sparse(&fx.d0, 4 << 20);
        let (tx, rx) = mpsc::channel();
        state.start_replace("data-0".into(), ReplaceMode::Reattach, move |r| {
            let _ = tx.send(r);
        });
        let drift_err = drive_rx(&exe, &reactor, &channel, &mut doorbell_buf, &rx)
            .expect_err("reattach on swapped inode must fail");
        assert!(
            drift_err.contains("changed identity"),
            "unexpected drift error: {drift_err}"
        );
        assert!(
            state.config.contains_disk_replica(d0_pu),
            "inode-drift reattach must not prematurely drop config replica"
        );
        assert_eq!(state.config.disk_replica_count(), replicas_before);

        // 3. Held-fd classification matches actual opened inode (never a pre-open stat):
        //    opening the swapped spare classifies as Spare, while opening the original
        //    d0 file (after removing the swap) classifies as SelfMember.
        let spare_backing = open_exclusive_backing::<ReadWrite>(&fx.d0).unwrap();
        let classified_spare = classify_and_verify_exclusive(
            fx.d0.clone(),
            spare_backing,
            Some(d0_inode),
            MemberRole::Data,
            false,
            false,
        )
        .unwrap();
        assert!(matches!(classified_spare, PreparedReplaceTarget::Spare(_)));
        drop(classified_spare);

        // Restore original d0.img and verify reattach succeeds via NeedsSelfRelease
        // preserving d0's original part_uuid (`self_replace == true`).
        std::fs::remove_file(&fx.d0).unwrap();
        std::fs::rename(&parked_d0, &fx.d0).unwrap();
        let (tx, rx) = mpsc::channel();
        state.start_replace("data-0".into(), ReplaceMode::Reattach, move |r| {
            let _ = tx.send(r);
        });
        drive_rx(&exe, &reactor, &channel, &mut doorbell_buf, &rx)
            .expect("reattach on restored original d0 must succeed");

        let finish_deadline = Instant::now() + Duration::from_secs(30);
        loop {
            assert!(
                Instant::now() < finish_deadline,
                "reattach rebuild timed out"
            );
            while exe.try_tick() {}
            if !state.jobs.rebuild.running() {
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
        assert_eq!(
            state.config.current().0.member(d0_pu).unwrap().state,
            MemberState::Ok,
            "self-replace must preserve original payload part_uuid"
        );
        assert!(state.config.contains_disk_replica(d0_pu));
        reactor.cancel_and_drain();
    }

    #[test]
    fn on_execute_classifies_self_replace_from_held_fd_without_preopen_stat() {
        use crate::coordinator::boot::{StartOptions, assemble_core};
        use crate::coordinator::config;
        use crate::coordinator::jobs::JobRegistry;
        use crate::coordinator::mailbox::{CoordMsg, DoorbellChannel};
        use crate::coordinator::peek::{CoreSnapshot, PeekHandle, TransitionTracker};
        use crate::disk::host_config::{
            CONFIG_IMG_FILENAME, create_or_ensure_config_img, pool_intent_path,
        };
        use crate::disk::member_format::{
            commit_gpt_member, format_host_intent_file, generate_guid, intent_params_with_epoch,
            plan_gpt_member,
        };
        use crate::io::uring_dev::UringReactor;
        use crate::test_support::{make_sparse, tempdir};
        use ferraid_core::config_store::{ConfigMirror, ReplicaId};
        use ferraid_core::file_dev::FileDev;
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta,
            PoolGuid, PoolName,
        };
        use ferraid_core::parity::{DataSlot, ParityKind};
        use std::cell::{Cell, RefCell};

        // Use ConfigPlacement::Host so d0 is NOT flocked by ConfigManager after fail_disk;
        // this directly exercises `on_execute`'s locked fast-path opening d0.img!
        let dir = tempdir();
        let pools_dir = dir.path().join("pools");
        let disk_len = 4u64 << 20;
        let region_size = 16u64 << 10;
        let d0 = dir.path().join("d0.img");
        let d1 = dir.path().join("d1.img");
        let p0 = dir.path().join("p0.img");
        let spare = dir.path().join("spare.img");
        for p in [&d0, &d1, &p0, &spare] {
            make_sparse(p, disk_len);
        }
        let array_guid = generate_guid().unwrap();
        let mut members = Vec::with_capacity(3);
        let has_cfg = ConfigPlacement::Host.has_disk_config();
        for (i, path) in [&d0, &d1].iter().enumerate() {
            let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
            let plan = plan_gpt_member(
                path,
                lock.as_backing_ref(),
                MemberRole::Data,
                has_cfg,
                "hpool",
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
        let parity_cover = members[0].usable_bytes;
        let p_lock = open_exclusive_backing::<ReadWrite>(&p0).unwrap();
        let p_plan = plan_gpt_member(
            &p0,
            p_lock.as_backing_ref(),
            MemberRole::Parity,
            has_cfg,
            "hpool",
        )
        .unwrap();
        let p_fmt = commit_gpt_member(&p0, &p_lock, &p_plan).unwrap();
        drop(p_lock);
        format_host_intent_file(
            &pool_intent_path(&pools_dir, &array_guid.to_hex(), &p_fmt.part_uuid.to_hex()),
            &intent_params_with_epoch(
                *array_guid.as_bytes(),
                *p_fmt.part_uuid.as_bytes(),
                region_size,
                parity_cover,
                0,
            ),
        )
        .unwrap();
        members.push(MemberMeta::new_parity(
            p_fmt.part_uuid,
            ParityKind::P,
            MemberState::Ok,
            p_fmt.usable_bytes,
            0,
            p_fmt.meta_part_uuid,
            None,
        ));
        let d0_pu = members[0].part_uuid;

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::Host,
            array_guid: PoolGuid::try_from(array_guid).unwrap(),
            array_name: PoolName::new("hpool").unwrap(),
            region_size,
            io_align: DEFAULT_IO_ALIGN,
            members,
        };
        let cfg_img = pools_dir
            .join(array_guid.to_hex())
            .join(CONFIG_IMG_FILENAME);
        create_or_ensure_config_img(&cfg_img).unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0))],
            meta,
        ))
        .unwrap();

        let mut opts = StartOptions::for_pool("hpool");
        opts.host_config_dir = Some(pools_dir);
        opts.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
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
        jobs.finish_job(
            &jobs.recovery,
            jobs.recovery.complete(
                JobOutcome::Resync {
                    report: RecoveryReport {
                        progress: Progress {
                            kind: OpKind::Resync,
                            unit: OpUnit::Regions,
                            cursor: 0,
                            total: 0,
                            done: true,
                        },
                        bytes_rewritten: 0,
                        unrecoverable_bytes: 0,
                        total_bytes: 0,
                        was_clean: true,
                    },
                },
                JobTerminalState::Succeeded,
            ),
        );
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
        state.publish_snapshot();

        let drive_exec =
            |exe: &Rc<smol::LocalExecutor<'static>>,
             reactor: &UringReactor,
             channel: &Arc<DoorbellChannel<CoordMsg>>,
             doorbell_buf: &mut Box<u64>,
             rx: &mpsc::Receiver<Result<ExecuteOutcome, CoordRpcError>>| {
                let deadline = Instant::now() + Duration::from_secs(15);
                loop {
                    assert!(Instant::now() < deadline, "on_execute timed out");
                    while exe.try_tick() {}
                    if let Ok(res) = rx.try_recv() {
                        return res;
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
            };

        // 1. Preview `DiskReplace` against `spare.img`, then swap `spare.img` -> `d0.img`
        //    (via hardlink/rename) before `on_execute`: held-fd probe MUST reject StalePlan.
        let swap_path = dir.path().join("swap_target.img");
        std::fs::hard_link(&spare, &swap_path).unwrap();
        let snap = state.peek.snapshot();
        let action_swap = PlanAction::DiskReplace {
            disk: "data-0".into(),
            new_dev: swap_path.display().to_string(),
        };
        let plan_spare = preview_online_plan(&snap, &action_swap).unwrap();
        std::fs::remove_file(&swap_path).unwrap();
        std::fs::hard_link(&d0, &swap_path).unwrap();
        let (tx, rx) = mpsc::channel();
        state.on_execute(
            action_swap.clone(),
            plan_spare.target_fingerprint,
            plan_spare.config_seqno,
            ConfirmFlags {
                force: true,
                ..ConfirmFlags::default()
            },
            tx,
        );
        let stale_res = drive_exec(&exe, &reactor, &channel, &mut doorbell_buf, &rx);
        assert!(
            matches!(stale_res, Err(CoordRpcError::Conflict(_))),
            "path swap to self-member after preview must fail StalePlan, got {stale_res:?}"
        );

        // 2. Preview against `swap_path` (now pointing to d0's exact inode) and execute via
        //    `on_execute`'s locked fast path: held fd MUST classify as SelfMember so
        //    `self_replace == true` preserves `d0_pu` instead of formatting a brand-new GPT UUID.
        let plan_self = preview_online_plan(&state.peek.snapshot(), &action_swap).unwrap();
        let (tx, rx) = mpsc::channel();
        state.on_execute(
            action_swap,
            plan_self.target_fingerprint,
            plan_self.config_seqno,
            ConfirmFlags {
                force: true,
                ..ConfirmFlags::default()
            },
            tx,
        );
        let exec_res = drive_exec(&exe, &reactor, &channel, &mut doorbell_buf, &rx);
        assert!(
            matches!(exec_res, Ok(ExecuteOutcome::Accepted { .. })),
            "self-replace via on_execute must succeed, got {exec_res:?}"
        );

        let finish_deadline = Instant::now() + Duration::from_secs(30);
        loop {
            assert!(Instant::now() < finish_deadline, "rebuild timed out");
            while exe.try_tick() {}
            if !state.jobs.rebuild.running() {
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
        let (final_doc, _) = state.config.current();
        assert_eq!(
            final_doc.member(d0_pu).map(|m| m.state),
            Some(MemberState::Ok),
            "on_execute fast path must classify held fd as SelfMember and preserve d0_pu"
        );
        reactor.cancel_and_drain();
    }
}
