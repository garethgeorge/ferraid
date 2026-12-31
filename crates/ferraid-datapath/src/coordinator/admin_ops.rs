//! Administrative mutations, stateless compare-and-swap plan checks, and
//! cooperative background job control on `ferraid-coord`.
//!
//! Blocking spare preflight, device-open syscalls, and `Execute` device
//! probing run off-loop via `smol::unblock` so admin commands never stall guest
//! IO or `CoordMsg::Heartbeat`. `PreviewPlan` reads directly from the latest
//! published [`CoreSnapshot`] without touching `ferraid-coord`'s mailbox. Every
//! state, config, or job lifecycle transition publishes a fresh
//! [`CoreSnapshot`] BEFORE sending the RPC reply and emits an [`EventKind`] to
//! [`super::peek::PeekHandle`].

use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc;

use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{ConfigPlacement, Guid, MemberRole, MemberState, PayloadPartUuid};
use ferraid_proto::rpc::{
    ActionPlan, ConfirmFlags, ConflictReason, JobAction, PlanAction, RpcErrorCode,
};
use ferraid_proto::status::{EventKind, FailureReason, Severity};

use super::CoordState;
use super::mailbox::{CoordRpcError, ExecuteOutcome};
use super::peek::CoreSnapshot;
use super::replace::{
    PreparedReplaceTarget, ReplaceMode, file_dev_inode, verify_classified_target,
};
use crate::disk::device::{ReadWrite, open_exclusive_backing};
use crate::disk::planner::{
    OnlinePoolContext, PlanError, plan_online_action, verify_stateless_plan,
};
use crate::disk::preflight::inspect_backing;

#[cfg(test)]
#[path = "admin_ops_tests.rs"]
mod tests;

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
        self.dispatch_action_with_target(action, force, None, done);
    }

    fn dispatch_action_with_target(
        self: &Rc<Self>,
        action: PlanAction,
        force: bool,
        pre_verified: Option<Box<PreparedReplaceTarget>>,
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
            PlanAction::DiskReplace { .. } | PlanAction::DiskReattach { .. } => {
                let (disk, mode) = match action {
                    PlanAction::DiskReplace { disk, new_dev } => (
                        disk,
                        ReplaceMode::Replace {
                            path: PathBuf::from(new_dev),
                            force,
                            pre_verified,
                        },
                    ),
                    PlanAction::DiskReattach { disk } => (disk, ReplaceMode::Reattach),
                    PlanAction::DiskFail { .. } => unreachable!(),
                };
                self.start_replace(disk, mode, move |res| {
                    let _ = done.send(
                        res.map(|job| ExecuteOutcome::Accepted { job })
                            .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
        }
    }

    pub(super) fn check_online_mutation(&self, op: Option<&str>) -> Result<(), CoordRpcError> {
        check_online_preconditions(self.boot.read_only, self.jobs.recovery.running(), op)
    }

    pub(super) fn begin_online_mutation(&self, op: &str) -> Result<(), String> {
        self.check_online_mutation(Some(op))
            .map_err(|e| e.to_string())
    }

    fn on_disk_fail(
        self: &Rc<Self>,
        disk: String,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        if let Err(e) = self.begin_online_mutation("fail") {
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
        let member_meta =
            PayloadPartUuid::try_new(guid).and_then(|p| self.config.current().0.member(p).cloned());
        let member_name = member_meta
            .as_ref()
            .map(ferraid_core::meta::MemberMeta::label)
            .unwrap_or(disk);
        if let Err(e) = reject_if_clearing(
            "fail",
            &member_name,
            member_meta.as_ref().map(|m| m.state),
            self.core.disk_health(dref),
        ) {
            reply(Err(e));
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
        let (doc, seqno) = self.config.current();
        let spec = online_action_target_disk(action);
        let target_member = match self.resolve(spec) {
            Ok((dref, guid, role)) => {
                let member_meta = PayloadPartUuid::try_new(guid).and_then(|p| doc.member(p));
                let name = member_meta
                    .map(|m| m.label())
                    .unwrap_or_else(|| spec.to_string());
                reject_if_clearing(
                    online_action_verb(action),
                    &name,
                    member_meta.map(|m| m.state),
                    self.core.disk_health(dref),
                )
                .map_err(|msg| CoordRpcError::err(RpcErrorCode::InvalidState, msg))?;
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
            config_placement: doc.config_placement,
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
        if let Err(err) = self.check_online_mutation(None) {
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

        let replace_target_info = match (&action, &inputs.target_member) {
            (PlanAction::DiskReplace { new_dev, .. }, Some((_, g, r, _))) => {
                Some((PathBuf::from(new_dev), self.dev_inode(*g), *r))
            }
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
                        config_placement: inputs.config_placement,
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
                        let verified = verify_classified_target(
                            path,
                            backing,
                            Some(inspected),
                            is_self,
                            role,
                            force,
                        )
                        .map_err(|msg| CoordRpcError::err(RpcErrorCode::InvalidState, msg))?;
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
            if let Err(err) = state.check_online_mutation(None) {
                let _ = done.send(Err(err));
                return;
            }
            if let Err(err) = state.check_expected_seqno(&expected_fingerprint, expected_seqno) {
                let _ = done.send(Err(err));
                return;
            }

            state.dispatch_action_with_target(action, force, pre_verified.map(Box::new), done);
        });
    }
}

struct OwnedOnlinePlanInputs {
    pool_name: String,
    pool_guid: Guid,
    config_placement: ConfigPlacement,
    config_seqno: u64,
    healthy_parity_count: u32,
    degraded_member_count: u32,
    target_member: Option<(String, Guid, MemberRole, Option<PathBuf>)>,
}

/// Shared online read-only / resyncing precondition check reused across
/// `PreviewPlan`, `Execute`, `DiskFail`, `Replace`/`Reattach`, and `Scrub`.
pub(super) fn check_online_preconditions(
    read_only: bool,
    resyncing: bool,
    op: Option<&str>,
) -> Result<(), CoordRpcError> {
    if read_only {
        let msg = match op {
            Some(op) => format!("array is mounted read-only; `{op}` is disabled"),
            None => "array is mounted read-only; mutations are disabled".to_string(),
        };
        return Err(CoordRpcError::err(RpcErrorCode::InvalidState, msg));
    }
    if resyncing {
        return Err(CoordRpcError::err(
            RpcErrorCode::InvalidState,
            "array is resyncing",
        ));
    }
    Ok(())
}

fn online_action_verb(action: &PlanAction) -> &'static str {
    match action {
        PlanAction::DiskFail { .. } => "fail",
        PlanAction::DiskReplace { .. } => "replace",
        PlanAction::DiskReattach { .. } => "reattach",
    }
}

fn reject_if_clearing(
    verb: &str,
    member_name: &str,
    state: Option<MemberState>,
    health: Option<DiskHealth>,
) -> Result<(), String> {
    if state == Some(MemberState::Clearing)
        || matches!(
            health,
            Some(DiskHealth::Clearing | DiskHealth::ClearingFailed)
        )
    {
        return Err(format!(
            "cannot {verb} clearing data member '{member_name}': stop the pool and run \
             `ferraid disk remove` to drop it without parity resync"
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
    let mut missing_data = 0u32;
    for (role, h) in iter {
        match role {
            MemberRole::Parity if h == DiskHealth::Healthy => healthy_parity += 1,
            MemberRole::Data
                if matches!(
                    h,
                    DiskHealth::Failed | DiskHealth::Absent | DiskHealth::Rebuilding
                ) =>
            {
                missing_data += 1;
            }
            _ => {}
        }
    }
    (healthy_parity, missing_data)
}

/// Derive a stateless [`ActionPlan`] for an online mutation strictly from the
/// latest published [`CoreSnapshot`] without touching `ferraid-coord`'s mailbox.
pub(crate) fn preview_online_plan(
    snap: &CoreSnapshot,
    action: &PlanAction,
) -> Result<ActionPlan, CoordRpcError> {
    let resyncing = snap.status.op(OpKind::Resync).is_some();
    check_online_preconditions(snap.status.read_only, resyncing, None)?;

    let spec = online_action_target_disk(action);
    let m = super::resolve_member_by_spec(
        &snap.status.members,
        spec,
        |m| m.label(),
        |m| m.guid,
        |m| m.dev_path.as_str(),
    )
    .map_err(|e| CoordRpcError::err(RpcErrorCode::NotFound, e))?;
    reject_if_clearing(
        online_action_verb(action),
        &m.label(),
        Some(m.state),
        Some(m.health),
    )
    .map_err(|msg| CoordRpcError::err(RpcErrorCode::InvalidState, msg))?;
    let rec_path = (!m.dev_path.is_empty()).then(|| PathBuf::from(&m.dev_path));
    let target_member = Some((m.label(), m.guid, m.role, rec_path));

    let (healthy_parity_count, degraded_member_count) =
        count_health_summary(snap.status.members.iter().map(|m| (m.role, m.health)));

    let ctx = OnlinePoolContext {
        pool_name: &snap.status.array_name,
        pool_guid: snap.status.array_guid,
        config_placement: snap.status.metadata.config_placement,
        config_seqno: snap.status.config_seqno,
        healthy_parity_count,
        degraded_member_count,
        target_member,
    };

    plan_online_action(action, &ctx, None)
        .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidRequest, e.to_string()))
}
