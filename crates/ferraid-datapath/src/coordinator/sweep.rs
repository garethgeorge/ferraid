//! Online consistency sweeps (`Scrub` and `Verify`) on `ferraid-coord`.

use std::rc::Rc;
use std::sync::mpsc;

use ferraid_core::array::{OpKind, OpUnit, Progress, ScrubReport, VerifyReport};
use ferraid_proto::rpc::RpcErrorCode;
use ferraid_proto::status::{JobHandle, JobOutcome, JobTerminalState, LiveJobSnapshot};

use super::CoordState;
use super::admin_ops::check_online_preconditions;
use super::jobs::{BackgroundJob, JobRegistry, StepJobOutcome, drive_step_job};
use super::mailbox::CoordRpcError;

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

impl CoordState {
    pub(super) fn on_scrub(
        self: &Rc<Self>,
        verify_only: bool,
        done: mpsc::Sender<Result<JobHandle, CoordRpcError>>,
    ) {
        if let Err(err) = check_online_preconditions(
            !verify_only && self.boot.read_only,
            self.jobs.recovery.running(),
            Some("scrub"),
        ) {
            let _ = done.send(Err(err));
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
        self.publish_job_started(job, None, kind.empty_snapshot(total));
        let _ = done.send(Ok(JobHandle::new(op, self.boot.boot_id, job_id)));

        let state = Rc::clone(self);
        self.spawn(async move {
            let label = op.name();
            let pacer = state.job_pacer();
            let (outcome, terminal) = match kind {
                SweepKind::Scrub => {
                    let step_out = drive_step_job(
                        &state.jobs.scrub,
                        &state.shutdown_flag,
                        Some(&pacer),
                        |step_bytes| state.core.scrub_step(step_bytes),
                        || state.core.cancel_scrub(),
                        |r| LiveJobSnapshot::Scrub(r.clone()),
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
                    let step_out = drive_step_job(
                        &state.jobs.verify,
                        &state.shutdown_flag,
                        Some(&pacer),
                        |step_bytes| state.core.verify_step(step_bytes),
                        || state.core.cancel_verify(),
                        |r| LiveJobSnapshot::Verify(r.clone()),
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
                if !state.boot.read_only {
                    state.persist_last_sweep_offload(summary.clone()).await;
                }
                *state.last_sweep.borrow_mut() = Some(summary);
            }
            state.finish_job(job, completed);
        });
    }
}
