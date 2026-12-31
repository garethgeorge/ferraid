//! Boot-time dirty-region recovery driver (`run_recovery`) and coordinator
//! boot-recovery orchestration (`CoordState::start_boot_recovery`).

use std::cell::Cell;
use std::rc::Rc;

use ferraid_core::array::{ArrayError, OpKind, OpUnit, Progress, RecoveryReport};
use ferraid_core::layout::SWEEP_CHUNK_BYTES;
use ferraid_proto::status::{EventKind, JobOutcome, JobTerminalState, LiveJobSnapshot, Severity};

use super::boot::{
    BootError, BootPhase, BootReadySender, ClearTargetPlan, RecoveryOutcome, SyncParityTargetPlan,
};
use super::jobs::BackgroundJob;
use super::replace::ReplaceParams;
use super::{CoordState, Core};

/// Bytes processed per `recover_step_bytes` batch during boot recovery
/// (1 internal [`SWEEP_CHUNK_BYTES`] = 256 KiB wave per cooperative yield).
pub(crate) const RECOVERY_STEP_BYTES: u64 = SWEEP_CHUNK_BYTES;

/// Drive boot-time dirty-region recovery to completion using byte-bounded
/// batches (`recover_step_bytes`), updating progress snapshots after each
/// batch and aborting cleanly on shutdown.
pub(crate) async fn run_recovery(
    core: &Core,
    job: &BackgroundJob,
    shutdown: &Cell<bool>,
    mut on_progress: impl FnMut(),
) -> Result<Option<RecoveryReport>, ArrayError> {
    let plan = core.recover_step_bytes(0).await?;
    job.publish_snapshot(LiveJobSnapshot::Resync(plan));
    on_progress();
    if plan.progress.done {
        return Ok(Some(plan));
    }
    loop {
        if shutdown.get() {
            return Ok(None);
        }
        let r = core.recover_step_bytes(RECOVERY_STEP_BYTES).await?;
        job.publish_snapshot(LiveJobSnapshot::Resync(r));
        on_progress();
        if r.progress.done {
            return Ok(Some(r));
        }
    }
}

impl CoordState {
    /// Start boot-time dirty-region recovery (or complete immediately in
    /// read-only mode), notifying `ready_tx` and chaining any boot background
    /// jobs (`resume_rebuild` -> `ClearJob` -> `SyncParityJob`) once recovery
    /// completes cleanly.
    pub(super) fn start_boot_recovery(
        self: &Rc<Self>,
        read_only: bool,
        read_only_was_clean: bool,
        resume_rebuild: Option<ReplaceParams>,
        clear_data_plans: Vec<ClearTargetPlan>,
        sync_parity_plans: Vec<SyncParityTargetPlan>,
        ready_tx: BootReadySender,
    ) {
        if read_only {
            if let Some(warn) = self.read_only_dirty_degraded_warning() {
                log::warn!("{warn}");
            }
            let report = RecoveryReport {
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
                was_clean: read_only_was_clean,
            };
            self.core.set_now_ticks(self.now_ticks_ms());
            self.jobs.finish_job(
                &self.jobs.recovery,
                self.jobs
                    .recovery
                    .complete(JobOutcome::Resync { report }, JobTerminalState::Succeeded),
            );
            self.sync_array_state();
            self.publish_snapshot();
            ready_tx.send(Ok(RecoveryOutcome {
                recovered_regions: 0,
                was_clean: read_only_was_clean,
            }));
            return;
        }

        let st = Rc::clone(self);
        self.spawn(async move {
            st.peek.emit_event(
                Severity::Info,
                EventKind::JobStarted {
                    op: OpKind::Resync,
                    disk: None,
                    guid: None,
                },
            );
            let st_prog = Rc::clone(&st);
            match run_recovery(&st.core, &st.jobs.recovery, &st.shutdown_flag, move || {
                st_prog.publish_snapshot();
            })
            .await
            {
                Ok(Some(r)) => {
                    st.core.set_now_ticks(st.now_ticks_ms());
                    log::info!(
                        "recovery: clean={} regions={} bytes={}",
                        r.was_clean,
                        r.progress.total,
                        r.bytes_rewritten
                    );
                    let outcome = RecoveryOutcome {
                        recovered_regions: r.progress.total,
                        was_clean: r.was_clean,
                    };
                    st.finish_job(
                        &st.jobs.recovery,
                        st.jobs.recovery.complete(
                            JobOutcome::Resync { report: r },
                            JobTerminalState::Succeeded,
                        ),
                    );
                    if !clear_data_plans.is_empty() {
                        *st.pending_clear_data.borrow_mut() = clear_data_plans;
                    }
                    if !sync_parity_plans.is_empty() {
                        *st.pending_sync_parity.borrow_mut() = sync_parity_plans;
                    }
                    if let Some(plan) = resume_rebuild {
                        st.start_resumed_rebuild(plan);
                    } else {
                        st.maybe_start_next_pending_boot_job();
                    }
                    ready_tx.send(Ok(outcome));
                }
                Ok(None) => {
                    // Intentionally keep `st.jobs.recovery` active (do NOT call
                    // `finish_job`) until coordinator teardown: `admin.sock`,
                    // `mon.sock`, and the 1 s `hk_task` are already live during
                    // boot recovery, so clearing `jobs.recovery.running()` before
                    // `abort_boot` finishes would unblock `run_idle_clear`,
                    // online admin RPCs, and emit a spurious `Resyncing -> Healthy`
                    // state transition.
                    log::info!("recovery interrupted by shutdown; resumes on the next start");
                    st.publish_snapshot();
                    st.peek.emit_event(
                        Severity::Warn,
                        EventKind::JobFinished {
                            op: OpKind::Resync,
                            disk: None,
                            guid: None,
                            error: None,
                            aborted: true,
                        },
                    );
                    ready_tx.send(Err(BootError::new(
                        BootPhase::Recovery,
                        anyhow::anyhow!("shut down during recovery"),
                    )));
                }
                Err(e) => {
                    // Keep `st.jobs.recovery` active (same gating invariant as
                    // `Ok(None)` above) and latch `shutdown_flag` immediately so
                    // `hk_task` stops before `abort_boot` tears down the loop.
                    st.shutdown_flag.set(true);
                    let msg = format!("recovery failed: {e}");
                    log::error!("{msg}");
                    st.publish_snapshot();
                    st.peek.emit_event(
                        Severity::Error,
                        EventKind::JobFinished {
                            op: OpKind::Resync,
                            disk: None,
                            guid: None,
                            error: Some(msg),
                            aborted: false,
                        },
                    );
                    ready_tx.send(Err(BootError::new(BootPhase::Recovery, e)));
                }
            }
        });
    }
}
