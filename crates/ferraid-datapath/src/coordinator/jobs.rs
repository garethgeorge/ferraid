//! Reusable bookkeeping cell for background storage work (`Recovery`,
//! `Rebuild`, `Scrub`, `Verify`, `IdleClear`), cooperative `Cancel`/`Pause`
//! tokens, and the async step drivers.
//!
//! Sliding-window rate/ETA calculation (`RateWindow`) does NOT live here — it
//! runs strictly inside `ferraid-obs` from published [`RawJobProgress`]
//! snapshots.
//!
//! Preserves the two load-bearing publication orderings:
//! 1. **Acceptance before reply:** call [`BackgroundJob::publish_snapshot`]
//!    (and publish [`CoreStateSnapshot`]) BEFORE replying acceptance so a
//!    racing status read never sees an accepted job as absent.
//! 2. **Outcome before progress clears:** [`BackgroundJob::finish`] records
//!    `last` FIRST, then clears the in-flight snapshot and running flag so
//!    "progress gone" always implies "outcome visible".

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use ferraid_core::array::{
    ArrayError, OpKind, OpUnit, Progress, RecoveryReport, ScrubReport, VerifyReport,
};
use ferraid_proto::rpc::{JobAction, RpcErrorCode};
use ferraid_proto::status::{
    EventKind, IdleClearSummary, LiveJobSnapshot, RebuildSummary, RecoverySummary, ScrubSummary,
    Severity, VerifySummary,
};

use super::boot::{PendingResumeRebuild, RecoveryOutcome};
use super::mailbox::{CoordMsg, CoordRpcError, DoorbellChannel};
use super::peek::{PeekHandle, RawJobProgress};
use super::{CoordState, Core};

/// Cooperative single-threaded `Cancel` / `Pause` / `Resume` control tokens.
///
/// Checked strictly between `*_step()` batches (never while holding a stripe
/// lock). Pausing parks the driver future on a single `Cell<Option<Waker>>`
/// until resumed, cancelled, or shut down.
pub(crate) struct JobControlTokens {
    cancelled: Cell<bool>,
    paused: Cell<bool>,
    waker: Cell<Option<Waker>>,
}

impl JobControlTokens {
    pub(crate) fn new() -> Self {
        Self {
            cancelled: Cell::new(false),
            paused: Cell::new(false),
            waker: Cell::new(None),
        }
    }

    pub(crate) fn reset(&self) {
        self.cancelled.set(false);
        self.paused.set(false);
        let _ = self.waker.take();
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.get()
    }

    pub(crate) fn is_paused(&self) -> bool {
        self.paused.get()
    }

    pub(crate) fn request_cancel(&self) {
        self.cancelled.set(true);
        self.paused.set(false);
        self.wake();
    }

    /// Returns `true` if transitioned from running -> paused.
    pub(crate) fn request_pause(&self) -> bool {
        if self.paused.get() || self.cancelled.get() {
            return false;
        }
        self.paused.set(true);
        true
    }

    /// Returns `true` if transitioned from paused -> running.
    pub(crate) fn request_resume(&self) -> bool {
        if !self.paused.get() {
            return false;
        }
        self.paused.set(false);
        self.wake();
        true
    }

    /// Wake any parked paused task (e.g. on coordinator shutdown).
    pub(crate) fn wake(&self) {
        if let Some(w) = self.waker.take() {
            w.wake();
        }
    }

    /// Park cleanly while paused until resumed, cancelled, or `shutdown` flips
    /// to `true`. Never holds a stripe lock.
    pub(crate) async fn wait_if_paused(&self, shutdown: &Cell<bool>) {
        struct PauseWait<'a> {
            tokens: &'a JobControlTokens,
            shutdown: &'a Cell<bool>,
        }
        impl Future for PauseWait<'_> {
            type Output = ();

            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
                if !self.tokens.paused.get() || self.tokens.cancelled.get() || self.shutdown.get() {
                    return Poll::Ready(());
                }
                self.tokens.waker.set(Some(cx.waker().clone()));
                Poll::Pending
            }
        }
        PauseWait {
            tokens: self,
            shutdown,
        }
        .await;
    }
}

/// Bookkeeping for one class of background work: an at-most-one-running flag,
/// its current [`LiveJobSnapshot`], cooperative [`JobControlTokens`], and the
/// last completed outcome `O`.
pub(crate) struct BackgroundJob<O> {
    running: Cell<bool>,
    cancellable: Cell<bool>,
    unit_bytes: Cell<u64>,
    snapshot: RefCell<Option<LiveJobSnapshot>>,
    tokens: JobControlTokens,
    last: RefCell<Option<O>>,
    started: Cell<Option<Instant>>,
}

impl<O> BackgroundJob<O> {
    pub(crate) fn new(unit_bytes: u64, cancellable: bool) -> Self {
        Self {
            running: Cell::new(false),
            cancellable: Cell::new(cancellable),
            unit_bytes: Cell::new(unit_bytes),
            snapshot: RefCell::new(None),
            tokens: JobControlTokens::new(),
            last: RefCell::new(None),
            started: Cell::new(None),
        }
    }

    /// A job born already running (boot recovery driver).
    pub(crate) fn new_running(
        initial: LiveJobSnapshot,
        unit_bytes: u64,
        cancellable: bool,
    ) -> Self {
        Self {
            running: Cell::new(true),
            cancellable: Cell::new(cancellable),
            unit_bytes: Cell::new(unit_bytes),
            snapshot: RefCell::new(Some(initial)),
            tokens: JobControlTokens::new(),
            last: RefCell::new(None),
            started: Cell::new(Some(Instant::now())),
        }
    }

    /// Initial boot-time recovery job, born running before the first step.
    pub(crate) fn new_boot_recovery(region_size: u64) -> Self {
        Self::new_running(
            LiveJobSnapshot::Recovery(RecoveryReport {
                progress: Progress {
                    kind: OpKind::Recovery,
                    unit: OpUnit::Regions,
                    cursor: 0,
                    total: 0,
                    done: false,
                },
                granules_rewritten: 0,
                unrecoverable_granules: 0,
                was_clean: false,
            }),
            region_size,
            false,
        )
    }

    /// Claim the single running slot and reset control tokens.
    pub(crate) fn try_begin(&self) -> bool {
        if self.running.get() {
            return false;
        }
        self.running.set(true);
        self.tokens.reset();
        self.started.set(Some(Instant::now()));
        true
    }

    /// Roll back a [`Self::try_begin`] rejected by a pre-flight check without
    /// disturbing `last`.
    pub(crate) fn abort(&self) {
        self.tokens.reset();
        self.running.set(false);
    }

    pub(crate) fn running(&self) -> bool {
        self.running.get()
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.tokens.is_cancelled()
    }

    pub(crate) fn request_cancel(&self) -> bool {
        if !self.running.get() || !self.cancellable.get() {
            return false;
        }
        self.tokens.request_cancel();
        true
    }

    pub(crate) fn request_pause(&self) -> bool {
        if !self.running.get() || !self.cancellable.get() {
            return false;
        }
        self.tokens.request_pause()
    }

    pub(crate) fn request_resume(&self) -> bool {
        if !self.running.get() || !self.cancellable.get() {
            return false;
        }
        self.tokens.request_resume()
    }

    pub(crate) fn wake_for_shutdown(&self) {
        self.tokens.wake();
    }

    pub(crate) async fn wait_if_paused(&self, shutdown: &Cell<bool>) {
        self.tokens.wait_if_paused(shutdown).await;
    }

    /// Update the in-flight [`LiveJobSnapshot`].
    pub(crate) fn publish_snapshot(&self, snap: LiveJobSnapshot) {
        *self.snapshot.borrow_mut() = Some(snap);
    }

    /// Complete the run: record `outcome` into `last` FIRST, then clear the
    /// snapshot, reset control tokens, and clear the running flag.
    pub(crate) fn finish(&self, outcome: Option<O>) {
        *self.last.borrow_mut() = outcome;
        *self.snapshot.borrow_mut() = None;
        self.tokens.reset();
        self.running.set(false);
    }

    /// Snapshot raw active progress for [`super::peek::CoreStateSnapshot`], or
    /// `None` when idle.
    pub(crate) fn raw_progress(&self) -> Option<RawJobProgress> {
        let snapshot = self.snapshot.borrow().clone()?;
        Some(RawJobProgress {
            snapshot,
            unit_bytes: self.unit_bytes.get(),
            elapsed_ms: self.elapsed_ms(),
            paused: self.tokens.is_paused(),
            cancellable: self.cancellable.get(),
        })
    }

    pub(crate) fn elapsed_ms(&self) -> u64 {
        self.started
            .get()
            .map(|t| t.elapsed().as_millis() as u64)
            .unwrap_or(0)
    }
}

impl<O: Clone> BackgroundJob<O> {
    pub(crate) fn last(&self) -> Option<O> {
        self.last.borrow().clone()
    }
}

/// Centralized owner of all 5 coordinator background job slots (`rebuild`,
/// `scrub`, `verify`, `recovery`, `idle_clear`) plus uniform shutdown wakeup,
/// active-progress collection, and cooperative job control dispatch.
pub(crate) struct JobRegistry {
    pub(crate) rebuild: BackgroundJob<RebuildSummary>,
    pub(crate) scrub: BackgroundJob<ScrubSummary>,
    pub(crate) verify: BackgroundJob<VerifySummary>,
    pub(crate) recovery: BackgroundJob<RecoverySummary>,
    pub(crate) idle_clear: BackgroundJob<IdleClearSummary>,
}

impl JobRegistry {
    pub(crate) fn new(granule_size: u64, region_size: u64) -> Self {
        Self {
            rebuild: BackgroundJob::new(granule_size, true),
            scrub: BackgroundJob::new(granule_size, true),
            verify: BackgroundJob::new(granule_size, true),
            recovery: BackgroundJob::new_boot_recovery(region_size),
            idle_clear: BackgroundJob::new(region_size, false),
        }
    }

    /// Wake any cooperatively paused background jobs so shutdown drains cleanly
    /// instead of wedging on `inflight > 0`.
    pub(crate) fn wake_all_for_shutdown(&self) {
        self.rebuild.wake_for_shutdown();
        self.scrub.wake_for_shutdown();
        self.verify.wake_for_shutdown();
    }

    /// Collect raw progress snapshots for every currently active user-visible
    /// background job.
    pub(crate) fn collect_active_progress(&self) -> Vec<RawJobProgress> {
        [
            self.recovery.raw_progress(),
            self.rebuild.raw_progress(),
            self.scrub.raw_progress(),
            self.verify.raw_progress(),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// Apply a cooperative `Pause` / `Resume` / `Cancel` control action to the
    /// named background job, emitting `JobPaused`/`JobResumed` transitions.
    pub(crate) fn apply_control(
        &self,
        op: OpKind,
        action: JobAction,
        peek: &PeekHandle,
    ) -> Result<(), CoordRpcError> {
        match op {
            OpKind::Recovery | OpKind::IdleClear => Err(CoordRpcError::err(
                RpcErrorCode::InvalidRequest,
                format!("{} cannot be paused or cancelled", op.name()),
            )),
            OpKind::Scrub => apply_job_control_to(op, action, &self.scrub, peek),
            OpKind::Verify => apply_job_control_to(op, action, &self.verify, peek),
            OpKind::Rebuild => apply_job_control_to(op, action, &self.rebuild, peek),
        }
    }
}

fn apply_job_control_to<O>(
    op: OpKind,
    action: JobAction,
    job: &BackgroundJob<O>,
    peek: &PeekHandle,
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
                peek.record_transition(Severity::Info, EventKind::JobPaused { op }, true);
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
                peek.record_transition(Severity::Info, EventKind::JobResumed { op }, true);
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

/// Drive boot-time dirty-region recovery to completion, updating progress
/// snapshots after each region and aborting cleanly on shutdown.
pub(crate) async fn run_recovery<O>(
    core: &Core,
    job: &BackgroundJob<O>,
    shutdown: &Cell<bool>,
    mut on_progress: impl FnMut(),
) -> Result<Option<RecoveryReport>, ArrayError> {
    let plan = core.recover_step(0).await?;
    job.publish_snapshot(LiveJobSnapshot::Recovery(plan));
    on_progress();
    if plan.progress.done {
        return Ok(Some(plan));
    }
    loop {
        if shutdown.get() {
            return Ok(None);
        }
        let r = core.recover_step(1).await?;
        job.publish_snapshot(LiveJobSnapshot::Recovery(r));
        on_progress();
        if r.progress.done {
            return Ok(Some(r));
        }
    }
}

/// Drive one dwell-based lazy intent-clear pass (`core.clear_idle`) and return
/// the completed [`IdleClearSummary`] plus optional error string for transition
/// emission.
pub(crate) async fn run_idle_clear(
    core: &Core,
    job: &BackgroundJob<IdleClearSummary>,
    now_ms: u64,
    dwell_ms: u64,
) -> (IdleClearSummary, Option<String>) {
    let (cleared_regions, error) = match core.clear_idle(now_ms, dwell_ms).await {
        Ok(0) => (0, None),
        Ok(n) => {
            log::debug!("cleared {n} idle intent region(s)");
            (n, None)
        }
        Err(e) => {
            log::warn!("clear_idle failed: {e}");
            (0, Some(e.to_string()))
        }
    };
    let summary = IdleClearSummary {
        cleared_regions,
        duration_ms: job.elapsed_ms(),
        error: error.clone(),
    };
    (summary, error)
}

/// Outcome of driving a cooperative step-based background job: completed,
/// cancelled, interrupted by shutdown, or errored.
#[derive(Debug)]
pub(crate) enum StepJobOutcome<R> {
    Done(R),
    Cancelled(Option<R>),
    Interrupted(Option<R>),
    Failed(Option<R>, ArrayError),
}

/// Generic cooperative async driver for pauseable/cancellable background jobs
/// (`Scrub`, `Verify`, `Rebuild`), with an optional async `after_step` hook
/// invoked after each non-terminal step (e.g. rebuild checkpointing).
///
/// Checks pause, cancel, and shutdown strictly between `step_fn` batches (never
/// holding stripe locks while parked), publishes snapshots on every step, and
/// delivers newly sampled items via `extract_items` + `on_item`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn drive_step_job_with_hook<O, R, StepFut, HookFut>(
    job: &BackgroundJob<O>,
    shutdown: &Cell<bool>,
    mut step_fn: impl FnMut() -> StepFut,
    mut cancel_fn: impl FnMut() -> Option<R>,
    mut to_snapshot: impl FnMut(&R) -> LiveJobSnapshot,
    mut is_done: impl FnMut(&R) -> bool,
    mut extract_items: impl FnMut(&R) -> &[u64],
    mut on_item: impl FnMut(u64),
    mut after_step: impl FnMut(&R) -> HookFut,
) -> StepJobOutcome<R>
where
    StepFut: Future<Output = Result<R, ArrayError>>,
    HookFut: Future<Output = ()>,
{
    let mut last: Option<R> = None;
    let mut reported_items = 0usize;
    loop {
        job.wait_if_paused(shutdown).await;
        if job.is_cancelled() {
            return StepJobOutcome::Cancelled(cancel_fn().or(last));
        }
        if shutdown.get() {
            return StepJobOutcome::Interrupted(last);
        }
        match step_fn().await {
            Ok(r) => {
                let items = extract_items(&r);
                if items.len() > reported_items {
                    for &item in &items[reported_items..] {
                        on_item(item);
                    }
                    reported_items = items.len();
                }
                let done = is_done(&r);
                job.publish_snapshot(to_snapshot(&r));
                if done {
                    return StepJobOutcome::Done(r);
                }
                after_step(&r).await;
                last = Some(r);
            }
            Err(e) => return StepJobOutcome::Failed(last, e),
        }
    }
}

/// Generic cooperative async step driver without a post-step async hook.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn drive_step_job<O, R, StepFut>(
    job: &BackgroundJob<O>,
    shutdown: &Cell<bool>,
    step_fn: impl FnMut() -> StepFut,
    cancel_fn: impl FnMut() -> Option<R>,
    to_snapshot: impl FnMut(&R) -> LiveJobSnapshot,
    is_done: impl FnMut(&R) -> bool,
    extract_items: impl FnMut(&R) -> &[u64],
    on_item: impl FnMut(u64),
) -> StepJobOutcome<R>
where
    StepFut: Future<Output = Result<R, ArrayError>>,
{
    drive_step_job_with_hook(
        job,
        shutdown,
        step_fn,
        cancel_fn,
        to_snapshot,
        is_done,
        extract_items,
        on_item,
        |_| std::future::ready(()),
    )
    .await
}

/// Background scrub driver: steps `ArrayCore::scrub_step` with cooperative
/// pause/cancel between batches and notifies `on_repaired` for newly repaired
/// granules in the sample.
pub(crate) async fn run_scrub<O>(
    core: &Core,
    job: &BackgroundJob<O>,
    shutdown: &Cell<bool>,
    on_repaired: impl FnMut(u64),
) -> StepJobOutcome<ScrubReport> {
    drive_step_job(
        job,
        shutdown,
        || core.scrub_step(32),
        || core.cancel_scrub(),
        |r| LiveJobSnapshot::Scrub(r.clone()),
        |r| r.progress.done,
        |r| &r.repairs.items,
        on_repaired,
    )
    .await
}

/// Background read-only verify driver: steps `ArrayCore::verify_step` with
/// cooperative pause/cancel between batches and zero disk writes.
pub(crate) async fn run_verify<O>(
    core: &Core,
    job: &BackgroundJob<O>,
    shutdown: &Cell<bool>,
    on_mismatch: impl FnMut(u64),
) -> StepJobOutcome<VerifyReport> {
    drive_step_job(
        job,
        shutdown,
        || core.verify_step(32),
        || core.cancel_verify(),
        |r| LiveJobSnapshot::Verify(r.clone()),
        |r| r.progress.done,
        |r| &r.mismatches.items,
        on_mismatch,
    )
    .await
}

impl CoordState {
    /// Complete a background job with the load-bearing publication ordering:
    /// record `summary` into `job.last` BEFORE clearing active progress, check
    /// array state transitions, publish a fresh [`CoreStateSnapshot`], and emit
    /// `EventKind::JobFinished`.
    pub(super) fn finish_job<O>(
        &self,
        job: &BackgroundJob<O>,
        op: OpKind,
        summary: O,
        error: Option<String>,
        aborted: bool,
    ) {
        let event_err = if aborted { None } else { error };
        job.finish(Some(summary));
        self.check_state_transition();
        self.publish_core_snapshot();
        self.peek.record_transition(
            if event_err.is_some() {
                Severity::Error
            } else if aborted {
                Severity::Warn
            } else {
                Severity::Info
            },
            EventKind::JobFinished {
                op,
                error: event_err,
                aborted,
            },
            true,
        );
    }

    /// Start boot-time dirty-region recovery (or complete immediately in
    /// read-only mode), notifying `ready_tx` and resuming any checkpointed
    /// rebuild once recovery completes cleanly.
    pub(super) fn start_boot_recovery(
        self: &Rc<Self>,
        read_only: bool,
        read_only_was_clean: bool,
        resume_rebuild: Option<PendingResumeRebuild>,
        ready_tx: mpsc::Sender<Result<RecoveryOutcome, String>>,
    ) {
        if read_only {
            let report = RecoveryReport {
                progress: Progress {
                    kind: OpKind::Recovery,
                    unit: OpUnit::Regions,
                    cursor: 0,
                    total: 0,
                    done: true,
                },
                granules_rewritten: 0,
                unrecoverable_granules: 0,
                was_clean: read_only_was_clean,
            };
            self.jobs.recovery.finish(Some(RecoverySummary {
                report,
                duration_ms: self.jobs.recovery.elapsed_ms(),
                error: None,
            }));
            self.check_state_transition();
            self.publish_core_snapshot();
            self.peek.notify_snapshot_changed();
            let _ = ready_tx.send(Ok(RecoveryOutcome {
                recovered_regions: 0,
                was_clean: read_only_was_clean,
            }));
            return;
        }

        let st = Rc::clone(self);
        self.spawn(async move {
            st.peek.record_transition(
                Severity::Info,
                EventKind::JobStarted {
                    op: OpKind::Recovery,
                },
                true,
            );
            let st_prog = Rc::clone(&st);
            match run_recovery(&st.core, &st.jobs.recovery, &st.shutdown_flag, move || {
                st_prog.publish_core_snapshot();
            })
            .await
            {
                Ok(Some(r)) => {
                    log::info!(
                        "recovery: clean={} regions={} granules={}",
                        r.was_clean,
                        r.progress.total,
                        r.granules_rewritten
                    );
                    let outcome = RecoveryOutcome {
                        recovered_regions: r.progress.total,
                        was_clean: r.was_clean,
                    };
                    st.finish_job(
                        &st.jobs.recovery,
                        OpKind::Recovery,
                        RecoverySummary {
                            report: r,
                            duration_ms: st.jobs.recovery.elapsed_ms(),
                            error: None,
                        },
                        None,
                        false,
                    );
                    if let Some(plan) = resume_rebuild {
                        st.start_resumed_rebuild(plan);
                    }
                    let _ = ready_tx.send(Ok(outcome));
                }
                Ok(None) => {
                    log::info!("recovery interrupted by shutdown; resumes on the next start");
                    st.publish_core_snapshot();
                    st.peek.record_transition(
                        Severity::Warn,
                        EventKind::JobFinished {
                            op: OpKind::Recovery,
                            error: None,
                            aborted: true,
                        },
                        true,
                    );
                    let _ = ready_tx.send(Err("shut down during recovery".into()));
                }
                Err(e) => {
                    let msg = format!("recovery failed: {e}");
                    log::error!("{msg}");
                    st.publish_core_snapshot();
                    st.peek.record_transition(
                        Severity::Error,
                        EventKind::JobFinished {
                            op: OpKind::Recovery,
                            error: Some(msg.clone()),
                            aborted: false,
                        },
                        true,
                    );
                    let _ = ready_tx.send(Err(msg));
                }
            }
        });
    }
}

/// Fixed-cadence storage-only housekeeping timer (`ferraid-hk`), stopped and
/// joined automatically when dropped on coordinator exit.
pub(super) struct HousekeepingTimer {
    stop: Arc<(Mutex<bool>, Condvar)>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl HousekeepingTimer {
    pub(super) fn spawn(
        channel: Arc<DoorbellChannel<CoordMsg>>,
        started_at: Instant,
        interval: Duration,
    ) -> Result<Self> {
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let stop_bg = Arc::clone(&stop);
        let join = std::thread::Builder::new()
            .name("ferraid-hk".into())
            .spawn(move || {
                let (lock, cv) = &*stop_bg;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*guard {
                    let (g, timeout) = cv
                        .wait_timeout(guard, interval)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = g;
                    if *guard {
                        break;
                    }
                    if timeout.timed_out() {
                        drop(guard);
                        channel.push(CoordMsg::HousekeepingTick {
                            now_ms: started_at.elapsed().as_millis() as u64,
                        });
                        guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    }
                }
            })
            .context("spawn housekeeping timer thread")?;
        Ok(Self {
            stop,
            join: Some(join),
        })
    }
}

impl Drop for HousekeepingTimer {
    fn drop(&mut self) {
        let (lock, cv) = &*self.stop;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cv.notify_all();
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::{ArrayStats, BoundedSample};
    use ferraid_core::meta::{Guid, MetadataMode, ParityScheme};
    use ferraid_proto::status::{ArrayState, MetadataStatus};

    use super::super::peek::CoreStateSnapshot;

    fn test_peek() -> PeekHandle {
        PeekHandle::new(CoreStateSnapshot {
            snapshot_version: 0,
            boot_id: 1,
            started_at: Instant::now(),
            array_name: "tank".into(),
            array_guid: Guid([0x11; 32]),
            config_seqno: 1,
            state: ArrayState::Healthy,
            stats: ArrayStats::default(),
            dirty_regions: 0,
            members: Vec::new(),
            disk_telemetry: Vec::new(),
            active_jobs: Vec::new(),
            last_rebuild: None,
            last_scrub: None,
            last_verify: None,
            last_recovery: None,
            last_idle_clear: None,
            granule_size: 4096,
            region_size: 65536,
            parity_cover: 65536,
            metadata_mode: MetadataMode::Gpt,
            metadata: MetadataStatus::default(),
            parity_scheme: ParityScheme::Native,
            read_only: false,
            intent_degraded: false,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
            config_redundancy_warning: None,
            vdevs: Vec::new(),
            user_recovery_unavailable: false,
        })
    }

    fn scrub_report(cursor: u64, total: u64, done: bool, items: &[u64]) -> ScrubReport {
        ScrubReport {
            progress: Progress {
                kind: OpKind::Scrub,
                unit: OpUnit::Granules,
                cursor,
                total,
                done,
            },
            clean: cursor.saturating_sub(items.len() as u64),
            repaired_parity: items.len() as u64,
            repairs: BoundedSample {
                items: items.to_vec(),
                dropped: 0,
            },
            aborted: false,
        }
    }

    #[test]
    fn drive_step_job_completes_normally_and_emits_incremental_items() {
        let job = BackgroundJob::<u64>::new(4096, true);
        assert!(job.try_begin());
        let shutdown = Cell::new(false);
        let step = Cell::new(0u64);
        let observed_items = RefCell::new(Vec::new());
        let cancel_called = Cell::new(false);

        let outcome = smol::block_on(drive_step_job(
            &job,
            &shutdown,
            || {
                let n = step.get() + 1;
                step.set(n);
                let rep = match n {
                    1 => scrub_report(1, 3, false, &[10]),
                    2 => scrub_report(2, 3, false, &[10, 20, 30]),
                    _ => scrub_report(3, 3, true, &[10, 20, 30]),
                };
                std::future::ready(Ok(rep))
            },
            || {
                cancel_called.set(true);
                None
            },
            |r| LiveJobSnapshot::Scrub(r.clone()),
            |r| r.progress.done,
            |r| &r.repairs.items,
            |g| observed_items.borrow_mut().push(g),
        ));

        assert!(!cancel_called.get());
        assert_eq!(step.get(), 3);
        assert_eq!(*observed_items.borrow(), vec![10, 20, 30]);
        match outcome {
            StepJobOutcome::Done(rep) => {
                assert!(rep.progress.done);
                assert_eq!(rep.progress.cursor, 3);
            }
            other => panic!("expected Done, got {other:?}"),
        }
        let raw = job.raw_progress().expect("snapshot published");
        assert_eq!(raw.unit_bytes, 4096);
        assert!(!raw.paused);
        assert!(raw.cancellable);
    }

    #[test]
    fn drive_step_job_pause_parks_and_resume_wakes_to_completion() {
        let exe = smol::LocalExecutor::new();
        let peek = test_peek();
        let registry = Rc::new(JobRegistry::new(4096, 65536));
        let shutdown = Rc::new(Cell::new(false));
        let steps_run = Rc::new(Cell::new(0u64));

        assert!(registry.scrub.try_begin());
        let reg_task = Rc::clone(&registry);
        let sd_task = Rc::clone(&shutdown);
        let steps_task = Rc::clone(&steps_run);
        let peek_task = peek.clone();
        let task = exe.spawn(async move {
            drive_step_job(
                &reg_task.scrub,
                &sd_task,
                || {
                    let n = steps_task.get() + 1;
                    steps_task.set(n);
                    let rep = match n {
                        1 => scrub_report(1, 2, false, &[7]),
                        _ => scrub_report(2, 2, true, &[7]),
                    };
                    std::future::ready(Ok(rep))
                },
                || None,
                |r| LiveJobSnapshot::Scrub(r.clone()),
                |r| r.progress.done,
                |r| &r.repairs.items,
                |_g| {
                    // Pause right after step 1 before step 2 begins.
                    reg_task
                        .apply_control(OpKind::Scrub, JobAction::Pause, &peek_task)
                        .unwrap();
                },
            )
            .await
        });

        while exe.try_tick() {}
        // Task must be parked at PauseWait after step 1; step 2 has NOT run.
        assert_eq!(steps_run.get(), 1);
        assert!(!task.is_finished());
        assert!(registry.scrub.raw_progress().unwrap().paused);

        // Resuming via JobRegistry wakes the parked future and finishes step 2.
        registry
            .apply_control(OpKind::Scrub, JobAction::Resume, &peek)
            .unwrap();
        assert!(!registry.scrub.raw_progress().unwrap().paused);

        let outcome = smol::block_on(exe.run(task));
        assert_eq!(steps_run.get(), 2);
        assert!(matches!(outcome, StepJobOutcome::Done(r) if r.progress.cursor == 2));

        let mut seen = 0;
        let (events, broadcast, _) = peek.drain_transitions(&mut seen);
        assert!(broadcast);
        assert!(
            events
                .iter()
                .any(|e| e.kind == EventKind::JobPaused { op: OpKind::Scrub })
        );
        assert!(
            events
                .iter()
                .any(|e| { e.kind == EventKind::JobResumed { op: OpKind::Scrub } })
        );
    }

    #[test]
    fn drive_step_job_cancel_while_running_calls_cancel_fn_and_stops() {
        // Case 1: cancel_fn supplies a report.
        let job = BackgroundJob::<u64>::new(4096, true);
        assert!(job.try_begin());
        let shutdown = Cell::new(false);
        let steps = Cell::new(0u64);
        let cancel_calls = Cell::new(0u64);

        let outcome = smol::block_on(drive_step_job(
            &job,
            &shutdown,
            || {
                let n = steps.get() + 1;
                steps.set(n);
                std::future::ready(Ok(scrub_report(n, 5, false, &[n])))
            },
            || {
                cancel_calls.set(cancel_calls.get() + 1);
                let mut r = scrub_report(steps.get(), 5, false, &[1]);
                r.aborted = true;
                Some(r)
            },
            |r| LiveJobSnapshot::Scrub(r.clone()),
            |r| r.progress.done,
            |r| &r.repairs.items,
            |_| {
                assert!(job.request_cancel());
            },
        ));
        assert_eq!(steps.get(), 1);
        assert_eq!(cancel_calls.get(), 1);
        assert!(matches!(
            outcome,
            StepJobOutcome::Cancelled(Some(r)) if r.aborted && r.progress.cursor == 1
        ));

        // Case 2: cancel_fn returns None -> falls back to last step snapshot.
        let job2 = BackgroundJob::<u64>::new(4096, true);
        assert!(job2.try_begin());
        let steps2 = Cell::new(0u64);
        let outcome2 = smol::block_on(drive_step_job(
            &job2,
            &shutdown,
            || {
                let n = steps2.get() + 1;
                steps2.set(n);
                std::future::ready(Ok(scrub_report(n, 5, false, &[42])))
            },
            || None,
            |r| LiveJobSnapshot::Scrub(r.clone()),
            |r| r.progress.done,
            |r| &r.repairs.items,
            |_| {
                assert!(job2.request_cancel());
            },
        ));
        assert_eq!(steps2.get(), 1);
        assert!(matches!(
            outcome2,
            StepJobOutcome::Cancelled(Some(r)) if r.progress.cursor == 1
        ));
    }

    #[test]
    fn drive_step_job_cancel_while_paused_wakes_and_cancels() {
        let exe = smol::LocalExecutor::new();
        let peek = test_peek();
        let registry = Rc::new(JobRegistry::new(4096, 65536));
        let shutdown = Rc::new(Cell::new(false));
        let steps_run = Rc::new(Cell::new(0u64));
        let cancel_called = Rc::new(Cell::new(false));

        assert!(registry.verify.try_begin());
        let reg_task = Rc::clone(&registry);
        let sd_task = Rc::clone(&shutdown);
        let steps_task = Rc::clone(&steps_run);
        let cancel_task = Rc::clone(&cancel_called);
        let peek_task = peek.clone();

        let task = exe.spawn(async move {
            drive_step_job(
                &reg_task.verify,
                &sd_task,
                || {
                    let n = steps_task.get() + 1;
                    steps_task.set(n);
                    std::future::ready(Ok(scrub_report(n, 4, false, &[11])))
                },
                || {
                    cancel_task.set(true);
                    Some(scrub_report(steps_task.get(), 4, false, &[11]))
                },
                |r| LiveJobSnapshot::Scrub(r.clone()),
                |r| r.progress.done,
                |r| &r.repairs.items,
                |_| {
                    reg_task
                        .apply_control(OpKind::Verify, JobAction::Pause, &peek_task)
                        .unwrap();
                },
            )
            .await
        });

        while exe.try_tick() {}
        assert_eq!(steps_run.get(), 1);
        assert!(!task.is_finished());

        registry
            .apply_control(OpKind::Verify, JobAction::Cancel, &peek)
            .unwrap();
        let outcome = smol::block_on(exe.run(task));
        assert_eq!(steps_run.get(), 1, "must not run another step after cancel");
        assert!(cancel_called.get());
        assert!(matches!(
            outcome,
            StepJobOutcome::Cancelled(Some(r)) if r.progress.cursor == 1
        ));
    }

    #[test]
    fn drive_step_job_shutdown_while_paused_wakes_and_interrupts() {
        let exe = smol::LocalExecutor::new();
        let peek = test_peek();
        let registry = Rc::new(JobRegistry::new(4096, 65536));
        let shutdown = Rc::new(Cell::new(false));
        let steps_run = Rc::new(Cell::new(0u64));
        let cancel_called = Rc::new(Cell::new(false));

        assert!(registry.scrub.try_begin());
        let reg_task = Rc::clone(&registry);
        let sd_task = Rc::clone(&shutdown);
        let steps_task = Rc::clone(&steps_run);
        let cancel_task = Rc::clone(&cancel_called);
        let peek_task = peek.clone();

        let task = exe.spawn(async move {
            drive_step_job(
                &reg_task.scrub,
                &sd_task,
                || {
                    let n = steps_task.get() + 1;
                    steps_task.set(n);
                    std::future::ready(Ok(scrub_report(n, 4, false, &[5])))
                },
                || {
                    cancel_task.set(true);
                    None
                },
                |r| LiveJobSnapshot::Scrub(r.clone()),
                |r| r.progress.done,
                |r| &r.repairs.items,
                |_| {
                    reg_task
                        .apply_control(OpKind::Scrub, JobAction::Pause, &peek_task)
                        .unwrap();
                },
            )
            .await
        });

        while exe.try_tick() {}
        assert_eq!(steps_run.get(), 1);
        assert!(!task.is_finished());

        shutdown.set(true);
        registry.wake_all_for_shutdown();

        let outcome = smol::block_on(exe.run(task));
        assert_eq!(steps_run.get(), 1);
        assert!(
            !cancel_called.get(),
            "shutdown interrupt must not call cancel_fn"
        );
        assert!(matches!(
            outcome,
            StepJobOutcome::Interrupted(Some(r)) if r.progress.cursor == 1
        ));
    }

    #[test]
    fn drive_step_job_propagates_step_error_with_last_snapshot() {
        let job = BackgroundJob::<u64>::new(4096, true);
        assert!(job.try_begin());
        let shutdown = Cell::new(false);
        let step = Cell::new(0u64);

        let outcome = smol::block_on(drive_step_job(
            &job,
            &shutdown,
            || {
                let n = step.get() + 1;
                step.set(n);
                if n == 1 {
                    std::future::ready(Ok(scrub_report(1, 3, false, &[])))
                } else {
                    std::future::ready(Err(ArrayError::Geometry("injected step failure")))
                }
            },
            || None,
            |r| LiveJobSnapshot::Scrub(r.clone()),
            |r| r.progress.done,
            |r| &r.repairs.items,
            |_| {},
        ));

        assert_eq!(step.get(), 2);
        match outcome {
            StepJobOutcome::Failed(Some(last), ArrayError::Geometry(msg)) => {
                assert_eq!(last.progress.cursor, 1);
                assert_eq!(msg, "injected step failure");
            }
            other => panic!("expected Failed with last snapshot, got {other:?}"),
        }
    }

    #[test]
    fn job_registry_controls_and_outcome_visible_before_progress_clears() {
        let peek = test_peek();
        let registry = JobRegistry::new(4096, 65536);

        // Boot recovery starts running and appears in active progress.
        let active = registry.collect_active_progress();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].snapshot.progress().kind, OpKind::Recovery);

        // Non-controllable ops are rejected with InvalidRequest.
        for op in [OpKind::Recovery, OpKind::IdleClear] {
            let err = registry
                .apply_control(op, JobAction::Pause, &peek)
                .unwrap_err();
            assert!(matches!(
                err,
                CoordRpcError::Error {
                    code: RpcErrorCode::InvalidRequest,
                    ..
                }
            ));
        }

        // Idle controllable ops are rejected with NotFound.
        for op in [OpKind::Scrub, OpKind::Verify, OpKind::Rebuild] {
            let err = registry
                .apply_control(op, JobAction::Pause, &peek)
                .unwrap_err();
            assert!(matches!(
                err,
                CoordRpcError::Error {
                    code: RpcErrorCode::NotFound,
                    ..
                }
            ));
        }

        // Running job rejects duplicate Pause / unpaused Resume with InvalidState.
        assert!(registry.rebuild.try_begin());
        registry
            .rebuild
            .publish_snapshot(LiveJobSnapshot::Scrub(scrub_report(0, 10, false, &[])));
        assert_eq!(registry.collect_active_progress().len(), 2);
        assert!(
            registry
                .apply_control(OpKind::Rebuild, JobAction::Resume, &peek)
                .is_err()
        );
        registry
            .apply_control(OpKind::Rebuild, JobAction::Pause, &peek)
            .unwrap();
        assert!(matches!(
            registry.apply_control(OpKind::Rebuild, JobAction::Pause, &peek),
            Err(CoordRpcError::Error {
                code: RpcErrorCode::InvalidState,
                ..
            })
        ));
        registry
            .apply_control(OpKind::Rebuild, JobAction::Resume, &peek)
            .unwrap();
        registry
            .apply_control(OpKind::Rebuild, JobAction::Cancel, &peek)
            .unwrap();
        assert!(registry.rebuild.is_cancelled());

        // Verify the load-bearing ordering invariant of `BackgroundJob::finish`:
        // `last` MUST be written BEFORE `snapshot` and `running` are cleared.
        // We seed `last` with a drop observer; when the second `finish()`
        // overwrites `last`, the prior value drops *during* the `last` write,
        // proving `raw_progress().is_some()` and `running()` are still true at
        // that exact instant.
        struct OrderingProbe {
            job: Rc<BackgroundJob<OrderingProbe>>,
            saw_progress_during_last_write: Rc<Cell<bool>>,
            armed: bool,
        }
        impl Drop for OrderingProbe {
            fn drop(&mut self) {
                if self.armed {
                    let still_active = self.job.running() && self.job.raw_progress().is_some();
                    self.saw_progress_during_last_write.set(still_active);
                }
            }
        }

        let observed = Rc::new(Cell::new(false));
        let job: Rc<BackgroundJob<OrderingProbe>> = Rc::new(BackgroundJob::new(4096, true));
        assert!(job.try_begin());
        job.publish_snapshot(LiveJobSnapshot::Scrub(scrub_report(1, 2, false, &[])));
        job.finish(Some(OrderingProbe {
            job: Rc::clone(&job),
            saw_progress_during_last_write: Rc::clone(&observed),
            armed: true,
        }));
        assert!(!job.running());
        assert!(job.raw_progress().is_none());

        // Start a second run and finish it: dropping the first probe inside
        // `*self.last.borrow_mut() = outcome` must observe progress still intact.
        assert!(job.try_begin());
        job.publish_snapshot(LiveJobSnapshot::Scrub(scrub_report(2, 2, true, &[])));
        job.finish(Some(OrderingProbe {
            job: Rc::clone(&job),
            saw_progress_during_last_write: Rc::clone(&observed),
            armed: false,
        }));
        assert!(
            observed.get(),
            "finish() must record `last` BEFORE clearing active snapshot and running flag"
        );
        assert!(!job.running());
        assert!(job.raw_progress().is_none());
        assert!(job.last.borrow().is_some());
        // Break Rc cycle before drop.
        *job.last.borrow_mut() = None;
    }
}
