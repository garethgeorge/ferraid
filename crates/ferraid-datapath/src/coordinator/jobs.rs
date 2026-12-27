//! Reusable bookkeeping cell for background storage work (`Recovery`,
//! `Rebuild`, `Scrub`, `Verify`, `IdleClear`), cooperative `Cancel`/`Pause`
//! tokens, and the async step drivers.
//!
//! Sliding-window rate/ETA calculation (`RateWindow`) runs client-side in
//! `ferraid-cli`; snapshots published here carry cumulative average rates.
//!
//! Preserves the two load-bearing publication orderings:
//! 1. **Acceptance before reply:** call [`BackgroundJob::publish_snapshot`]
//!    (and publish [`CoreSnapshot`]) BEFORE replying acceptance so a
//!    racing status read never sees an accepted job as absent.
//! 2. **Outcome before progress clears:** [`JobRegistry::finish_job`] records
//!    the [`CompletedJob`] into `history` FIRST, then clears the in-flight
//!    snapshot and running flag so "progress gone" always implies "outcome
//!    visible".

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ferraid_core::array::{ArrayError, DiskHealth, OpKind, OpUnit, Progress, RecoveryReport};
use ferraid_core::disk_ref::DiskRef;
use ferraid_proto::rpc::{JobAction, RpcErrorCode};
use ferraid_proto::status::{
    CompletedJob, EventKind, JobHistory, JobOutcome, JobTerminalState, LiveJobSnapshot, OpProgress,
    PoolWarning, Severity, WindowedRate,
};

use super::boot::{BootError, BootPhase, BootReadySender, MatchedResumeSpare, RecoveryOutcome};
use super::mailbox::CoordRpcError;
use super::peek::PeekHandle;
use super::{CoordState, Core};

/// Current wall-clock timestamp in Unix milliseconds.
pub(crate) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Bookkeeping for one class of background work: an at-most-one-running flag,
/// its current [`LiveJobSnapshot`], and cooperative `Cancel` / `Pause` /
/// `Resume` control cells.
///
/// Control flags are checked strictly between `*_step()` batches (never while
/// holding a stripe lock). Pausing parks the driver future on a single
/// `Cell<Option<Waker>>` until resumed, cancelled, or shut down.
pub(crate) struct BackgroundJob {
    boot_id: u64,
    job_id: Cell<u64>,
    running: Cell<bool>,
    cancellable: Cell<bool>,
    unit_bytes: Cell<u64>,
    granule_bytes: Cell<u64>,
    snapshot: RefCell<Option<LiveJobSnapshot>>,
    cancelled: Cell<bool>,
    paused: Cell<bool>,
    waker: Cell<Option<Waker>>,
    started: Cell<Option<Instant>>,
    #[cfg(test)]
    test_step_gate: RefCell<
        Option<(
            TestRebuildGate,
            std::sync::Arc<super::mailbox::EventfdDoorbell>,
        )>,
    >,
}

/// Deterministic `#[cfg(test)]` step gate allowing rebuild control tests to
/// pause/cancel without racing against disk image size.
///
/// Unlike [`BackgroundJob::request_pause`], holding this gate parks the driver
/// between step batches while keeping `paused == false` so tests can exercise
/// real `Pause` / `Resume` / `Cancel` RPC transitions deterministically.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct TestRebuildGate {
    inner: std::sync::Arc<(std::sync::Mutex<TestRebuildGateState>, std::sync::Condvar)>,
}

#[cfg(test)]
struct TestRebuildGateState {
    remaining_steps: u64,
    parked_count: u64,
    waiter: Option<(Waker, std::sync::Arc<super::mailbox::EventfdDoorbell>)>,
}

#[cfg(test)]
impl std::fmt::Debug for TestRebuildGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TestRebuildGate(..)")
    }
}

#[cfg(test)]
impl TestRebuildGate {
    /// Create a gate held before the first rebuild step (budget = 0).
    pub(crate) fn new_held() -> Self {
        Self::new_with_steps(0)
    }

    /// Create a gate permitting `steps` rebuild steps before parking.
    pub(crate) fn new_with_steps(steps: u64) -> Self {
        Self {
            inner: std::sync::Arc::new((
                std::sync::Mutex::new(TestRebuildGateState {
                    remaining_steps: steps,
                    parked_count: 0,
                    waiter: None,
                }),
                std::sync::Condvar::new(),
            )),
        }
    }

    /// Reset budget to 0 so the next rebuild step parks until cancelled,
    /// paused, shut down, or released.
    pub(crate) fn hold(&self) {
        let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
        st.remaining_steps = 0;
    }

    /// Lift the gate so rebuild steps proceed freely and wake any parked task.
    pub(crate) fn release(&self) {
        let waiter = {
            let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
            st.remaining_steps = u64::MAX;
            st.waiter.take()
        };
        if let Some((waker, doorbell)) = waiter {
            waker.wake();
            doorbell.ring();
        }
    }

    /// Block the calling test thread until the rebuild driver has parked at
    /// this gate at least `target` times.
    pub(crate) fn wait_parked(&self, target: u64) {
        let (lock, cv) = &*self.inner;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let (guard, timeout) = cv
            .wait_timeout_while(guard, std::time::Duration::from_secs(30), |st| {
                st.parked_count < target
            })
            .unwrap_or_else(|e| e.into_inner());
        assert!(
            !timeout.timed_out() || guard.parked_count >= target,
            "timed out waiting for rebuild gate to park (target={target}, parked={})",
            guard.parked_count
        );
    }

    async fn wait_for_step(
        &self,
        job: &BackgroundJob,
        shutdown: &Cell<bool>,
        doorbell: &std::sync::Arc<super::mailbox::EventfdDoorbell>,
    ) {
        struct WaitForStep<'a> {
            gate: &'a TestRebuildGate,
            job: &'a BackgroundJob,
            shutdown: &'a Cell<bool>,
            doorbell: &'a std::sync::Arc<super::mailbox::EventfdDoorbell>,
            counted_park: bool,
        }

        impl Drop for WaitForStep<'_> {
            fn drop(&mut self) {
                let mut st = self.gate.inner.0.lock().unwrap_or_else(|e| e.into_inner());
                st.waiter = None;
            }
        }

        impl Future for WaitForStep<'_> {
            type Output = ();

            fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
                if self.job.is_cancelled() || self.job.is_paused() || self.shutdown.get() {
                    let mut st = self.gate.inner.0.lock().unwrap_or_else(|e| e.into_inner());
                    st.waiter = None;
                    return Poll::Ready(());
                }
                let notify = {
                    let mut st = self.gate.inner.0.lock().unwrap_or_else(|e| e.into_inner());
                    if st.remaining_steps > 0 {
                        if st.remaining_steps != u64::MAX {
                            st.remaining_steps -= 1;
                        }
                        st.waiter = None;
                        return Poll::Ready(());
                    }
                    st.waiter = Some((cx.waker().clone(), std::sync::Arc::clone(self.doorbell)));
                    if !self.counted_park {
                        self.counted_park = true;
                        st.parked_count += 1;
                        true
                    } else {
                        false
                    }
                };
                self.job.waker.set(Some(cx.waker().clone()));
                if notify {
                    self.gate.inner.1.notify_all();
                }
                Poll::Pending
            }
        }

        WaitForStep {
            gate: self,
            job,
            shutdown,
            doorbell,
            counted_park: false,
        }
        .await;
    }
}

impl BackgroundJob {
    #[allow(clippy::too_many_arguments)]
    fn new_with(
        boot_id: u64,
        job_id: u64,
        running: bool,
        snapshot: Option<LiveJobSnapshot>,
        started: Option<Instant>,
        unit_bytes: u64,
        granule_bytes: u64,
        cancellable: bool,
    ) -> Self {
        Self {
            boot_id,
            job_id: Cell::new(job_id),
            running: Cell::new(running),
            cancellable: Cell::new(cancellable),
            unit_bytes: Cell::new(unit_bytes),
            granule_bytes: Cell::new(granule_bytes),
            snapshot: RefCell::new(snapshot),
            cancelled: Cell::new(false),
            paused: Cell::new(false),
            waker: Cell::new(None),
            started: Cell::new(started),
            #[cfg(test)]
            test_step_gate: RefCell::new(None),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_test_step_gate(
        &self,
        gate: Option<(
            TestRebuildGate,
            std::sync::Arc<super::mailbox::EventfdDoorbell>,
        )>,
    ) {
        *self.test_step_gate.borrow_mut() = gate;
    }

    #[cfg(test)]
    async fn wait_if_test_gated(&self, shutdown: &Cell<bool>) {
        let Some((gate, doorbell)) = self.test_step_gate.borrow().clone() else {
            return;
        };
        gate.wait_for_step(self, shutdown, &doorbell).await;
    }

    pub(crate) fn new(boot_id: u64, unit_bytes: u64, cancellable: bool) -> Self {
        Self::new_with(
            boot_id,
            0,
            false,
            None,
            None,
            unit_bytes,
            unit_bytes,
            cancellable,
        )
    }

    /// A job born already running (boot recovery driver).
    pub(crate) fn new_running(
        boot_id: u64,
        job_id: u64,
        initial: LiveJobSnapshot,
        unit_bytes: u64,
        granule_bytes: u64,
        cancellable: bool,
    ) -> Self {
        Self::new_with(
            boot_id,
            job_id,
            true,
            Some(initial),
            Some(Instant::now()),
            unit_bytes,
            granule_bytes,
            cancellable,
        )
    }

    /// Initial boot-time recovery job, born running before the first step.
    pub(crate) fn new_boot_recovery(
        boot_id: u64,
        job_id: u64,
        granule_size: u64,
        region_size: u64,
    ) -> Self {
        Self::new_running(
            boot_id,
            job_id,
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
                total_granules: 0,
                was_clean: false,
            }),
            region_size,
            granule_size,
            false,
        )
    }

    fn reset_tokens(&self) {
        self.cancelled.set(false);
        self.paused.set(false);
        let _ = self.waker.take();
    }

    /// Claim the single running slot with monotonic `job_id` and reset control
    /// tokens.
    pub(crate) fn try_begin(&self, job_id: u64) -> bool {
        if self.running.get() {
            return false;
        }
        debug_assert!(job_id > 0, "job_id must be non-zero");
        self.job_id.set(job_id);
        self.running.set(true);
        self.reset_tokens();
        self.started.set(Some(Instant::now()));
        true
    }

    /// Active monotonic per-boot job identifier (`0` while idle).
    pub(crate) fn job_id(&self) -> u64 {
        self.job_id.get()
    }

    /// Construct the [`CompletedJob`] stamped with this job's `(boot_id, job_id)`
    /// and elapsed wall-clock duration.
    pub(crate) fn complete(&self, outcome: JobOutcome, terminal: JobTerminalState) -> CompletedJob {
        CompletedJob {
            boot_id: self.boot_id,
            job_id: self.job_id.get(),
            outcome,
            terminal,
            duration_ms: self.elapsed_ms(),
            finished_at_unix_ms: now_unix_ms(),
        }
    }

    /// Roll back a [`Self::try_begin`] rejected by a pre-flight check without
    /// disturbing recorded job history.
    pub(crate) fn abort(&self) {
        self.reset_tokens();
        self.running.set(false);
        self.job_id.set(0);
    }

    pub(crate) fn running(&self) -> bool {
        self.running.get()
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.get()
    }

    pub(crate) fn is_paused(&self) -> bool {
        self.paused.get()
    }

    pub(crate) fn request_cancel(&self) -> bool {
        if !self.running.get() || !self.cancellable.get() {
            return false;
        }
        self.cancelled.set(true);
        self.paused.set(false);
        self.wake_for_shutdown();
        true
    }

    /// Returns `true` if transitioned from running -> paused.
    pub(crate) fn request_pause(&self) -> bool {
        if !self.running.get()
            || !self.cancellable.get()
            || self.paused.get()
            || self.cancelled.get()
        {
            return false;
        }
        self.paused.set(true);
        #[cfg(test)]
        self.wake_for_shutdown();
        true
    }

    /// Returns `true` if transitioned from paused -> running.
    pub(crate) fn request_resume(&self) -> bool {
        if !self.running.get() || !self.cancellable.get() || !self.paused.get() {
            return false;
        }
        self.paused.set(false);
        self.wake_for_shutdown();
        true
    }

    /// Wake any parked paused task (e.g. on resume, cancel, or shutdown).
    pub(crate) fn wake_for_shutdown(&self) {
        if let Some(w) = self.waker.take() {
            w.wake();
        }
    }

    /// Park cleanly while paused until resumed, cancelled, or `shutdown` flips
    /// to `true`. Never holds a stripe lock.
    pub(crate) async fn wait_if_paused(&self, shutdown: &Cell<bool>) {
        struct PauseWait<'a> {
            job: &'a BackgroundJob,
            shutdown: &'a Cell<bool>,
        }
        impl Future for PauseWait<'_> {
            type Output = ();

            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
                if !self.job.paused.get() || self.job.cancelled.get() || self.shutdown.get() {
                    return Poll::Ready(());
                }
                self.job.waker.set(Some(cx.waker().clone()));
                Poll::Pending
            }
        }
        PauseWait {
            job: self,
            shutdown,
        }
        .await;
    }

    /// Update the in-flight [`LiveJobSnapshot`].
    pub(crate) fn publish_snapshot(&self, snap: LiveJobSnapshot) {
        *self.snapshot.borrow_mut() = Some(snap);
    }

    /// Clear active snapshot, reset control tokens, and release the running slot.
    fn clear_active(&self) {
        *self.snapshot.borrow_mut() = None;
        self.reset_tokens();
        self.running.set(false);
        self.job_id.set(0);
    }

    /// Snapshot active [`OpProgress`] for [`super::peek::CoreSnapshot`], or
    /// `None` when idle.
    pub(crate) fn op_progress(&self) -> Option<OpProgress> {
        let snapshot = self.snapshot.borrow().clone()?;
        let elapsed_ms = self.elapsed_ms();
        let paused = self.paused.get();
        let unit_bytes = self.unit_bytes.get();
        let granule_bytes = self.granule_bytes.get();
        let rate = if elapsed_ms > 0 && !paused {
            let (done_bytes, remaining_bytes) = match &snapshot {
                LiveJobSnapshot::Recovery(r) if r.total_granules > 0 && granule_bytes > 0 => {
                    let done = r
                        .granules_rewritten
                        .saturating_add(r.unrecoverable_granules)
                        .min(r.total_granules);
                    let rem = r.total_granules.saturating_sub(done);
                    (
                        done.saturating_mul(granule_bytes),
                        rem.saturating_mul(granule_bytes),
                    )
                }
                _ => {
                    let p = snapshot.progress();
                    (
                        p.cursor.saturating_mul(unit_bytes),
                        p.total.saturating_sub(p.cursor).saturating_mul(unit_bytes),
                    )
                }
            };
            let bytes_per_sec = done_bytes.saturating_mul(1000) / elapsed_ms;
            let eta_ms = remaining_bytes
                .saturating_mul(1000)
                .checked_div(bytes_per_sec);
            WindowedRate {
                bytes_per_sec,
                eta_ms,
            }
        } else {
            WindowedRate::default()
        };
        Some(OpProgress {
            boot_id: self.boot_id,
            job_id: self.job_id.get(),
            snapshot,
            elapsed_ms,
            rate,
            paused,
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

/// Centralized owner of all coordinator background job slots (`rebuild`,
/// `scrub`, `verify`, `recovery`, plus `idle_clear_running`), unified
/// completed-job [`JobHistory`], shutdown wakeup, active-progress collection,
/// and cooperative job control dispatch.
pub(crate) struct JobRegistry {
    pub(crate) rebuild: BackgroundJob,
    pub(crate) scrub: BackgroundJob,
    pub(crate) verify: BackgroundJob,
    pub(crate) recovery: BackgroundJob,
    boot_id: u64,
    next_job_id: Cell<u64>,
    idle_clear_running: Cell<bool>,
    history: RefCell<JobHistory>,
}

impl JobRegistry {
    pub(crate) fn new(boot_id: u64, granule_size: u64, region_size: u64) -> Self {
        Self {
            rebuild: BackgroundJob::new(boot_id, granule_size, true),
            scrub: BackgroundJob::new(boot_id, granule_size, true),
            verify: BackgroundJob::new(boot_id, granule_size, true),
            recovery: BackgroundJob::new_boot_recovery(boot_id, 1, granule_size, region_size),
            boot_id,
            next_job_id: Cell::new(2),
            idle_clear_running: Cell::new(false),
            history: RefCell::new(JobHistory::default()),
        }
    }

    fn alloc_job_id(&self) -> u64 {
        let id = self.next_job_id.get();
        self.next_job_id
            .set(id.checked_add(1).expect("per-boot job_id overflow"));
        id
    }

    /// Claim `job` with a fresh monotonic per-boot `job_id`, returning `None`
    /// if it is already running.
    pub(crate) fn try_begin(&self, job: &BackgroundJob) -> Option<u64> {
        if job.running() {
            return None;
        }
        let id = self.alloc_job_id();
        let started = job.try_begin(id);
        debug_assert!(started);
        Some(id)
    }

    /// Claim the single background `IdleClear` pass slot if idle.
    ///
    /// Does not allocate a `job_id` up front so no-op 1 s housekeeping ticks
    /// that clear zero regions never burn IDs; a monotonic `job_id` is
    /// allocated centrally in [`Self::finish_idle_clear`] only when a real
    /// clear or error is recorded into `history`.
    pub(crate) fn try_begin_idle_clear(&self) -> bool {
        if self.idle_clear_running.get() {
            return false;
        }
        self.idle_clear_running.set(true);
        true
    }

    /// Release the background `IdleClear` pass slot without recording a no-op
    /// pass into `history` or advancing `next_job_id`.
    pub(crate) fn release_idle_clear(&self) {
        self.idle_clear_running.set(false);
    }

    /// Allocate a monotonic per-boot `job_id`, stamp and record the completed
    /// `IdleClear` pass into `history`, and release the slot.
    pub(crate) fn finish_idle_clear(
        &self,
        cleared_regions: u64,
        terminal: JobTerminalState,
        duration_ms: u64,
    ) -> CompletedJob {
        let completed = CompletedJob {
            boot_id: self.boot_id,
            job_id: self.alloc_job_id(),
            outcome: JobOutcome::IdleClear { cleared_regions },
            terminal,
            duration_ms,
            finished_at_unix_ms: now_unix_ms(),
        };
        self.history.borrow_mut().push(completed.clone());
        self.idle_clear_running.set(false);
        completed
    }

    /// Complete a run preserving "outcome visible BEFORE progress clears":
    /// record `completed` into `self.history` FIRST, then clear the active
    /// snapshot, reset control tokens, and clear the running flag.
    pub(crate) fn finish_job(&self, job: &BackgroundJob, completed: CompletedJob) {
        self.history.borrow_mut().push(completed);
        job.clear_active();
    }

    /// Clone the newest-first completed job history for snapshot publication.
    pub(crate) fn history_snapshot(&self) -> Vec<CompletedJob> {
        self.history.borrow().snapshot()
    }

    /// Wake any cooperatively paused background jobs so shutdown drains cleanly
    /// instead of wedging on `inflight > 0`.
    pub(crate) fn wake_all_for_shutdown(&self) {
        self.rebuild.wake_for_shutdown();
        self.scrub.wake_for_shutdown();
        self.verify.wake_for_shutdown();
    }

    /// Collect active [`OpProgress`] snapshots for every currently running
    /// user-visible background job.
    pub(crate) fn collect_active_progress(&self) -> Vec<OpProgress> {
        [
            self.recovery.op_progress(),
            self.rebuild.op_progress(),
            self.scrub.op_progress(),
            self.verify.op_progress(),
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

fn apply_job_control_to(
    op: OpKind,
    action: JobAction,
    job: &BackgroundJob,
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
                peek.emit_event(Severity::Info, EventKind::JobPaused { op });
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
                peek.emit_event(Severity::Info, EventKind::JobResumed { op });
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

/// Granules processed per `recover_step_granules` batch during boot recovery
/// (matching `scrub_step(32)` / `verify_step(32)`).
pub(crate) const RECOVERY_STEP_GRANULES: u64 = 32;

/// Drive boot-time dirty-region recovery to completion using granule-bounded
/// batches (`recover_step_granules`), updating progress snapshots after each
/// batch and aborting cleanly on shutdown.
pub(crate) async fn run_recovery(
    core: &Core,
    job: &BackgroundJob,
    shutdown: &Cell<bool>,
    mut on_progress: impl FnMut(),
) -> Result<Option<RecoveryReport>, ArrayError> {
    let plan = core.recover_step_granules(0).await?;
    job.publish_snapshot(LiveJobSnapshot::Recovery(plan));
    on_progress();
    if plan.progress.done {
        return Ok(Some(plan));
    }
    loop {
        if shutdown.get() {
            return Ok(None);
        }
        let r = core.recover_step_granules(RECOVERY_STEP_GRANULES).await?;
        job.publish_snapshot(LiveJobSnapshot::Recovery(r));
        on_progress();
        if r.progress.done {
            return Ok(Some(r));
        }
    }
}

/// Drive one dwell-based lazy intent-clear pass (`core.clear_idle`) and return
/// `(cleared_regions, terminal, duration_ms)`.
pub(crate) async fn run_idle_clear(
    core: &Core,
    now_ms: u64,
    dwell_ms: u64,
) -> (u64, JobTerminalState, u64) {
    let started = Instant::now();
    let (cleared_regions, terminal) = match core.clear_idle(now_ms, dwell_ms).await {
        Ok(0) => (0, JobTerminalState::Succeeded),
        Ok(n) => {
            log::debug!("cleared {n} idle intent region(s)");
            (n, JobTerminalState::Succeeded)
        }
        Err(e) => {
            log::warn!("clear_idle failed: {e}");
            (
                0,
                JobTerminalState::Failed {
                    message: e.to_string(),
                },
            )
        }
    };
    (
        cleared_regions,
        terminal,
        started.elapsed().as_millis() as u64,
    )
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
/// holding stripe locks while parked) and publishes snapshots on every step.
pub(crate) async fn drive_step_job_with_hook<R, StepFut, HookFut>(
    job: &BackgroundJob,
    shutdown: &Cell<bool>,
    mut step_fn: impl FnMut() -> StepFut,
    mut cancel_fn: impl FnMut() -> Option<R>,
    mut to_snapshot: impl FnMut(&R) -> LiveJobSnapshot,
    mut is_done: impl FnMut(&R) -> bool,
    mut after_step: impl FnMut(&R) -> HookFut,
) -> StepJobOutcome<R>
where
    StepFut: Future<Output = Result<R, ArrayError>>,
    HookFut: Future<Output = ()>,
{
    let mut last: Option<R> = None;
    loop {
        job.wait_if_paused(shutdown).await;
        #[cfg(test)]
        if !job.is_cancelled() && !shutdown.get() {
            job.wait_if_test_gated(shutdown).await;
            if job.is_paused() && !job.is_cancelled() && !shutdown.get() {
                continue;
            }
        }
        if job.is_cancelled() {
            return StepJobOutcome::Cancelled(cancel_fn().or(last));
        }
        if shutdown.get() {
            return StepJobOutcome::Interrupted(last);
        }
        match step_fn().await {
            Ok(r) => {
                let done = is_done(&r);
                job.publish_snapshot(to_snapshot(&r));
                if done {
                    return StepJobOutcome::Done(r);
                }
                after_step(&r).await;
                last = Some(r);
            }
            // `ArrayError::Cancelled` means this step's SweepGen was already
            // cancelled (and possibly superseded by a restarted run); never
            // invoke `cancel_fn()` here or we could cancel the successor run.
            Err(ArrayError::Cancelled) => return StepJobOutcome::Cancelled(last),
            Err(e) => return StepJobOutcome::Failed(last, e),
        }
    }
}

impl CoordState {
    /// Complete a background job with the load-bearing publication ordering:
    /// record `completed` into `self.jobs.history` BEFORE clearing active
    /// progress, sync array state, publish a fresh [`CoreSnapshot`], and emit
    /// `EventKind::JobFinished`.
    pub(super) fn finish_job(&self, job: &BackgroundJob, completed: CompletedJob) {
        let op = completed.kind();
        let aborted = completed.is_aborted();
        let event_err = completed.error_message().map(str::to_string);
        self.jobs.finish_job(job, completed);
        self.sync_array_state();
        self.publish_snapshot();
        self.peek.emit_event(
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
        );
    }

    /// Start boot-time dirty-region recovery (or complete immediately in
    /// read-only mode), notifying `ready_tx` and resuming any checkpointed
    /// rebuild once recovery completes cleanly.
    pub(super) fn start_boot_recovery(
        self: &Rc<Self>,
        read_only: bool,
        read_only_was_clean: bool,
        resume_rebuild: Option<MatchedResumeSpare>,
        ready_tx: BootReadySender,
    ) {
        if read_only {
            let dirty_regions = self.core.dirty_region_union().count_ones();
            let has_degraded_data = self
                .core
                .health()
                .into_iter()
                .any(|(d, h)| matches!(d, DiskRef::Data(_)) && h != DiskHealth::Healthy);
            if (!read_only_was_clean || dirty_regions > 0) && has_degraded_data {
                log::warn!("{}", PoolWarning::ReadOnlyDirtyDegraded { dirty_regions });
            }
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
                total_granules: 0,
                was_clean: read_only_was_clean,
            };
            self.core.set_now_ticks(self.now_ticks_ms());
            self.jobs.finish_job(
                &self.jobs.recovery,
                self.jobs
                    .recovery
                    .complete(JobOutcome::Recovery { report }, JobTerminalState::Succeeded),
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
                    op: OpKind::Recovery,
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
                        st.jobs.recovery.complete(
                            JobOutcome::Recovery { report: r },
                            JobTerminalState::Succeeded,
                        ),
                    );
                    if let Some(plan) = resume_rebuild {
                        st.start_resumed_rebuild(plan);
                    }
                    ready_tx.send(Ok(outcome));
                }
                Ok(None) => {
                    log::info!("recovery interrupted by shutdown; resumes on the next start");
                    st.publish_snapshot();
                    st.peek.emit_event(
                        Severity::Warn,
                        EventKind::JobFinished {
                            op: OpKind::Recovery,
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
                    let msg = format!("recovery failed: {e}");
                    log::error!("{msg}");
                    st.publish_snapshot();
                    st.peek.emit_event(
                        Severity::Error,
                        EventKind::JobFinished {
                            op: OpKind::Recovery,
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

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::{ArrayStats, BoundedSample, ScrubReport};
    use ferraid_core::meta::Guid;
    use ferraid_proto::status::{ArrayState, ArrayStatus, MetadataStatus};

    use super::super::peek::CoreSnapshot;

    fn test_peek() -> PeekHandle {
        PeekHandle::new(CoreSnapshot {
            snapshot_version: 0,
            boot_id: 1,
            started_at: Instant::now(),
            status: ArrayStatus {
                array_name: "tank".into(),
                array_guid: Guid([0x11; 16]),
                config_seqno: 1,
                state: ArrayState::Healthy,
                stats: ArrayStats::default(),
                dirty_regions: 0,
                members: Vec::new(),
                ops: Vec::new(),
                recent_jobs: Vec::new(),
                granule_size: 4096,
                region_size: 65536,
                parity_cover: 65536,
                metadata: MetadataStatus::default(),
                read_only: false,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
            },
            disk_telemetry: Vec::new(),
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

    async fn drive_test_scrub(
        job: &BackgroundJob,
        shutdown: &Cell<bool>,
        steps: &Cell<u64>,
        mut step_fn: impl FnMut(u64) -> Result<ScrubReport, ArrayError>,
        mut cancel_fn: impl FnMut(u64) -> Option<ScrubReport>,
        mut after_step: impl FnMut(&ScrubReport),
    ) -> StepJobOutcome<ScrubReport> {
        drive_step_job_with_hook(
            job,
            shutdown,
            || {
                let n = steps.get() + 1;
                steps.set(n);
                std::future::ready(step_fn(n))
            },
            || cancel_fn(steps.get()),
            |r| LiveJobSnapshot::Scrub(r.clone()),
            |r| r.progress.done,
            |r| {
                after_step(r);
                std::future::ready(())
            },
        )
        .await
    }

    struct PausedTestHarness {
        exe: smol::LocalExecutor<'static>,
        peek: PeekHandle,
        registry: Rc<JobRegistry>,
        shutdown: Rc<Cell<bool>>,
        steps_run: Rc<Cell<u64>>,
        cancel_called: Rc<Cell<bool>>,
        task: smol::Task<StepJobOutcome<ScrubReport>>,
    }

    fn spawn_paused_job_test(
        op: OpKind,
        total: u64,
        cancel_returns_some: bool,
    ) -> PausedTestHarness {
        let exe = smol::LocalExecutor::new();
        let peek = test_peek();
        let registry = Rc::new(JobRegistry::new(1, 4096, 65536));
        let shutdown = Rc::new(Cell::new(false));
        let steps_run = Rc::new(Cell::new(0u64));
        let cancel_called = Rc::new(Cell::new(false));

        let job = match op {
            OpKind::Scrub => &registry.scrub,
            OpKind::Verify => &registry.verify,
            _ => panic!("unexpected op"),
        };
        assert!(registry.try_begin(job).is_some());

        let reg_task = Rc::clone(&registry);
        let sd_task = Rc::clone(&shutdown);
        let steps_task = Rc::clone(&steps_run);
        let cancel_task = Rc::clone(&cancel_called);
        let peek_task = peek.clone();

        let task = exe.spawn(async move {
            let job = match op {
                OpKind::Scrub => &reg_task.scrub,
                OpKind::Verify => &reg_task.verify,
                _ => unreachable!(),
            };
            drive_test_scrub(
                job,
                &sd_task,
                &steps_task,
                |n| Ok(scrub_report(n, total, n >= total, &[n])),
                |n| {
                    cancel_task.set(true);
                    cancel_returns_some.then(|| scrub_report(n, total, false, &[n]))
                },
                |_| {
                    if steps_task.get() == 1 {
                        reg_task
                            .apply_control(op, JobAction::Pause, &peek_task)
                            .unwrap();
                    }
                },
            )
            .await
        });

        while exe.try_tick() {}
        // Task must be parked at PauseWait after step 1; step 2 has NOT run.
        assert_eq!(steps_run.get(), 1);
        assert!(!task.is_finished());

        PausedTestHarness {
            exe,
            peek,
            registry,
            shutdown,
            steps_run,
            cancel_called,
            task,
        }
    }

    #[test]
    fn drive_step_job_completes_normally_and_invokes_after_step() {
        let job = BackgroundJob::new(7, 4096, true);
        assert!(job.try_begin(1));
        let shutdown = Cell::new(false);
        let steps = Cell::new(0u64);
        let hook_cursors = RefCell::new(Vec::new());
        let cancel_called = Cell::new(false);

        let outcome = smol::block_on(drive_test_scrub(
            &job,
            &shutdown,
            &steps,
            |n| {
                Ok(match n {
                    1 => scrub_report(1, 3, false, &[10]),
                    2 => scrub_report(2, 3, false, &[10, 20, 30]),
                    _ => scrub_report(3, 3, true, &[10, 20, 30]),
                })
            },
            |_| {
                cancel_called.set(true);
                None
            },
            |r| hook_cursors.borrow_mut().push(r.progress.cursor),
        ));

        assert!(!cancel_called.get());
        assert_eq!(steps.get(), 3);
        assert_eq!(*hook_cursors.borrow(), vec![1, 2]);
        match outcome {
            StepJobOutcome::Done(rep) => {
                assert!(rep.progress.done);
                assert_eq!(rep.progress.cursor, 3);
            }
            other => panic!("expected Done, got {other:?}"),
        }
        let op = job.op_progress().expect("snapshot published");
        assert!(!op.paused);
        assert!(op.cancellable);
    }

    #[test]
    fn drive_step_job_pause_parks_and_resume_wakes_to_completion() {
        let h = spawn_paused_job_test(OpKind::Scrub, 2, false);
        assert!(h.registry.scrub.op_progress().unwrap().paused);

        // Resuming via JobRegistry wakes the parked future and finishes step 2.
        h.registry
            .apply_control(OpKind::Scrub, JobAction::Resume, &h.peek)
            .unwrap();
        assert!(!h.registry.scrub.op_progress().unwrap().paused);

        let outcome = smol::block_on(h.exe.run(h.task));
        assert_eq!(h.steps_run.get(), 2);
        assert!(matches!(outcome, StepJobOutcome::Done(r) if r.progress.cursor == 2));

        let (events, latest, missed) = h.peek.events(None, None);
        assert_eq!(missed, 0);
        assert!(latest >= 2);
        assert!(
            events
                .iter()
                .any(|e| e.kind == EventKind::JobPaused { op: OpKind::Scrub })
        );
        assert!(
            events
                .iter()
                .any(|e| e.kind == EventKind::JobResumed { op: OpKind::Scrub })
        );
    }

    #[test]
    fn drive_step_job_cancel_while_running_calls_cancel_fn_and_stops() {
        // Case 1: cancel_fn supplies a report.
        let job = BackgroundJob::new(7, 4096, true);
        assert!(job.try_begin(1));
        let shutdown = Cell::new(false);
        let steps = Cell::new(0u64);
        let cancel_calls = Cell::new(0u64);

        let outcome = smol::block_on(drive_test_scrub(
            &job,
            &shutdown,
            &steps,
            |n| Ok(scrub_report(n, 5, false, &[n])),
            |n| {
                cancel_calls.set(cancel_calls.get() + 1);
                let mut r = scrub_report(n, 5, false, &[1]);
                r.aborted = true;
                Some(r)
            },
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
        let job2 = BackgroundJob::new(7, 4096, true);
        assert!(job2.try_begin(2));
        let steps2 = Cell::new(0u64);
        let outcome2 = smol::block_on(drive_test_scrub(
            &job2,
            &shutdown,
            &steps2,
            |n| Ok(scrub_report(n, 5, false, &[42])),
            |_| None,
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
        let h = spawn_paused_job_test(OpKind::Verify, 4, true);

        h.registry
            .apply_control(OpKind::Verify, JobAction::Cancel, &h.peek)
            .unwrap();
        let outcome = smol::block_on(h.exe.run(h.task));
        assert_eq!(
            h.steps_run.get(),
            1,
            "must not run another step after cancel"
        );
        assert!(h.cancel_called.get());
        assert!(matches!(
            outcome,
            StepJobOutcome::Cancelled(Some(r)) if r.progress.cursor == 1
        ));
    }

    #[test]
    fn drive_step_job_shutdown_while_paused_wakes_and_interrupts() {
        let h = spawn_paused_job_test(OpKind::Scrub, 4, false);

        h.shutdown.set(true);
        h.registry.wake_all_for_shutdown();

        let outcome = smol::block_on(h.exe.run(h.task));
        assert_eq!(h.steps_run.get(), 1);
        assert!(
            !h.cancel_called.get(),
            "shutdown interrupt must not call cancel_fn"
        );
        assert!(matches!(
            outcome,
            StepJobOutcome::Interrupted(Some(r)) if r.progress.cursor == 1
        ));
    }

    #[test]
    fn drive_step_job_propagates_step_error_with_last_snapshot() {
        let job = BackgroundJob::new(7, 4096, true);
        assert!(job.try_begin(1));
        let shutdown = Cell::new(false);
        let steps = Cell::new(0u64);

        let outcome = smol::block_on(drive_test_scrub(
            &job,
            &shutdown,
            &steps,
            |n| {
                if n == 1 {
                    Ok(scrub_report(1, 3, false, &[]))
                } else {
                    Err(ArrayError::Geometry("injected step failure"))
                }
            },
            |_| None,
            |_| {},
        ));

        assert_eq!(steps.get(), 2);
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
        let registry = JobRegistry::new(77, 4096, 65536);

        // Boot recovery starts running with (boot_id=77, job_id=1) and appears in active progress.
        let active = registry.collect_active_progress();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].boot_id, 77);
        assert_eq!(active[0].job_id, 1);
        assert_eq!(active[0].snapshot.progress().kind, OpKind::Recovery);

        // IdleClear slot rejects concurrent runs, allocates monotonic job_ids on record, and updates history.
        assert!(registry.try_begin_idle_clear());
        assert!(!registry.try_begin_idle_clear());
        let idle_done = registry.finish_idle_clear(3, JobTerminalState::Succeeded, 5);
        assert_eq!(idle_done.boot_id, 77);
        assert_eq!(idle_done.job_id, 2);
        assert!(registry.try_begin_idle_clear());
        let idle_done2 = registry.finish_idle_clear(3, JobTerminalState::Succeeded, 5);
        assert_eq!(idle_done2.boot_id, 77);
        assert_eq!(idle_done2.job_id, 3);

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
        let reb_id = registry
            .try_begin(&registry.rebuild)
            .expect("rebuild job_id");
        assert_eq!(reb_id, 4);
        assert!(registry.try_begin(&registry.rebuild).is_none());
        registry
            .rebuild
            .publish_snapshot(LiveJobSnapshot::Scrub(scrub_report(0, 10, false, &[])));
        let active = registry.collect_active_progress();
        assert_eq!(active.len(), 2);
        assert_eq!(active[1].boot_id, 77);
        assert_eq!(active[1].job_id, 4);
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

        // Finishing a job via JobRegistry::finish_job records its CompletedJob
        // in history and clears active progress + running flag.
        let completed = CompletedJob {
            boot_id: 77,
            job_id: reb_id,
            outcome: JobOutcome::Scrub {
                report: scrub_report(2, 2, true, &[]),
            },
            terminal: JobTerminalState::Succeeded,
            duration_ms: 42,
            finished_at_unix_ms: 0,
        };
        registry.finish_job(&registry.rebuild, completed.clone());
        assert!(!registry.rebuild.running());
        assert_eq!(registry.rebuild.job_id(), 0);
        assert!(registry.rebuild.op_progress().is_none());
        assert_eq!(registry.history_snapshot(), vec![completed, idle_done2]);
    }

    #[test]
    fn drive_step_job_cancelled_error_does_not_call_cancel_fn() {
        let job = BackgroundJob::new(7, 4096, true);
        let shutdown = Cell::new(false);
        let calls = Cell::new(0u32);
        let cancel_called = Cell::new(false);

        let fut = drive_step_job_with_hook(
            &job,
            &shutdown,
            || {
                let n = calls.get();
                calls.set(n + 1);
                async move {
                    if n == 0 {
                        Ok(scrub_report(1, 4, false, &[]))
                    } else {
                        Err(ArrayError::Cancelled)
                    }
                }
            },
            || {
                cancel_called.set(true);
                Some(scrub_report(9, 9, true, &[]))
            },
            |r| LiveJobSnapshot::Scrub(r.clone()),
            |r| r.progress.cursor >= r.progress.total,
            |_| async {},
        );
        let mut fut = std::pin::pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        let outcome = match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("drive_step_job_with_hook unexpectedly parked"),
        };

        assert!(
            !cancel_called.get(),
            "cancel_fn must not run on ArrayError::Cancelled"
        );
        match outcome {
            StepJobOutcome::Cancelled(Some(r)) => {
                assert_eq!(r.progress.cursor, 1);
                assert_eq!(r.progress.total, 4);
            }
            other => panic!("expected Cancelled(Some(last)), got {other:?}"),
        }
    }

    #[test]
    fn recovery_op_progress_uses_granules_for_rate_and_eta_mid_region() {
        let granule_size = 4096u64;
        let region_size = 1 << 20;
        let job = BackgroundJob::new_boot_recovery(9, 1, granule_size, region_size);
        job.started
            .set(Some(Instant::now() - std::time::Duration::from_secs(2)));

        // Mid-region progress: 0/1 regions finished, but 500/1000 granules done.
        job.publish_snapshot(LiveJobSnapshot::Recovery(RecoveryReport {
            progress: Progress {
                kind: OpKind::Recovery,
                unit: OpUnit::Regions,
                cursor: 0,
                total: 1,
                done: false,
            },
            granules_rewritten: 450,
            unrecoverable_granules: 50,
            total_granules: 1000,
            was_clean: false,
        }));
        let op = job.op_progress().expect("recovery progress active");
        // 500 * 4096 = 2_048_000 bytes over ~2 s => ~1_024_000 B/s, ETA ~2000 ms.
        assert!(
            op.rate.bytes_per_sec >= 500_000 && op.rate.bytes_per_sec <= 1_100_000,
            "expected granule-based throughput ~1 MiB/s mid-region, got {:?}",
            op.rate
        );
        let eta = op.rate.eta_ms.expect("ETA must be computed mid-region");
        assert!(
            (1_500..=3_000).contains(&eta),
            "expected ETA ~2000 ms, got {eta} ms"
        );

        // Fallback when total_granules == 0 uses region_size.
        job.publish_snapshot(LiveJobSnapshot::Recovery(RecoveryReport {
            progress: Progress {
                kind: OpKind::Recovery,
                unit: OpUnit::Regions,
                cursor: 1,
                total: 4,
                done: false,
            },
            granules_rewritten: 0,
            unrecoverable_granules: 0,
            total_granules: 0,
            was_clean: false,
        }));
        let fallback = job.op_progress().expect("fallback progress active");
        assert!(
            fallback.rate.bytes_per_sec >= 200_000,
            "expected region-based fallback rate, got {:?}",
            fallback.rate
        );
        assert!(fallback.rate.eta_ms.is_some());
    }

    #[test]
    fn job_registry_release_idle_clear_preserves_history_and_releases_slot() {
        let registry = JobRegistry::new(55, 4096, 65536);

        // 1. Real clear allocates job_id=2, records history, and releases the slot.
        assert!(registry.try_begin_idle_clear());
        let cleared_job = registry.finish_idle_clear(2, JobTerminalState::Succeeded, 12);
        assert_eq!(cleared_job.boot_id, 55);
        assert_eq!(cleared_job.job_id, 2);
        assert_eq!(registry.history_snapshot(), vec![cleared_job.clone()]);

        // 2. No-op pass releases the slot WITHOUT clobbering history OR burning a job_id.
        assert!(registry.try_begin_idle_clear());
        assert!(!registry.try_begin_idle_clear());
        registry.release_idle_clear();
        assert_eq!(registry.history_snapshot(), vec![cleared_job]);

        // 3. Slot is free again; a failed IdleClear gets job_id=3 (not 4) and IS recorded.
        assert!(registry.try_begin_idle_clear());
        let failed_job = registry.finish_idle_clear(
            0,
            JobTerminalState::Failed {
                message: "injected intent EIO".into(),
            },
            3,
        );
        assert_eq!(failed_job.boot_id, 55);
        assert_eq!(failed_job.job_id, 3);
        assert_eq!(registry.history_snapshot(), vec![failed_job]);
        assert!(registry.try_begin_idle_clear());
        registry.release_idle_clear();
    }
}
