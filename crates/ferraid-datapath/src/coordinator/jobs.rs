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
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ferraid_core::array::{ArrayError, DiskHealth, OpKind, OpUnit, Progress, RecoveryReport};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::layout::SWEEP_CHUNK_BYTES;
use ferraid_proto::rpc::{JobAction, RpcErrorCode};
use ferraid_proto::status::{
    CompletedJob, EventKind, JobHistory, JobOutcome, JobTerminalState, LiveJobSnapshot, OpProgress,
    Severity, WindowedRate,
};

use super::boot::{
    BootError, BootPhase, BootReadySender, MatchedResumeSpare, RecoveryOutcome,
    SyncParityTargetPlan,
};
use super::mailbox::{CoordRpcError, DoorbellWakeFuture, EventfdDoorbell, wake_doorbell};
use super::peek::PeekHandle;
use super::{CoordState, Core};

/// Reduced background sweep step budget (64 KiB vs 256 KiB idle) while
/// foreground guest I/O is active or recently active, shrinking stripe-lock
/// contention and per-step disk queue bursts.
pub(crate) const THROTTLED_STEP_BYTES: u64 = 64 * 1024;
/// Cooldown window after the last foreground guest I/O completes during which
/// background sweeps remain paced (bridges gaps in synchronous QD=1 bursts).
pub(crate) const GUEST_ACTIVITY_WINDOW: Duration = Duration::from_millis(100);
/// Bounded cooperative pause between throttled background steps while
/// foreground guest I/O is active/recent, yielding the coordinator loop so
/// incoming guest I/Os drain promptly without starving background progress.
pub(crate) const GUEST_ACTIVE_STEP_PAUSE: Duration = Duration::from_millis(2);

/// Single-threaded foreground guest I/O activity tracker owned by
/// [`JobRegistry`] to pace cooperative background sweeps (`rebuild`, `scrub`,
/// `verify`).
///
/// Zero-cost when idle (`inflight == 0 && last_completed.is_none()` requires
/// zero clock reads or timers) and zero clock reads while `inflight > 0`
/// (only records `Instant::now()` when `inflight` drains `1 -> 0`).
pub(crate) struct GuestIoActivity {
    inflight: Cell<u32>,
    last_completed: Cell<Option<Instant>>,
    busy_window: Duration,
    step_pause: Duration,
}

impl GuestIoActivity {
    pub(crate) fn new() -> Self {
        Self::with_params(GUEST_ACTIVITY_WINDOW, GUEST_ACTIVE_STEP_PAUSE)
    }

    pub(crate) fn with_params(busy_window: Duration, step_pause: Duration) -> Self {
        Self {
            inflight: Cell::new(0),
            last_completed: Cell::new(None),
            busy_window,
            step_pause,
        }
    }

    /// Enter a foreground guest I/O request, returning an RAII guard that
    /// decrements `inflight` and starts the cooldown window when the last
    /// concurrent request completes.
    pub(crate) fn enter(self: &Rc<Self>) -> GuestIoGuard {
        let next = self.inflight.get().saturating_add(1);
        self.inflight.set(next);
        GuestIoGuard {
            activity: Rc::clone(self),
        }
    }

    /// True if any foreground guest I/O is currently in flight or completed
    /// within `busy_window` of `now`. Clears `last_completed` once expired so
    /// subsequent idle checks avoid calling `Instant::now()`.
    pub(crate) fn is_busy_at(&self, now: Instant) -> bool {
        if self.inflight.get() > 0 {
            return true;
        }
        let Some(last) = self.last_completed.get() else {
            return false;
        };
        if now.saturating_duration_since(last) < self.busy_window {
            true
        } else {
            self.last_completed.set(None);
            false
        }
    }

    /// True if foreground guest I/O is active or within `busy_window`.
    pub(crate) fn is_busy(&self) -> bool {
        if self.inflight.get() > 0 {
            return true;
        }
        if self.last_completed.get().is_none() {
            return false;
        }
        self.is_busy_at(Instant::now())
    }

    /// Per-step byte budget (`SWEEP_CHUNK_BYTES` when idle,
    /// `THROTTLED_STEP_BYTES` while guest I/O is active/recent).
    pub(crate) fn step_bytes(&self) -> u64 {
        if self.is_busy() {
            THROTTLED_STEP_BYTES
        } else {
            SWEEP_CHUNK_BYTES
        }
    }

    /// Bounded cooperative pause after a non-terminal step, or `None` when
    /// foreground guest I/O is idle (full speed).
    pub(crate) fn pause_duration(&self) -> Option<Duration> {
        if !self.step_pause.is_zero() && self.is_busy() {
            Some(self.step_pause)
        } else {
            None
        }
    }
}

/// RAII token tracking one active foreground guest I/O on `ferraid-coord`.
pub(crate) struct GuestIoGuard {
    activity: Rc<GuestIoActivity>,
}

impl Drop for GuestIoGuard {
    fn drop(&mut self) {
        let next = self.activity.inflight.get().saturating_sub(1);
        self.activity.inflight.set(next);
        if next == 0 {
            self.activity.last_completed.set(Some(Instant::now()));
        }
    }
}

/// Guest-activity-aware pacer passed into [`drive_step_job`] and
/// [`drive_checkpointed_steps`] for `rebuild`, `sync_parity`, `clear`,
/// `scrub`, and `verify`.
pub(crate) struct JobPacer {
    activity: Rc<GuestIoActivity>,
    doorbell: Option<Arc<EventfdDoorbell>>,
}

impl JobPacer {
    pub(crate) fn new(activity: Rc<GuestIoActivity>, doorbell: Arc<EventfdDoorbell>) -> Self {
        Self {
            activity,
            doorbell: Some(doorbell),
        }
    }

    #[cfg(test)]
    pub(crate) fn new_without_doorbell(activity: Rc<GuestIoActivity>) -> Self {
        Self {
            activity,
            doorbell: None,
        }
    }

    pub(crate) fn step_bytes(&self) -> u64 {
        self.activity.step_bytes()
    }

    /// Yield for a bounded cooperative pause between non-terminal background
    /// steps while foreground guest I/O is active/recent. Returns immediately
    /// (zero timer overhead) when idle, and wakes immediately on `pause`,
    /// `cancel`, or `shutdown`.
    pub(crate) async fn wait_if_busy(&self, job: &BackgroundJob, shutdown: &Cell<bool>) {
        if job.is_cancelled() || job.is_paused() || job.is_preempted() || shutdown.get() {
            return;
        }
        let Some(dur) = self.activity.pause_duration() else {
            return;
        };

        enum PaceTimer {
            WithDoorbell(DoorbellWakeFuture<smol::Timer>),
            Plain(smol::Timer),
        }

        struct ThrottleWait<'a> {
            job: &'a BackgroundJob,
            shutdown: &'a Cell<bool>,
            timer: PaceTimer,
        }

        impl Drop for ThrottleWait<'_> {
            fn drop(&mut self) {
                let _ = self.job.waker.take();
            }
        }

        impl Future for ThrottleWait<'_> {
            type Output = ();

            fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
                if self.job.is_cancelled()
                    || self.job.is_paused()
                    || self.job.is_preempted()
                    || self.shutdown.get()
                {
                    return Poll::Ready(());
                }
                let ready = match &mut self.timer {
                    PaceTimer::WithDoorbell(t) => Pin::new(t).poll(cx).is_ready(),
                    PaceTimer::Plain(t) => Pin::new(t).poll(cx).is_ready(),
                };
                if ready {
                    Poll::Ready(())
                } else {
                    self.job.waker.set(Some(cx.waker().clone()));
                    Poll::Pending
                }
            }
        }

        let timer = match &self.doorbell {
            Some(db) => {
                PaceTimer::WithDoorbell(wake_doorbell(Arc::clone(db), smol::Timer::after(dur)))
            }
            None => PaceTimer::Plain(smol::Timer::after(dur)),
        };
        ThrottleWait {
            job,
            shutdown,
            timer,
        }
        .await;
    }
}

/// Current wall-clock timestamp in Unix milliseconds.
pub(crate) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Target disk metadata for a disk-scoped background job (`Rebuild`,
/// `SyncParity`, `Clear`). `guid` is `Some` for single-target jobs and `None`
/// for multi-target jobs so `JobStarted`/`JobPaused`/`JobResumed`/
/// `JobFinished` never leak one member's GUID onto a multi-disk event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JobTarget {
    pub(crate) disk: String,
    pub(crate) guid: Option<ferraid_core::meta::Guid>,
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
    default_cancellable: bool,
    cancellable: Cell<bool>,
    pauseable: bool,
    snapshot: RefCell<Option<LiveJobSnapshot>>,
    target_disk: RefCell<Option<JobTarget>>,
    cancelled: Cell<bool>,
    paused: Cell<bool>,
    preempted: Cell<bool>,
    waker: Cell<Option<Waker>>,
    idle_waiter: Cell<Option<Waker>>,
    started: Cell<Option<Instant>>,
    #[cfg(any(test, feature = "test-utils"))]
    test_step_gate: RefCell<
        Option<(
            TestRebuildGate,
            std::sync::Arc<super::mailbox::EventfdDoorbell>,
        )>,
    >,
}

/// Deterministic test-only step gate allowing rebuild/clear control tests to
/// pause/cancel without racing against disk image size.
///
/// Unlike `BackgroundJob::request_pause`, holding this gate parks the driver
/// between step batches while keeping `paused == false` so tests can exercise
/// real `Pause` / `Resume` / `Cancel` RPC transitions deterministically.
#[cfg(any(test, feature = "test-utils"))]
#[derive(Clone)]
pub struct TestRebuildGate {
    inner: std::sync::Arc<(std::sync::Mutex<TestRebuildGateState>, std::sync::Condvar)>,
}

#[cfg(any(test, feature = "test-utils"))]
struct TestRebuildGateState {
    remaining_steps: u64,
    parked_count: u64,
    waiter: Option<(Waker, std::sync::Arc<super::mailbox::EventfdDoorbell>)>,
}

#[cfg(any(test, feature = "test-utils"))]
impl std::fmt::Debug for TestRebuildGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TestRebuildGate(..)")
    }
}

#[cfg(any(test, feature = "test-utils"))]
impl TestRebuildGate {
    /// Create a gate held before the first rebuild step (budget = 0).
    pub fn new_held() -> Self {
        Self::new_with_steps(0)
    }

    /// Create a gate permitting `steps` rebuild steps before parking.
    pub fn new_with_steps(steps: u64) -> Self {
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
    pub fn hold(&self) {
        let mut st = self.inner.0.lock().unwrap_or_else(|e| e.into_inner());
        st.remaining_steps = 0;
    }

    /// Lift the gate so rebuild steps proceed freely and wake any parked task.
    pub fn release(&self) {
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
    pub fn wait_parked(&self, target: u64) {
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
                if self.job.is_cancelled()
                    || self.job.is_paused()
                    || self.job.is_preempted()
                    || self.shutdown.get()
                {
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
    fn new_with(
        boot_id: u64,
        job_id: u64,
        running: bool,
        snapshot: Option<LiveJobSnapshot>,
        started: Option<Instant>,
        cancellable: bool,
        pauseable: bool,
    ) -> Self {
        Self {
            boot_id,
            job_id: Cell::new(job_id),
            running: Cell::new(running),
            default_cancellable: cancellable,
            cancellable: Cell::new(cancellable),
            pauseable,
            snapshot: RefCell::new(snapshot),
            target_disk: RefCell::new(None),
            cancelled: Cell::new(false),
            paused: Cell::new(false),
            preempted: Cell::new(false),
            waker: Cell::new(None),
            idle_waiter: Cell::new(None),
            started: Cell::new(started),
            #[cfg(any(test, feature = "test-utils"))]
            test_step_gate: RefCell::new(None),
        }
    }

    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn set_test_step_gate(
        &self,
        gate: Option<(
            TestRebuildGate,
            std::sync::Arc<super::mailbox::EventfdDoorbell>,
        )>,
    ) {
        *self.test_step_gate.borrow_mut() = gate;
    }

    #[cfg(any(test, feature = "test-utils"))]
    async fn wait_if_test_gated(&self, shutdown: &Cell<bool>) {
        let Some((gate, doorbell)) = self.test_step_gate.borrow().clone() else {
            return;
        };
        gate.wait_for_step(self, shutdown, &doorbell).await;
    }

    pub(crate) fn new(boot_id: u64, cancellable: bool) -> Self {
        Self::new_with(boot_id, 0, false, None, None, cancellable, cancellable)
    }

    /// A pauseable/resumable job that is non-cancellable online (e.g. `Clear`, `SyncParity`).
    pub(crate) fn new_pause_only(boot_id: u64) -> Self {
        Self::new_with(boot_id, 0, false, None, None, false, true)
    }

    /// A job born already running (boot resync driver).
    pub(crate) fn new_running(
        boot_id: u64,
        job_id: u64,
        initial: LiveJobSnapshot,
        cancellable: bool,
    ) -> Self {
        Self::new_with(
            boot_id,
            job_id,
            true,
            Some(initial),
            Some(Instant::now()),
            cancellable,
            cancellable,
        )
    }

    /// Initial boot-time dirty-region resync job, born running before the first step.
    pub(crate) fn new_boot_recovery(boot_id: u64, job_id: u64) -> Self {
        Self::new_running(
            boot_id,
            job_id,
            LiveJobSnapshot::Resync(RecoveryReport {
                progress: Progress {
                    kind: OpKind::Resync,
                    unit: OpUnit::Regions,
                    cursor: 0,
                    total: 0,
                    done: false,
                },
                bytes_rewritten: 0,
                unrecoverable_bytes: 0,
                total_bytes: 0,
                was_clean: false,
            }),
            false,
        )
    }

    fn reset_tokens(&self) {
        self.cancellable.set(self.default_cancellable);
        self.cancelled.set(false);
        self.paused.set(false);
        self.preempted.set(false);
        let _ = self.waker.take();
        let _ = self.target_disk.take();
    }

    pub(crate) fn set_cancellable(&self, cancellable: bool) {
        self.cancellable.set(cancellable);
    }

    pub(crate) fn set_target_disk(&self, target: JobTarget) {
        *self.target_disk.borrow_mut() = Some(target);
    }

    pub(crate) fn target_disk(&self) -> Option<JobTarget> {
        self.target_disk.borrow().clone()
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
        if let Some(w) = self.idle_waiter.take() {
            w.wake();
        }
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

    pub(crate) fn is_preempted(&self) -> bool {
        self.preempted.get()
    }

    /// Preempt a running job (e.g. suspending `ClearJob` so an urgent online
    /// `ReplaceJob` can own `checkpoints.state` exclusively). Wakes any parked
    /// pause/throttle/test-gate waiter immediately.
    pub(crate) fn request_preempt(&self) -> bool {
        if !self.running.get() {
            return false;
        }
        self.preempted.set(true);
        self.paused.set(false);
        self.wake_for_shutdown();
        true
    }

    /// Park until this job's `running` flag clears (finished or aborted).
    pub(crate) async fn wait_idle(&self) {
        struct IdleWait<'a> {
            job: &'a BackgroundJob,
        }
        impl Future for IdleWait<'_> {
            type Output = ();

            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
                if !self.job.running.get() {
                    return Poll::Ready(());
                }
                self.job.idle_waiter.set(Some(cx.waker().clone()));
                Poll::Pending
            }
        }
        IdleWait { job: self }.await;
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
            || !self.pauseable
            || self.paused.get()
            || self.cancelled.get()
            || self.preempted.get()
        {
            return false;
        }
        self.paused.set(true);
        self.wake_for_shutdown();
        true
    }

    /// Returns `true` if transitioned from paused -> running.
    pub(crate) fn request_resume(&self) -> bool {
        if !self.running.get() || !self.pauseable || !self.paused.get() {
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
                if !self.job.paused.get()
                    || self.job.cancelled.get()
                    || self.job.preempted.get()
                    || self.shutdown.get()
                {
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
        if let Some(w) = self.idle_waiter.take() {
            w.wake();
        }
    }

    /// Snapshot active [`OpProgress`] for [`super::peek::CoreSnapshot`], or
    /// `None` when idle.
    pub(crate) fn op_progress(&self, region_size: u64) -> Option<OpProgress> {
        let snapshot = self.snapshot.borrow().clone()?;
        let elapsed_ms = self.elapsed_ms();
        let paused = self.paused.get();
        let rate = if elapsed_ms > 0 && !paused {
            let (done_bytes, total_bytes) = snapshot.byte_progress(region_size);
            let remaining_bytes = total_bytes.saturating_sub(done_bytes);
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
/// `sync_parity`, `clear`, `scrub`, `verify`, `recovery`, plus
/// `idle_clear_running`), unified completed-job [`JobHistory`], shutdown
/// wakeup, active-progress collection, and cooperative job control dispatch.
pub(crate) struct JobRegistry {
    pub(crate) rebuild: BackgroundJob,
    pub(crate) sync_parity: BackgroundJob,
    pub(crate) clear: BackgroundJob,
    pub(crate) scrub: BackgroundJob,
    pub(crate) verify: BackgroundJob,
    pub(crate) recovery: BackgroundJob,
    guest_activity: Rc<GuestIoActivity>,
    boot_id: u64,
    region_size: u64,
    next_job_id: Cell<u64>,
    idle_clear_running: Cell<bool>,
    history: RefCell<JobHistory>,
}

impl JobRegistry {
    pub(crate) fn new(boot_id: u64, region_size: u64) -> Self {
        Self {
            rebuild: BackgroundJob::new(boot_id, true),
            sync_parity: BackgroundJob::new_pause_only(boot_id),
            clear: BackgroundJob::new_pause_only(boot_id),
            scrub: BackgroundJob::new(boot_id, true),
            verify: BackgroundJob::new(boot_id, true),
            recovery: BackgroundJob::new_boot_recovery(boot_id, 1),
            guest_activity: Rc::new(GuestIoActivity::new()),
            boot_id,
            region_size,
            next_job_id: Cell::new(2),
            idle_clear_running: Cell::new(false),
            history: RefCell::new(JobHistory::default()),
        }
    }

    /// Record an in-flight foreground guest I/O request via RAII guard.
    pub(crate) fn enter_guest_io(&self) -> GuestIoGuard {
        self.guest_activity.enter()
    }

    /// Construct a [`JobPacer`] tied to this registry's foreground guest I/O
    /// activity tracker and the coordinator's `io_uring` wakeup doorbell.
    pub(crate) fn pacer(&self, doorbell: Arc<EventfdDoorbell>) -> JobPacer {
        JobPacer::new(Rc::clone(&self.guest_activity), doorbell)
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
        self.sync_parity.wake_for_shutdown();
        self.clear.wake_for_shutdown();
        self.scrub.wake_for_shutdown();
        self.verify.wake_for_shutdown();
    }

    /// Collect active [`OpProgress`] snapshots for every currently running
    /// user-visible background job.
    pub(crate) fn collect_active_progress(&self) -> Vec<OpProgress> {
        let rs = self.region_size;
        [
            self.recovery.op_progress(rs),
            self.rebuild.op_progress(rs),
            self.sync_parity.op_progress(rs),
            self.clear.op_progress(rs),
            self.scrub.op_progress(rs),
            self.verify.op_progress(rs),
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
            OpKind::Resync | OpKind::IdleClear => Err(CoordRpcError::err(
                RpcErrorCode::InvalidRequest,
                format!("{} cannot be paused or cancelled", op.name()),
            )),
            OpKind::Scrub => apply_job_control_to(op, action, &self.scrub, peek),
            OpKind::Verify => apply_job_control_to(op, action, &self.verify, peek),
            OpKind::Rebuild => apply_job_control_to(op, action, &self.rebuild, peek),
            OpKind::SyncParity => apply_job_control_to(op, action, &self.sync_parity, peek),
            OpKind::Clear => apply_job_control_to(op, action, &self.clear, peek),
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
                let (disk, guid) = match job.target_disk() {
                    Some(t) => (Some(t.disk), t.guid),
                    None => (None, None),
                };
                peek.emit_event(Severity::Info, EventKind::JobPaused { op, disk, guid });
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
                let (disk, guid) = match job.target_disk() {
                    Some(t) => (Some(t.disk), t.guid),
                    None => (None, None),
                };
                peek.emit_event(Severity::Info, EventKind::JobResumed { op, disk, guid });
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
                let msg = if op == OpKind::SyncParity {
                    "sync job for newly added parity is not cancellable online \
                     (stop the pool and run `ferraid disk remove` to drop it)"
                        .to_string()
                } else {
                    format!("{} job is not cancellable", op.name())
                };
                Err(CoordRpcError::err(RpcErrorCode::InvalidRequest, msg))
            }
        }
    }
}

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

/// Shared cooperative step loop backing [`drive_step_job`] and
/// [`drive_checkpointed_steps`]. Checks pause/test-gate/cancel/preempt/shutdown
/// strictly between batches and derives `(done, cursor)` from the published
/// [`LiveJobSnapshot::progress`].
#[allow(clippy::too_many_arguments)]
async fn drive_step_loop<R, PreFut, StepFut, PostFut>(
    job: &BackgroundJob,
    shutdown: &Cell<bool>,
    pacer: Option<&JobPacer>,
    mut pre_step: impl FnMut() -> PreFut,
    mut step_fn: impl FnMut(u64) -> StepFut,
    mut cancel_fn: impl FnMut() -> Option<R>,
    mut to_snapshot: impl FnMut(&R) -> LiveJobSnapshot,
    mut post_step: impl FnMut(u64) -> PostFut,
) -> StepJobOutcome<R>
where
    PreFut: Future<Output = ()>,
    StepFut: Future<Output = Result<R, ArrayError>>,
    PostFut: Future<Output = ()>,
{
    let mut last: Option<R> = None;
    loop {
        job.wait_if_paused(shutdown).await;
        #[cfg(any(test, feature = "test-utils"))]
        if !job.is_cancelled() && !job.is_preempted() && !shutdown.get() {
            job.wait_if_test_gated(shutdown).await;
            if job.is_paused() && !job.is_cancelled() && !job.is_preempted() && !shutdown.get() {
                continue;
            }
        }
        if job.is_cancelled() {
            return StepJobOutcome::Cancelled(cancel_fn().or(last));
        }
        if job.is_preempted() || shutdown.get() {
            return StepJobOutcome::Interrupted(last);
        }
        pre_step().await;
        let step_bytes = pacer.map_or(SWEEP_CHUNK_BYTES, JobPacer::step_bytes);
        match step_fn(step_bytes).await {
            Ok(r) => {
                let snap = to_snapshot(&r);
                let prog = snap.progress();
                job.publish_snapshot(snap);
                if prog.done {
                    return StepJobOutcome::Done(r);
                }
                if let Some(pacer) = pacer {
                    pacer.wait_if_busy(job, shutdown).await;
                }
                post_step(prog.cursor).await;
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

/// Cooperative async driver for stateless background sweeps (`Scrub`, `Verify`)
/// with optional guest-activity-aware pacing.
pub(crate) async fn drive_step_job<R, StepFut>(
    job: &BackgroundJob,
    shutdown: &Cell<bool>,
    pacer: Option<&JobPacer>,
    step_fn: impl FnMut(u64) -> StepFut,
    cancel_fn: impl FnMut() -> Option<R>,
    to_snapshot: impl FnMut(&R) -> LiveJobSnapshot,
) -> StepJobOutcome<R>
where
    StepFut: Future<Output = Result<R, ArrayError>>,
{
    drive_step_loop(
        job,
        shutdown,
        pacer,
        || std::future::ready(()),
        step_fn,
        cancel_fn,
        to_snapshot,
        |_| std::future::ready(()),
    )
    .await
}

/// Outcome of flushing and persisting checkpoint state for one checkpointed
/// step driver (`ReplaceJob`, `ClearJob`, or `SyncParityJob`).
pub(super) struct CheckpointFlushResult {
    /// True iff every active target's device flush AND `checkpoints.state`
    /// persistence succeeded (independent of `core.flush_all()`).
    pub(super) persisted_all_targets: bool,
    /// Cursor recorded into `CheckpointCadence` (same units as `evaluate`).
    pub(super) cadence_cursor: u64,
    /// True iff any entry wrote/attempted `clean_pause = true`.
    pub(super) wrote_clean_pause: bool,
}

/// Monomorphized cold-path adapter for checkpointed background jobs
/// (`ReplaceJob`, `ClearJob`, `SyncParityJob`) driven by
/// [`drive_checkpointed_steps`].
pub(super) trait CheckpointedStepper {
    type Report;

    fn cancel_core(&self) -> Option<Self::Report> {
        None
    }
    fn to_snapshot(&self, report: &Self::Report) -> LiveJobSnapshot;
    async fn clear_clean_pause_on_resume(&self);
    async fn step_core(&self, step_bytes: u64) -> Result<Self::Report, ArrayError>;
    async fn post_step(&self, _cursor: u64) {}
    async fn flush_and_checkpoint(&self, cursor: u64, clean_pause: bool) -> CheckpointFlushResult;
}

/// Monomorphized cooperative async driver for checkpointed background jobs.
/// Evaluates `cadence` **strictly after** [`CheckpointedStepper::post_step`] so
/// `Pause`, `Preempt`, or `Shutdown` arriving mid-promotion is honored on the
/// same step.
pub(super) async fn drive_checkpointed_steps<S: CheckpointedStepper>(
    stepper: &S,
    job: &BackgroundJob,
    shutdown: &Cell<bool>,
    pacer: Option<&JobPacer>,
    cadence: &CheckpointCadence,
) -> StepJobOutcome<S::Report> {
    drive_step_loop(
        job,
        shutdown,
        pacer,
        || async {
            if cadence.take_resumed_from_pause() {
                stepper.clear_clean_pause_on_resume().await;
            }
        },
        |step_bytes| stepper.step_core(step_bytes),
        || stepper.cancel_core(),
        |r| stepper.to_snapshot(r),
        |cursor| async move {
            stepper.post_step(cursor).await;
            match cadence.evaluate(cursor, job, shutdown) {
                CheckpointAction::DeferShutdown | CheckpointAction::None => {}
                CheckpointAction::Pause => {
                    cadence.record_flush(stepper.flush_and_checkpoint(cursor, true).await);
                }
                CheckpointAction::Periodic => {
                    cadence.record_flush(stepper.flush_and_checkpoint(cursor, false).await);
                }
            }
        },
    )
    .await
}

/// Action decided by [`CheckpointCadence::evaluate`] on each non-terminal step
/// hook across `ReplaceJob`, `SyncParityJob`, and `ClearJob`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CheckpointAction {
    /// Shutdown is in progress; defer final checkpoint to the post-loop
    /// `StepJobOutcome::Interrupted` handler (prevents shutdown double-flush).
    DeferShutdown,
    /// Job just paused (not cancelling); flush and persist a pause checkpoint.
    Pause,
    /// Periodic byte or wall-clock threshold reached; flush target(s) and
    /// persist an unclean checkpoint.
    Periodic,
    /// No checkpoint due on this step.
    None,
}

/// Shared periodic / pause-transition checkpoint cadence tracker reused by
/// `ReplaceJob`, `SyncParityJob`, and `ClearJob`.
pub(super) struct CheckpointCadence {
    last_ckpt_cursor: Cell<u64>,
    last_ckpt_at: Cell<Instant>,
    retry_after: Cell<Option<Instant>>,
    was_paused: Cell<bool>,
    bytes_threshold: u64,
    time_threshold: Duration,
}

impl CheckpointCadence {
    pub(super) fn new(initial_cursor: u64, bytes_threshold: u64, time_threshold: Duration) -> Self {
        Self {
            last_ckpt_cursor: Cell::new(initial_cursor),
            last_ckpt_at: Cell::new(Instant::now()),
            retry_after: Cell::new(None),
            was_paused: Cell::new(false),
            bytes_threshold,
            time_threshold,
        }
    }

    /// Bounded backoff after a failed flush or checkpoint write: prevents both
    /// deferring retry for a full `bytes_threshold`/`time_threshold` window and
    /// hammering `flush()` on every 256 KiB step.
    fn retry_cooldown(&self) -> Duration {
        self.time_threshold.min(Duration::from_secs(5))
    }

    /// Returns `true` once on the first step executed after resuming from a
    /// pause (so callers flip `clean_pause = false` on disk before stepping).
    pub(super) fn take_resumed_from_pause(&self) -> bool {
        self.was_paused.replace(false)
    }

    /// Evaluate whether the post-step hook should write a pause or periodic
    /// checkpoint (or defer for shutdown).
    pub(super) fn evaluate(
        &self,
        cursor: u64,
        job: &BackgroundJob,
        shutdown: &Cell<bool>,
    ) -> CheckpointAction {
        if shutdown.get() || job.is_preempted() {
            return CheckpointAction::DeferShutdown;
        }
        if job.is_paused() && !job.is_cancelled() {
            return CheckpointAction::Pause;
        }
        if let Some(until) = self.retry_after.get()
            && Instant::now() < until
        {
            return CheckpointAction::None;
        }
        let prev_cursor = self.last_ckpt_cursor.get();
        let should_ckpt = cursor > prev_cursor
            && (cursor.saturating_sub(prev_cursor) >= self.bytes_threshold
                || self.last_ckpt_at.get().elapsed() >= self.time_threshold);
        if should_ckpt {
            CheckpointAction::Periodic
        } else {
            CheckpointAction::None
        }
    }

    /// Record a durable checkpoint at `cursor`, clearing retry cooldown.
    fn mark_checkpointed(&self, cursor: u64, paused: bool) {
        self.last_ckpt_cursor.set(cursor);
        self.last_ckpt_at.set(Instant::now());
        self.retry_after.set(None);
        if paused {
            self.was_paused.set(true);
        }
    }

    /// Record a failed flush/write, imposing bounded retry cooldown without
    /// advancing `last_ckpt_cursor`.
    fn mark_attempt_failed(&self) {
        self.retry_after
            .set(Some(Instant::now() + self.retry_cooldown()));
    }

    /// Mark that at least one target attempted `clean_pause = true` so resume
    /// clears `clean_pause = false` even after a partial pause failure.
    fn mark_paused(&self) {
        self.was_paused.set(true);
    }

    /// Apply a completed [`CheckpointFlushResult`] to the cadence tracker.
    pub(super) fn record_flush(&self, res: CheckpointFlushResult) {
        if res.persisted_all_targets {
            self.mark_checkpointed(res.cadence_cursor, res.wrote_clean_pause);
        } else {
            if res.wrote_clean_pause {
                self.mark_paused();
            }
            self.mark_attempt_failed();
        }
    }
}

/// Per-target resolution state for multi-target background jobs (`ClearJob`
/// and `SyncParityJob`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TargetResolution {
    Active,
    Promoted,
    Failed,
}

/// Reconcile any still-`Active` target in a multi-target background job
/// (`ClearJob` or `SyncParityJob`) that has transitioned out of its in-progress
/// health state into `Healthy` (promote) or a fatal state (fail).
pub(super) async fn reconcile_target_transitions<T, PromoteFut, FailFut>(
    targets: &[T],
    dref_of: impl Fn(&T) -> DiskRef,
    resolution_of: impl Fn(&T) -> TargetResolution,
    disk_health: impl Fn(DiskRef) -> Option<DiskHealth>,
    mut on_promote: impl FnMut(usize) -> PromoteFut,
    mut on_fail: impl FnMut(usize) -> FailFut,
) where
    PromoteFut: Future<Output = ()>,
    FailFut: Future<Output = ()>,
{
    for (idx, target) in targets.iter().enumerate() {
        if resolution_of(target) != TargetResolution::Active {
            continue;
        }
        match disk_health(dref_of(target)) {
            Some(DiskHealth::Healthy) => on_promote(idx).await,
            None | Some(DiskHealth::Failed | DiskHealth::Absent | DiskHealth::ClearingFailed) => {
                on_fail(idx).await;
            }
            Some(DiskHealth::Clearing | DiskHealth::Rebuilding | DiskHealth::Syncing) => {}
        }
    }
}

/// Compute the terminal state for a multi-target background job (`ClearJob` or
/// `SyncParityJob`) once stepping finishes, giving promotion commit errors
/// precedence over per-target runtime failures.
pub(super) fn resolve_multi_target_terminal<'a>(
    op_label: &str,
    targets: impl IntoIterator<Item = (&'a str, TargetResolution)>,
    commit_errors: &[String],
) -> JobTerminalState {
    if !commit_errors.is_empty() {
        return JobTerminalState::Failed {
            message: format!(
                "{op_label} completed but promotion failed: {}",
                commit_errors.join("; ")
            ),
        };
    }
    let mut failed_labels = Vec::new();
    let mut any_promoted = false;
    for (label, res) in targets {
        match res {
            TargetResolution::Promoted => any_promoted = true,
            TargetResolution::Failed => failed_labels.push(label),
            TargetResolution::Active => {}
        }
    }
    if !failed_labels.is_empty() {
        let suffix = if any_promoted {
            "; remaining targets completed"
        } else {
            ""
        };
        return JobTerminalState::Failed {
            message: format!("{op_label} failed on {}{suffix}", failed_labels.join(", ")),
        };
    }
    JobTerminalState::Succeeded
}

/// Resolve an optional newly activated Partition 2 replica tuple for
/// `commit_config_adding_replica` when promoting a `Clearing` data disk,
/// `Syncing` parity disk, or completed replacement.
pub(super) fn resolve_extra_replica(
    part_uuid: ferraid_core::meta::PayloadPartUuid,
    meta_dev: Option<&crate::io::uring_dev::UringDev>,
    meta_part_uuid: Option<ferraid_core::meta::MetaPartUuid>,
    label: &str,
    noun: &str,
) -> Result<
    Option<(
        ferraid_core::meta::PayloadPartUuid,
        ferraid_core::meta::MetaPartUuid,
        crate::io::uring_dev::UringDev,
    )>,
    String,
> {
    match (meta_dev, meta_part_uuid) {
        (Some(dev), Some(meta_pu)) => Ok(Some((part_uuid, meta_pu, dev.clone()))),
        (None, None) => Ok(None),
        (None, Some(_)) => Err(format!(
            "missing Partition 2 device slice for promoted {noun} {label}"
        )),
        (Some(_), None) => Err(format!(
            "missing meta_part_uuid for promoted {noun} {label}"
        )),
    }
}

/// Pre-check `parity_epoch.checked_add(1)` overflow for every parity member in
/// `parity_pus` before entering a `ConfigMirror` mutation closure so
/// `ArrayMeta::fail_parity_members_bumping_epoch` cannot panic.
pub(super) fn check_parity_epoch_overflow(
    doc: &ferraid_core::meta::ArrayMeta,
    parity_pus: &[ferraid_core::meta::PayloadPartUuid],
) -> Result<(), String> {
    for m in &doc.members {
        if parity_pus.contains(&m.part_uuid)
            && let ferraid_core::meta::MemberRoleSpec::Parity { parity_epoch, .. } = m.role_spec
            && parity_epoch.checked_add(1).is_none()
        {
            return Err(format!("parity_epoch overflow fencing {}", m.label()));
        }
    }
    Ok(())
}

impl CoordState {
    /// Path to `<intent_dir>/<pool_id>/checkpoints.state` for this pool.
    pub(super) fn checkpoints_file(&self) -> std::path::PathBuf {
        crate::disk::checkpoints::checkpoints_path(
            &self.boot.intent_log_dir,
            &self.boot.array_guid.to_hex(),
        )
    }

    /// Drive a checkpointed background job (`ReplaceJob`, `ClearJob`, or
    /// `SyncParityJob`) using this pool's configured cadence and guest pacer.
    pub(super) async fn drive_checkpointed<S: CheckpointedStepper>(
        &self,
        stepper: &S,
        job: &BackgroundJob,
        initial_cursor: u64,
    ) -> StepJobOutcome<S::Report> {
        let cadence = CheckpointCadence::new(
            initial_cursor,
            self.boot.rebuild_checkpoint_bytes,
            self.boot.rebuild_checkpoint_interval,
        );
        let pacer = self.job_pacer();
        drive_checkpointed_steps(stepper, job, &self.shutdown_flag, Some(&pacer), &cadence).await
    }

    /// Atomically upsert `entries` into `<intent_dir>/<pool_id>/checkpoints.state`
    /// via `smol::unblock`, logging any failure and publishing a fresh snapshot.
    pub(super) async fn persist_checkpoints_offload(
        &self,
        entries: Vec<ferraid_core::checkpoints::TaskCheckpoint>,
        context_label: &str,
    ) -> Result<(), String> {
        if entries.is_empty() {
            return Ok(());
        }
        let array_guid = ferraid_core::meta::PoolGuid::try_new(self.boot.array_guid)
            .expect("boot array_guid must be non-zero");
        let path = self.checkpoints_file();
        let res = self
            .run_offload(move || {
                crate::disk::checkpoints::upsert_checkpoints(&path, array_guid, &entries)
                    .map_err(|e| format!("{e:#}"))
            })
            .await;
        let out = match res {
            Ok(Ok(())) => Ok(()),
            Ok(Err(e)) => {
                log::warn!("persisting checkpoints.state for {context_label} failed: {e}");
                Err(e)
            }
            Err(e) => {
                let msg = format!("offload checkpoint write failed: {e}");
                log::warn!("persisting checkpoints.state for {context_label} failed: {msg}");
                Err(msg)
            }
        };
        self.publish_snapshot();
        out
    }

    /// Atomically remove `member_part_uuid` from `checkpoints.state` via
    /// `smol::unblock`, logging any failure.
    pub(super) async fn remove_checkpoint_offload(
        &self,
        member_part_uuid: ferraid_core::meta::PayloadPartUuid,
        context_label: &str,
    ) {
        let Some(array_guid) = ferraid_core::meta::PoolGuid::try_new(self.boot.array_guid) else {
            return;
        };
        let path = self.checkpoints_file();
        let res = self
            .run_offload(move || {
                crate::disk::checkpoints::remove_checkpoint_for_member(
                    &path,
                    array_guid,
                    member_part_uuid,
                )
                .map_err(|e| format!("{e:#}"))
            })
            .await;
        match res {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => {
                log::warn!("removing checkpoint for {context_label} failed: {e}");
            }
            Err(e) => {
                log::warn!("offload checkpoint removal for {context_label} failed: {e}");
            }
        }
    }

    /// Flush all writable members in `ArrayCore` for clean-pause checkpointing,
    /// logging any error and returning whether the flush succeeded.
    pub(super) async fn flush_all_for_pause(&self, label: &str) -> bool {
        match self.core.flush_all().await {
            Ok(()) => true,
            Err(e) => {
                log::warn!("clean-pause array flush for {label} failed: {e}");
                false
            }
        }
    }

    /// Advance the boot background job chain:
    /// `resume_rebuild` -> `ClearJob` (all `Clearing` data disks in parallel) ->
    /// `SyncParityJob` (all `Syncing` parity disks in parallel).
    pub(super) fn maybe_start_next_pending_boot_job(self: &Rc<Self>) {
        if self.boot.read_only || self.shutdown_flag.get() {
            return;
        }
        if self.jobs.rebuild.running()
            || self.jobs.sync_parity.running()
            || self.jobs.clear.running()
        {
            return;
        }
        if self.maybe_start_pending_clear_data() {
            return;
        }
        self.maybe_start_pending_sync_parity();
    }

    /// Publish the start of a background job symmetrically to [`Self::finish_job`]:
    /// record optional target metadata, install the initial live snapshot, sync
    /// array state, publish a fresh [`CoreSnapshot`], and emit `EventKind::JobStarted`.
    pub(super) fn publish_job_started(
        &self,
        job: &BackgroundJob,
        target: Option<JobTarget>,
        initial: LiveJobSnapshot,
    ) {
        let op = initial.kind();
        let (disk, guid) = match &target {
            Some(t) => (Some(t.disk.clone()), t.guid),
            None => (None, None),
        };
        if let Some(target) = target {
            job.set_target_disk(target);
        }
        job.publish_snapshot(initial);
        self.sync_array_state();
        self.publish_snapshot();
        self.peek
            .emit_event(Severity::Info, EventKind::JobStarted { op, disk, guid });
    }

    /// Complete a background job with the load-bearing publication ordering:
    /// record `completed` into `self.jobs.history` BEFORE clearing active
    /// progress, sync array state, publish a fresh [`CoreSnapshot`], and emit
    /// `EventKind::JobFinished`.
    pub(super) fn finish_job(&self, job: &BackgroundJob, completed: CompletedJob) {
        let op = completed.kind();
        let aborted = completed.is_aborted();
        let event_err = completed.error_message().map(str::to_string);
        let (disk, guid) = match &completed.outcome {
            // Preserve `ReplaceJob`'s `new_part_guid` override on `Succeeded`
            // (both data rebuild and parity replacement).
            JobOutcome::Rebuild { disk, guid, .. } => (Some(disk.clone()), *guid),
            JobOutcome::SyncParity {
                disks,
                guid: Some(g),
                ..
            } => (Some(disks.clone()), Some(*g)),
            _ => match job.target_disk() {
                Some(t) => (Some(t.disk), t.guid),
                None => (None, None),
            },
        };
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
                disk,
                guid,
                error: event_err,
                aborted,
            },
        );
    }

    /// Start boot-time dirty-region recovery (or complete immediately in
    /// read-only mode), notifying `ready_tx` and chaining any boot background
    /// jobs (`resume_rebuild` -> `ClearJob` -> `SyncParityJob`) once recovery
    /// completes cleanly.
    pub(super) fn start_boot_recovery(
        self: &Rc<Self>,
        read_only: bool,
        read_only_was_clean: bool,
        resume_rebuild: Option<MatchedResumeSpare>,
        clear_data_plans: Vec<super::boot::ClearTargetPlan>,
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
            last_sweep: None,
        })
    }

    fn scrub_report(cursor: u64, total: u64, done: bool, items: &[u64]) -> ScrubReport {
        ScrubReport {
            progress: Progress {
                kind: OpKind::Scrub,
                unit: OpUnit::Bytes,
                cursor,
                total,
                done,
            },
            clean_bytes: cursor.saturating_sub(items.len() as u64),
            repaired_parity: items.len() as u64,
            repaired_bytes: 0,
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
    ) -> StepJobOutcome<ScrubReport> {
        drive_step_job(
            job,
            shutdown,
            None,
            |_| {
                let n = steps.get() + 1;
                steps.set(n);
                std::future::ready(step_fn(n))
            },
            || cancel_fn(steps.get()),
            |r| LiveJobSnapshot::Scrub(r.clone()),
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
        let registry = Rc::new(JobRegistry::new(1, 65536));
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
                |n| {
                    if n == 1 {
                        reg_task
                            .apply_control(op, JobAction::Pause, &peek_task)
                            .unwrap();
                    }
                    Ok(scrub_report(n, total, n >= total, &[n]))
                },
                |n| {
                    cancel_task.set(true);
                    cancel_returns_some.then(|| scrub_report(n, total, false, &[n]))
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
    fn drive_step_job_completes_normally() {
        let job = BackgroundJob::new(7, true);
        assert!(job.try_begin(1));
        let shutdown = Cell::new(false);
        let steps = Cell::new(0u64);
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
        ));

        assert!(!cancel_called.get());
        assert_eq!(steps.get(), 3);
        match outcome {
            StepJobOutcome::Done(rep) => {
                assert!(rep.progress.done);
                assert_eq!(rep.progress.cursor, 3);
            }
            other => panic!("expected Done, got {other:?}"),
        }
        let op = job.op_progress(1).expect("snapshot published");
        assert!(!op.paused);
        assert!(op.cancellable);
    }

    #[test]
    fn drive_step_job_pause_parks_and_resume_wakes_to_completion() {
        let h = spawn_paused_job_test(OpKind::Scrub, 2, false);
        assert!(h.registry.scrub.op_progress(1).unwrap().paused);

        // Resuming via JobRegistry wakes the parked future and finishes step 2.
        h.registry
            .apply_control(OpKind::Scrub, JobAction::Resume, &h.peek)
            .unwrap();
        assert!(!h.registry.scrub.op_progress(1).unwrap().paused);

        let outcome = smol::block_on(h.exe.run(h.task));
        assert_eq!(h.steps_run.get(), 2);
        assert!(matches!(outcome, StepJobOutcome::Done(r) if r.progress.cursor == 2));

        let (events, latest, missed) = h.peek.events(None, None);
        assert_eq!(missed, 0);
        assert!(latest >= 2);
        assert!(events.iter().any(|e| {
            e.kind
                == EventKind::JobPaused {
                    op: OpKind::Scrub,
                    disk: None,
                    guid: None,
                }
        }));
        assert!(events.iter().any(|e| {
            e.kind
                == EventKind::JobResumed {
                    op: OpKind::Scrub,
                    disk: None,
                    guid: None,
                }
        }));
    }

    #[test]
    fn drive_step_job_cancel_while_running_calls_cancel_fn_and_stops() {
        // Case 1: cancel_fn supplies a report.
        let job = BackgroundJob::new(7, true);
        assert!(job.try_begin(1));
        let shutdown = Cell::new(false);
        let steps = Cell::new(0u64);
        let cancel_calls = Cell::new(0u64);

        let outcome = smol::block_on(drive_test_scrub(
            &job,
            &shutdown,
            &steps,
            |n| {
                assert!(job.request_cancel());
                Ok(scrub_report(n, 5, false, &[n]))
            },
            |n| {
                cancel_calls.set(cancel_calls.get() + 1);
                let mut r = scrub_report(n, 5, false, &[1]);
                r.aborted = true;
                Some(r)
            },
        ));
        assert_eq!(steps.get(), 1);
        assert_eq!(cancel_calls.get(), 1);
        assert!(matches!(
            outcome,
            StepJobOutcome::Cancelled(Some(r)) if r.aborted && r.progress.cursor == 1
        ));

        // Case 2: cancel_fn returns None -> falls back to last step snapshot.
        let job2 = BackgroundJob::new(7, true);
        assert!(job2.try_begin(2));
        let steps2 = Cell::new(0u64);
        let outcome2 = smol::block_on(drive_test_scrub(
            &job2,
            &shutdown,
            &steps2,
            |n| {
                assert!(job2.request_cancel());
                Ok(scrub_report(n, 5, false, &[42]))
            },
            |_| None,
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
        let job = BackgroundJob::new(7, true);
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
        let registry = JobRegistry::new(77, 65536);

        // Boot recovery starts running with (boot_id=77, job_id=1) and appears in active progress.
        let active = registry.collect_active_progress();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].boot_id, 77);
        assert_eq!(active[0].job_id, 1);
        assert_eq!(active[0].snapshot.progress().kind, OpKind::Resync);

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
        for op in [OpKind::Resync, OpKind::IdleClear] {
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
        assert!(registry.rebuild.op_progress(1).is_none());
        assert_eq!(registry.history_snapshot(), vec![completed, idle_done2]);
    }

    #[test]
    fn drive_step_job_cancelled_error_does_not_call_cancel_fn() {
        let job = BackgroundJob::new(7, true);
        let shutdown = Cell::new(false);
        let calls = Cell::new(0u32);
        let cancel_called = Cell::new(false);

        let fut = drive_step_job(
            &job,
            &shutdown,
            None,
            |_| {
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
        );
        let mut fut = std::pin::pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        let outcome = match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("drive_step_job unexpectedly parked"),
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
    fn recovery_op_progress_uses_bytes_for_rate_and_eta_mid_region() {
        let region_size = 1 << 20;
        let job = BackgroundJob::new_boot_recovery(9, 1);
        job.started
            .set(Some(Instant::now() - std::time::Duration::from_secs(2)));

        // Mid-region progress: 0/1 regions finished, but 2_048_000 / 4_096_000 bytes done.
        job.publish_snapshot(LiveJobSnapshot::Resync(RecoveryReport {
            progress: Progress {
                kind: OpKind::Resync,
                unit: OpUnit::Regions,
                cursor: 0,
                total: 1,
                done: false,
            },
            bytes_rewritten: 450 * 4096,
            unrecoverable_bytes: 50 * 4096,
            total_bytes: 1000 * 4096,
            was_clean: false,
        }));
        let op = job
            .op_progress(region_size)
            .expect("recovery progress active");
        // 500 * 4096 = 2_048_000 bytes over ~2 s => ~1_024_000 B/s, ETA ~2000 ms.
        assert!(
            op.rate.bytes_per_sec >= 500_000 && op.rate.bytes_per_sec <= 1_100_000,
            "expected byte-based throughput ~1 MiB/s mid-region, got {:?}",
            op.rate
        );
        let eta = op.rate.eta_ms.expect("ETA must be computed mid-region");
        assert!(
            (1_500..=3_000).contains(&eta),
            "expected ETA ~2000 ms, got {eta} ms"
        );

        // Fallback when total_bytes == 0 uses region_size.
        job.publish_snapshot(LiveJobSnapshot::Resync(RecoveryReport {
            progress: Progress {
                kind: OpKind::Resync,
                unit: OpUnit::Regions,
                cursor: 1,
                total: 4,
                done: false,
            },
            bytes_rewritten: 0,
            unrecoverable_bytes: 0,
            total_bytes: 0,
            was_clean: false,
        }));
        let fallback = job
            .op_progress(region_size)
            .expect("fallback progress active");
        assert!(
            fallback.rate.bytes_per_sec >= 200_000,
            "expected region-based fallback rate, got {:?}",
            fallback.rate
        );
        assert!(fallback.rate.eta_ms.is_some());
    }

    #[test]
    fn job_registry_release_idle_clear_preserves_history_and_releases_slot() {
        let registry = JobRegistry::new(55, 65536);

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

    #[test]
    fn guest_io_activity_paces_while_active_or_in_cooldown_and_resets_when_idle() {
        let activity = Rc::new(GuestIoActivity::with_params(
            Duration::from_millis(50),
            Duration::from_millis(2),
        ));
        let t0 = Instant::now();
        assert!(!activity.is_busy_at(t0));
        assert_eq!(activity.step_bytes(), SWEEP_CHUNK_BYTES);
        assert_eq!(activity.pause_duration(), None);

        // Overlapping foreground I/Os keep `is_busy` true until the last guard drops.
        let g1 = activity.enter();
        let g2 = activity.enter();
        assert!(activity.is_busy());
        assert_eq!(activity.step_bytes(), THROTTLED_STEP_BYTES);
        assert_eq!(activity.pause_duration(), Some(Duration::from_millis(2)));

        drop(g1);
        assert!(activity.is_busy());
        assert!(activity.last_completed.get().is_none());

        drop(g2);
        let done_at = activity
            .last_completed
            .get()
            .expect("last_completed stamped");
        assert!(activity.is_busy_at(done_at + Duration::from_millis(25)));
        assert!(!activity.is_busy_at(done_at + Duration::from_millis(50)));
        assert!(
            activity.last_completed.get().is_none(),
            "expired cooldown must clear last_completed so idle checks skip clock reads"
        );
        assert_eq!(activity.step_bytes(), SWEEP_CHUNK_BYTES);
        assert_eq!(activity.pause_duration(), None);
    }

    #[test]
    fn drive_step_job_adjusts_step_budget_for_guest_activity_and_interrupts_pause_immediately() {
        // 1. Step budget dynamically switches 256 KiB -> 64 KiB under guest I/O and back.
        let activity = Rc::new(GuestIoActivity::with_params(
            Duration::ZERO,
            Duration::from_millis(1),
        ));
        let pacer = JobPacer::new_without_doorbell(Rc::clone(&activity));
        let job = BackgroundJob::new(11, true);
        assert!(job.try_begin(1));
        let shutdown = Cell::new(false);
        let budgets = RefCell::new(Vec::new());
        let active_guard: RefCell<Option<GuestIoGuard>> = RefCell::new(None);
        let step_idx = Cell::new(0u64);

        let outcome = smol::block_on(drive_step_job(
            &job,
            &shutdown,
            Some(&pacer),
            |step_bytes| {
                budgets.borrow_mut().push(step_bytes);
                let n = step_idx.get() + 1;
                step_idx.set(n);
                if n == 1 {
                    *active_guard.borrow_mut() = Some(activity.enter());
                } else if n == 2 {
                    *active_guard.borrow_mut() = None;
                }
                std::future::ready(Ok(scrub_report(n, 3, n >= 3, &[])))
            },
            || None,
            |r| LiveJobSnapshot::Scrub(r.clone()),
        ));
        assert!(matches!(outcome, StepJobOutcome::Done(_)));
        assert_eq!(
            *budgets.borrow(),
            vec![SWEEP_CHUNK_BYTES, THROTTLED_STEP_BYTES, SWEEP_CHUNK_BYTES]
        );

        // 2. Cancel and shutdown must wake a parked throttle timer immediately
        //    (never waiting out a long step_pause).
        for trigger_cancel in [true, false] {
            let exe = smol::LocalExecutor::new();
            let slow_activity = Rc::new(GuestIoActivity::with_params(
                Duration::from_secs(10),
                Duration::from_secs(10),
            ));
            let _held = slow_activity.enter();
            let slow_pacer = Rc::new(JobPacer::new_without_doorbell(Rc::clone(&slow_activity)));
            let slow_job = Rc::new(BackgroundJob::new(12, true));
            assert!(slow_job.try_begin(1));
            let sd = Rc::new(Cell::new(false));

            let job_t = Rc::clone(&slow_job);
            let sd_t = Rc::clone(&sd);
            let pacer_t = Rc::clone(&slow_pacer);
            let steps = Rc::new(Cell::new(0u64));
            let steps_t = Rc::clone(&steps);

            let task = exe.spawn(async move {
                drive_step_job(
                    &job_t,
                    &sd_t,
                    Some(&pacer_t),
                    |_| {
                        let n = steps_t.get() + 1;
                        steps_t.set(n);
                        std::future::ready(Ok(scrub_report(n, 5, false, &[])))
                    },
                    || Some(scrub_report(steps_t.get(), 5, false, &[])),
                    |r| LiveJobSnapshot::Scrub(r.clone()),
                )
                .await
            });

            while exe.try_tick() {}
            assert_eq!(steps.get(), 1);
            assert!(
                !task.is_finished(),
                "job must be parked in ThrottleWait after step 1"
            );

            let t0 = Instant::now();
            if trigger_cancel {
                assert!(slow_job.request_cancel());
            } else {
                sd.set(true);
                slow_job.wake_for_shutdown();
            }
            let out = smol::block_on(exe.run(task));
            assert!(
                t0.elapsed() < Duration::from_secs(1),
                "throttle pause must wake immediately on cancel/shutdown, took {:?}",
                t0.elapsed()
            );
            assert_eq!(steps.get(), 1);
            if trigger_cancel {
                assert!(matches!(out, StepJobOutcome::Cancelled(Some(_))));
            } else {
                assert!(matches!(out, StepJobOutcome::Interrupted(Some(_))));
            }
        }

        // 3. Pause arriving while parked in ThrottleWait must wake immediately,
        //    run `post_step` + pause flush checkpoint, and then park cleanly in
        //    `wait_if_paused` until resumed (which clears `clean_pause` before
        //    running step 2).
        {
            struct PauseThrottleStepper {
                steps: Rc<Cell<u64>>,
                flushes: Rc<RefCell<Vec<(u64, bool)>>>,
                resume_clears: Rc<Cell<u64>>,
            }
            impl CheckpointedStepper for PauseThrottleStepper {
                type Report = ScrubReport;
                fn to_snapshot(&self, r: &ScrubReport) -> LiveJobSnapshot {
                    LiveJobSnapshot::Scrub(r.clone())
                }
                async fn clear_clean_pause_on_resume(&self) {
                    self.resume_clears.set(self.resume_clears.get() + 1);
                }
                async fn step_core(&self, _step_bytes: u64) -> Result<ScrubReport, ArrayError> {
                    let n = self.steps.get() + 1;
                    self.steps.set(n);
                    Ok(scrub_report(n, 2, n >= 2, &[]))
                }
                async fn flush_and_checkpoint(
                    &self,
                    cursor: u64,
                    clean_pause: bool,
                ) -> CheckpointFlushResult {
                    self.flushes.borrow_mut().push((cursor, clean_pause));
                    CheckpointFlushResult {
                        persisted_all_targets: true,
                        cadence_cursor: cursor,
                        wrote_clean_pause: clean_pause,
                    }
                }
            }

            let exe = smol::LocalExecutor::new();
            let slow_activity = Rc::new(GuestIoActivity::with_params(
                Duration::from_secs(10),
                Duration::from_secs(10),
            ));
            let _held = slow_activity.enter();
            let slow_pacer = Rc::new(JobPacer::new_without_doorbell(Rc::clone(&slow_activity)));
            let slow_job = Rc::new(BackgroundJob::new(13, true));
            assert!(slow_job.try_begin(1));
            let sd = Rc::new(Cell::new(false));
            let steps = Rc::new(Cell::new(0u64));
            let flushes = Rc::new(RefCell::new(Vec::new()));
            let resume_clears = Rc::new(Cell::new(0u64));

            let job_t = Rc::clone(&slow_job);
            let sd_t = Rc::clone(&sd);
            let pacer_t = Rc::clone(&slow_pacer);
            let stepper = PauseThrottleStepper {
                steps: Rc::clone(&steps),
                flushes: Rc::clone(&flushes),
                resume_clears: Rc::clone(&resume_clears),
            };

            let task = exe.spawn(async move {
                let cadence = CheckpointCadence::new(0, u64::MAX, Duration::from_secs(60));
                drive_checkpointed_steps(&stepper, &job_t, &sd_t, Some(&pacer_t), &cadence).await
            });

            while exe.try_tick() {}
            assert_eq!(steps.get(), 1);
            assert!(flushes.borrow().is_empty());

            assert!(slow_job.request_pause());
            while exe.try_tick() {}
            assert_eq!(
                *flushes.borrow(),
                vec![(1, true)],
                "Pause arriving during ThrottleWait must write pause checkpoint before parking"
            );
            assert_eq!(steps.get(), 1, "must stay parked until resumed");
            assert!(!task.is_finished());

            assert!(slow_job.request_resume());
            let out = smol::block_on(exe.run(task));
            assert_eq!(resume_clears.get(), 1);
            assert!(matches!(out, StepJobOutcome::Done(r) if r.progress.cursor == 2));
        }
    }

    #[test]
    fn multi_target_reconcile_and_terminal_resolution() {
        let targets: Vec<(DiskRef, Cell<TargetResolution>)> = vec![
            (DiskRef::Data(0), Cell::new(TargetResolution::Promoted)), // already resolved -> skipped
            (DiskRef::Data(1), Cell::new(TargetResolution::Active)),
            (DiskRef::Data(2), Cell::new(TargetResolution::Active)),
            (DiskRef::Data(3), Cell::new(TargetResolution::Active)),
            (DiskRef::Data(4), Cell::new(TargetResolution::Active)),
        ];
        let disk_health = |dref| match dref {
            DiskRef::Data(0) | DiskRef::Data(1) => Some(DiskHealth::Healthy),
            DiskRef::Data(2) => Some(DiskHealth::ClearingFailed),
            DiskRef::Data(3) => Some(DiskHealth::Clearing),
            // Data(4) absent -> treated as failed.
            _ => None,
        };
        let promoted = RefCell::new(Vec::new());
        let failed = RefCell::new(Vec::new());

        smol::block_on(reconcile_target_transitions(
            &targets,
            |t| t.0,
            |t| t.1.get(),
            disk_health,
            |idx| {
                let promoted = &promoted;
                let targets = &targets;
                async move {
                    promoted.borrow_mut().push(idx);
                    targets[idx].1.set(TargetResolution::Promoted);
                }
            },
            |idx| {
                let failed = &failed;
                let targets = &targets;
                async move {
                    failed.borrow_mut().push(idx);
                    targets[idx].1.set(TargetResolution::Failed);
                }
            },
        ));
        assert_eq!(*promoted.borrow(), vec![1]);
        assert_eq!(*failed.borrow(), vec![2, 4]);
        assert_eq!(targets[3].1.get(), TargetResolution::Active);

        // Terminal precedence: commit errors beat runtime failures; partial failure notes survivors.
        assert_eq!(
            resolve_multi_target_terminal(
                "online clear",
                [
                    ("d0", TargetResolution::Promoted),
                    ("d1", TargetResolution::Promoted),
                    ("d2", TargetResolution::Promoted),
                ],
                &[],
            ),
            JobTerminalState::Succeeded
        );
        assert_eq!(
            resolve_multi_target_terminal(
                "online clear",
                [
                    ("d0", TargetResolution::Promoted),
                    ("d1", TargetResolution::Failed),
                    ("d2", TargetResolution::Failed),
                ],
                &["d0: commit err".into()],
            ),
            JobTerminalState::Failed {
                message: "online clear completed but promotion failed: d0: commit err".into(),
            }
        );
        assert_eq!(
            resolve_multi_target_terminal(
                "parity sync",
                [
                    ("d0", TargetResolution::Promoted),
                    ("d1", TargetResolution::Failed),
                    ("d2", TargetResolution::Promoted),
                ],
                &[],
            ),
            JobTerminalState::Failed {
                message: "parity sync failed on d1; remaining targets completed".into(),
            }
        );
        assert_eq!(
            resolve_multi_target_terminal("parity sync", [("p1", TargetResolution::Failed)], &[]),
            JobTerminalState::Failed {
                message: "parity sync failed on p1".into(),
            }
        );
    }

    #[test]
    fn checkpoint_cadence_retry_cooldown_avoids_flush_storm_and_retries_after_backoff() {
        let job = BackgroundJob::new(1, true);
        assert!(job.try_begin(1));
        let shutdown = Cell::new(false);

        // 1. Cooldown clamps at 5 s for large `time_threshold` and suppresses
        //    immediate per-step flush storms while never blocking Pause/Shutdown.
        let long_cadence = CheckpointCadence::new(0, 1024, Duration::from_secs(60));
        assert_eq!(long_cadence.retry_cooldown(), Duration::from_secs(5));
        assert_eq!(
            long_cadence.evaluate(1024, &job, &shutdown),
            CheckpointAction::Periodic
        );
        long_cadence.mark_attempt_failed();
        assert_eq!(
            long_cadence.evaluate(1024 + 256, &job, &shutdown),
            CheckpointAction::None,
            "failed checkpoint must not hammer flush() on the next 256 KiB step"
        );
        assert!(job.request_pause());
        assert_eq!(
            long_cadence.evaluate(1024 + 256, &job, &shutdown),
            CheckpointAction::Pause,
            "retry cooldown must never suppress Pause checkpoints"
        );
        assert!(job.request_resume());
        shutdown.set(true);
        assert_eq!(
            long_cadence.evaluate(1024 + 256, &job, &shutdown),
            CheckpointAction::DeferShutdown
        );
        shutdown.set(false);

        // 2. Small `time_threshold` bounds retry cooldown to `time_threshold`,
        //    retrying promptly once elapsed and resetting once checkpoint succeeds.
        let short_cadence = CheckpointCadence::new(0, 1024, Duration::from_millis(25));
        assert_eq!(short_cadence.retry_cooldown(), Duration::from_millis(25));
        assert_eq!(
            short_cadence.evaluate(1024, &job, &shutdown),
            CheckpointAction::Periodic
        );
        short_cadence.mark_attempt_failed();
        assert_eq!(
            short_cadence.evaluate(1280, &job, &shutdown),
            CheckpointAction::None
        );
        std::thread::sleep(Duration::from_millis(35));
        assert_eq!(
            short_cadence.evaluate(1280, &job, &shutdown),
            CheckpointAction::Periodic,
            "must retry once bounded cooldown elapses without waiting for another bytes_threshold"
        );
        short_cadence.mark_checkpointed(1280, false);
        assert_eq!(
            short_cadence.evaluate(1280 + 512, &job, &shutdown),
            CheckpointAction::None
        );
        assert_eq!(
            short_cadence.evaluate(1280 + 1024, &job, &shutdown),
            CheckpointAction::Periodic
        );
    }

    #[test]
    fn checkpoint_cadence_record_flush_handles_all_success_and_clean_pause_combinations() {
        let job = BackgroundJob::new(2, true);
        assert!(job.try_begin(1));
        let shutdown = Cell::new(false);
        let cadence = CheckpointCadence::new(0, 1024, Duration::from_secs(60));

        // 1. All targets persisted with clean_pause = false (periodic OR pause with core_ok = false):
        //    advances cadence cursor cleanly without arming resume clear.
        cadence.record_flush(CheckpointFlushResult {
            persisted_all_targets: true,
            cadence_cursor: 1024,
            wrote_clean_pause: false,
        });
        assert!(!cadence.take_resumed_from_pause());
        assert_eq!(
            cadence.evaluate(1024 + 512, &job, &shutdown),
            CheckpointAction::None
        );
        assert_eq!(
            cadence.evaluate(2048, &job, &shutdown),
            CheckpointAction::Periodic
        );

        // 2. All targets persisted with clean_pause = true:
        //    advances cadence cursor and arms one-shot `take_resumed_from_pause`.
        cadence.record_flush(CheckpointFlushResult {
            persisted_all_targets: true,
            cadence_cursor: 2048,
            wrote_clean_pause: true,
        });
        assert!(cadence.take_resumed_from_pause());
        assert!(!cadence.take_resumed_from_pause());
        assert_eq!(
            cadence.evaluate(2048 + 512, &job, &shutdown),
            CheckpointAction::None
        );

        // 3. Failed flush with wrote_clean_pause = false:
        //    holds cursor, arms retry cooldown, does NOT arm resume clear.
        cadence.record_flush(CheckpointFlushResult {
            persisted_all_targets: false,
            cadence_cursor: 3072,
            wrote_clean_pause: false,
        });
        assert!(!cadence.take_resumed_from_pause());
        assert_eq!(
            cadence.evaluate(4096, &job, &shutdown),
            CheckpointAction::None,
            "failed flush must activate retry cooldown"
        );

        // 4. Failed flush with wrote_clean_pause = true (partial clean pause or
        //    failed checkpoints.state fdatasync): holds cursor, arms retry cooldown,
        //    AND arms `take_resumed_from_pause` so resume clears `clean_pause = false`.
        cadence.record_flush(CheckpointFlushResult {
            persisted_all_targets: false,
            cadence_cursor: 4096,
            wrote_clean_pause: true,
        });
        assert!(cadence.take_resumed_from_pause());
        assert!(!cadence.take_resumed_from_pause());
        assert_eq!(
            cadence.evaluate(8192, &job, &shutdown),
            CheckpointAction::None,
            "partial clean-pause failure must keep retry cooldown active"
        );
    }

    #[test]
    fn drive_checkpointed_steps_honors_pause_preempt_and_shutdown_latched_during_post_step() {
        #[derive(Clone, Copy)]
        enum PostStepSignal {
            PauseOnStep1,
            PreemptOnStep1,
            ShutdownOnStep1,
        }

        struct SignalInPostStepStepper {
            job: Rc<BackgroundJob>,
            shutdown: Rc<Cell<bool>>,
            signal: PostStepSignal,
            steps: Rc<Cell<u64>>,
            flushes: Rc<RefCell<Vec<(u64, bool)>>>,
            resume_clears: Rc<Cell<u64>>,
        }

        impl CheckpointedStepper for SignalInPostStepStepper {
            type Report = ScrubReport;

            fn to_snapshot(&self, r: &ScrubReport) -> LiveJobSnapshot {
                LiveJobSnapshot::Scrub(r.clone())
            }

            async fn clear_clean_pause_on_resume(&self) {
                self.resume_clears.set(self.resume_clears.get() + 1);
            }

            async fn step_core(&self, _step_bytes: u64) -> Result<ScrubReport, ArrayError> {
                let n = self.steps.get() + 1;
                self.steps.set(n);
                Ok(scrub_report(n * 1024, 2048, n >= 2, &[]))
            }

            async fn post_step(&self, cursor: u64) {
                if cursor == 1024 {
                    match self.signal {
                        PostStepSignal::PauseOnStep1 => assert!(self.job.request_pause()),
                        PostStepSignal::PreemptOnStep1 => assert!(self.job.request_preempt()),
                        PostStepSignal::ShutdownOnStep1 => self.shutdown.set(true),
                    }
                }
            }

            async fn flush_and_checkpoint(
                &self,
                cursor: u64,
                clean_pause: bool,
            ) -> CheckpointFlushResult {
                self.flushes.borrow_mut().push((cursor, clean_pause));
                CheckpointFlushResult {
                    persisted_all_targets: true,
                    cadence_cursor: cursor,
                    wrote_clean_pause: clean_pause,
                }
            }
        }

        // Case A: Pause latched DURING `post_step` (with bytes_threshold unreachable)
        // must immediately run `flush_and_checkpoint(clean_pause = true)` on that
        // same step before parking, and clear `clean_pause` upon resume.
        {
            let exe = smol::LocalExecutor::new();
            let job = Rc::new(BackgroundJob::new(20, true));
            assert!(job.try_begin(1));
            let shutdown = Rc::new(Cell::new(false));
            let steps = Rc::new(Cell::new(0u64));
            let flushes = Rc::new(RefCell::new(Vec::new()));
            let resume_clears = Rc::new(Cell::new(0u64));

            let job_t = Rc::clone(&job);
            let sd_t = Rc::clone(&shutdown);
            let stepper = SignalInPostStepStepper {
                job: Rc::clone(&job),
                shutdown: Rc::clone(&shutdown),
                signal: PostStepSignal::PauseOnStep1,
                steps: Rc::clone(&steps),
                flushes: Rc::clone(&flushes),
                resume_clears: Rc::clone(&resume_clears),
            };
            let task = exe.spawn(async move {
                let cadence = CheckpointCadence::new(0, u64::MAX, Duration::from_secs(60));
                drive_checkpointed_steps(&stepper, &job_t, &sd_t, None, &cadence).await
            });

            while exe.try_tick() {}
            assert_eq!(steps.get(), 1);
            assert_eq!(
                *flushes.borrow(),
                vec![(1024, true)],
                "Pause latched during post_step must flush clean-pause checkpoint immediately"
            );
            assert!(!task.is_finished(), "must park at wait_if_paused");

            assert!(job.request_resume());
            let out = smol::block_on(exe.run(task));
            assert_eq!(resume_clears.get(), 1);
            assert_eq!(steps.get(), 2);
            assert!(matches!(out, StepJobOutcome::Done(r) if r.progress.cursor == 2048));
        }

        // Case B & C: Preempt or Shutdown latched DURING `post_step` (even when
        // cursor >= bytes_threshold would otherwise trigger Periodic) must defer
        // flushing (`0` flush calls) and immediately return Interrupted.
        for signal in [
            PostStepSignal::PreemptOnStep1,
            PostStepSignal::ShutdownOnStep1,
        ] {
            let job = Rc::new(BackgroundJob::new(21, true));
            assert!(job.try_begin(1));
            let shutdown = Rc::new(Cell::new(false));
            let steps = Rc::new(Cell::new(0u64));
            let flushes = Rc::new(RefCell::new(Vec::new()));
            let resume_clears = Rc::new(Cell::new(0u64));
            let stepper = SignalInPostStepStepper {
                job: Rc::clone(&job),
                shutdown: Rc::clone(&shutdown),
                signal,
                steps: Rc::clone(&steps),
                flushes: Rc::clone(&flushes),
                resume_clears: Rc::clone(&resume_clears),
            };
            let cadence = CheckpointCadence::new(0, 512, Duration::from_secs(60));
            let out = smol::block_on(drive_checkpointed_steps(
                &stepper, &job, &shutdown, None, &cadence,
            ));
            assert_eq!(steps.get(), 1);
            assert!(
                flushes.borrow().is_empty(),
                "Preempt/Shutdown latched during post_step must suppress periodic flush"
            );
            assert_eq!(resume_clears.get(), 0);
            assert!(matches!(
                out,
                StepJobOutcome::Interrupted(Some(r)) if r.progress.cursor == 1024
            ));
        }
    }
}
