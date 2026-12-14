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
use ferraid_proto::status::{
    EventKind, IdleClearSummary, LiveJobSnapshot, RecoverySummary, Severity,
};

use super::boot::{PendingResumeRebuild, RecoveryOutcome};
use super::mailbox::{CoordMsg, DoorbellChannel};
use super::peek::RawJobProgress;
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

/// Outcome of driving a scrub: completed, cancelled, interrupted by shutdown,
/// or errored.
pub(crate) enum ScrubRunOutcome {
    Done(ScrubReport),
    Cancelled(Option<ScrubReport>),
    Interrupted(Option<ScrubReport>),
    Failed(Option<ScrubReport>, ArrayError),
}

/// Background scrub driver: step until done, cooperatively pausing/cancelling
/// between `scrub_step` batches (never holding stripe locks while paused) and
/// notifying `on_repaired` for each newly repaired granule in the sample.
pub(crate) async fn run_scrub<O>(
    core: &Core,
    job: &BackgroundJob<O>,
    shutdown: &Cell<bool>,
    mut on_repaired: impl FnMut(u64),
) -> ScrubRunOutcome {
    let mut last: Option<ScrubReport> = None;
    let mut reported_items = 0usize;
    loop {
        job.wait_if_paused(shutdown).await;
        if job.is_cancelled() {
            let cancelled = core.cancel_scrub().or(last);
            return ScrubRunOutcome::Cancelled(cancelled);
        }
        if shutdown.get() {
            return ScrubRunOutcome::Interrupted(last);
        }
        match core.scrub_step(32).await {
            Ok(r) => {
                if r.repairs.items.len() > reported_items {
                    for &g in &r.repairs.items[reported_items..] {
                        on_repaired(g);
                    }
                    reported_items = r.repairs.items.len();
                }
                let done = r.progress.done;
                job.publish_snapshot(LiveJobSnapshot::Scrub(r.clone()));
                last = Some(r);
                if done {
                    return ScrubRunOutcome::Done(last.expect("just set"));
                }
            }
            Err(e) => return ScrubRunOutcome::Failed(last, e),
        }
    }
}

/// Outcome of driving a read-only parity verification sweep.
pub(crate) enum VerifyRunOutcome {
    Done(VerifyReport),
    Cancelled(Option<VerifyReport>),
    Interrupted(Option<VerifyReport>),
    Failed(Option<VerifyReport>, ArrayError),
}

/// Background read-only verify driver: steps `ArrayCore::verify_step` with
/// cooperative pause/cancel between batches and zero disk writes.
pub(crate) async fn run_verify<O>(
    core: &Core,
    job: &BackgroundJob<O>,
    shutdown: &Cell<bool>,
    mut on_mismatch: impl FnMut(u64),
) -> VerifyRunOutcome {
    let mut last: Option<VerifyReport> = None;
    let mut reported_items = 0usize;
    loop {
        job.wait_if_paused(shutdown).await;
        if job.is_cancelled() {
            let cancelled = core.cancel_verify().or(last);
            return VerifyRunOutcome::Cancelled(cancelled);
        }
        if shutdown.get() {
            return VerifyRunOutcome::Interrupted(last);
        }
        match core.verify_step(32).await {
            Ok(r) => {
                if r.mismatches.items.len() > reported_items {
                    for &g in &r.mismatches.items[reported_items..] {
                        on_mismatch(g);
                    }
                    reported_items = r.mismatches.items.len();
                }
                let done = r.progress.done;
                job.publish_snapshot(LiveJobSnapshot::Verify(r.clone()));
                last = Some(r);
                if done {
                    return VerifyRunOutcome::Done(last.expect("just set"));
                }
            }
            Err(e) => return VerifyRunOutcome::Failed(last, e),
        }
    }
}

impl CoordState {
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
            self.recovery.finish(Some(RecoverySummary {
                report,
                duration_ms: self.recovery.elapsed_ms(),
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
            match run_recovery(&st.core, &st.recovery, &st.shutdown_flag, move || {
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
                    st.recovery.finish(Some(RecoverySummary {
                        report: r,
                        duration_ms: st.recovery.elapsed_ms(),
                        error: None,
                    }));
                    st.check_state_transition();
                    st.publish_core_snapshot();
                    st.peek.record_transition(
                        Severity::Info,
                        EventKind::JobFinished {
                            op: OpKind::Recovery,
                            error: None,
                            aborted: false,
                        },
                        true,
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
