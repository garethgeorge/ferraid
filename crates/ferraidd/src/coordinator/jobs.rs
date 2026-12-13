//! Reusable bookkeeping cell for background work (`Recovery`, `Rebuild`,
//! `Scrub`, `Verify`, `IdleClear`), plus the cooperative `Cancel`/`Pause`
//! tokens, 8-sample [`RateWindow`] tracking, and scrub/verify drivers
//! (Design 02 §5.4).
//!
//! Preserves the two load-bearing publication orderings:
//! 1. **Acceptance before reply:** call [`publish_snapshot`] BEFORE replying
//!    acceptance so a racing `Status` never sees an accepted job as absent.
//! 2. **Outcome before progress clears:** [`finish`] records `last` FIRST,
//!    then clears the in-flight snapshot and running flag so "progress gone"
//!    always implies "outcome visible".

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};
use std::time::Instant;

use ferraid_common::array::{ArrayError, ScrubReport, VerifyReport};
use ferraid_common::status::{LiveJobSnapshot, OpProgress};
use ferraid_common::telemetry::RateWindow;

use super::Core;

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
/// its full in-flight [`LiveJobSnapshot`], 8-sample [`RateWindow`],
/// cooperative [`JobControlTokens`], and the last completed outcome `O`.
pub(crate) struct BackgroundJob<O> {
    running: Cell<bool>,
    cancellable: Cell<bool>,
    unit_bytes: Cell<u64>,
    snapshot: RefCell<Option<LiveJobSnapshot>>,
    rate_window: RefCell<RateWindow>,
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
            rate_window: RefCell::new(RateWindow::new()),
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
        let start_bytes = initial.progress().cursor.saturating_mul(unit_bytes);
        Self {
            running: Cell::new(true),
            cancellable: Cell::new(cancellable),
            unit_bytes: Cell::new(unit_bytes),
            snapshot: RefCell::new(Some(initial)),
            rate_window: RefCell::new(RateWindow::with_start(start_bytes, 0)),
            tokens: JobControlTokens::new(),
            last: RefCell::new(None),
            started: Cell::new(Some(Instant::now())),
        }
    }

    /// Claim the single running slot; resets control tokens and rate window.
    pub(crate) fn try_begin(&self) -> bool {
        if self.running.get() {
            return false;
        }
        self.running.set(true);
        self.tokens.reset();
        self.started.set(Some(Instant::now()));
        self.rate_window.borrow_mut().reset();
        true
    }

    /// Anchor the 8-sample [`RateWindow`] at a known starting cursor (important
    /// for checkpoint-resumed rebuilds starting at `cursor_granule > 0`).
    pub(crate) fn anchor_rate_start(&self, start_units: u64) {
        let start_bytes = start_units.saturating_mul(self.unit_bytes.get());
        *self.rate_window.borrow_mut() = RateWindow::with_start(start_bytes, self.elapsed_ms());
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
        if self.tokens.request_pause() {
            self.rate_window.borrow_mut().pause();
            true
        } else {
            false
        }
    }

    pub(crate) fn request_resume(&self) -> bool {
        if !self.running.get() || !self.cancellable.get() {
            return false;
        }
        if self.tokens.request_resume() {
            let cursor_bytes = self
                .snapshot
                .borrow()
                .as_ref()
                .map(|s| s.progress().cursor.saturating_mul(self.unit_bytes.get()))
                .unwrap_or(0);
            self.rate_window
                .borrow_mut()
                .resume(cursor_bytes, self.elapsed_ms());
            true
        } else {
            false
        }
    }

    pub(crate) fn wake_for_shutdown(&self) {
        self.tokens.wake();
    }

    pub(crate) async fn wait_if_paused(&self, shutdown: &Cell<bool>) {
        self.tokens.wait_if_paused(shutdown).await;
    }

    /// Publish an updated in-flight [`LiveJobSnapshot`] and feed the sliding
    /// rate window.
    pub(crate) fn publish_snapshot(&self, snap: LiveJobSnapshot) {
        let cursor_bytes = snap.progress().cursor.saturating_mul(self.unit_bytes.get());
        let elapsed = self.elapsed_ms();
        *self.snapshot.borrow_mut() = Some(snap);
        self.rate_window.borrow_mut().observe_with_pause(
            cursor_bytes,
            elapsed,
            self.tokens.is_paused(),
        );
    }

    /// Periodic tick hook: advances the 8-sample [`RateWindow`] even when a
    /// step batch hasn't finished yet, preserving accurate pause/resume math.
    pub(crate) fn tick_rate(&self) {
        if !self.running.get() {
            return;
        }
        let Some(cursor) = self.snapshot.borrow().as_ref().map(|s| s.progress().cursor) else {
            return;
        };
        let cursor_bytes = cursor.saturating_mul(self.unit_bytes.get());
        self.rate_window.borrow_mut().observe_with_pause(
            cursor_bytes,
            self.elapsed_ms(),
            self.tokens.is_paused(),
        );
    }

    /// Complete the run: record `outcome` into `last` FIRST, then clear the
    /// snapshot, reset control tokens, and clear the running flag.
    pub(crate) fn finish(&self, outcome: Option<O>) {
        *self.last.borrow_mut() = outcome;
        *self.snapshot.borrow_mut() = None;
        self.rate_window.borrow_mut().reset();
        self.tokens.reset();
        self.running.set(false);
    }

    /// Build the wire [`OpProgress`] for `StatusInfo` / `MetricsTick`, or
    /// `None` when idle.
    pub(crate) fn op_progress(&self) -> Option<OpProgress> {
        let snapshot = self.snapshot.borrow().clone()?;
        let p = snapshot.progress();
        let remaining_bytes = p
            .total
            .saturating_sub(p.cursor)
            .saturating_mul(self.unit_bytes.get());
        let rate = self.rate_window.borrow().compute(remaining_bytes);
        Some(OpProgress {
            snapshot,
            elapsed_ms: self.elapsed_ms(),
            rate,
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
