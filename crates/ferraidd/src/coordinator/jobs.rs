//! One reusable bookkeeping cell for a class of background work, plus the
//! scrub-job plumbing built on it.
//!
//! Several coordinator concerns share the exact same shape — "at most one of
//! these runs at a time; here is its in-flight progress for `Status`; here is
//! the outcome of the last completed run". [`BackgroundJob`] captures that
//! shape once and, crucially, encodes the two correctness-sensitive orderings
//! the scrub path documented inline:
//!
//! 1. **Acceptance before reply.** A caller publishes "started" progress
//!    ([`publish`](BackgroundJob::publish)) BEFORE it sends the acceptance
//!    reply, so a `Status` poll that races the acceptance never sees an
//!    accepted job as absent.
//! 2. **Outcome before progress clears.** [`finish`](BackgroundJob::finish)
//!    records the outcome into `last` FIRST, then clears progress, then clears
//!    the running flag — so "progress gone" always implies "outcome visible".
//!    `finish(None)` deliberately overwrites any stale outcome with `None` (a
//!    failed scrub must not leave the previous success visible as its result).
//!
//! Progress is the core's own typed [`Progress`] value (kind + unit + cursor)
//! published verbatim from each step's report — the daemon never re-derives
//! or re-tuples it. The cell (rather than reading the core getters directly
//! in `Status`) exists for one reason: the final `*_step` clears the core's
//! RAM state BEFORE the driver records the outcome, and this cell's `finish`
//! ordering is what keeps that window invisible to pollers.

use std::cell::Cell;
use std::cell::RefCell;
use std::time::Instant;

use ferraid_common::array::{ArrayError, Progress, ScrubReport};

use super::Core;

/// Bookkeeping for one class of background work: an at-most-one-running flag,
/// its in-flight typed [`Progress`] for `Status`, and the last completed
/// outcome.
///
/// The two orderings every user must respect are baked into the methods (see
/// the module docs): [`publish`](Self::publish) the "started" progress before
/// replying acceptance, and let [`finish`](Self::finish) record the outcome
/// before it clears progress. All fields are single-threaded `Cell`/`RefCell`;
/// no method awaits, so callers hold no borrow across a suspension point.
pub(crate) struct BackgroundJob<O> {
    running: Cell<bool>,
    progress: Cell<Option<Progress>>,
    /// Live in-flight counters (scrub `repaired_parity`, rebuild `read_errors`),
    /// surfaced in `Status` while the job runs.
    repaired_parity: Cell<Option<u64>>,
    read_errors: Cell<Option<u64>>,
    last: RefCell<Option<O>>,
    /// When the current run was claimed/born — the tracker owns the
    /// orchestration wall clock, so `Status` reports each op's elapsed time
    /// and drivers stamp `duration_ms` from the same instant.
    started: Cell<Option<Instant>>,
}

impl<O> BackgroundJob<O> {
    pub(crate) fn new() -> Self {
        Self {
            running: Cell::new(false),
            progress: Cell::new(None),
            repaired_parity: Cell::new(None),
            read_errors: Cell::new(None),
            last: RefCell::new(None),
            started: Cell::new(None),
        }
    }

    /// A job born already running, for work that starts with the daemon
    /// rather than on demand (the boot recovery driver). `running()` is true
    /// from construction until the driver's `finish`, giving the recovery
    /// gate exactly the lifetime the old standalone `recovering` flag had;
    /// `initial` is the pre-first-step progress placeholder so a racing
    /// `Status` never sees a running job as absent.
    pub(crate) fn new_running(initial: Progress) -> Self {
        Self {
            running: Cell::new(true),
            progress: Cell::new(Some(initial)),
            repaired_parity: Cell::new(None),
            read_errors: Cell::new(None),
            last: RefCell::new(None),
            started: Cell::new(Some(Instant::now())),
        }
    }

    /// Claim the single running slot: `false` if a run is already in flight
    /// (caller should reject), else marks it running and returns `true`.
    pub(crate) fn try_begin(&self) -> bool {
        if self.running.get() {
            return false;
        }
        self.running.set(true);
        self.started.set(Some(Instant::now()));
        true
    }

    /// Roll back a [`try_begin`](Self::try_begin) that must not proceed because
    /// a later pre-flight check rejected the job. Clears the running flag ONLY,
    /// leaving progress and the last outcome untouched (so a stale `last`
    /// survives a rejection, unlike [`finish`](Self::finish)).
    pub(crate) fn abort(&self) {
        self.running.set(false);
    }

    /// Whether a run is in flight (claimed/born-running and not yet
    /// finished/aborted).
    pub(crate) fn running(&self) -> bool {
        self.running.get()
    }

    /// Publish in-flight progress — each step's `report.progress`, verbatim.
    /// Used both for the pre-acceptance placeholder and per-step updates.
    pub(crate) fn publish(&self, progress: Progress) {
        self.progress.set(Some(progress));
    }

    /// Publish in-flight progress along with live scrub/rebuild counters.
    pub(crate) fn publish_counters(
        &self,
        progress: Progress,
        repaired_parity: Option<u64>,
        read_errors: Option<u64>,
    ) {
        self.progress.set(Some(progress));
        self.repaired_parity.set(repaired_parity);
        self.read_errors.set(read_errors);
    }

    /// Complete the run: record `outcome` into `last` FIRST, then clear
    /// progress, then clear the running flag — the ordering that makes
    /// "progress gone" imply "outcome visible". `finish(None)` overwrites any
    /// stale outcome with `None`.
    pub(crate) fn finish(&self, outcome: Option<O>) {
        *self.last.borrow_mut() = outcome;
        self.progress.set(None);
        self.repaired_parity.set(None);
        self.read_errors.set(None);
        self.running.set(false);
    }

    /// Current in-flight typed progress, or `None` when idle.
    pub(crate) fn progress(&self) -> Option<Progress> {
        self.progress.get()
    }

    /// Current in-flight live counters `(repaired_parity, read_errors)`.
    pub(crate) fn live_counters(&self) -> (Option<u64>, Option<u64>) {
        (self.repaired_parity.get(), self.read_errors.get())
    }

    /// Milliseconds since the current run was claimed (for `Status`'s
    /// per-op elapsed time and for stamping a summary's `duration_ms`).
    pub(crate) fn elapsed_ms(&self) -> u64 {
        self.started
            .get()
            .map(|t| t.elapsed().as_millis() as u64)
            .unwrap_or(0)
    }
}

impl<O: Clone> BackgroundJob<O> {
    /// The last completed outcome, or `None` if none has completed (or the last
    /// run failed).
    pub(crate) fn last(&self) -> Option<O> {
        self.last.borrow().clone()
    }
}

/// Outcome of driving a scrub: completed, interrupted by shutdown, or errored.
pub(crate) enum ScrubRunOutcome {
    Done(ScrubReport),
    Interrupted(Option<ScrubReport>),
    Failed(Option<ScrubReport>, ArrayError),
}

/// Background scrub driver: step until the scrub reports done (or `shutdown`
/// is observed between steps), publishing the latest progress and live repair
/// count to `job` after each step.
pub(crate) async fn run_scrub<O>(
    core: &Core,
    job: &BackgroundJob<O>,
    shutdown: &Cell<bool>,
) -> ScrubRunOutcome {
    let mut last: Option<ScrubReport> = None;
    loop {
        if shutdown.get() {
            return ScrubRunOutcome::Interrupted(last);
        }
        match core.scrub_step(32).await {
            Ok(r) => {
                job.publish_counters(r.progress, Some(r.repaired_parity), None);
                let done = r.progress.done;
                last = Some(r);
                if done {
                    return ScrubRunOutcome::Done(last.expect("just set"));
                }
            }
            Err(e) => return ScrubRunOutcome::Failed(last, e),
        }
    }
}
