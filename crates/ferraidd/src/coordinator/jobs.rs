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

use std::cell::Cell;
use std::cell::RefCell;

use ferraid_common::array::{ArrayError, ScrubReport};
use ferraid_common::rpc::ScrubSummary;

use super::Core;

/// Bookkeeping for one class of background work: an at-most-one-running flag,
/// its in-flight progress `(cursor, total)` for `Status`, and the last
/// completed outcome.
///
/// The two orderings every user must respect are baked into the methods (see
/// the module docs): [`publish`](Self::publish) the "started" progress before
/// replying acceptance, and let [`finish`](Self::finish) record the outcome
/// before it clears progress. All fields are single-threaded `Cell`/`RefCell`;
/// no method awaits, so callers hold no borrow across a suspension point.
pub(crate) struct BackgroundJob<O> {
    running: Cell<bool>,
    progress: Cell<Option<(u64, u64)>>,
    last: RefCell<Option<O>>,
}

impl<O> BackgroundJob<O> {
    pub(crate) fn new() -> Self {
        Self {
            running: Cell::new(false),
            progress: Cell::new(None),
            last: RefCell::new(None),
        }
    }

    /// Claim the single running slot: `false` if a run is already in flight
    /// (caller should reject), else marks it running and returns `true`.
    pub(crate) fn try_begin(&self) -> bool {
        if self.running.get() {
            return false;
        }
        self.running.set(true);
        true
    }

    /// Roll back a [`try_begin`](Self::try_begin) that must not proceed because
    /// a later pre-flight check rejected the job. Clears the running flag ONLY,
    /// leaving progress and the last outcome untouched (so a stale `last`
    /// survives a rejection, unlike [`finish`](Self::finish)).
    pub(crate) fn abort(&self) {
        self.running.set(false);
    }

    /// Publish in-flight progress `(cursor, total)`. Used both for the
    /// pre-acceptance `publish(0, total)` placeholder and per-step updates.
    pub(crate) fn publish(&self, cursor: u64, total: u64) {
        self.progress.set(Some((cursor, total)));
    }

    /// Complete the run: record `outcome` into `last` FIRST, then clear
    /// progress, then clear the running flag — the ordering that makes
    /// "progress gone" imply "outcome visible". `finish(None)` overwrites any
    /// stale outcome with `None`.
    pub(crate) fn finish(&self, outcome: Option<O>) {
        *self.last.borrow_mut() = outcome;
        self.progress.set(None);
        self.running.set(false);
    }

    /// Current in-flight progress `(cursor, total)`, or `None` when idle.
    pub(crate) fn progress(&self) -> Option<(u64, u64)> {
        self.progress.get()
    }
}

impl<O: Clone> BackgroundJob<O> {
    /// The last completed outcome, or `None` if none has completed (or the last
    /// run failed).
    pub(crate) fn last(&self) -> Option<O> {
        self.last.borrow().clone()
    }
}

/// Background scrub driver: step until the scrub reports done, publishing the
/// latest progress to `job` after each step; returns the final report.
pub(crate) async fn run_scrub(
    core: &Core,
    job: &BackgroundJob<ScrubSummary>,
) -> Result<ScrubReport, ArrayError> {
    loop {
        let r = core.scrub_step(32).await?;
        job.publish(r.cursor_granule, r.total_granules);
        if r.done {
            return Ok(r);
        }
    }
}

/// Project a core `ScrubReport` onto the wire `ScrubSummary`. The caller
/// stamps `duration_ms` (wall clock stays with whoever owns the run).
pub(crate) fn scrub_summary(r: &ScrubReport) -> ScrubSummary {
    ScrubSummary {
        total_granules: r.total_granules,
        clean: r.clean,
        repaired_parity: r.repaired_parity,
        duration_ms: 0,
    }
}
