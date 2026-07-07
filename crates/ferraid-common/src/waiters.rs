//! Shared waiter-parking machinery for this crate's cooperative async
//! synchronization primitives ([`crate::async_mutex`], [`crate::range_lock`]).
//!
//! Every such primitive needs the same bookkeeping: park a task's waker while
//! it waits, hand each parked future a stable id so a *cancelled* (dropped)
//! future can deregister itself, and — on release — wake and drain all waiters
//! so they re-race for the resource. Only the exclusion rule (a bool for a
//! mutex, an overlap check for range locks) differs between primitives; this
//! registry is the part they share.
//!
//! Single-threaded cooperative model: a `WaiterSet` lives inside the
//! primitive's own `RefCell`; its methods take `&mut self` under that borrow
//! and never suspend. It is, in effect, the notify/wait-queue substrate of a
//! condition variable: callers park and, on wake, re-check their own predicate
//! and re-park if it still fails (spurious wakeups are expected).
//!
//! ## Why release wakes *all* waiters
//!
//! Waking every waiter (and letting the losers re-park) is a **liveness
//! requirement** for a multi-successor primitive like [`crate::range_lock`]:
//! releasing one range can make several *disjoint* waiters eligible at once,
//! and which ones depends on each waiter's range — information this set does
//! not track — so waking only one could leave a genuinely-free waiter asleep
//! forever.
//!
//! A single-successor primitive (a mutex) could instead wake exactly one and
//! skip the herd, but a naive `wake_one` is unsafe: a waiter woken and then
//! dropped *before* it acquires would swallow the wakeup and never pass it on,
//! deadlocking the rest. Doing that correctly needs permit hand-off (à la
//! `tokio::sync::Semaphore`). Our mutex contention is low (one low-traffic
//! intent log per parity disk), so we keep the trivially-correct wake-all
//! everywhere and leave hand-off for the day a hot mutex justifies it.

use std::collections::BTreeMap;
use std::task::Waker;

/// A registry of parked task wakers keyed by a stable per-waiter id.
///
/// A waiting future owns an `Option<u64>` slot (initially `None`) that this set
/// fills with the future's id on first [`park`](Self::park) and clears on
/// [`unpark`](Self::unpark). That id is what makes cancellation safe: a dropped
/// future calls `unpark` with its slot and removes exactly its own entry.
#[derive(Default)]
pub struct WaiterSet {
    waiters: BTreeMap<u64, Waker>,
    next_id: u64,
}

impl WaiterSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register (or refresh) the current task's waker while it waits. On the
    /// first park for a given future `slot` is `None` and a fresh id is
    /// allocated into it; later polls re-store the waker under the same id.
    /// Call every time the future returns `Pending`.
    pub fn park(&mut self, slot: &mut Option<u64>, waker: &Waker) {
        let id = *slot.get_or_insert_with(|| {
            let id = self.next_id;
            self.next_id += 1;
            id
        });
        self.waiters.insert(id, waker.clone());
    }

    /// Deregister this future's waiter, if any — called both when it acquires
    /// the resource and when it is dropped while still parked (cancel-safety).
    /// Idempotent: clears `slot` and removes its entry.
    pub fn unpark(&mut self, slot: &mut Option<u64>) {
        if let Some(id) = slot.take() {
            self.waiters.remove(&id);
        }
    }

    /// Wake and drain every parked waiter; they re-race for the resource.
    pub fn wake_all(&mut self) {
        while let Some((_, waker)) = self.waiters.pop_first() {
            waker.wake();
        }
    }

    /// Number of currently parked waiters (introspection / tests).
    pub fn len(&self) -> usize {
        self.waiters.len()
    }

    pub fn is_empty(&self) -> bool {
        self.waiters.is_empty()
    }
}
