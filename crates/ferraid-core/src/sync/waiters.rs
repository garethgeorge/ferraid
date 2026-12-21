//! Shared waiter-parking machinery for this crate's cooperative async
//! synchronization primitives ([`crate::sync::async_mutex`], [`crate::sync::range_lock`]).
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
//! requirement** for a multi-successor primitive like [`crate::sync::range_lock`]:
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

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::task::{Context, Poll, Waker};

/// Drained waiter wakers returned by [`WaiterSet::drain_wakers`].
///
/// Must be woken via [`Self::wake_all`] strictly *after* releasing the
/// `RefCell` borrow that owned the [`WaiterSet`], preventing re-entrant
/// `BorrowMutError` panics when a waker polls or drops a future inline.
#[must_use = "call wake_all() after releasing the RefCell borrow"]
pub(crate) struct WakeBatch {
    waiters: BTreeMap<u64, Waker>,
}

impl WakeBatch {
    /// Wake every drained waiter in ascending waiter-id order.
    pub(crate) fn wake_all(mut self) {
        while let Some((_, waker)) = self.waiters.pop_first() {
            waker.wake();
        }
    }
}

/// A registry of parked task wakers keyed by a stable per-waiter id.
///
/// A waiting future owns an `Option<u64>` slot (initially `None`) that this set
/// fills with the future's id on first [`park`](Self::park) and clears on
/// [`unpark`](Self::unpark). That id is what makes cancellation safe: a dropped
/// future calls `unpark` with its slot and removes exactly its own entry.
#[derive(Default)]
pub(crate) struct WaiterSet {
    waiters: BTreeMap<u64, Waker>,
    next_id: u64,
}

impl WaiterSet {
    /// Register (or refresh) the current task's waker while it waits. On the
    /// first park for a given future `slot` is `None` and a fresh id is
    /// allocated into it; later polls re-store the waker under the same id.
    /// Call every time the future returns `Pending`.
    pub(crate) fn park(&mut self, slot: &mut Option<u64>, waker: &Waker) {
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
    pub(crate) fn unpark(&mut self, slot: &mut Option<u64>) {
        if let Some(id) = slot.take() {
            self.waiters.remove(&id);
        }
    }

    /// Drain all parked wakers in O(1) without calling `wake()` under borrow.
    /// Keeps `next_id` monotonic so future cancellations stay unambiguous.
    pub(crate) fn drain_wakers(&mut self) -> WakeBatch {
        WakeBatch {
            waiters: std::mem::take(&mut self.waiters),
        }
    }

    /// Number of currently parked waiters (introspection / tests).
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.waiters.len()
    }
}

struct WaitInner<S> {
    state: S,
    waiters: WaiterSet,
}

/// Cooperative single-threaded state + waiter queue that makes holding a
/// `RefCell` borrow across `Waker::wake()` unrepresentable.
pub(crate) struct WaitCell<S> {
    inner: RefCell<WaitInner<S>>,
}

impl<S> WaitCell<S> {
    pub(crate) fn new(state: S) -> Self {
        Self {
            inner: RefCell::new(WaitInner {
                state,
                waiters: WaiterSet::default(),
            }),
        }
    }

    /// Attempt to acquire via `try_acquire`; on `Some(out)` deregisters
    /// `waiter_id` and returns `Ready`, otherwise parks `cx.waker()` and
    /// returns `Pending`.
    pub(crate) fn poll_acquire<T>(
        &self,
        waiter_id: &mut Option<u64>,
        cx: &mut Context<'_>,
        try_acquire: impl FnOnce(&mut S) -> Option<T>,
    ) -> Poll<T> {
        let mut inner = self.inner.borrow_mut();
        if let Some(out) = try_acquire(&mut inner.state) {
            inner.waiters.unpark(waiter_id);
            Poll::Ready(out)
        } else {
            inner.waiters.park(waiter_id, cx.waker());
            Poll::Pending
        }
    }

    /// Deregister a parked waiter on drop/cancellation.
    pub(crate) fn unpark(&self, waiter_id: &mut Option<u64>) {
        if waiter_id.is_some() {
            self.inner.borrow_mut().waiters.unpark(waiter_id);
        }
    }

    /// Mutate `state`, drain parked wakers, drop the `RefCell` borrow, and only
    /// then invoke `wake()` on every drained waker.
    pub(crate) fn mutate_and_wake_all<R>(&self, mutate: impl FnOnce(&mut S) -> R) -> R {
        let (res, batch) = {
            let mut inner = self.inner.borrow_mut();
            let res = mutate(&mut inner.state);
            let batch = inner.waiters.drain_wakers();
            (res, batch)
        };
        batch.wake_all();
        res
    }

    #[cfg(test)]
    pub(crate) fn with_state<R>(&self, f: impl FnOnce(&S) -> R) -> R {
        f(&self.inner.borrow().state)
    }

    #[cfg(test)]
    pub(crate) fn waiter_count(&self) -> usize {
        self.inner.borrow().waiters.len()
    }
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use std::cell::RefCell;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Wake, Waker};

    /// One-shot callback executed synchronously when its [`Waker`] fires
    /// (used to verify no `RefCell` borrow is held across `wake()`).
    pub(crate) type WakeCb = Box<dyn FnOnce()>;

    thread_local! {
        static CALLBACKS: RefCell<Vec<Option<WakeCb>>> = const { RefCell::new(Vec::new()) };
    }

    struct SlotWaker(usize);
    impl Wake for SlotWaker {
        fn wake(self: Arc<Self>) {
            let cb = CALLBACKS.with(|cbs| cbs.borrow_mut().get_mut(self.0).and_then(Option::take));
            if let Some(f) = cb {
                f();
            }
        }
    }

    struct CountingWaker(Arc<AtomicUsize>);
    impl Wake for CountingWaker {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    pub(crate) fn counting_waker(counter: Arc<AtomicUsize>) -> Waker {
        Waker::from(Arc::new(CountingWaker(counter)))
    }

    pub(crate) fn slot_waker(slot: usize) -> Waker {
        Waker::from(Arc::new(SlotWaker(slot)))
    }

    pub(crate) fn set_slot_callbacks(cbs: Vec<Option<WakeCb>>) {
        CALLBACKS.with(|cell| *cell.borrow_mut() = cbs);
    }
}
