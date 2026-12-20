//! Async exclusive locks over granule-index ranges (stripe locks).
//!
//! Writes to *different* data disks at the *same* offset contend on the same
//! parity bytes, so the array core serializes conflicting operations by
//! locking the granule-index range they touch. Locks are exclusive and
//! acquired all-or-nothing: an operation locks exactly one contiguous range
//! once, so hold-and-wait across acquisitions — and therefore deadlock —
//! cannot occur.
//!
//! Single-threaded cooperative model: interior `RefCell` state, `&self`
//! methods, no borrows held across suspension points. Releases wake all
//! waiters, which re-race for their ranges (acceptable herd at array
//! concurrency levels; FIFO fairness can come later if starvation shows up).

use std::collections::BTreeMap;
use std::future::Future;
use std::ops::Range;
use std::pin::Pin;
use std::task::{Context, Poll};

use super::waiters::WaitCell;

pub struct RangeLockTable {
    inner: WaitCell<LockedRanges>,
}

struct LockedRanges {
    /// Locked ranges keyed by start; invariant: non-overlapping.
    locked: BTreeMap<u64, u64>, // start -> end (exclusive)
}

impl LockedRanges {
    /// Whether `range` overlaps any locked range. Because locked ranges are
    /// non-overlapping, only the one with the greatest start below
    /// `range.end` can overlap.
    fn is_free(&self, range: &Range<u64>) -> bool {
        match self.locked.range(..range.end).next_back() {
            Some((_, &end)) => end <= range.start,
            None => true,
        }
    }
}

impl RangeLockTable {
    pub fn new() -> Self {
        Self {
            inner: WaitCell::new(LockedRanges {
                locked: BTreeMap::new(),
            }),
        }
    }

    /// Acquire an exclusive lock over the granule-index range.
    ///
    /// Empty ranges are rejected (a caller bug). The future is cancel-safe:
    /// dropping it before acquisition deregisters the waiter.
    pub fn lock(&self, range: Range<u64>) -> LockFuture<'_> {
        assert!(range.start < range.end, "empty lock range");
        LockFuture {
            table: self,
            range,
            waiter_id: None,
        }
    }

    /// Number of currently locked ranges (test/introspection).
    #[cfg(test)]
    pub fn locked_ranges(&self) -> usize {
        self.inner.with_state(|s| s.locked.len())
    }
}

impl Default for RangeLockTable {
    fn default() -> Self {
        Self::new()
    }
}

pub struct LockFuture<'a> {
    table: &'a RangeLockTable,
    range: Range<u64>,
    waiter_id: Option<u64>,
}

impl<'a> Future for LockFuture<'a> {
    type Output = RangeGuard<'a>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        this.table
            .inner
            .poll_acquire(&mut this.waiter_id, cx, |state| {
                if state.is_free(&this.range) {
                    state.locked.insert(this.range.start, this.range.end);
                    Some(RangeGuard {
                        table: this.table,
                        range: this.range.clone(),
                    })
                } else {
                    None
                }
            })
    }
}

impl Drop for LockFuture<'_> {
    fn drop(&mut self) {
        // Cancel-safety: deregister if we parked but never acquired.
        self.table.inner.unpark(&mut self.waiter_id);
    }
}

/// Exclusive hold over a granule-index range; releases and wakes waiters on
/// drop.
pub struct RangeGuard<'a> {
    table: &'a RangeLockTable,
    range: Range<u64>,
}

impl Drop for RangeGuard<'_> {
    fn drop(&mut self) {
        let range = &self.range;
        self.table.inner.mutate_and_wake_all(|state| {
            let removed = state.locked.remove(&range.start);
            debug_assert_eq!(removed, Some(range.end));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::sync::Arc;
    use std::task::{Wake, Waker};

    fn poll_once<'a>(fut: &mut Pin<Box<LockFuture<'a>>>) -> Poll<RangeGuard<'a>> {
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        fut.as_mut().poll(&mut cx)
    }

    #[test]
    fn disjoint_ranges_both_acquire() {
        let table = RangeLockTable::new();
        let mut a = Box::pin(table.lock(0..2));
        let mut b = Box::pin(table.lock(2..4));
        let ga = match poll_once(&mut a) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("disjoint lock must acquire"),
        };
        let gb = match poll_once(&mut b) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("disjoint lock must acquire"),
        };
        assert_eq!(table.locked_ranges(), 2);
        drop(ga);
        drop(gb);
        assert_eq!(table.locked_ranges(), 0);
    }

    #[test]
    fn overlapping_range_waits_until_release() {
        let table = RangeLockTable::new();
        let mut a = Box::pin(table.lock(0..4));
        let ga = match poll_once(&mut a) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("first lock must acquire"),
        };

        let mut b = Box::pin(table.lock(2..6));
        assert!(poll_once(&mut b).is_pending());

        drop(ga);
        assert!(poll_once(&mut b).is_ready());
    }

    #[test]
    fn overlap_detection_covers_containment_and_edges() {
        let table = RangeLockTable::new();
        let mut a = Box::pin(table.lock(10..20));
        let _ga = match poll_once(&mut a) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!(),
        };

        // Contained, containing, left-edge, right-edge overlaps all wait.
        for r in [12..15, 5..25, 5..11, 19..30] {
            let mut f = Box::pin(table.lock(r));
            assert!(poll_once(&mut f).is_pending());
        }
        // Adjacent (touching) ranges do not conflict.
        for r in [0..10, 20..30] {
            let mut f = Box::pin(table.lock(r));
            assert!(poll_once(&mut f).is_ready());
        }
    }

    #[test]
    fn cancelled_waiter_is_deregistered() {
        let table = RangeLockTable::new();
        let mut a = Box::pin(table.lock(0..4));
        let ga = match poll_once(&mut a) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!(),
        };

        let mut b = Box::pin(table.lock(0..4));
        assert!(poll_once(&mut b).is_pending());
        assert_eq!(table.inner.waiter_count(), 1);
        drop(b);
        assert_eq!(table.inner.waiter_count(), 0);

        drop(ga);
        assert_eq!(table.locked_ranges(), 0);
    }

    #[test]
    #[should_panic(expected = "empty lock range")]
    fn empty_range_rejected() {
        let table = RangeLockTable::new();
        // `lock` panics on the empty range before any future exists.
        drop(table.lock(3..3));
    }

    #[test]
    fn reentrant_waker_polls_and_drops_without_refcell_panic() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct SlotWaker(usize);
        impl Wake for SlotWaker {
            fn wake(self: Arc<Self>) {
                CALLBACKS.with(|cbs| {
                    let cb = cbs.borrow_mut()[self.0].take();
                    if let Some(f) = cb {
                        f();
                    }
                });
            }
        }
        struct CountingWaker(Arc<AtomicUsize>);
        impl Wake for CountingWaker {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        type WakeCb = Box<dyn FnOnce()>;
        thread_local! {
            static CALLBACKS: RefCell<Vec<Option<WakeCb>>> = const { RefCell::new(Vec::new()) };
            static HELD_D: RefCell<Option<RangeGuard<'static>>> = const { RefCell::new(None) };
        }

        let table: &'static RangeLockTable = Box::leak(Box::new(RangeLockTable::new()));
        let mut a = Box::pin(table.lock(0..4));
        let ga = match poll_once(&mut a) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("initial lock must acquire"),
        };

        let mut b = Box::pin(table.lock(0..4));
        let mut c = Box::pin(table.lock(0..4));
        let mut d = Box::pin(table.lock(0..4));

        let wb = Waker::from(Arc::new(SlotWaker(0)));
        let wc = Waker::from(Arc::new(SlotWaker(1)));
        let wd = Waker::from(Arc::new(SlotWaker(2)));
        assert!(b.as_mut().poll(&mut Context::from_waker(&wb)).is_pending());
        assert!(c.as_mut().poll(&mut Context::from_waker(&wc)).is_pending());
        assert!(d.as_mut().poll(&mut Context::from_waker(&wd)).is_pending());
        assert_eq!(table.inner.waiter_count(), 3);

        let nested_wakes = Arc::new(AtomicUsize::new(0));
        let nested_wakes_cb = Arc::clone(&nested_wakes);
        let cb_b: Box<dyn FnOnce()> = Box::new(move || {
            let gb = match b.as_mut().poll(&mut Context::from_waker(&wb)) {
                Poll::Ready(g) => g,
                Poll::Pending => panic!("b must acquire inside inline wake"),
            };
            // Park waiter e while gb is held, then drop gb to trigger a nested wake.
            let mut e = Box::pin(table.lock(0..4));
            let we = Waker::from(Arc::new(CountingWaker(Arc::clone(&nested_wakes_cb))));
            assert!(e.as_mut().poll(&mut Context::from_waker(&we)).is_pending());
            drop(gb);
            assert_eq!(nested_wakes_cb.load(Ordering::SeqCst), 1);
        });
        let cb_c: Box<dyn FnOnce()> = Box::new(move || {
            // Re-entrant unpark/cancel of parked future inside wake().
            drop(c);
        });
        let cb_d: Box<dyn FnOnce()> = Box::new(move || {
            let gd = match d.as_mut().poll(&mut Context::from_waker(&wd)) {
                Poll::Ready(g) => g,
                Poll::Pending => panic!("d must acquire inside inline wake"),
            };
            HELD_D.with(|slot| *slot.borrow_mut() = Some(gd));
        });

        CALLBACKS.with(|cbs| {
            *cbs.borrow_mut() = vec![Some(cb_b), Some(cb_c), Some(cb_d)];
        });

        drop(ga);
        assert_eq!(nested_wakes.load(Ordering::SeqCst), 1);
        assert_eq!(table.locked_ranges(), 1);
        assert_eq!(table.inner.waiter_count(), 0);

        HELD_D.with(|slot| drop(slot.borrow_mut().take()));
        assert_eq!(table.locked_ranges(), 0);
        assert_eq!(table.inner.waiter_count(), 0);
    }
}
