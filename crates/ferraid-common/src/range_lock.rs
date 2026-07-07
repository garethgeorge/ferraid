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

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::future::Future;
use std::ops::Range;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

pub struct RangeLockTable {
    inner: RefCell<Inner>,
}

struct Inner {
    /// Locked ranges keyed by start; invariant: non-overlapping.
    locked: BTreeMap<u64, u64>, // start -> end (exclusive)
    /// Parked waiters, woken (and drained) on every release.
    waiters: BTreeMap<u64, Waker>,
    next_waiter_id: u64,
}

impl Inner {
    /// Whether `range` overlaps any locked range. Because locked ranges are
    /// non-overlapping, only the one with the greatest start below
    /// `range.end` can overlap.
    fn is_free(&self, range: &Range<u64>) -> bool {
        match self.locked.range(..range.end).next_back() {
            Some((_, &end)) => end <= range.start,
            None => true,
        }
    }

    fn wake_all(&mut self) {
        while let Some((_, waker)) = self.waiters.pop_first() {
            waker.wake();
        }
    }
}

impl RangeLockTable {
    pub fn new() -> Self {
        Self {
            inner: RefCell::new(Inner {
                locked: BTreeMap::new(),
                waiters: BTreeMap::new(),
                next_waiter_id: 0,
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
    pub fn locked_ranges(&self) -> usize {
        self.inner.borrow().locked.len()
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
        let mut inner = this.table.inner.borrow_mut();

        if inner.is_free(&this.range) {
            if let Some(id) = this.waiter_id.take() {
                inner.waiters.remove(&id);
            }
            inner.locked.insert(this.range.start, this.range.end);
            Poll::Ready(RangeGuard {
                table: this.table,
                range: this.range.clone(),
            })
        } else {
            let id = *this.waiter_id.get_or_insert_with(|| {
                let id = inner.next_waiter_id;
                inner.next_waiter_id += 1;
                id
            });
            inner.waiters.insert(id, cx.waker().clone());
            Poll::Pending
        }
    }
}

impl Drop for LockFuture<'_> {
    fn drop(&mut self) {
        // Cancel-safety: deregister if we parked but never acquired.
        if let Some(id) = self.waiter_id.take() {
            self.table.inner.borrow_mut().waiters.remove(&id);
        }
    }
}

/// Exclusive hold over a granule-index range; releases and wakes waiters on
/// drop.
pub struct RangeGuard<'a> {
    table: &'a RangeLockTable,
    range: Range<u64>,
}

impl RangeGuard<'_> {
    pub fn range(&self) -> &Range<u64> {
        &self.range
    }
}

impl Drop for RangeGuard<'_> {
    fn drop(&mut self) {
        let mut inner = self.table.inner.borrow_mut();
        let removed = inner.locked.remove(&self.range.start);
        debug_assert_eq!(removed, Some(self.range.end));
        inner.wake_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::task::{RawWaker, RawWakerVTable};

    fn noop_waker() -> Waker {
        const VTABLE: RawWakerVTable = RawWakerVTable::new(|_| RAW, |_| {}, |_| {}, |_| {});
        const RAW: RawWaker = RawWaker::new(std::ptr::null(), &VTABLE);
        // Safety: all vtable fns are no-ops on a null pointer.
        unsafe { Waker::from_raw(RAW) }
    }

    fn poll_once<'a>(fut: &mut Pin<Box<LockFuture<'a>>>) -> Poll<RangeGuard<'a>> {
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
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
        assert_eq!(table.inner.borrow().waiters.len(), 1);
        drop(b);
        assert_eq!(table.inner.borrow().waiters.len(), 0);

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
}
