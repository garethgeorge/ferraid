//! Async exclusive locks over `io_align`-unit stripe-index ranges.
//!
//! Writes to *different* data disks at the *same* offset contend on the same
//! parity bytes, so the array core serializes conflicting operations by
//! locking the `io_align`-unit index range they touch. Locks are exclusive and
//! acquired all-or-nothing: an operation locks exactly one contiguous range
//! once, so hold-and-wait across acquisitions — and therefore deadlock —
//! cannot occur.
//!
//! Single-threaded cooperative model: interior `RefCell` state, `&self`
//! methods, no borrows held across suspension points or `Waker::wake()`.
//! Waiters are ordered in conflict-ordered range-FIFO: a request acquires
//! immediately iff its range overlaps neither any currently locked range nor
//! any earlier queued waiter. Disjoint requests proceed concurrently, while
//! overlapping narrow requests cannot barge ahead of waiting (or woken-but-
//! not-yet-polled) wide requests.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::future::Future;
use std::ops::Range;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

/// Strongly typed `io_align`-unit stripe-lock coordinate (distinct from raw
/// byte offsets, [`crate::layout::RegionIdx`], and sector indices).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LockUnit(pub u64);

#[inline]
fn ranges_overlap(a: &Range<LockUnit>, b: &Range<LockUnit>) -> bool {
    a.start < b.end && b.start < a.end
}

/// Inline waker slots stored on the stack inside [`RangeWakeBatch`] so
/// contended unlocks waking up to 4 waiters incur zero heap allocations and
/// zero post-wake `RefCell` re-borrows.
const INLINE_WAKERS: usize = 4;

/// Upper bound on retained scratch vector capacity inside [`RangeLockState`]
/// so a one-off huge waiter spike does not pin memory indefinitely.
const MAX_RETAINED_SCRATCH: usize = 256;

/// Eligible waiter wakers collected by [`RangeLockState::collect_eligible_wakers`].
///
/// Must be woken via [`Self::wake_all`] strictly *after* dropping the
/// `RefCell` borrow on `RangeLockTable::state`, preventing re-entrant
/// `BorrowMutError` panics when a waker polls or drops a future inline.
#[must_use = "call wake_all() after releasing the RefCell borrow"]
struct RangeWakeBatch {
    inline: [Option<Waker>; INLINE_WAKERS],
    inline_len: usize,
    overflow: Vec<Waker>,
}

impl RangeWakeBatch {
    fn empty() -> Self {
        Self {
            inline: [const { None }; INLINE_WAKERS],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    fn push(&mut self, waker: Waker, spill: &mut Vec<Waker>) {
        if self.inline_len < INLINE_WAKERS {
            self.inline[self.inline_len] = Some(waker);
            self.inline_len += 1;
        } else {
            if self.overflow.capacity() == 0 && spill.capacity() > 0 {
                self.overflow = std::mem::take(spill);
                self.overflow.clear();
            }
            self.overflow.push(waker);
        }
    }

    /// Wake every collected waiter in FIFO order strictly outside any
    /// `RefCell` borrow, returning any retained overflow buffer to `state`.
    fn wake_all(mut self, state: &RefCell<RangeLockState>) {
        for slot in &mut self.inline[..self.inline_len] {
            if let Some(waker) = slot.take() {
                waker.wake();
            }
        }
        for waker in self.overflow.drain(..) {
            waker.wake();
        }
        if self.overflow.capacity() > 0
            && self.overflow.capacity() <= MAX_RETAINED_SCRATCH
            && let Ok(mut st) = state.try_borrow_mut()
            && st.wake_overflow.capacity() < self.overflow.capacity()
        {
            st.wake_overflow = self.overflow;
        }
    }
}

pub struct RangeLockTable {
    state: RefCell<RangeLockState>,
}

struct Waiter {
    range: Range<LockUnit>,
    /// `Some(waker)` while sleeping; cleared to `None` once woken so the
    /// waiter retains its FIFO queue slot until `poll()` acquires or `Drop`
    /// cancels it (preventing later overlapping requests from barging).
    waker: Option<Waker>,
}

struct RangeLockState {
    /// Locked ranges keyed by start; invariant: non-overlapping.
    locked: BTreeMap<LockUnit, LockUnit>, // start -> end (exclusive)
    /// Queued waiters in arrival order (strictly monotonic `id`).
    waiters: BTreeMap<u64, Waiter>,
    next_id: u64,
    /// Reusable scratch buffer for `collect_eligible_wakers` (cleared before
    /// releasing the `RefCell` borrow so re-entrant unlocks never see stale
    /// entries and contended unlocks avoid per-unlock `Vec` allocations).
    earlier_ranges: Vec<Range<LockUnit>>,
    /// Reusable overflow buffer recycled by [`RangeWakeBatch::wake_all`] when
    /// more than [`INLINE_WAKERS`] waiters wake simultaneously.
    wake_overflow: Vec<Waker>,
}

impl RangeLockState {
    /// Whether `range` overlaps any locked range. Because locked ranges are
    /// non-overlapping, only the one with the greatest start below
    /// `range.end` can overlap.
    fn is_locked_free(locked: &BTreeMap<LockUnit, LockUnit>, range: &Range<LockUnit>) -> bool {
        match locked.range(..range.end).next_back() {
            Some((_, &end)) => end <= range.start,
            None => true,
        }
    }

    /// Collect wakers for every sleeping waiter that now overlaps neither
    /// `self.locked` nor any earlier queued waiter, clearing each woken
    /// waiter's `waker` while keeping its queue entry intact.
    ///
    /// Performs zero heap allocations on both uncontended unlocks and steady-
    /// state contended unlocks. Callers MUST drop the `RefCell` borrow BEFORE
    /// invoking [`RangeWakeBatch::wake_all`].
    fn collect_eligible_wakers(&mut self) -> RangeWakeBatch {
        if self.waiters.is_empty() {
            return RangeWakeBatch::empty();
        }
        let mut batch = RangeWakeBatch::empty();
        self.earlier_ranges.clear();
        for waiter in self.waiters.values_mut() {
            if waiter.waker.is_some()
                && Self::is_locked_free(&self.locked, &waiter.range)
                && !self
                    .earlier_ranges
                    .iter()
                    .any(|r| ranges_overlap(r, &waiter.range))
                && let Some(waker) = waiter.waker.take()
            {
                batch.push(waker, &mut self.wake_overflow);
            }
            self.earlier_ranges.push(waiter.range.clone());
        }
        self.earlier_ranges.clear();
        if self.earlier_ranges.capacity() > MAX_RETAINED_SCRATCH {
            self.earlier_ranges = Vec::new();
        }
        batch
    }
}

impl RangeLockTable {
    pub fn new() -> Self {
        Self {
            state: RefCell::new(RangeLockState {
                locked: BTreeMap::new(),
                waiters: BTreeMap::new(),
                next_id: 0,
                earlier_ranges: Vec::new(),
                wake_overflow: Vec::new(),
            }),
        }
    }

    /// Acquire an exclusive lock over the `io_align`-unit stripe-index range.
    ///
    /// Empty ranges are rejected (a caller bug). The future is cancel-safe:
    /// dropping it before acquisition deregisters the waiter and wakes any
    /// later waiters that become newly eligible.
    pub fn lock(&self, range: Range<LockUnit>) -> LockFuture<'_> {
        assert!(range.start < range.end, "empty lock range");
        LockFuture {
            table: self,
            range,
            waiter_id: None,
        }
    }

    /// Number of currently locked ranges (test/introspection).
    #[cfg(test)]
    pub(crate) fn locked_ranges(&self) -> usize {
        self.state.borrow().locked.len()
    }

    /// Number of currently queued waiters (test/introspection).
    #[cfg(test)]
    pub(crate) fn waiter_count(&self) -> usize {
        self.state.borrow().waiters.len()
    }
}

impl Default for RangeLockTable {
    fn default() -> Self {
        Self::new()
    }
}

pub struct LockFuture<'a> {
    table: &'a RangeLockTable,
    range: Range<LockUnit>,
    waiter_id: Option<u64>,
}

impl<'a> Future for LockFuture<'a> {
    type Output = RangeGuard<'a>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        let mut state = this.table.state.borrow_mut();
        let can_acquire = RangeLockState::is_locked_free(&state.locked, &this.range)
            && match this.waiter_id {
                Some(my_id) => !state
                    .waiters
                    .range(..my_id)
                    .any(|(_, w)| ranges_overlap(&w.range, &this.range)),
                None => !state
                    .waiters
                    .values()
                    .any(|w| ranges_overlap(&w.range, &this.range)),
            };
        if can_acquire {
            if let Some(id) = this.waiter_id.take() {
                let removed = state.waiters.remove(&id);
                debug_assert!(removed.is_some());
            }
            state.locked.insert(this.range.start, this.range.end);
            Poll::Ready(RangeGuard {
                table: this.table,
                range: this.range.clone(),
            })
        } else {
            match this.waiter_id {
                Some(id) => {
                    let waiter = state
                        .waiters
                        .get_mut(&id)
                        .expect("queued range lock waiter missing");
                    if waiter
                        .waker
                        .as_ref()
                        .is_none_or(|old| !old.will_wake(cx.waker()))
                    {
                        waiter.waker = Some(cx.waker().clone());
                    }
                }
                None => {
                    let id = state.next_id;
                    state.next_id = state
                        .next_id
                        .checked_add(1)
                        .expect("range lock waiter id overflow");
                    state.waiters.insert(
                        id,
                        Waiter {
                            range: this.range.clone(),
                            waker: Some(cx.waker().clone()),
                        },
                    );
                    this.waiter_id = Some(id);
                }
            }
            Poll::Pending
        }
    }
}

impl Drop for LockFuture<'_> {
    fn drop(&mut self) {
        // Cancel-safety: deregister if we queued but never acquired, then wake
        // any newly-eligible successors strictly after dropping the borrow.
        let Some(id) = self.waiter_id.take() else {
            return;
        };
        let batch = {
            let mut state = self.table.state.borrow_mut();
            if state.waiters.remove(&id).is_some() {
                state.collect_eligible_wakers()
            } else {
                RangeWakeBatch::empty()
            }
        };
        batch.wake_all(&self.table.state);
    }
}

/// Exclusive hold over an `io_align`-unit stripe-index range; releases and
/// wakes newly-eligible waiters on drop.
pub struct RangeGuard<'a> {
    table: &'a RangeLockTable,
    range: Range<LockUnit>,
}

impl Drop for RangeGuard<'_> {
    fn drop(&mut self) {
        let batch = {
            let mut state = self.table.state.borrow_mut();
            let removed = state.locked.remove(&self.range.start);
            debug_assert_eq!(removed, Some(self.range.end));
            state.collect_eligible_wakers()
        };
        batch.wake_all(&self.table.state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Waker;

    use super::super::waiters::test_helpers::{
        WakeCb, counting_waker, set_slot_callbacks, slot_waker,
    };

    fn poll_once<'a>(fut: &mut Pin<Box<LockFuture<'a>>>) -> Poll<RangeGuard<'a>> {
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        fut.as_mut().poll(&mut cx)
    }

    fn lr(start: u64, end: u64) -> Range<LockUnit> {
        LockUnit(start)..LockUnit(end)
    }

    #[test]
    fn disjoint_ranges_both_acquire() {
        let table = RangeLockTable::new();
        let mut a = Box::pin(table.lock(lr(0, 2)));
        let mut b = Box::pin(table.lock(lr(2, 4)));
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
        let mut a = Box::pin(table.lock(lr(0, 4)));
        let ga = match poll_once(&mut a) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("first lock must acquire"),
        };

        let mut b = Box::pin(table.lock(lr(2, 6)));
        assert!(poll_once(&mut b).is_pending());

        drop(ga);
        assert!(poll_once(&mut b).is_ready());
    }

    #[test]
    fn overlap_detection_covers_containment_and_edges() {
        let table = RangeLockTable::new();
        let mut a = Box::pin(table.lock(lr(10, 20)));
        let _ga = match poll_once(&mut a) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!(),
        };

        // Contained, containing, left-edge, right-edge overlaps all wait.
        for r in [lr(12, 15), lr(5, 25), lr(5, 11), lr(19, 30)] {
            let mut f = Box::pin(table.lock(r));
            assert!(poll_once(&mut f).is_pending());
        }
        // Adjacent (touching) ranges do not conflict.
        for r in [lr(0, 10), lr(20, 30)] {
            let mut f = Box::pin(table.lock(r));
            assert!(poll_once(&mut f).is_ready());
        }
    }

    #[test]
    fn cancelled_waiter_is_deregistered() {
        let table = RangeLockTable::new();
        let mut a = Box::pin(table.lock(lr(0, 4)));
        let ga = match poll_once(&mut a) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!(),
        };

        let mut b = Box::pin(table.lock(lr(0, 4)));
        assert!(poll_once(&mut b).is_pending());
        assert_eq!(table.waiter_count(), 1);
        drop(b);
        assert_eq!(table.waiter_count(), 0);

        drop(ga);
        assert_eq!(table.locked_ranges(), 0);
    }

    #[test]
    fn fifo_prevents_narrow_barging_past_wide_waiter_while_disjoint_proceeds() {
        let table = RangeLockTable::new();
        let mut a = Box::pin(table.lock(lr(0, 2)));
        let ga = match poll_once(&mut a) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("initial lock must acquire"),
        };

        // Wide waiter parks behind `ga`.
        let wide_wakes = Arc::new(AtomicUsize::new(0));
        let w_wide = counting_waker(Arc::clone(&wide_wakes));
        let mut wide = Box::pin(table.lock(lr(0, 8)));
        assert!(
            wide.as_mut()
                .poll(&mut Context::from_waker(&w_wide))
                .is_pending()
        );

        // Narrow op on `4..6` does NOT overlap `ga` (`0..2`), but DOES overlap
        // earlier waiter `wide` (`0..8`) -> MUST park (no barging!).
        let narrow_wakes = Arc::new(AtomicUsize::new(0));
        let w_narrow = counting_waker(Arc::clone(&narrow_wakes));
        let mut narrow = Box::pin(table.lock(lr(4, 6)));
        assert!(
            narrow
                .as_mut()
                .poll(&mut Context::from_waker(&w_narrow))
                .is_pending()
        );

        // Disjoint op on `8..10` overlaps neither `ga` nor any earlier waiter ->
        // acquires immediately.
        let mut disjoint = Box::pin(table.lock(lr(8, 10)));
        let g_disjoint = match poll_once(&mut disjoint) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("disjoint range must acquire concurrently"),
        };
        assert_eq!(table.locked_ranges(), 2);

        // Dropping `ga` wakes ONLY `wide` (leaving `wide` queued with
        // `waker: None` so new narrow ops still cannot barge before `wide` polls).
        drop(ga);
        assert_eq!(wide_wakes.load(Ordering::SeqCst), 1);
        assert_eq!(narrow_wakes.load(Ordering::SeqCst), 0);
        assert_eq!(table.waiter_count(), 2);

        let barge_wakes = Arc::new(AtomicUsize::new(0));
        let w_barge = counting_waker(Arc::clone(&barge_wakes));
        let mut barge = Box::pin(table.lock(lr(0, 2)));
        assert!(
            barge
                .as_mut()
                .poll(&mut Context::from_waker(&w_barge))
                .is_pending(),
            "narrow op must not barge past woken-but-unpolled wide waiter"
        );
        assert_eq!(table.waiter_count(), 3);

        // `wide` polls and acquires `0..8`.
        let g_wide = match wide.as_mut().poll(&mut Context::from_waker(&w_wide)) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("woken wide waiter must acquire"),
        };
        assert_eq!(table.waiter_count(), 2);

        // Dropping `g_wide` wakes BOTH disjoint queued waiters (`narrow` 4..6 and `barge` 0..2).
        drop(g_wide);
        assert_eq!(narrow_wakes.load(Ordering::SeqCst), 1);
        assert_eq!(barge_wakes.load(Ordering::SeqCst), 1);
        let g_narrow = match narrow.as_mut().poll(&mut Context::from_waker(&w_narrow)) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("narrow waiter must acquire after wide drops"),
        };
        let g_barge = match barge.as_mut().poll(&mut Context::from_waker(&w_barge)) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("disjoint barge waiter must acquire concurrently"),
        };
        drop(g_disjoint);
        drop(g_narrow);
        drop(g_barge);
        assert_eq!(table.locked_ranges(), 0);
        assert_eq!(table.waiter_count(), 0);
    }

    #[test]
    fn mid_queue_waiter_cancel_wakes_newly_eligible_waiters() {
        let table = RangeLockTable::new();
        let mut a = Box::pin(table.lock(lr(0, 2)));
        let ga = match poll_once(&mut a) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("initial lock must acquire"),
        };

        // Mid-queue wide waiter `0..8` is blocked on `ga` (`0..2`).
        let mut mid = Box::pin(table.lock(lr(0, 8)));
        assert!(poll_once(&mut mid).is_pending());

        // Two disjoint successors `2..5` and `5..8` are blocked ONLY by `mid`.
        let w_left_cnt = Arc::new(AtomicUsize::new(0));
        let w_right_cnt = Arc::new(AtomicUsize::new(0));
        let w_tail_cnt = Arc::new(AtomicUsize::new(0));
        let w_left = counting_waker(Arc::clone(&w_left_cnt));
        let w_right = counting_waker(Arc::clone(&w_right_cnt));
        let w_tail = counting_waker(Arc::clone(&w_tail_cnt));

        let mut left = Box::pin(table.lock(lr(2, 5)));
        let mut right = Box::pin(table.lock(lr(5, 8)));
        let mut tail = Box::pin(table.lock(lr(2, 8)));
        assert!(
            left.as_mut()
                .poll(&mut Context::from_waker(&w_left))
                .is_pending()
        );
        assert!(
            right
                .as_mut()
                .poll(&mut Context::from_waker(&w_right))
                .is_pending()
        );
        assert!(
            tail.as_mut()
                .poll(&mut Context::from_waker(&w_tail))
                .is_pending()
        );
        assert_eq!(table.waiter_count(), 4);

        // Cancel `mid` while `ga` is STILL held: BOTH `left` and `right` become
        // eligible immediately, while `tail` remains blocked behind them.
        drop(mid);
        assert_eq!(w_left_cnt.load(Ordering::SeqCst), 1);
        assert_eq!(w_right_cnt.load(Ordering::SeqCst), 1);
        assert_eq!(w_tail_cnt.load(Ordering::SeqCst), 0);

        let g_left = match left.as_mut().poll(&mut Context::from_waker(&w_left)) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("left must acquire after mid cancel"),
        };
        let g_right = match right.as_mut().poll(&mut Context::from_waker(&w_right)) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("right must acquire after mid cancel"),
        };
        assert_eq!(w_tail_cnt.load(Ordering::SeqCst), 0);

        // Dropping only `g_left` still leaves `g_right` overlapping `tail`.
        drop(g_left);
        assert_eq!(w_tail_cnt.load(Ordering::SeqCst), 0);

        // Dropping `g_right` wakes `tail`; now cancel `tail` AFTER it was woken
        // (with another waiter behind it) to verify post-wake cancel handoff.
        let w_after_tail_cnt = Arc::new(AtomicUsize::new(0));
        let w_after_tail = counting_waker(Arc::clone(&w_after_tail_cnt));
        let mut after_tail = Box::pin(table.lock(lr(4, 6)));
        assert!(
            after_tail
                .as_mut()
                .poll(&mut Context::from_waker(&w_after_tail))
                .is_pending()
        );

        drop(g_right);
        assert_eq!(w_tail_cnt.load(Ordering::SeqCst), 1);
        assert_eq!(w_after_tail_cnt.load(Ordering::SeqCst), 0);

        // Drop woken-but-unpolled `tail` -> MUST hand off wakeup to `after_tail`.
        drop(tail);
        assert_eq!(w_after_tail_cnt.load(Ordering::SeqCst), 1);
        let g_after_tail = match after_tail
            .as_mut()
            .poll(&mut Context::from_waker(&w_after_tail))
        {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("after_tail must acquire after woken tail drops"),
        };
        drop(g_after_tail);
        drop(ga);
        assert_eq!(table.locked_ranges(), 0);
        assert_eq!(table.waiter_count(), 0);
    }

    #[test]
    #[should_panic(expected = "empty lock range")]
    fn empty_range_rejected() {
        let table = RangeLockTable::new();
        // `lock` panics on the empty range before any future exists.
        drop(table.lock(lr(3, 3)));
    }

    #[test]
    fn reentrant_waker_polls_and_drops_without_refcell_panic() {
        thread_local! {
            static HELD_D: RefCell<Option<RangeGuard<'static>>> = const { RefCell::new(None) };
            static PARKED_E: RefCell<Option<Pin<Box<LockFuture<'static>>>>> =
                const { RefCell::new(None) };
        }

        let table: &'static RangeLockTable = Box::leak(Box::new(RangeLockTable::new()));
        let mut a = Box::pin(table.lock(lr(0, 4)));
        let ga = match poll_once(&mut a) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("initial lock must acquire"),
        };

        let mut b = Box::pin(table.lock(lr(0, 4)));
        let mut c = Box::pin(table.lock(lr(0, 4)));
        let mut d = Box::pin(table.lock(lr(0, 4)));

        let wb = slot_waker(0);
        let wc = slot_waker(1);
        let wd = slot_waker(2);
        assert!(b.as_mut().poll(&mut Context::from_waker(&wb)).is_pending());
        assert!(c.as_mut().poll(&mut Context::from_waker(&wc)).is_pending());
        assert!(d.as_mut().poll(&mut Context::from_waker(&wd)).is_pending());
        assert_eq!(table.waiter_count(), 3);

        // Strict FIFO re-entrant wakeup chain:
        // drop(ga) -> wakes b -> b acquires gb, parks e at tail behind c & d,
        // drops gb -> wakes c -> c drops (cancels) inline -> LockFuture::drop
        // wakes d -> d acquires gd (e MUST still be sleeping behind d!).
        let nested_wakes = Arc::new(AtomicUsize::new(0));
        let nested_wakes_cb = Arc::clone(&nested_wakes);
        let cb_b: WakeCb = Box::new(move || {
            let gb = match b.as_mut().poll(&mut Context::from_waker(&wb)) {
                Poll::Ready(g) => g,
                Poll::Pending => panic!("b must acquire inside inline wake"),
            };
            // Park waiter e behind c & d while gb is held, then drop gb to
            // trigger the strict-FIFO nested wake of c -> drop(c) -> d.
            let mut e = Box::pin(table.lock(lr(0, 4)));
            let we = counting_waker(Arc::clone(&nested_wakes_cb));
            assert!(e.as_mut().poll(&mut Context::from_waker(&we)).is_pending());
            PARKED_E.with(|slot| *slot.borrow_mut() = Some(e));
            drop(gb);
            // Under strict FIFO, d acquired and still holds gd, so e has NOT woken yet.
            assert_eq!(nested_wakes_cb.load(Ordering::SeqCst), 0);
        });
        let cb_c: WakeCb = Box::new(move || {
            // Re-entrant mid-queue cancel inside wake(): MUST wake d.
            drop(c);
        });
        let cb_d: WakeCb = Box::new(move || {
            let gd = match d.as_mut().poll(&mut Context::from_waker(&wd)) {
                Poll::Ready(g) => g,
                Poll::Pending => panic!("d must acquire inside inline wake after c cancels"),
            };
            HELD_D.with(|slot| *slot.borrow_mut() = Some(gd));
        });

        set_slot_callbacks(vec![Some(cb_b), Some(cb_c), Some(cb_d)]);

        drop(ga);
        assert_eq!(nested_wakes.load(Ordering::SeqCst), 0);
        assert_eq!(table.locked_ranges(), 1);
        assert_eq!(table.waiter_count(), 1);

        // Dropping gd wakes tail waiter e cleanly.
        HELD_D.with(|slot| drop(slot.borrow_mut().take()));
        assert_eq!(nested_wakes.load(Ordering::SeqCst), 1);
        assert_eq!(table.locked_ranges(), 0);
        assert_eq!(table.waiter_count(), 1);

        // Poll e to acquire and release.
        let ge = PARKED_E.with(|slot| {
            let mut e = slot.borrow_mut().take().expect("parked e");
            match poll_once(&mut e) {
                Poll::Ready(g) => g,
                Poll::Pending => panic!("e must acquire after d releases"),
            }
        });
        drop(ge);
        assert_eq!(table.locked_ranges(), 0);
        assert_eq!(table.waiter_count(), 0);
    }

    #[test]
    fn repolling_queued_waiter_replaces_stale_waker() {
        let table = RangeLockTable::new();
        let mut a = Box::pin(table.lock(lr(0, 4)));
        let ga = match poll_once(&mut a) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("initial lock must acquire"),
        };

        let stale_wakes = Arc::new(AtomicUsize::new(0));
        let fresh_wakes = Arc::new(AtomicUsize::new(0));
        let w_stale = counting_waker(Arc::clone(&stale_wakes));
        let w_fresh = counting_waker(Arc::clone(&fresh_wakes));

        let mut b = Box::pin(table.lock(lr(0, 4)));
        assert!(
            b.as_mut()
                .poll(&mut Context::from_waker(&w_stale))
                .is_pending()
        );
        assert_eq!(table.waiter_count(), 1);

        // Re-poll with a different waker: must replace the stale waker.
        assert!(
            b.as_mut()
                .poll(&mut Context::from_waker(&w_fresh))
                .is_pending()
        );
        // Re-poll again with the same waker (will_wake == true path).
        assert!(
            b.as_mut()
                .poll(&mut Context::from_waker(&w_fresh))
                .is_pending()
        );

        drop(ga);
        assert_eq!(stale_wakes.load(Ordering::SeqCst), 0);
        assert_eq!(fresh_wakes.load(Ordering::SeqCst), 1);

        let gb = match b.as_mut().poll(&mut Context::from_waker(&w_fresh)) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("b must acquire after ga releases"),
        };
        drop(gb);
        assert_eq!(table.locked_ranges(), 0);
        assert_eq!(table.waiter_count(), 0);
    }

    #[test]
    fn contended_unlock_reuses_scratch_and_wakes_inline_and_overflow_batches() {
        let table = RangeLockTable::new();

        // 1. Waking <= INLINE_WAKERS (3) waiters reuses `earlier_ranges` across
        //    unlocks and never allocates `wake_overflow`.
        let mut earlier_ptr_first = std::ptr::null();
        for round in 0..3 {
            let mut wide = Box::pin(table.lock(lr(0, 6)));
            let g_wide = match poll_once(&mut wide) {
                Poll::Ready(g) => g,
                Poll::Pending => panic!("wide must acquire"),
            };
            let counts: Vec<_> = (0..3).map(|_| Arc::new(AtomicUsize::new(0))).collect();
            let wakers: Vec<_> = counts
                .iter()
                .map(|c| counting_waker(Arc::clone(c)))
                .collect();
            let mut futs: Vec<_> = (0..3)
                .map(|i| Box::pin(table.lock(lr(i * 2, i * 2 + 2))))
                .collect();
            for (f, w) in futs.iter_mut().zip(&wakers) {
                assert!(f.as_mut().poll(&mut Context::from_waker(w)).is_pending());
            }
            drop(g_wide);
            for c in &counts {
                assert_eq!(c.load(Ordering::SeqCst), 1);
            }
            {
                let st = table.state.borrow();
                assert!(st.earlier_ranges.is_empty());
                assert!(st.earlier_ranges.capacity() >= 3);
                assert_eq!(
                    st.wake_overflow.capacity(),
                    0,
                    "<= INLINE_WAKERS wakes must not allocate wake_overflow"
                );
                if round == 0 {
                    earlier_ptr_first = st.earlier_ranges.as_ptr();
                } else {
                    assert_eq!(
                        st.earlier_ranges.as_ptr(),
                        earlier_ptr_first,
                        "earlier_ranges allocation must be reused across contended unlocks"
                    );
                }
            }
            for (f, w) in futs.iter_mut().zip(&wakers) {
                let g = match f.as_mut().poll(&mut Context::from_waker(w)) {
                    Poll::Ready(g) => g,
                    Poll::Pending => panic!("disjoint waiter must acquire"),
                };
                drop(g);
            }
        }

        // 2. Waking > INLINE_WAKERS (8) simultaneous disjoint waiters reuses
        //    `wake_overflow` across rounds and wakes every waiter in FIFO order.
        let mut overflow_ptr_first = std::ptr::null();
        for round in 0..3 {
            let mut wide = Box::pin(table.lock(lr(0, 16)));
            let g_wide = match poll_once(&mut wide) {
                Poll::Ready(g) => g,
                Poll::Pending => panic!("wide must acquire"),
            };
            let counts: Vec<_> = (0..8).map(|_| Arc::new(AtomicUsize::new(0))).collect();
            let wakers: Vec<_> = counts
                .iter()
                .map(|c| counting_waker(Arc::clone(c)))
                .collect();
            let mut futs: Vec<_> = (0..8)
                .map(|i| Box::pin(table.lock(lr(i * 2, i * 2 + 2))))
                .collect();
            for (f, w) in futs.iter_mut().zip(&wakers) {
                assert!(f.as_mut().poll(&mut Context::from_waker(w)).is_pending());
            }
            drop(g_wide);
            for (i, c) in counts.iter().enumerate() {
                assert_eq!(
                    c.load(Ordering::SeqCst),
                    1,
                    "waiter {i} must wake on round {round}"
                );
            }
            {
                let st = table.state.borrow();
                assert!(st.wake_overflow.is_empty());
                assert!(st.wake_overflow.capacity() >= 4);
                if round == 0 {
                    overflow_ptr_first = st.wake_overflow.as_ptr();
                } else {
                    assert_eq!(
                        st.wake_overflow.as_ptr(),
                        overflow_ptr_first,
                        "wake_overflow allocation must be reused across >4-waiter unlocks"
                    );
                }
            }
            for (f, w) in futs.iter_mut().zip(&wakers) {
                let g = match f.as_mut().poll(&mut Context::from_waker(w)) {
                    Poll::Ready(g) => g,
                    Poll::Pending => panic!("disjoint waiter must acquire"),
                };
                drop(g);
            }
        }

        // 3. One-off waiter burst > MAX_RETAINED_SCRATCH trims retained scratch
        //    back to zero so memory is never pinned indefinitely.
        {
            let burst = MAX_RETAINED_SCRATCH + 16;
            let mut wide = Box::pin(table.lock(lr(0, burst as u64)));
            let g_wide = match poll_once(&mut wide) {
                Poll::Ready(g) => g,
                Poll::Pending => panic!("wide must acquire"),
            };
            let mut futs: Vec<_> = (0..burst)
                .map(|i| Box::pin(table.lock(lr(i as u64, i as u64 + 1))))
                .collect();
            for f in &mut futs {
                assert!(poll_once(f).is_pending());
            }
            drop(g_wide);
            {
                let st = table.state.borrow();
                assert_eq!(st.earlier_ranges.capacity(), 0);
                assert!(st.wake_overflow.capacity() <= MAX_RETAINED_SCRATCH);
            }
            for f in &mut futs {
                let g = match poll_once(f) {
                    Poll::Ready(g) => g,
                    Poll::Pending => panic!("burst waiter must acquire"),
                };
                drop(g);
            }
        }

        assert_eq!(table.locked_ranges(), 0);
        assert_eq!(table.waiter_count(), 0);
    }
}
