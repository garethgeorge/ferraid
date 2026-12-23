//! Zero-allocation, fixed-capacity, strictly **drain-all** future combinators.
//!
//! # Cancellation contract
//!
//! In `ferraid`, device I/O futures (`UringDev`, `SimDev`) borrow `AlignedBuf`s
//! that may be submitted directly to `io_uring`. Dropping an in-flight I/O
//! future early would orphan the kernel SQE while the borrowed buffer is freed
//! or reused — undefined behavior on real `io_uring`!
//!
//! Every combinator in this module is therefore **strictly drain-all**: once
//! polled, EVERY slot is polled to completion regardless of whether a sibling
//! returned `Err(...)` early. No slot is ever dropped while still pending
//! (unless the outer combinator itself is dropped after ring quiescence).
//!
//! All combinators are stack-allocated with zero heap allocations and zero
//! external dependencies.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

/// Per-slot state machine for drain-all combinators.
///
/// Structural pinning invariant:
/// - `Slot::Pending(f)` is structurally pinned: once a `Slot` is pinned, `f`
///   is never moved out; it is polled via `Pin::new_unchecked` and dropped in
///   place via `Pin::set` when transitioning to `Slot::Done(out)` (or dropped
///   in place by compiler drop glue if the enclosing combinator drops).
/// - `Slot::Done(out)` is NOT structurally pinned (we never construct
///   `Pin<&mut F::Output>`), so `take_output` may safely move `out` out once
///   no `Slot::Pending` remains.
enum Slot<F: Future> {
    Empty,
    Pending(F),
    Done(F::Output),
}

impl<F: Future> Slot<F> {
    /// Poll `self` if `Pending`. Returns `true` iff `self` is now complete
    /// (`Empty` or `Done`), or `false` if still `Pending`.
    fn poll_slot(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> bool {
        // SAFETY: `Slot::Pending(f)` is structurally pinned — `f` is never
        // moved out. On `Poll::Ready(out)`, the temporary `&mut Slot<F>`
        // borrow ends before `Pin::set` drops `f` in place and installs
        // `Slot::Done(out)`.
        let ready_out = unsafe {
            match self.as_mut().get_unchecked_mut() {
                Slot::Pending(f) => match Pin::new_unchecked(f).poll(cx) {
                    Poll::Ready(out) => Some(out),
                    Poll::Pending => return false,
                },
                Slot::Empty | Slot::Done(_) => return true,
            }
        };
        if let Some(out) = ready_out {
            self.set(Slot::Done(out));
        }
        true
    }

    /// Extract `F::Output` from `Slot::Done`, leaving `Slot::Empty`.
    /// Returns `None` if `self` is `Slot::Empty`.
    ///
    /// Panics if `self` is still `Slot::Pending` (without moving `F`).
    fn take_output(self: Pin<&mut Self>) -> Option<F::Output> {
        // SAFETY: `Slot::Done(out)` is not structurally pinned (never exposed
        // as `Pin<&mut F::Output>`), and `Slot::Pending` panics before any
        // move can occur.
        let this = unsafe { self.get_unchecked_mut() };
        match this {
            Slot::Empty => None,
            Slot::Done(_) => match std::mem::replace(this, Slot::Empty) {
                Slot::Done(out) => Some(out),
                Slot::Empty | Slot::Pending(_) => unreachable!(),
            },
            Slot::Pending(_) => panic!("take_output called on pending slot"),
        }
    }
}

/// Future returned by [`opt_future`].
pub struct OptFuture<F: Future> {
    slot: Slot<F>,
    completed: bool,
}

/// Lift an `Option<F>` into a zero-allocation `Future<Output = Option<F::Output>>`.
pub fn opt_future<F: Future>(fut: Option<F>) -> OptFuture<F> {
    OptFuture {
        slot: match fut {
            Some(f) => Slot::Pending(f),
            None => Slot::Empty,
        },
        completed: false,
    }
}

impl<F: Future> Future for OptFuture<F> {
    type Output = Option<F::Output>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // SAFETY: `slot` is structurally pinned; `completed` is `Unpin`.
        let (mut slot, completed) = unsafe {
            let this = self.get_unchecked_mut();
            (Pin::new_unchecked(&mut this.slot), &mut this.completed)
        };
        assert!(!*completed, "OptFuture polled after completion");
        if slot.as_mut().poll_slot(cx) {
            *completed = true;
            Poll::Ready(slot.take_output())
        } else {
            Poll::Pending
        }
    }
}

/// Drain-all future returned by [`join2`].
pub struct Join2<F1: Future, F2: Future> {
    f1: Slot<F1>,
    f2: Slot<F2>,
    completed: bool,
}

/// Concurrently poll two heterogeneous futures to completion, returning both
/// outputs only once BOTH have completed.
///
/// Strictly drain-all: an early `Err` from one future never cancels the other.
pub fn join2<F1: Future, F2: Future>(f1: F1, f2: F2) -> Join2<F1, F2> {
    Join2 {
        f1: Slot::Pending(f1),
        f2: Slot::Pending(f2),
        completed: false,
    }
}

impl<F1: Future, F2: Future> Future for Join2<F1, F2> {
    type Output = (F1::Output, F2::Output);

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // SAFETY: `f1` and `f2` are structurally pinned fields of `Self`;
        // `completed` is `Unpin`. Neither slot is moved.
        let (mut f1, mut f2, completed) = unsafe {
            let this = self.get_unchecked_mut();
            (
                Pin::new_unchecked(&mut this.f1),
                Pin::new_unchecked(&mut this.f2),
                &mut this.completed,
            )
        };
        assert!(!*completed, "Join2 polled after completion");

        let d1 = f1.as_mut().poll_slot(cx);
        let d2 = f2.as_mut().poll_slot(cx);
        if d1 && d2 {
            *completed = true;
            let o1 = f1.take_output().expect("Join2 f1 completed");
            let o2 = f2.take_output().expect("Join2 f2 completed");
            Poll::Ready((o1, o2))
        } else {
            Poll::Pending
        }
    }
}

/// Drain-all future returned by [`join_array`].
pub struct JoinArray<F: Future, const N: usize> {
    slots: [Slot<F>; N],
    completed: bool,
}

/// Concurrently poll all `N` homogeneous futures in `futs` to completion,
/// returning `[F::Output; N]` in slot order only once EVERY slot has completed.
///
/// Strictly drain-all: an early `Err` in one slot never cancels sibling slots.
pub fn join_array<F: Future, const N: usize>(futs: [F; N]) -> JoinArray<F, N> {
    JoinArray {
        slots: futs.map(Slot::Pending),
        completed: false,
    }
}

impl<F: Future, const N: usize> Future for JoinArray<F, N> {
    type Output = [F::Output; N];

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // SAFETY: `self.slots` is structurally pinned: each slot is accessed
        // exclusively through `Pin::new_unchecked` and never moved while
        // `Slot::Pending`. `completed` is `Unpin`.
        let this = unsafe { self.get_unchecked_mut() };
        assert!(!this.completed, "JoinArray polled after completion");

        let mut all_done = true;
        for slot in &mut this.slots {
            // SAFETY: `slot` is pinned as part of `self.slots`.
            let pinned = unsafe { Pin::new_unchecked(slot) };
            if !pinned.poll_slot(cx) {
                all_done = false;
            }
        }
        if !all_done {
            return Poll::Pending;
        }
        this.completed = true;
        let out = std::array::from_fn(|i| {
            // SAFETY: every slot is verified `Slot::Done` above.
            unsafe { Pin::new_unchecked(&mut this.slots[i]) }
                .take_output()
                .expect("JoinArray slot completed")
        });
        Poll::Ready(out)
    }
}

/// Drain-all future returned by [`join_opt_array`].
pub struct JoinOptArray<F: Future, const N: usize> {
    slots: [Slot<F>; N],
    /// Exclusive upper bound (`0..=N`) of populated slots so small batches skip
    /// scanning trailing `Empty` entries.
    active_hi: usize,
    completed: bool,
}

/// Concurrently poll every `Some(fut)` slot in `futs` to completion, returning
/// `[Option<F::Output>; N]` in slot order only once EVERY populated slot has
/// completed (`None` slots yield `None`).
///
/// Strictly drain-all: an early `Err` in one slot never cancels sibling slots.
pub fn join_opt_array<F: Future, const N: usize>(futs: [Option<F>; N]) -> JoinOptArray<F, N> {
    let mut active_hi = 0usize;
    let mut idx = 0usize;
    let slots = futs.map(|opt| {
        let slot = match opt {
            Some(f) => {
                active_hi = idx + 1;
                Slot::Pending(f)
            }
            None => Slot::Empty,
        };
        idx += 1;
        slot
    });
    JoinOptArray {
        slots,
        active_hi,
        completed: false,
    }
}

impl<F: Future, const N: usize> Future for JoinOptArray<F, N> {
    type Output = [Option<F::Output>; N];

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // SAFETY: `self.slots` is structurally pinned: each slot is accessed
        // exclusively through `Pin::new_unchecked` and never moved while
        // `Slot::Pending`. `active_hi` and `completed` are `Unpin`.
        let this = unsafe { self.get_unchecked_mut() };
        assert!(!this.completed, "JoinOptArray polled after completion");

        let mut all_done = true;
        for slot in &mut this.slots[..this.active_hi] {
            // SAFETY: `slot` is pinned as part of `self.slots`.
            let pinned = unsafe { Pin::new_unchecked(slot) };
            if !pinned.poll_slot(cx) {
                all_done = false;
            }
        }
        if !all_done {
            return Poll::Pending;
        }
        this.completed = true;
        let out = std::array::from_fn(|i| {
            if i < this.active_hi {
                // SAFETY: every slot is verified `Empty` or `Done` above.
                unsafe { Pin::new_unchecked(&mut this.slots[i]) }.take_output()
            } else {
                None
            }
        });
        Poll::Ready(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::marker::PhantomPinned;
    use std::rc::Rc;
    use std::task::Waker;

    /// Manual countdown future that records every poll, verifies it is NEVER
    /// polled after returning `Ready`, and asserts it was NOT dropped while
    /// still pending unless `allow_drop_pending` is set.
    struct Countdown<T> {
        id: usize,
        remaining_pending: usize,
        value: Option<T>,
        polls: usize,
        completed: bool,
        log: Rc<RefCell<Vec<(usize, &'static str)>>>,
        _pin: PhantomPinned,
    }

    impl<T> Countdown<T> {
        fn new(
            id: usize,
            pending_polls: usize,
            value: T,
            log: Rc<RefCell<Vec<(usize, &'static str)>>>,
        ) -> Self {
            Self {
                id,
                remaining_pending: pending_polls,
                value: Some(value),
                polls: 0,
                completed: false,
                log,
                _pin: PhantomPinned,
            }
        }
    }

    impl<T> Future for Countdown<T> {
        type Output = T;

        fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<T> {
            // SAFETY: only updating `Unpin` counters / taking `Option<T>`.
            let this = unsafe { self.get_unchecked_mut() };
            assert!(!this.completed, "slot {} polled after Ready", this.id);
            this.polls += 1;
            if this.remaining_pending > 0 {
                this.remaining_pending -= 1;
                this.log.borrow_mut().push((this.id, "pending"));
                Poll::Pending
            } else {
                this.completed = true;
                this.log.borrow_mut().push((this.id, "ready"));
                Poll::Ready(this.value.take().expect("value present"))
            }
        }
    }

    impl<T> Drop for Countdown<T> {
        fn drop(&mut self) {
            self.log.borrow_mut().push((
                self.id,
                if self.completed {
                    "drop_done"
                } else {
                    "drop_pending"
                },
            ));
        }
    }

    /// `!Unpin` future that captures its own pinned address on first poll and
    /// asserts on every subsequent poll and in `Drop` that it has NEVER moved.
    struct PinAddressGuard {
        pinned_addr: Option<usize>,
        pending_left: usize,
        verified_drops: Rc<Cell<usize>>,
        _pin: PhantomPinned,
    }

    impl PinAddressGuard {
        fn new(pending_left: usize, verified_drops: Rc<Cell<usize>>) -> Self {
            Self {
                pinned_addr: None,
                pending_left,
                verified_drops,
                _pin: PhantomPinned,
            }
        }
    }

    impl Future for PinAddressGuard {
        type Output = usize;

        fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<usize> {
            let addr = (&*self as *const Self) as usize;
            // SAFETY: only mutating `Unpin` fields; self is never moved.
            let this = unsafe { self.get_unchecked_mut() };
            match this.pinned_addr {
                None => this.pinned_addr = Some(addr),
                Some(prev) => assert_eq!(prev, addr, "pinned future moved between polls!"),
            }
            if this.pending_left > 0 {
                this.pending_left -= 1;
                Poll::Pending
            } else {
                Poll::Ready(addr)
            }
        }
    }

    impl Drop for PinAddressGuard {
        fn drop(&mut self) {
            let addr = (self as *const Self) as usize;
            if let Some(prev) = self.pinned_addr {
                assert_eq!(prev, addr, "pinned future moved before Drop!");
                self.verified_drops.set(self.verified_drops.get() + 1);
            }
        }
    }

    #[test]
    fn join_array_drains_all_slots_despite_early_err_and_out_of_order_completion() {
        let log = Rc::new(RefCell::new(Vec::new()));
        // Slot 0 errors immediately (poll 1), slot 1 takes 3 polls (Ok),
        // slot 2 takes 2 polls (Err). ALL slots must run to completion and
        // drop only after returning Ready (never `drop_pending`).
        let fut = join_array([
            Countdown::<Result<u32, &'static str>>::new(0, 0, Err("e0"), Rc::clone(&log)),
            Countdown::new(1, 2, Ok(11), Rc::clone(&log)),
            Countdown::new(2, 1, Err("e2"), Rc::clone(&log)),
        ]);
        let mut fut = std::pin::pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());

        // Poll 1: slot 0 ready & dropped immediately; slots 1 & 2 pending.
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        assert!(log.borrow().contains(&(0, "drop_done")));
        assert!(!log.borrow().iter().any(|&(_, ev)| ev == "drop_pending"));

        // Poll 2: slot 0 NOT re-polled; slot 1 still pending; slot 2 ready & dropped.
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        assert!(log.borrow().contains(&(2, "drop_done")));

        // Poll 3: slot 1 finishes -> entire join returns all 3 results in slot order.
        let out = match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("expected Ready on poll 3"),
        };
        assert_eq!(out, [Err("e0"), Ok(11), Err("e2")]);
        assert!(!log.borrow().iter().any(|&(_, ev)| ev == "drop_pending"));
        // Slot 0 only had ready + drop_done (never polled again on polls 2 & 3).
        assert_eq!(log.borrow().iter().filter(|&&(id, _)| id == 0).count(), 2);
    }

    #[test]
    fn join2_drains_slow_second_branch_after_early_err_in_first() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let fut = join2(
            Countdown::<Result<(), &'static str>>::new(0, 0, Err("boom"), Rc::clone(&log)),
            Countdown::<Result<u64, &'static str>>::new(1, 3, Ok(42), Rc::clone(&log)),
        );
        let mut fut = std::pin::pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());

        for _ in 0..3 {
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        }
        let out = match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("expected Ready on poll 4"),
        };
        assert_eq!(out, (Err("boom"), Ok(42)));
        assert!(!log.borrow().iter().any(|&(_, ev)| ev == "drop_pending"));
    }

    #[test]
    fn join_opt_array_handles_sparse_and_empty_slots_and_early_err() {
        let mut cx = Context::from_waker(Waker::noop());

        // All-None completes immediately on poll 1.
        let empty = join_opt_array::<Countdown<u32>, 4>([None, None, None, None]);
        let mut empty = std::pin::pin!(empty);
        assert_eq!(
            empty.as_mut().poll(&mut cx),
            Poll::Ready([None, None, None, None])
        );

        // Sparse populated slots with out-of-order completion + early Err.
        let log = Rc::new(RefCell::new(Vec::new()));
        let sparse = join_opt_array([
            None,
            Some(Countdown::<Result<u8, &'static str>>::new(
                1,
                2,
                Ok(7),
                Rc::clone(&log),
            )),
            None,
            Some(Countdown::new(3, 0, Err("early"), Rc::clone(&log))),
            None,
        ]);
        let mut sparse = std::pin::pin!(sparse);
        assert!(matches!(sparse.as_mut().poll(&mut cx), Poll::Pending));
        assert!(matches!(sparse.as_mut().poll(&mut cx), Poll::Pending));
        let out = match sparse.as_mut().poll(&mut cx) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("expected Ready on poll 3"),
        };
        assert_eq!(out, [None, Some(Ok(7)), None, Some(Err("early")), None]);
        assert!(!log.borrow().iter().any(|&(_, ev)| ev == "drop_pending"));
    }

    #[test]
    fn pin_safety_never_moves_unpin_false_futures_through_poll_and_drop() {
        let verified = Rc::new(Cell::new(0usize));
        let mut cx = Context::from_waker(Waker::noop());

        // 1. JoinArray with !Unpin address-checking futures completing out of order.
        {
            let fut = join_array([
                PinAddressGuard::new(2, Rc::clone(&verified)),
                PinAddressGuard::new(0, Rc::clone(&verified)),
                PinAddressGuard::new(1, Rc::clone(&verified)),
            ]);
            let mut fut = std::pin::pin!(fut);
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
            let addrs = match fut.as_mut().poll(&mut cx) {
                Poll::Ready(a) => a,
                Poll::Pending => panic!("expected Ready"),
            };
            // Distinct stack slots within the array.
            assert_ne!(addrs[0], addrs[1]);
            assert_ne!(addrs[1], addrs[2]);
            assert_ne!(addrs[0], addrs[2]);
        }
        assert_eq!(verified.get(), 3);

        // 2. Join2 + JoinOptArray + OptFuture with !Unpin futures + self-referential async blocks.
        {
            let fut = join2(
                opt_future(Some(PinAddressGuard::new(1, Rc::clone(&verified)))),
                join_opt_array([
                    Some(PinAddressGuard::new(2, Rc::clone(&verified))),
                    None,
                    Some(PinAddressGuard::new(0, Rc::clone(&verified))),
                ]),
            );
            let mut fut = std::pin::pin!(fut);
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Ready(_)));
        }
        assert_eq!(verified.get(), 6);

        // 3. Self-referential async block holding a local reference across a yield.
        let mut self_ref = std::pin::pin!(join2(
            async {
                let local = [1u8, 2, 3, 4];
                let slice: &[u8] = &local;
                let mut yielded = false;
                std::future::poll_fn(|_| {
                    if yielded {
                        Poll::Ready(())
                    } else {
                        yielded = true;
                        Poll::Pending
                    }
                })
                .await;
                slice.iter().sum::<u8>()
            },
            async {
                let local = [10u8, 20, 30];
                let slice: &[u8] = &local;
                let mut left = 2usize;
                std::future::poll_fn(|_| {
                    if left == 0 {
                        Poll::Ready(())
                    } else {
                        left -= 1;
                        Poll::Pending
                    }
                })
                .await;
                slice.iter().sum::<u8>()
            }
        ));
        assert!(matches!(self_ref.as_mut().poll(&mut cx), Poll::Pending));
        assert!(matches!(self_ref.as_mut().poll(&mut cx), Poll::Pending));
        assert_eq!(self_ref.as_mut().poll(&mut cx), Poll::Ready((10, 60)));
    }

    #[test]
    fn non_unpin_output_extracts_safely_from_done_slots() {
        struct PinnedOut(u32, PhantomPinned);

        let fut = join2(
            async { PinnedOut(7, PhantomPinned) },
            opt_future(Some(async { PinnedOut(9, PhantomPinned) })),
        );
        let mut fut = std::pin::pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready((a, Some(b))) => {
                assert_eq!(a.0, 7);
                assert_eq!(b.0, 9);
            }
            _ => panic!("expected Ready"),
        }
    }

    #[test]
    #[should_panic(expected = "JoinArray polled after completion")]
    fn join_array_panics_if_polled_after_completion() {
        let mut fut = std::pin::pin!(join_array([async { 1u32 }]));
        let mut cx = Context::from_waker(Waker::noop());
        assert_eq!(fut.as_mut().poll(&mut cx), Poll::Ready([1]));
        let _ = fut.as_mut().poll(&mut cx);
    }

    #[test]
    #[should_panic(expected = "Join2 polled after completion")]
    fn join2_panics_if_polled_after_completion() {
        let mut fut = std::pin::pin!(join2(async { 1u32 }, async { 2u32 }));
        let mut cx = Context::from_waker(Waker::noop());
        assert_eq!(fut.as_mut().poll(&mut cx), Poll::Ready((1, 2)));
        let _ = fut.as_mut().poll(&mut cx);
    }

    #[test]
    #[should_panic(expected = "JoinOptArray polled after completion")]
    fn join_opt_array_panics_if_polled_after_completion() {
        let mut fut = std::pin::pin!(join_opt_array([Some(async { 1u32 }), None]));
        let mut cx = Context::from_waker(Waker::noop());
        assert_eq!(fut.as_mut().poll(&mut cx), Poll::Ready([Some(1), None]));
        let _ = fut.as_mut().poll(&mut cx);
    }
}
