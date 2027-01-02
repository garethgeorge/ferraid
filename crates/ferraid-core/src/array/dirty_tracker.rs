//! Per-region write-generation, dwell-timestamp, unsettled-parity tracker, and
//! per-region [`IdleClearGate`] decoupling `clear_idle` from `RangeLockTable`.
//!
//! Encapsulates the invariants that previously spanned separate fields on
//! `ArrayCore`:
//! - Clearing or settling a region evicts it from BOTH `last_write` and
//!   `region_write_gen`, keeping map size bounded to active dirty regions.
//! - Unsettled regions (from transient parity write errors or unrecoverable
//!   degraded-recovery regions) survive `on_settled()` and block both
//!   `clear_idle` and `set_clean_shutdown` until recovery clears them.
//! - `unsettled` is stored as a dense [`Bitset`] that grows automatically if a
//!   replacement parity intent log covers more regions than at boot.
//! - [`IdleClearGate`] serializes `clear_idle`'s per-region intent-log clear
//!   against guest writes touching that region without taking full-region
//!   stripe locks in `RangeLockTable`: writers wait while `clearing[r]` is set
//!   and hold an RAII `in_flight_writes[r]` count across `mark_regions_dirty`,
//!   RMW, and `WriteStampGuard`, while `clear_idle` skips any region with
//!   `in_flight_writes[r] > 0` and holds `clearing[r]` via an RAII guard across
//!   `clear_idle_region_on_parity`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use crate::bitset::Bitset;
use crate::layout::{RegionIdx, RegionRange};

#[derive(Clone, Copy)]
struct RegionStamp {
    write_gen: u64,
    last_write: u64,
}

pub(super) struct RegionDirtyTracker {
    write_gen: u64,
    stamps: BTreeMap<RegionIdx, RegionStamp>,
    unsettled: Bitset,
}

impl RegionDirtyTracker {
    pub(super) fn new(region_count: u64) -> Self {
        Self {
            write_gen: 0,
            stamps: BTreeMap::new(),
            unsettled: Bitset::new(region_count),
        }
    }

    pub(super) fn current_write_gen(&self) -> u64 {
        self.write_gen
    }

    /// Bump the monotonic write generation and record `(write_gen, now_ticks)`
    /// for every region in `regions` (caller holds stripe lock).
    pub(super) fn stamp_regions(&mut self, regions: RegionRange, now_ticks: u64) {
        self.write_gen = self.write_gen.wrapping_add(1);
        let stamp = RegionStamp {
            write_gen: self.write_gen,
            last_write: now_ticks,
        };
        for r in regions.iter() {
            self.stamps.insert(r, stamp);
        }
    }

    fn ensure_unsettled_capacity(&mut self, min_len: u64) {
        if min_len > self.unsettled.len() {
            self.unsettled = Bitset::from_bytes(min_len, self.unsettled.as_bytes());
        }
    }

    /// Pin `region` as unsettled so neither `clear_idle` nor `settle` clears
    /// its dirty bit or records `clean_shutdown = 1`.
    pub(super) fn pin_unsettled(&mut self, region: RegionIdx) {
        self.ensure_unsettled_capacity(region.0.checked_add(1).expect("region index overflow"));
        self.unsettled.set(region.0);
    }

    /// Pin every region in `regions` as unsettled.
    pub(super) fn pin_unsettled_range(&mut self, regions: RegionRange) {
        if !regions.is_empty() {
            self.ensure_unsettled_capacity(regions.end.0);
            self.unsettled.set_range(regions.as_u64_range());
        }
    }

    /// Remove `region` from the unsettled pin set after recovery recomputes its
    /// parity cleanly.
    pub(super) fn clear_unsettled(&mut self, region: RegionIdx) {
        if region.0 < self.unsettled.len() {
            self.unsettled.clear(region.0);
        }
    }

    pub(super) fn is_unsettled(&self, region: RegionIdx) -> bool {
        self.unsettled.get(region.0)
    }

    pub(super) fn has_any_unsettled(&self) -> bool {
        !self.unsettled.is_empty()
    }

    pub(super) fn is_idle(&self, region: RegionIdx, now_ticks: u64, dwell_ticks: u64) -> bool {
        self.stamps
            .get(&region)
            .is_none_or(|s| now_ticks.saturating_sub(s.last_write) >= dwell_ticks)
    }

    /// Whether `region` is eligible to enter `clear_idle`'s flush pass.
    pub(super) fn is_candidate_for_clear(
        &self,
        region: RegionIdx,
        now_ticks: u64,
        dwell_ticks: u64,
    ) -> bool {
        !self.is_unsettled(region) && self.is_idle(region, now_ticks, dwell_ticks)
    }

    /// Under the per-region clear gate after flushing, verify no write touched
    /// `region` since `gen_before`, it is not pinned unsettled, and it remains
    /// idle past `dwell_ticks`.
    pub(super) fn can_clear_after_flush(
        &self,
        region: RegionIdx,
        gen_before: u64,
        now_ticks: u64,
        dwell_ticks: u64,
    ) -> bool {
        !self.is_unsettled(region)
            && self.stamps.get(&region).is_none_or(|s| {
                s.write_gen <= gen_before && now_ticks.saturating_sub(s.last_write) >= dwell_ticks
            })
    }

    /// Evict per-region tracking state after `clear_idle` clears `region` on
    /// disk so `stamps` stays bounded to active dirty regions.
    pub(super) fn on_region_cleared(&mut self, region: RegionIdx) {
        self.stamps.remove(&region);
    }

    /// Clear transient scheduling map after `settle()`, intentionally
    /// preserving `unsettled` pins.
    pub(super) fn on_settled(&mut self) {
        self.stamps.clear();
    }

    #[cfg(test)]
    pub(super) fn tracked_stamps_len(&self) -> usize {
        self.stamps.len()
    }

    #[cfg(test)]
    pub(super) fn unsettled_count(&self) -> u64 {
        self.unsettled.count_ones()
    }
}

struct ClearWaiter {
    regions: RegionRange,
    waker: Waker,
}

struct IdleClearGateState {
    /// Active in-flight guest write counts per region (`(region, count)`,
    /// invariant `count > 0`, unique regions). Pre-allocated flat storage so
    /// the write hot path performs zero heap allocations regardless of total
    /// `region_count`.
    in_flight_writes: Vec<(RegionIdx, u32)>,
    /// Regions currently executing `clear_idle_page_on_parity` (unique).
    clearing: BTreeSet<RegionIdx>,
    /// Writers waiting for `!clearing[r]` for every `r` in `regions`.
    waiters: BTreeMap<u64, ClearWaiter>,
    next_id: u64,
}

impl IdleClearGateState {
    fn new() -> Self {
        Self {
            in_flight_writes: Vec::with_capacity(16),
            clearing: BTreeSet::new(),
            waiters: BTreeMap::new(),
            next_id: 0,
        }
    }

    fn has_in_flight(&self, region: RegionIdx) -> bool {
        self.in_flight_writes.iter().any(|&(r, _)| r == region)
    }

    fn is_clearing(&self, region: RegionIdx) -> bool {
        self.clearing.contains(&region)
    }

    fn is_busy(&self, region: RegionIdx) -> bool {
        self.has_in_flight(region) || self.is_clearing(region)
    }

    fn any_clearing(&self, regions: RegionRange) -> bool {
        !self.clearing.is_empty()
            && self
                .clearing
                .range(regions.start..regions.end)
                .next()
                .is_some()
    }

    fn inc_in_flight(&mut self, regions: RegionRange) {
        for r in regions.iter() {
            if let Some((_, count)) = self.in_flight_writes.iter_mut().find(|(reg, _)| *reg == r) {
                *count = count.checked_add(1).expect("in_flight_writes overflow");
            } else {
                self.in_flight_writes.push((r, 1));
            }
        }
    }

    fn dec_in_flight(&mut self, regions: RegionRange) {
        for r in regions.iter() {
            if let Some(pos) = self.in_flight_writes.iter().position(|&(reg, _)| reg == r) {
                let count = &mut self.in_flight_writes[pos].1;
                debug_assert!(*count > 0);
                *count -= 1;
                if *count == 0 {
                    self.in_flight_writes.swap_remove(pos);
                }
            } else {
                debug_assert!(false, "in_flight_writes underflow for region {}", r.0);
            }
        }
    }

    /// Drain wakers for every parked writer whose entire `regions` range is now
    /// clear of `self.clearing`. Returns an empty `Vec` with zero allocations
    /// when no writers are parked. Callers MUST drop the `RefCell` borrow
    /// BEFORE invoking `wake()`.
    fn drain_unblocked_waiters(&mut self) -> Vec<Waker> {
        if self.waiters.is_empty() {
            return Vec::new();
        }
        let mut ready_ids = Vec::new();
        for (&id, w) in &self.waiters {
            if !self.any_clearing(w.regions) {
                ready_ids.push(id);
            }
        }
        let mut wakers = Vec::with_capacity(ready_ids.len());
        for id in ready_ids {
            if let Some(w) = self.waiters.remove(&id) {
                wakers.push(w.waker);
            }
        }
        wakers
    }
}

/// Per-region cooperative gate decoupling `clear_idle` from `RangeLockTable`.
///
/// - Guest writes call [`Self::enter_write`] before `mark_regions_dirty`:
///   waits until `!clearing[r]` for all `r` in `regions`, then atomically
///   increments `in_flight_writes[r]` via an RAII [`RegionWriteGuard`].
/// - `clear_idle` skips busy regions (`Self::is_busy`) in the candidate pass
///   and calls [`Self::try_begin_clear`] synchronously after re-checking all
///   post-flush invariants, holding `clearing[r] = true` across
///   `clear_idle_region_on_parity` via an RAII [`IdleClearGuard`] that wakes
///   unblocked writers strictly after releasing the `RefCell` borrow.
pub(super) struct IdleClearGate {
    state: RefCell<IdleClearGateState>,
}

impl IdleClearGate {
    pub(super) fn new() -> Self {
        Self {
            state: RefCell::new(IdleClearGateState::new()),
        }
    }

    /// True if `region` currently has any in-flight guest write or an active
    /// `clear_idle` clear.
    pub(super) fn is_busy(&self, region: RegionIdx) -> bool {
        self.state.borrow().is_busy(region)
    }

    /// Wait until no region in `regions` is currently being cleared, then
    /// atomically increment `in_flight_writes[r]` for every `r` in `regions`.
    /// Cancel-safe: dropping the future before acquisition removes its waiter.
    pub(super) fn enter_write(&self, regions: RegionRange) -> RegionWriteEnter<'_> {
        assert!(!regions.is_empty(), "empty clear-gate region range");
        RegionWriteEnter {
            gate: self,
            regions,
            waiter_id: None,
        }
    }

    /// Synchronously enter the clearing phase for `region` iff
    /// `in_flight_writes[region] == 0 && !clearing[region]`.
    pub(super) fn try_begin_clear(&self, region: RegionIdx) -> Option<IdleClearGuard<'_>> {
        let mut state = self.state.borrow_mut();
        if state.is_busy(region) {
            return None;
        }
        let inserted = state.clearing.insert(region);
        debug_assert!(inserted);
        Some(IdleClearGuard { gate: self, region })
    }

    #[cfg(test)]
    fn waiter_count(&self) -> usize {
        self.state.borrow().waiters.len()
    }

    #[cfg(test)]
    fn in_flight_count(&self, region: RegionIdx) -> u32 {
        self.state
            .borrow()
            .in_flight_writes
            .iter()
            .find_map(|&(r, c)| (r == region).then_some(c))
            .unwrap_or(0)
    }
}

pub(super) struct RegionWriteEnter<'a> {
    gate: &'a IdleClearGate,
    regions: RegionRange,
    waiter_id: Option<u64>,
}

impl<'a> Future for RegionWriteEnter<'a> {
    type Output = RegionWriteGuard<'a>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = &mut *self;
        let mut state = this.gate.state.borrow_mut();
        if !state.any_clearing(this.regions) {
            if let Some(id) = this.waiter_id.take() {
                state.waiters.remove(&id);
            }
            state.inc_in_flight(this.regions);
            Poll::Ready(RegionWriteGuard {
                gate: this.gate,
                regions: this.regions,
            })
        } else {
            let id = *this.waiter_id.get_or_insert_with(|| {
                let id = state.next_id;
                state.next_id = state
                    .next_id
                    .checked_add(1)
                    .expect("clear gate waiter id overflow");
                id
            });
            state.waiters.insert(
                id,
                ClearWaiter {
                    regions: this.regions,
                    waker: cx.waker().clone(),
                },
            );
            Poll::Pending
        }
    }
}

impl Drop for RegionWriteEnter<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.waiter_id.take() {
            self.gate.state.borrow_mut().waiters.remove(&id);
        }
    }
}

/// RAII hold decrementing `in_flight_writes[r]` for all `r` in `regions` on drop.
pub(super) struct RegionWriteGuard<'a> {
    gate: &'a IdleClearGate,
    regions: RegionRange,
}

impl RegionWriteGuard<'_> {
    pub(super) fn regions(&self) -> RegionRange {
        self.regions
    }
}

impl Drop for RegionWriteGuard<'_> {
    fn drop(&mut self) {
        self.gate.state.borrow_mut().dec_in_flight(self.regions);
    }
}

/// RAII hold clearing `clearing[region]` on drop and waking any unblocked
/// writers strictly after releasing the `RefCell` borrow.
pub(super) struct IdleClearGuard<'a> {
    gate: &'a IdleClearGate,
    region: RegionIdx,
}

impl Drop for IdleClearGuard<'_> {
    fn drop(&mut self) {
        let to_wake = {
            let mut state = self.gate.state.borrow_mut();
            let removed = state.clearing.remove(&self.region);
            debug_assert!(
                removed,
                "clearing region {} missing on guard drop",
                self.region.0
            );
            state.drain_unblocked_waiters()
        };
        for waker in to_wake {
            waker.wake();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::sync::test_helpers::{WakeCb, counting_waker, set_slot_callbacks, slot_waker};

    fn rr(start: u64, end: u64) -> RegionRange {
        RegionRange::new(RegionIdx(start), RegionIdx(end))
    }

    #[test]
    fn idle_clear_gate_serializes_clear_and_writes_cancel_safe_and_reentrant_safe() {
        let gate = IdleClearGate::new();

        // 1. Concurrent writes to the same region increment/decrement in_flight_writes
        //    and cause `try_begin_clear` to skip the region.
        let mut w1 = Box::pin(gate.enter_write(rr(1, 3)));
        let mut w2 = Box::pin(gate.enter_write(rr(2, 4)));
        let gw1 = match w1.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("uncontended enter_write must succeed"),
        };
        let gw2 = match w2.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("concurrent enter_write must succeed"),
        };
        assert_eq!(gate.in_flight_count(RegionIdx(1)), 1);
        assert_eq!(gate.in_flight_count(RegionIdx(2)), 2);
        assert_eq!(gate.in_flight_count(RegionIdx(3)), 1);
        assert!(gate.is_busy(RegionIdx(2)));
        assert!(gate.try_begin_clear(RegionIdx(2)).is_none());
        // Disjoint region 0 can clear concurrently.
        let gc0 = gate
            .try_begin_clear(RegionIdx(0))
            .expect("region 0 is idle");
        assert!(gate.is_busy(RegionIdx(0)));
        assert!(gate.try_begin_clear(RegionIdx(0)).is_none());
        drop(gc0);
        assert!(!gate.is_busy(RegionIdx(0)));
        drop(gw1);
        drop(gw2);
        assert_eq!(gate.in_flight_count(RegionIdx(2)), 0);

        // 2. While clearing[1] and clearing[2] are active, a multi-region writer
        //    on 1..3 waits until BOTH finish; cancelling a parked writer cleans up.
        let gc1 = gate.try_begin_clear(RegionIdx(1)).expect("begin clear 1");
        let gc2 = gate.try_begin_clear(RegionIdx(2)).expect("begin clear 2");

        let wakes_span = Arc::new(AtomicUsize::new(0));
        let w_span = counting_waker(Arc::clone(&wakes_span));
        let mut span_fut = Box::pin(gate.enter_write(rr(1, 3)));
        assert!(
            span_fut
                .as_mut()
                .poll(&mut Context::from_waker(&w_span))
                .is_pending()
        );

        let mut cancelled_fut = Box::pin(gate.enter_write(rr(1, 2)));
        assert!(
            cancelled_fut
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        assert_eq!(gate.waiter_count(), 2);
        drop(cancelled_fut);
        assert_eq!(gate.waiter_count(), 1);

        // Dropping gc1 leaves clearing[2] active -> span_fut stays parked.
        drop(gc1);
        assert_eq!(wakes_span.load(Ordering::SeqCst), 0);
        assert_eq!(gate.waiter_count(), 1);

        // Dropping gc2 unblocks span_fut.
        drop(gc2);
        assert_eq!(wakes_span.load(Ordering::SeqCst), 1);
        assert_eq!(gate.waiter_count(), 0);
        let g_span = match span_fut.as_mut().poll(&mut Context::from_waker(&w_span)) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("span writer must acquire after both clears finish"),
        };
        assert_eq!(gate.in_flight_count(RegionIdx(1)), 1);
        assert_eq!(gate.in_flight_count(RegionIdx(2)), 1);
        drop(g_span);
        assert_eq!(gate.in_flight_count(RegionIdx(1)), 0);
        assert_eq!(gate.in_flight_count(RegionIdx(2)), 0);

        // 3. Re-entrant waker inside IdleClearGuard::drop acquires without RefCell panic.
        let gate: &'static IdleClearGate = Box::leak(Box::new(IdleClearGate::new()));
        let gc = gate.try_begin_clear(RegionIdx(5)).expect("begin clear 5");
        let mut wf = Box::pin(gate.enter_write(rr(5, 6)));
        let ws = slot_waker(0);
        assert!(wf.as_mut().poll(&mut Context::from_waker(&ws)).is_pending());
        let acquired = Arc::new(AtomicUsize::new(0));
        let acquired_cb = Arc::clone(&acquired);
        let cb: WakeCb = Box::new(move || {
            let g = match wf.as_mut().poll(&mut Context::from_waker(&ws)) {
                Poll::Ready(g) => g,
                Poll::Pending => panic!("inline wake must acquire enter_write"),
            };
            assert_eq!(gate.in_flight_count(RegionIdx(5)), 1);
            assert!(gate.try_begin_clear(RegionIdx(5)).is_none());
            acquired_cb.fetch_add(1, Ordering::SeqCst);
            drop(g);
        });
        set_slot_callbacks(vec![Some(cb)]);
        drop(gc);
        assert_eq!(acquired.load(Ordering::SeqCst), 1);
        assert_eq!(gate.in_flight_count(RegionIdx(5)), 0);
        assert_eq!(gate.waiter_count(), 0);
    }

    #[test]
    fn stamp_clear_and_settle_keep_maps_bounded_and_preserve_unsettled() {
        let mut tracker = RegionDirtyTracker::new(4);
        assert_eq!(tracker.current_write_gen(), 0);
        assert_eq!(tracker.tracked_stamps_len(), 0);
        assert!(!tracker.has_any_unsettled());

        tracker.stamp_regions(rr(0, 3), 100);
        assert_eq!(tracker.current_write_gen(), 1);
        assert_eq!(tracker.tracked_stamps_len(), 3);
        assert!(!tracker.is_idle(RegionIdx(0), 105, 10));
        assert!(tracker.is_idle(RegionIdx(0), 110, 10));
        assert!(tracker.is_candidate_for_clear(RegionIdx(0), 110, 10));

        // Simulate a write overlapping a flush (`gen_before == 1` -> stamp -> gen 2).
        let gen_before = tracker.current_write_gen();
        tracker.stamp_regions(rr(1, 2), 110);
        assert!(!tracker.can_clear_after_flush(RegionIdx(1), gen_before, 110, 0));
        assert!(tracker.can_clear_after_flush(RegionIdx(0), gen_before, 110, 10));

        // Evicting region 0 removes its stamp entry.
        tracker.on_region_cleared(RegionIdx(0));
        assert_eq!(tracker.tracked_stamps_len(), 2);

        // Pinning unsettled blocks clear and survives `on_settled`, even when
        // growing past the initial `region_count`.
        tracker.pin_unsettled(RegionIdx(1));
        tracker.pin_unsettled_range(rr(6, 8));
        assert!(tracker.has_any_unsettled());
        assert_eq!(tracker.unsettled_count(), 3);
        assert!(!tracker.is_candidate_for_clear(RegionIdx(1), 1000, 0));
        assert!(!tracker.can_clear_after_flush(RegionIdx(1), 999, 1000, 0));
        assert!(tracker.is_unsettled(RegionIdx(6)));
        assert!(tracker.is_unsettled(RegionIdx(7)));
        assert!(!tracker.is_unsettled(RegionIdx(5)));

        tracker.on_settled();
        assert_eq!(tracker.tracked_stamps_len(), 0);
        assert!(tracker.has_any_unsettled());
        assert_eq!(tracker.unsettled_count(), 3);

        // Clearing unsettled pins (including out-of-range no-op) unblocks.
        tracker.clear_unsettled(RegionIdx(999));
        tracker.clear_unsettled(RegionIdx(1));
        tracker.clear_unsettled(RegionIdx(6));
        tracker.clear_unsettled(RegionIdx(7));
        assert!(!tracker.has_any_unsettled());
        assert_eq!(tracker.unsettled_count(), 0);
    }
}
