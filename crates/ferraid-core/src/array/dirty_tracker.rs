//! Per-region write-generation, dwell-timestamp, and unsettled-parity tracker.
//!
//! Encapsulates the invariants that previously spanned four separate fields on
//! `ArrayCore`:
//! - Clearing or settling a region evicts it from BOTH `last_write` and
//!   `region_write_gen`, keeping map size bounded to active dirty regions.
//! - Unsettled regions (from transient parity write errors or unrecoverable
//!   degraded-recovery regions) survive `on_settled()` and block both
//!   `clear_idle` and `set_clean_shutdown` until recovery clears them.
//! - `unsettled` is stored as a dense [`Bitset`] that grows automatically if a
//!   replacement parity intent log covers more regions than at boot.

use std::collections::BTreeMap;
use std::ops::Range;

use crate::bitset::Bitset;

pub(super) struct RegionDirtyTracker {
    write_gen: u64,
    region_write_gen: BTreeMap<u64, u64>,
    last_write: BTreeMap<u64, u64>,
    unsettled: Bitset,
}

impl RegionDirtyTracker {
    pub(super) fn new(region_count: u64) -> Self {
        Self {
            write_gen: 0,
            region_write_gen: BTreeMap::new(),
            last_write: BTreeMap::new(),
            unsettled: Bitset::new(region_count),
        }
    }

    pub(super) fn current_write_gen(&self) -> u64 {
        self.write_gen
    }

    /// Bump the monotonic write generation and record `write_gen` and
    /// `now_ticks` for every region in `regions` (caller holds stripe lock).
    pub(super) fn stamp_regions(&mut self, regions: Range<u64>, now_ticks: u64) {
        self.write_gen = self.write_gen.wrapping_add(1);
        let wgen = self.write_gen;
        for r in regions {
            self.region_write_gen.insert(r, wgen);
            self.last_write.insert(r, now_ticks);
        }
    }

    fn ensure_unsettled_capacity(&mut self, min_len: u64) {
        if min_len > self.unsettled.len() {
            self.unsettled = Bitset::from_bytes(min_len, self.unsettled.as_bytes());
        }
    }

    /// Pin `region` as unsettled so neither `clear_idle` nor `settle` clears
    /// its dirty bit or records `clean_shutdown = 1`.
    pub(super) fn pin_unsettled(&mut self, region: u64) {
        self.ensure_unsettled_capacity(region.checked_add(1).expect("region index overflow"));
        self.unsettled.set(region);
    }

    /// Pin every region in `regions` as unsettled.
    pub(super) fn pin_unsettled_range(&mut self, regions: Range<u64>) {
        if regions.start < regions.end {
            self.ensure_unsettled_capacity(regions.end);
            self.unsettled.set_range(regions);
        }
    }

    /// Remove `region` from the unsettled pin set after recovery recomputes its
    /// parity cleanly.
    pub(super) fn clear_unsettled(&mut self, region: u64) {
        if region < self.unsettled.len() {
            self.unsettled.clear(region);
        }
    }

    pub(super) fn is_unsettled(&self, region: u64) -> bool {
        self.unsettled.get(region)
    }

    pub(super) fn has_any_unsettled(&self) -> bool {
        !self.unsettled.is_empty()
    }

    pub(super) fn is_idle(&self, region: u64, now_ticks: u64, dwell_ticks: u64) -> bool {
        self.last_write
            .get(&region)
            .is_none_or(|&t| now_ticks.saturating_sub(t) >= dwell_ticks)
    }

    /// Whether `region` is eligible to enter `clear_idle`'s flush pass.
    pub(super) fn is_candidate_for_clear(
        &self,
        region: u64,
        now_ticks: u64,
        dwell_ticks: u64,
    ) -> bool {
        !self.is_unsettled(region) && self.is_idle(region, now_ticks, dwell_ticks)
    }

    /// Under the region's stripe lock after flushing, verify no write touched
    /// `region` since `gen_before`, it is not pinned unsettled, and it remains
    /// idle past `dwell_ticks`.
    pub(super) fn can_clear_after_flush(
        &self,
        region: u64,
        gen_before: u64,
        now_ticks: u64,
        dwell_ticks: u64,
    ) -> bool {
        !self.is_unsettled(region)
            && !self
                .region_write_gen
                .get(&region)
                .is_some_and(|&g| g > gen_before)
            && self.is_idle(region, now_ticks, dwell_ticks)
    }

    /// Evict per-region tracking state after `clear_idle` clears `region` on
    /// disk so `region_write_gen` and `last_write` stay bounded.
    pub(super) fn on_region_cleared(&mut self, region: u64) {
        self.last_write.remove(&region);
        self.region_write_gen.remove(&region);
    }

    /// Clear transient scheduling maps after `settle()`, intentionally
    /// preserving `unsettled` pins.
    pub(super) fn on_settled(&mut self) {
        self.last_write.clear();
        self.region_write_gen.clear();
    }

    #[cfg(test)]
    pub(super) fn tracked_write_gen_len(&self) -> usize {
        self.region_write_gen.len()
    }

    #[cfg(test)]
    pub(super) fn tracked_last_write_len(&self) -> usize {
        self.last_write.len()
    }

    #[cfg(test)]
    pub(super) fn unsettled_count(&self) -> u64 {
        self.unsettled.count_ones()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamp_clear_and_settle_keep_maps_bounded_and_preserve_unsettled() {
        let mut tracker = RegionDirtyTracker::new(4);
        assert_eq!(tracker.current_write_gen(), 0);
        assert_eq!(tracker.tracked_write_gen_len(), 0);
        assert_eq!(tracker.tracked_last_write_len(), 0);
        assert!(!tracker.has_any_unsettled());

        tracker.stamp_regions(0..3, 100);
        assert_eq!(tracker.current_write_gen(), 1);
        assert_eq!(tracker.tracked_write_gen_len(), 3);
        assert_eq!(tracker.tracked_last_write_len(), 3);
        assert!(!tracker.is_idle(0, 105, 10));
        assert!(tracker.is_idle(0, 110, 10));
        assert!(tracker.is_candidate_for_clear(0, 110, 10));

        // Simulate a write overlapping a flush (`gen_before == 1` -> stamp -> gen 2).
        let gen_before = tracker.current_write_gen();
        tracker.stamp_regions(1..2, 110);
        assert!(!tracker.can_clear_after_flush(1, gen_before, 110, 0));
        assert!(tracker.can_clear_after_flush(0, gen_before, 110, 10));

        // Evicting region 0 removes it from BOTH maps.
        tracker.on_region_cleared(0);
        assert_eq!(tracker.tracked_write_gen_len(), 2);
        assert_eq!(tracker.tracked_last_write_len(), 2);

        // Pinning unsettled blocks clear and survives `on_settled`, even when
        // growing past the initial `region_count`.
        tracker.pin_unsettled(1);
        tracker.pin_unsettled_range(6..8);
        assert!(tracker.has_any_unsettled());
        assert_eq!(tracker.unsettled_count(), 3);
        assert!(!tracker.is_candidate_for_clear(1, 1000, 0));
        assert!(!tracker.can_clear_after_flush(1, 999, 1000, 0));
        assert!(tracker.is_unsettled(6));
        assert!(tracker.is_unsettled(7));
        assert!(!tracker.is_unsettled(5));

        tracker.on_settled();
        assert_eq!(tracker.tracked_write_gen_len(), 0);
        assert_eq!(tracker.tracked_last_write_len(), 0);
        assert!(tracker.has_any_unsettled());
        assert_eq!(tracker.unsettled_count(), 3);

        // Clearing unsettled pins (including out-of-range no-op) unblocks.
        tracker.clear_unsettled(999);
        tracker.clear_unsettled(1);
        tracker.clear_unsettled(6);
        tracker.clear_unsettled(7);
        assert!(!tracker.has_any_unsettled());
        assert_eq!(tracker.unsettled_count(), 0);
    }
}
