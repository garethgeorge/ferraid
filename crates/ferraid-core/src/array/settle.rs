//! Durability barriers (`flush`, `flush_all`), clean-shutdown / recovery
//! intent-log settlement (`settle*`), and dwell-based lazy idle clearing
//! (`clear_idle*`) for [`ArrayCore`].

use crate::bitset::Bitset;
use crate::blockdev::{BlockDev, DevError};
use crate::intent::{IntentError, REGIONS_PER_PAGE};
use crate::layout::RegionIdx;
use crate::sync::join::{join2, opt_future};

use super::flush_proof::{AllWritableFlushedProof, ParityFlushedProof};
use super::{ArrayCore, ArrayError, DiskHealth, VdevIdx};

impl<D: BlockDev> ArrayCore<D> {
    /// Durability barrier for vdev: everything acked on it before this call
    /// survives a crash once this returns.
    ///
    /// Flushes `vdev` (when `Healthy` or `Rebuilding`) concurrently with all
    /// writable parity disks. If `vdev` is `Failed`/`Absent` (or fails fatally
    /// during flush), succeeds iff parity flush succeeded and surviving
    /// healthy parities still cover all non-healthy data disks.
    pub async fn flush(&self, vdev: usize) -> Result<(), ArrayError> {
        let disk = self
            .data
            .get(VdevIdx(vdev))
            .ok_or(ArrayError::NoSuchDevice)?;
        if disk.is_clearing_or_failed() {
            return Err(ArrayError::InvalidRequest);
        }
        if !disk.healthy() && !self.can_cover_missing_data() {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        let data_lease = disk.as_writable();
        let (data_res, parity_res) = join2(
            opt_future(data_lease.map(|l| l.flush())),
            self.join_writable_parity(|_, p| p.flush()),
        )
        .await;
        // Transient data flush error always propagates (disk stayed live with
        // unflushed volatile cache). Fatal data flush error already self-marked
        // `disk` Failed and fails over seamlessly if healthy parity still
        // covers `missing_data`.
        let mut fatal_data_err: Option<DevError> = None;
        if let Some(Err(e)) = data_res {
            if !e.is_fatal() {
                return Err(e.into());
            }
            fatal_data_err = Some(e);
        }
        parity_res?;
        if !disk.healthy() && !self.can_cover_missing_data() {
            return Err(fatal_data_err.unwrap_or(DevError::Dead).into());
        }
        // The intent log is deliberately NOT touched here: dirty regions are
        // recovery's problem by construction, and guest fsyncs must not pay
        // for metadata IO.
        Ok(())
    }

    /// Flush every writable data disk and every writable parity disk
    /// (including active rebuilding members).
    pub async fn flush_all(&self) -> Result<(), ArrayError> {
        let _ = self.flush_all_writable().await?;
        Ok(())
    }

    /// True if any `Failed` or `Absent` data member accepted writes during this
    /// boot that were never confirmed durable by `flush()`.
    ///
    /// Explicitly checks `Failed | Absent` (never `Clearing` / `ClearingFailed`)
    /// so `clear_idle()` and `settle()` are never frozen during an online clear.
    pub(super) fn has_unflushed_failed_data(&self) -> bool {
        self.data.iter().any(|d| {
            matches!(d.health(), DiskHealth::Failed | DiskHealth::Absent)
                && d.has_unflushed_writes()
        })
    }

    /// Shared parity-log settlement engine invoked strictly after a flush proof
    /// (`AllWritableFlushedProof` or `ParityFlushedProof`) has been minted.
    ///
    /// - Only iterates strictly-healthy, non-degraded parity members
    ///   (`healthy_parity()`), so `Rebuilding` and `intent_degraded` logs keep
    ///   their dirty bits intact.
    /// - Clears dirty regions satisfying `!tracker.is_unsettled(r) && should_clear(r)`.
    /// - Records `clean_shutdown = 1` ONLY when the parity log is still
    ///   non-degraded after clearing, zero unsettled regions exist, AND its own
    ///   dirty bitmap is now completely empty.
    async fn settle_logs_inner(
        &self,
        mut should_clear: impl FnMut(u64) -> bool,
    ) -> Result<(), ArrayError> {
        if self.has_unflushed_failed_data() {
            return Ok(());
        }
        for p in self.healthy_parity() {
            if p.has_dirty_regions() {
                let to_clear: Vec<u64> = {
                    let tracker = self.dirty.borrow();
                    p.dirty_regions()
                        .into_iter()
                        .filter(|&r| !tracker.is_unsettled(RegionIdx(r)) && should_clear(r))
                        .collect()
                };
                if !to_clear.is_empty() {
                    match p.clear_dirty(&to_clear).await {
                        Ok(()) => {}
                        Err(IntentError::Dev(e)) if e.is_fatal() => continue,
                        Err(e) => return Err(e.into()),
                    }
                }
            }
            if !p.intent_degraded()
                && !self.dirty.borrow().has_any_unsettled()
                && !p.has_dirty_regions()
            {
                match p.set_clean_shutdown().await {
                    Ok(()) => {}
                    Err(IntentError::Dev(e)) if e.is_fatal() => continue,
                    Err(e) => return Err(e.into()),
                }
            }
        }
        Ok(())
    }

    /// The SECOND half of the settlement invariant (clean-shutdown path): clear
    /// every non-unsettled dirty bit and record `clean_shutdown = 1` strictly
    /// after [`Self::flush_all_writable`] mints [`AllWritableFlushedProof`].
    async fn settle_parity_logs(&self, _proof: AllWritableFlushedProof) -> Result<(), ArrayError> {
        self.settle_logs_inner(|_| true).await
    }

    /// Recovery settlement: strictly after [`Self::flush_writable_parity`]
    /// mints [`ParityFlushedProof`], clear ONLY dirty regions present in the
    /// positive `recovered_clean` allowlist (and not pinned unsettled in
    /// [`super::dirty_tracker::RegionDirtyTracker`]). Unrecoverable regions
    /// stay dirty on disk with `!was_clean_shutdown()`.
    pub(super) async fn settle_recovered_parity_logs(
        &self,
        _proof: ParityFlushedProof,
        recovered_clean: &Bitset,
    ) -> Result<(), ArrayError> {
        self.settle_logs_inner(|r| recovered_clean.get(r)).await?;
        let mut tracker = self.dirty.borrow_mut();
        for r in recovered_clean.ones() {
            let region = RegionIdx(r);
            if !tracker.is_unsettled(region) {
                tracker.on_region_cleared(region);
            }
        }
        Ok(())
    }

    /// Full settle for clean shutdown: flush every device, then clear every
    /// strictly-healthy parity member's log and record its clean shutdown (the
    /// flush-first/clear-last invariant — see `flush_all_writable`).
    /// Refuses while crash recovery is active so unvisited dirty regions are
    /// never cleared or marked cleanly shut down.
    /// The caller guarantees quiescence (no in-flight writes).
    pub async fn settle(&self) -> Result<(), ArrayError> {
        if self.recovery.is_active() {
            return Err(ArrayError::Geometry("recovery in progress"));
        }
        let proof = self.flush_all_writable().await?;
        if self.recovery.is_active() {
            return Err(ArrayError::Geometry("recovery in progress"));
        }
        self.settle_parity_logs(proof).await?;
        self.dirty.borrow_mut().on_settled();
        Ok(())
    }

    /// Clear one bitmap page's eligible regions (`page_regions`, all sharing
    /// `r / REGIONS_PER_PAGE`) across eligible parity intent logs strictly
    /// after [`Self::flush_all_writable`] minted `_proof`.
    ///
    /// Issues at most one `p.clear_dirty(&p_batch)` call (one bitmap page
    /// write and one flush) per eligible parity disk for the entire page
    /// batch. Marks `cleared_flags[i] = true` for each region cleared on at
    /// least one non-degraded parity and returns `Ok(cleared_count)` only when
    /// zero parities returned a transient/non-fatal error; on any transient
    /// error returns `Err` immediately so the caller leaves all regions in the
    /// page batch eligible in [`super::dirty_tracker::RegionDirtyTracker`].
    async fn clear_idle_page_on_parity(
        &self,
        _proof: &AllWritableFlushedProof,
        page_regions: &[RegionIdx],
        cleared_flags: &mut [bool],
        p_batch: &mut Vec<u64>,
        p_indices: &mut Vec<usize>,
    ) -> Result<u64, ArrayError> {
        debug_assert_eq!(page_regions.len(), cleared_flags.len());
        cleared_flags.fill(false);

        #[cfg(not(feature = "canary-rebuilding-parity-clear"))]
        let parity_iter = self.healthy_parity();
        // CANARY: clears dirty bits on Rebuilding parity disks as well as
        // strictly healthy ones. Never ships enabled.
        #[cfg(feature = "canary-rebuilding-parity-clear")]
        let parity_iter = self.writable_parity();

        for p in parity_iter {
            if p.intent_degraded() {
                continue;
            }
            p_batch.clear();
            p_indices.clear();
            for (idx, &r) in page_regions.iter().enumerate() {
                if p.is_dirty(r.0) {
                    p_batch.push(r.0);
                    p_indices.push(idx);
                }
            }
            if p_batch.is_empty() {
                continue;
            }
            match p.clear_dirty(p_batch).await {
                Ok(()) => {
                    if !p.intent_degraded() {
                        for &idx in p_indices.iter() {
                            cleared_flags[idx] = true;
                        }
                    }
                }
                // Already recorded error + marked Failed by ParityDiskManager.
                Err(IntentError::Dev(e)) if e.is_fatal() => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(cleared_flags.iter().filter(|&&c| c).count() as u64)
    }

    /// Dwell-based lazy clearing: durably clear regions that have been
    /// write-idle for at least `dwell_ticks` on strictly-healthy parity disks.
    /// `now_ticks` is caller-injected logical time (the daemon passes a
    /// monotonic millisecond clock from its periodic tick; the sim passes
    /// whatever it likes — no wall clock in this crate); it also refreshes the
    /// clock used to stamp writes. Bounds crash-recovery cost on long-running
    /// arrays without paying intent IO on the hot path. Returns the number of
    /// regions cleared.
    ///
    /// Ordering per bitmap page (the settle rule, made concurrent-safe without
    /// full-region stripe locks): snapshot `write_gen` and flush data + parity
    /// FIRST (once, for the whole batch), skipping busy regions
    /// (`in_flight_writes[r] > 0 || clearing[r]`) in the candidate pass; then
    /// group candidates by bitmap page (`r / REGIONS_PER_PAGE`), synchronously
    /// re-check `recovery.is_active()`, `has_unflushed_failed_data()`,
    /// `can_clear_after_flush(...)`, and acquire non-blocking RAII
    /// `IdleClearGuard`s via `try_begin_clear(r)` for all still-eligible
    /// regions in that page before calling `clear_idle_page_on_parity` (1
    /// bitmap write + 1 flush per parity disk per page). A torn clear merely
    /// re-runs recovery for that region — the safe direction.
    pub async fn clear_idle(&self, now_ticks: u64, dwell_ticks: u64) -> Result<u64, ArrayError> {
        if self.recovery.is_active() {
            return Err(ArrayError::Geometry("recovery in progress"));
        }
        if self.has_unflushed_failed_data() {
            return Ok(0);
        }
        self.now_ticks.set(now_ticks);
        let now = now_ticks;

        // Snapshot write generation BEFORE flushing so any write whose data
        // could land during/after `flush_all_writable` is unconditionally
        // detected synchronously before setting `clearing[r] = true` below
        // (even if `dwell_ticks == 0`).
        let gen_before = self.dirty.borrow().current_write_gen();

        // Candidate pass (no locks): dirty on any strictly-HEALTHY parity log,
        // no in-flight write or active clear on the region, not pinned
        // unsettled, and idle past the dwell. `Bitset::ones()` yields strictly
        // ascending indices, so regions sharing a bitmap page are contiguous.
        let candidates: Vec<RegionIdx> = {
            let tracker = self.dirty.borrow();
            #[cfg(not(feature = "canary-rebuilding-parity-clear"))]
            let dirty = self.healthy_dirty_region_union();
            // CANARY: includes Rebuilding parity disks in the candidate pass so
            // `clear_idle` strips un-rebuilt dirty bits before rebuild finishes.
            // Never ships enabled.
            #[cfg(feature = "canary-rebuilding-parity-clear")]
            let dirty = self.dirty_region_union();
            dirty
                .ones()
                .map(RegionIdx)
                .filter(|&r| {
                    !self.idle_clear_gate.is_busy(r)
                        && tracker.is_candidate_for_clear(r, now, dwell_ticks)
                })
                .collect()
        };
        if candidates.is_empty() {
            return Ok(0);
        }

        // One whole-device flush pass covers every candidate's data+parity
        // (flush-first half of the settlement invariant).
        // CANARY: skips the flush so the fuzz harness proves it catches a
        // `clear_idle` write hole. Never ships enabled.
        #[cfg(not(feature = "canary-clear-idle-no-flush"))]
        let proof = self.flush_all_writable().await?;
        #[cfg(feature = "canary-clear-idle-no-flush")]
        let proof = self.canary_skip_all_writable_flush();

        if self.recovery.is_active() {
            return Err(ArrayError::Geometry("recovery in progress"));
        }
        if self.has_unflushed_failed_data() {
            return Ok(0);
        }

        let mut cleared = 0u64;
        let mut page_regions = Vec::new();
        let mut clear_guards = Vec::new();
        let mut cleared_flags = Vec::new();
        let mut p_batch = Vec::new();
        let mut p_indices = Vec::new();

        for page_candidates in
            candidates.chunk_by(|a, b| a.0 / REGIONS_PER_PAGE == b.0 / REGIONS_PER_PAGE)
        {
            // Re-check all preconditions synchronously (zero `.await` between
            // checks and acquiring `clear_guards`): skip if recovery started,
            // unflushed failed data appeared, any write touched or pinned `r`
            // since `gen_before`, or any write/clear is active on `r`.
            if self.recovery.is_active() {
                return Err(ArrayError::Geometry("recovery in progress"));
            }
            if self.has_unflushed_failed_data() {
                return Ok(cleared);
            }

            page_regions.clear();
            clear_guards.clear();
            {
                let tracker = self.dirty.borrow();
                for &r in page_candidates {
                    if !tracker.can_clear_after_flush(r, gen_before, now, dwell_ticks) {
                        continue;
                    }
                    if let Some(guard) = self.idle_clear_gate.try_begin_clear(r) {
                        page_regions.push(r);
                        clear_guards.push(guard);
                    }
                }
            }
            if page_regions.is_empty() {
                continue;
            }

            cleared_flags.resize(page_regions.len(), false);
            let cleared_in_page = self
                .clear_idle_page_on_parity(
                    &proof,
                    &page_regions,
                    &mut cleared_flags,
                    &mut p_batch,
                    &mut p_indices,
                )
                .await?;
            if cleared_in_page > 0 {
                let mut tracker = self.dirty.borrow_mut();
                for (&r, &was_cleared) in page_regions.iter().zip(cleared_flags.iter()) {
                    if was_cleared {
                        tracker.on_region_cleared(r);
                    }
                }
                cleared += cleared_in_page;
            }
            // Drop all clear guards strictly AFTER evicting stamps and
            // releasing `self.dirty.borrow_mut()` so parked writers wake with
            // zero `RefCell` borrows held.
            clear_guards.clear();
        }
        Ok(cleared)
    }
}
