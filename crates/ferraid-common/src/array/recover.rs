//! Crash recovery: recompute parity for every dirty region (the union of all
//! writable parity logs), trusting the data disks, then clear the logs. Also
//! performs a fresh array's initial parity sync. Run to completion before any
//! guest IO. Resumable via `recover_step`; state in `ArrayCore::recover_state`.

use crate::bitset::Bitset;
use crate::blockdev::{AlignedBuf, BlockDev};

use super::{ArrayCore, ArrayError};

/// In-flight recovery bookkeeping (see [`ArrayCore::recover_step`]).
pub(super) struct RecoverState {
    /// The dirty union snapshot at start, kept DENSE (1 bit/region — never
    /// materialize the indices: a fresh all-dirty 20 TB array would cost
    /// 8 bytes per region as a list). Each step re-scans `.ones()` from
    /// `next_region`; the scan is a linear pass over a few KiB of bytes.
    work: Bitset,
    /// The next region index to process (scan cursor into `work`).
    next_region: u64,
    /// Regions recomputed so far.
    regions_done: u64,
    regions_total: u64,
    granules_rewritten: u64,
}

/// Progress of an in-flight recovery (see [`ArrayCore::recover_step`]).
#[derive(Debug, Clone, Copy)]
pub struct RecoveryProgress {
    pub regions_done: u64,
    pub regions_total: u64,
    pub granules_rewritten: u64,
    /// True only for the trivial "clean shutdown, nothing to do" outcome.
    pub was_clean: bool,
    pub done: bool,
}

/// Outcome of [`ArrayCore::recover`].
#[derive(Debug, Clone, Copy)]
pub struct RecoveryReport {
    pub was_clean: bool,
    pub regions_recovered: u64,
    pub granules_rewritten: u64,
}

impl<D: BlockDev, M: BlockDev> ArrayCore<D, M> {
    /// Crash recovery, run once after assembly and before serving IO —
    /// convenience wrapper that drives [`Self::recover_step`] to completion.
    pub async fn recover(&self) -> Result<RecoveryReport, ArrayError> {
        loop {
            let p = self.recover_step(64).await?;
            if p.done {
                return Ok(RecoveryReport {
                    was_clean: p.was_clean,
                    regions_recovered: p.regions_total,
                    granules_rewritten: p.granules_rewritten,
                });
            }
        }
    }

    /// Advance crash recovery by up to `max_regions` dirty regions.
    /// Resumable and executor-agnostic, like `scrub_step`/`rebuild_step`,
    /// so a caller can surface progress while recovery runs; drive it with
    /// a single task, before any guest IO is served.
    ///
    /// The work list is the RAM-level UNION of every writable parity
    /// member's own dirty list (divergent per-disk bitmaps are normal —
    /// torn marks/clears — and union-recompute is wasteful at worst, never
    /// wrong). For every region in it: recompute parity from the durable
    /// data disk contents and rewrite every writable parity member; once
    /// the whole list is processed, flush parity, then each log clears its
    /// own bits and records its own clean shutdown. Data disks are never
    /// modified — whatever data landed before the crash is the truth;
    /// parity is rebuilt to match it. Idempotent: a crash during recovery
    /// leaves the regions dirty and the next recovery redoes them (the
    /// clears happen only after every region is recomputed, so partial
    /// progress never narrows a future run's work list). This same path
    /// performs the initial parity sync of a fresh array (the formatter
    /// marks every region dirty at create).
    ///
    /// Failure policy: a fatal PARITY-disk error degrades and continues
    /// (the member marks itself Failed and is skipped from then on;
    /// recovery completes on the survivors — one flaky parity disk must
    /// never wedge array start). A fatal DATA-disk read error aborts with
    /// the disk marked Failed: data is ground truth and correct parity
    /// cannot be recomputed without it.
    // Shared intent borrows across awaits: see the `intent` field docs on
    // `ParityDiskManager`.
    #[allow(clippy::await_holding_refcell_ref)]
    pub async fn recover_step(&self, max_regions: u64) -> Result<RecoveryProgress, ArrayError> {
        // First call: snapshot the dirty union as the (dense) work list.
        if self.recover_state.borrow().is_none() {
            let dirty = self.dirty_region_union();
            let all_clean = self.writable_parity().all(|p| p.was_clean_shutdown());
            if all_clean && dirty.is_empty() {
                return Ok(RecoveryProgress {
                    regions_done: 0,
                    regions_total: 0,
                    granules_rewritten: 0,
                    was_clean: true,
                    done: true,
                });
            }
            let regions_total = dirty.count_ones();
            *self.recover_state.borrow_mut() = Some(RecoverState {
                work: dirty,
                next_region: 0,
                regions_done: 0,
                regions_total,
                granules_rewritten: 0,
            });
        }

        // This step's batch: the next `max_regions` set bits at/after the
        // scan cursor (a bounded, step-sized materialization only).
        let (batch, regions_total, mut regions_done, mut granules_rewritten) = {
            let st = self.recover_state.borrow();
            let st = st.as_ref().expect("state initialized above");
            let batch: Vec<u64> = st
                .work
                .ones()
                .filter(|&r| r >= st.next_region)
                .take(max_regions as usize)
                .collect();
            (
                batch,
                st.regions_total,
                st.regions_done,
                st.granules_rewritten,
            )
        };

        let g = self.layout.granule_size();
        let gsize = g as usize;
        let n_data = self.data.len();
        let mut shards: Vec<AlignedBuf> = (0..n_data).map(|_| AlignedBuf::new(gsize)).collect();
        let mut parity_out: Vec<AlignedBuf> = (0..self.parity.len())
            .map(|_| AlignedBuf::new(gsize))
            .collect();

        for &region in &batch {
            let rstart = region * self.layout.region_size();
            let rend = (rstart + self.layout.region_size()).min(self.parity_cover);
            let mut gstart = rstart;
            while gstart < rend {
                // Rebuild the codeword at this granule position from data.
                // A fatal DATA-disk read error aborts recovery (the disk
                // marked itself Failed): data is ground truth and parity
                // cannot be recomputed without it.
                self.read_data_codeword(gstart, &mut shards).await?;
                self.encode_parity(&shards, &mut parity_out)?;
                // PARITY failure policy: degrade-and-continue. A fatal
                // write error marks that member Failed (self-marked) and
                // recovery keeps going on the survivors — the failed member
                // is skipped at every later granule and at the settle below.
                // Wedging array start on one flaky parity disk would be
                // unacceptable when the guest write path deliberately
                // survives parity loss the same way.
                self.for_each_writable_parity(async |j, p| {
                    p.write_at(gstart, &parity_out[j]).await
                })
                .await?;

                granules_rewritten += 1;
                gstart += g;
            }
            regions_done += 1;
            // Persist progress after every region so an error retry (or a
            // status snapshot) sees the true cursor.
            if let Some(st) = self.recover_state.borrow_mut().as_mut() {
                st.next_region = region + 1;
                st.regions_done = regions_done;
                st.granules_rewritten = granules_rewritten;
            }
        }

        if regions_done < regions_total {
            return Ok(RecoveryProgress {
                regions_done,
                regions_total,
                granules_rewritten,
                was_clean: false,
                done: false,
            });
        }

        // Every region recomputed. Settlement ordering: flush parity FIRST,
        // then each surviving log clears its own bits (`settle_parity_logs`).
        // Data disks are deliberately NOT flushed here: recovery never
        // writes them and their durable contents are the ground truth it
        // just read. The parity flush uses the degrade-and-continue policy
        // (a fatal flush fails that member; its log is then skipped).
        self.for_each_writable_parity(async |_, p| p.flush().await)
            .await?;
        self.settle_parity_logs().await?;
        *self.recover_state.borrow_mut() = None;

        Ok(RecoveryProgress {
            regions_done,
            regions_total,
            granules_rewritten,
            was_clean: false,
            done: true,
        })
    }

    /// Live recovery progress `(regions_done, regions_total)`, if a
    /// recovery is in flight.
    pub fn recovery_progress(&self) -> Option<(u64, u64)> {
        self.recover_state
            .borrow()
            .as_ref()
            .map(|st| (st.regions_done, st.regions_total))
    }
}
