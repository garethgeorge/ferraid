//! Crash recovery: recompute parity for every dirty region (the union of all
//! writable parity logs), trusting the data disks, then clear the logs. Also
//! performs a fresh array's initial parity sync. Run to completion before any
//! guest IO. Resumable via `recover_step`; state in `ArrayCore::recover_state`.

use serde::{Deserialize, Serialize};

use crate::bitset::Bitset;
use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::disk_ref::DiskRef;

use super::status::{OpKind, OpUnit, Progress};
use super::{ArrayCore, ArrayError, DiskHealth};

/// Reusable `N + P` granule buffers retained inside [`RecoverState`] across
/// `recover_step` calls and released once recovery finishes.
pub(super) struct RecoverBufs {
    shards: Vec<AlignedBuf>,
    parity_out: Vec<AlignedBuf>,
}

impl RecoverBufs {
    fn new(n_data: usize, n_parity: usize, gsize: usize) -> Self {
        Self {
            shards: (0..n_data).map(|_| AlignedBuf::new(gsize)).collect(),
            parity_out: (0..n_parity).map(|_| AlignedBuf::new(gsize)).collect(),
        }
    }
}

/// In-flight recovery bookkeeping (see [`ArrayCore::recover_step`]). The
/// embedded report is the single progress record — steps mutate it in place;
/// the getter and each step's return value are clones of it.
pub(super) struct RecoverState {
    /// The dirty union snapshot at start, kept DENSE (1 bit/region — never
    /// materialize the indices: a fresh all-dirty 20 TB array would cost
    /// 8 bytes per region as a list). Each step re-scans `.ones()` from
    /// `next_region`; the scan is a linear pass over a few KiB of bytes.
    work: Bitset,
    /// Positive allowlist of regions whose parity was genuinely recomputed
    /// cleanly during this recovery run. Only regions in this set (and not
    /// pinned unsettled) may have their dirty bits cleared at settlement.
    recovered_clean: Bitset,
    /// The next region index to process (scan cursor into `work` — a region
    /// INDEX, unlike the report's cursor which counts regions done).
    next_region: u64,
    report: RecoveryReport,
    /// Retained sweep buffers temporarily taken out during each step so no
    /// `RefCell` borrow spans an `.await`.
    bufs: Option<RecoverBufs>,
}

#[cfg(test)]
impl RecoverState {
    pub(super) fn buf_ptrs(&self) -> Vec<*const u8> {
        let Some(b) = self.bufs.as_ref() else {
            return Vec::new();
        };
        b.shards
            .iter()
            .chain(b.parity_out.iter())
            .map(AlignedBuf::as_ptr)
            .collect()
    }
}

/// Progress + counters of a recovery, returned by every
/// [`ArrayCore::recover_step`] (and by [`ArrayCore::recover`], with
/// `progress.done == true`); snapshottable in flight via
/// [`ArrayCore::recovery_report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryReport {
    /// Region cursor over the dirty-union work list.
    pub progress: Progress,
    /// Granules whose parity was actually rewritten.
    pub granules_rewritten: u64,
    /// Granules skipped because more members than parity could absorb were
    /// missing, so the codeword could not be reconstructed. Nonzero only in a
    /// degraded start past the array's redundancy — those granules keep their
    /// dirty bit's data suspect (their data is unrecoverable regardless).
    #[serde(default)]
    pub unrecoverable_granules: u64,
    /// True only for the trivial "clean shutdown, nothing to do" outcome.
    pub was_clean: bool,
}

fn recovery_progress(cursor: u64, total: u64, done: bool) -> Progress {
    Progress {
        kind: OpKind::Recovery,
        unit: OpUnit::Regions,
        cursor,
        total,
        done,
    }
}

impl<D: BlockDev> ArrayCore<D> {
    /// Crash recovery, run once after assembly and before serving IO —
    /// convenience wrapper that drives [`Self::recover_step`] to completion.
    pub async fn recover(&self) -> Result<RecoveryReport, ArrayError> {
        loop {
            let r = self.recover_step(64).await?;
            if r.progress.done {
                return Ok(r);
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
    /// never wedge array start). A DATA member that is *already* Failed at
    /// start (a degraded start) has its shard reconstructed from the
    /// survivors + parity per granule (`recover_gather_codeword`); a granule
    /// the survivors cannot cover is counted `unrecoverable` and skipped. But
    /// a fatal read error on a member believed HEALTHY still aborts with it
    /// marked Failed: recovery cannot trust a codeword it could not read.
    pub async fn recover_step(&self, max_regions: u64) -> Result<RecoveryReport, ArrayError> {
        // First call: snapshot the dirty union as the (dense) work list.
        if self.recover_state.borrow().is_none() {
            let dirty = self.dirty_region_union();
            let all_clean = self.writable_parity().all(|p| p.was_clean_shutdown());
            if all_clean && dirty.is_empty() {
                self.release_failed_devices();
                return Ok(RecoveryReport {
                    progress: recovery_progress(0, 0, true),
                    granules_rewritten: 0,
                    unrecoverable_granules: 0,
                    was_clean: true,
                });
            }
            let region_cap = dirty.len();
            let regions_total = dirty.count_ones();
            *self.recover_state.borrow_mut() = Some(RecoverState {
                work: dirty,
                recovered_clean: Bitset::new(region_cap),
                next_region: 0,
                report: RecoveryReport {
                    progress: recovery_progress(0, regions_total, false),
                    granules_rewritten: 0,
                    unrecoverable_granules: 0,
                    was_clean: false,
                },
                bufs: None,
            });
        }

        let g = self.layout.granule_size();
        let gsize = g as usize;
        let n_data = self.data.len();
        let n_parity = self.parity.len();

        // This step's batch: the next `max_regions` set bits at/after the
        // scan cursor (a bounded, step-sized materialization only).
        let (batch, mut report, bufs) = {
            let mut slot = self.recover_state.borrow_mut();
            let st = slot.as_mut().expect("state initialized above");
            let batch: Vec<u64> = st
                .work
                .ones()
                .filter(|&r| r >= st.next_region)
                .take(max_regions as usize)
                .collect();
            let bufs = st
                .bufs
                .take()
                .or_else(|| (!batch.is_empty()).then(|| RecoverBufs::new(n_data, n_parity, gsize)));
            (batch, st.report, bufs)
        };

        struct RestoreRecoverBufs<'a, D: BlockDev> {
            core: &'a ArrayCore<D>,
            bufs: Option<RecoverBufs>,
        }
        impl<D: BlockDev> Drop for RestoreRecoverBufs<'_, D> {
            fn drop(&mut self) {
                if let Some(bufs) = self.bufs.take()
                    && let Ok(mut slot) = self.core.recover_state.try_borrow_mut()
                    && let Some(st) = slot.as_mut()
                {
                    st.bufs = Some(bufs);
                }
            }
        }
        let mut buf_guard = RestoreRecoverBufs { core: self, bufs };

        if let Some(bufs) = buf_guard.bufs.as_mut() {
            for &region in &batch {
                let rstart = region * self.layout.region_size();
                let rend = (rstart + self.layout.region_size()).min(self.parity_cover);
                let mut gstart = rstart;
                let mut region_unrecoverable = false;
                while gstart < rend {
                    // Rebuild the codeword at this granule position from data.
                    // Healthy all-data path reads every data disk directly; a
                    // fatal DATA-disk read error aborts recovery (the disk marked
                    // itself Failed): data is ground truth and parity cannot be
                    // recomputed without it. Degraded start (an Absent or
                    // unreadable Failed data member) reconstructs the missing
                    // shard from the survivors + parity instead — a granule the
                    // survivors cannot cover (more members missing than parity can
                    // absorb) is skipped, not aborted, so the array still comes
                    // online for the reachable data.
                    let granule = self.layout.granule_index(gstart);
                    let span = (self.parity_cover - gstart).min(g) as usize;
                    for s in &mut bufs.shards {
                        s.set_len(span);
                    }
                    for p in &mut bufs.parity_out {
                        p.set_len(span);
                    }
                    if self
                        .recover_gather_codeword(granule, gstart, &mut bufs.shards)
                        .await?
                    {
                        self.encode_parity(&bufs.shards, &mut bufs.parity_out)?;
                        // PARITY failure policy: degrade-and-continue. A fatal
                        // write error marks that member Failed (self-marked) and
                        // recovery keeps going on the survivors — the failed member
                        // is skipped at every later granule and at the settle below.
                        // Wedging array start on one flaky parity disk would be
                        // unacceptable when the guest write path deliberately
                        // survives parity loss the same way.
                        self.for_each_writable_parity(async |j, p| {
                            p.write_at(gstart, &bufs.parity_out[j]).await
                        })
                        .await?;
                        report.granules_rewritten += 1;
                    } else {
                        report.unrecoverable_granules += 1;
                        region_unrecoverable = true;
                    }
                    gstart += span as u64;
                }
                if region_unrecoverable {
                    // Pin unrecoverable region as unsettled so neither recovery
                    // settlement, clear_idle, nor a subsequent settle() clears
                    // its dirty bit or records clean_shutdown = 1.
                    self.dirty.borrow_mut().pin_unsettled(region);
                } else {
                    self.dirty.borrow_mut().clear_unsettled(region);
                }
                report.progress.cursor += 1;
                // Persist progress after every region so an error retry (or a
                // status snapshot) sees the true cursor.
                if let Some(st) = self.recover_state.borrow_mut().as_mut() {
                    if !region_unrecoverable {
                        st.recovered_clean.set(region);
                    }
                    st.next_region = region + 1;
                    st.report = report;
                }
            }
        }

        if report.progress.cursor < report.progress.total {
            return Ok(report);
        }

        // Every region processed. Settlement ordering: flush parity FIRST to
        // mint a `ParityFlushedProof`, then clear ONLY regions in the positive
        // `recovered_clean` allowlist (`settle_recovered_parity_logs`). Data
        // disks are deliberately NOT flushed here: recovery never writes them
        // and their durable contents are the ground truth it just read.
        let proof = self.flush_writable_parity().await?;
        let recovered_clean = {
            let slot = self.recover_state.borrow();
            slot.as_ref()
                .expect("recover state present until settled")
                .recovered_clean
                .clone()
        };
        self.settle_recovered_parity_logs(proof, &recovered_clean)
            .await?;
        *self.recover_state.borrow_mut() = None;
        self.release_failed_devices();

        if report.unrecoverable_granules > 0 {
            log::warn!(
                "degraded recovery: {} granule(s) could not be reconstructed \
                 (more members missing than parity can absorb); their data is lost",
                report.unrecoverable_granules
            );
        }
        report.progress.done = true;
        Ok(report)
    }

    /// Fill `shards` with the data codeword at granule `granule` (byte start
    /// `gstart`) for recovery. The healthy path reads every data disk directly;
    /// when a data member is `Absent`, `Rebuilding` (unfilled spare — never
    /// ground truth), or `Failed` and returns a fatal read error, its shard is
    /// reconstructed from the surviving members + parity, so parity can still
    /// be recomputed without it. Present-but-`Failed` disks whose bytes ARE
    /// still readable are read directly first so torn-region truth is
    /// preserved. Returns `Ok(false)` when more members are missing than parity
    /// can absorb — the codeword is unrecoverable and the caller leaves that
    /// granule's parity untouched and pins the region unsettled.
    async fn recover_gather_codeword(
        &self,
        granule: u64,
        gstart: u64,
        shards: &mut [AlignedBuf],
    ) -> Result<bool, ArrayError> {
        if self.data.iter().all(|d| d.healthy()) {
            self.read_data_codeword(gstart, shards).await?;
            return Ok(true);
        }

        let mut need_reconstruct = vec![false; self.data.len()];
        let mut any_reconstruct = false;
        for (i, d) in self.data.iter().enumerate() {
            if gstart >= d.len() {
                // Ragged-array zero-extension: past this data disk's end its
                // shard is identically zero regardless of health. Never treat
                // it as missing or reconstruct it against torn/stale parity.
                shards[i].zero();
                continue;
            }
            match d.health() {
                DiskHealth::Absent | DiskHealth::Rebuilding => {
                    // Absent disks have no device; Rebuilding data disks hold
                    // an unfilled (or partially filled) spare that must NEVER
                    // be read as ground truth. Reconstruct from healthy
                    // survivors + parity.
                    need_reconstruct[i] = true;
                    any_reconstruct = true;
                }
                DiskHealth::Failed => {
                    // Present but Failed (e.g. degraded start with a flaky
                    // drive): read its frozen bytes when readable, fall back to
                    // reconstruction on a fatal read error instead of wedging
                    // boot.
                    match d.read_zero_extended(gstart, &mut shards[i]).await {
                        Ok(()) => {}
                        Err(e) if e.is_fatal() => {
                            need_reconstruct[i] = true;
                            any_reconstruct = true;
                        }
                        Err(e) => return Err(e.into()),
                    }
                }
                DiskHealth::Healthy => {
                    // Unexpected fatal read error on a Healthy disk still aborts.
                    d.read_zero_extended(gstart, &mut shards[i]).await?;
                }
            }
        }

        if !any_reconstruct {
            return Ok(true);
        }

        let rebuilt = match self.reconstruct_missing(granule).await {
            Ok(r) => r,
            Err(ArrayError::Dev(DevError::Dead)) => return Ok(false),
            Err(e) => return Err(e),
        };
        for (i, &needs) in need_reconstruct.iter().enumerate() {
            if needs {
                let content = rebuilt
                    .iter()
                    .find(|(dref, _)| *dref == DiskRef::Data(i as u32))
                    .map(|(_, b)| b)
                    .ok_or(ArrayError::Dev(DevError::Dead))?;
                shards[i].as_mut_slice().copy_from_slice(content.as_slice());
            }
        }
        Ok(true)
    }

    /// Live snapshot of the in-flight recovery, if one is running (equal to
    /// what the last `recover_step` returned, with `done == false`).
    pub fn recovery_report(&self) -> Option<RecoveryReport> {
        self.recover_state.borrow().as_ref().map(|st| st.report)
    }
}
