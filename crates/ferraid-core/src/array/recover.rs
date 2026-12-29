//! Crash recovery: recompute parity for every dirty region (the union of all
//! writable parity logs), trusting the data disks, then clear the logs. Also
//! performs a fresh array's initial parity sync. Run to completion before any
//! guest IO. Resumable via `recover_step` / `recover_step_bytes`; state in
//! `ArrayCore::recover_state`.

use serde::{Deserialize, Serialize};

use crate::bitset::Bitset;
use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::disk_ref::DiskRef;
use crate::layout::SWEEP_CHUNK_BYTES;
use crate::sync::join::join_opt_array;

use super::status::{OpKind, OpUnit, Progress};
use super::{ArrayCore, ArrayError, DATA_IO_BATCH, DiskHealth};

/// Reusable `N + P` sweep buffers retained inside [`RecoverState`] across
/// `recover_step` / `recover_step_bytes` calls and released once recovery
/// finishes.
pub(super) struct RecoverBufs {
    shards: Vec<AlignedBuf>,
    parity_out: Vec<AlignedBuf>,
    need_reconstruct: Vec<bool>,
}

impl RecoverBufs {
    fn new(n_data: usize, n_parity: usize, buf_len: usize) -> Self {
        Self {
            shards: (0..n_data).map(|_| AlignedBuf::new(buf_len)).collect(),
            parity_out: (0..n_parity).map(|_| AlignedBuf::new(buf_len)).collect(),
            need_reconstruct: vec![false; n_data],
        }
    }

    #[cfg(test)]
    pub(super) fn buf_ptrs(&self) -> Vec<*const u8> {
        self.shards
            .iter()
            .chain(self.parity_out.iter())
            .map(AlignedBuf::as_ptr)
            .collect()
    }
}

/// Mid-region resume cursor when a byte-bounded recovery step pauses partway
/// through a dirty region.
#[derive(Clone, Copy)]
struct InProgressRegion {
    region: u64,
    next_off: u64,
    region_unrecoverable: bool,
}

#[derive(Clone, Copy)]
enum RecoverBudget {
    Regions(u64),
    Bytes(u64),
}

/// In-flight recovery bookkeeping (see [`ArrayCore::recover_step`] and
/// [`ArrayCore::recover_step_bytes`]). The embedded report is the single
/// progress record — steps mutate it in place; the getter and each step's
/// return value are clones of it. Buffers and step serialization are managed
/// by [`super::sweep::SweepSlot`].
pub(super) struct RecoverState {
    /// The dirty union snapshot at start, kept DENSE (1 bit/region — never
    /// materialize the indices: a fresh all-dirty 20 TB array would cost
    /// 8 bytes per region as a list). Each region transition scans `.ones()`
    /// from `next_region`; the scan is a linear pass over a few KiB of bytes.
    work: Bitset,
    /// Positive allowlist of regions whose parity was genuinely recomputed
    /// cleanly during this recovery run. Only regions in this set (and not
    /// pinned unsettled) may have their dirty bits cleared at settlement.
    recovered_clean: Bitset,
    /// The next region index to process (scan cursor into `work` — a region
    /// INDEX, unlike the report's cursor which counts regions done).
    next_region: u64,
    /// Mid-region cursor when a byte-batched step paused partway through a
    /// region (preserves `next_off` and `region_unrecoverable` across batches
    /// and transient step retries).
    in_progress_region: Option<InProgressRegion>,
    report: RecoveryReport,
}

/// Progress + counters of a recovery, returned by every
/// [`ArrayCore::recover_step`] / [`ArrayCore::recover_step_bytes`] (and by
/// [`ArrayCore::recover`], with `progress.done == true`); snapshottable in
/// flight via [`ArrayCore::recovery_report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryReport {
    /// Region cursor over the dirty-union work list.
    pub progress: Progress,
    /// Bytes whose parity was actually rewritten.
    pub bytes_rewritten: u64,
    /// Bytes skipped because more members than parity could absorb were
    /// missing, so the codeword could not be reconstructed. Nonzero only in a
    /// degraded start past the array's redundancy — those bytes keep their
    /// region's dirty bit pinned unsettled (their data is unrecoverable regardless).
    #[serde(default)]
    pub unrecoverable_bytes: u64,
    /// Total bytes covered by the dirty-region work list (exact sum across
    /// dirty regions, clamped to `parity_cover` on any partial tail region).
    #[serde(default)]
    pub total_bytes: u64,
    /// True only for the trivial "clean shutdown, nothing to do" outcome.
    pub was_clean: bool,
}

fn recovery_progress(cursor: u64, total: u64, done: bool) -> Progress {
    Progress {
        kind: OpKind::Resync,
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

    /// Exact number of bytes covered by every dirty region in `dirty`, clamped
    /// to `self.parity_cover` on any partial final region.
    fn count_dirty_bytes(&self, dirty: &Bitset) -> u64 {
        let region_size = self.layout.region_size();
        let mut total = 0u64;
        for r in dirty.ones() {
            let rstart = r.saturating_mul(region_size);
            let rend = rstart.saturating_add(region_size).min(self.parity_cover);
            if rstart < rend {
                total = total.saturating_add(rend - rstart);
            }
        }
        total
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
    /// survivors + parity per chunk (`recover_gather_codeword`); a chunk
    /// the survivors cannot cover is counted `unrecoverable` and skipped. But
    /// a fatal read error on a member believed HEALTHY still aborts with it
    /// marked Failed: recovery cannot trust a codeword it could not read.
    pub async fn recover_step(&self, max_regions: u64) -> Result<RecoveryReport, ArrayError> {
        self.recover_step_inner(RecoverBudget::Regions(max_regions))
            .await
    }

    /// Advance crash recovery by up to `max_bytes` bytes across dirty regions
    /// (streaming in [`SWEEP_CHUNK_BYTES`] chunks, rounding positive budgets
    /// up to `io_align`), persisting mid-region progress (`bytes_rewritten`,
    /// `unrecoverable_bytes`, and per-region `region_unrecoverable` state)
    /// between steps so callers get live byte-level progress and responsive
    /// shutdown checks even on large (e.g. 1 GiB) regions.
    ///
    /// Shares the exact same `SweepSlot` state and settlement invariants as
    /// [`Self::recover_step`]: a region is added to `recovered_clean` (and
    /// eligible to clear its dirty bit at settlement) ONLY once every byte
    /// in that region completes with zero unrecoverable stripes.
    pub async fn recover_step_bytes(&self, max_bytes: u64) -> Result<RecoveryReport, ArrayError> {
        self.recover_step_inner(RecoverBudget::Bytes(max_bytes))
            .await
    }

    async fn recover_step_inner(
        &self,
        budget: RecoverBudget,
    ) -> Result<RecoveryReport, ArrayError> {
        let buf_len = self.sweep_buf_len();
        let n_data = self.data.len();
        let n_parity = self.parity.len();
        let has_budget = match budget {
            RecoverBudget::Regions(n) | RecoverBudget::Bytes(n) => n > 0,
        };

        // First call: snapshot the strictly-healthy dirty union as the (dense)
        // work list (or take the clean-shutdown fast path). `Rebuilding` parity
        // members (such as newly added `Syncing` parity disks) carry all-dirty
        // logs and are populated online by background `SyncParity`, so they must
        // never trigger a blocking boot-time full-array recovery; any genuinely
        // dirty region from healthy parity still writes to `join_writable_parity`.
        let Some((mut step, (mut in_progress, mut report))) = self
            .recover_state
            .begin_or_try_init(
                || {
                    let dirty = self.healthy_dirty_region_union();
                    let all_clean = self.healthy_parity().all(|p| p.was_clean_shutdown());
                    if all_clean && dirty.is_empty() {
                        return None;
                    }
                    let region_cap = dirty.len();
                    let regions_total = dirty.count_ones();
                    let total_bytes = self.count_dirty_bytes(&dirty);
                    Some(RecoverState {
                        work: dirty,
                        recovered_clean: Bitset::new(region_cap),
                        next_region: 0,
                        in_progress_region: None,
                        report: RecoveryReport {
                            progress: recovery_progress(0, regions_total, false),
                            bytes_rewritten: 0,
                            unrecoverable_bytes: 0,
                            total_bytes,
                            was_clean: false,
                        },
                    })
                },
                |st| (st.in_progress_region, st.report),
                |st, _| has_budget && st.report.progress.cursor < st.report.progress.total,
                || RecoverBufs::new(n_data, n_parity, buf_len),
            )
            .await
        else {
            return Ok(RecoveryReport {
                progress: recovery_progress(0, 0, true),
                bytes_rewritten: 0,
                unrecoverable_bytes: 0,
                total_bytes: 0,
                was_clean: true,
            });
        };

        if let (tok, Some(bufs)) = step.split_mut() {
            let mut regions_done_this_step = 0u64;
            let mut bytes_done_this_step = 0u64;

            loop {
                match budget {
                    RecoverBudget::Regions(max_r) if regions_done_this_step >= max_r => break,
                    RecoverBudget::Bytes(max_b) if bytes_done_this_step >= max_b => break,
                    _ => {}
                }

                let cur = match in_progress {
                    Some(ip) => ip,
                    None => {
                        let next =
                            tok.read_state(|st| st.work.ones().find(|&r| r >= st.next_region))?;
                        let Some(region) = next else {
                            break;
                        };
                        InProgressRegion {
                            region,
                            next_off: region * self.layout.region_size(),
                            region_unrecoverable: false,
                        }
                    }
                };

                let region = cur.region;
                let rstart = region * self.layout.region_size();
                let rend = (rstart + self.layout.region_size()).min(self.parity_cover);
                let mut off = cur.next_off;
                let mut region_unrecoverable = cur.region_unrecoverable;

                while off < rend {
                    let raw_span = match budget {
                        RecoverBudget::Regions(_) => (rend - off).min(SWEEP_CHUNK_BYTES) as usize,
                        RecoverBudget::Bytes(max_b) => {
                            let rem = max_b.saturating_sub(bytes_done_this_step);
                            if rem == 0 {
                                break;
                            }
                            self.clamp_step_span(rend - off, rem)
                        }
                    };
                    let span = self.clamp_to_unhealthy_data_boundary(off, raw_span);

                    // Rebuild the codeword at `[off, off + span)` from data.
                    // Healthy all-data path reads every data disk directly; a
                    // fatal DATA-disk read error aborts recovery (the disk marked
                    // itself Failed): data is ground truth and parity cannot be
                    // recomputed without it. Degraded start (an Absent or
                    // unreadable Failed data member) reconstructs the missing
                    // shard from the survivors + parity instead — a span the
                    // survivors cannot cover (more members missing than parity can
                    // absorb) is skipped, not aborted, so the array still comes
                    // online for the reachable data.
                    for s in &mut bufs.shards {
                        s.set_len(span);
                    }
                    for p in &mut bufs.parity_out {
                        p.set_len(span);
                    }
                    if self
                        .recover_gather_codeword(off, &mut bufs.shards, &mut bufs.need_reconstruct)
                        .await?
                    {
                        self.encode_parity(&bufs.shards, &mut bufs.parity_out)?;
                        // PARITY failure policy: degrade-and-continue. Write
                        // EVERY writable parity member for every dirty-union
                        // region (not just members whose own bitmap marks
                        // `region` dirty): divergent bitmaps are normal after
                        // pre-persist parity self-fail or external-intent
                        // degradation across a power cut, so union-recompute
                        // is required to close write holes. For a newly added
                        // parity disk (`disk add --parity`), existing clean
                        // parities receive identical bytes computed from
                        // ground-truth data and stay valid throughout. A fatal
                        // write error marks that member Failed (self-marked)
                        // and recovery continues on survivors.
                        let parity_out = &bufs.parity_out;
                        self.join_writable_parity(|j, p| p.write(off, &parity_out[j]))
                            .await?;
                        report.bytes_rewritten += span as u64;
                    } else {
                        report.unrecoverable_bytes += span as u64;
                        region_unrecoverable = true;
                    }
                    off += span as u64;
                    bytes_done_this_step += span as u64;

                    if off < rend && matches!(budget, RecoverBudget::Bytes(_)) {
                        let ip = InProgressRegion {
                            region,
                            next_off: off,
                            region_unrecoverable,
                        };
                        in_progress = Some(ip);
                        // Persist mid-region cursor & unrecoverable latch after
                        // every chunk during byte-batched recovery so status
                        // snapshots see live byte progress and transient error
                        // retries never lose `region_unrecoverable` or
                        // double-count work. Region-batched `recover_step`
                        // retains whole-region retry semantics for existing
                        // callers.
                        tok.update_state(|st| {
                            st.in_progress_region = Some(ip);
                            st.report = report;
                        })?;
                    }
                }

                if off >= rend {
                    if region_unrecoverable {
                        // Pin unrecoverable region as unsettled so neither recovery
                        // settlement, clear_idle, nor a subsequent settle() clears
                        // its dirty bit or records clean_shutdown = 1.
                        self.dirty.borrow_mut().pin_unsettled(region);
                    } else {
                        self.dirty.borrow_mut().clear_unsettled(region);
                    }
                    report.progress.cursor += 1;
                    in_progress = None;
                    regions_done_this_step += 1;
                    // Persist progress after every completed region so an error
                    // retry (or a status snapshot) sees the true cursor.
                    tok.update_state(|st| {
                        if !region_unrecoverable {
                            st.recovered_clean.set(region);
                        }
                        st.next_region = region + 1;
                        st.in_progress_region = None;
                        st.report = report;
                    })?;
                }
            }
        }

        if report.progress.cursor < report.progress.total {
            return Ok(report);
        }
        debug_assert!(in_progress.is_none());

        // Every region processed. Settlement ordering: flush parity FIRST to
        // mint a `ParityFlushedProof`, then clear ONLY regions in the positive
        // `recovered_clean` allowlist (`settle_recovered_parity_logs`). Data
        // disks are deliberately NOT flushed here: recovery never writes them
        // and their durable contents are the ground truth it just read.
        let proof = self.flush_writable_parity().await?;
        let recovered_clean = step.read_state(|st| st.recovered_clean.clone())?;
        self.settle_recovered_parity_logs(proof, &recovered_clean)
            .await?;
        step.finish()?;

        if report.unrecoverable_bytes > 0 {
            log::warn!(
                "degraded recovery: {} byte(s) could not be reconstructed \
                 (more members missing than parity can absorb); their data is lost",
                report.unrecoverable_bytes
            );
        }
        report.progress.done = true;
        Ok(report)
    }

    /// Fill `shards` with the data codeword at `[off, off + span)` for
    /// recovery. The healthy path reads every data disk directly; when a data
    /// member is `Failed`, `Absent`, or `Rebuilding` (stale/absent or unfilled
    /// spare — never ground truth, because parity is authoritative for degraded
    /// writes), its shard is reconstructed from the surviving healthy members +
    /// parity so parity can still be recomputed without it. Returns `Ok(false)`
    /// when more members are missing than parity can absorb — the codeword is
    /// unrecoverable and the caller leaves that span's parity untouched and
    /// pins the region unsettled.
    async fn recover_gather_codeword(
        &self,
        off: u64,
        shards: &mut [AlignedBuf],
        need_reconstruct: &mut [bool],
    ) -> Result<bool, ArrayError> {
        if self.data.iter().all(|d| d.healthy()) {
            self.read_data_codeword(off, shards).await?;
            return Ok(true);
        }

        let span = shards[0].len();
        debug_assert_eq!(need_reconstruct.len(), self.data.len());
        need_reconstruct.fill(false);
        let mut any_reconstruct = false;
        for ((data_chunk, shard_chunk), recon_chunk) in self
            .data
            .chunks(DATA_IO_BATCH)
            .zip(shards.chunks_mut(DATA_IO_BATCH))
            .zip(need_reconstruct.chunks_mut(DATA_IO_BATCH))
        {
            let mut futs = [const { None }; DATA_IO_BATCH];
            for (k, ((d, shard), needs)) in data_chunk
                .iter()
                .zip(shard_chunk.iter_mut())
                .zip(recon_chunk.iter_mut())
                .enumerate()
            {
                if off >= d.len() {
                    // Ragged-array zero-extension: past this data disk's end its
                    // shard is identically zero regardless of health. Never treat
                    // it as missing or reconstruct it against torn/stale parity.
                    shard.zero();
                    continue;
                }
                match d.health() {
                    DiskHealth::Clearing | DiskHealth::ClearingFailed => {
                        // Newly added clearing data disk contributes implicit 0
                        // to parity until promoted to Healthy.
                        shard.zero();
                    }
                    DiskHealth::Absent
                    | DiskHealth::Failed
                    | DiskHealth::Rebuilding
                    | DiskHealth::Syncing => {
                        // Absent/Failed data disks hold no backing handle (parity
                        // is authoritative for degraded writes); Rebuilding data
                        // disks hold an unfilled/partially filled spare that must
                        // never be read as ground truth. Reconstruct from healthy
                        // survivors + parity.
                        *needs = true;
                        any_reconstruct = true;
                    }
                    DiskHealth::Healthy => {
                        // Unexpected fatal read error on a Healthy disk still aborts.
                        let lease = d.as_healthy().ok_or(ArrayError::Dev(DevError::Dead))?;
                        futs[k] = Some(lease.read_zero_extended(off, shard));
                    }
                }
            }
            let results = join_opt_array(futs).await;
            for res in results.into_iter().flatten() {
                res?;
            }
        }

        if !any_reconstruct {
            return Ok(true);
        }

        let rebuilt = match self.reconstruct_missing(off, span).await {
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
        self.recover_state.with_state(|st| st.report)
    }
}
