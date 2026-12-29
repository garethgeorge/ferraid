//! Rebuild & online single-pass parallel parity sync:
//! - `replace_disk` / `replace_disk_at_cursor`: swap a fresh device in for a
//!   Failed/Absent member and refill it from the survivors, one bounded
//!   `rebuild_step` at a time.
//! - `start_parity_sync_at_cursor`: populate 1..=MAX_PARITY already-installed
//!   `ParitySlotState::Syncing` parity slots (`MemberState::Syncing`) in a
//!   single data-read pass with per-parity start cursors and concurrent
//!   `join_opt_array::<MAX_PARITY>` writes/flushes.

use serde::{Deserialize, Serialize};

use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use crate::disk_ref::DiskRef;
use crate::intent::IntentLog;
use crate::layout::{SWEEP_CHUNK_BYTES, align_up};
use crate::parity::MAX_PARITY;
use crate::sync::join::join_opt_array;

use super::status::{OpKind, OpUnit, Progress};
use super::sweep::{SweepStepGuard, SweepToken};
use super::{ArrayCore, ArrayError, DiskHealth, ReconstructNeed};

/// Progress + counters of a rebuild or parity sync, returned by every
/// [`ArrayCore::rebuild_step`] and snapshottable in flight via
/// [`ArrayCore::rebuild_report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebuildReport {
    /// The member being refilled (representative first target for multi-parity sync).
    pub target: DiskRef,
    /// Byte cursor over the rebuild extent (`min` active cursor for multi-parity sync).
    pub progress: Progress,
    /// Array-wide read errors observed since this rebuild started (survivor
    /// gather retries, plus any concurrent guest IO — during a rebuild
    /// nearly all reads serve it or reconstruct around the same failure).
    pub read_errors: u64,
}

/// Reusable `N + P` sweep buffers retained inside `ArrayCore::rebuild` across
/// `rebuild_step` calls (released on completion, cancellation, or spare failure)
/// so rebuild reconstruction neither allocates per chunk nor contends with
/// live guest RMW writes in `ArrayCore::scratch`.
pub(super) struct RebuildBufs {
    members: Vec<AlignedBuf>,
    reconstructed: Vec<bool>,
}

impl RebuildBufs {
    fn new(total_members: usize, buf_len: usize) -> Self {
        Self {
            members: (0..total_members)
                .map(|_| AlignedBuf::new(buf_len))
                .collect(),
            reconstructed: vec![false; total_members],
        }
    }

    #[cfg(test)]
    pub(super) fn buf_ptrs(&self) -> Vec<*const u8> {
        self.members.iter().map(AlignedBuf::as_ptr).collect()
    }
}

#[derive(Clone, Copy)]
enum RebuildMode {
    /// Single-disk replacement (data or parity).
    Single { target: DiskRef },
    /// Single-pass parallel parity sync across 1..=MAX_PARITY already-installed
    /// `ParitySlotState::Syncing` parity slots.
    ParitySync {
        /// Bit `j` is set for every parity slot still actively syncing
        /// (cleared once slot `j` finishes & promotes OR fails fatally).
        active_mask: u8,
        /// Per-parity byte cursor (`0..=parity_cover`). For active slots,
        /// `report.progress.cursor == min_{j in active} cursors[j]`.
        cursors: [u64; MAX_PARITY],
        /// True once at least one target parity in this sync run has flushed
        /// and promoted `Syncing -> Healthy`.
        any_promoted: bool,
    },
}

/// In-flight rebuild/sync state: report + mode + error baseline (buffers and
/// generation lifecycle are managed by [`super::sweep::SweepSlot`]).
pub(super) struct RebuildState {
    report: RebuildReport,
    mode: RebuildMode,
    /// `stats().read_errors` when the rebuild began, so the report carries
    /// the errors attributable to this rebuild's lifetime as a delta.
    read_errors_base: u64,
}

fn min_active_cursor(
    active_mask: u8,
    cursors: &[u64; MAX_PARITY],
    n_parity: usize,
    total: u64,
) -> u64 {
    let mut min_c = total;
    for (j, &c) in cursors.iter().enumerate().take(n_parity) {
        if (active_mask & (1u8 << j)) != 0 {
            min_c = min_c.min(c);
        }
    }
    min_c
}

/// Fold concurrent `[Option<DevResult<()>>; MAX_PARITY]` write/flush outcomes
/// for active `ParitySync` slots, pruning fatally-failed slots from
/// `active_mask`, running `on_ok(j)` on each succeeding slot, and returning
/// `(first_transient, last_fatal)`.
fn fold_parity_sync_results(
    results: [Option<DevResult<()>>; MAX_PARITY],
    parity_len: usize,
    active_mask: &mut u8,
    mut on_ok: impl FnMut(usize),
) -> (Option<DevError>, Option<DevError>) {
    let mut first_transient: Option<DevError> = None;
    let mut last_fatal: Option<DevError> = None;
    for (j, res) in results.into_iter().enumerate().take(parity_len) {
        let Some(r) = res else { continue };
        match r {
            Ok(()) => on_ok(j),
            Err(e) if e.is_fatal() => {
                *active_mask &= !(1u8 << j);
                last_fatal = Some(e);
            }
            Err(e) => {
                first_transient.get_or_insert(e);
            }
        }
    }
    (first_transient, last_fatal)
}

impl<D: BlockDev> ArrayCore<D> {
    /// Clear any stale `self.rebuild` whose target(s) have all left `Rebuilding`.
    fn clear_stale_dead_rebuild(&self) {
        self.rebuild.clear_if(|st| match st.mode {
            RebuildMode::Single { target } => matches!(
                self.member_mut(target).health(),
                DiskHealth::Failed | DiskHealth::Absent
            ),
            RebuildMode::ParitySync { active_mask, .. } => {
                let any_live = (0..self.parity.len()).any(|j| {
                    (active_mask & (1u8 << j)) != 0
                        && self.parity[j].health() == DiskHealth::Syncing
                });
                !any_live
            }
        });
    }

    /// Swap a fresh device in for a Failed/Absent member and begin rebuilding
    /// from byte offset `0`. Delegates to [`Self::replace_disk_at_cursor`].
    ///
    /// For a PARITY member the caller must supply `new_intent`: a freshly
    /// formatted, ALL-DIRTY intent log on the spare's own metadata window (the
    /// old log died with the old disk and described nothing else). All-dirty
    /// is what makes a crash mid-/post-rebuild safe: every region of the new
    /// disk is recovery-suspect until the standard settle/dwell clearing
    /// certifies it. `new_intent` must be `None` for a data member.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn replace_disk(
        &self,
        disk: DiskRef,
        new_dev: D,
        new_intent: Option<IntentLog<D>>,
    ) -> Result<(), ArrayError> {
        self.replace_disk_at_cursor(disk, new_dev, new_intent, 0)
    }

    /// Swap a device in for a Failed/Absent member and start or resume
    /// rebuilding at byte offset `start_bytes` (for resuming from a flushed
    /// `checkpoints.state` checkpoint after crash/restart).
    ///
    /// Rejects `start_bytes > total` or an unaligned `start_bytes < total`
    /// (must be a multiple of `self.io_align`) without mutating any disk state.
    /// `rebuild_step` reconstructs all bytes in `start_bytes..total`, flushes
    /// the target, and promotes it to `Healthy` upon completion.
    pub fn replace_disk_at_cursor(
        &self,
        disk: DiskRef,
        new_dev: D,
        new_intent: Option<IntentLog<D>>,
        start_bytes: u64,
    ) -> Result<(), ArrayError> {
        let m = self.member_mut(disk);
        // The target must be out of service: Failed (present but bad) or Absent
        // (a degraded start's vanished disk). Rebuild reconstructs onto the new
        // device either way; swapping in a real device clears the Absent state.
        match m.health() {
            DiskHealth::Failed | DiskHealth::Absent => {}
            DiskHealth::Healthy
            | DiskHealth::Rebuilding
            | DiskHealth::Syncing
            | DiskHealth::Clearing
            | DiskHealth::ClearingFailed => {
                return Err(ArrayError::Geometry("replace target is not failed"));
            }
        }
        self.clear_stale_dead_rebuild();
        if self.rebuild.is_active() {
            return Err(ArrayError::Geometry("another rebuild is in progress"));
        }
        let dev_align = new_dev.io_align();
        if !dev_align.is_power_of_two()
            || dev_align < crate::meta::MIN_IO_ALIGN
            || dev_align > self.io_align
        {
            return Err(ArrayError::Geometry(
                "replacement device io_align exceeds array io_align",
            ));
        }
        if !new_dev.len_bytes().is_multiple_of(u64::from(dev_align)) {
            return Err(ArrayError::Geometry(
                "replacement device length is not aligned to its io_align",
            ));
        }
        if matches!(disk, DiskRef::Data(_)) && !m.len().is_multiple_of(u64::from(dev_align)) {
            return Err(ArrayError::Geometry(
                "data member length is not aligned to replacement io_align",
            ));
        }
        let total = match disk {
            DiskRef::Data(_) => m.len(),
            DiskRef::Parity(_) => self.parity_cover,
        };
        if new_dev.len_bytes() < total {
            return Err(ArrayError::Geometry("replacement device too small"));
        }
        if start_bytes > total {
            return Err(ArrayError::Geometry(
                "rebuild start_bytes exceeds total bytes",
            ));
        }
        if start_bytes < total && !start_bytes.is_multiple_of(u64::from(self.io_align)) {
            return Err(ArrayError::Geometry(
                "rebuild start_bytes is not aligned to array io_align",
            ));
        }
        // Validate intent geometry BEFORE mutating any disk state so the
        // algebraic state transition below is atomic.
        let parity_swap = match (disk, new_intent) {
            (DiskRef::Data(_), None) => None,
            (DiskRef::Data(_), Some(_)) => {
                return Err(ArrayError::Geometry("data replace takes no intent log"));
            }
            (DiskRef::Parity(_), None) => {
                return Err(ArrayError::Geometry(
                    "parity replace requires an intent log",
                ));
            }
            (DiskRef::Parity(j), Some(intent)) => {
                if intent.params().region_size() != self.layout.region_size()
                    || intent.params().region_count()
                        < self.parity_cover.div_ceil(self.layout.region_size())
                {
                    return Err(ArrayError::Geometry("replacement intent log geometry"));
                }
                Some((j as usize, intent))
            }
        };
        // Atomically install the spare, reset its physical counters (preserving
        // vdev-scoped guest counters), archive the evicted physical counters
        // into `retired_stats` so `ArrayCore::stats()` stays strictly monotonic
        // (including `read_errors_base` below), and transition directly into
        // `Rebuilding` (no `RefCell` borrow is ever held across `.await`).
        let evicted_metrics = match (disk, parity_swap) {
            (DiskRef::Data(i), None) => self.data[i as usize].install_rebuilding(new_dev),
            (DiskRef::Parity(_), Some((j, intent))) => {
                self.parity[j].install_rebuilding(new_dev, intent)
            }
            _ => unreachable!("validated above"),
        };
        let mut retired = self.retired_stats.get();
        retired.add_disk(&evicted_metrics);
        self.retired_stats.set(retired);
        let bufs = (start_bytes < total)
            .then(|| RebuildBufs::new(self.data.len() + self.parity.len(), self.sweep_buf_len()));
        self.rebuild.install(
            RebuildState {
                report: RebuildReport {
                    target: disk,
                    progress: Progress {
                        kind: OpKind::Rebuild,
                        unit: OpUnit::Bytes,
                        cursor: start_bytes,
                        total,
                        done: false,
                    },
                    read_errors: 0,
                },
                mode: RebuildMode::Single { target: disk },
                read_errors_base: self.stats().read_errors,
            },
            bufs,
        );
        Ok(())
    }

    /// Start or resume a single-pass parallel parity sync over 1..=MAX_PARITY
    /// already-installed `ParitySlotState::Syncing` parity slots (e.g.
    /// newly added `MemberState::Syncing` parity disks booted via
    /// [`super::ParityMemberInit::Syncing`]).
    ///
    /// Each `(parity_idx, start_bytes)` specifies a role-local parity index
    /// (`0..self.parity.len()`) and its resumed byte offset (`0..=parity_cover`,
    /// aligned to `self.io_align` when `< parity_cover`). During
    /// [`Self::rebuild_step`], data disks are read ONCE per chunk, parities
    /// below their resumed cursor skip writes, all active parities at the
    /// current offset are written concurrently via `join_opt_array::<MAX_PARITY>`,
    /// and each parity flushes and promotes `Syncing -> Healthy` upon
    /// reaching `parity_cover`.
    pub fn start_parity_sync_at_cursor(&self, targets: &[(usize, u64)]) -> Result<(), ArrayError> {
        if targets.is_empty() || targets.len() > MAX_PARITY {
            return Err(ArrayError::Geometry("invalid parity sync target count"));
        }
        self.clear_stale_dead_rebuild();
        if self.rebuild.is_active() {
            return Err(ArrayError::Geometry("another rebuild is in progress"));
        }
        let total = self.parity_cover;
        let mut active_mask = 0u8;
        let mut cursors = [0u64; MAX_PARITY];
        for &(j, start_bytes) in targets {
            if j >= self.parity.len() {
                return Err(ArrayError::Geometry("parity sync index out of range"));
            }
            let bit = 1u8 << j;
            if (active_mask & bit) != 0 {
                return Err(ArrayError::Geometry("duplicate parity sync target"));
            }
            if self.parity[j].health() != DiskHealth::Syncing {
                return Err(ArrayError::Geometry("parity sync target is not syncing"));
            }
            if start_bytes > total {
                return Err(ArrayError::Geometry(
                    "rebuild start_bytes exceeds total bytes",
                ));
            }
            if start_bytes < total && !start_bytes.is_multiple_of(u64::from(self.io_align)) {
                return Err(ArrayError::Geometry(
                    "rebuild start_bytes is not aligned to array io_align",
                ));
            }
            active_mask |= bit;
            cursors[j] = start_bytes;
        }

        let min_cursor = min_active_cursor(active_mask, &cursors, self.parity.len(), total);
        let rep_target = DiskRef::Parity(targets[0].0 as u32);
        let bufs = (min_cursor < total)
            .then(|| RebuildBufs::new(self.data.len() + self.parity.len(), self.sweep_buf_len()));
        self.rebuild.install(
            RebuildState {
                report: RebuildReport {
                    target: rep_target,
                    progress: Progress {
                        kind: OpKind::SyncParity,
                        unit: OpUnit::Bytes,
                        cursor: min_cursor,
                        total,
                        done: false,
                    },
                    read_errors: 0,
                },
                mode: RebuildMode::ParitySync {
                    active_mask,
                    cursors,
                    any_promoted: false,
                },
                read_errors_base: self.stats().read_errors,
            },
            bufs,
        );
        Ok(())
    }

    /// Snapshot per-parity cursors for an active parallel parity sync
    /// (`Some(cursor)` for each parity slot still actively syncing, `None`
    /// otherwise). Returns `None` when no parallel parity sync is active.
    pub fn rebuild_parity_cursors(&self) -> Option<[Option<u64>; MAX_PARITY]> {
        self.rebuild.with_state(|st| match st.mode {
            RebuildMode::Single { .. } => None,
            RebuildMode::ParitySync {
                active_mask,
                cursors,
                ..
            } => {
                let mut out = [None; MAX_PARITY];
                for (j, slot) in out.iter_mut().enumerate().take(self.parity.len()) {
                    if (active_mask & (1u8 << j)) != 0 {
                        *slot = Some(cursors[j]);
                    }
                }
                Some(out)
            }
        })?
    }

    /// Concurrently flush every parity slot currently in
    /// [`DiskHealth::Rebuilding`] or [`DiskHealth::Syncing`] via
    /// `ParityDiskManager::flush_rebuilding` (zero stall to guest data disks;
    /// updates parity metrics and self-marks fatally-failed parities as
    /// `Failed`).
    pub async fn flush_rebuilding_parities(&self) -> [Option<DevResult<()>>; MAX_PARITY] {
        let mut futs = [const { None }; MAX_PARITY];
        for (j, p) in self.parity.iter().enumerate() {
            if matches!(p.health(), DiskHealth::Rebuilding | DiskHealth::Syncing) {
                futs[j] = Some(p.flush_rebuilding());
            }
        }
        join_opt_array(futs).await
    }

    /// Live snapshot of the in-flight rebuild, if one is running (equal to
    /// what the last `rebuild_step` returned, with `done == false`).
    pub fn rebuild_report(&self) -> Option<RebuildReport> {
        self.rebuild
            .with_state(|st| self.refresh_report(st.report, st.read_errors_base))
    }

    /// Cancel an in-flight rebuild, clearing the core's rebuild state,
    /// returning the target member(s) from `Rebuilding` back to `Failed`
    /// (without inflating `disks_failed`), immediately releasing the spare
    /// device handle (and parity intent handle, if any), and returning the
    /// partial [`RebuildReport`]. Returns `None` if no rebuild is currently in
    /// progress.
    pub fn cancel_rebuild(&self) -> Option<RebuildReport> {
        let st = self.rebuild.cancel()?;
        let report = self.refresh_report(st.report, st.read_errors_base);
        match st.mode {
            RebuildMode::Single { target } => self.member_mut(target).cancel_rebuilding(),
            RebuildMode::ParitySync { active_mask, .. } => {
                for (j, p) in self.parity.iter().enumerate() {
                    if (active_mask & (1u8 << j)) != 0 {
                        p.cancel_rebuilding();
                    }
                }
            }
        }
        Some(report)
    }

    /// Detach an active `RebuildMode::ParitySync` sweep without reverting any
    /// surviving syncing parity out of `ParitySlotState::Syncing`.
    ///
    /// Frees `RebuildBufs` and clears `self.rebuild` so subsequent operations
    /// (e.g. online `replace_disk_at_cursor` for a failed data disk) are not
    /// blocked after a transient `SyncParity` error, while keeping healthy
    /// syncing parities in `Syncing` so they keep receiving live delta
    /// writes and resume cleanly on next boot. No-op (returns `None`) if no
    /// `ParitySync` sweep is active.
    pub fn detach_parity_sync(&self) -> Option<RebuildReport> {
        let is_parity_sync = self
            .rebuild
            .with_state(|st| matches!(st.mode, RebuildMode::ParitySync { .. }))
            .unwrap_or(false);
        if !is_parity_sync {
            return None;
        }
        let st = self.rebuild.cancel()?;
        Some(self.refresh_report(st.report, st.read_errors_base))
    }

    /// Fold the volatile error delta into the rebuild report.
    fn refresh_report(&self, mut report: RebuildReport, read_errors_base: u64) -> RebuildReport {
        report.read_errors = self.stats().read_errors.saturating_sub(read_errors_base);
        report
    }

    /// Reconstruct `[off, off + rec_span)` and write `write_len` bytes onto
    /// `target_ref` under the `io_align`-unit stripe lock, checking both
    /// generation liveness (`tok`) and `DiskHealth::Rebuilding` around every
    /// `.await`.
    #[allow(clippy::too_many_arguments)]
    async fn rebuild_one_chunk(
        &self,
        tok: SweepToken<'_, RebuildState, RebuildBufs>,
        target_ref: DiskRef,
        target_idx: usize,
        off: u64,
        rec_span: usize,
        write_len: usize,
        bufs: &mut RebuildBufs,
    ) -> Result<(), ArrayError> {
        let target = self.member_mut(target_ref);
        let _guard = self
            .locks
            .lock(self.lock_range(off, off + rec_span as u64))
            .await;
        tok.ensure_current()?;
        if target.health() != DiskHealth::Rebuilding {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        let rec_res = self
            .reconstruct_span_into(
                off,
                rec_span,
                ReconstructNeed::Single(target_ref),
                None,
                None,
                &mut bufs.members,
                &mut bufs.reconstructed,
            )
            .await;
        tok.ensure_current()?;
        rec_res?;
        if target.health() != DiskHealth::Rebuilding {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        if !bufs.reconstructed[target_idx] {
            return Err(ArrayError::Geometry("rebuild target not missing"));
        }

        // Write the reconstructed chunk directly (no staging copy), its
        // visible length clamped to the device end for a ragged data disk's
        // tail or `parity_cover` for a parity disk.
        let content = &mut bufs.members[target_idx];
        content.set_len(write_len);
        let write_res = target.write_rebuilding(off, content).await;
        tok.ensure_current()?;
        write_res?;
        Ok(())
    }

    /// Single-pass parallel parity sync chunk: under one `io_align`-unit stripe
    /// lock, read data disks ONCE, reconstruct every parity slot in `chunk_mask`
    /// via `ReconstructNeed::ParityMask`, and write all live slots concurrently
    /// via `join_opt_array::<MAX_PARITY>`.
    ///
    /// When `advance_cursors` is true (`rebuild_step`), advances `cursors[j]`
    /// for every slot whose write succeeded. Fatal write errors drop only the
    /// failed slot from `active_mask` (allowing sibling syncing parities to
    /// finish), propagating `Err` only if ALL active slots failed fatally or
    /// any slot hit a transient error.
    #[allow(clippy::too_many_arguments)]
    async fn sync_parity_one_chunk(
        &self,
        tok: SweepToken<'_, RebuildState, RebuildBufs>,
        off: u64,
        rec_span: usize,
        chunk_mask: u8,
        active_mask: &mut u8,
        cursors: &mut [u64; MAX_PARITY],
        advance_cursors: bool,
        bufs: &mut RebuildBufs,
    ) -> Result<(), ArrayError> {
        let n = self.data.len();
        let _guard = self
            .locks
            .lock(self.lock_range(off, off + rec_span as u64))
            .await;
        tok.ensure_current()?;

        // Drop any parity that left `Syncing` while waiting on the lock.
        let mut live_mask = 0u8;
        for (j, p) in self.parity.iter().enumerate() {
            let bit = 1u8 << j;
            if (*active_mask & bit) != 0 && p.health() != DiskHealth::Syncing {
                *active_mask &= !bit;
            }
            if (chunk_mask & bit) != 0 && (*active_mask & bit) != 0 {
                live_mask |= bit;
            }
        }
        if *active_mask == 0 {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        if live_mask == 0 {
            return Ok(());
        }

        let rec_res = self
            .reconstruct_span_into(
                off,
                rec_span,
                ReconstructNeed::ParityMask(live_mask),
                None,
                None,
                &mut bufs.members,
                &mut bufs.reconstructed,
            )
            .await;
        tok.ensure_current()?;
        rec_res?;

        // Re-check liveness after survivor reads and issue concurrent writes to
        // all live target parities (strictly drain-all via `join_opt_array`).
        let mut write_mask = 0u8;
        for j in 0..self.parity.len() {
            let bit = 1u8 << j;
            if (live_mask & bit) == 0 {
                continue;
            }
            if self.parity[j].health() != DiskHealth::Syncing {
                *active_mask &= !bit;
                continue;
            }
            if !bufs.reconstructed[n + j] {
                return Err(ArrayError::Geometry("sync parity target not missing"));
            }
            bufs.members[n + j].set_len(rec_span);
            write_mask |= bit;
        }
        if *active_mask == 0 {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        if write_mask == 0 {
            return Ok(());
        }

        let results = {
            let mut futs = [const { None }; MAX_PARITY];
            for (j, (dst, buf)) in futs
                .iter_mut()
                .zip(bufs.members[n..].iter())
                .enumerate()
                .take(self.parity.len())
            {
                if (write_mask & (1u8 << j)) != 0 {
                    *dst = Some(self.parity[j].write_rebuilding(off, buf));
                }
            }
            join_opt_array(futs).await
        };
        tok.ensure_current()?;

        let (first_transient, last_fatal) =
            fold_parity_sync_results(results, self.parity.len(), active_mask, |j| {
                if advance_cursors {
                    cursors[j] = off + rec_span as u64;
                }
            });
        if let Some(e) = first_transient {
            return Err(e.into());
        }
        if *active_mask == 0 {
            return Err(last_fatal.unwrap_or(DevError::Dead).into());
        }
        Ok(())
    }

    /// Flush and promote (`Syncing -> Healthy`) every active syncing parity
    /// slot whose cursor has reached `total` (`parity_cover`).
    async fn try_promote_finished_parities(
        &self,
        step: &mut SweepStepGuard<'_, RebuildState, RebuildBufs>,
        active_mask: &mut u8,
        cursors: &[u64; MAX_PARITY],
        any_promoted: &mut bool,
        total: u64,
    ) -> Result<(), ArrayError> {
        let mut ready_mask = 0u8;
        for j in 0..self.parity.len() {
            let bit = 1u8 << j;
            if (*active_mask & bit) == 0 {
                continue;
            }
            if self.parity[j].health() != DiskHealth::Syncing {
                *active_mask &= !bit;
                continue;
            }
            if cursors[j] >= total {
                ready_mask |= bit;
            }
        }
        if ready_mask == 0 {
            return Ok(());
        }

        let results = {
            let mut futs = [const { None }; MAX_PARITY];
            for (j, dst) in futs.iter_mut().enumerate().take(self.parity.len()) {
                if (ready_mask & (1u8 << j)) != 0 {
                    *dst = Some(self.parity[j].flush_rebuilding());
                }
            }
            join_opt_array(futs).await
        };
        step.ensure_current()?;

        let mut promoted_mask = 0u8;
        let (first_transient, _) =
            fold_parity_sync_results(results, self.parity.len(), active_mask, |j| {
                // Re-check after flush await: an admin `fail` during flush
                // must never be overwritten back to `Healthy`.
                if self.parity[j].health() == DiskHealth::Syncing {
                    let promoted = self.parity[j].promote_rebuilding_to_healthy();
                    debug_assert!(promoted);
                    *any_promoted = true;
                    log::info!(
                        "parity sync of {:?} complete ({total} bytes)",
                        DiskRef::Parity(j as u32)
                    );
                }
                promoted_mask |= 1u8 << j;
            });
        *active_mask &= !promoted_mask;

        let mask_now = *active_mask;
        let promoted_now = *any_promoted;
        let _ = step.token().update_state(|st| {
            if let RebuildMode::ParitySync {
                active_mask: ref mut am,
                any_promoted: ref mut ap,
                ..
            } = st.mode
            {
                *am = mask_now;
                *ap = promoted_now;
            }
        });

        if let Some(e) = first_transient {
            return Err(e.into());
        }
        Ok(())
    }

    /// If `step` is STILL the active rebuild generation and all targets left
    /// `Rebuilding` (spare died or admin failed it), clear the dead rebuild
    /// state. Dead slots already drop handles by construction.
    fn cleanup_dead_rebuild(&self, step: &mut SweepStepGuard<'_, RebuildState, RebuildBufs>) {
        if !step.is_current() {
            return;
        }
        let is_dead = step
            .read_state(|st| match st.mode {
                RebuildMode::Single { target } => {
                    self.member_mut(target).health() != DiskHealth::Rebuilding
                }
                RebuildMode::ParitySync { active_mask, .. } => !(0..self.parity.len()).any(|j| {
                    (active_mask & (1u8 << j)) != 0
                        && self.parity[j].health() == DiskHealth::Syncing
                }),
            })
            .unwrap_or(false);
        if is_dead {
            let _ = step.abort_if_current();
        }
    }

    /// Advance the in-flight rebuild or parallel parity sync by up to
    /// `max_bytes` bytes (streaming in [`SWEEP_CHUNK_BYTES`] chunks, rounding
    /// positive budgets up to `io_align`). Resumable and executor-agnostic: the
    /// caller (coordinator, sim, or CLI-driven loop) decides pacing. Coexists
    /// with live IO via the stripe locks.
    pub async fn rebuild_step(&self, max_bytes: u64) -> Result<RebuildReport, ArrayError> {
        let (mut step, (report, mode, read_errors_base)) = self
            .rebuild
            .begin_existing(
                ArrayError::Geometry("no rebuild in progress"),
                |st| (st.report, st.mode, st.read_errors_base),
                |st, _| max_bytes > 0 && st.report.progress.cursor < st.report.progress.total,
                || RebuildBufs::new(self.data.len() + self.parity.len(), self.sweep_buf_len()),
            )
            .await?;
        let res = match mode {
            RebuildMode::Single { target } => {
                self.rebuild_single_step_inner(
                    &mut step,
                    report,
                    target,
                    read_errors_base,
                    max_bytes,
                )
                .await
            }
            RebuildMode::ParitySync {
                active_mask,
                cursors,
                any_promoted,
            } => {
                self.rebuild_parity_sync_step_inner(
                    &mut step,
                    report,
                    active_mask,
                    cursors,
                    any_promoted,
                    read_errors_base,
                    max_bytes,
                )
                .await
            }
        };
        if res.is_err() {
            self.cleanup_dead_rebuild(&mut step);
        }
        res
    }

    async fn rebuild_single_step_inner(
        &self,
        step: &mut SweepStepGuard<'_, RebuildState, RebuildBufs>,
        mut report: RebuildReport,
        target_ref: DiskRef,
        read_errors_base: u64,
        max_bytes: u64,
    ) -> Result<RebuildReport, ArrayError> {
        let target = self.member_mut(target_ref);
        let total = report.progress.total;
        let target_idx = match target_ref {
            DiskRef::Data(i) => i as usize,
            DiskRef::Parity(j) => self.data.len() + j as usize,
        };

        step.ensure_current()?;
        if target.health() != DiskHealth::Rebuilding {
            return Err(ArrayError::Dev(DevError::Dead));
        }

        if let (tok, Some(bufs)) = step.split_mut() {
            let mut remaining = max_bytes;
            while remaining > 0 && report.progress.cursor < total {
                let off = report.progress.cursor;
                let raw_span = self.clamp_step_span(self.parity_cover - off, remaining);
                let rec_span = self.clamp_to_unhealthy_data_boundary(off, raw_span);
                let write_len = (total - off).min(rec_span as u64) as usize;
                self.rebuild_one_chunk(tok, target_ref, target_idx, off, rec_span, write_len, bufs)
                    .await?;
                report.progress.cursor += write_len as u64;
                remaining = remaining.saturating_sub(write_len as u64);
                report = self.refresh_report(report, read_errors_base);
                tok.update_state(|st| st.report = report)?;
            }
        }

        report = self.refresh_report(report, read_errors_base);
        report.progress.done = report.progress.cursor >= total;
        if report.progress.done {
            step.ensure_current()?;
            if target.health() != DiskHealth::Rebuilding {
                return Err(ArrayError::Dev(DevError::Dead));
            }
            let flush_res = target.flush_rebuilding().await;
            step.ensure_current()?;
            flush_res?;
            // Re-check after the flush await: an admin `fail` during flush
            // must never be overwritten back to `Healthy`.
            if target.health() != DiskHealth::Rebuilding {
                return Err(ArrayError::Dev(DevError::Dead));
            }
            step.finish()?;
            let promoted = target.promote_rebuilding_to_healthy();
            debug_assert!(promoted);
            log::info!("rebuild of {:?} complete ({total} bytes)", target_ref);
        }
        Ok(report)
    }

    #[allow(clippy::too_many_arguments)]
    async fn rebuild_parity_sync_step_inner(
        &self,
        step: &mut SweepStepGuard<'_, RebuildState, RebuildBufs>,
        mut report: RebuildReport,
        mut active_mask: u8,
        mut cursors: [u64; MAX_PARITY],
        mut any_promoted: bool,
        read_errors_base: u64,
        max_bytes: u64,
    ) -> Result<RebuildReport, ArrayError> {
        let total = report.progress.total;
        step.ensure_current()?;

        // Immediately flush & promote any target that started already at `total`.
        self.try_promote_finished_parities(
            step,
            &mut active_mask,
            &cursors,
            &mut any_promoted,
            total,
        )
        .await?;

        if let (tok, Some(bufs)) = step.split_mut() {
            let mut remaining = max_bytes;
            while remaining > 0 && active_mask != 0 {
                // Prune any parity that failed concurrently (e.g. live guest write or admin fail).
                for (j, p) in self.parity.iter().enumerate() {
                    let bit = 1u8 << j;
                    if (active_mask & bit) != 0 && p.health() != DiskHealth::Syncing {
                        active_mask &= !bit;
                    }
                }
                if active_mask == 0 {
                    break;
                }
                let off = min_active_cursor(active_mask, &cursors, self.parity.len(), total);
                if off >= total {
                    break;
                }

                let raw_span = self.clamp_step_span(total - off, remaining);
                let mut rec_span = self.clamp_to_unhealthy_data_boundary(off, raw_span);
                // Clamp so this chunk never straddles a peer parity's resumed cursor,
                // guaranteeing parities below their resumed cursor skip writes strictly.
                for (j, &cj) in cursors.iter().enumerate().take(self.parity.len()) {
                    if (active_mask & (1u8 << j)) != 0 && off < cj && cj < off + rec_span as u64 {
                        rec_span = (cj - off) as usize;
                    }
                }
                let mut chunk_mask = 0u8;
                for (j, &cj) in cursors.iter().enumerate().take(self.parity.len()) {
                    if (active_mask & (1u8 << j)) != 0 && cj == off {
                        chunk_mask |= 1u8 << j;
                    }
                }
                debug_assert!(chunk_mask != 0);

                let chunk_res = self
                    .sync_parity_one_chunk(
                        tok,
                        off,
                        rec_span,
                        chunk_mask,
                        &mut active_mask,
                        &mut cursors,
                        true,
                        bufs,
                    )
                    .await;
                report.progress.cursor =
                    min_active_cursor(active_mask, &cursors, self.parity.len(), total);
                report = self.refresh_report(report, read_errors_base);
                let _ = tok.update_state(|st| {
                    st.report = report;
                    st.mode = RebuildMode::ParitySync {
                        active_mask,
                        cursors,
                        any_promoted,
                    };
                });
                chunk_res?;
                remaining = remaining.saturating_sub(rec_span as u64);
            }
        }

        self.try_promote_finished_parities(
            step,
            &mut active_mask,
            &cursors,
            &mut any_promoted,
            total,
        )
        .await?;

        report.progress.cursor = min_active_cursor(active_mask, &cursors, self.parity.len(), total);
        report = self.refresh_report(report, read_errors_base);
        if active_mask == 0 {
            if !any_promoted {
                return Err(ArrayError::Dev(DevError::Dead));
            }
            report.progress.cursor = total;
            report.progress.done = true;
            step.finish()?;
        } else {
            report.progress.done = false;
            step.token().update_state(|st| {
                st.report = report;
                st.mode = RebuildMode::ParitySync {
                    active_mask,
                    cursors,
                    any_promoted,
                };
            })?;
        }
        Ok(report)
    }

    /// Recompute every stripe in the listed dirty `regions` onto an active
    /// `Rebuilding` member (single replacement or parallel syncing parities)
    /// under `io_align`-unit stripe locks, then flush the target(s). Used
    /// before resuming a crashed rebuild/sync whose `checkpoints.state` entry
    /// had `clean_pause == false`.
    pub async fn rebuild_regions(&self, regions: &[u64]) -> Result<(), ArrayError> {
        let (mut step, mode) = self
            .rebuild
            .begin_existing(
                ArrayError::Geometry("no rebuild in progress"),
                |st| st.mode,
                |_, _| !regions.is_empty(),
                || RebuildBufs::new(self.data.len() + self.parity.len(), self.sweep_buf_len()),
            )
            .await?;
        if regions.is_empty() {
            return Ok(());
        }
        let res = match mode {
            RebuildMode::Single { target } => {
                self.rebuild_single_regions_inner(&mut step, target, regions)
                    .await
            }
            RebuildMode::ParitySync {
                active_mask,
                cursors,
                ..
            } => {
                self.rebuild_parity_sync_regions_inner(&mut step, active_mask, cursors, regions)
                    .await
            }
        };
        if res.is_err() {
            self.cleanup_dead_rebuild(&mut step);
        }
        res
    }

    async fn rebuild_single_regions_inner(
        &self,
        step: &mut SweepStepGuard<'_, RebuildState, RebuildBufs>,
        target_ref: DiskRef,
        regions: &[u64],
    ) -> Result<(), ArrayError> {
        let region_size = self.layout.region_size();
        let align = u64::from(self.io_align);
        let target = self.member_mut(target_ref);
        let (target_idx, total) = match target_ref {
            DiskRef::Data(i) => (i as usize, target.len()),
            DiskRef::Parity(j) => (self.data.len() + j as usize, self.parity_cover),
        };

        step.ensure_current()?;
        if target.health() != DiskHealth::Rebuilding {
            return Err(ArrayError::Dev(DevError::Dead));
        }

        let mut sorted = regions.to_vec();
        sorted.sort_unstable();
        sorted.dedup();

        if let (tok, Some(bufs)) = step.split_mut() {
            for r in sorted {
                let rstart = r.saturating_mul(region_size);
                let rend = rstart.saturating_add(region_size).min(total);
                let mut off = rstart;
                while off < rend {
                    let region_rem = rend - off;
                    let raw_span = align_up(region_rem, align)
                        .min(self.parity_cover - off)
                        .min(SWEEP_CHUNK_BYTES) as usize;
                    let rec_span = self.clamp_to_unhealthy_data_boundary(off, raw_span);
                    let write_len = region_rem.min(rec_span as u64) as usize;
                    self.rebuild_one_chunk(
                        tok, target_ref, target_idx, off, rec_span, write_len, bufs,
                    )
                    .await?;
                    off += write_len as u64;
                }
            }
        }
        let flush_res = target.flush_rebuilding().await;
        step.ensure_current()?;
        flush_res?;
        if target.health() != DiskHealth::Rebuilding {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        Ok(())
    }

    async fn rebuild_parity_sync_regions_inner(
        &self,
        step: &mut SweepStepGuard<'_, RebuildState, RebuildBufs>,
        mut active_mask: u8,
        mut cursors: [u64; MAX_PARITY],
        regions: &[u64],
    ) -> Result<(), ArrayError> {
        let region_size = self.layout.region_size();
        let align = u64::from(self.io_align);
        let total = self.parity_cover;

        step.ensure_current()?;

        let mut sorted = regions.to_vec();
        sorted.sort_unstable();
        sorted.dedup();

        if let (tok, Some(bufs)) = step.split_mut() {
            for r in sorted {
                let rstart = r.saturating_mul(region_size);
                let rend = rstart.saturating_add(region_size).min(total);
                let mut max_end = 0u64;
                for (j, &cj) in cursors.iter().enumerate().take(self.parity.len()) {
                    if (active_mask & (1u8 << j)) != 0
                        && self.parity[j].health() == DiskHealth::Syncing
                    {
                        max_end = max_end.max(cj.min(rend));
                    }
                }
                let mut off = rstart;
                while off < max_end && active_mask != 0 {
                    let rem = max_end - off;
                    let raw_span =
                        align_up(rem, align).min(total - off).min(SWEEP_CHUNK_BYTES) as usize;
                    let mut rec_span = self.clamp_to_unhealthy_data_boundary(off, raw_span);
                    for (j, &cj) in cursors.iter().enumerate().take(self.parity.len()) {
                        if (active_mask & (1u8 << j)) != 0 && off < cj && cj < off + rec_span as u64
                        {
                            rec_span = (cj - off) as usize;
                        }
                    }
                    let mut chunk_mask = 0u8;
                    for (j, &cj) in cursors.iter().enumerate().take(self.parity.len()) {
                        if (active_mask & (1u8 << j)) != 0
                            && self.parity[j].health() == DiskHealth::Syncing
                            && off < cj
                        {
                            chunk_mask |= 1u8 << j;
                        }
                    }
                    if chunk_mask == 0 {
                        break;
                    }
                    let chunk_res = self
                        .sync_parity_one_chunk(
                            tok,
                            off,
                            rec_span,
                            chunk_mask,
                            &mut active_mask,
                            &mut cursors,
                            false,
                            bufs,
                        )
                        .await;
                    let _ = tok.update_state(|st| {
                        if let RebuildMode::ParitySync {
                            active_mask: ref mut am,
                            ..
                        } = st.mode
                        {
                            *am = active_mask;
                        }
                    });
                    chunk_res?;
                    off += rec_span as u64;
                }
            }
        }

        // Flush every surviving active syncing parity concurrently.
        let results = {
            let mut futs = [const { None }; MAX_PARITY];
            for (j, dst) in futs.iter_mut().enumerate().take(self.parity.len()) {
                if (active_mask & (1u8 << j)) != 0 && self.parity[j].health() == DiskHealth::Syncing
                {
                    *dst = Some(self.parity[j].flush_rebuilding());
                }
            }
            join_opt_array(futs).await
        };
        step.ensure_current()?;

        let (first_transient, last_fatal) =
            fold_parity_sync_results(results, self.parity.len(), &mut active_mask, |_| {});
        let _ = step.token().update_state(|st| {
            if let RebuildMode::ParitySync {
                active_mask: ref mut am,
                ..
            } = st.mode
            {
                *am = active_mask;
            }
        });
        if let Some(e) = first_transient {
            return Err(e.into());
        }
        if active_mask == 0 {
            return Err(last_fatal.unwrap_or(DevError::Dead).into());
        }
        Ok(())
    }
}
