//! Unified online parity sync (`ArrayCore::parity_sync`):
//! - [`ArrayCore::replace_parity_disk_at_cursor`]: swap a fresh spare +
//!   all-dirty intent log in for a `Failed`/`Absent` parity member
//!   (`is_replacement = true`, cancellable via [`ArrayCore::cancel_parity_sync`]).
//! - [`ArrayCore::start_parity_sync_at_cursor`]: populate `1..=MAX_PARITY`
//!   already-installed `ParitySlotState::Syncing` parity slots
//!   (`is_replacement = false`, detachable via [`ArrayCore::detach_parity_sync`])
//!   in a single data-read pass with per-parity start cursors and concurrent
//!   `join_opt_array::<MAX_PARITY>` writes and flushes.

use serde::{Deserialize, Serialize};

use crate::blockdev::{BlockDev, DevError, DevResult};
use crate::disk::ParityDiskManager;
use crate::disk_ref::DiskRef;
use crate::intent::IntentLog;
use crate::layout::{SWEEP_CHUNK_BYTES, align_up};
use crate::parity::MAX_PARITY;

use super::status::{OpKind, OpUnit, Progress};
use super::sweep::{MemberCodewordBufs, SweepStepGuard, SweepToken};
use super::{ArrayCore, ArrayError, DiskHealth, ParityMask, join_parity_opt};

/// Progress + counters of an online parity sync (single-disk parity
/// replacement or single-pass parallel newly-added parity sync), returned by
/// every [`ArrayCore::parity_sync_step`] and snapshottable in flight via
/// [`ArrayCore::parity_sync_report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParitySyncReport {
    /// Byte cursor over `parity_cover` (`min` active target cursor while any
    /// target is active, `total` once all targets finish).
    pub progress: Progress,
    /// Array-wide read errors observed since this parity sync started.
    pub read_errors: u64,
    /// Number of parity targets currently still syncing.
    pub active_disks: u32,
    /// Number of parity targets promoted `Syncing -> Healthy` during this run.
    pub promoted_disks: u32,
    /// Number of parity targets that failed fatally during this run.
    pub failed_disks: u32,
    /// Bitmask of role-local parity indices (`1 << j`) currently actively
    /// syncing in this run. Allows UI layers to attribute active progress
    /// strictly to active targets and mark queued peers as `syncing (queued)`.
    #[serde(default)]
    pub active_slot_mask: u8,
}

impl ParitySyncReport {
    /// True iff role-local parity slot `slot` (`0..MAX_PARITY`) is currently
    /// actively syncing in this run.
    pub const fn is_slot_active(&self, slot: u8) -> bool {
        slot < MAX_PARITY as u8 && (self.active_slot_mask & (1u8 << slot)) != 0
    }

    /// True iff `dref` is a parity member currently actively syncing in this
    /// run.
    pub const fn includes_target(&self, dref: DiskRef) -> bool {
        match dref {
            DiskRef::Parity(j) if j < MAX_PARITY as u32 => self.is_slot_active(j as u8),
            DiskRef::Data(_) | DiskRef::Parity(_) => false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TargetStatus {
    Active,
    Promoted,
    Failed,
}

#[derive(Clone, Copy)]
struct ParitySyncTarget {
    cursor: u64,
    status: TargetStatus,
}

/// In-flight parity-sync state (buffers and generation lifecycle are managed
/// by [`super::sweep::SweepSlot`]).
#[derive(Clone, Copy)]
pub(super) struct ParitySyncState {
    targets: [Option<ParitySyncTarget>; MAX_PARITY],
    total: u64,
    /// `true` for replacement (`replace_parity_disk_at_cursor`, cancellable);
    /// `false` for newly-added parity sync (`start_parity_sync_at_cursor`,
    /// detachable only).
    is_replacement: bool,
    /// `stats().read_errors` when this parity sync began.
    read_errors_base: u64,
}

impl ParitySyncState {
    fn is_active(&self, j: usize) -> bool {
        self.targets
            .get(j)
            .and_then(|s| *s)
            .is_some_and(|t| t.status == TargetStatus::Active)
    }

    fn active_count(&self) -> u32 {
        self.targets
            .iter()
            .flatten()
            .filter(|t| t.status == TargetStatus::Active)
            .count() as u32
    }

    fn promoted_count(&self) -> u32 {
        self.targets
            .iter()
            .flatten()
            .filter(|t| t.status == TargetStatus::Promoted)
            .count() as u32
    }

    fn min_active_cursor(&self) -> u64 {
        self.targets
            .iter()
            .flatten()
            .filter(|t| t.status == TargetStatus::Active)
            .map(|t| t.cursor)
            .min()
            .unwrap_or(self.total)
    }

    fn max_active_cursor(&self) -> u64 {
        self.targets
            .iter()
            .flatten()
            .filter(|t| t.status == TargetStatus::Active)
            .map(|t| t.cursor)
            .max()
            .unwrap_or(0)
    }

    /// Mark any `Active` target whose underlying parity slot has left
    /// `DiskHealth::Syncing` (external `fail_disk`, `mark_absent`, or fatal
    /// concurrent guest write) as `TargetStatus::Failed`.
    fn prune_dead<D: BlockDev>(&mut self, parity: &[ParityDiskManager<D>]) {
        for (j, slot) in self.targets.iter_mut().enumerate().take(parity.len()) {
            if let Some(t) = slot
                && t.status == TargetStatus::Active
                && parity[j].health() != DiskHealth::Syncing
            {
                t.status = TargetStatus::Failed;
            }
        }
    }

    /// Clamp `span` so this chunk never straddles an active peer parity's
    /// resumed cursor.
    fn clamp_to_peer_cursors(&self, off: u64, mut span: usize, parity_len: usize) -> usize {
        for slot in self.targets.iter().take(parity_len) {
            if let Some(t) = slot
                && t.status == TargetStatus::Active
                && off < t.cursor
                && t.cursor < off + span as u64
            {
                span = (t.cursor - off) as usize;
            }
        }
        span
    }

    /// Fold concurrent `[Option<DevResult<()>>; MAX_PARITY]` write/flush
    /// outcomes into `self.targets`, marking fatally-failed slots `Failed`
    /// while preserving `last_fatal`, running `on_ok(j, target)` on each
    /// succeeding slot, and returning the first transient error if any.
    fn fold_results(
        &mut self,
        results: [Option<DevResult<()>>; MAX_PARITY],
        parity_len: usize,
        last_fatal: &mut Option<DevError>,
        mut on_ok: impl FnMut(usize, &mut ParitySyncTarget),
    ) -> Option<DevError> {
        let mut first_transient: Option<DevError> = None;
        for (j, res) in results.into_iter().enumerate().take(parity_len) {
            let Some(r) = res else { continue };
            let Some(t) = self.targets[j].as_mut() else {
                continue;
            };
            match r {
                Ok(()) => on_ok(j, t),
                Err(e) if e.is_fatal() => {
                    t.status = TargetStatus::Failed;
                    *last_fatal = Some(e);
                }
                Err(e) => {
                    first_transient.get_or_insert(e);
                }
            }
        }
        first_transient
    }

    fn report(&self, total_read_errors: u64, done: bool) -> ParitySyncReport {
        let mut active_disks = 0u32;
        let mut promoted_disks = 0u32;
        let mut failed_disks = 0u32;
        let mut active_slot_mask = 0u8;
        let mut min_cursor = self.total;
        for (j, slot) in self.targets.iter().enumerate() {
            let Some(t) = slot else { continue };
            match t.status {
                TargetStatus::Active => {
                    active_disks += 1;
                    active_slot_mask |= 1u8 << j;
                    min_cursor = min_cursor.min(t.cursor);
                }
                TargetStatus::Promoted => promoted_disks += 1,
                TargetStatus::Failed => failed_disks += 1,
            }
        }
        ParitySyncReport {
            progress: Progress {
                kind: OpKind::SyncParity,
                unit: OpUnit::Bytes,
                cursor: if done { self.total } else { min_cursor },
                total: self.total,
                done,
            },
            read_errors: total_read_errors.saturating_sub(self.read_errors_base),
            active_disks,
            promoted_disks,
            failed_disks,
            active_slot_mask,
        }
    }
}

impl<D: BlockDev> ArrayCore<D> {
    /// Clear any stale `self.parity_sync` whose active targets have all left
    /// `Syncing`.
    pub(super) fn clear_stale_dead_parity_sync(&self) {
        self.parity_sync.clear_if(|st| {
            !(0..self.parity.len())
                .any(|j| st.is_active(j) && self.parity[j].health() == DiskHealth::Syncing)
        });
    }

    /// Swap a fresh parity spare + all-dirty intent log in for a
    /// `Failed`/`Absent` parity member and start syncing from byte offset `0`.
    /// Delegates to [`Self::replace_parity_disk_at_cursor`].
    #[cfg(any(test, feature = "test-utils"))]
    pub fn replace_parity_disk(
        &self,
        parity_idx: usize,
        new_dev: D,
        new_intent: IntentLog<D>,
    ) -> Result<(), ArrayError> {
        self.replace_parity_disk_at_cursor(parity_idx, new_dev, new_intent, 0)
    }

    /// Swap a spare device + freshly formatted all-dirty intent log in for a
    /// `Failed`/`Absent` parity member and start or resume parity sync at
    /// `start_bytes` (`is_replacement = true`, cancellable via
    /// [`Self::cancel_parity_sync`]).
    ///
    /// Rejects invalid geometry or unaligned cursors without mutating any disk
    /// state. [`Self::parity_sync_step`] populates `start_bytes..parity_cover`,
    /// flushes the spare, and promotes it `Syncing -> Healthy`.
    pub fn replace_parity_disk_at_cursor(
        &self,
        parity_idx: usize,
        new_dev: D,
        new_intent: IntentLog<D>,
        start_bytes: u64,
    ) -> Result<(), ArrayError> {
        let target = self
            .parity
            .get(parity_idx)
            .ok_or(ArrayError::NoSuchDevice)?;
        match target.health() {
            DiskHealth::Failed | DiskHealth::Absent => {}
            DiskHealth::Healthy
            | DiskHealth::Rebuilding
            | DiskHealth::Syncing
            | DiskHealth::Clearing
            | DiskHealth::ClearingFailed => {
                return Err(ArrayError::Geometry("replace target is not failed"));
            }
        }
        self.clear_stale_dead_data_rebuild();
        self.clear_stale_dead_parity_sync();
        if self.data_rebuild.is_active() || self.parity_sync.is_active() {
            return Err(ArrayError::Geometry(
                "another rebuild or parity sync is in progress",
            ));
        }

        let total = self.parity_cover;
        self.validate_replacement_dev(&new_dev, total)?;
        self.validate_aligned_cursor(
            start_bytes,
            total,
            "rebuild start_bytes exceeds total bytes",
            "rebuild start_bytes is not aligned to array io_align",
        )?;
        if new_intent.params().region_size() != self.layout.region_size()
            || new_intent.params().region_count()
                < self.parity_cover.div_ceil(self.layout.region_size())
        {
            return Err(ArrayError::Geometry("replacement intent log geometry"));
        }

        let evicted_metrics = target.install_replacement(new_dev, new_intent);
        self.archive_retired_metrics(evicted_metrics);

        let mut targets = [None; MAX_PARITY];
        targets[parity_idx] = Some(ParitySyncTarget {
            cursor: start_bytes,
            status: TargetStatus::Active,
        });
        let bufs = (start_bytes < total).then(|| {
            MemberCodewordBufs::new(self.data.len() + self.parity.len(), self.sweep_buf_len())
        });
        self.parity_sync.install(
            ParitySyncState {
                targets,
                total,
                is_replacement: true,
                read_errors_base: self.stats().read_errors,
            },
            bufs,
        );
        Ok(())
    }

    /// Start or resume a single-pass parallel parity sync over `1..=MAX_PARITY`
    /// already-installed `ParitySlotState::Syncing` parity slots (newly added
    /// `MemberState::Syncing` parity disks booted via
    /// [`super::ParityMemberInit::Syncing`]; `is_replacement = false`,
    /// detachable via [`Self::detach_parity_sync`]).
    pub fn start_parity_sync_at_cursor(&self, targets: &[(usize, u64)]) -> Result<(), ArrayError> {
        if targets.is_empty() || targets.len() > MAX_PARITY {
            return Err(ArrayError::Geometry("invalid parity sync target count"));
        }
        self.clear_stale_dead_data_rebuild();
        self.clear_stale_dead_parity_sync();
        if self.data_rebuild.is_active() || self.parity_sync.is_active() {
            return Err(ArrayError::Geometry(
                "another rebuild or parity sync is in progress",
            ));
        }

        let total = self.parity_cover;
        let mut slots = [None; MAX_PARITY];
        for &(j, start_bytes) in targets {
            if j >= self.parity.len() {
                return Err(ArrayError::Geometry("parity sync index out of range"));
            }
            if slots[j].is_some() {
                return Err(ArrayError::Geometry("duplicate parity sync target"));
            }
            if self.parity[j].health() != DiskHealth::Syncing {
                return Err(ArrayError::Geometry("parity sync target is not syncing"));
            }
            self.validate_aligned_cursor(
                start_bytes,
                total,
                "rebuild start_bytes exceeds total bytes",
                "rebuild start_bytes is not aligned to array io_align",
            )?;
            slots[j] = Some(ParitySyncTarget {
                cursor: start_bytes,
                status: TargetStatus::Active,
            });
        }

        let state = ParitySyncState {
            targets: slots,
            total,
            is_replacement: false,
            read_errors_base: self.stats().read_errors,
        };
        let bufs = (state.min_active_cursor() < total).then(|| {
            MemberCodewordBufs::new(self.data.len() + self.parity.len(), self.sweep_buf_len())
        });
        self.parity_sync.install(state, bufs);
        Ok(())
    }

    /// Snapshot per-parity cursors for an active parity sync (`Some(cursor)`
    /// for each parity slot still actively syncing, `None` otherwise). Returns
    /// `None` when no parity sync is active.
    pub fn parity_sync_cursors(&self) -> Option<[Option<u64>; MAX_PARITY]> {
        self.parity_sync.with_state(|st| {
            let mut out = [None; MAX_PARITY];
            for (j, slot) in st.targets.iter().enumerate().take(self.parity.len()) {
                if let Some(t) = slot
                    && t.status == TargetStatus::Active
                {
                    out[j] = Some(t.cursor);
                }
            }
            out
        })
    }

    /// Concurrently flush every parity slot currently in [`DiskHealth::Syncing`]
    /// via `ParityDiskManager::flush_syncing` (zero stall to guest data disks;
    /// updates parity metrics and self-marks fatally-failed parities `Failed`).
    pub async fn flush_syncing_parities(&self) -> [Option<DevResult<()>>; MAX_PARITY] {
        join_parity_opt(self.parity.len(), |j| {
            (self.parity[j].health() == DiskHealth::Syncing).then(|| self.parity[j].flush_syncing())
        })
        .await
    }

    /// Live snapshot of the in-flight parity sync, if one is running.
    pub fn parity_sync_report(&self) -> Option<ParitySyncReport> {
        self.parity_sync
            .with_state(|st| st.report(self.stats().read_errors, false))
    }

    /// Cancel an active **replacement** parity sync (`is_replacement == true`),
    /// returning the target parity slot from `Syncing` back to `Failed`
    /// (without inflating `disks_failed`), immediately releasing the spare
    /// device and intent handles, and returning the partial
    /// [`ParitySyncReport`]. Returns `None` if no replacement parity sync is
    /// active (refuses to cancel a newly-added `start_parity_sync_at_cursor`
    /// run).
    pub fn cancel_parity_sync(&self) -> Option<ParitySyncReport> {
        let is_replacement = self
            .parity_sync
            .with_state(|st| st.is_replacement)
            .unwrap_or(false);
        if !is_replacement {
            return None;
        }
        let st = self.parity_sync.cancel()?;
        let report = st.report(self.stats().read_errors, false);
        for (j, slot) in st.targets.iter().enumerate().take(self.parity.len()) {
            if let Some(t) = slot
                && t.status == TargetStatus::Active
            {
                self.parity[j].cancel_syncing();
            }
        }
        Some(report)
    }

    /// Detach an active **newly-added** parity sync (`is_replacement == false`)
    /// without reverting any surviving syncing parity out of
    /// `ParitySlotState::Syncing`.
    ///
    /// Frees `MemberCodewordBufs` and clears `self.parity_sync` so subsequent
    /// operations (e.g. online `replace_data_disk_at_cursor`) are not blocked
    /// after a transient error or shutdown, while keeping healthy syncing
    /// parities in `Syncing` so they keep receiving live delta writes and
    /// resume cleanly on next boot. Returns `None` if no newly-added parity
    /// sync is active (refuses to detach a replacement parity sync).
    pub fn detach_parity_sync(&self) -> Option<ParitySyncReport> {
        let is_added_sync = self
            .parity_sync
            .with_state(|st| !st.is_replacement)
            .unwrap_or(false);
        if !is_added_sync {
            return None;
        }
        let st = self.parity_sync.cancel()?;
        Some(st.report(self.stats().read_errors, false))
    }

    fn cleanup_dead_parity_sync(
        &self,
        step: &mut SweepStepGuard<'_, ParitySyncState, MemberCodewordBufs>,
    ) {
        if !step.is_current() {
            return;
        }
        let is_dead = step
            .read_state(|st| {
                !(0..self.parity.len())
                    .any(|j| st.is_active(j) && self.parity[j].health() == DiskHealth::Syncing)
            })
            .unwrap_or(false);
        if is_dead {
            let _ = step.abort_if_current();
        }
    }

    /// Single-pass parity sync chunk: under one `io_align`-unit stripe lock,
    /// read data disks ONCE, compute every parity slot in `chunk_mask` via
    /// `ParityMask`, and write all live slots concurrently via
    /// `join_opt_array::<MAX_PARITY>`.
    ///
    /// When `advance_cursors` is true (`parity_sync_step`), advances each
    /// succeeding slot's cursor to `off + rec_span`. Fatal write errors mark
    /// only the failed slot `Failed` and record `*last_fatal` (allowing sibling
    /// syncing parities to finish).
    #[allow(clippy::too_many_arguments)]
    async fn sync_parity_one_chunk(
        &self,
        tok: SweepToken<'_, ParitySyncState, MemberCodewordBufs>,
        off: u64,
        rec_span: usize,
        chunk_mask: u8,
        st: &mut ParitySyncState,
        advance_cursors: bool,
        last_fatal: &mut Option<DevError>,
        bufs: &mut MemberCodewordBufs,
    ) -> Result<(), ArrayError> {
        let n = self.data.len();
        let _guard = self
            .locks
            .lock(self.lock_range(off, off + rec_span as u64))
            .await;
        tok.ensure_current()?;

        // Drop any parity that left `Syncing` while waiting on the lock.
        st.prune_dead(&self.parity);
        let mut live_mask = 0u8;
        for j in 0..self.parity.len() {
            let bit = 1u8 << j;
            if (chunk_mask & bit) != 0 && st.is_active(j) {
                live_mask |= bit;
            }
        }
        if st.active_count() == 0 || live_mask == 0 {
            return Ok(());
        }

        let rec_res = self
            .reconstruct_span_into(
                off,
                rec_span,
                ParityMask(live_mask),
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
        st.prune_dead(&self.parity);
        let mut write_mask = 0u8;
        for j in 0..self.parity.len() {
            let bit = 1u8 << j;
            if (live_mask & bit) == 0 || !st.is_active(j) {
                continue;
            }
            if !bufs.reconstructed[n + j] {
                return Err(ArrayError::Geometry("sync parity target not missing"));
            }
            write_mask |= bit;
        }
        if st.active_count() == 0 || write_mask == 0 {
            return Ok(());
        }

        let results = join_parity_opt(self.parity.len(), |j| {
            ((write_mask & (1u8 << j)) != 0).then(|| {
                self.parity[j].write_syncing(
                    off,
                    bufs.members[n + j]
                        .as_filled()
                        .expect("reconstructed parity target must be filled"),
                )
            })
        })
        .await;
        tok.ensure_current()?;

        let first_transient = st.fold_results(results, self.parity.len(), last_fatal, |_, t| {
            if advance_cursors {
                t.cursor = off + rec_span as u64;
            }
        });
        st.prune_dead(&self.parity);
        if let Some(e) = first_transient {
            return Err(e.into());
        }
        Ok(())
    }

    /// Flush and promote (`Syncing -> Healthy`) every active syncing parity
    /// slot whose cursor has reached `st.total` (`parity_cover`), preserving
    /// fatal flush errors in `last_fatal` and marking externally failed slots
    /// `TargetStatus::Failed`.
    async fn try_promote_finished_parities(
        &self,
        step: &mut SweepStepGuard<'_, ParitySyncState, MemberCodewordBufs>,
        st: &mut ParitySyncState,
        last_fatal: &mut Option<DevError>,
    ) -> Result<(), ArrayError> {
        st.prune_dead(&self.parity);
        let mut ready_mask = 0u8;
        for (j, slot) in st.targets.iter().enumerate().take(self.parity.len()) {
            if let Some(t) = slot
                && t.status == TargetStatus::Active
                && t.cursor >= st.total
            {
                ready_mask |= 1u8 << j;
            }
        }
        if ready_mask == 0 {
            return Ok(());
        }

        let results = join_parity_opt(self.parity.len(), |j| {
            ((ready_mask & (1u8 << j)) != 0).then(|| self.parity[j].flush_syncing())
        })
        .await;
        step.ensure_current()?;

        let total = st.total;
        let first_transient = st.fold_results(results, self.parity.len(), last_fatal, |j, t| {
            // Re-check after flush await: an admin `fail` or fatal concurrent
            // write during flush must never be overwritten back to `Healthy`.
            if self.parity[j].health() == DiskHealth::Syncing {
                let promoted = self.parity[j].promote_syncing_to_healthy();
                debug_assert!(promoted);
                t.status = TargetStatus::Promoted;
                log::info!(
                    "parity sync of {:?} complete ({total} bytes)",
                    DiskRef::Parity(j as u32),
                );
            } else {
                t.status = TargetStatus::Failed;
            }
        });
        step.token().update_state(|s| *s = *st)?;
        if let Some(e) = first_transient {
            return Err(e.into());
        }
        Ok(())
    }

    /// Advance the in-flight parity sync (replacement or newly added) by up to
    /// `max_bytes` bytes (streaming in [`SWEEP_CHUNK_BYTES`] chunks, rounding
    /// positive budgets up to `io_align`). Resumable and executor-agnostic;
    /// coexists with live IO via stripe locks.
    pub async fn parity_sync_step(&self, max_bytes: u64) -> Result<ParitySyncReport, ArrayError> {
        let (mut step, st) = self
            .parity_sync
            .begin_existing(
                ArrayError::Geometry("no parity sync in progress"),
                |st| *st,
                |st, _| max_bytes > 0 && st.min_active_cursor() < st.total,
                || {
                    MemberCodewordBufs::new(
                        self.data.len() + self.parity.len(),
                        self.sweep_buf_len(),
                    )
                },
            )
            .await?;
        let res = self.parity_sync_step_inner(&mut step, st, max_bytes).await;
        if res.is_err() {
            self.cleanup_dead_parity_sync(&mut step);
        }
        res
    }

    async fn parity_sync_step_inner(
        &self,
        step: &mut SweepStepGuard<'_, ParitySyncState, MemberCodewordBufs>,
        mut st: ParitySyncState,
        max_bytes: u64,
    ) -> Result<ParitySyncReport, ArrayError> {
        let total = st.total;
        let mut last_fatal: Option<DevError> = None;
        step.ensure_current()?;

        // Immediately flush & promote any target that started already at `total`.
        self.try_promote_finished_parities(step, &mut st, &mut last_fatal)
            .await?;

        if let (tok, Some(bufs)) = step.split_mut() {
            let mut remaining = max_bytes;
            while remaining > 0 && st.active_count() > 0 {
                st.prune_dead(&self.parity);
                if st.active_count() == 0 {
                    break;
                }
                let off = st.min_active_cursor();
                if off >= total {
                    break;
                }

                let raw_span = self.clamp_step_span(total - off, remaining);
                let rec_span = st.clamp_to_peer_cursors(
                    off,
                    self.clamp_to_unhealthy_data_boundary(off, raw_span),
                    self.parity.len(),
                );
                let mut chunk_mask = 0u8;
                for (j, slot) in st.targets.iter().enumerate().take(self.parity.len()) {
                    if let Some(t) = slot
                        && t.status == TargetStatus::Active
                        && t.cursor == off
                    {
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
                        &mut st,
                        true,
                        &mut last_fatal,
                        bufs,
                    )
                    .await;
                let _ = tok.update_state(|s| *s = st);
                chunk_res?;
                remaining = remaining.saturating_sub(rec_span as u64);
            }
        }

        self.try_promote_finished_parities(step, &mut st, &mut last_fatal)
            .await?;

        st.prune_dead(&self.parity);
        if st.active_count() == 0 {
            if st.promoted_count() == 0 {
                let _ = step.abort_if_current();
                return Err(last_fatal.unwrap_or(DevError::Dead).into());
            }
            let report = st.report(self.stats().read_errors, true);
            step.finish()?;
            return Ok(report);
        }
        step.token().update_state(|s| *s = st)?;
        Ok(st.report(self.stats().read_errors, false))
    }

    /// Recompute every stripe in `regions` strictly below each active syncing
    /// parity target's cursor (`off < cursor`) under `io_align`-unit stripe
    /// locks, then concurrently flush all surviving active syncing parities.
    /// Used before resuming a crashed parity sync whose `checkpoints.state`
    /// entry had `clean_pause == false`.
    pub async fn parity_sync_regions(&self, regions: &[u64]) -> Result<(), ArrayError> {
        let (mut step, st) = self
            .parity_sync
            .begin_existing(
                ArrayError::Geometry("no parity sync in progress"),
                |st| *st,
                |st, _| !regions.is_empty() && st.max_active_cursor() > 0,
                || {
                    MemberCodewordBufs::new(
                        self.data.len() + self.parity.len(),
                        self.sweep_buf_len(),
                    )
                },
            )
            .await?;
        if regions.is_empty() {
            return Ok(());
        }
        let res = self.parity_sync_regions_inner(&mut step, st, regions).await;
        if res.is_err() {
            self.cleanup_dead_parity_sync(&mut step);
        }
        res
    }

    async fn parity_sync_regions_inner(
        &self,
        step: &mut SweepStepGuard<'_, ParitySyncState, MemberCodewordBufs>,
        mut st: ParitySyncState,
        regions: &[u64],
    ) -> Result<(), ArrayError> {
        let region_size = self.layout.region_size();
        let align = u64::from(self.io_align);
        let total = st.total;
        let mut last_fatal: Option<DevError> = None;

        step.ensure_current()?;
        // Entry liveness guard: if every target already left `Syncing`, fail
        // immediately rather than returning a false `Ok(())`.
        st.prune_dead(&self.parity);
        step.token().update_state(|s| *s = st)?;
        if st.active_count() == 0 {
            return Err(ArrayError::Dev(DevError::Dead));
        }

        let mut sorted = regions.to_vec();
        sorted.sort_unstable();
        sorted.dedup();

        if let (tok, Some(bufs)) = step.split_mut() {
            for r in sorted {
                let rstart = r.saturating_mul(region_size);
                let rend = rstart.saturating_add(region_size).min(total);
                st.prune_dead(&self.parity);
                let mut max_end = 0u64;
                for slot in st.targets.iter().take(self.parity.len()) {
                    if let Some(t) = slot
                        && t.status == TargetStatus::Active
                    {
                        max_end = max_end.max(t.cursor.min(rend));
                    }
                }
                let mut off = rstart;
                while off < max_end && st.active_count() > 0 {
                    let rem = max_end - off;
                    let raw_span =
                        align_up(rem, align).min(total - off).min(SWEEP_CHUNK_BYTES) as usize;
                    let rec_span = st.clamp_to_peer_cursors(
                        off,
                        self.clamp_to_unhealthy_data_boundary(off, raw_span),
                        self.parity.len(),
                    );
                    let mut chunk_mask = 0u8;
                    for (j, slot) in st.targets.iter().enumerate().take(self.parity.len()) {
                        if let Some(t) = slot
                            && t.status == TargetStatus::Active
                            && self.parity[j].health() == DiskHealth::Syncing
                            && off < t.cursor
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
                            &mut st,
                            false,
                            &mut last_fatal,
                            bufs,
                        )
                        .await;
                    let _ = tok.update_state(|s| *s = st);
                    chunk_res?;
                    off += rec_span as u64;
                }
            }
        }

        // Pre-flush liveness guard: ensure surviving targets still exist.
        st.prune_dead(&self.parity);
        step.token().update_state(|s| *s = st)?;
        if st.active_count() == 0 {
            return Err(last_fatal.unwrap_or(DevError::Dead).into());
        }

        // Flush every surviving active syncing parity concurrently.
        let results = join_parity_opt(self.parity.len(), |j| {
            st.is_active(j).then(|| self.parity[j].flush_syncing())
        })
        .await;
        step.ensure_current()?;

        let first_transient =
            st.fold_results(results, self.parity.len(), &mut last_fatal, |_, _| {});
        // Post-flush liveness guard: an external `fail_disk` during an `Ok(())`
        // flush must mark the target Failed (returning `Err(Dead)` if none
        // survive).
        st.prune_dead(&self.parity);
        step.token().update_state(|s| *s = st)?;
        if let Some(e) = first_transient {
            return Err(e.into());
        }
        if st.active_count() == 0 {
            return Err(last_fatal.unwrap_or(DevError::Dead).into());
        }
        Ok(())
    }
}
