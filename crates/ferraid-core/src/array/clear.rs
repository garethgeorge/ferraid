//! Online parallel background clearing of newly added `MemberState::Clearing`
//! data disk(s) and any expanded parity tail `[existing_cover..target_cover)`.
//!
//! Contracts & invariants:
//! - `ClearBufs` holds ONE zeroed 4096-aligned `ZeroedBuf` (`SWEEP_CHUNK_BYTES`),
//!   shared read-only across concurrent waves of up to `DATA_IO_BATCH` (16)
//!   clearing data disks without holding stripe locks.
//! - `existing_cover` is derived directly from `ArrayCore::data` as
//!   `align_up(max(non-Clearing, non-ClearingFailed data lengths), io_align)`.
//! - Expanded parity tail `[existing_cover..target_cover)` is zeroed once across
//!   `writable_parity()` along a shared monotonic `parity_tail_cursor` (under
//!   `IdleClearGate -> RangeLockTable -> IntentLog::mark_dirty`, flushing
//!   parity before promoting any disk whose `align_up(len, io_align) > existing_cover`).
//! - Each clearing disk promotes `Clearing -> Healthy` individually as soon as
//!   its own payload (flushed) AND required parity tail up to
//!   `align_up(d.len(), io_align)` (flushed) are complete.
//! - A fatal I/O error on a clearing disk transitions it strictly
//!   `Clearing -> ClearingFailed` (dropping its handle without marking it
//!   `Failed` or consuming a parity tolerance slot) while healthy sibling
//!   clearing disks continue to completion.

use serde::{Deserialize, Serialize};

use crate::blockdev::{BlockDev, DevError, DevResult, ZeroedBuf};
use crate::checkpoints::{CLEAR_PHASE_PARITY_TAIL, CLEAR_PHASE_PAYLOAD};
use crate::disk_ref::DiskRef;
use crate::layout::{align_down, align_up};
use crate::sync::join::join_opt_array;

use super::status::{OpKind, OpUnit, Progress};
use super::sweep::SweepToken;
use super::{ArrayCore, ArrayError, DATA_IO_BATCH, DiskHealth, VdevIdx};

/// Phase of an online data-disk clearing task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClearPhase {
    /// Zeroing the new data disk's own payload `[0..len_bytes)`.
    Payload,
    /// Zeroing expanded parity tail `[existing_cover..target_cover)` across all
    /// writable parity disks.
    ParityTail,
}

impl ClearPhase {
    /// Encode to the `checkpoints.state` wire `phase` byte.
    pub const fn to_wire(self) -> u8 {
        match self {
            Self::Payload => CLEAR_PHASE_PAYLOAD,
            Self::ParityTail => CLEAR_PHASE_PARITY_TAIL,
        }
    }

    /// Decode from the `checkpoints.state` wire `phase` byte.
    pub const fn from_wire(v: u8) -> Option<Self> {
        match v {
            CLEAR_PHASE_PAYLOAD => Some(Self::Payload),
            CLEAR_PHASE_PARITY_TAIL => Some(Self::ParityTail),
            _ => None,
        }
    }
}

/// Initial per-disk resume descriptor passed to [`ArrayCore::start_clear_at_cursor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClearTargetInit {
    /// Index into `ArrayCore::data` (`DiskRef::Data(data_idx as u32)`).
    pub data_idx: usize,
    /// Starting clear phase (`Payload` or `ParityTail`).
    pub phase: ClearPhase,
    /// Starting byte cursor:
    /// - In `Payload`: `0..=disk.len()` (aligned to `io_align` when `< disk.len()`).
    /// - In `ParityTail`: byte offset in `[existing_cover..=align_up(disk.len(), io_align)]`
    ///   (clamped `>= existing_cover`; aligned to `io_align` when `< tail_end`).
    pub cursor_bytes: u64,
}

/// Live per-disk snapshot returned by [`ArrayCore::clear_disk_snapshots`] so
/// the coordinator can write exact `checkpoints.state` entries and reconcile
/// per-disk promotions and failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClearDiskSnapshot {
    pub data_idx: usize,
    pub dref: DiskRef,
    pub phase: ClearPhase,
    /// Live byte cursor (`payload_cursor` in `Payload`; shared
    /// `parity_tail_cursor` clamped to `[existing_cover..=tail_end]` in
    /// `ParityTail`).
    pub cursor_bytes: u64,
    /// Last durably flushed parity-tail cursor clamped to
    /// `[existing_cover..=tail_end]` (used when checkpointing `ParityTail`
    /// without re-flushing already-flushed payload transitions).
    pub flushed_tail_cursor: u64,
    pub promoted: bool,
    pub failed: bool,
}

/// Aggregate progress + counters of an online parallel clear operation,
/// returned by every [`ArrayCore::clear_step`] and snapshottable in flight via
/// [`ArrayCore::clear_report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClearReport {
    /// Aggregate byte progress across all clearing disks' payloads plus the
    /// shared expanded parity tail `[existing_cover..max_target_cover)`.
    pub progress: Progress,
    /// Number of clearing data disks still actively running.
    pub active_disks: u32,
    /// Number of clearing data disks promoted `Clearing -> Healthy` during
    /// this run.
    pub promoted_disks: u32,
    /// Number of clearing data disks that hit a fatal error (`ClearingFailed`)
    /// during this run.
    pub failed_disks: u32,
}

/// Single shared zeroed `ZeroedBuf` retained across `clear_step` calls and
/// released on completion or detach.
pub(super) struct ClearBufs {
    zeros: ZeroedBuf,
}

impl ClearBufs {
    fn new(buf_len: usize) -> Self {
        Self {
            zeros: ZeroedBuf::new(buf_len),
        }
    }

    #[cfg(test)]
    pub(super) fn buf_ptr(&self) -> *const u8 {
        self.zeros.as_ptr()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClearTargetStatus {
    Active,
    Promoted,
    Failed,
}

#[derive(Clone, Copy)]
struct ClearTargetState {
    data_idx: VdevIdx,
    len: u64,
    tail_end: u64,
    phase: ClearPhase,
    payload_cursor: u64,
    status: ClearTargetStatus,
}

/// In-flight online parallel clear state owned by `ArrayCore::clear`.
#[derive(Clone)]
pub(super) struct ClearState {
    existing_cover: u64,
    parity_tail_cursor: u64,
    parity_tail_flushed_cursor: u64,
    targets: Vec<ClearTargetState>,
}

impl ClearState {
    fn copy_from(&mut self, other: &Self) {
        self.existing_cover = other.existing_cover;
        self.parity_tail_cursor = other.parity_tail_cursor;
        self.parity_tail_flushed_cursor = other.parity_tail_flushed_cursor;
        self.targets.clone_from(&other.targets);
    }

    fn active_count(&self) -> usize {
        self.targets
            .iter()
            .filter(|t| t.status == ClearTargetStatus::Active)
            .count()
    }

    fn promoted_count(&self) -> usize {
        self.targets
            .iter()
            .filter(|t| t.status == ClearTargetStatus::Promoted)
            .count()
    }

    fn failed_count(&self) -> usize {
        self.targets
            .iter()
            .filter(|t| t.status == ClearTargetStatus::Failed)
            .count()
    }

    fn build_report(&self, done: bool) -> ClearReport {
        let mut cursor = 0u64;
        let mut total = 0u64;
        let mut max_live_tail = self.existing_cover;
        for t in &self.targets {
            cursor = cursor.saturating_add(t.payload_cursor);
            match t.status {
                ClearTargetStatus::Active | ClearTargetStatus::Promoted => {
                    total = total.saturating_add(t.len);
                    max_live_tail = max_live_tail.max(t.tail_end);
                }
                ClearTargetStatus::Failed => {
                    // Exclude unwritten remainder of failed clearing disks so
                    // surviving disks still reach 100% cleanly and we do not
                    // zero parity tail solely for a dead clearing disk.
                    total = total.saturating_add(t.payload_cursor);
                }
            }
        }
        let tail_done = self.parity_tail_cursor.saturating_sub(self.existing_cover);
        let tail_total = max_live_tail
            .max(self.parity_tail_cursor)
            .saturating_sub(self.existing_cover);
        cursor = cursor.saturating_add(tail_done);
        total = total.saturating_add(tail_total);

        ClearReport {
            progress: Progress {
                kind: OpKind::Clear,
                unit: OpUnit::Bytes,
                cursor,
                total,
                done,
            },
            active_disks: self.active_count() as u32,
            promoted_disks: self.promoted_count() as u32,
            failed_disks: self.failed_count() as u32,
        }
    }

    fn snapshots(&self) -> Vec<ClearDiskSnapshot> {
        self.targets
            .iter()
            .map(|t| {
                let tail_clamped = self
                    .parity_tail_cursor
                    .clamp(self.existing_cover, t.tail_end.max(self.existing_cover));
                let flushed_tail = self
                    .parity_tail_flushed_cursor
                    .clamp(self.existing_cover, t.tail_end.max(self.existing_cover));
                let cursor_bytes = match t.phase {
                    ClearPhase::Payload => t.payload_cursor,
                    ClearPhase::ParityTail => tail_clamped,
                };
                ClearDiskSnapshot {
                    data_idx: t.data_idx.as_usize(),
                    dref: DiskRef::Data(t.data_idx.as_usize() as u32),
                    phase: t.phase,
                    cursor_bytes,
                    flushed_tail_cursor: flushed_tail,
                    promoted: t.status == ClearTargetStatus::Promoted,
                    failed: t.status == ClearTargetStatus::Failed,
                }
            })
            .collect()
    }
}

impl<D: BlockDev> ArrayCore<D> {
    /// Compute the `io_align`-aligned coverage of all non-`Clearing`,
    /// non-`ClearingFailed` data members directly from `ArrayCore::data`.
    pub fn existing_data_cover(&self) -> u64 {
        let max_non_clearing = self
            .data
            .iter()
            .filter(|d| !d.is_clearing_or_failed())
            .map(|d| d.len())
            .max()
            .unwrap_or(0);
        align_up(max_non_clearing, u64::from(self.io_align))
    }

    /// Initialize an online parallel clear across `targets` (all currently in
    /// [`DiskHealth::Clearing`]) without modifying any slot handles.
    pub fn start_clear_at_cursor(&self, targets: &[ClearTargetInit]) -> Result<(), ArrayError> {
        if targets.is_empty() {
            return Err(ArrayError::Geometry(
                "clear requires at least one clearing data disk",
            ));
        }
        if self.clear.is_active() {
            return Err(ArrayError::Geometry("another clear is in progress"));
        }

        let align = u64::from(self.io_align);
        let existing_cover = self.existing_data_cover();
        let mut seen = Vec::with_capacity(targets.len());
        let mut parsed = Vec::with_capacity(targets.len());
        let mut min_tail_resume: Option<u64> = None;

        for t in targets {
            let data_idx = VdevIdx(t.data_idx);
            let disk = self
                .data
                .get(data_idx)
                .ok_or(ArrayError::Geometry("clear data slot index out of range"))?;
            if seen.contains(&data_idx) {
                return Err(ArrayError::Geometry("duplicate clear data slot index"));
            }
            seen.push(data_idx);
            if disk.health() != DiskHealth::Clearing {
                return Err(ArrayError::Geometry("clear target is not clearing"));
            }

            let len = disk.len();
            let tail_end = align_up(len, align);
            let (phase, payload_cursor) = match t.phase {
                ClearPhase::Payload => {
                    self.validate_aligned_cursor(
                        t.cursor_bytes,
                        len,
                        "clear payload cursor exceeds disk length",
                        "clear payload cursor is not aligned to array io_align",
                    )?;
                    (ClearPhase::Payload, t.cursor_bytes)
                }
                ClearPhase::ParityTail => {
                    let eff_end = tail_end.max(existing_cover);
                    self.validate_aligned_cursor(
                        t.cursor_bytes,
                        eff_end,
                        "clear parity-tail cursor exceeds target cover",
                        "clear parity-tail cursor is not aligned to array io_align",
                    )?;
                    let clamped = t.cursor_bytes.max(existing_cover);
                    if tail_end > existing_cover {
                        min_tail_resume = Some(match min_tail_resume {
                            Some(prev) => prev.min(clamped),
                            None => clamped,
                        });
                    }
                    (ClearPhase::ParityTail, len)
                }
            };

            parsed.push(ClearTargetState {
                data_idx,
                len,
                tail_end,
                phase,
                payload_cursor,
                status: ClearTargetStatus::Active,
            });
        }

        let parity_tail_cursor = min_tail_resume.unwrap_or(existing_cover);
        let buf_len = self.sweep_buf_len();
        self.clear.install(
            ClearState {
                existing_cover,
                parity_tail_cursor,
                parity_tail_flushed_cursor: parity_tail_cursor,
                targets: parsed,
            },
            Some(ClearBufs::new(buf_len)),
        );
        Ok(())
    }

    /// Reconcile any active target whose slot already left `Clearing` outside
    /// `clear_step`, returning `true` if any target's status changed.
    fn sync_clear_target_health(&self, st: &mut ClearState) -> bool {
        let mut changed = false;
        for t in &mut st.targets {
            if t.status != ClearTargetStatus::Active {
                continue;
            }
            match self.data[t.data_idx].health() {
                DiskHealth::Clearing => {}
                DiskHealth::Healthy => {
                    t.status = ClearTargetStatus::Promoted;
                    changed = true;
                }
                DiskHealth::ClearingFailed
                | DiskHealth::Failed
                | DiskHealth::Absent
                | DiskHealth::Rebuilding
                | DiskHealth::Syncing => {
                    t.status = ClearTargetStatus::Failed;
                    changed = true;
                }
            }
        }
        changed
    }

    /// Flush every active `Payload` clearing disk that has reached its EOF
    /// (`payload_cursor >= len`), promoting disks that need no further parity
    /// tail and transitioning larger disks into `ClearPhase::ParityTail`.
    ///
    /// Persists updated state, records any fatal flush error in `last_fatal`,
    /// propagates the first transient error (if any), and returns `Ok(true)` if
    /// any disk promoted or entered `ParityTail` (signaling `clear_step` to
    /// yield immediately so `ClearJob` can write the mandatory
    /// `Payload -> ParityTail` checkpoint or commit `Clearing -> Ok` +
    /// late-attach).
    async fn flush_finished_clearing_payloads(
        &self,
        tok: SweepToken<'_, ClearState, ClearBufs>,
        st: &mut ClearState,
        last_fatal: &mut Option<DevError>,
    ) -> Result<bool, ArrayError> {
        let ready_indices: Vec<usize> = st
            .targets
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                t.status == ClearTargetStatus::Active
                    && t.phase == ClearPhase::Payload
                    && t.payload_cursor >= t.len
            })
            .map(|(i, _)| i)
            .collect();
        if ready_indices.is_empty() {
            return Ok(false);
        }

        let mut any_edge = false;
        let mut first_transient: Option<DevError> = None;

        for batch in ready_indices.chunks(DATA_IO_BATCH) {
            let mut futs = [const { None }; DATA_IO_BATCH];
            for (k, &t_idx) in batch.iter().enumerate() {
                let d_idx = st.targets[t_idx].data_idx;
                futs[k] = Some(self.data[d_idx].flush_clearing());
            }
            let results = join_opt_array(futs).await;
            for (k, res) in results.into_iter().enumerate() {
                let Some(res) = res else { continue };
                let t = &mut st.targets[batch[k]];
                match res {
                    Ok(()) => {
                        if t.tail_end <= st.existing_cover
                            || t.tail_end <= st.parity_tail_flushed_cursor
                        {
                            if self.data[t.data_idx].promote_clearing_to_healthy() {
                                t.status = ClearTargetStatus::Promoted;
                                any_edge = true;
                            } else {
                                t.status = ClearTargetStatus::Failed;
                            }
                        } else {
                            t.phase = ClearPhase::ParityTail;
                            any_edge = true;
                        }
                    }
                    Err(e) if e.is_fatal() => {
                        t.status = ClearTargetStatus::Failed;
                        *last_fatal = Some(e);
                    }
                    Err(e) => {
                        first_transient.get_or_insert(e);
                    }
                }
            }
        }
        tok.update_state(|s| s.copy_from(st))?;
        if let Some(e) = first_transient {
            return Err(e.into());
        }
        Ok(any_edge)
    }

    /// Flush writable parity (when unflushed writes exist) and promote every
    /// active `ParityTail` clearing disk whose required tail extent is now
    /// covered by `parity_tail_cursor`.
    ///
    /// Returns `Ok(true)` if any disk promoted (signaling `clear_step` to yield
    /// immediately so the coordinator commits `Clearing -> Ok` + late-attach).
    async fn flush_and_promote_finished_tails(
        &self,
        tok: SweepToken<'_, ClearState, ClearBufs>,
        st: &mut ClearState,
    ) -> Result<bool, ArrayError> {
        let any_tail_ready = st.targets.iter().any(|t| {
            t.status == ClearTargetStatus::Active
                && t.phase == ClearPhase::ParityTail
                && st.parity_tail_cursor >= t.tail_end
        });
        if !any_tail_ready {
            return Ok(false);
        }
        if st.parity_tail_flushed_cursor < st.parity_tail_cursor {
            let _proof = self.flush_writable_parity().await?;
            tok.ensure_current()?;
            st.parity_tail_flushed_cursor = st.parity_tail_cursor;
        }
        let mut promoted_any = false;
        for t in &mut st.targets {
            if t.status == ClearTargetStatus::Active
                && t.phase == ClearPhase::ParityTail
                && st.parity_tail_flushed_cursor >= t.tail_end
            {
                if self.data[t.data_idx].promote_clearing_to_healthy() {
                    t.status = ClearTargetStatus::Promoted;
                    promoted_any = true;
                } else {
                    t.status = ClearTargetStatus::Failed;
                }
            }
        }
        tok.update_state(|s| s.copy_from(st))?;
        Ok(promoted_any)
    }

    /// Advance the shared monotonic `parity_tail_cursor` by one chunk toward
    /// `target_tail_end` under `IdleClearGate -> RangeLockTable -> mark_dirty`,
    /// then flush and promote any `ParityTail` disk whose tail is covered.
    ///
    /// Returns `Ok(true)` if `clear_step` should break immediately (a disk
    /// promoted or no active disks remain).
    async fn step_clear_parity_tail(
        &self,
        tok: SweepToken<'_, ClearState, ClearBufs>,
        st: &mut ClearState,
        bufs: &mut ClearBufs,
        target_tail_end: u64,
        remaining: &mut u64,
    ) -> Result<bool, ArrayError> {
        if st.parity_tail_cursor < target_tail_end {
            let off = st.parity_tail_cursor;
            let span = self.clamp_step_span(target_tail_end - off, *remaining);
            let end = off + span as u64;
            bufs.zeros.resize(span);
            let regions = self.layout.region_range(off, end);

            let write_gate = self.idle_clear_gate.enter_write(regions).await;
            let guard = self.locks.lock(self.lock_range(off, end)).await;
            tok.ensure_current()?;
            let dirty_proof = self
                .mark_regions_dirty(&write_gate, &guard, regions)
                .await?;
            let _stamp_guard = self.enter_stamped_write(regions, dirty_proof);
            self.join_writable_parity(|_, p| p.write_zeros(off, &bufs.zeros))
                .await?;

            st.parity_tail_cursor = end;
            *remaining = remaining.saturating_sub(span as u64);
            tok.update_state(|s| s.copy_from(st))?;
        }

        let promoted_any = self.flush_and_promote_finished_tails(tok, st).await?;
        Ok(promoted_any || st.active_count() == 0)
    }

    /// Advance all active `Payload` clearing disks by one shared zero-buffer
    /// wave (zero stripe locks), then flush any disk that reached EOF.
    ///
    /// Returns `Ok(true)` if `clear_step` should break immediately (no payload
    /// work left, a disk promoted or entered `ParityTail`, or no active disks
    /// remain).
    async fn step_clear_payload_wave(
        &self,
        tok: SweepToken<'_, ClearState, ClearBufs>,
        st: &mut ClearState,
        bufs: &mut ClearBufs,
        remaining: &mut u64,
        last_fatal: &mut Option<DevError>,
    ) -> Result<bool, ArrayError> {
        let payload_targets: Vec<usize> = st
            .targets
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                t.status == ClearTargetStatus::Active
                    && t.phase == ClearPhase::Payload
                    && t.payload_cursor < t.len
            })
            .map(|(i, _)| i)
            .collect();
        if payload_targets.is_empty() {
            return Ok(true);
        }

        // Mixed 512e/4Kn safety: if any disk has a final sub-`io_align`
        // remainder (valid when `disk.io_align() < self.io_align`), finish that
        // disk alone so 4Kn peers never see an unaligned write length.
        let align = u64::from(self.io_align);
        let (wave_targets, wave_span): (Vec<usize>, usize) = if let Some(&tail_idx) =
            payload_targets.iter().find(|&&ti| {
                let t = &st.targets[ti];
                t.len - t.payload_cursor < align
            }) {
            let t = &st.targets[tail_idx];
            (vec![tail_idx], (t.len - t.payload_cursor) as usize)
        } else {
            let min_aligned_rem = payload_targets
                .iter()
                .map(|&ti| {
                    let t = &st.targets[ti];
                    align_down(t.len - t.payload_cursor, align)
                })
                .min()
                .unwrap_or(0);
            let span = self.clamp_step_span(min_aligned_rem, *remaining);
            (payload_targets, span)
        };

        bufs.zeros.resize(wave_span);
        let mut first_transient: Option<DevError> = None;

        for batch in wave_targets.chunks(DATA_IO_BATCH) {
            tok.ensure_current()?;
            let mut futs = [const { None }; DATA_IO_BATCH];
            for (k, &ti) in batch.iter().enumerate() {
                let t = &st.targets[ti];
                futs[k] = Some(self.data[t.data_idx].write_clearing(t.payload_cursor, &bufs.zeros));
            }
            let results = join_opt_array(futs).await;
            for (k, res) in results.into_iter().enumerate() {
                let Some(res) = res else { continue };
                let t = &mut st.targets[batch[k]];
                match res {
                    Ok(()) => {
                        t.payload_cursor += wave_span as u64;
                    }
                    Err(e) if e.is_fatal() => {
                        t.status = ClearTargetStatus::Failed;
                        *last_fatal = Some(e);
                    }
                    Err(e) => {
                        first_transient.get_or_insert(e);
                    }
                }
            }
        }

        *remaining = remaining.saturating_sub(wave_span as u64);
        tok.update_state(|s| s.copy_from(st))?;
        if let Some(e) = first_transient {
            return Err(e.into());
        }

        // Flush any disk that just finished its payload on this wave.
        let edge = self
            .flush_finished_clearing_payloads(tok, st, last_fatal)
            .await?;
        Ok(edge || st.active_count() == 0)
    }

    /// Advance the active online parallel clear by up to `max_bytes` bytes
    /// (writing one zeroed `SWEEP_CHUNK_BYTES` buffer concurrently across up to
    /// `DATA_IO_BATCH` clearing disks in `Payload`, or across `writable_parity()`
    /// along the shared `parity_tail_cursor` in `ParityTail`).
    pub async fn clear_step(&self, max_bytes: u64) -> Result<ClearReport, ArrayError> {
        let buf_len = self.sweep_buf_len();
        let (mut step, mut st) = self
            .clear
            .begin_existing(
                ArrayError::Geometry("no clear in progress"),
                Clone::clone,
                |s, _| max_bytes > 0 && s.active_count() > 0,
                || ClearBufs::new(buf_len),
            )
            .await?;

        if self.sync_clear_target_health(&mut st) && st.active_count() > 0 {
            step.token().update_state(|s| s.copy_from(&st))?;
        }

        let mut last_fatal: Option<DevError> = None;

        // Run both Payload and ParityTail EOF flush/promotion BEFORE entering
        // `if let (tok, Some(bufs))` so `clear_step(0)` completes targets
        // resumed already at EOF, while preserving the `edge` short-circuit
        // return so `ClearJob` writes mandatory `Payload -> ParityTail`
        // checkpoints before any `ParityTail` writes proceed.
        let mut short_circuit = false;
        if st.active_count() > 0 {
            let tok = step.token();
            tok.ensure_current()?;

            let edge = self
                .flush_finished_clearing_payloads(tok, &mut st, &mut last_fatal)
                .await?;
            short_circuit = edge || self.flush_and_promote_finished_tails(tok, &mut st).await?;
        }

        if !short_circuit
            && st.active_count() > 0
            && let (tok, Some(bufs)) = step.split_mut()
        {
            let mut remaining = max_bytes;
            while remaining > 0 && st.active_count() > 0 {
                tok.ensure_current()?;

                // If any active disk is in `ParityTail`, advance the shared
                // monotonic `parity_tail_cursor` up to the max tail required by
                // currently-`ParityTail` disks so ready disks promote and
                // late-attach promptly.
                let needed_tail_end = st
                    .targets
                    .iter()
                    .filter(|t| {
                        t.status == ClearTargetStatus::Active && t.phase == ClearPhase::ParityTail
                    })
                    .map(|t| t.tail_end)
                    .max();

                let should_break = if let Some(target_tail_end) = needed_tail_end {
                    self.step_clear_parity_tail(tok, &mut st, bufs, target_tail_end, &mut remaining)
                        .await?
                } else {
                    self.step_clear_payload_wave(
                        tok,
                        &mut st,
                        bufs,
                        &mut remaining,
                        &mut last_fatal,
                    )
                    .await?
                };
                if should_break {
                    break;
                }
            }
        }

        if st.active_count() == 0 {
            if st.promoted_count() == 0 {
                step.abort_if_current();
                return Err(last_fatal.unwrap_or(DevError::Dead).into());
            }
            step.finish()?;
            return Ok(st.build_report(true));
        }

        Ok(st.build_report(false))
    }

    /// Concurrently flush every active `Payload`-phase clearing data disk in
    /// the current clear run (used by `ClearJob` before writing periodic, pause,
    /// or shutdown checkpoints without stalling guest I/O).
    ///
    /// Returns `(data_idx, DevResult<()>)` per flushed clearing disk; any fatal
    /// flush error self-marks the disk `ClearingFailed` and updates the active
    /// `ClearState`.
    pub async fn flush_clearing_disks(&self) -> Vec<(usize, DevResult<()>)> {
        let indices: Vec<VdevIdx> = self
            .clear
            .with_state(|st| {
                st.targets
                    .iter()
                    .filter(|t| {
                        t.status == ClearTargetStatus::Active
                            && t.phase == ClearPhase::Payload
                            && self.data[t.data_idx].health() == DiskHealth::Clearing
                    })
                    .map(|t| t.data_idx)
                    .collect()
            })
            .unwrap_or_default();

        let mut out = Vec::with_capacity(indices.len());
        let mut failed_indices = Vec::new();
        for batch in indices.chunks(DATA_IO_BATCH) {
            let mut futs = [const { None }; DATA_IO_BATCH];
            for (k, &d_idx) in batch.iter().enumerate() {
                futs[k] = Some(self.data[d_idx].flush_clearing());
            }
            let results = join_opt_array(futs).await;
            for (k, res) in results.into_iter().enumerate() {
                let Some(res) = res else { continue };
                let d_idx = batch[k];
                if let Err(ref e) = res
                    && e.is_fatal()
                {
                    failed_indices.push(d_idx);
                }
                out.push((d_idx.as_usize(), res));
            }
        }

        if !failed_indices.is_empty() {
            self.clear.update_state_if_active(|st| {
                for t in &mut st.targets {
                    if failed_indices.contains(&t.data_idx) {
                        t.status = ClearTargetStatus::Failed;
                    }
                }
            });
        }
        out
    }

    /// Flush all writable parity disks during `ParityTail` checkpointing,
    /// advancing the active clear run's `parity_tail_flushed_cursor` to the
    /// cursor snapshot captured before flushing and returning that flushed
    /// cursor.
    pub async fn flush_clear_parity_tail(&self) -> Result<u64, ArrayError> {
        let snap = self
            .clear
            .with_state(|st| st.parity_tail_cursor)
            .ok_or(ArrayError::Geometry("no clear in progress"))?;
        let _proof = self.flush_writable_parity().await?;
        let _ = self.clear.update_state_if_active(|st| {
            if snap > st.parity_tail_flushed_cursor {
                st.parity_tail_flushed_cursor = snap;
            }
        });
        Ok(snap)
    }

    /// Detach the active `Clear` sweep slot without altering any surviving
    /// `Clearing` data disks' state (freeing `ClearBufs` on interruption or
    /// failure so surviving clearing disks resume cleanly on next boot).
    pub fn detach_clear(&self) -> Option<ClearReport> {
        self.clear.cancel().map(|st| st.build_report(false))
    }

    /// Live snapshot of the in-flight clear operation, if one is running.
    pub fn clear_report(&self) -> Option<ClearReport> {
        self.clear.with_state(|st| st.build_report(false))
    }

    /// Per-disk live snapshots for the active clear run (phase, cursor,
    /// flushed parity-tail cursor, promoted/failed flags).
    pub fn clear_disk_snapshots(&self) -> Option<Vec<ClearDiskSnapshot>> {
        self.clear.with_state(ClearState::snapshots)
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use super::*;
    use crate::array::{DataMemberInit, ParityMemberInit};
    use crate::blockdev::AlignedBuf;
    use crate::intent::{IntentLog, IntentParams};
    use crate::layout::ArrayLayout;
    use crate::meta::DEFAULT_IO_ALIGN;
    use crate::parity::{DataSlot, ParityKind};
    use crate::test_support::{MemDev, TokenDev, block_on};

    fn make_intent(region: u64, cover: u64) -> IntentLog<MemDev> {
        let rc = cover.div_ceil(region).max(1);
        let params = IntentParams::new([0x33; 16], [0x44; 16], region, rc);
        let dev = MemDev::new(params.device_len_required() as usize);
        block_on(IntentLog::create(dev, params)).unwrap()
    }

    #[test]
    fn clearing_slot_isolation_write_epoch_handle_drop_and_request_rejection() {
        let region = 8192u64;
        let len = 16384u64;
        let layout = ArrayLayout::new(region, 3, 1).unwrap();

        let d0 = MemDev::with_align(len as usize, 4096);
        let d1_raw = MemDev::with_align(len as usize, 4096);
        let tok = Rc::new(());
        let d1_tok = TokenDev::new(d1_raw.clone(), Rc::clone(&tok));
        assert_eq!(Rc::strong_count(&tok), 2);

        let p0 = MemDev::with_align(len as usize, 4096);
        let p0_int = {
            let rc = len.div_ceil(region).max(1);
            let params = IntentParams::new([0x33; 16], [0x44; 16], region, rc);
            let dev = TokenDev::new(
                MemDev::new(params.device_len_required() as usize),
                Rc::new(()),
            );
            block_on(IntentLog::create(dev, params)).unwrap()
        };

        let core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: TokenDev::new(d0, Rc::new(())),
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(1).unwrap(),
                    dev: d1_tok,
                },
                DataMemberInit::ClearingFailed {
                    slot: DataSlot::new(2).unwrap(),
                    len_bytes: len,
                    io_align: DEFAULT_IO_ALIGN,
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: TokenDev::new(p0, Rc::new(())),
                intent: p0_int,
            }],
        )
        .unwrap();

        // Clearing & ClearingFailed NEVER count toward missing_data_count() or
        // has_unflushed_failed_data(), and block both scrub & verify.
        assert_eq!(core.missing_data_count(), 0);
        assert!(!core.has_unflushed_failed_data());
        assert!(!core.can_scrub());
        assert!(!core.can_verify());
        assert_eq!(core.existing_data_cover(), len);

        // read / write / flush targeting Clearing (1) or ClearingFailed (2) are
        // rejected immediately with ArrayError::InvalidRequest.
        let mut rbuf = crate::blockdev::MaybeFilled::new_unfilled(4096);
        let wbuf = AlignedBuf::new(4096);
        for vdev in [1usize, 2usize] {
            assert!(matches!(
                block_on(core.read(vdev, 0, &mut rbuf)),
                Err(ArrayError::InvalidRequest)
            ));
            assert!(matches!(
                block_on(core.write(vdev, 0, &wbuf)),
                Err(ArrayError::InvalidRequest)
            ));
            assert!(matches!(
                block_on(core.flush(vdev)),
                Err(ArrayError::InvalidRequest)
            ));
        }

        // write_clearing does NOT bump write_epoch!
        let zbuf = ZeroedBuf::new(4096);
        let epoch_before = core.data[VdevIdx(1)].write_epoch();
        block_on(core.data[VdevIdx(1)].write_clearing(0, &zbuf)).unwrap();
        assert_eq!(core.data[VdevIdx(1)].write_epoch(), epoch_before);

        // Fatal error during write_clearing transitions Clearing -> ClearingFailed
        // and drops the TokenDev handle immediately (Rc::strong_count == 1).
        d1_raw.set_fail_write(Some(DevError::Io {
            errno: 5,
            transient: false,
        }));
        let err = block_on(core.data[VdevIdx(1)].write_clearing(4096, &zbuf)).unwrap_err();
        assert!(err.is_fatal());
        assert_eq!(core.data[VdevIdx(1)].health(), DiskHealth::ClearingFailed);
        assert_eq!(
            Rc::strong_count(&tok),
            1,
            "ClearingFailed must drop its backing device handle immediately"
        );
        assert_eq!(core.missing_data_count(), 0);
        assert!(!core.has_unflushed_failed_data());
    }

    #[test]
    fn clear_step_parallel_ragged_mixed_align_shared_tail_and_single_buf_reuse() {
        let region = 8192u64;
        let d0_len = 8192u64; // existing_cover = 8192 (4Kn aligned)
        let d1_len = 8192u64; // <= existing_cover (promotes immediately after Payload)
        let d2_len = 16384u64; // > existing_cover (needs ParityTail [8192..16384))
        let d3_len = 4096 + 512; // mixed 512e disk with sub-4KiB tail remainder!
        let d4_len = 8192u64; // fails fatally mid-Payload (ClearingFailed isolation)
        let cover = 16384u64;

        let d0 = MemDev::with_align(d0_len as usize, 4096);
        let d1 = MemDev::with_align(d1_len as usize, 4096);
        let d2 = MemDev::with_align(d2_len as usize, 4096);
        let d3 = MemDev::with_align(d3_len as usize, 512);
        let d4 = MemDev::with_align(d4_len as usize, 4096);
        for d in [&d1, &d2, &d3, &d4] {
            d.data.borrow_mut().fill(0xCC);
        }
        let p0 = MemDev::with_align(cover as usize, 4096);
        // Poison parity tail [8192..16384) to verify ParityTail zeroes it.
        p0.data.borrow_mut()[8192..16384].fill(0xEE);
        let p0_int = make_intent(region, cover);

        let layout = ArrayLayout::new(region, 5, 1).unwrap();
        let core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: d0,
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(1).unwrap(),
                    dev: d1.clone(),
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(2).unwrap(),
                    dev: d2.clone(),
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(3).unwrap(),
                    dev: d3.clone(),
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(4).unwrap(),
                    dev: d4.clone(),
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: p0.clone(),
                intent: p0_int,
            }],
        )
        .unwrap();

        assert_eq!(core.existing_data_cover(), 8192);
        core.start_clear_at_cursor(&[
            ClearTargetInit {
                data_idx: 1,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            },
            ClearTargetInit {
                data_idx: 2,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            },
            ClearTargetInit {
                data_idx: 3,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            },
            ClearTargetInit {
                data_idx: 4,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            },
        ])
        .unwrap();

        let ptr0 = core.clear.with_bufs(ClearBufs::buf_ptr).unwrap();

        // Inject fatal error on d4 on the very first write wave: d4 becomes
        // ClearingFailed while d1/d2/d3 continue cleanly!
        d4.set_fail_write(Some(DevError::Io {
            errno: 5,
            transient: false,
        }));
        let r1 = block_on(core.clear_step(4096)).unwrap();
        assert!(!r1.progress.done);
        assert_eq!(core.data[VdevIdx(4)].health(), DiskHealth::ClearingFailed);
        assert_eq!(r1.failed_disks, 1);
        assert_eq!(
            core.clear.with_bufs(ClearBufs::buf_ptr).unwrap(),
            ptr0,
            "ClearBufs must reuse the single AlignedBuf across steps"
        );

        // Next wave finishes 512e d3's 512-byte remainder alone without sending
        // an unaligned write to 4Kn peers d1/d2, and promotes d3 early!
        let r2 = block_on(core.clear_step(4096)).unwrap();
        assert!(!r2.progress.done);
        assert_eq!(core.data[VdevIdx(3)].health(), DiskHealth::Healthy);
        assert!(d3.data.borrow().iter().all(|&b| b == 0));

        // Next step finishes d1 (<= existing_cover -> promotes early) while d2
        // continues Payload -> breaks at ParityTail -> zeroes [8192..16384) -> promotes!
        let mut saw_d1_before_d2 = false;
        let mut saw_d2_parity_tail = false;
        let mut final_rep = r2;
        for _ in 0..16 {
            if final_rep.progress.done {
                break;
            }
            assert_eq!(core.clear.with_bufs(ClearBufs::buf_ptr).unwrap(), ptr0);
            final_rep = block_on(core.clear_step(4096)).unwrap();
            if core.data[VdevIdx(1)].health() == DiskHealth::Healthy
                && core.data[VdevIdx(2)].health() == DiskHealth::Clearing
            {
                saw_d1_before_d2 = true;
            }
            if let Some(snaps) = core.clear_disk_snapshots()
                && snaps
                    .iter()
                    .any(|s| s.data_idx == 2 && s.phase == ClearPhase::ParityTail)
            {
                saw_d2_parity_tail = true;
            }
        }

        assert!(final_rep.progress.done);
        assert_eq!(final_rep.promoted_disks, 3);
        assert_eq!(final_rep.failed_disks, 1);
        assert!(
            saw_d1_before_d2,
            "d1 (<= existing_cover) must promote before larger d2"
        );
        assert!(
            saw_d2_parity_tail,
            "d2 (> existing_cover) must break into ParityTail phase"
        );
        assert!(
            !core.clear.is_active(),
            "ClearBufs must release on completion"
        );

        assert!(d1.data.borrow().iter().all(|&b| b == 0));
        assert!(d2.data.borrow().iter().all(|&b| b == 0));
        assert!(
            p0.data.borrow()[8192..16384].iter().all(|&b| b == 0),
            "ParityTail must zero expanded parity range [8192..16384)"
        );
    }

    #[test]
    fn clear_step_zero_budget_flushes_eof_phases_and_preserves_edge_short_circuit() {
        let region = 8192u64;
        let small_len = 8192u64; // <= existing_cover
        let large_len = 16384u64; // > existing_cover (needs ParityTail [8192..16384))

        let d0 = MemDev::with_align(small_len as usize, 4096);
        let d1 = MemDev::with_align(small_len as usize, 4096);
        let d2 = MemDev::with_align(large_len as usize, 4096);
        let p0 = MemDev::with_align(large_len as usize, 4096);
        let p0_int = make_intent(region, large_len);

        let core = ArrayCore::new(
            ArrayLayout::new(region, 3, 1).unwrap(),
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: d0,
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(1).unwrap(),
                    dev: d1.clone(),
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(2).unwrap(),
                    dev: d2.clone(),
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: p0.clone(),
                intent: p0_int,
            }],
        )
        .unwrap();

        // 1. Payload EOF with `tail_end <= existing_cover`: `clear_step(0)` flushes and promotes.
        core.start_clear_at_cursor(&[ClearTargetInit {
            data_idx: 1,
            phase: ClearPhase::Payload,
            cursor_bytes: small_len,
        }])
        .unwrap();
        let d1_flushes_before = d1.flushes.get();
        let rep = block_on(core.clear_step(0)).unwrap();
        assert!(rep.progress.done);
        assert_eq!(rep.promoted_disks, 1);
        assert_eq!(core.data[VdevIdx(1)].health(), DiskHealth::Healthy);
        assert!(d1.flushes.get() > d1_flushes_before);
        assert!(!core.clear.is_active());

        // 2. Payload EOF needing ParityTail: `clear_step(0)` flushes & transitions
        //    to ParityTail without writing parity tail or promoting.
        core.start_clear_at_cursor(&[ClearTargetInit {
            data_idx: 2,
            phase: ClearPhase::Payload,
            cursor_bytes: large_len,
        }])
        .unwrap();
        let p0_writes_before = core.parity[0].metrics().dev_writes;
        let rep = block_on(core.clear_step(0)).unwrap();
        assert!(!rep.progress.done);
        assert_eq!(core.data[VdevIdx(2)].health(), DiskHealth::Clearing);
        assert_eq!(core.parity[0].metrics().dev_writes, p0_writes_before);
        let snaps = core.clear_disk_snapshots().unwrap();
        assert_eq!(snaps[0].phase, ClearPhase::ParityTail);
        assert_eq!(snaps[0].cursor_bytes, small_len);

        // 3. Preserves `edge` short-circuit even with large `max_bytes > 0` so
        //    `ClearJob` writes mandatory `Payload -> ParityTail` checkpoint first.
        core.detach_clear();
        core.start_clear_at_cursor(&[ClearTargetInit {
            data_idx: 2,
            phase: ClearPhase::Payload,
            cursor_bytes: large_len,
        }])
        .unwrap();
        let rep = block_on(core.clear_step(large_len)).unwrap();
        assert!(!rep.progress.done);
        assert_eq!(core.data[VdevIdx(2)].health(), DiskHealth::Clearing);
        assert_eq!(core.parity[0].metrics().dev_writes, p0_writes_before);
        let snaps = core.clear_disk_snapshots().unwrap();
        assert_eq!(snaps[0].phase, ClearPhase::ParityTail);
        assert_eq!(snaps[0].cursor_bytes, small_len);

        // 4. Unflushed ParityTail EOF (e.g. after transient parity flush error):
        //    `clear_step(0)` flushes parity and promotes `d2`.
        let eagain = DevError::Io {
            errno: 11,
            transient: true,
        };
        p0.set_fail_flush(Some(eagain));
        let err = block_on(core.clear_step(large_len)).unwrap_err();
        assert!(matches!(err, ArrayError::Dev(e) if e == eagain));
        assert_eq!(core.data[VdevIdx(2)].health(), DiskHealth::Clearing);
        p0.set_fail_flush(None);

        let p0_flushes_before = p0.flushes.get();
        let rep = block_on(core.clear_step(0)).unwrap();
        assert!(rep.progress.done);
        assert_eq!(rep.promoted_disks, 1);
        assert_eq!(core.data[VdevIdx(2)].health(), DiskHealth::Healthy);
        assert!(p0.flushes.get() > p0_flushes_before);
        assert!(!core.clear.is_active());
    }

    #[test]
    fn clear_step_returns_dead_and_aborts_when_all_targets_fail_externally() {
        let region = 8192u64;
        let len = 8192u64;

        for budget in [4096u64, 0u64] {
            let core = ArrayCore::new(
                ArrayLayout::new(region, 2, 1).unwrap(),
                DEFAULT_IO_ALIGN,
                vec![
                    DataMemberInit::Healthy {
                        slot: DataSlot::new(0).unwrap(),
                        dev: MemDev::with_align(len as usize, 4096),
                    },
                    DataMemberInit::Clearing {
                        slot: DataSlot::new(1).unwrap(),
                        dev: MemDev::with_align(len as usize, 4096),
                    },
                ],
                vec![ParityMemberInit::Healthy {
                    kind: ParityKind::P,
                    dev: MemDev::with_align(len as usize, 4096),
                    intent: make_intent(region, len),
                }],
            )
            .unwrap();

            core.start_clear_at_cursor(&[ClearTargetInit {
                data_idx: 1,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            }])
            .unwrap();

            // Fail the only clearing target externally (no in-step `last_fatal`).
            core.fail_disk(DiskRef::Data(1));
            let err = block_on(core.clear_step(budget)).unwrap_err();
            assert!(
                matches!(err, ArrayError::Dev(DevError::Dead)),
                "budget={budget}: expected DevError::Dead, got {err:?}"
            );
            assert!(
                !core.clear.is_active(),
                "budget={budget}: clear slot must abort when all targets die externally"
            );
        }
    }

    #[test]
    fn clear_phase_wire_roundtrip_and_invalid_tag_returns_none() {
        assert_eq!(
            ClearPhase::from_wire(ClearPhase::Payload.to_wire()),
            Some(ClearPhase::Payload)
        );
        assert_eq!(
            ClearPhase::from_wire(ClearPhase::ParityTail.to_wire()),
            Some(ClearPhase::ParityTail)
        );
        assert_eq!(ClearPhase::from_wire(2), None);
        assert_eq!(ClearPhase::from_wire(u8::MAX), None);
    }

    #[test]
    fn start_clear_at_cursor_rejects_invalid_targets_and_cursors() {
        let region = 8192u64;
        let small_len = 8192u64;
        let large_len = 16384u64;

        let core = ArrayCore::new(
            ArrayLayout::new(region, 3, 1).unwrap(),
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: MemDev::with_align(small_len as usize, 4096),
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(1).unwrap(),
                    dev: MemDev::with_align(large_len as usize, 4096),
                },
                DataMemberInit::ClearingFailed {
                    slot: DataSlot::new(2).unwrap(),
                    len_bytes: small_len,
                    io_align: DEFAULT_IO_ALIGN,
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: MemDev::with_align(large_len as usize, 4096),
                intent: make_intent(region, large_len),
            }],
        )
        .unwrap();

        // Empty targets list.
        assert!(matches!(
            core.start_clear_at_cursor(&[]),
            Err(ArrayError::Geometry(
                "clear requires at least one clearing data disk"
            ))
        ));

        // Out-of-range data slot index.
        assert!(matches!(
            core.start_clear_at_cursor(&[ClearTargetInit {
                data_idx: 9,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            }]),
            Err(ArrayError::Geometry("clear data slot index out of range"))
        ));

        // Duplicate data slot index.
        assert!(matches!(
            core.start_clear_at_cursor(&[
                ClearTargetInit {
                    data_idx: 1,
                    phase: ClearPhase::Payload,
                    cursor_bytes: 0,
                },
                ClearTargetInit {
                    data_idx: 1,
                    phase: ClearPhase::Payload,
                    cursor_bytes: 4096,
                },
            ]),
            Err(ArrayError::Geometry("duplicate clear data slot index"))
        ));

        // Non-clearing targets (Healthy and ClearingFailed).
        for bad_idx in [0usize, 2usize] {
            assert!(matches!(
                core.start_clear_at_cursor(&[ClearTargetInit {
                    data_idx: bad_idx,
                    phase: ClearPhase::Payload,
                    cursor_bytes: 0,
                }]),
                Err(ArrayError::Geometry("clear target is not clearing"))
            ));
        }

        // Payload cursor overflow and misalignment.
        assert!(matches!(
            core.start_clear_at_cursor(&[ClearTargetInit {
                data_idx: 1,
                phase: ClearPhase::Payload,
                cursor_bytes: large_len + 4096,
            }]),
            Err(ArrayError::Geometry(
                "clear payload cursor exceeds disk length"
            ))
        ));
        assert!(matches!(
            core.start_clear_at_cursor(&[ClearTargetInit {
                data_idx: 1,
                phase: ClearPhase::Payload,
                cursor_bytes: 512,
            }]),
            Err(ArrayError::Geometry(
                "clear payload cursor is not aligned to array io_align"
            ))
        ));

        // ParityTail cursor overflow and misalignment.
        assert!(matches!(
            core.start_clear_at_cursor(&[ClearTargetInit {
                data_idx: 1,
                phase: ClearPhase::ParityTail,
                cursor_bytes: large_len + 4096,
            }]),
            Err(ArrayError::Geometry(
                "clear parity-tail cursor exceeds target cover"
            ))
        ));
        assert!(matches!(
            core.start_clear_at_cursor(&[ClearTargetInit {
                data_idx: 1,
                phase: ClearPhase::ParityTail,
                cursor_bytes: small_len + 512,
            }]),
            Err(ArrayError::Geometry(
                "clear parity-tail cursor is not aligned to array io_align"
            ))
        ));

        assert!(!core.clear.is_active());

        // Reject starting a second clear while one is active.
        core.start_clear_at_cursor(&[ClearTargetInit {
            data_idx: 1,
            phase: ClearPhase::Payload,
            cursor_bytes: 0,
        }])
        .unwrap();
        assert!(matches!(
            core.start_clear_at_cursor(&[ClearTargetInit {
                data_idx: 1,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            }]),
            Err(ArrayError::Geometry("another clear is in progress"))
        ));
    }

    #[test]
    fn start_clear_at_cursor_resumes_asymmetric_parity_tails_at_minimum_cursor() {
        let region = 8192u64;
        let existing = 8192u64;
        let d1_len = 24576u64; // > existing_cover
        let d2_len = 32768u64; // > existing_cover

        let d0 = MemDev::with_align(existing as usize, 4096);
        let d1 = MemDev::with_align(d1_len as usize, 4096);
        let d2 = MemDev::with_align(d2_len as usize, 4096);
        let p0 = MemDev::with_align(d2_len as usize, 4096);
        // Poison entire expanded parity tail [8192..32768).
        p0.data.borrow_mut()[existing as usize..d2_len as usize].fill(0xEE);

        let core = ArrayCore::new(
            ArrayLayout::new(region, 3, 1).unwrap(),
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: d0,
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(1).unwrap(),
                    dev: d1,
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(2).unwrap(),
                    dev: d2,
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: p0.clone(),
                intent: make_intent(region, d2_len),
            }],
        )
        .unwrap();

        assert_eq!(core.existing_data_cover(), existing);

        // Pass higher ParityTail cursor first (20480) and lower second (12288):
        // shared parity_tail_cursor MUST resume at prev.min(clamped) == 12288.
        core.start_clear_at_cursor(&[
            ClearTargetInit {
                data_idx: 1,
                phase: ClearPhase::ParityTail,
                cursor_bytes: 20480,
            },
            ClearTargetInit {
                data_idx: 2,
                phase: ClearPhase::ParityTail,
                cursor_bytes: 12288,
            },
        ])
        .unwrap();

        let snaps = core.clear_disk_snapshots().unwrap();
        assert_eq!(snaps.len(), 2);
        assert_eq!(snaps[0].cursor_bytes, 12288);
        assert_eq!(snaps[0].flushed_tail_cursor, 12288);
        assert_eq!(snaps[1].cursor_bytes, 12288);
        assert_eq!(snaps[1].flushed_tail_cursor, 12288);

        // Detach and also test sub-existing_cover clamping with asymmetric pair
        // (16384 first, 4096 second -> clamps to existing_cover == 8192).
        assert!(core.detach_clear().is_some());
        core.start_clear_at_cursor(&[
            ClearTargetInit {
                data_idx: 1,
                phase: ClearPhase::ParityTail,
                cursor_bytes: 16384,
            },
            ClearTargetInit {
                data_idx: 2,
                phase: ClearPhase::ParityTail,
                cursor_bytes: 4096,
            },
        ])
        .unwrap();
        let snaps = core.clear_disk_snapshots().unwrap();
        assert_eq!(snaps[0].cursor_bytes, existing);
        assert_eq!(snaps[1].cursor_bytes, existing);

        // Drive to completion: d1 promotes at 24576 while d2 stays Clearing,
        // then d2 promotes at 32768; entire expanded tail [8192..32768) is zeroed.
        let mut saw_d1_before_d2 = false;
        let mut rep = core.clear_report().unwrap();
        for _ in 0..16 {
            rep = block_on(core.clear_step(4096)).unwrap();
            if core.data[VdevIdx(1)].health() == DiskHealth::Healthy
                && core.data[VdevIdx(2)].health() == DiskHealth::Clearing
            {
                saw_d1_before_d2 = true;
            }
            if rep.progress.done {
                break;
            }
        }
        assert!(rep.progress.done);
        assert_eq!(rep.promoted_disks, 2);
        assert!(saw_d1_before_d2);
        assert!(
            p0.data.borrow()[existing as usize..d2_len as usize]
                .iter()
                .all(|&b| b == 0),
            "resumed ParityTail must zero the entire expanded tail starting from min cursor"
        );
    }

    #[test]
    fn clear_step_syncs_externally_promoted_target() {
        let region = 8192u64;
        let len = 8192u64;
        let d1 = MemDev::with_align(len as usize, 4096);
        let d2 = MemDev::with_align(len as usize, 4096);
        d2.data.borrow_mut().fill(0xAA);

        let core = ArrayCore::new(
            ArrayLayout::new(region, 3, 1).unwrap(),
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: MemDev::with_align(len as usize, 4096),
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(1).unwrap(),
                    dev: d1,
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(2).unwrap(),
                    dev: d2.clone(),
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: MemDev::with_align(len as usize, 4096),
                intent: make_intent(region, len),
            }],
        )
        .unwrap();

        core.start_clear_at_cursor(&[
            ClearTargetInit {
                data_idx: 1,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            },
            ClearTargetInit {
                data_idx: 2,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            },
        ])
        .unwrap();

        // Externally promote d1 before stepping; clear_step must reconcile it
        // to Promoted without failing the clear run while d2 finishes clearing.
        assert!(core.data[VdevIdx(1)].promote_clearing_to_healthy());
        let r1 = block_on(core.clear_step(4096)).unwrap();
        assert!(!r1.progress.done);
        assert_eq!(r1.promoted_disks, 1);
        assert_eq!(r1.active_disks, 1);
        let snaps = core.clear_disk_snapshots().unwrap();
        assert!(snaps[0].promoted && !snaps[0].failed);
        assert!(!snaps[1].promoted && snaps[1].cursor_bytes == 4096);

        let r2 = block_on(core.clear_step(4096)).unwrap();
        assert!(r2.progress.done);
        assert_eq!(r2.promoted_disks, 2);
        assert_eq!(r2.failed_disks, 0);
        assert!(d2.data.borrow().iter().all(|&b| b == 0));
    }

    #[test]
    fn clear_payload_wave_and_eof_flush_handle_transient_and_fatal_errors() {
        let region = 8192u64;
        let len = 8192u64;
        let eagain = DevError::Io {
            errno: 11,
            transient: true,
        };
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };

        // 1. Transient write error in step_clear_payload_wave keeps target
        //    Clearing and preserves sibling progress, then transient EOF flush
        //    error in flush_finished_clearing_payloads stays retryable.
        let d1 = MemDev::with_align(len as usize, 4096);
        let d2 = MemDev::with_align(len as usize, 4096);
        d1.data.borrow_mut().fill(0x5A);
        d2.data.borrow_mut().fill(0xA5);
        let core = ArrayCore::new(
            ArrayLayout::new(region, 3, 1).unwrap(),
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: MemDev::with_align(len as usize, 4096),
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(1).unwrap(),
                    dev: d1.clone(),
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(2).unwrap(),
                    dev: d2.clone(),
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: MemDev::with_align(len as usize, 4096),
                intent: make_intent(region, len),
            }],
        )
        .unwrap();

        core.start_clear_at_cursor(&[
            ClearTargetInit {
                data_idx: 1,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            },
            ClearTargetInit {
                data_idx: 2,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            },
        ])
        .unwrap();

        d1.set_fail_write(Some(eagain));
        let err = block_on(core.clear_step(4096)).unwrap_err();
        assert!(matches!(err, ArrayError::Dev(e) if e == eagain));
        assert_eq!(core.data[VdevIdx(1)].health(), DiskHealth::Clearing);
        assert!(core.clear.is_active());
        let snaps = core.clear_disk_snapshots().unwrap();
        assert_eq!(snaps[0].cursor_bytes, 0);
        assert_eq!(snaps[1].cursor_bytes, 4096);

        // Clear write error, inject transient flush error on d2 reaching EOF.
        d1.set_fail_write(None);
        d2.set_fail_flush(Some(eagain));
        let err = block_on(core.clear_step(4096)).unwrap_err();
        assert!(matches!(err, ArrayError::Dev(e) if e == eagain));
        assert_eq!(core.data[VdevIdx(2)].health(), DiskHealth::Clearing);
        assert!(core.clear.is_active());
        let snaps = core.clear_disk_snapshots().unwrap();
        assert_eq!(snaps[0].cursor_bytes, 4096);
        assert_eq!(snaps[1].cursor_bytes, len);

        // Clear transient flush error: d2 flushes & promotes at EOF, then d1 finishes.
        d2.set_fail_flush(None);
        let r_edge = block_on(core.clear_step(0)).unwrap();
        assert!(!r_edge.progress.done);
        assert_eq!(r_edge.promoted_disks, 1);
        assert_eq!(core.data[VdevIdx(2)].health(), DiskHealth::Healthy);
        let r_done = block_on(core.clear_step(4096)).unwrap();
        assert!(r_done.progress.done);
        assert_eq!(r_done.promoted_disks, 2);
        assert!(d1.data.borrow().iter().all(|&b| b == 0));
        assert!(d2.data.borrow().iter().all(|&b| b == 0));

        // 2. Fatal EOF flush error on sole target aborts clear slot and preserves EIO.
        let bad = MemDev::with_align(len as usize, 4096);
        bad.set_fail_flush(Some(eio));
        let core_sole = ArrayCore::new(
            ArrayLayout::new(region, 2, 1).unwrap(),
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: MemDev::with_align(len as usize, 4096),
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(1).unwrap(),
                    dev: bad,
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: MemDev::with_align(len as usize, 4096),
                intent: make_intent(region, len),
            }],
        )
        .unwrap();
        core_sole
            .start_clear_at_cursor(&[ClearTargetInit {
                data_idx: 1,
                phase: ClearPhase::Payload,
                cursor_bytes: len,
            }])
            .unwrap();
        let err = block_on(core_sole.clear_step(0)).unwrap_err();
        assert!(matches!(err, ArrayError::Dev(e) if e == eio));
        assert_eq!(
            core_sole.data[VdevIdx(1)].health(),
            DiskHealth::ClearingFailed
        );
        assert!(!core_sole.clear.is_active());

        // 3. Fatal EOF flush error on 1 of 2 targets isolates the failing disk
        //    to ClearingFailed while the healthy sibling promotes to Healthy.
        let bad2 = MemDev::with_align(len as usize, 4096);
        let good2 = MemDev::with_align(len as usize, 4096);
        bad2.set_fail_flush(Some(eio));
        let core_pair = ArrayCore::new(
            ArrayLayout::new(region, 3, 1).unwrap(),
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: MemDev::with_align(len as usize, 4096),
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(1).unwrap(),
                    dev: bad2,
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(2).unwrap(),
                    dev: good2,
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: MemDev::with_align(len as usize, 4096),
                intent: make_intent(region, len),
            }],
        )
        .unwrap();
        core_pair
            .start_clear_at_cursor(&[
                ClearTargetInit {
                    data_idx: 1,
                    phase: ClearPhase::Payload,
                    cursor_bytes: len,
                },
                ClearTargetInit {
                    data_idx: 2,
                    phase: ClearPhase::Payload,
                    cursor_bytes: len,
                },
            ])
            .unwrap();
        let rep = block_on(core_pair.clear_step(0)).unwrap();
        assert!(rep.progress.done);
        assert_eq!(rep.promoted_disks, 1);
        assert_eq!(rep.failed_disks, 1);
        assert_eq!(
            core_pair.data[VdevIdx(1)].health(),
            DiskHealth::ClearingFailed
        );
        assert_eq!(core_pair.data[VdevIdx(2)].health(), DiskHealth::Healthy);
        assert!(!core_pair.clear.is_active());
    }

    #[test]
    fn flush_clearing_disks_marks_fatally_failed_target_and_drops_handle() {
        let region = 8192u64;
        let len = 8192u64;
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };

        let d1_raw = MemDev::with_align(len as usize, 4096);
        let tok1 = Rc::new(());
        let d1_tok = TokenDev::new(d1_raw.clone(), Rc::clone(&tok1));
        let d2_raw = MemDev::with_align(len as usize, 4096);

        let p0_int = {
            let params = IntentParams::new([0x33; 16], [0x44; 16], region, 1);
            let dev = TokenDev::new(
                MemDev::new(params.device_len_required() as usize),
                Rc::new(()),
            );
            block_on(IntentLog::create(dev, params)).unwrap()
        };

        let core = ArrayCore::new(
            ArrayLayout::new(region, 3, 1).unwrap(),
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: TokenDev::new(MemDev::with_align(len as usize, 4096), Rc::new(())),
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(1).unwrap(),
                    dev: d1_tok,
                },
                DataMemberInit::Clearing {
                    slot: DataSlot::new(2).unwrap(),
                    dev: TokenDev::new(d2_raw, Rc::new(())),
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: TokenDev::new(MemDev::with_align(len as usize, 4096), Rc::new(())),
                intent: p0_int,
            }],
        )
        .unwrap();

        core.start_clear_at_cursor(&[
            ClearTargetInit {
                data_idx: 1,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            },
            ClearTargetInit {
                data_idx: 2,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            },
        ])
        .unwrap();

        d1_raw.set_fail_flush(Some(eio));
        assert_eq!(Rc::strong_count(&tok1), 2);
        let results = block_on(core.flush_clearing_disks());
        assert_eq!(results, vec![(1, Err(eio)), (2, Ok(()))]);
        assert_eq!(core.data[VdevIdx(1)].health(), DiskHealth::ClearingFailed);
        assert_eq!(
            Rc::strong_count(&tok1),
            1,
            "fatal flush_clearing_disks must drop failing target handle immediately"
        );
        let snaps = core.clear_disk_snapshots().unwrap();
        assert!(snaps[0].failed && !snaps[0].promoted);
        assert!(!snaps[1].failed && !snaps[1].promoted);
        let rep = core.clear_report().unwrap();
        assert_eq!(rep.failed_disks, 1);
        assert_eq!(rep.active_disks, 1);

        // Surviving clearing disk d2 finishes and promotes cleanly.
        let done = block_on(core.clear_step(len)).unwrap();
        assert!(done.progress.done);
        assert_eq!(done.promoted_disks, 1);
        assert_eq!(done.failed_disks, 1);
        assert_eq!(core.data[VdevIdx(2)].health(), DiskHealth::Healthy);
    }
}
