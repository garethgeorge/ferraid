//! Generation-stamped, mutex-serialized slot for resumable background sweeps
//! (`rebuild`, `scrub`, `verify`, and `recover`), plus the unified consistency
//! sweep engine shared by `scrub` and `verify`.
//!
//! Solves two problems in one place:
//! 1. **Buffer retention without boilerplate (`S9`):** Replaces the per-sweep
//!    `Restore*Bufs` drop guards with a single RAII [`SweepStepGuard`] that
//!    checks out reusable buffers `B` for the duration of a step and returns
//!    them to the slot on drop (including early `?` return or future drop) —
//!    ONLY if the slot still holds the same [`SweepGen`].
//! 2. **Cancel + restart ABA safety:** Every run installed into the
//!    slot receives a strictly monotonic [`SweepGen`], and every async step
//!    holds the embedded [`AsyncMutex`] (`step_lock`) so concurrent steps on
//!    the same slot serialize cleanly. Synchronous [`SweepSlot::cancel`] clears
//!    the active run without touching `step_lock`; when a parked step resumes
//!    after any `.await`, [`SweepStepGuard::ensure_current`] sees the
//!    generation mismatch (whether the slot is empty or already running a
//!    restarted generation) and returns [`ArrayError::Cancelled`] without
//!    mutating the new run.

use std::cell::RefCell;

use crate::blockdev::{BlockDev, MaybeFilled};
use crate::disk::HealthyParity;
use crate::sync::join::{join_opt_array, join2};
use crate::sync::{AsyncMutex, AsyncMutexGuard};

use super::status::Progress;
use super::{
    ArrayCore, ArrayError, DATA_IO_BATCH, MAX_DATA_DISKS, MAX_PARITY, join_parity_mut,
    join_parity_opt,
};

/// Monotonic generation token distinguishing distinct sweep runs in a
/// [`SweepSlot`]. Prevents ABA races when a run is cancelled and a new run is
/// immediately installed while an older step future is still unwinding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SweepGen(u64);

struct ActiveSweep<S, B> {
    generation: SweepGen,
    state: S,
    bufs: Option<B>,
}

struct SlotInner<S, B> {
    next_gen: u64,
    active: Option<ActiveSweep<S, B>>,
}

impl<S, B> SlotInner<S, B> {
    fn alloc_gen(&mut self) -> SweepGen {
        let generation = SweepGen(self.next_gen);
        self.next_gen = self
            .next_gen
            .checked_add(1)
            .expect("sweep generation overflow");
        generation
    }
}

/// Interior-mutable slot owning an optional active sweep `(S, B)`, its
/// monotonic [`SweepGen`], and an [`AsyncMutex`] serializing async step
/// execution.
pub(super) struct SweepSlot<S, B> {
    step_lock: AsyncMutex,
    inner: RefCell<SlotInner<S, B>>,
}

impl<S, B> SweepSlot<S, B> {
    pub(super) fn new() -> Self {
        Self {
            step_lock: AsyncMutex::new(),
            inner: RefCell::new(SlotInner {
                next_gen: 1,
                active: None,
            }),
        }
    }

    pub(super) fn is_active(&self) -> bool {
        self.inner.borrow().active.is_some()
    }

    pub(super) fn with_state<R>(&self, f: impl FnOnce(&S) -> R) -> Option<R> {
        self.inner.borrow().active.as_ref().map(|a| f(&a.state))
    }

    pub(super) fn update_state_if_active(&self, f: impl FnOnce(&mut S)) -> bool {
        let mut inner = self.inner.borrow_mut();
        if let Some(active) = inner.active.as_mut() {
            f(&mut active.state);
            true
        } else {
            false
        }
    }

    /// Install a brand-new run with a strictly monotonic [`SweepGen`],
    /// dropping any previous active run.
    pub(super) fn install(&self, state: S, bufs: Option<B>) -> SweepGen {
        let mut inner = self.inner.borrow_mut();
        let generation = inner.alloc_gen();
        inner.active = Some(ActiveSweep {
            generation,
            state,
            bufs,
        });
        generation
    }

    /// Clear the active run if `pred(&state)` is true (used to discard stale
    /// rebuild state whose target died or went absent).
    pub(super) fn clear_if(&self, pred: impl FnOnce(&S) -> bool) -> bool {
        let mut inner = self.inner.borrow_mut();
        if inner.active.as_ref().is_some_and(|a| pred(&a.state)) {
            inner.active = None;
            true
        } else {
            false
        }
    }

    /// Synchronously cancel the active run, dropping its retained buffers and
    /// invalidating any parked step's [`SweepGen`].
    pub(super) fn cancel(&self) -> Option<S> {
        self.inner.borrow_mut().active.take().map(|a| a.state)
    }

    /// Acquire `step_lock` and check out an already-installed sweep's buffers
    /// (allocating via `make_bufs` if `need_bufs(&state, &snap)` is true and no
    /// buffers are cached). Returns `Err(if_missing)` if no sweep is active.
    pub(super) async fn begin_existing<T>(
        &self,
        if_missing: ArrayError,
        snapshot: impl FnOnce(&S) -> T,
        need_bufs: impl FnOnce(&S, &T) -> bool,
        make_bufs: impl FnOnce() -> B,
    ) -> Result<(SweepStepGuard<'_, S, B>, T), ArrayError> {
        self.begin_or_try_init(|| None, snapshot, need_bufs, make_bufs)
            .await
            .ok_or(if_missing)
    }

    /// Acquire `step_lock`, lazily initializing a fresh run via `try_init` if
    /// none is active. Returning `None` from `try_init` leaves the slot empty
    /// and returns `None` (used for recovery's clean-shutdown fast path).
    pub(super) async fn begin_or_try_init<T>(
        &self,
        try_init: impl FnOnce() -> Option<S>,
        snapshot: impl FnOnce(&S) -> T,
        need_bufs: impl FnOnce(&S, &T) -> bool,
        make_bufs: impl FnOnce() -> B,
    ) -> Option<(SweepStepGuard<'_, S, B>, T)> {
        let lock = self.step_lock.lock().await;
        let (generation, snap, bufs) = {
            let mut inner = self.inner.borrow_mut();
            if inner.active.is_none() {
                let state = try_init()?;
                let generation = inner.alloc_gen();
                inner.active = Some(ActiveSweep {
                    generation,
                    state,
                    bufs: None,
                });
            }
            let active = inner.active.as_mut().expect("active initialized above");
            let snap = snapshot(&active.state);
            let need = need_bufs(&active.state, &snap);
            let bufs = active.bufs.take().or_else(|| need.then(make_bufs));
            (active.generation, snap, bufs)
        };
        Some((
            SweepStepGuard {
                slot: self,
                generation,
                bufs,
                _lock: lock,
            },
            snap,
        ))
    }

    #[cfg(test)]
    pub(super) fn with_bufs<R>(&self, f: impl FnOnce(&B) -> R) -> Option<R> {
        self.inner
            .borrow()
            .active
            .as_ref()
            .and_then(|a| a.bufs.as_ref())
            .map(f)
    }
}

/// RAII guard for one in-flight sweep step.
///
/// Holds the checked-out buffers `B`, the run's [`SweepGen`], and the
/// [`AsyncMutexGuard`] on `step_lock`. On drop, `Drop::drop` returns `bufs` to
/// the slot ONLY if the slot still holds the matching [`SweepGen`], and THEN
/// `_lock` drops to wake any waiting step after the `RefCell` borrow is
/// released.
pub(super) struct SweepStepGuard<'a, S, B> {
    slot: &'a SweepSlot<S, B>,
    generation: SweepGen,
    bufs: Option<B>,
    /// Declared last: dropped AFTER `Drop::drop` restores `bufs` and releases
    /// the `RefCell` borrow on `slot.inner`.
    _lock: AsyncMutexGuard<'a>,
}

/// Lightweight `Copy` handle for checking generation liveness and reading or
/// updating active state while [`SweepStepGuard`]'s buffers are mutably
/// borrowed in a sweep loop.
pub(super) struct SweepToken<'a, S, B> {
    slot: &'a SweepSlot<S, B>,
    generation: SweepGen,
}

impl<S, B> Clone for SweepToken<'_, S, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S, B> Copy for SweepToken<'_, S, B> {}

impl<S, B> SweepToken<'_, S, B> {
    /// True iff this step's [`SweepGen`] is still the active generation in the
    /// slot (false if cancelled or replaced by a newer run).
    pub(super) fn is_current(self) -> bool {
        self.slot
            .inner
            .borrow()
            .active
            .as_ref()
            .is_some_and(|a| a.generation == self.generation)
    }

    /// Return `Ok(())` if this generation is still active, or
    /// `Err(ArrayError::Cancelled)` if the run was cancelled or superseded.
    pub(super) fn ensure_current(self) -> Result<(), ArrayError> {
        if self.is_current() {
            Ok(())
        } else {
            Err(ArrayError::Cancelled)
        }
    }

    /// Read the active state iff this step's generation is still current.
    pub(super) fn read_state<R>(self, f: impl FnOnce(&S) -> R) -> Result<R, ArrayError> {
        let inner = self.slot.inner.borrow();
        match inner.active.as_ref() {
            Some(active) if active.generation == self.generation => Ok(f(&active.state)),
            _ => Err(ArrayError::Cancelled),
        }
    }

    /// Mutate the active state iff this step's generation is still current.
    pub(super) fn update_state(self, f: impl FnOnce(&mut S)) -> Result<(), ArrayError> {
        let mut inner = self.slot.inner.borrow_mut();
        match inner.active.as_mut() {
            Some(active) if active.generation == self.generation => {
                f(&mut active.state);
                Ok(())
            }
            _ => Err(ArrayError::Cancelled),
        }
    }
}

impl<S, B> SweepStepGuard<'_, S, B> {
    pub(super) fn token(&self) -> SweepToken<'_, S, B> {
        SweepToken {
            slot: self.slot,
            generation: self.generation,
        }
    }

    /// Split into a `Copy` generation token and mutable access to the
    /// checked-out buffers so loops can check liveness / persist state without
    /// releasing the buffer borrow.
    pub(super) fn split_mut(&mut self) -> (SweepToken<'_, S, B>, Option<&mut B>) {
        (
            SweepToken {
                slot: self.slot,
                generation: self.generation,
            },
            self.bufs.as_mut(),
        )
    }

    #[cfg(test)]
    pub(super) fn bufs_mut(&mut self) -> Option<&mut B> {
        self.bufs.as_mut()
    }

    pub(super) fn is_current(&self) -> bool {
        self.token().is_current()
    }

    pub(super) fn ensure_current(&self) -> Result<(), ArrayError> {
        self.token().ensure_current()
    }

    pub(super) fn read_state<R>(&self, f: impl FnOnce(&S) -> R) -> Result<R, ArrayError> {
        self.token().read_state(f)
    }

    #[cfg(test)]
    pub(super) fn update_state(&self, f: impl FnOnce(&mut S)) -> Result<(), ArrayError> {
        self.token().update_state(f)
    }

    /// Complete the sweep and drop its buffers iff this step's generation is
    /// still current; otherwise leave any newer run untouched and return
    /// `Err(ArrayError::Cancelled)`.
    pub(super) fn finish(&mut self) -> Result<S, ArrayError> {
        let mut inner = self.slot.inner.borrow_mut();
        if inner
            .active
            .as_ref()
            .is_some_and(|a| a.generation == self.generation)
        {
            self.bufs = None;
            Ok(inner.active.take().expect("checked above").state)
        } else {
            Err(ArrayError::Cancelled)
        }
    }

    /// Clear the active run and drop its buffers ONLY if this step's generation
    /// is still current (for fatal-error cleanup that must never clobber a
    /// restarted run). Returns `true` iff this run was current and cleared.
    pub(super) fn abort_if_current(&mut self) -> bool {
        let mut inner = self.slot.inner.borrow_mut();
        if inner
            .active
            .as_ref()
            .is_some_and(|a| a.generation == self.generation)
        {
            self.bufs = None;
            inner.active = None;
            true
        } else {
            false
        }
    }
}

impl<S, B> Drop for SweepStepGuard<'_, S, B> {
    fn drop(&mut self) {
        if let Some(bufs) = self.bufs.take()
            && let Ok(mut inner) = self.slot.inner.try_borrow_mut()
            && let Some(active) = inner.active.as_mut()
            && active.generation == self.generation
        {
            active.bufs = Some(bufs);
        }
    }
}

// ---------------------------------------------------------------------------
// Shared N + P codeword buffers (used by `recover` and `rebuild`)
// ---------------------------------------------------------------------------

/// Reusable `N + P` codeword buffers retained inside `ArrayCore::recovery` and
/// `ArrayCore::rebuild` across step calls (released on completion,
/// cancellation, or fatal abort) so background sweeps neither allocate per
/// chunk nor contend with live guest RMW writes in `ArrayCore::scratch`.
pub(super) struct MemberCodewordBufs {
    pub(super) members: Vec<MaybeFilled>,
    pub(super) reconstructed: Vec<bool>,
}

impl MemberCodewordBufs {
    pub(super) fn new(total_members: usize, buf_len: usize) -> Self {
        Self {
            members: (0..total_members)
                .map(|_| MaybeFilled::new_unfilled(buf_len))
                .collect(),
            reconstructed: vec![false; total_members],
        }
    }

    #[cfg(test)]
    pub(super) fn buf_ptrs(&self) -> Vec<*const u8> {
        self.members.iter().map(|b| b.addr() as *const u8).collect()
    }
}

// ---------------------------------------------------------------------------
// Unified consistency sweep engine (shared by `scrub` and `verify`)
// ---------------------------------------------------------------------------

/// Reusable sweep chunk buffers retained across `scrub_step` (`N + 2P`) or
/// `verify_step` (`N + P`, with empty `parity_out`) calls and released on
/// completion or cancellation.
pub(super) struct ConsistencyBufs {
    shards: Vec<MaybeFilled>,
    stored_parity: Vec<MaybeFilled>,
    parity_out: Vec<MaybeFilled>,
}

impl ConsistencyBufs {
    pub(super) fn new(n: usize, p: usize, buf_len: usize, with_repair_out: bool) -> Self {
        Self {
            shards: (0..n).map(|_| MaybeFilled::new_unfilled(buf_len)).collect(),
            stored_parity: (0..p).map(|_| MaybeFilled::new_unfilled(buf_len)).collect(),
            parity_out: if with_repair_out {
                (0..p).map(|_| MaybeFilled::new_unfilled(buf_len)).collect()
            } else {
                Vec::new()
            },
        }
    }

    #[cfg(test)]
    pub(super) fn buf_ptrs(&self) -> Vec<*const u8> {
        self.shards
            .iter()
            .chain(self.stored_parity.iter())
            .chain(self.parity_out.iter())
            .map(|b| b.addr() as *const u8)
            .collect()
    }
}

/// Compile-time specialization hook for [`ArrayCore::consistency_sweep_step`]:
/// monomorphized (zero `dyn Trait`) so `verify_step` never allocates repair
/// buffers or compiles in parity-rewrite/flush paths.
pub(super) trait ConsistencyReport: Clone {
    const REPAIRS_PARITY: bool;
    const ALLOWS_DEGRADED: bool;
    const HEALTHY_ERR: &'static str;

    fn new_report(total_bytes: u64) -> Self;
    fn progress(&self) -> &Progress;
    fn progress_mut(&mut self) -> &mut Progress;
    fn note_clean(&mut self, bytes: u64);
    fn note_mismatch(&mut self, offset: u64, bytes: u64);
}

struct ConsistencyRead<'a, D: BlockDev> {
    p_leases: [Option<HealthyParity<'a, D>>; MAX_PARITY],
    data_present: [bool; MAX_DATA_DISKS],
    parity_present: [bool; MAX_PARITY],
}

impl<D: BlockDev> ArrayCore<D> {
    fn can_consistency_sweep(&self, allows_degraded: bool) -> bool {
        if allows_degraded {
            self.can_verify()
        } else {
            self.all_healthy()
        }
    }

    /// Concurrently read data and parity shards for one consistency-sweep
    /// stripe at `off`.
    ///
    /// - When `require_all_healthy` is `true` (healthy scrub/verify fast path):
    ///   every parity and every data disk in each `DATA_IO_BATCH` wave must be
    ///   `Healthy`, returning `Err(ArrayError::Geometry(R::HEALTHY_ERR))`
    ///   immediately if any disk is not healthy.
    /// - When `require_all_healthy` is `false` (degraded read-only verify):
    ///   zero-fills past-EOF / clearing data slots, verifies
    ///   `healthy_parity > missing_at_off`, and reads all surviving healthy
    ///   data and parity shards.
    ///
    /// Checks `tok.is_current()` before each data wave and after the drain-all
    /// `join2` completes, and returns leased healthy parities for scrub repair.
    async fn read_consistency_codeword<'a, R: ConsistencyReport>(
        &'a self,
        tok: SweepToken<'_, R, ConsistencyBufs>,
        off: u64,
        require_all_healthy: bool,
        bufs: &mut ConsistencyBufs,
    ) -> Result<ConsistencyRead<'a, D>, ArrayError> {
        let n = self.data.len();
        let p = self.parity.len();

        let mut p_leases: [Option<HealthyParity<'a, D>>; MAX_PARITY] = [const { None }; MAX_PARITY];
        let mut parity_present = [false; MAX_PARITY];
        let mut healthy_p_count = 0usize;
        for (j, m) in self.parity.iter().enumerate() {
            if let Some(p_lease) = m.as_healthy() {
                p_leases[j] = Some(p_lease);
                parity_present[j] = true;
                healthy_p_count += 1;
            } else if require_all_healthy {
                return Err(ArrayError::Geometry(R::HEALTHY_ERR));
            }
        }

        let mut data_present = [false; MAX_DATA_DISKS];
        if !require_all_healthy {
            let mut missing_at_off = 0usize;
            for (i, disk) in self.data.iter().enumerate() {
                if off >= disk.len() || disk.is_clearing_or_failed() {
                    let len = bufs.shards[i].len();
                    bufs.shards[i].fill_zero(len);
                    data_present[i] = true;
                } else if !disk.healthy() {
                    missing_at_off += 1;
                }
            }
            if healthy_p_count <= missing_at_off {
                return Err(ArrayError::Geometry(R::HEALTHY_ERR));
            }
        }

        let (data_read_res, parity_read_res) = {
            let parity_read_fut = join_parity_mut(&mut bufs.stored_parity[..p], |j, sp| {
                p_leases[j].map(|p_lease| p_lease.read(off, sp))
            });
            let data_present_slice = &mut data_present[..n];
            let data_read_fut = async {
                for ((data_chunk, shard_chunk), present_chunk) in self
                    .data
                    .chunks(DATA_IO_BATCH)
                    .zip(bufs.shards.chunks_mut(DATA_IO_BATCH))
                    .zip(data_present_slice.chunks_mut(DATA_IO_BATCH))
                {
                    if !tok.is_current() {
                        return Err(ArrayError::Cancelled);
                    }
                    let mut futs = [const { None }; DATA_IO_BATCH];
                    for (k, ((disk, shard), &already_present)) in data_chunk
                        .iter()
                        .zip(shard_chunk.iter_mut())
                        .zip(present_chunk.iter())
                        .enumerate()
                    {
                        if already_present {
                            continue;
                        }
                        if let Some(l) = disk.as_healthy() {
                            futs[k] = Some(l.read_zero_extended(off, shard));
                        } else if require_all_healthy {
                            return Err(ArrayError::Geometry(R::HEALTHY_ERR));
                        }
                    }
                    let results = join_opt_array(futs).await;
                    for (k, res) in results.into_iter().enumerate() {
                        if let Some(res) = res {
                            res?;
                            present_chunk[k] = true;
                        }
                    }
                }
                Ok::<(), ArrayError>(())
            };
            join2(data_read_fut, parity_read_fut).await
        };
        tok.ensure_current()?;
        data_read_res?;
        for res in parity_read_res.into_iter().flatten() {
            res?;
        }
        Ok(ConsistencyRead {
            p_leases,
            data_present,
            parity_present,
        })
    }

    /// Shared byte-budgeted consistency sweep backing both [`Self::scrub_step`]
    /// and [`Self::verify_step`].
    pub(super) async fn consistency_sweep_step<R: ConsistencyReport>(
        &self,
        slot: &SweepSlot<R, ConsistencyBufs>,
        max_bytes: u64,
    ) -> Result<R, ArrayError> {
        if !self.can_consistency_sweep(R::ALLOWS_DEGRADED) {
            slot.cancel();
            return Err(ArrayError::Geometry(R::HEALTHY_ERR));
        }

        let total = self.parity_cover;
        let buf_len = self.sweep_buf_len();
        let n = self.data.len();
        let p = self.parity.len();

        let Some((mut step, mut report)) = slot
            .begin_or_try_init(
                || {
                    if !self.can_consistency_sweep(R::ALLOWS_DEGRADED) {
                        return None;
                    }
                    Some(R::new_report(total))
                },
                Clone::clone,
                |st, _| {
                    self.can_consistency_sweep(R::ALLOWS_DEGRADED)
                        && max_bytes > 0
                        && st.progress().cursor < total
                },
                || ConsistencyBufs::new(n, p, buf_len, R::REPAIRS_PARITY),
            )
            .await
        else {
            return Err(ArrayError::Geometry(R::HEALTHY_ERR));
        };

        // Re-check health after acquiring `step_lock` (covers the case where a
        // pre-existing run was already active in `slot` when a disk failed
        // while this call waited behind another step).
        if !self.can_consistency_sweep(R::ALLOWS_DEGRADED) {
            step.abort_if_current();
            return Err(ArrayError::Geometry(R::HEALTHY_ERR));
        }

        let loop_res: Result<(), ArrayError> = async {
            if let (tok, Some(bufs)) = step.split_mut() {
                let mut remaining = max_bytes;
                while remaining > 0 && report.progress().cursor < total {
                    tok.ensure_current()?;
                    let off = report.progress().cursor;
                    let raw_span = self.clamp_step_span(total - off, remaining);
                    let span = if R::ALLOWS_DEGRADED {
                        self.clamp_to_unhealthy_data_boundary(off, raw_span)
                    } else {
                        raw_span
                    };
                    for s in &mut bufs.shards {
                        s.reset_unfilled(span);
                    }
                    for sp in &mut bufs.stored_parity {
                        sp.reset_unfilled(span);
                    }
                    for po in &mut bufs.parity_out {
                        po.reset_unfilled(span);
                    }
                    // Serialize against live RMW writes over the same parity bytes
                    // so a check/rewrite never observes or clobbers a concurrent
                    // write's parity delta.
                    let _guard = self
                        .locks
                        .lock(self.lock_range(off, off + span as u64))
                        .await;
                    tok.ensure_current()?;
                    if !self.can_consistency_sweep(R::ALLOWS_DEGRADED) {
                        return Err(ArrayError::Geometry(R::HEALTHY_ERR));
                    }

                    let codeword_ok = if self.all_healthy() {
                        let p_leases = self
                            .read_consistency_codeword(tok, off, true, bufs)
                            .await?
                            .p_leases;
                        if !self.all_healthy() {
                            return Err(ArrayError::Geometry(R::HEALTHY_ERR));
                        }

                        let ok = self.verify_codeword_sync(
                            &bufs.shards,
                            &bufs.stored_parity,
                            None,
                            None,
                        )?;
                        if !ok && R::REPAIRS_PARITY {
                            log::warn!(
                                "scrub: inconsistent stripe at offset {off} (len {span}); rewriting parity from data"
                            );
                            self.encode_parity(&bufs.shards, &mut bufs.parity_out)?;
                            for slot in &p_leases[..p] {
                                if !slot.is_some_and(|l| l.is_valid()) {
                                    return Err(ArrayError::Geometry(R::HEALTHY_ERR));
                                }
                            }
                            let write_results = join_parity_opt(p, |j| {
                                p_leases[j].map(|l| {
                                    l.write(
                                        off,
                                        bufs.parity_out[j].as_filled().expect("encoded parity"),
                                    )
                                })
                            })
                            .await;
                            tok.ensure_current()?;
                            for res in write_results.into_iter().flatten() {
                                res?;
                            }
                        }
                        ok
                    } else {
                        // Degraded read-only `verify`: reconstruct missing data
                        // shards from surviving data + `missing_data` healthy
                        // parities and check the remaining healthy parity
                        // syndromes (`healthy_parity >= missing_data + 1`) with
                        // strictly zero writes.
                        debug_assert!(R::ALLOWS_DEGRADED && !R::REPAIRS_PARITY);
                        let read = self
                            .read_consistency_codeword(tok, off, false, bufs)
                            .await?;
                        if !self.can_consistency_sweep(true) {
                            return Err(ArrayError::Geometry(R::HEALTHY_ERR));
                        }

                        self.verify_codeword_sync(
                            &bufs.shards,
                            &bufs.stored_parity,
                            Some(&read.data_present[..n]),
                            Some(&read.parity_present[..p]),
                        )?
                    };

                    if codeword_ok {
                        report.note_clean(span as u64);
                    } else {
                        if !R::REPAIRS_PARITY {
                            log::warn!(
                                "verify: inconsistent stripe at offset {off} (len {span}, read-only)"
                            );
                        }
                        report.note_mismatch(off, span as u64);
                    }

                    report.progress_mut().cursor += span as u64;
                    remaining = remaining.saturating_sub(span as u64);
                    tok.update_state(|st| *st = report.clone())?;
                }
            }
            Ok(())
        }
        .await;

        if let Err(err) = loop_res {
            // Fatal device errors and geometry disqualifications (e.g. losing
            // too many disks mid-sweep) abort the active sweep slot so a later
            // sweep never resumes a stale cursor and skips `[0..cursor)`.
            // Transient device errors preserve the slot so core-level callers
            // can retry from the same offset.
            if matches!(&err, ArrayError::Geometry(_))
                || matches!(&err, ArrayError::Dev(d) if d.is_fatal())
            {
                step.abort_if_current();
            }
            return Err(err);
        }

        report.progress_mut().done = report.progress().cursor >= total;
        if report.progress().done {
            step.ensure_current()?;
            if R::REPAIRS_PARITY {
                // Make repairs durable before completing the scrub (concurrent
                // drain-all across all parity members).
                let mut flush_futs = [const { None }; MAX_PARITY];
                for (j, m) in self.parity.iter().enumerate() {
                    let Some(p_lease) = m.as_healthy() else {
                        step.abort_if_current();
                        return Err(ArrayError::Geometry(R::HEALTHY_ERR));
                    };
                    flush_futs[j] = Some(p_lease.flush());
                }
                let flush_results = join_opt_array(flush_futs).await;
                step.ensure_current()?;
                for res in flush_results.into_iter().flatten() {
                    if let Err(e) = res {
                        if e.is_fatal() {
                            step.abort_if_current();
                        }
                        return Err(e.into());
                    }
                }
            }
            step.finish()?;
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blockdev::AlignedBuf;
    use crate::test_support::poll_once;
    use std::task::Poll;

    #[test]
    fn sweep_slot_rejects_stale_gen_aba_and_preserves_new_run_bufs() {
        let slot: SweepSlot<u64, Vec<u8>> = SweepSlot::new();
        let g1 = slot.install(10, Some(vec![1u8; 64]));
        assert!(slot.is_active());

        // Check out run 1's buffers under step_lock.
        let mut f1 = Box::pin(slot.begin_existing(
            ArrayError::Geometry("none"),
            |&s| s,
            |_, _| true,
            || vec![0u8; 64],
        ));
        let (mut guard1, snap1) = match poll_once(f1.as_mut()) {
            Poll::Ready(Ok(v)) => v,
            Poll::Ready(Err(e)) => panic!("expected Ready(Ok), got Err({e:?})"),
            Poll::Pending => panic!("expected Ready(Ok), got Pending"),
        };
        assert_eq!(snap1, 10);
        assert!(guard1.is_current());

        // While guard1 is held, a concurrent step parks on step_lock.
        let mut f2 = Box::pin(slot.begin_existing(
            ArrayError::Geometry("none"),
            |&s| s,
            |_, _| false,
            || vec![0u8; 64],
        ));
        assert!(matches!(poll_once(f2.as_mut()), Poll::Pending));

        // Cancel run 1 and immediately install run 2 (ABA).
        assert_eq!(slot.cancel(), Some(10));
        let new_buf = vec![2u8; 64];
        let new_ptr = new_buf.as_ptr();
        let g2 = slot.install(20, Some(new_buf));
        assert_ne!(g1, g2);

        // Stale guard1 sees Cancelled on every operation and never touches run 2.
        assert!(!guard1.is_current());
        assert!(matches!(
            guard1.ensure_current(),
            Err(ArrayError::Cancelled)
        ));
        assert!(matches!(
            guard1.update_state(|s| *s = 999),
            Err(ArrayError::Cancelled)
        ));
        assert!(matches!(guard1.finish(), Err(ArrayError::Cancelled)));
        assert!(!guard1.abort_if_current());

        // Dropping guard1 drops run 1's buffers (does NOT overwrite run 2's)
        // and releases step_lock so f2 immediately acquires run 2.
        drop(guard1);
        assert_eq!(slot.with_state(|&s| s), Some(20));
        assert_eq!(slot.with_bufs(|b| b.as_ptr()), Some(new_ptr));

        let (mut guard2, snap2) = match poll_once(f2.as_mut()) {
            Poll::Ready(Ok(v)) => v,
            Poll::Ready(Err(e)) => panic!("expected f2 Ready(Ok), got Err({e:?})"),
            Poll::Pending => panic!("expected f2 Ready(Ok), got Pending"),
        };
        assert_eq!(snap2, 20);
        assert_eq!(guard2.bufs_mut().unwrap().as_ptr(), new_ptr);
        assert_eq!(guard2.finish().unwrap(), 20);
        assert!(!slot.is_active());
    }

    use std::cell::Cell;
    use std::future::Future;
    use std::pin::Pin;
    use std::rc::Rc;
    use std::task::Context;

    use crate::array::{DataMemberInit, DiskHealth, ParityMemberInit, VerifyReport};
    use crate::blockdev::{DevError, DevResult};
    use crate::disk_ref::DiskRef;
    use crate::intent::{IntentLog, IntentParams};
    use crate::layout::ArrayLayout;
    use crate::meta::DEFAULT_IO_ALIGN;
    use crate::parity::{DataSlot, ParityKind};
    use crate::test_support::{MemDev, block_on};

    #[derive(Clone)]
    struct SweepGatedDev {
        inner: MemDev,
        gate_reads: Rc<Cell<bool>>,
        gate_writes: Rc<Cell<bool>>,
    }

    impl SweepGatedDev {
        fn new(len: usize) -> Self {
            Self {
                inner: MemDev::with_align(len, 4096),
                gate_reads: Rc::new(Cell::new(false)),
                gate_writes: Rc::new(Cell::new(false)),
            }
        }

        async fn wait_gate(gate: Rc<Cell<bool>>) {
            struct Wait(Rc<Cell<bool>>);
            impl Future for Wait {
                type Output = ();
                fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
                    if self.0.get() {
                        Poll::Pending
                    } else {
                        Poll::Ready(())
                    }
                }
            }
            Wait(gate).await;
        }
    }

    impl BlockDev for SweepGatedDev {
        fn len_bytes(&self) -> u64 {
            self.inner.len_bytes()
        }
        fn io_align(&self) -> u32 {
            self.inner.io_align()
        }
        async fn read_at(&self, off: u64, buf: &mut crate::blockdev::UnfilledBuf) -> DevResult<()> {
            Self::wait_gate(Rc::clone(&self.gate_reads)).await;
            self.inner.read_at(off, buf).await
        }
        async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
            Self::wait_gate(Rc::clone(&self.gate_writes)).await;
            self.inner.write_at(off, buf).await
        }
        async fn flush(&self) -> DevResult<()> {
            self.inner.flush().await
        }
    }

    fn make_sweep_array(
        data_lens: &[usize],
        n_parity: usize,
        region: u64,
    ) -> (
        Rc<ArrayCore<SweepGatedDev>>,
        Vec<SweepGatedDev>,
        Vec<SweepGatedDev>,
        IntentParams,
    ) {
        let max_len = data_lens.iter().copied().max().unwrap();
        let region_count = (max_len as u64).div_ceil(region);
        let layout = ArrayLayout::new(region, data_lens.len() as u32, n_parity as u32).unwrap();
        let params = IntentParams::new([0x42; 16], [0x51; 16], region, region_count);
        let ilen = params.device_len_required() as usize;

        let data_devs: Vec<SweepGatedDev> =
            data_lens.iter().map(|&l| SweepGatedDev::new(l)).collect();
        let parity_devs: Vec<SweepGatedDev> =
            (0..n_parity).map(|_| SweepGatedDev::new(max_len)).collect();

        let data_init = data_devs
            .iter()
            .enumerate()
            .map(|(i, dev)| DataMemberInit::Healthy {
                slot: DataSlot::new(i as u8).unwrap(),
                dev: dev.clone(),
            })
            .collect();
        let parity_init = parity_devs
            .iter()
            .enumerate()
            .map(|(j, dev)| {
                let idev = SweepGatedDev::new(ilen);
                let intent = block_on(IntentLog::create(idev, params.clone())).unwrap();
                ParityMemberInit::Healthy {
                    kind: ParityKind::try_from(j as u8).unwrap(),
                    dev: dev.clone(),
                    intent,
                }
            })
            .collect();

        let core = ArrayCore::new(layout, DEFAULT_IO_ALIGN, data_init, parity_init).unwrap();
        (core, data_devs, parity_devs, params)
    }

    #[test]
    fn degraded_verify_zero_fills_past_eof_ragged_data_slots() {
        // Ragged P=2 array: Data(0) is 8 KiB while Data(1), Data(2), P, Q are 16 KiB.
        let (core, _data_devs, parity_devs, _params) =
            make_sweep_array(&[8192, 16384, 16384], 2, 8192);

        let mut b0 = AlignedBuf::new(8192);
        b0.as_mut_slice().fill(0xA5);
        let mut b1 = AlignedBuf::new(16384);
        b1.as_mut_slice().fill(0x3C);
        let mut b2 = AlignedBuf::new(16384);
        b2.as_mut_slice().fill(0x69);
        block_on(core.write(0, 0, &b0)).unwrap();
        block_on(core.write(1, 0, &b1)).unwrap();
        block_on(core.write(2, 0, &b2)).unwrap();
        block_on(core.settle()).unwrap();

        // Fail Data(1): P=2 still has healthy_parity (2) > missing_data (1).
        core.fail_disk(DiskRef::Data(1));
        assert!(core.can_verify());

        let p0_writes_before = core.parity[0].metrics().dev_writes;
        let p1_writes_before = core.parity[1].metrics().dev_writes;

        // First chunk [0..8192) populates bufs.shards[0] with non-zero 0xA5;
        // second chunk [8192..16384) is past Data(0)'s EOF so read_consistency_codeword
        // must zero-fill bufs.shards[0] and skip reading Data(0).
        let r1 = block_on(core.verify_step(8192)).unwrap();
        assert!(!r1.progress.done);
        assert_eq!(r1.clean_bytes, 8192);
        assert_eq!(r1.mismatched_bytes, 0);

        let r2 = block_on(core.verify_step(8192)).unwrap();
        assert!(r2.progress.done);
        assert_eq!(r2.clean_bytes, 16384);
        assert_eq!(r2.mismatched_bytes, 0);
        assert_eq!(core.parity[0].metrics().dev_writes, p0_writes_before);
        assert_eq!(core.parity[1].metrics().dev_writes, p1_writes_before);

        // Corrupt Q at past-EOF stripe [8192..16384): stepping 8 KiB at a time,
        // [0..8192) stays clean while [8192..16384) detects the mismatch without
        // issuing any writes.
        parity_devs[1].inner.data.borrow_mut()[8192..12288].fill(0xFF);
        let r_bad1 = block_on(core.verify_step(8192)).unwrap();
        assert!(!r_bad1.progress.done);
        assert_eq!(r_bad1.clean_bytes, 8192);
        assert_eq!(r_bad1.mismatched_bytes, 0);
        let r_bad2 = block_on(core.verify_step(8192)).unwrap();
        assert!(r_bad2.progress.done);
        assert_eq!(r_bad2.clean_bytes, 8192);
        assert_eq!(r_bad2.mismatched_bytes, 8192);
        assert_eq!(core.parity[0].metrics().dev_writes, p0_writes_before);
        assert_eq!(core.parity[1].metrics().dev_writes, p1_writes_before);
    }

    #[test]
    fn read_consistency_codeword_rejects_insufficient_healthy_parity() {
        // Direct check of the local defensive guard in read_consistency_codeword
        // (unreachable through verify_step due to the synchronous can_verify() pre-check).
        let (core, _data_devs, _parity_devs, _params) = make_sweep_array(&[16384, 16384], 2, 8192);
        core.fail_disk(DiskRef::Data(0));
        core.fail_disk(DiskRef::Parity(1));

        let slot: SweepSlot<VerifyReport, ConsistencyBufs> = SweepSlot::new();
        slot.install(VerifyReport::new_report(16384), None);
        let (mut step, _) = block_on(slot.begin_existing(
            ArrayError::Geometry("none"),
            Clone::clone,
            |_, _| true,
            || ConsistencyBufs::new(2, 2, 4096, false),
        ))
        .unwrap();
        let (tok, bufs) = step.split_mut();
        let bufs = bufs.unwrap();
        let err = match block_on(core.read_consistency_codeword(tok, 0, false, bufs)) {
            Ok(_) => panic!("expected insufficient parity geometry error"),
            Err(e) => e,
        };
        assert!(matches!(
            err,
            ArrayError::Geometry("verify requires at least missing_data + 1 healthy parity disks")
        ));
    }

    #[test]
    fn consistency_sweep_cancels_between_data_read_waves() {
        // Wide array (N = DATA_IO_BATCH + 2) spans two data read waves in
        // read_consistency_codeword. Cancel while parked in wave 1 and verify
        // wave 2 aborts with Cancelled without reading wave-2 disks.
        let lens = vec![8192usize; DATA_IO_BATCH + 2];
        let (core, data_devs, _parity_devs, _params) = make_sweep_array(&lens, 1, 8192);
        block_on(core.settle()).unwrap();

        let wave2_reads_before = core.data[DATA_IO_BATCH].metrics().dev_reads;
        data_devs[0].gate_reads.set(true);
        let mut s_fut = Box::pin(core.scrub_step(4096));
        assert!(poll_once(s_fut.as_mut()).is_pending());

        assert!(core.cancel_scrub().is_some());
        data_devs[0].gate_reads.set(false);
        let err = block_on(s_fut).unwrap_err();
        assert!(
            matches!(err, ArrayError::Cancelled),
            "expected Cancelled between data read waves, got {err:?}"
        );
        assert_eq!(
            core.data[DATA_IO_BATCH].metrics().dev_reads,
            wave2_reads_before
        );
    }

    #[test]
    fn consistency_sweep_aborts_on_post_lock_and_mid_read_degradation() {
        // 1. Post-step_lock degradation while a pre-existing active run stays in slot:
        //    step 1 advances 4 KiB (leaving slot active at cursor 4096), step 2
        //    waits on step_lock, Data(0) fails before step 2 polls -> aborts slot.
        let (core1, data_devs1, _parity_devs1, _params1) =
            make_sweep_array(&[16384, 16384], 1, 8192);
        block_on(core1.settle()).unwrap();

        data_devs1[0].gate_reads.set(true);
        let mut step1 = Box::pin(core1.scrub_step(4096));
        assert!(poll_once(step1.as_mut()).is_pending());

        let mut step2 = Box::pin(core1.scrub_step(4096));
        assert!(poll_once(step2.as_mut()).is_pending());

        data_devs1[0].gate_reads.set(false);
        let r1 = block_on(step1).unwrap();
        assert!(!r1.progress.done);
        assert_eq!(r1.progress.cursor, 4096);
        assert!(core1.scrub.is_active());

        core1.fail_disk(DiskRef::Data(0));
        let err = block_on(step2).unwrap_err();
        assert!(
            matches!(err, ArrayError::Geometry("scrub requires a healthy array")),
            "expected post-step_lock geometry abort, got {err:?}"
        );
        assert!(!core1.scrub.is_active());

        // 2. Mid-read healthy scrub degradation (post-read !all_healthy() check).
        let (core2, data_devs2, _parity_devs2, _params2) =
            make_sweep_array(&[16384, 16384], 1, 8192);
        block_on(core2.settle()).unwrap();

        data_devs2[0].gate_reads.set(true);
        let mut s_fut = Box::pin(core2.scrub_step(4096));
        assert!(poll_once(s_fut.as_mut()).is_pending());

        core2.fail_disk(DiskRef::Data(0));
        data_devs2[0].gate_reads.set(false);
        let err = block_on(s_fut).unwrap_err();
        assert!(
            matches!(err, ArrayError::Geometry("scrub requires a healthy array")),
            "expected mid-read healthy scrub abort, got {err:?}"
        );
        assert!(!core2.scrub.is_active());

        // 3. Mid-read scrub parity replacement ABA: parity[0] is failed, replaced,
        //    and promoted back to Healthy at install_gen == 1 while scrub is parked
        //    mid-read; all_healthy() is true again, but gen-0 p_leases[0] fails
        //    is_valid() before repair write and aborts cleanly.
        let (core3, data_devs3, parity_devs3, params3) = make_sweep_array(&[16384, 16384], 1, 8192);
        block_on(core3.settle()).unwrap();
        // Poison gen-0 parity so verify_codeword_sync detects a mismatch and enters repair.
        parity_devs3[0].inner.data.borrow_mut()[0..4096].fill(0xEE);

        data_devs3[0].gate_reads.set(true);
        let mut aba_fut = Box::pin(core3.scrub_step(4096));
        assert!(poll_once(aba_fut.as_mut()).is_pending());

        core3.fail_disk(DiskRef::Parity(0));
        let sp = SweepGatedDev::new(16384);
        let sp_idev = SweepGatedDev::new(params3.device_len_required() as usize);
        let sp_log = block_on(IntentLog::create(sp_idev, params3)).unwrap();
        core3
            .replace_parity_disk_at_cursor(0, sp.clone(), sp_log, 16384)
            .unwrap();
        let sync_done = block_on(core3.parity_sync_step(0)).unwrap();
        assert!(sync_done.progress.done);
        assert!(core3.all_healthy());

        let sp_writes_before = core3.parity[0].metrics().dev_writes;
        data_devs3[0].gate_reads.set(false);
        let err = block_on(aba_fut).unwrap_err();
        assert!(
            matches!(err, ArrayError::Geometry("scrub requires a healthy array")),
            "expected stale-lease parity ABA abort, got {err:?}"
        );
        assert_eq!(core3.parity[0].metrics().dev_writes, sp_writes_before);
        assert!(!core3.scrub.is_active());

        // 4. Mid-read degraded verify degradation (losing last spare parity).
        let (core4, data_devs4, _parity_devs4, _params4) =
            make_sweep_array(&[16384, 16384], 2, 8192);
        block_on(core4.settle()).unwrap();
        core4.fail_disk(DiskRef::Data(0));
        assert!(core4.can_verify());

        data_devs4[1].gate_reads.set(true);
        let mut v_fut = Box::pin(core4.verify_step(4096));
        assert!(poll_once(v_fut.as_mut()).is_pending());

        core4.fail_disk(DiskRef::Parity(1));
        assert!(!core4.can_verify());
        data_devs4[1].gate_reads.set(false);
        let err = block_on(v_fut).unwrap_err();
        assert!(
            matches!(
                err,
                ArrayError::Geometry(
                    "verify requires at least missing_data + 1 healthy parity disks"
                )
            ),
            "expected mid-read degraded verify abort, got {err:?}"
        );
        assert!(!core4.verify.is_active());
    }

    #[test]
    fn scrub_final_flush_handles_lost_parity_transient_and_fatal_errors() {
        let eagain = DevError::Io {
            errno: 11,
            transient: true,
        };
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };

        // 1. Parity fails while final repair write is parked (completing Ok):
        //    reaches final flush, sees as_healthy() == None, aborts scrub.
        let (core1, _data_devs1, parity_devs1, _params1) = make_sweep_array(&[8192, 8192], 1, 8192);
        block_on(core1.settle()).unwrap();
        parity_devs1[0].inner.data.borrow_mut()[0..8192].fill(0xCC);

        parity_devs1[0].gate_writes.set(true);
        let mut s_fut = Box::pin(core1.scrub_step(8192));
        assert!(poll_once(s_fut.as_mut()).is_pending());

        core1.fail_disk(DiskRef::Parity(0));
        parity_devs1[0].gate_writes.set(false);
        let err = block_on(s_fut).unwrap_err();
        assert!(
            matches!(err, ArrayError::Geometry("scrub requires a healthy array")),
            "expected lost-parity final-flush abort, got {err:?}"
        );
        assert!(!core1.scrub.is_active());

        // 2. Transient final-flush error keeps scrub active and retryable.
        let (core2, _data_devs2, parity_devs2, _params2) = make_sweep_array(&[8192, 8192], 1, 8192);
        block_on(core2.settle()).unwrap();
        parity_devs2[0].inner.set_fail_flush(Some(eagain));
        let err = block_on(core2.scrub_step(8192)).unwrap_err();
        assert!(matches!(err, ArrayError::Dev(e) if e == eagain));
        assert_eq!(core2.parity[0].health(), DiskHealth::Healthy);
        assert!(core2.scrub.is_active());

        parity_devs2[0].inner.set_fail_flush(None);
        let rep = block_on(core2.scrub_step(0)).unwrap();
        assert!(rep.progress.done);
        assert!(!core2.scrub.is_active());

        // 3. Fatal final-flush error fails parity and aborts scrub slot.
        let (core3, _data_devs3, parity_devs3, _params3) = make_sweep_array(&[8192, 8192], 1, 8192);
        block_on(core3.settle()).unwrap();
        parity_devs3[0].inner.set_fail_flush(Some(eio));
        let err = block_on(core3.scrub_step(8192)).unwrap_err();
        assert!(matches!(err, ArrayError::Dev(e) if e == eio));
        assert_eq!(core3.parity[0].health(), DiskHealth::Failed);
        assert!(!core3.scrub.is_active());
    }
}
