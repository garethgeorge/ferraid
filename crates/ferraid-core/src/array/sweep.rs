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
//! 2. **Cancel + restart ABA safety (`P2-C3`):** Every run installed into the
//!    slot receives a strictly monotonic [`SweepGen`], and every async step
//!    holds the embedded [`AsyncMutex`] (`step_lock`) so concurrent steps on
//!    the same slot serialize cleanly. Synchronous [`SweepSlot::cancel`] clears
//!    the active run without touching `step_lock`; when a parked step resumes
//!    after any `.await`, [`SweepStepGuard::ensure_current`] sees the
//!    generation mismatch (whether the slot is empty or already running a
//!    restarted generation) and returns [`ArrayError::Cancelled`] without
//!    mutating the new run.

use std::cell::RefCell;

use crate::async_mutex::{AsyncMutex, AsyncMutexGuard};
use crate::blockdev::{AlignedBuf, BlockDev};
use crate::parity::{DataShard, ParityShard};

use super::status::Progress;
use super::{ArrayCore, ArrayError};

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

    /// Install a brand-new run with a strictly monotonic [`SweepGen`],
    /// dropping any previous active run.
    pub(super) fn install(&self, state: S, bufs: Option<B>) -> SweepGen {
        let mut inner = self.inner.borrow_mut();
        let generation = SweepGen(inner.next_gen);
        inner.next_gen = inner
            .next_gen
            .checked_add(1)
            .expect("sweep generation overflow");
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
        let lock = self.step_lock.lock().await;
        let (generation, snap, bufs) = {
            let mut inner = self.inner.borrow_mut();
            let Some(active) = inner.active.as_mut() else {
                return Err(if_missing);
            };
            let snap = snapshot(&active.state);
            let need = need_bufs(&active.state, &snap);
            let bufs = active.bufs.take().or_else(|| need.then(make_bufs));
            (active.generation, snap, bufs)
        };
        Ok((
            SweepStepGuard {
                slot: self,
                generation,
                bufs,
                _lock: lock,
            },
            snap,
        ))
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
                let generation = SweepGen(inner.next_gen);
                inner.next_gen = inner
                    .next_gen
                    .checked_add(1)
                    .expect("sweep generation overflow");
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
// Unified consistency sweep engine (shared by `scrub` and `verify`)
// ---------------------------------------------------------------------------

/// Reusable granule buffers retained across `scrub_step` (`N + 2P`) or
/// `verify_step` (`N + P`, with empty `parity_out`) calls and released on
/// completion or cancellation.
pub(super) struct ConsistencyBufs {
    shards: Vec<AlignedBuf>,
    stored_parity: Vec<AlignedBuf>,
    parity_out: Vec<AlignedBuf>,
}

impl ConsistencyBufs {
    pub(super) fn new(n: usize, p: usize, gsize: usize, with_repair_out: bool) -> Self {
        Self {
            shards: (0..n).map(|_| AlignedBuf::new(gsize)).collect(),
            stored_parity: (0..p).map(|_| AlignedBuf::new(gsize)).collect(),
            parity_out: if with_repair_out {
                (0..p).map(|_| AlignedBuf::new(gsize)).collect()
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
            .map(AlignedBuf::as_ptr)
            .collect()
    }
}

/// Compile-time specialization hook for [`ArrayCore::consistency_sweep_step`]:
/// monomorphized (zero `dyn Trait`) so `verify_step` never allocates repair
/// buffers or compiles in parity-rewrite/flush paths.
pub(super) trait ConsistencyReport: Clone {
    const REPAIRS_PARITY: bool;
    const HEALTHY_ERR: &'static str;

    fn new_report(total: u64) -> Self;
    fn progress(&self) -> &Progress;
    fn progress_mut(&mut self) -> &mut Progress;
    fn note_clean(&mut self);
    fn note_mismatch(&mut self, granule: u64);
}

impl<D: BlockDev> ArrayCore<D> {
    /// Shared per-granule consistency sweep backing both [`Self::scrub_step`]
    /// and [`Self::verify_step`].
    pub(super) async fn consistency_sweep_step<R: ConsistencyReport>(
        &self,
        slot: &SweepSlot<R, ConsistencyBufs>,
        max_granules: u64,
    ) -> Result<R, ArrayError> {
        if self.all_disks().any(|m| !m.healthy()) {
            return Err(ArrayError::Geometry(R::HEALTHY_ERR));
        }

        let g = self.layout.granule_size();
        let gsize = g as usize;
        let total = self.parity_cover.div_ceil(g);
        let n = self.data.len();
        let p = self.parity.len();

        let Some((mut step, mut report)) = slot
            .begin_or_try_init(
                || {
                    if self.all_disks().any(|m| !m.healthy()) {
                        return None;
                    }
                    Some(R::new_report(total))
                },
                Clone::clone,
                |st, _| {
                    !self.all_disks().any(|m| !m.healthy())
                        && max_granules > 0
                        && st.progress().cursor < total
                },
                || ConsistencyBufs::new(n, p, gsize, R::REPAIRS_PARITY),
            )
            .await
        else {
            return Err(ArrayError::Geometry(R::HEALTHY_ERR));
        };

        // Re-check health after acquiring `step_lock` (covers the case where a
        // pre-existing run was already active in `slot` when a disk failed
        // while this call waited behind another step).
        if self.all_disks().any(|m| !m.healthy()) {
            return Err(ArrayError::Geometry(R::HEALTHY_ERR));
        }

        if let (tok, Some(bufs)) = step.split_mut() {
            for _ in 0..max_granules {
                if report.progress().cursor >= total {
                    break;
                }
                tok.ensure_current()?;
                let granule = report.progress().cursor;
                let gstart = self.layout.granule_start(granule);
                let span = (self.parity_cover - gstart).min(g) as usize;
                for s in &mut bufs.shards {
                    s.set_len(span);
                }
                for sp in &mut bufs.stored_parity {
                    sp.set_len(span);
                }
                for po in &mut bufs.parity_out {
                    po.set_len(span);
                }
                // Serialize against live RMW writes over the same parity bytes
                // so a check/rewrite never observes or clobbers a concurrent
                // write's parity delta.
                let _guard = self.locks.lock(granule..granule + 1).await;
                tok.ensure_current()?;

                let read_data_res = self.read_data_codeword(gstart, &mut bufs.shards).await;
                tok.ensure_current()?;
                read_data_res?;

                for (j, m) in self.parity.iter().enumerate() {
                    let read_p_res = m.read_at(gstart, &mut bufs.stored_parity[j]).await;
                    tok.ensure_current()?;
                    read_p_res?;
                }

                let codeword_ok = {
                    let data_shards: Vec<DataShard<'_>> = self
                        .data
                        .iter()
                        .zip(bufs.shards.iter())
                        .map(|(d, b)| DataShard::new(d.slot(), b.as_slice()))
                        .collect();
                    let parity_shards: Vec<ParityShard<'_>> = self
                        .parity
                        .iter()
                        .zip(bufs.stored_parity.iter())
                        .map(|(p, b)| ParityShard::new(p.kind(), b.as_slice()))
                        .collect();
                    let mut code = self.code.borrow_mut();
                    code.verify(&data_shards, &parity_shards)?
                };

                if codeword_ok {
                    report.note_clean();
                } else {
                    if R::REPAIRS_PARITY {
                        log::warn!(
                            "scrub: inconsistent stripe at granule {granule}; rewriting parity from data"
                        );
                        self.encode_parity(&bufs.shards, &mut bufs.parity_out)?;
                        for (j, m) in self.parity.iter().enumerate() {
                            let write_res = m.write_at(gstart, &bufs.parity_out[j]).await;
                            tok.ensure_current()?;
                            write_res?;
                        }
                    } else {
                        log::warn!("verify: inconsistent stripe at granule {granule} (read-only)");
                    }
                    report.note_mismatch(granule);
                }

                report.progress_mut().cursor += 1;
                tok.update_state(|st| *st = report.clone())?;
            }
        }

        report.progress_mut().done = report.progress().cursor >= total;
        if report.progress().done {
            step.ensure_current()?;
            if R::REPAIRS_PARITY {
                // Make repairs durable before completing the scrub.
                for m in self.parity.iter() {
                    let flush_res = m.flush().await;
                    step.ensure_current()?;
                    flush_res?;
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
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    fn poll_once<F: Future>(fut: Pin<&mut F>) -> Poll<F::Output> {
        let mut cx = Context::from_waker(Waker::noop());
        fut.poll(&mut cx)
    }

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
}
