//! A managed data disk owning an algebraic `DataSlotState` and a monotonic
//! `install_gen` generation counter.
//!
//! The guest-write gate is `DataDiskManager::accepts_guest_writes` ==
//! `Healthy`: a `Failed` **or `Rebuilding`** data vdev REJECTS guest writes
//! (an RMW old-data read from an unfilled rebuilding spare would fold garbage
//! into shared parity — permanent damage). There is deliberately no
//! parity-style "keep taking delta writes while rebuilding" method here: that
//! asymmetry (see `ParityDiskManager::accepts_writes`) must never be unified,
//! and the type system enforces it.
//!
//! # Structural handle-drop & capability-lease invariants
//!
//! Backing device (`dev`) handles live ONLY inside `DataSlotState::Healthy`,
//! `DataSlotState::Rebuilding`, and `DataSlotState::FailedForRecovery`.
//! `DataSlotState::Failed` and `DataSlotState::Absent` carry zero handles by
//! construction.
//!
//! `DataDiskManager` intentionally exposes NO state-blind `read_at`/`write_at`
//! methods:
//! - Guest/consistency/survivor I/O acquires a borrowed `HealthyData` lease
//!   via `DataDiskManager::as_healthy`; every lease I/O re-verifies
//!   `Healthy && install_gen == lease.install_gen` before issuing device I/O.
//! - Rebuild writes and flushes go strictly through
//!   `DataDiskManager::write_rebuilding` / `flush_rebuilding` (requires
//!   `Rebuilding`).
//! - Boot-time crash-recovery reads of frozen failed drives go through
//!   `DataDiskManager::read_zero_extended_for_recovery` (requires strictly
//!   `FailedForRecovery`; never reads `Healthy` or an unfilled `Rebuilding`
//!   spare).
//! - Array-wide writable flushes go through `DataDiskManager::flush_writable`
//!   (requires `Healthy | Rebuilding`).

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::array::DiskHealth;
use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use crate::disk::managed::{run_metered_pinned_io, update_metrics};
use crate::disk::metrics::{DiskMetrics, IoOpKind};
use crate::disk_ref::DiskRef;
use crate::parity::DataSlot;

/// Algebraic state of one data slot.
///
/// Only [`Self::Healthy`], [`Self::Rebuilding`], and
/// [`Self::FailedForRecovery`] hold a backing device handle; [`Self::Failed`]
/// and [`Self::Absent`] carry zero handles by construction so no failure,
/// absence, or rebuild-cancel transition can ever leak a handle.
pub(crate) enum DataSlotState<D: BlockDev> {
    /// Active, consistent data member accepting guest reads and writes.
    Healthy { dev: Rc<D> },
    /// Replacement data spare being refilled from survivors (rejects guest
    /// writes; accepts only rebuild writes and flushes).
    Rebuilding { dev: Rc<D> },
    /// Present-but-`Failed` data slot at degraded boot whose backing handle is
    /// retained solely so `recover()` can read its frozen bytes before
    /// [`DataDiskManager::release_recovery_dev`] drops it.
    FailedForRecovery { dev: Rc<D> },
    /// Failed data slot — backing handle dropped.
    Failed,
    /// Absent data slot — backing handle dropped.
    Absent,
}

impl<D: BlockDev> DataSlotState<D> {
    const fn health(&self) -> DiskHealth {
        match self {
            Self::Healthy { .. } => DiskHealth::Healthy,
            Self::Rebuilding { .. } => DiskHealth::Rebuilding,
            Self::FailedForRecovery { .. } | Self::Failed => DiskHealth::Failed,
            Self::Absent => DiskHealth::Absent,
        }
    }

    /// Currently installed device handle, unfiltered by health.
    #[cfg(test)]
    fn dev(&self) -> Option<&Rc<D>> {
        match self {
            Self::Healthy { dev } | Self::Rebuilding { dev } | Self::FailedForRecovery { dev } => {
                Some(dev)
            }
            Self::Failed | Self::Absent => None,
        }
    }
}

pub(crate) struct DataDiskManager<D: BlockDev> {
    id: DiskRef,
    slot: DataSlot,
    len: Cell<u64>,
    io_align: Cell<u32>,
    metrics: Cell<DiskMetrics>,
    /// Algebraic state owning `dev` strictly in `Healthy` / `Rebuilding` /
    /// `FailedForRecovery`. Async methods clone `Rc<D>` and release the borrow
    /// BEFORE `.await`.
    state: RefCell<DataSlotState<D>>,
    /// Monotonic generation incremented ONLY on [`Self::install_rebuilding`]
    /// (never on [`Self::promote_rebuilding_to_healthy`]).
    install_gen: Cell<u64>,
    /// Monotonic counter incremented on every write that may have placed bytes
    /// in the backing device's volatile cache (reset on `install_rebuilding`).
    write_epoch: Cell<u64>,
    /// Highest `write_epoch` snapshot confirmed durable by a successful flush.
    flushed_epoch: Cell<u64>,
    /// Shared monotonic health-transition generation owned by [`ArrayCore`],
    /// bumped on every `DiskHealth` change.
    health_gen: Rc<Cell<u64>>,
}

/// Zero-cost borrowed capability lease proving a [`DataDiskManager`] was
/// strictly `Healthy` at `install_gen` when acquired.
///
/// Every I/O method re-verifies `Healthy && install_gen == self.install_gen`
/// before issuing device I/O (returning `Err(DevError::Dead)` if the slot
/// failed or was replaced across an `.await`).
pub(crate) struct HealthyData<'a, D: BlockDev> {
    disk: &'a DataDiskManager<D>,
    install_gen: u64,
}

impl<D: BlockDev> Clone for HealthyData<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: BlockDev> Copy for HealthyData<'_, D> {}

impl<D: BlockDev> HealthyData<'_, D> {
    fn dev_if_valid(&self) -> Option<Rc<D>> {
        if self.disk.install_gen.get() != self.install_gen {
            return None;
        }
        match &*self.disk.state.borrow() {
            DataSlotState::Healthy { dev } => Some(Rc::clone(dev)),
            DataSlotState::Rebuilding { .. }
            | DataSlotState::FailedForRecovery { .. }
            | DataSlotState::Failed
            | DataSlotState::Absent => None,
        }
    }

    /// True iff this data slot is still strictly `Healthy` on the same
    /// `install_gen` as when this lease was acquired.
    pub(crate) fn is_valid(&self) -> bool {
        self.disk.install_gen.get() == self.install_gen
            && matches!(&*self.disk.state.borrow(), DataSlotState::Healthy { .. })
    }

    /// Mark this data disk `Failed` ONLY if this lease is still valid (never
    /// failing a replacement spare installed at a newer `install_gen`).
    pub(crate) fn mark_failed_if_valid(&self, err: &DevError) {
        if self.is_valid() {
            self.disk.mark_failed(err);
        }
    }

    pub(crate) async fn read(self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        let Some(dev) = self.dev_if_valid() else {
            return Err(DevError::Dead);
        };
        self.disk.read_pinned(self.install_gen, dev, off, buf).await
    }

    pub(crate) async fn read_zero_extended(self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        let Some(dev) = self.dev_if_valid() else {
            return Err(DevError::Dead);
        };
        self.disk
            .read_zero_extended_pinned(self.install_gen, dev, off, buf)
            .await
    }

    pub(crate) async fn write(self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let Some(dev) = self.dev_if_valid() else {
            return Err(DevError::Dead);
        };
        self.disk
            .write_pinned(self.install_gen, dev, off, buf)
            .await
    }

    pub(crate) async fn flush(self) -> DevResult<()> {
        let Some(dev) = self.dev_if_valid() else {
            return Err(DevError::Dead);
        };
        self.disk.flush_pinned(self.install_gen, dev).await
    }
}

impl<D: BlockDev> DataDiskManager<D> {
    fn from_state(
        id: DiskRef,
        slot: DataSlot,
        len: u64,
        io_align: u32,
        failed: u64,
        state: DataSlotState<D>,
    ) -> Self {
        Self {
            id,
            slot,
            len: Cell::new(len),
            io_align: Cell::new(io_align),
            metrics: Cell::new(DiskMetrics {
                failed,
                ..DiskMetrics::default()
            }),
            state: RefCell::new(state),
            install_gen: Cell::new(0),
            write_epoch: Cell::new(0),
            flushed_epoch: Cell::new(0),
            health_gen: Rc::new(Cell::new(0)),
        }
    }

    pub(crate) fn with_health_gen(mut self, health_gen: Rc<Cell<u64>>) -> Self {
        self.health_gen = health_gen;
        self
    }

    fn bump_health_gen(&self) {
        self.health_gen.set(self.health_gen.get().wrapping_add(1));
    }

    pub(crate) fn with_slot(id: DiskRef, slot: DataSlot, dev: D) -> Self {
        let len = dev.len_bytes();
        let io_align = dev.io_align();
        Self::from_state(
            id,
            slot,
            len,
            io_align,
            0,
            DataSlotState::Healthy { dev: Rc::new(dev) },
        )
    }

    /// Construct a permanently failed data slot with no backing device handle.
    /// Starts in [`DiskHealth::Failed`] with `metrics.failed == 1`.
    pub(crate) fn new_failed(id: DiskRef, slot: DataSlot, len: u64, io_align: u32) -> Self {
        Self::from_state(id, slot, len, io_align, 1, DataSlotState::Failed)
    }

    /// Construct a present-but-`Failed` data slot whose device handle is
    /// retained solely for `recover()` to read frozen bytes before dropping it.
    pub(crate) fn new_failed_for_recovery(id: DiskRef, slot: DataSlot, dev: D) -> Self {
        let len = dev.len_bytes();
        let io_align = dev.io_align();
        Self::from_state(
            id,
            slot,
            len,
            io_align,
            1,
            DataSlotState::FailedForRecovery { dev: Rc::new(dev) },
        )
    }

    /// Construct an absent data slot with no backing device handle. Starts in
    /// [`DiskHealth::Absent`] with `metrics.failed == 1` so recovery
    /// reconstructs it from survivors.
    pub(crate) fn new_absent(id: DiskRef, slot: DataSlot, len: u64, io_align: u32) -> Self {
        Self::from_state(id, slot, len, io_align, 1, DataSlotState::Absent)
    }

    pub(crate) fn id(&self) -> DiskRef {
        self.id
    }

    pub(crate) fn slot(&self) -> DataSlot {
        self.slot
    }

    /// The disk's length in bytes (a device size, not a collection length).
    #[allow(clippy::len_without_is_empty)]
    pub(crate) fn len(&self) -> u64 {
        self.len.get()
    }

    #[cfg(test)]
    pub(crate) fn io_align(&self) -> u32 {
        self.io_align.get()
    }

    pub(crate) fn health(&self) -> DiskHealth {
        self.state.borrow().health()
    }

    pub(crate) fn healthy(&self) -> bool {
        matches!(&*self.state.borrow(), DataSlotState::Healthy { .. })
    }

    /// Failed/absent disks take no writes or flushes; Healthy and Rebuilding
    /// ones are flushed (Rebuilding still rejects guest writes).
    pub(crate) fn writable(&self) -> bool {
        matches!(
            &*self.state.borrow(),
            DataSlotState::Healthy { .. } | DataSlotState::Rebuilding { .. }
        )
    }

    /// Guest writes are accepted only while healthy — a Failed or Rebuilding
    /// data vdev rejects them.
    pub(crate) fn accepts_guest_writes(&self) -> bool {
        self.healthy()
    }

    /// True if at least one write accepted by this disk has not yet been
    /// confirmed durable by a subsequent flush.
    pub(crate) fn has_unflushed_writes(&self) -> bool {
        self.write_epoch.get() > self.flushed_epoch.get()
    }

    /// True if a device handle is currently installed in this slot.
    #[cfg(test)]
    pub(crate) fn has_dev(&self) -> bool {
        self.state.borrow().dev().is_some()
    }

    #[cfg(test)]
    pub(crate) fn install_gen(&self) -> u64 {
        self.install_gen.get()
    }

    pub(crate) fn metrics(&self) -> DiskMetrics {
        self.metrics.get()
    }

    fn bump(&self, f: impl FnOnce(&mut DiskMetrics)) {
        update_metrics(&self.metrics, f);
    }

    pub(crate) fn note_guest_read(&self, bytes: u64) {
        self.bump(|m| {
            m.guest_reads += 1;
            m.guest_read_bytes = m.guest_read_bytes.saturating_add(bytes);
        });
    }

    pub(crate) fn note_guest_write(&self, bytes: u64) {
        self.bump(|m| {
            m.guest_writes += 1;
            m.guest_write_bytes = m.guest_write_bytes.saturating_add(bytes);
        });
    }

    pub(crate) fn note_degraded_read(&self) {
        self.bump(|m| m.degraded_reads += 1);
    }

    pub(crate) fn note_reconstructed(&self) {
        self.bump(|m| m.reconstructed_granules += 1);
    }

    /// Acquire a borrowed [`HealthyData`] capability lease iff this data disk
    /// is currently strictly `Healthy`.
    pub(crate) fn as_healthy(&self) -> Option<HealthyData<'_, D>> {
        if self.healthy() {
            Some(HealthyData {
                disk: self,
                install_gen: self.install_gen.get(),
            })
        } else {
            None
        }
    }

    /// Mark this disk `Failed` after a fatal device error and immediately drop
    /// its backing handle. Idempotent: only the first live -> `Failed` edge
    /// bumps `metrics.failed` (never double-counting from `Absent` or
    /// `FailedForRecovery`).
    fn mark_failed(&self, err: &DevError) {
        let (evicted, changed) = {
            let mut st = self.state.borrow_mut();
            let prev = st.health();
            let changed = prev != DiskHealth::Failed;
            if changed {
                log::error!("disk {:?} failed: {err}", self.id);
                if prev != DiskHealth::Absent {
                    self.bump(|m| m.failed += 1);
                }
            }
            (std::mem::replace(&mut *st, DataSlotState::Failed), changed)
        };
        if changed {
            self.bump_health_gen();
        }
        drop(evicted);
    }

    /// Transition a `Healthy` slot to [`DataSlotState::FailedForRecovery`] so
    /// `recover()` can read its frozen bytes before calling
    /// [`Self::release_recovery_dev`]. Unfilled `Rebuilding` spares are
    /// dropped straight to [`DataSlotState::Failed`] (never retained for
    /// recovery).
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn mark_failed_for_recovery(&self) {
        let (evicted, changed) = {
            let mut st = self.state.borrow_mut();
            let prev = st.health();
            let changed = prev != DiskHealth::Failed;
            if changed {
                log::error!("disk {:?} failed (retained handle for recovery)", self.id);
                if prev != DiskHealth::Absent {
                    self.bump(|m| m.failed += 1);
                }
            }
            let cur = std::mem::replace(&mut *st, DataSlotState::Failed);
            let evicted = match cur {
                DataSlotState::Healthy { dev } | DataSlotState::FailedForRecovery { dev } => {
                    *st = DataSlotState::FailedForRecovery { dev };
                    None
                }
                evicted @ DataSlotState::Rebuilding { .. } => Some(evicted),
                DataSlotState::Failed | DataSlotState::Absent => None,
            };
            (evicted, changed)
        };
        if changed {
            self.bump_health_gen();
        }
        drop(evicted);
    }

    /// Administratively fail this data disk and immediately drop its handle.
    pub(crate) fn fail(&self) {
        self.mark_failed(&DevError::Dead);
    }

    /// Mark this data disk `Absent` and immediately drop its handle.
    pub(crate) fn mark_absent(&self) {
        let (evicted, changed) = {
            let mut st = self.state.borrow_mut();
            let prev = st.health();
            let changed = prev != DiskHealth::Absent;
            if changed {
                if prev != DiskHealth::Failed {
                    self.bump(|m| m.failed += 1);
                }
                log::warn!(
                    "disk {:?} is absent; reconstructing from survivors",
                    self.id
                );
            }
            (std::mem::replace(&mut *st, DataSlotState::Absent), changed)
        };
        if changed {
            self.bump_health_gen();
        }
        drop(evicted);
    }

    /// Release any device handle retained in [`DataSlotState::FailedForRecovery`],
    /// transitioning it to [`DataSlotState::Failed`]. Leaves all other states
    /// untouched (`Failed` and `Absent` already hold zero handles by
    /// construction).
    pub(crate) fn release_recovery_dev(&self) {
        let evicted = {
            let mut st = self.state.borrow_mut();
            if matches!(*st, DataSlotState::FailedForRecovery { .. }) {
                Some(std::mem::replace(&mut *st, DataSlotState::Failed))
            } else {
                None
            }
        };
        drop(evicted);
    }

    /// Atomically install a replacement spare device and enter
    /// [`DataSlotState::Rebuilding`]. Increments `install_gen`, keeps this
    /// data member's fixed logical vdev length, updates `io_align`, resets
    /// `write_epoch`/`flushed_epoch`, and resets physical-disk counters
    /// (preserving vdev-scoped `guest_*`/`degraded_reads`/`reconstructed_granules`
    /// and `inflight`), returning the evicted physical metrics for archival.
    pub(crate) fn install_rebuilding(&self, new: D) -> DiskMetrics {
        self.io_align.set(new.io_align());
        self.install_gen.set(
            self.install_gen
                .get()
                .checked_add(1)
                .expect("data slot install_gen overflow"),
        );
        self.write_epoch.set(0);
        self.flushed_epoch.set(0);
        let mut evicted_metrics = DiskMetrics::default();
        self.bump(|m| evicted_metrics = m.take_physical_metrics());
        let evicted = std::mem::replace(
            &mut *self.state.borrow_mut(),
            DataSlotState::Rebuilding { dev: Rc::new(new) },
        );
        self.bump_health_gen();
        drop(evicted);
        evicted_metrics
    }

    /// Promote a `Rebuilding` data disk to [`DataSlotState::Healthy`] once
    /// its rebuild has flushed durably. Preserves `install_gen`. Returns
    /// `true` iff the disk was `Rebuilding`.
    pub(crate) fn promote_rebuilding_to_healthy(&self) -> bool {
        let promoted = {
            let mut st = self.state.borrow_mut();
            let cur = std::mem::replace(&mut *st, DataSlotState::Failed);
            match cur {
                DataSlotState::Rebuilding { dev } => {
                    *st = DataSlotState::Healthy { dev };
                    true
                }
                other => {
                    *st = other;
                    false
                }
            }
        };
        if promoted {
            self.bump_health_gen();
        }
        promoted
    }

    /// Cancel an active rebuild: transition `Rebuilding -> Failed` without
    /// inflating `metrics.failed` and immediately release the spare handle.
    pub(crate) fn cancel_rebuilding(&self) {
        let evicted = {
            let mut st = self.state.borrow_mut();
            if matches!(*st, DataSlotState::Rebuilding { .. }) {
                Some(std::mem::replace(&mut *st, DataSlotState::Failed))
            } else {
                None
            }
        };
        if evicted.is_some() {
            self.bump_health_gen();
        }
        drop(evicted);
    }

    // ---- role-specific direct I/O methods ---------------------------------

    /// Write a reconstructed granule onto a strictly `Rebuilding` data spare.
    pub(crate) async fn write_rebuilding(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let install_gen = self.install_gen.get();
        let dev = match &*self.state.borrow() {
            DataSlotState::Rebuilding { dev } => Rc::clone(dev),
            DataSlotState::Healthy { .. }
            | DataSlotState::FailedForRecovery { .. }
            | DataSlotState::Failed
            | DataSlotState::Absent => return Err(DevError::Dead),
        };
        self.write_pinned(install_gen, dev, off, buf).await
    }

    /// Flush a strictly `Rebuilding` data spare before promoting it to
    /// `Healthy`.
    pub(crate) async fn flush_rebuilding(&self) -> DevResult<()> {
        let install_gen = self.install_gen.get();
        let dev = match &*self.state.borrow() {
            DataSlotState::Rebuilding { dev } => Rc::clone(dev),
            DataSlotState::Healthy { .. }
            | DataSlotState::FailedForRecovery { .. }
            | DataSlotState::Failed
            | DataSlotState::Absent => return Err(DevError::Dead),
        };
        self.flush_pinned(install_gen, dev).await
    }

    /// Zero-extended read strictly for boot-time crash recovery of a
    /// [`DataSlotState::FailedForRecovery`] disk's frozen bytes (never reads
    /// `Healthy`, unfilled `Rebuilding`, `Failed`, or `Absent` slots).
    pub(crate) async fn read_zero_extended_for_recovery(
        &self,
        off: u64,
        buf: &mut AlignedBuf,
    ) -> DevResult<()> {
        let install_gen = self.install_gen.get();
        let dev = match &*self.state.borrow() {
            DataSlotState::FailedForRecovery { dev } => Rc::clone(dev),
            DataSlotState::Healthy { .. }
            | DataSlotState::Rebuilding { .. }
            | DataSlotState::Failed
            | DataSlotState::Absent => return Err(DevError::Dead),
        };
        self.read_zero_extended_pinned(install_gen, dev, off, buf)
            .await
    }

    /// Flush a writable (`Healthy` or `Rebuilding`) data disk.
    pub(crate) async fn flush_writable(&self) -> DevResult<()> {
        let install_gen = self.install_gen.get();
        let dev = match &*self.state.borrow() {
            DataSlotState::Healthy { dev } | DataSlotState::Rebuilding { dev } => Rc::clone(dev),
            DataSlotState::FailedForRecovery { .. }
            | DataSlotState::Failed
            | DataSlotState::Absent => return Err(DevError::Dead),
        };
        self.flush_pinned(install_gen, dev).await
    }

    // ---- private pinned I/O primitives ------------------------------------

    async fn read_pinned(
        &self,
        install_gen: u64,
        dev: Rc<D>,
        off: u64,
        buf: &mut AlignedBuf,
    ) -> DevResult<()> {
        let len = buf.len() as u64;
        run_metered_pinned_io(
            &self.metrics,
            IoOpKind::Read,
            off,
            len,
            dev,
            install_gen,
            &self.install_gen,
            |e| self.mark_failed(e),
            async |d| d.read_at(off, buf).await,
        )
        .await
    }

    async fn read_zero_extended_pinned(
        &self,
        install_gen: u64,
        dev: Rc<D>,
        off: u64,
        buf: &mut AlignedBuf,
    ) -> DevResult<()> {
        let want = buf.len();
        let avail = self.len.get().saturating_sub(off).min(want as u64) as usize;
        if avail == want {
            return self.read_pinned(install_gen, dev, off, buf).await;
        }
        if avail > 0 {
            debug_assert!(
                avail.is_multiple_of(self.io_align.get() as usize),
                "zero-extended read tail {avail} must align to member io_align {}",
                self.io_align.get()
            );
            buf.set_len(avail);
            let res = self.read_pinned(install_gen, dev, off, buf).await;
            buf.set_len(want);
            res?;
        }
        buf.as_mut_slice()[avail..].fill(0);
        Ok(())
    }

    async fn write_pinned(
        &self,
        install_gen: u64,
        dev: Rc<D>,
        off: u64,
        buf: &AlignedBuf,
    ) -> DevResult<()> {
        let res = run_metered_pinned_io(
            &self.metrics,
            IoOpKind::Write,
            off,
            buf.len() as u64,
            dev,
            install_gen,
            &self.install_gen,
            |e| self.mark_failed(e),
            async |d| d.write_at(off, buf).await,
        )
        .await;
        // Bump `write_epoch` on `Ok(())` or non-fatal `Err` ONLY when the slot
        // was NOT replaced by a newer spare (`install_gen` unchanged), so a
        // failed disk retains `has_unflushed_writes() == true` while a newly
        // installed spare's reset `write_epoch` is never polluted.
        if self.install_gen.get() == install_gen
            && match &res {
                Ok(()) => true,
                Err(e) => !e.is_fatal(),
            }
        {
            self.write_epoch.set(self.write_epoch.get().wrapping_add(1));
        }
        res
    }

    async fn flush_pinned(&self, install_gen: u64, dev: Rc<D>) -> DevResult<()> {
        let snap = self.write_epoch.get();
        let res = run_metered_pinned_io(
            &self.metrics,
            IoOpKind::Flush,
            0,
            0,
            dev,
            install_gen,
            &self.install_gen,
            |e| self.mark_failed(e),
            async |d| d.flush().await,
        )
        .await;
        if res.is_ok() && self.install_gen.get() == install_gen && snap > self.flushed_epoch.get() {
            self.flushed_epoch.set(snap);
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::metrics::{CoreDiskError, DevErrorClass};
    use crate::test_support::{MemDev, TokenDev, block_on};

    fn make_token_dev() -> (TokenDev, Rc<()>, MemDev) {
        let tok = Rc::new(());
        let inner = MemDev::with_align(64 * 1024, 4096);
        let dev = TokenDev::new(inner.clone(), Rc::clone(&tok));
        (dev, tok, inner)
    }

    fn slot0() -> DataSlot {
        DataSlot::new(0).unwrap()
    }

    #[test]
    fn invalid_range_classifies_non_fatal_non_transient_and_keeps_disk_healthy() {
        let dev = MemDev::with_align(8192, 4096);
        let disk = DataDiskManager::with_slot(DiskRef::Data(0), slot0(), dev);
        let lease = disk.as_healthy().expect("healthy lease");

        // Out-of-bounds read triggers `DevError::InvalidRange`.
        let mut buf = AlignedBuf::new(4096);
        let err = block_on(lease.read(16384, &mut buf)).unwrap_err();
        assert_eq!(err, DevError::InvalidRange);

        assert_eq!(disk.health(), DiskHealth::Healthy);
        let m = disk.metrics();
        assert_eq!(m.failed, 0);
        assert_eq!(m.read_errors, 1);
        assert_eq!(m.transient_errors, 0);
        assert_eq!(
            m.last_error,
            Some(CoreDiskError {
                op: IoOpKind::Read,
                offset: 16384,
                errno: None,
                class: DevErrorClass::InvalidRange,
            })
        );
    }

    #[test]
    fn every_data_fail_absent_and_cancel_drops_dev_handle_to_rc_1() {
        // 1. Healthy -> fail() drops dev handle to strong_count == 1.
        let (d0, tok0, _) = make_token_dev();
        let mgr = DataDiskManager::with_slot(DiskRef::Data(0), slot0(), d0);
        assert_eq!(Rc::strong_count(&tok0), 2);
        mgr.fail();
        assert_eq!(mgr.health(), DiskHealth::Failed);
        assert!(!mgr.has_dev());
        assert_eq!(Rc::strong_count(&tok0), 1);

        // 2. Rebuilding -> cancel_rebuilding() drops spare without bumping failed.
        let (sp1, tok1, _) = make_token_dev();
        let evicted = mgr.install_rebuilding(sp1);
        assert_eq!(evicted.failed, 1);
        assert_eq!(mgr.metrics().failed, 0);
        assert_eq!(mgr.health(), DiskHealth::Rebuilding);
        assert_eq!(Rc::strong_count(&tok1), 2);
        mgr.cancel_rebuilding();
        assert_eq!(mgr.health(), DiskHealth::Failed);
        assert!(!mgr.has_dev());
        assert_eq!(mgr.metrics().failed, 0);
        assert_eq!(Rc::strong_count(&tok1), 1);

        // 3. Rebuilding -> mark_failed_for_recovery() drops unfilled spare (never retained).
        let (sp_rec, tok_rec, _) = make_token_dev();
        mgr.install_rebuilding(sp_rec);
        assert_eq!(Rc::strong_count(&tok_rec), 2);
        mgr.mark_failed_for_recovery();
        assert_eq!(mgr.health(), DiskHealth::Failed);
        assert!(!mgr.has_dev());
        assert_eq!(Rc::strong_count(&tok_rec), 1);

        // 4. Rebuilding -> promote -> mark_absent() drops handle.
        let (sp2, tok2, _) = make_token_dev();
        mgr.install_rebuilding(sp2);
        assert!(mgr.promote_rebuilding_to_healthy());
        assert_eq!(mgr.health(), DiskHealth::Healthy);
        mgr.mark_absent();
        assert_eq!(mgr.health(), DiskHealth::Absent);
        assert!(!mgr.has_dev());
        assert_eq!(Rc::strong_count(&tok2), 1);

        // 5. FailedForRecovery retains handle until release_recovery_dev() drops it.
        let (rec_dev, rec_tok, _) = make_token_dev();
        let rec_mgr = DataDiskManager::new_failed_for_recovery(DiskRef::Data(1), slot0(), rec_dev);
        assert_eq!(rec_mgr.health(), DiskHealth::Failed);
        assert!(rec_mgr.has_dev());
        assert_eq!(Rc::strong_count(&rec_tok), 2);
        rec_mgr.release_recovery_dev();
        assert_eq!(rec_mgr.health(), DiskHealth::Failed);
        assert!(!rec_mgr.has_dev());
        assert_eq!(Rc::strong_count(&rec_tok), 1);

        // 6. Fatal IO error transitions to Failed and drops handle.
        let (f_dev, f_tok, f_inner) = make_token_dev();
        let mgr2 = DataDiskManager::with_slot(DiskRef::Data(2), slot0(), f_dev);
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };
        f_inner.set_fail_write(Some(eio));
        let buf = AlignedBuf::new(4096);
        let lease = mgr2.as_healthy().expect("healthy lease");
        assert_eq!(block_on(lease.write(0, &buf)), Err(eio));
        assert_eq!(mgr2.health(), DiskHealth::Failed);
        assert!(!mgr2.has_dev());
        assert_eq!(Rc::strong_count(&f_tok), 1);

        // 7. Failed / Absent constructors start with zero handles and metrics.failed == 1.
        let failed = DataDiskManager::<MemDev>::new_failed(DiskRef::Data(0), slot0(), 65536, 4096);
        assert_eq!(failed.health(), DiskHealth::Failed);
        assert!(!failed.has_dev());
        assert_eq!(failed.metrics().failed, 1);

        let absent = DataDiskManager::<MemDev>::new_absent(DiskRef::Data(0), slot0(), 65536, 4096);
        assert_eq!(absent.health(), DiskHealth::Absent);
        assert!(!absent.has_dev());
        assert_eq!(absent.metrics().failed, 1);
    }

    #[test]
    fn install_gen_increments_only_on_install_and_healthy_lease_invalidates() {
        let d0 = MemDev::with_align(64 * 1024, 4096);
        let mgr = DataDiskManager::with_slot(DiskRef::Data(0), slot0(), d0);
        assert_eq!(mgr.install_gen(), 0);

        // Recovery-only read rejects Healthy slots.
        let mut rbuf = AlignedBuf::new(4096);
        assert_eq!(
            block_on(mgr.read_zero_extended_for_recovery(0, &mut rbuf)),
            Err(DevError::Dead)
        );

        let lease0 = mgr.as_healthy().expect("healthy lease");
        assert!(lease0.is_valid());

        // Failing invalidates the lease and keeps install_gen unchanged.
        mgr.fail();
        assert_eq!(mgr.install_gen(), 0);
        assert!(!lease0.is_valid());
        assert!(mgr.as_healthy().is_none());

        // Installing a rebuilding spare increments install_gen to 1.
        let sp1 = MemDev::with_align(64 * 1024, 4096);
        mgr.install_rebuilding(sp1);
        assert_eq!(mgr.install_gen(), 1);
        assert!(!lease0.is_valid());
        assert!(mgr.as_healthy().is_none());

        // Recovery reads must refuse an unfilled Rebuilding spare.
        assert_eq!(
            block_on(mgr.read_zero_extended_for_recovery(0, &mut rbuf)),
            Err(DevError::Dead)
        );

        // Promoting Rebuilding -> Healthy preserves install_gen (still 1)
        // while keeping the stale gen-0 lease permanently invalid.
        assert!(mgr.promote_rebuilding_to_healthy());
        assert_eq!(mgr.install_gen(), 1);
        assert!(!lease0.is_valid());
        assert_eq!(
            block_on(lease0.write(0, &AlignedBuf::new(4096))),
            Err(DevError::Dead)
        );

        // Fresh gen-1 lease works and rebuilding-only ops reject Healthy slots.
        let lease1 = mgr.as_healthy().expect("gen-1 lease");
        assert!(lease1.is_valid());
        assert_eq!(
            block_on(mgr.write_rebuilding(0, &AlignedBuf::new(4096))),
            Err(DevError::Dead)
        );
        assert_eq!(block_on(mgr.flush_rebuilding()), Err(DevError::Dead));
        block_on(lease1.write(0, &AlignedBuf::new(4096))).unwrap();
        assert!(mgr.has_unflushed_writes());
        block_on(lease1.flush()).unwrap();
        assert!(!mgr.has_unflushed_writes());
    }

    #[test]
    fn late_fatal_io_after_replace_and_cancel_does_not_pollute_metrics() {
        use crate::disk::managed::test_helpers::{IoGate, ParkedTokenDev};
        use crate::test_support::poll_once;

        let (tok_dev_a, tok_a, _) = make_token_dev();
        let read_gate = IoGate::new();
        let write_gate = IoGate::new();
        read_gate.arm();
        write_gate.arm();
        let dev_a = ParkedTokenDev {
            inner: tok_dev_a,
            read_gate: Rc::clone(&read_gate),
            write_gate: Rc::clone(&write_gate),
        };
        let mgr = DataDiskManager::with_slot(DiskRef::Data(0), slot0(), dev_a);
        let lease_a = mgr.as_healthy().expect("healthy lease for A");

        let mut rbuf = AlignedBuf::new(4096);
        let wbuf = AlignedBuf::new(4096);
        let mut r_fut = Box::pin(lease_a.read(0, &mut rbuf));
        let mut w_fut = Box::pin(lease_a.write(0, &wbuf));
        assert!(poll_once(r_fut.as_mut()).is_pending());
        assert!(poll_once(w_fut.as_mut()).is_pending());
        assert!(read_gate.parked.get() && write_gate.parked.get());

        // Transition: fail -> install_rebuilding(B) -> cancel_rebuilding (current_dev is now None!).
        mgr.fail();
        let (tok_dev_b, _tok_b, _) = make_token_dev();
        let dev_b = ParkedTokenDev {
            inner: tok_dev_b,
            read_gate: IoGate::new(),
            write_gate: IoGate::new(),
        };
        mgr.install_rebuilding(dev_b);
        mgr.cancel_rebuilding();
        assert_eq!(mgr.health(), DiskHealth::Failed);
        assert!(!mgr.has_dev());
        assert_eq!(mgr.install_gen(), 1);

        // Release retired A's read and write with fatal EIO.
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };
        read_gate.release(Err(eio));
        write_gate.release(Err(eio));
        assert_eq!(block_on(r_fut), Err(eio));
        assert_eq!(block_on(w_fut), Err(eio));

        let m = mgr.metrics();
        assert_eq!(m.read_errors, 0, "retired A read error leaked into metrics");
        assert_eq!(
            m.write_errors, 0,
            "retired A write error leaked into metrics"
        );
        assert_eq!(m.failed, 0, "retired A error must not bump failed counter");
        assert!(
            m.last_error.is_none(),
            "retired A error polluted last_error"
        );
        assert_eq!(Rc::strong_count(&tok_a), 1);
    }
}
