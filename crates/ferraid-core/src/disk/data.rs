//! A managed data disk owning an algebraic `DataSlotState` and a monotonic
//! `install_gen` generation counter.
//!
//! # Structural handle-drop & capability-lease invariants
//!
//! Backing device (`dev`) handles live ONLY inside `DataSlotState::Healthy`
//! and `DataSlotState::Rebuilding`. `DataSlotState::Failed` and
//! `DataSlotState::Absent` carry zero handles by construction.
//!
//! `DataDiskManager` intentionally exposes NO state-blind `read_at`/`write_at`
//! methods:
//! - Guest/consistency/survivor reads and healthy writes acquire a borrowed
//!   `HealthyData` lease via `DataDiskManager::as_healthy`; every lease I/O
//!   re-verifies `Healthy && install_gen == lease.install_gen` before issuing
//!   device I/O.
//! - Degraded/rebuilding guest writes (parity-first, then spare) and flushes
//!   acquire a borrowed `WritableData` lease via `DataDiskManager::as_writable`
//!   (`Healthy | Rebuilding`, preserved across `promote_rebuilding_to_healthy`),
//!   which deliberately exposes NO read methods so an unfilled `Rebuilding`
//!   spare can never be read into RMW or reconstruction.
//! - Rebuild writes and flushes go strictly through
//!   `DataDiskManager::write_rebuilding` / `flush_rebuilding` (requires
//!   `Rebuilding`).
//! - Array-wide writable flushes go through `DataDiskManager::flush_writable`
//!   (requires `Healthy | Rebuilding`).

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::array::DiskHealth;
use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult, MaybeFilled, ZeroedBuf};
use crate::disk::managed::{run_metered_pinned_io, run_metered_pinned_read, update_metrics};
use crate::disk::metrics::{DiskMetrics, IoOpKind};
use crate::disk::shard::{ShardMeta, ShardSlot, SlotId};
use crate::disk_ref::DiskRef;
use crate::parity::DataSlot;

/// Algebraic state of one data slot.
///
/// Only [`Self::Healthy`], [`Self::Rebuilding`], and [`Self::Clearing`] hold a
/// backing device handle; [`Self::Failed`], [`Self::Absent`], and
/// [`Self::ClearingFailed`] carry zero handles by construction so no failure,
/// absence, or rebuild-cancel transition can ever leak a handle.
pub(crate) enum DataSlotState<D: BlockDev> {
    /// Active, consistent data member accepting guest reads and writes.
    Healthy { dev: Rc<D> },
    /// Replacement data spare being refilled from survivors (guest reads
    /// reconstruct from parity; guest writes update parity first and then
    /// mirror onto the spare; never read directly).
    Rebuilding { dev: Rc<D> },
    /// Newly added data disk being zeroed online; contributes implicit `0` to
    /// parity and is withheld from guest ublk exposure until promoted to
    /// [`Self::Healthy`].
    Clearing { dev: Rc<D> },
    /// Failed or absent clearing data disk — backing handle dropped; keeps
    /// `MemberState::Clearing` in config so it never consumes a parity
    /// tolerance slot (contributes implicit `0` until removed offline).
    ClearingFailed,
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
            Self::Clearing { .. } => DiskHealth::Clearing,
            Self::ClearingFailed => DiskHealth::ClearingFailed,
            Self::Failed => DiskHealth::Failed,
            Self::Absent => DiskHealth::Absent,
        }
    }

    /// Currently installed device handle, unfiltered by health.
    #[cfg(test)]
    fn dev(&self) -> Option<&Rc<D>> {
        match self {
            Self::Healthy { dev } | Self::Rebuilding { dev } | Self::Clearing { dev } => Some(dev),
            Self::ClearingFailed | Self::Failed | Self::Absent => None,
        }
    }
}

pub(crate) struct DataDiskManager<D: BlockDev> {
    id: DiskRef,
    slot: DataSlot,
    len: Cell<u64>,
    io_align: Cell<u32>,
    metrics: Cell<DiskMetrics>,
    /// Algebraic state owning `dev` strictly in `Healthy` / `Rebuilding`.
    /// Async methods clone `Rc<D>` and release the borrow BEFORE `.await`.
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
/// writable (`REQUIRE_HEALTHY == false`: `Healthy | Rebuilding`) or strictly
/// healthy (`REQUIRE_HEALTHY == true`: `Healthy`) at `install_gen` when
/// acquired.
///
/// Every I/O method re-verifies the slot state and `install_gen ==
/// self.install_gen` before issuing device I/O (returning `Err(DevError::Dead)`
/// if the slot failed or was replaced across an `.await`). Because
/// [`DataDiskManager::promote_rebuilding_to_healthy`] preserves `install_gen`,
/// a [`WritableData`] lease acquired while `Rebuilding` stays valid across
/// promotion to `Healthy`.
pub(crate) struct DataLease<'a, D: BlockDev, const REQUIRE_HEALTHY: bool> {
    disk: &'a DataDiskManager<D>,
    install_gen: u64,
}

/// Borrowed capability lease requiring `Healthy | Rebuilding` on the same
/// `install_gen` (write/flush only — deliberately exposes no read methods).
pub(crate) type WritableData<'a, D> = DataLease<'a, D, false>;

/// Borrowed capability lease requiring strictly `Healthy` on the same
/// `install_gen`.
pub(crate) type HealthyData<'a, D> = DataLease<'a, D, true>;

impl<D: BlockDev, const REQUIRE_HEALTHY: bool> Clone for DataLease<'_, D, REQUIRE_HEALTHY> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: BlockDev, const REQUIRE_HEALTHY: bool> Copy for DataLease<'_, D, REQUIRE_HEALTHY> {}

impl<D: BlockDev, const REQUIRE_HEALTHY: bool> DataLease<'_, D, REQUIRE_HEALTHY> {
    fn dev_if_valid(&self) -> Option<Rc<D>> {
        if self.disk.install_gen.get() != self.install_gen {
            return None;
        }
        match &*self.disk.state.borrow() {
            DataSlotState::Healthy { dev } => Some(Rc::clone(dev)),
            DataSlotState::Rebuilding { dev } if !REQUIRE_HEALTHY => Some(Rc::clone(dev)),
            DataSlotState::Rebuilding { .. }
            | DataSlotState::Clearing { .. }
            | DataSlotState::ClearingFailed
            | DataSlotState::Failed
            | DataSlotState::Absent => None,
        }
    }

    /// True iff this data slot still satisfies this lease's health contract on
    /// the same `install_gen` as when this lease was acquired.
    pub(crate) fn is_valid(&self) -> bool {
        if self.disk.install_gen.get() != self.install_gen {
            return false;
        }
        match &*self.disk.state.borrow() {
            DataSlotState::Healthy { .. } => true,
            DataSlotState::Rebuilding { .. } => !REQUIRE_HEALTHY,
            DataSlotState::Clearing { .. }
            | DataSlotState::ClearingFailed
            | DataSlotState::Failed
            | DataSlotState::Absent => false,
        }
    }

    /// Mark this data disk `Failed` ONLY if this lease is still valid (never
    /// failing a replacement spare installed at a newer `install_gen`).
    pub(crate) fn mark_failed_if_valid(&self, err: &DevError) {
        if self.is_valid() {
            self.disk.mark_failed(err);
        }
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

impl<D: BlockDev> HealthyData<'_, D> {
    pub(crate) fn slot(&self) -> DataSlot {
        self.disk.slot
    }

    pub(crate) async fn write_survivor<B: AsRef<MaybeFilled<ShardMeta>>>(
        self,
        off: u64,
        slot: &ShardSlot<B>,
    ) -> DevResult<()> {
        let buf = slot
            .survivor_buf(SlotId::Data(self.slot()), off, slot.len())
            .unwrap_or_else(|| {
                panic!(
                    "write_survivor requires Survivor shard for {:?} at off {off}",
                    self.slot()
                )
            });
        self.write(off, buf).await
    }

    pub(super) fn read_with<M>(
        self,
        off: u64,
        buf: &mut MaybeFilled<M>,
        meta: M,
    ) -> impl std::future::Future<Output = DevResult<()>> {
        self.disk
            .read_pinned_inner(self.install_gen, self.dev_if_valid(), off, buf, meta, true)
    }

    #[cfg(test)]
    pub(crate) fn read(
        self,
        off: u64,
        buf: &mut MaybeFilled,
    ) -> impl std::future::Future<Output = DevResult<()>> {
        self.read_with(off, buf, ())
    }

    /// Read from this healthy data disk while recording all error metrics,
    /// WITHOUT auto-failing the disk on fatal errors so the caller can attempt
    /// parity-backed sector self-healing before failing the slot.
    fn read_no_fail_with<M>(
        self,
        off: u64,
        buf: &mut MaybeFilled<M>,
        meta: M,
    ) -> impl std::future::Future<Output = DevResult<()>> {
        self.disk
            .read_pinned_inner(self.install_gen, self.dev_if_valid(), off, buf, meta, false)
    }

    pub(crate) fn read_no_fail(
        self,
        off: u64,
        buf: &mut MaybeFilled,
    ) -> impl std::future::Future<Output = DevResult<()>> {
        self.read_no_fail_with(off, buf, ())
    }

    pub(super) async fn read_zero_extended_with<M>(
        self,
        off: u64,
        buf: &mut MaybeFilled<M>,
        meta: M,
    ) -> DevResult<()> {
        let Some(dev) = self.dev_if_valid() else {
            buf.reset_unfilled(buf.len());
            return Err(DevError::Dead);
        };
        self.disk
            .read_zero_extended_pinned(self.install_gen, dev, off, buf, meta)
            .await
    }

    #[cfg(test)]
    pub(crate) fn read_zero_extended(
        self,
        off: u64,
        buf: &mut MaybeFilled,
    ) -> impl std::future::Future<Output = DevResult<()>> {
        self.read_zero_extended_with(off, buf, ())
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

    /// Construct an absent data slot with no backing device handle. Starts in
    /// [`DiskHealth::Absent`] with `metrics.failed == 1` so recovery
    /// reconstructs it from survivors.
    pub(crate) fn new_absent(id: DiskRef, slot: DataSlot, len: u64, io_align: u32) -> Self {
        Self::from_state(id, slot, len, io_align, 1, DataSlotState::Absent)
    }

    /// Construct a newly added clearing data slot with a live backing handle.
    /// Starts in [`DiskHealth::Clearing`] with `metrics.failed == 0`.
    pub(crate) fn new_clearing(id: DiskRef, slot: DataSlot, dev: D) -> Self {
        let len = dev.len_bytes();
        let io_align = dev.io_align();
        Self::from_state(
            id,
            slot,
            len,
            io_align,
            0,
            DataSlotState::Clearing { dev: Rc::new(dev) },
        )
    }

    /// Construct a failed or absent clearing data slot with zero backing
    /// handle. Starts in [`DiskHealth::ClearingFailed`] with
    /// `metrics.failed == 1` while contributing implicit `0` to parity (never
    /// consuming a parity tolerance slot).
    pub(crate) fn new_clearing_failed(
        id: DiskRef,
        slot: DataSlot,
        len: u64,
        io_align: u32,
    ) -> Self {
        Self::from_state(id, slot, len, io_align, 1, DataSlotState::ClearingFailed)
    }

    pub(crate) fn id(&self) -> DiskRef {
        self.id
    }

    pub(crate) fn slot(&self) -> DataSlot {
        self.slot
    }

    /// The disk's length in bytes (a device size, not a collection length).
    #[allow(clippy::len_without_is_empty)]
    #[cfg(test)]
    pub(crate) fn write_epoch(&self) -> u64 {
        self.write_epoch.get()
    }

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

    /// True iff this data slot is currently being cleared online
    /// ([`DataSlotState::Clearing`]) or failed/absent while clearing
    /// ([`DataSlotState::ClearingFailed`]); contributes implicit `0` to parity
    /// and is excluded from `missing_data_count()`.
    pub(crate) fn is_clearing_or_failed(&self) -> bool {
        matches!(
            &*self.state.borrow(),
            DataSlotState::Clearing { .. } | DataSlotState::ClearingFailed
        )
    }

    /// True iff this data slot consumes a parity redundancy slot (`Failed`,
    /// `Absent`, or `Rebuilding`; excludes `Healthy`, `Clearing`, and
    /// `ClearingFailed`).
    pub(crate) fn is_missing(&self) -> bool {
        matches!(
            &*self.state.borrow(),
            DataSlotState::Failed | DataSlotState::Absent | DataSlotState::Rebuilding { .. }
        )
    }

    /// Failed/absent/clearing disks hold no guest-writable lease; Healthy and
    /// Rebuilding disks accept guest writes (via RMW or parity-first degraded
    /// writes) and flushes.
    pub(crate) fn writable(&self) -> bool {
        matches!(
            &*self.state.borrow(),
            DataSlotState::Healthy { .. } | DataSlotState::Rebuilding { .. }
        )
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

    pub(crate) fn note_reconstructed(&self, bytes: u64) {
        self.bump(|m| m.reconstructed_bytes = m.reconstructed_bytes.saturating_add(bytes));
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

    /// Acquire a borrowed [`WritableData`] capability lease iff this data disk
    /// is currently `Healthy` or `Rebuilding`.
    pub(crate) fn as_writable(&self) -> Option<WritableData<'_, D>> {
        if self.writable() {
            Some(WritableData {
                disk: self,
                install_gen: self.install_gen.get(),
            })
        } else {
            None
        }
    }

    /// Mark this disk `Failed` after a fatal device error and immediately drop
    /// its backing handle. Idempotent: only the first live -> `Failed` edge
    /// bumps `metrics.failed` (never double-counting from `Absent`).
    fn mark_failed(&self, err: &DevError) {
        let (evicted, changed) = {
            let mut st = self.state.borrow_mut();
            let prev = st.health();
            let changed = prev != DiskHealth::Failed;
            if changed {
                log::error!("disk {} failed: {err}", self.id);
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

    /// Atomically install a replacement spare device and enter
    /// [`DataSlotState::Rebuilding`]. Increments `install_gen`, keeps this
    /// data member's fixed logical vdev length, updates `io_align`, resets
    /// `write_epoch`/`flushed_epoch`, and resets physical-disk counters
    /// (preserving vdev-scoped `guest_*`/`degraded_reads`/`reconstructed_bytes`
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

    /// Transition a `Clearing` data disk to [`DataSlotState::ClearingFailed`]
    /// after a fatal device error, immediately dropping its backing handle
    /// without marking it `Failed` (so it never consumes a parity tolerance
    /// slot).
    fn mark_clearing_failed(&self, err: &DevError) {
        let evicted = {
            let mut st = self.state.borrow_mut();
            if !matches!(*st, DataSlotState::Clearing { .. }) {
                return;
            }
            log::error!("clearing disk {} failed: {err}", self.id);
            self.bump(|m| m.failed += 1);
            std::mem::replace(&mut *st, DataSlotState::ClearingFailed)
        };
        self.bump_health_gen();
        drop(evicted);
    }

    /// Promote a `Clearing` data disk to [`DataSlotState::Healthy`] once its
    /// zero-filled payload and any required expanded parity tail have flushed
    /// durably. Preserves `install_gen`. Returns `true` iff the disk was
    /// `Clearing`.
    pub(crate) fn promote_clearing_to_healthy(&self) -> bool {
        let promoted = {
            let mut st = self.state.borrow_mut();
            let cur = std::mem::replace(&mut *st, DataSlotState::ClearingFailed);
            match cur {
                DataSlotState::Clearing { dev } => {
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

    // ---- role-specific direct I/O methods ---------------------------------

    /// Write a zeroed chunk onto a strictly `Clearing` data disk.
    ///
    /// Deliberately does NOT bump `write_epoch` (clearing writes are never part
    /// of guest-writable flush tracking and must never freeze `clear_idle()` or
    /// `settle()`). Fatal errors transition strictly `Clearing -> ClearingFailed`
    /// and drop the backing handle.
    pub(crate) async fn write_clearing(&self, off: u64, buf: &ZeroedBuf) -> DevResult<()> {
        let buf = buf.as_aligned();
        let install_gen = self.install_gen.get();
        let dev = match &*self.state.borrow() {
            DataSlotState::Clearing { dev } => Rc::clone(dev),
            DataSlotState::Healthy { .. }
            | DataSlotState::Rebuilding { .. }
            | DataSlotState::ClearingFailed
            | DataSlotState::Failed
            | DataSlotState::Absent => return Err(DevError::Dead),
        };
        run_metered_pinned_io(
            &self.metrics,
            IoOpKind::Write,
            off,
            buf.len() as u64,
            dev,
            install_gen,
            &self.install_gen,
            |e| self.mark_clearing_failed(e),
            async |d| d.write_at(off, buf).await,
        )
        .await
    }

    /// Flush a strictly `Clearing` data disk (before checkpointing, entering
    /// `ParityTail`, or promoting to `Healthy`). Fatal errors transition
    /// strictly `Clearing -> ClearingFailed` and drop the backing handle.
    pub(crate) async fn flush_clearing(&self) -> DevResult<()> {
        let install_gen = self.install_gen.get();
        let dev = match &*self.state.borrow() {
            DataSlotState::Clearing { dev } => Rc::clone(dev),
            DataSlotState::Healthy { .. }
            | DataSlotState::Rebuilding { .. }
            | DataSlotState::ClearingFailed
            | DataSlotState::Failed
            | DataSlotState::Absent => return Err(DevError::Dead),
        };
        run_metered_pinned_io(
            &self.metrics,
            IoOpKind::Flush,
            0,
            0,
            dev,
            install_gen,
            &self.install_gen,
            |e| self.mark_clearing_failed(e),
            async |d| d.flush().await,
        )
        .await
    }

    /// Write a reconstructed chunk onto a strictly `Rebuilding` data spare,
    /// truncating the `Reconstructed` shard buffer internally to `write_len`
    /// when clamping to a ragged data disk's tail.
    pub(crate) async fn write_rebuilding<B>(
        &self,
        off: u64,
        write_len: usize,
        slot: &mut ShardSlot<B>,
    ) -> DevResult<()>
    where
        B: AsRef<MaybeFilled<ShardMeta>> + AsMut<MaybeFilled<ShardMeta>>,
    {
        let cur_len = slot.len();
        assert!(
            write_len <= cur_len,
            "write_rebuilding write_len {write_len} exceeds shard len {cur_len}"
        );
        if write_len < cur_len {
            slot.truncate_filled(write_len);
        }
        let buf = slot
            .reconstructed_buf(SlotId::Data(self.slot), off, write_len)
            .unwrap_or_else(|| {
                panic!(
                    "write_rebuilding requires Reconstructed shard for {:?} at off {off}",
                    self.slot
                )
            });
        let install_gen = self.install_gen.get();
        let dev = match &*self.state.borrow() {
            DataSlotState::Rebuilding { dev } => Rc::clone(dev),
            DataSlotState::Healthy { .. }
            | DataSlotState::Clearing { .. }
            | DataSlotState::ClearingFailed
            | DataSlotState::Failed
            | DataSlotState::Absent => {
                return Err(DevError::Dead);
            }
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
            | DataSlotState::Clearing { .. }
            | DataSlotState::ClearingFailed
            | DataSlotState::Failed
            | DataSlotState::Absent => {
                return Err(DevError::Dead);
            }
        };
        self.flush_pinned(install_gen, dev).await
    }

    /// Flush a writable (`Healthy` or `Rebuilding`) data disk.
    pub(crate) async fn flush_writable(&self) -> DevResult<()> {
        let install_gen = self.install_gen.get();
        let dev = match &*self.state.borrow() {
            DataSlotState::Healthy { dev } | DataSlotState::Rebuilding { dev } => Rc::clone(dev),
            DataSlotState::Clearing { .. }
            | DataSlotState::ClearingFailed
            | DataSlotState::Failed
            | DataSlotState::Absent => return Err(DevError::Dead),
        };
        self.flush_pinned(install_gen, dev).await
    }

    // ---- private pinned I/O primitives ------------------------------------

    fn read_pinned_inner<M>(
        &self,
        install_gen: u64,
        dev: Option<Rc<D>>,
        off: u64,
        buf: &mut MaybeFilled<M>,
        meta: M,
        fail_on_fatal: bool,
    ) -> impl std::future::Future<Output = DevResult<()>> {
        run_metered_pinned_read(
            &self.metrics,
            off,
            dev,
            install_gen,
            &self.install_gen,
            buf,
            meta,
            move |e| {
                if fail_on_fatal {
                    self.mark_failed(e);
                }
            },
        )
    }

    fn read_pinned<M>(
        &self,
        install_gen: u64,
        dev: Rc<D>,
        off: u64,
        buf: &mut MaybeFilled<M>,
        meta: M,
    ) -> impl std::future::Future<Output = DevResult<()>> {
        self.read_pinned_inner(install_gen, Some(dev), off, buf, meta, true)
    }

    async fn read_zero_extended_pinned<M>(
        &self,
        install_gen: u64,
        dev: Rc<D>,
        off: u64,
        buf: &mut MaybeFilled<M>,
        meta: M,
    ) -> DevResult<()> {
        let want = buf.len();
        let avail = self.len.get().saturating_sub(off).min(want as u64) as usize;
        if avail == want {
            return self.read_pinned(install_gen, dev, off, buf, meta).await;
        }
        buf.reset_unfilled(want);
        if avail == 0 {
            buf.fill_zero_with(want, meta);
            return Ok(());
        }
        debug_assert!(
            avail.is_multiple_of(self.io_align.get() as usize),
            "zero-extended read tail {avail} must align to member io_align {}",
            self.io_align.get()
        );
        buf.reset_unfilled(avail);
        if let Err(e) = self.read_pinned(install_gen, dev, off, buf, meta).await {
            buf.reset_unfilled(want);
            return Err(e);
        }
        buf.resize_zeroed_filled(want);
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
        let mut buf = MaybeFilled::new_unfilled(4096);
        let err = block_on(lease.read(16384, &mut buf)).unwrap_err();
        assert_eq!(err, DevError::InvalidRange);
        assert!(!buf.is_filled());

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

        // 3. Rebuilding -> promote -> mark_absent() drops handle.
        let (sp2, tok2, _) = make_token_dev();
        mgr.install_rebuilding(sp2);
        assert!(mgr.promote_rebuilding_to_healthy());
        assert_eq!(mgr.health(), DiskHealth::Healthy);
        mgr.mark_absent();
        assert_eq!(mgr.health(), DiskHealth::Absent);
        assert!(!mgr.has_dev());
        assert_eq!(Rc::strong_count(&tok2), 1);

        // 4. Fatal IO error transitions to Failed and drops handle.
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

        // 5. read_no_fail records error metrics without failing the disk or dropping handle.
        let (nf_dev, nf_tok, nf_inner) = make_token_dev();
        let mgr3 = DataDiskManager::with_slot(DiskRef::Data(3), slot0(), nf_dev);
        nf_inner.fail_read.set(Some(eio));
        let mut rbuf = MaybeFilled::new_unfilled(4096);
        let nf_lease = mgr3.as_healthy().expect("healthy lease");
        assert_eq!(block_on(nf_lease.read_no_fail(4096, &mut rbuf)), Err(eio));
        assert!(!rbuf.is_filled());
        assert_eq!(mgr3.health(), DiskHealth::Healthy);
        assert!(mgr3.has_dev());
        assert_eq!(Rc::strong_count(&nf_tok), 2);
        let m3 = mgr3.metrics();
        assert_eq!(m3.read_errors, 1);
        assert_eq!(m3.failed, 0);
        assert_eq!(
            m3.last_error,
            Some(CoreDiskError {
                op: IoOpKind::Read,
                offset: 4096,
                errno: Some(5),
                class: DevErrorClass::Fatal,
            })
        );

        // 6. Failed / Absent constructors start with zero handles and metrics.failed == 1.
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

        let lease0 = mgr.as_healthy().expect("healthy lease");
        assert!(lease0.is_valid());

        // Failing invalidates the lease and keeps install_gen unchanged.
        mgr.fail();
        assert_eq!(mgr.install_gen(), 0);
        assert!(!lease0.is_valid());
        assert!(mgr.as_healthy().is_none());
        assert!(mgr.as_writable().is_none());

        // Installing a rebuilding spare increments install_gen to 1.
        let sp1 = MemDev::with_align(64 * 1024, 4096);
        mgr.install_rebuilding(sp1);
        assert_eq!(mgr.install_gen(), 1);
        assert!(!lease0.is_valid());
        assert!(mgr.as_healthy().is_none());
        let wlease1 = mgr.as_writable().expect("writable lease while rebuilding");
        assert!(wlease1.is_valid());

        // Promoting Rebuilding -> Healthy preserves install_gen (still 1)
        // so `wlease1` stays valid while the stale gen-0 lease stays invalid.
        assert!(mgr.promote_rebuilding_to_healthy());
        assert_eq!(mgr.install_gen(), 1);
        assert!(!lease0.is_valid());
        assert!(wlease1.is_valid());
        assert_eq!(
            block_on(lease0.write(0, &AlignedBuf::new(4096))),
            Err(DevError::Dead)
        );

        // Fresh gen-1 lease works and rebuilding-only ops reject Healthy slots.
        let lease1 = mgr.as_healthy().expect("gen-1 lease");
        assert!(lease1.is_valid());
        let mut rec_slot = ShardSlot::new_data(slot0(), MaybeFilled::new_unfilled(4096));
        rec_slot.fill_from_slice_with_kind(
            0,
            crate::disk::shard::ShardKind::Reconstructed,
            &[0u8; 4096],
        );
        assert_eq!(
            block_on(mgr.write_rebuilding(0, 4096, &mut rec_slot)),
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

        let mut rbuf = MaybeFilled::new_unfilled(4096);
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

    #[test]
    fn invalidated_data_leases_reject_all_io_with_dead() {
        let d0 = MemDev::with_align(64 * 1024, 4096);
        let mgr = DataDiskManager::with_slot(DiskRef::Data(0), slot0(), d0);
        let h_lease = mgr.as_healthy().expect("healthy lease");
        let w_lease = mgr.as_writable().expect("writable lease");

        let mut rbuf = MaybeFilled::new_unfilled(4096);
        let wbuf = AlignedBuf::new(4096);

        // 1. After fail(), all lease I/O returns DevError::Dead without device metrics changes.
        mgr.fail();
        assert_eq!(block_on(h_lease.read(0, &mut rbuf)), Err(DevError::Dead));
        assert_eq!(
            block_on(h_lease.read_no_fail(0, &mut rbuf)),
            Err(DevError::Dead)
        );
        assert_eq!(
            block_on(h_lease.read_zero_extended(0, &mut rbuf)),
            Err(DevError::Dead)
        );
        assert_eq!(block_on(h_lease.write(0, &wbuf)), Err(DevError::Dead));
        assert_eq!(block_on(h_lease.flush()), Err(DevError::Dead));
        assert_eq!(block_on(w_lease.write(0, &wbuf)), Err(DevError::Dead));
        assert_eq!(block_on(w_lease.flush()), Err(DevError::Dead));

        // 2. Even after installing and promoting a replacement (install_gen == 1),
        //    the stale gen-0 leases still reject every operation with DevError::Dead.
        mgr.install_rebuilding(MemDev::with_align(64 * 1024, 4096));
        assert!(mgr.promote_rebuilding_to_healthy());
        assert_eq!(block_on(h_lease.read(0, &mut rbuf)), Err(DevError::Dead));
        assert_eq!(
            block_on(h_lease.read_no_fail(0, &mut rbuf)),
            Err(DevError::Dead)
        );
        assert_eq!(
            block_on(h_lease.read_zero_extended(0, &mut rbuf)),
            Err(DevError::Dead)
        );
        assert_eq!(block_on(h_lease.write(0, &wbuf)), Err(DevError::Dead));
        assert_eq!(block_on(h_lease.flush()), Err(DevError::Dead));
        assert_eq!(block_on(w_lease.write(0, &wbuf)), Err(DevError::Dead));
        assert_eq!(block_on(w_lease.flush()), Err(DevError::Dead));
        let m = mgr.metrics();
        assert_eq!(m.read_errors, 0);
        assert_eq!(m.write_errors, 0);
        assert!(m.last_error.is_none());
    }

    #[test]
    fn flush_clearing_transitions_to_clearing_failed_on_fatal_error_and_drops_handle() {
        let (dev, tok, inner) = make_token_dev();
        let mgr = DataDiskManager::new_clearing(DiskRef::Data(1), slot0(), dev);
        assert_eq!(mgr.health(), DiskHealth::Clearing);
        assert_eq!(Rc::strong_count(&tok), 2);

        // Transient flush error leaves disk Clearing and retains its handle.
        let eagain = DevError::Io {
            errno: 11,
            transient: true,
        };
        inner.set_fail_flush(Some(eagain));
        assert_eq!(block_on(mgr.flush_clearing()), Err(eagain));
        assert_eq!(mgr.health(), DiskHealth::Clearing);
        assert!(mgr.has_dev());
        assert_eq!(Rc::strong_count(&tok), 2);

        // Fatal flush error transitions Clearing -> ClearingFailed and drops handle immediately.
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };
        inner.set_fail_flush(Some(eio));
        assert_eq!(block_on(mgr.flush_clearing()), Err(eio));
        assert_eq!(mgr.health(), DiskHealth::ClearingFailed);
        assert!(!mgr.has_dev());
        assert_eq!(mgr.metrics().failed, 1);
        assert_eq!(
            Rc::strong_count(&tok),
            1,
            "fatal flush_clearing must drop its backing device handle immediately"
        );

        // Subsequent clearing ops on ClearingFailed return DevError::Dead.
        assert_eq!(block_on(mgr.flush_clearing()), Err(DevError::Dead));
        assert_eq!(
            block_on(mgr.write_clearing(0, &ZeroedBuf::new(4096))),
            Err(DevError::Dead)
        );
    }

    #[test]
    fn read_zero_extended_error_on_short_disk_leaves_buffer_unfilled() {
        let dev = MemDev::with_align(4096, 4096);
        let mgr = DataDiskManager::with_slot(DiskRef::Data(0), slot0(), dev.clone());
        let lease = mgr.as_healthy().expect("healthy lease");

        // Pre-populate buffer with non-zero bytes so a stale tail would show if exposed.
        let mut buf = MaybeFilled::new_unfilled(8192);
        buf.fill_from_slice(&[0xEE; 8192]);
        assert!(buf.is_filled());

        let eio = DevError::Io {
            errno: 5,
            transient: true,
        };
        dev.fail_read.set(Some(eio));
        let err = block_on(lease.read_zero_extended(0, &mut buf)).unwrap_err();
        assert_eq!(err, eio);
        assert_eq!(buf.len(), 8192);
        assert!(!buf.is_filled());
        assert!(buf.as_filled().is_none());

        // Succeeding past-EOF read zero-fills the entire buffer.
        dev.fail_read.set(None);
        block_on(lease.read_zero_extended(4096, &mut buf)).unwrap();
        assert!(
            buf.as_filled()
                .expect("past-EOF fill")
                .as_slice()
                .iter()
                .all(|&b| b == 0)
        );

        // Succeeding short-disk read copies `[0..4096)` and zeroes `[4096..8192)`.
        let mut head = AlignedBuf::new(4096);
        head.as_mut_slice().fill(0x5A);
        block_on(dev.write_at(0, &head)).unwrap();
        let mut tagged = MaybeFilled::new_unfilled(8192);
        block_on(lease.read_zero_extended_with(0, &mut tagged, 42u32)).unwrap();
        let (filled, &meta) = tagged.filled_meta().expect("short-disk read filled");
        assert_eq!(meta, 42);
        assert!(filled.as_slice()[..4096].iter().all(|&b| b == 0x5A));
        assert!(filled.as_slice()[4096..].iter().all(|&b| b == 0));
    }
}
