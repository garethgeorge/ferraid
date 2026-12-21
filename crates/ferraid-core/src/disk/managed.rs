//! One managed physical data disk: its device, cached length, health state, and
//! per-disk metrics, plus the guarded IO helpers.
//!
//! A disk fails *itself* on a fatal device error: every IO method
//! (`read_at`/`write_at`/`flush`, and `read_zero_extended` through them)
//! classifies its result and calls [`ManagedDisk::mark_failed`] before a
//! fatal error propagates. Call sites therefore never need a hand-rolled
//! `is_fatal() -> mark_failed` dance — they only decide *policy* (retry,
//! skip-and-degrade, or abort); the health transition and the
//! `disks_failed` count live on the disk that produced the error.
//!
//! Health transitions are restricted to explicit state-machine operations
//! ([`Self::fail`], [`Self::mark_failed`], [`Self::mark_failed_for_recovery`],
//! [`Self::mark_absent`], [`Self::install_rebuilding`],
//! [`Self::promote_rebuilding_to_healthy`], [`Self::cancel_rebuilding`]);
//! arbitrary raw `set_health` writes are intentionally absent.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::array::DiskHealth;
use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use crate::disk::metrics::{DiskMetrics, IoOpKind};
use crate::disk_ref::DiskRef;

/// Update a `Cell<DiskMetrics>` in place without `RefCell`.
#[inline]
pub(crate) fn update_metrics(metrics: &Cell<DiskMetrics>, f: impl FnOnce(&mut DiskMetrics)) {
    let mut m = metrics.get();
    f(&mut m);
    metrics.set(m);
}

/// Execute one metered, self-failing physical device I/O operation shared by
/// [`ManagedDisk`] and [`super::ParityDiskManager`].
///
/// Clones the currently installed `Rc<D>` before `.await` (never holding a
/// `RefCell` borrow across `.await`), guards `metrics.inflight`, accounts the
/// operation counters, classifies errors, and invokes `on_fatal` on fatal
/// errors unless the slot was concurrently replaced by a newer spare handle.
pub(crate) async fn run_metered_dev_io<D: BlockDev>(
    metrics: &Cell<DiskMetrics>,
    op: IoOpKind,
    offset: u64,
    bytes: u64,
    get_dev: impl Fn() -> Option<Rc<D>>,
    on_fatal: impl FnOnce(&DevError),
    io: impl AsyncFnOnce(&D) -> DevResult<()>,
) -> DevResult<()> {
    let Some(dev) = get_dev() else {
        return Err(DevError::Dead);
    };
    let _inflight = InflightGuard::enter(metrics);
    update_metrics(metrics, |m| match op {
        IoOpKind::Read => m.record_dev_read(bytes),
        IoOpKind::Write => m.record_dev_write(bytes),
        IoOpKind::Flush => m.record_dev_flush(),
        IoOpKind::IntentRead | IoOpKind::IntentWrite | IoOpKind::IntentFlush => {
            unreachable!("intent IO errors are recorded by IntentMeteredDev")
        }
    });
    let res = io(&dev).await;
    if let Err(ref e) = res {
        let replaced = get_dev().is_some_and(|cur| !Rc::ptr_eq(&cur, &dev));
        if !replaced {
            let mut fatal = false;
            update_metrics(metrics, |m| {
                fatal = m.record_io_error(op, offset, e).is_fatal();
            });
            if fatal {
                on_fatal(e);
            }
        }
    }
    res
}

/// RAII guard that increments `DiskMetrics::inflight` on entry and decrements
/// it on drop so future cancellation or early error return can never leak depth.
pub(crate) struct InflightGuard<'a>(&'a Cell<DiskMetrics>);

impl<'a> InflightGuard<'a> {
    pub(crate) fn enter(metrics: &'a Cell<DiskMetrics>) -> Self {
        let mut m = metrics.get();
        m.inflight = m.inflight.saturating_add(1);
        metrics.set(m);
        Self(metrics)
    }
}

impl Drop for InflightGuard<'_> {
    fn drop(&mut self) {
        let mut m = self.0.get();
        m.inflight = m.inflight.saturating_sub(1);
        self.0.set(m);
    }
}

pub struct ManagedDisk<D: BlockDev> {
    /// This disk's identity (role + role-local index), used for failure
    /// logging and metric attribution.
    id: DiskRef,
    /// `Rc`-wrapped device inside a `RefCell` so `install_rebuilding` can swap
    /// in a spare without ever conflicting with in-flight IO: every async IO
    /// method clones the `Rc` and drops the `RefCell` borrow BEFORE `.await`.
    /// `None` once the disk fails (outside recovery-retained data) or becomes
    /// absent so its backing fd/handle drops immediately.
    dev: RefCell<Option<Rc<D>>>,
    len: Cell<u64>,
    io_align: Cell<u32>,
    health: Cell<DiskHealth>,
    metrics: Cell<DiskMetrics>,
    /// Monotonic counter incremented on every write that may have placed bytes
    /// in the backing device's volatile cache (reset on `install_rebuilding`).
    write_epoch: Cell<u64>,
    /// Highest `write_epoch` snapshot confirmed durable by a successful `flush()`.
    flushed_epoch: Cell<u64>,
}

impl<D: BlockDev> ManagedDisk<D> {
    pub fn new(id: DiskRef, dev: D) -> Self {
        let len = dev.len_bytes();
        let io_align = dev.io_align();
        Self {
            id,
            dev: RefCell::new(Some(Rc::new(dev))),
            len: Cell::new(len),
            io_align: Cell::new(io_align),
            health: Cell::new(DiskHealth::Healthy),
            metrics: Cell::new(DiskMetrics::default()),
            write_epoch: Cell::new(0),
            flushed_epoch: Cell::new(0),
        }
    }

    /// Construct a failed disk slot with no underlying device handle.
    /// Starts in [`DiskHealth::Failed`] with `metrics.failed == 1`.
    pub(crate) fn new_failed(id: DiskRef, len: u64, io_align: u32) -> Self {
        Self {
            id,
            dev: RefCell::new(None),
            len: Cell::new(len),
            io_align: Cell::new(io_align),
            health: Cell::new(DiskHealth::Failed),
            metrics: Cell::new(DiskMetrics {
                failed: 1,
                ..DiskMetrics::default()
            }),
            write_epoch: Cell::new(0),
            flushed_epoch: Cell::new(0),
        }
    }

    /// Construct a present-but-`Failed` data disk whose handle is retained
    /// solely so `recover()` can read its frozen bytes before dropping the
    /// handle on recovery completion.
    pub(crate) fn new_failed_for_recovery(id: DiskRef, dev: D) -> Self {
        let len = dev.len_bytes();
        let io_align = dev.io_align();
        Self {
            id,
            dev: RefCell::new(Some(Rc::new(dev))),
            len: Cell::new(len),
            io_align: Cell::new(io_align),
            health: Cell::new(DiskHealth::Failed),
            metrics: Cell::new(DiskMetrics {
                failed: 1,
                ..DiskMetrics::default()
            }),
            write_epoch: Cell::new(0),
            flushed_epoch: Cell::new(0),
        }
    }

    /// Construct an absent disk placeholder with no underlying device handle.
    /// Starts in [`DiskHealth::Absent`] with `metrics.failed == 1` so recovery
    /// reconstructs it instead of reading placeholder bytes, and subsequent
    /// `Absent -> Failed` transitions do not double-count `failed`.
    pub(crate) fn new_absent(id: DiskRef, len: u64, io_align: u32) -> Self {
        Self {
            id,
            dev: RefCell::new(None),
            len: Cell::new(len),
            io_align: Cell::new(io_align),
            health: Cell::new(DiskHealth::Absent),
            metrics: Cell::new(DiskMetrics {
                failed: 1,
                ..DiskMetrics::default()
            }),
            write_epoch: Cell::new(0),
            flushed_epoch: Cell::new(0),
        }
    }

    pub fn id(&self) -> DiskRef {
        self.id
    }

    /// The disk's length in bytes (a device size, not a collection length).
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> u64 {
        self.len.get()
    }

    pub fn health(&self) -> DiskHealth {
        self.health.get()
    }

    pub fn healthy(&self) -> bool {
        self.health.get() == DiskHealth::Healthy
    }

    /// The device is absent (a degraded start where the disk vanished): its
    /// slot holds no backing device so recovery reconstructs this disk instead
    /// of reading it. See [`DiskHealth::Absent`].
    pub fn is_absent(&self) -> bool {
        self.health.get() == DiskHealth::Absent
    }

    /// Failed/absent disks take no writes; Healthy and Rebuilding ones do.
    pub fn writable(&self) -> bool {
        matches!(
            self.health.get(),
            DiskHealth::Healthy | DiskHealth::Rebuilding
        )
    }

    /// True if at least one write accepted by this disk has not yet been
    /// confirmed durable by a subsequent `flush()`.
    pub(crate) fn has_unflushed_writes(&self) -> bool {
        self.write_epoch.get() > self.flushed_epoch.get()
    }

    pub fn io_align(&self) -> u32 {
        self.io_align.get()
    }

    /// Release the underlying device handle (`Rc<D>`). Any in-flight async IO
    /// already holds its own cloned `Rc<D>` and completes cleanly.
    pub(crate) fn drop_dev(&self) {
        let evicted = self.dev.borrow_mut().take();
        drop(evicted);
    }

    /// True if a device handle is currently installed in this slot.
    #[cfg(test)]
    pub(crate) fn has_dev(&self) -> bool {
        self.dev.borrow().is_some()
    }

    pub fn metrics(&self) -> DiskMetrics {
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

    /// Mark this disk Failed after a fatal device error. Idempotent: only
    /// the first live -> Failed edge (from Healthy OR Rebuilding — a spare
    /// can die mid-rebuild) bumps the `failed` counter, so a caller marking
    /// after an IO method already self-marked — or transitioning from
    /// [`DiskHealth::Absent`] (already counted) — never double-counts.
    /// Immediately releases the stored device handle.
    pub(crate) fn mark_failed(&self, err: &DevError) {
        let prev = self.health.get();
        if prev != DiskHealth::Failed {
            log::error!("disk {:?} failed: {err}", self.id);
            self.health.set(DiskHealth::Failed);
            if prev != DiskHealth::Absent {
                self.bump(|m| m.failed += 1);
            }
        }
        self.drop_dev();
    }

    /// Transition health to `DiskHealth::Failed` (logging and bumping `failed`
    /// once on a live -> `Failed` edge, never double-counting from `Absent`)
    /// WITHOUT dropping `self.dev`. Strictly for boot-time present-but-`Failed`
    /// data disks whose frozen bytes `recover()` reads before calling
    /// `release_failed_devices()`.
    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn mark_failed_for_recovery(&self) {
        let prev = self.health.get();
        if prev != DiskHealth::Failed {
            log::error!("disk {:?} failed (retained handle for recovery)", self.id);
            self.health.set(DiskHealth::Failed);
            if prev != DiskHealth::Absent {
                self.bump(|m| m.failed += 1);
            }
        }
    }

    /// Administratively fail this disk (no underlying device error).
    pub fn fail(&self) {
        self.mark_failed(&DevError::Dead);
    }

    /// Mark this disk ABSENT: its device is gone so recovery reconstructs it
    /// instead of reading it (see [`DiskHealth::Absent`]). Counts as a failure
    /// for status/stats on the first edge from a live state, like
    /// [`Self::mark_failed`].
    pub fn mark_absent(&self) {
        if self.health.get() != DiskHealth::Absent {
            if self.health.get() != DiskHealth::Failed {
                self.bump(|m| m.failed += 1);
            }
            log::warn!(
                "disk {:?} is absent; reconstructing from survivors",
                self.id
            );
            self.health.set(DiskHealth::Absent);
        }
        self.drop_dev();
    }

    /// Atomically install a replacement spare device and enter
    /// [`DiskHealth::Rebuilding`]. Keeps this data member's fixed logical vdev
    /// length while updating `io_align` to the replacement device's alignment.
    pub(crate) fn install_rebuilding(&self, new: D) {
        self.io_align.set(new.io_align());
        self.write_epoch.set(0);
        self.flushed_epoch.set(0);
        let evicted = self.dev.borrow_mut().replace(Rc::new(new));
        self.health.set(DiskHealth::Rebuilding);
        drop(evicted);
    }

    /// Promote a `Rebuilding` disk to [`DiskHealth::Healthy`] once its rebuild
    /// has flushed durably. Returns `true` iff the disk was `Rebuilding`.
    pub(crate) fn promote_rebuilding_to_healthy(&self) -> bool {
        if self.health.get() == DiskHealth::Rebuilding {
            self.health.set(DiskHealth::Healthy);
            true
        } else {
            false
        }
    }

    /// Cancel an active rebuild: transition `Rebuilding -> Failed` without
    /// inflating `metrics.failed` and immediately release the spare handle.
    pub(crate) fn cancel_rebuilding(&self) {
        if self.health.get() == DiskHealth::Rebuilding {
            self.health.set(DiskHealth::Failed);
        }
        self.drop_dev();
    }

    pub async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        let len = buf.len() as u64;
        run_metered_dev_io(
            &self.metrics,
            IoOpKind::Read,
            off,
            len,
            || self.dev.borrow().clone(),
            |e| self.mark_failed(e),
            async |dev| dev.read_at(off, buf).await,
        )
        .await
    }

    pub async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let res = run_metered_dev_io(
            &self.metrics,
            IoOpKind::Write,
            off,
            buf.len() as u64,
            || self.dev.borrow().clone(),
            |e| self.mark_failed(e),
            async |dev| dev.write_at(off, buf).await,
        )
        .await;
        if match &res {
            Ok(()) => true,
            Err(e) => !e.is_fatal(),
        } {
            self.write_epoch.set(self.write_epoch.get().wrapping_add(1));
        }
        res
    }

    pub async fn flush(&self) -> DevResult<()> {
        let snap = self.write_epoch.get();
        let res = run_metered_dev_io(
            &self.metrics,
            IoOpKind::Flush,
            0,
            0,
            || self.dev.borrow().clone(),
            |e| self.mark_failed(e),
            async |dev| dev.flush().await,
        )
        .await;
        if res.is_ok() && snap > self.flushed_epoch.get() {
            self.flushed_epoch.set(snap);
        }
        res
    }

    /// Zero-extended read: bytes past `len` read as zeros.
    pub(crate) async fn read_zero_extended(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        let want = buf.len();
        let avail = self.len.get().saturating_sub(off).min(want as u64) as usize;
        if avail == want {
            return self.read_at(off, buf).await;
        }
        if avail > 0 {
            buf.set_len(avail);
            let res = self.read_at(off, buf).await;
            buf.set_len(want);
            res?;
        }
        buf.as_mut_slice()[avail..].fill(0);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::metrics::{CoreDiskError, DevErrorClass};
    use crate::test_support::{MemDev, block_on};

    #[test]
    fn invalid_range_classifies_non_fatal_non_transient_and_keeps_disk_healthy() {
        let dev = MemDev::with_align(8192, 4096);
        let disk = ManagedDisk::new(DiskRef::Data(0), dev);

        // Out-of-bounds read triggers `DevError::InvalidRange`.
        let mut buf = AlignedBuf::new(4096);
        let err = block_on(disk.read_at(16384, &mut buf)).unwrap_err();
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
}
