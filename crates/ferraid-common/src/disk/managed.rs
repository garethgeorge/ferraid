//! One managed physical disk: its device, cached length, health state, and
//! per-disk metrics, plus the IO helpers. Shared by composition by
//! `DataDiskManager` and `ParityDiskManager` (each embeds a `ManagedDisk`).
//!
//! A disk fails *itself* on a fatal device error: every IO method
//! (`read_at`/`write_at`/`flush`, and `read_zero_extended` through them)
//! classifies its result and calls [`ManagedDisk::mark_failed`] before a
//! fatal error propagates. Call sites therefore never need a hand-rolled
//! `is_fatal() -> mark_failed` dance — they only decide *policy* (retry,
//! skip-and-degrade, or abort); the health transition and the
//! `disks_failed` count live on the disk that produced the error.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use crate::array::DiskHealth;
use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use crate::disk::metrics::DiskMetrics;
use crate::disk_ref::DiskRef;

pub struct ManagedDisk<D: BlockDev> {
    /// This disk's identity (role + role-local index), used for failure
    /// logging and metric attribution.
    id: DiskRef,
    /// `Rc`-wrapped device inside a `RefCell` so `replace_dev` can swap in a
    /// spare without ever conflicting with in-flight IO: every async IO method
    /// clones the `Rc` and drops the `RefCell` borrow BEFORE `.await`.
    dev: RefCell<Rc<D>>,
    len: Cell<u64>,
    health: Cell<DiskHealth>,
    metrics: Cell<DiskMetrics>,
}

impl<D: BlockDev> ManagedDisk<D> {
    pub fn new(id: DiskRef, dev: D) -> Self {
        let len = dev.len_bytes();
        Self {
            id,
            dev: RefCell::new(Rc::new(dev)),
            len: Cell::new(len),
            health: Cell::new(DiskHealth::Healthy),
            metrics: Cell::new(DiskMetrics::default()),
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

    pub fn set_health(&self, h: DiskHealth) {
        self.health.set(h);
    }

    pub fn healthy(&self) -> bool {
        self.health.get() == DiskHealth::Healthy
    }

    /// The device is absent (a degraded start where the disk vanished): its
    /// slot holds an inert placeholder whose bytes are not the truth, so
    /// recovery reconstructs this disk instead of reading it. Transient — the
    /// disk must be replaced or reattached. See [`DiskHealth::Absent`].
    pub fn is_absent(&self) -> bool {
        self.health.get() == DiskHealth::Absent
    }

    /// Failed/absent disks take no writes; Healthy and Rebuilding ones do. The
    /// data-vs-parity difference in what "writable" means for guest writes
    /// lives in the role managers; this is the raw "device is live" predicate.
    pub fn writable(&self) -> bool {
        matches!(
            self.health.get(),
            DiskHealth::Healthy | DiskHealth::Rebuilding
        )
    }

    pub fn io_align(&self) -> u32 {
        self.dev.borrow().io_align()
    }

    pub fn metrics(&self) -> DiskMetrics {
        self.metrics.get()
    }

    fn bump(&self, f: impl FnOnce(&mut DiskMetrics)) {
        let mut m = self.metrics.get();
        f(&mut m);
        self.metrics.set(m);
    }
    pub fn note_read(&self) {
        self.bump(|m| m.reads += 1);
    }
    pub fn note_write(&self) {
        self.bump(|m| m.writes += 1);
    }
    pub fn note_degraded_read(&self) {
        self.bump(|m| m.degraded_reads += 1);
    }
    pub fn note_reconstructed(&self) {
        self.bump(|m| m.reconstructed_granules += 1);
    }

    /// Mark this disk Failed after a fatal device error. Idempotent: only
    /// the first not-Failed -> Failed edge (from Healthy OR Rebuilding — a
    /// spare can die mid-rebuild) logs and bumps the `failed` counter, so a
    /// caller marking after an IO method already self-marked never
    /// double-counts.
    pub fn mark_failed(&self, err: &DevError) {
        if self.health.get() != DiskHealth::Failed {
            log::error!("disk {:?} failed: {err}", self.id);
            self.health.set(DiskHealth::Failed);
            self.bump(|m| m.failed += 1);
        }
    }

    /// Administratively fail this disk (no underlying device error).
    pub fn fail(&self) {
        self.mark_failed(&DevError::Dead);
    }

    /// Mark this disk ABSENT: its device is gone and its placeholder bytes are
    /// not the truth, so recovery reconstructs it instead of reading it (see
    /// [`DiskHealth::Absent`]). Counts as a failure for status/stats on the
    /// first edge from a live state, like [`Self::mark_failed`].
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
    }

    /// Record a device IO error (bumping this disk's read/write error counter
    /// and, if fatal, marking the disk `Failed`). Shared by `ManagedDisk`'s
    /// own IO methods and by `ParityDiskManager`'s tail intent-log IO so all
    /// IO to a physical disk shares one failure/metric boundary.
    pub fn record_io_error(&self, err: &DevError, is_write: bool) {
        self.bump(|m| {
            if is_write {
                m.write_errors += 1;
            } else {
                m.read_errors += 1;
            }
        });
        if err.is_fatal() {
            self.mark_failed(err);
        }
    }

    /// Apply the failure policy to an IO result: any error bumps this disk's
    /// error counter (`is_write` picks which — flush counts as a write); a
    /// fatal error ([`DevError::is_fatal`]) additionally marks this disk
    /// Failed before it propagates.
    fn fail_on_fatal(&self, res: DevResult<()>, is_write: bool) -> DevResult<()> {
        if let Err(e) = &res {
            self.record_io_error(e, is_write);
        }
        res
    }

    pub async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        let dev = self.dev.borrow().clone();
        self.note_read();
        let res = dev.read_at(off, buf).await;
        self.fail_on_fatal(res, false)
    }

    pub async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let dev = self.dev.borrow().clone();
        self.note_write();
        let res = dev.write_at(off, buf).await;
        self.fail_on_fatal(res, true)
    }

    pub async fn flush(&self) -> DevResult<()> {
        let dev = self.dev.borrow().clone();
        let res = dev.flush().await;
        self.fail_on_fatal(res, true)
    }

    /// Zero-extended read: bytes past `len` read as zeros.
    pub async fn read_zero_extended(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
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

    /// Swap in a fresh device. Infallible because no IO method holds a
    /// `RefCell` borrow across `.await` (in-flight ops hold their own `Rc`
    /// clone of the old device). For parity members, updates the cached length
    /// to the replacement's length; data members keep their fixed logical vdev
    /// length. The caller is responsible for the subsequent `set_health`.
    pub fn replace_dev(&self, new: D) {
        if matches!(self.id, DiskRef::Parity(_)) {
            self.len.set(new.len_bytes());
        }
        *self.dev.borrow_mut() = Rc::new(new);
    }
}
