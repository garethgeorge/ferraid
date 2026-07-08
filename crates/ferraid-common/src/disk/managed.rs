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

use crate::array::DiskHealth;
use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use crate::disk::metrics::DiskMetrics;
use crate::disk_ref::DiskRef;

pub struct ManagedDisk<D: BlockDev> {
    /// This disk's identity (role + role-local index), used for failure
    /// logging and metric attribution.
    id: DiskRef,
    /// RefCell so `replace_dev` can swap in a spare; only ever borrowed mutably
    /// when the disk is Failed (no IO can be touching it).
    dev: RefCell<D>,
    len: u64,
    health: Cell<DiskHealth>,
    metrics: Cell<DiskMetrics>,
}

// Holding the dev `Ref` across the await is deliberate and sound: everything
// runs on one cooperative thread, shared borrows may overlap freely, and the
// only `borrow_mut` (`replace_dev`) is gated on the disk being Failed — a state
// in which no IO path touches the device.
#[allow(clippy::await_holding_refcell_ref)]
impl<D: BlockDev> ManagedDisk<D> {
    pub fn new(id: DiskRef, dev: D) -> Self {
        let len = dev.len_bytes();
        Self {
            id,
            dev: RefCell::new(dev),
            len,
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
        self.len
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

    /// Apply the failure policy to an IO result: any error bumps this disk's
    /// error counter (`is_write` picks which — flush counts as a write); a
    /// fatal error ([`DevError::is_fatal`]) additionally marks this disk
    /// Failed before it propagates.
    fn fail_on_fatal(&self, res: DevResult<()>, is_write: bool) -> DevResult<()> {
        if let Err(e) = &res {
            self.bump(|m| {
                if is_write {
                    m.write_errors += 1;
                } else {
                    m.read_errors += 1;
                }
            });
            if e.is_fatal() {
                self.mark_failed(e);
            }
        }
        res
    }

    pub async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        let res = self.dev.borrow().read_at(off, buf).await;
        self.fail_on_fatal(res, false)
    }

    pub async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        let res = self.dev.borrow().write_at(off, buf).await;
        self.fail_on_fatal(res, true)
    }

    pub async fn flush(&self) -> DevResult<()> {
        let res = self.dev.borrow().flush().await;
        self.fail_on_fatal(res, true)
    }

    /// Zero-extended read: bytes past `len` read as zeros.
    pub async fn read_zero_extended(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        let want = buf.len();
        let avail = self.len.saturating_sub(off).min(want as u64) as usize;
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

    /// Swap in a fresh device. The caller guarantees the disk is Failed (so no
    /// IO holds a borrow); it is responsible for the subsequent `set_health`.
    pub fn replace_dev(&self, new: D) {
        *self.dev.borrow_mut() = new;
    }
}
