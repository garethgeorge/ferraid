//! Per-disk activity counters, owned by each [`super::ManagedDisk`] and summed
//! on demand by `ArrayCore::stats()`. Every counter is attributed to the disk
//! that produced it; an array-level total is a sum across disks, never a
//! separately-maintained global.
//!
//! All types here are pure, deterministic, clock-free, and `Copy` (no heap
//! allocations, no wall-clock reads) so `ferraid-sim` exercises the exact same
//! counters as production.

use serde::{Deserialize, Serialize};

use crate::blockdev::DevError;

/// Which low-level IO operation produced a [`CoreDiskError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IoOpKind {
    Read,
    Write,
    Flush,
    IntentRead,
    IntentWrite,
    IntentFlush,
}

/// Pure, clock-free record of the most recent device or intent-log IO error
/// observed on a disk. Wall-clock age (`last_error_age_ms`) is tracked outside
/// `ferraid-common` at the OS boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreDiskError {
    pub op: IoOpKind,
    pub offset: u64,
    /// Raw OS errno when available; `None` for `DevError::Dead` / `InvalidRange`.
    pub errno: Option<i32>,
    pub transient: bool,
}

impl CoreDiskError {
    /// Classify a [`DevError`] at `(op, offset)` into a [`CoreDiskError`].
    pub fn from_dev_error(op: IoOpKind, offset: u64, err: &DevError) -> Self {
        match *err {
            DevError::Io { errno, transient } => Self {
                op,
                offset,
                errno: Some(errno),
                transient,
            },
            DevError::Dead | DevError::InvalidRange => Self {
                op,
                offset,
                errno: None,
                transient: false,
            },
        }
    }
}

/// Cumulative per-disk activity counters across guest, physical device, and
/// write-intent log layers.
///
/// `Copy` so a [`super::ManagedDisk`] can share it via `Rc<Cell<DiskMetrics>>`
/// with [`super::parity::IntentMeteredDev`] — no `RefCell`, hence no
/// borrow-across-await concern on the IO path.
/// Serde value type: appears per-member in status carried over the wire.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskMetrics {
    // Guest-level (attributed on data vdevs in `ArrayCore::{read, write}`)
    /// Guest read requests issued against this data vdev (0 for parity disks).
    pub guest_reads: u64,
    /// Guest write requests issued against this data vdev (0 for parity disks).
    pub guest_writes: u64,
    /// Total guest bytes read from this data vdev (0 for parity disks).
    pub guest_read_bytes: u64,
    /// Total guest bytes written to this data vdev (0 for parity disks).
    pub guest_write_bytes: u64,
    /// Guest reads on this data disk served by reconstruction while it was
    /// unhealthy (0 for parity disks).
    pub degraded_reads: u64,
    /// Times this disk's contents were reconstructed at a granule position
    /// (degraded reads + rebuild), attributed to the missing disk.
    pub reconstructed_granules: u64,

    // Device-level (attributed inside `ManagedDisk::{read_at, write_at, flush}`)
    /// Physical read operations issued against this disk (data and parity alike).
    pub dev_reads: u64,
    /// Physical write operations issued against this disk (data and parity alike).
    pub dev_writes: u64,
    /// Physical bytes read from this disk.
    pub dev_read_bytes: u64,
    /// Physical bytes written to this disk.
    pub dev_write_bytes: u64,
    /// Physical flush operations issued against this disk.
    pub dev_flushes: u64,

    // Intent-level (attributed via `ParityDiskManager`'s `IntentMeteredDev<M>`)
    /// Write-intent log page reads issued for this parity disk.
    pub intent_reads: u64,
    /// Write-intent log page writes issued for this parity disk.
    pub intent_writes: u64,
    /// Write-intent log bytes transferred for this parity disk.
    pub intent_bytes: u64,
    /// Write-intent log flushes issued for this parity disk.
    pub intent_flushes: u64,

    // Live depth, failures, and error counters
    /// Currently in-flight physical + intent IO operations (RAII-guarded).
    pub inflight: u32,
    /// This disk's live->Failed/Absent transitions over its life (typically 0
    /// or 1 until it is replaced and rebuilt, after which it can fail again).
    pub failed: u64,
    /// Physical read IO errors on this disk (fatal AND transient).
    pub read_errors: u64,
    /// Physical write/flush IO errors on this disk (fatal AND transient).
    pub write_errors: u64,
    /// Transient (retryable) IO errors observed across device and intent IO.
    pub transient_errors: u64,
    /// Write-intent log IO errors (fatal AND transient).
    pub intent_errors: u64,
    /// Most recent IO error observed on this disk (device or intent log).
    pub last_error: Option<CoreDiskError>,
}
