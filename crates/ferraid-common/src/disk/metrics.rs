//! Per-disk activity counters, owned by each [`super::ManagedDisk`] and summed
//! on demand by `ArrayCore::stats()`. Every counter is attributed to the disk
//! that produced it; an array-level total is a sum across disks, never a
//! separately-maintained global.

/// Cumulative per-disk activity counters.
///
/// `Copy` so a [`super::ManagedDisk`] can hold it behind a `Cell` — no
/// `RefCell`, hence no borrow-across-await concern on the IO path.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DiskMetrics {
    /// Guest read requests served from this data disk (0 for parity disks).
    pub reads: u64,
    /// Guest write requests accepted for this data disk (0 for parity disks).
    pub writes: u64,
    /// Guest reads on this data disk served by reconstruction while it was
    /// unhealthy (0 for parity disks).
    pub degraded_reads: u64,
    /// Times this disk's contents were reconstructed at a granule position
    /// (degraded reads + rebuild), attributed to the missing disk.
    pub reconstructed_granules: u64,
    /// This disk's Healthy->Failed transitions over its life (typically 0 or 1
    /// until it is replaced and rebuilt, after which it can fail again).
    pub failed: u64,
}
