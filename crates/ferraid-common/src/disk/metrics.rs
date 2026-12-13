//! Per-disk activity counters, owned by each [`super::ManagedDisk`] and summed
//! on demand by `ArrayCore::stats()`. Every counter is attributed to the disk
//! that produced it; an array-level total is a sum across disks, never a
//! separately-maintained global.

/// Cumulative per-disk activity counters.
///
/// `Copy` so a [`super::ManagedDisk`] can hold it behind a `Cell` — no
/// `RefCell`, hence no borrow-across-await concern on the IO path.
/// Serde value type: appears per-member in status carried over the wire.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DiskMetrics {
    /// Physical read operations issued against this disk (data and parity alike).
    pub reads: u64,
    /// Physical write operations issued against this disk (data and parity alike).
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
    /// Read IO errors on this disk (fatal AND transient — an operator-facing
    /// trouble signal, distinct from the `failed` health-edge count).
    pub read_errors: u64,
    /// Write/flush IO errors on this disk (fatal and transient).
    pub write_errors: u64,
}
