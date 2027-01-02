//! The array core: multi-device write orchestration.
//!
//! One `ArrayCore` owns N data devices (each exposed 1:1 as a virtual
//! device), P parity devices, the parity code, the write-intent log, and the
//! stripe-range lock table. All methods take `&self` and are driven
//! cooperatively on a single thread (the coordinator in production, the
//! deterministic executor in simulation); interior mutability is `RefCell`
//! and no borrow is held across an await.
//!
//! ## Submodule layout
//! - `flush_proof` — unforgeable `DirtyRegionsProof` / `ParityFlushedProof` / `AllWritableFlushedProof` tokens
//! - `read_heal` — guest reads, sector self-healing, and degraded reads
//! - `write` — healthy RMW writes, degraded reconstruct-writes, and parity rollback
//! - `settle` — `flush`, `flush_all`, clean-shutdown/recovery settlement, and `clear_idle`
//! - `reconstruct` — codeword encoding/verification and minimal-parity survivor reconstruction
//! - `clear`, `data_rebuild`, `parity_sync`, `recover`, `scrub`, `verify`, `sweep` — background sweeps
//! - `dirty_tracker`, [`status`] — write-generation/dwell tracking and shared status types
//!
//! ## Trust model (UNRAID-style)
//!
//! Data disks are always ground truth. There are no per-block content
//! hashes: silent corruption is *detectable* (parity inconsistency, found by
//! scrub) but not *attributable* — scrub trusts the data disks and rewrites
//! parity to match them. Reconstruction (degraded reads, rebuild) is repair
//! of *known* erasures (failed members) and is exact whenever the survivors
//! are intact; it cannot detect a silently-corrupt survivor. What the design
//! still guarantees absolutely: the write hole is closed (intent log), and
//! an unclean shutdown recovers by recomputing only the dirty regions —
//! never a full-disk scan.
//!
//! ## Write path (RMW)
//! For a write to vdev `i` at `[off, off+len)`:
//! 1. lock the covered `io_align`-unit range (stripe lock — serializes against
//!    writes to the same parity offsets on *any* vdev)
//! 2. durably mark the covered regions dirty in the intent log
//! 3. read old data and old parity over the exact write range
//! 4. `delta = old ⊕ new`; per-parity delta via linear RS; patch buffers
//! 5. write new data and new parity (exact range)
//! 6. return (ack) — durability is `flush`'s job
//!
//! ## Zero-extension convention
//! Parity is defined over `io_align`-aligned content up to `parity_cover =
//! align_up(max data len, io_align)`. A data disk shorter than `parity_cover`
//! contributes implicit zeros up to `parity_cover`; parity devices must cover
//! `parity_cover`, and background sweeps stream in [`SWEEP_CHUNK_BYTES`]
//! (256 KiB) chunks clamped to `parity_cover` at the tail. Recovery,
//! reconstruction, rebuild, and scrub all apply this same convention.
//!
//! ## Initial sync
//! Freshly-created arrays have never-synced parity, and nothing else in the
//! format records that. The formatter therefore marks EVERY region dirty at
//! create time; the first `recover()` performs the initial parity sync using
//! the ordinary dirty-region machinery. Never skip this: without it, a
//! degraded read of never-written space would "reconstruct" garbage.

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::rc::Rc;

use crate::bitset::Bitset;
use crate::blockdev::{BlockDev, DevError, DevResult, MaybeFilled, PooledBuf, ScratchPool};
pub use crate::disk::parity::{IntentLocation, MarkDirtyOutcome};
use crate::disk::shard::{ShardMeta, ShardSlot};
use crate::disk::{DataDiskManager, DiskMetrics, ParityDiskManager, WritableParity};
use crate::disk_ref::DiskRef;
use crate::intent::{IntentError, IntentLog};
use crate::layout::{ArrayLayout, RegionRange, SWEEP_CHUNK_BYTES, align_up};
use crate::meta::{MAX_IO_ALIGN, MIN_IO_ALIGN};
use crate::parity::{DataSlot, MAX_PARITY, ParityCode, ParityError, ParityKind};
use crate::sync::join::{JoinOptArray, join_opt_array};
use crate::sync::range_lock::{LockUnit, RangeLockTable};

// Core I/O paths and background sweeps live in focused child submodules;
// child modules can reach `ArrayCore`'s private fields directly.
mod clear;
mod data_rebuild;
mod dirty_tracker;
mod flush_proof;
mod parity_sync;
mod read_heal;
mod reconstruct;
mod recover;
mod scrub;
mod settle;
pub mod status;
mod sweep;
mod verify;
mod write;

#[cfg(test)]
mod tests;

pub use clear::{ClearDiskSnapshot, ClearPhase, ClearReport, ClearTargetInit};
pub use data_rebuild::DataRebuildReport;
pub use parity_sync::ParitySyncReport;
pub use recover::RecoveryReport;
pub use scrub::{SCRUB_REPAIR_SAMPLE_CAP, ScrubReport};
pub use status::{BoundedSample, DiskHealth, OpKind, OpUnit, Progress};
pub use verify::{VERIFY_MISMATCH_SAMPLE_CAP, VerifyReport};

use clear::{ClearBufs, ClearState};
use data_rebuild::DataRebuildState;
use dirty_tracker::{IdleClearGate, RegionDirtyTracker};
use parity_sync::ParitySyncState;
use reconstruct::{ParityMask, ReconstructOutcome, SurvivorDataPolicy};
use recover::RecoverState;
use sweep::{ConsistencyBufs, MemberCodewordBufs, SweepSlot};

/// Strongly typed index into [`ArrayCore::data`] (distinct from raw `usize`
/// and `GF(2^8)` [`DataSlot`] wire coordinates).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::array) struct VdevIdx(pub(in crate::array) usize);

impl VdevIdx {
    #[inline]
    pub(in crate::array) const fn as_usize(self) -> usize {
        self.0
    }
}

/// Wrapper around `Vec<DataDiskManager<D>>` permitting indexing ONLY by
/// typed [`VdevIdx`] (no `Index<usize>`, no `Deref`).
#[repr(transparent)]
pub(in crate::array) struct DataMembers<D: BlockDev>(Vec<DataDiskManager<D>>);

impl<D: BlockDev> DataMembers<D> {
    pub(in crate::array) fn new(members: Vec<DataDiskManager<D>>) -> Self {
        Self(members)
    }

    #[inline]
    pub(in crate::array) fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub(in crate::array) fn iter(&self) -> std::slice::Iter<'_, DataDiskManager<D>> {
        self.0.iter()
    }

    #[inline]
    pub(in crate::array) fn enumerated(
        &self,
    ) -> impl Iterator<Item = (VdevIdx, &DataDiskManager<D>)> {
        self.0.iter().enumerate().map(|(i, d)| (VdevIdx(i), d))
    }

    #[inline]
    pub(in crate::array) fn chunks(
        &self,
        chunk_size: usize,
    ) -> std::slice::Chunks<'_, DataDiskManager<D>> {
        self.0.chunks(chunk_size)
    }

    #[inline]
    pub(in crate::array) fn get(&self, idx: VdevIdx) -> Option<&DataDiskManager<D>> {
        self.0.get(idx.0)
    }
}

impl<D: BlockDev> std::ops::Index<VdevIdx> for DataMembers<D> {
    type Output = DataDiskManager<D>;

    #[inline]
    fn index(&self, idx: VdevIdx) -> &Self::Output {
        &self.0[idx.0]
    }
}

/// Stack-bounded concurrent per-disk I/O wave width for data-disk batches.
///
/// Arrays up to `DATA_IO_BATCH` data disks execute all data-disk I/O in a
/// single concurrent wave; larger arrays (`<= MAX_DATA_DISKS`) run sequential
/// waves of `DATA_IO_BATCH` concurrent I/Os with zero heap allocations and a
/// bounded async state-machine size.
pub(super) const DATA_IO_BATCH: usize = 16;

/// Build a drain-all [`JoinOptArray`] over `0..count` parity slots (`count <=
/// MAX_PARITY`). Non-`async` so it adds zero state-machine overhead and drops
/// directly into [`crate::sync::join::join2`].
pub(super) fn join_parity_opt<Fut: Future>(
    count: usize,
    mut make_fut: impl FnMut(usize) -> Option<Fut>,
) -> JoinOptArray<Fut, MAX_PARITY> {
    debug_assert!(count <= MAX_PARITY);
    let mut futs = [const { None }; MAX_PARITY];
    for (j, dst) in futs.iter_mut().enumerate().take(count) {
        *dst = make_fut(j);
    }
    join_opt_array(futs)
}

/// Build a drain-all [`JoinOptArray`] by mutably visiting each item in `items`
/// (`items.len() <= MAX_PARITY`) so each future can hold a disjoint `&mut T`
/// borrow (e.g. per-parity read buffers). Non-`async` for zero state-machine
/// overhead and direct composition inside [`crate::sync::join::join2`].
pub(super) fn join_parity_mut<'a, T, Fut: Future>(
    items: &'a mut [T],
    mut make_fut: impl FnMut(usize, &'a mut T) -> Option<Fut>,
) -> JoinOptArray<Fut, MAX_PARITY> {
    debug_assert!(items.len() <= MAX_PARITY);
    let mut futs = [const { None }; MAX_PARITY];
    for (j, (dst, item)) in futs.iter_mut().zip(items.iter_mut()).enumerate() {
        *dst = make_fut(j, item);
    }
    join_opt_array(futs)
}

#[derive(Debug)]
pub enum ArrayError {
    /// Offset/length out of bounds or misaligned for the virtual device.
    InvalidRequest,
    /// Virtual device index out of range.
    NoSuchDevice,
    /// A backing device failed.
    Dev(DevError),
    /// The write-intent log failed.
    Intent(IntentError),
    /// The parity engine rejected the operation (a bug if reachable).
    Parity(ParityError),
    /// Geometry mismatch between layout, devices, and intent log.
    Geometry(&'static str),
    /// An in-flight background sweep step was superseded by cancellation
    /// (or a cancelled-and-restarted sweep generation).
    Cancelled,
}

impl std::fmt::Display for ArrayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArrayError::InvalidRequest => write!(f, "invalid offset/length"),
            ArrayError::NoSuchDevice => write!(f, "no such virtual device"),
            ArrayError::Dev(e) => write!(f, "device error: {e}"),
            ArrayError::Intent(e) => write!(f, "intent log error: {e}"),
            ArrayError::Parity(e) => write!(f, "parity error: {e}"),
            ArrayError::Geometry(msg) => write!(f, "geometry mismatch: {msg}"),
            ArrayError::Cancelled => write!(f, "operation cancelled"),
        }
    }
}

impl std::error::Error for ArrayError {}

impl From<DevError> for ArrayError {
    fn from(e: DevError) -> Self {
        ArrayError::Dev(e)
    }
}
impl From<ParityError> for ArrayError {
    fn from(e: ParityError) -> Self {
        ArrayError::Parity(e)
    }
}
impl From<IntentError> for ArrayError {
    fn from(e: IntentError) -> Self {
        ArrayError::Intent(e)
    }
}

/// Array-level activity totals (sums of every active disk's [`DiskMetrics`]
/// plus physical counters archived from retired disks replaced via
/// [`ArrayCore::replace_data_disk_at_cursor`] or
/// [`ArrayCore::replace_parity_disk_at_cursor`]).
/// Serde value type: this exact struct is what status carries over the wire.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArrayStats {
    // Guest-level totals across all data vdevs
    pub guest_reads: u64,
    pub guest_writes: u64,
    pub guest_read_bytes: u64,
    pub guest_write_bytes: u64,
    pub degraded_reads: u64,
    pub reconstructed_bytes: u64,

    // Physical device-level totals across all members (data + parity)
    pub dev_reads: u64,
    pub dev_writes: u64,
    pub dev_read_bytes: u64,
    pub dev_write_bytes: u64,
    pub dev_flushes: u64,

    // Write-intent log totals across all parity members
    pub intent_reads: u64,
    pub intent_writes: u64,
    pub intent_bytes: u64,
    #[serde(default)]
    pub intent_read_bytes: u64,
    #[serde(default)]
    pub intent_write_bytes: u64,
    pub intent_flushes: u64,

    // Live depth, failures, and error totals across all members
    pub inflight: u32,
    pub disks_failed: u64,
    /// Read IO errors across all disks (fatal and transient).
    pub read_errors: u64,
    /// Write/flush IO errors across all disks (fatal and transient).
    pub write_errors: u64,
    /// Transient (retryable) IO errors across all disks and intent logs.
    pub transient_errors: u64,
    /// Write-intent log IO errors across all parity disks.
    pub intent_errors: u64,
}

impl ArrayStats {
    /// Accumulate one member's [`DiskMetrics`] into these array-wide totals.
    pub fn add_disk(&mut self, m: &DiskMetrics) {
        self.guest_reads = self.guest_reads.saturating_add(m.guest_reads);
        self.guest_writes = self.guest_writes.saturating_add(m.guest_writes);
        self.guest_read_bytes = self.guest_read_bytes.saturating_add(m.guest_read_bytes);
        self.guest_write_bytes = self.guest_write_bytes.saturating_add(m.guest_write_bytes);
        self.degraded_reads = self.degraded_reads.saturating_add(m.degraded_reads);
        self.reconstructed_bytes = self
            .reconstructed_bytes
            .saturating_add(m.reconstructed_bytes);
        self.dev_reads = self.dev_reads.saturating_add(m.dev_reads);
        self.dev_writes = self.dev_writes.saturating_add(m.dev_writes);
        self.dev_read_bytes = self.dev_read_bytes.saturating_add(m.dev_read_bytes);
        self.dev_write_bytes = self.dev_write_bytes.saturating_add(m.dev_write_bytes);
        self.dev_flushes = self.dev_flushes.saturating_add(m.dev_flushes);
        self.intent_reads = self.intent_reads.saturating_add(m.intent_reads);
        self.intent_writes = self.intent_writes.saturating_add(m.intent_writes);
        self.intent_bytes = self.intent_bytes.saturating_add(m.intent_bytes);
        self.intent_read_bytes = self.intent_read_bytes.saturating_add(m.intent_read_bytes);
        self.intent_write_bytes = self.intent_write_bytes.saturating_add(m.intent_write_bytes);
        self.intent_flushes = self.intent_flushes.saturating_add(m.intent_flushes);
        self.inflight = self.inflight.saturating_add(m.inflight);
        self.disks_failed = self.disks_failed.saturating_add(m.failed);
        self.read_errors = self.read_errors.saturating_add(m.read_errors);
        self.write_errors = self.write_errors.saturating_add(m.write_errors);
        self.transient_errors = self.transient_errors.saturating_add(m.transient_errors);
        self.intent_errors = self.intent_errors.saturating_add(m.intent_errors);
    }
}

/// Initial per-member configuration for a data slot passed to [`ArrayCore::new`].
#[derive(Debug)]
pub enum DataMemberInit<D> {
    /// Present, healthy data disk at validated `GF(2^8)` `slot`.
    Healthy { slot: DataSlot, dev: D },
    /// Present, newly added data disk (`MemberState::Clearing`) being zeroed
    /// online (starts in [`DiskHealth::Clearing`] with `metrics.failed == 0`).
    Clearing { slot: DataSlot, dev: D },
    /// Absent or failed clearing data disk (starts in
    /// [`DiskHealth::ClearingFailed`] with zero backing handle; contributes
    /// implicit `0` to parity without consuming a parity tolerance slot).
    ClearingFailed {
        slot: DataSlot,
        len_bytes: u64,
        io_align: u32,
    },
    /// Permanently failed data disk with no open device handle (starts in
    /// [`DiskHealth::Failed`] with `metrics.failed == 1`; parity is
    /// authoritative).
    Failed {
        slot: DataSlot,
        len_bytes: u64,
        io_align: u32,
    },
    /// Vanished/absent data disk at degraded boot (starts in
    /// [`DiskHealth::Absent`] with `metrics.failed == 1`, no backing handle;
    /// recovery reconstructs its shards from survivors).
    Absent {
        slot: DataSlot,
        len_bytes: u64,
        io_align: u32,
    },
}

impl<D: BlockDev> DataMemberInit<D> {
    /// Configured `GF(2^8)` data slot.
    pub fn slot(&self) -> DataSlot {
        match self {
            Self::Healthy { slot, .. }
            | Self::Clearing { slot, .. }
            | Self::ClearingFailed { slot, .. }
            | Self::Failed { slot, .. }
            | Self::Absent { slot, .. } => *slot,
        }
    }

    /// Logical byte length of this data member.
    pub fn len_bytes(&self) -> u64 {
        match self {
            Self::Healthy { dev, .. } | Self::Clearing { dev, .. } => dev.len_bytes(),
            Self::ClearingFailed { len_bytes, .. }
            | Self::Failed { len_bytes, .. }
            | Self::Absent { len_bytes, .. } => *len_bytes,
        }
    }

    /// Member logical I/O alignment in bytes.
    pub fn io_align(&self) -> u32 {
        match self {
            Self::Healthy { dev, .. } | Self::Clearing { dev, .. } => dev.io_align(),
            Self::ClearingFailed { io_align, .. }
            | Self::Failed { io_align, .. }
            | Self::Absent { io_align, .. } => *io_align,
        }
    }
}

/// Initial per-member configuration for a parity slot passed to [`ArrayCore::new`].
///
/// Invalid boot combinations — such as an absent parity disk supplying an
/// intent log, or a failed parity disk taking a device handle only to drop it
/// — are unrepresentable at compile time.
// Cold-path boot descriptor (at most `MAX_PARITY == 3` items, consumed once by `ArrayCore::new`).
#[allow(clippy::large_enum_variant)]
pub enum ParityMemberInit<D: BlockDev> {
    /// Present, healthy parity disk paired with its opened write-intent log.
    Healthy {
        kind: ParityKind,
        dev: D,
        intent: IntentLog<D>,
    },
    /// Newly added parity disk (`MemberState::Syncing`) being populated online
    /// from ground-truth data (starts in [`DiskHealth::Syncing`] with
    /// `metrics.failed == 0` and `install_gen == 0`; accepts live parity writes
    /// and intent marks, but is never read for reconstruction until promoted).
    Syncing {
        kind: ParityKind,
        dev: D,
        intent: IntentLog<D>,
    },
    /// Already-failed parity disk (starts in [`DiskHealth::Failed`] with
    /// `metrics.failed == 1`, zero backing device or intent log handle).
    Failed {
        kind: ParityKind,
        len_bytes: u64,
        io_align: u32,
    },
    /// Vanished/absent parity disk at degraded boot (starts in
    /// [`DiskHealth::Absent`] with `metrics.failed == 1`, zero backing device
    /// or intent log handle).
    Absent {
        kind: ParityKind,
        len_bytes: u64,
        io_align: u32,
    },
}

impl<D: BlockDev> ParityMemberInit<D> {
    /// Configured parity syndrome kind (`P`, `Q`, or `R`).
    pub fn kind(&self) -> ParityKind {
        match self {
            Self::Healthy { kind, .. }
            | Self::Syncing { kind, .. }
            | Self::Failed { kind, .. }
            | Self::Absent { kind, .. } => *kind,
        }
    }

    /// Logical byte length of this parity member.
    pub fn len_bytes(&self) -> u64 {
        match self {
            Self::Healthy { dev, .. } | Self::Syncing { dev, .. } => dev.len_bytes(),
            Self::Failed { len_bytes, .. } | Self::Absent { len_bytes, .. } => *len_bytes,
        }
    }

    /// Member logical I/O alignment in bytes.
    pub fn io_align(&self) -> u32 {
        match self {
            Self::Healthy { dev, .. } | Self::Syncing { dev, .. } => dev.io_align(),
            Self::Failed { io_align, .. } | Self::Absent { io_align, .. } => *io_align,
        }
    }
}

/// Typed borrowed handle to one member disk (data or parity) inside
/// [`ArrayCore`], routing every health transition and I/O operation through
/// the role-specific manager so parity handle cleanup can never be bypassed.
pub(super) enum MemberRef<'a, D: BlockDev> {
    Data(&'a DataDiskManager<D>),
    Parity(&'a ParityDiskManager<D>),
}

impl<D: BlockDev> Clone for MemberRef<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: BlockDev> Copy for MemberRef<'_, D> {}

macro_rules! dispatch_member {
    ($self:expr, $m:ident => $body:expr) => {
        match $self {
            Self::Data($m) => $body,
            Self::Parity($m) => $body,
        }
    };
}

impl<D: BlockDev> MemberRef<'_, D> {
    pub(super) fn id(self) -> DiskRef {
        dispatch_member!(self, m => m.id())
    }
    pub(super) fn health(self) -> DiskHealth {
        dispatch_member!(self, m => m.health())
    }
    pub(super) fn healthy(self) -> bool {
        dispatch_member!(self, m => m.healthy())
    }
    pub(super) fn metrics(self) -> DiskMetrics {
        dispatch_member!(self, m => m.metrics())
    }
}

pub struct ArrayCore<D: BlockDev> {
    layout: ArrayLayout,
    /// Persisted pool-level I/O alignment (`ArrayMeta::io_align`). Governs
    /// `parity_cover = align_up(max data len, io_align)` across degraded boots
    /// and hot replacements.
    io_align: u32,
    data: DataMembers<D>,
    /// Each parity disk owns its own algebraic state and write-intent log.
    parity: Vec<ParityDiskManager<D>>,
    /// IO-aligned parity coverage: `align_up(max data len, io_align)`.
    parity_cover: u64,
    code: ParityCode,
    locks: RangeLockTable,
    /// In-flight single-disk data rebuild state plus retained `N + P` buffers.
    data_rebuild: SweepSlot<DataRebuildState, MemberCodewordBufs>,
    /// In-flight parity sync state (replacement or newly added) plus retained
    /// `N + P` buffers (mutually exclusive with `data_rebuild`).
    parity_sync: SweepSlot<ParitySyncState, MemberCodewordBufs>,
    /// In-flight online parallel data-disk clearing state plus single shared
    /// zero buffer (`SWEEP_CHUNK_BYTES`).
    clear: SweepSlot<ClearState, ClearBufs>,
    /// In-flight scrub state: report plus retained `N + 2P` sweep buffers.
    scrub: SweepSlot<ScrubReport, ConsistencyBufs>,
    /// In-flight read-only verify state: report plus retained `N + P` sweep buffers.
    verify: SweepSlot<VerifyReport, ConsistencyBufs>,
    recovery: SweepSlot<RecoverState, MemberCodewordBufs>,
    /// Caller-injected logical time (the daemon feeds a monotonic clock, the
    /// sim feeds test-chosen ticks). Consumed by the dwell logic.
    now_ticks: Cell<u64>,
    /// True when the array is mounted `--read-only`: disables sector
    /// self-healing rewrites on fatal read errors so read-only mounts never
    /// issue writes to backing devices.
    read_only: Cell<bool>,
    /// Per-region write-generation, dwell-timestamp, and unsettled-parity
    /// tracker (see [`RegionDirtyTracker`]). Evicts per-region map entries on
    /// clear/settle while preserving unsettled pins until recovery clears them.
    dirty: RefCell<RegionDirtyTracker>,
    /// Per-region gate decoupling `clear_idle` from `RangeLockTable` (see
    /// [`IdleClearGate`]).
    idle_clear_gate: IdleClearGate,
    /// Archived physical-device counters (`dev_*`, `intent_*`, `*_errors`,
    /// `disks_failed`) from physical disks evicted via
    /// [`Self::replace_data_disk_at_cursor`] or
    /// [`Self::replace_parity_disk_at_cursor`], keeping [`Self::stats`]
    /// strictly monotonic while replacement spares start with clean physical
    /// counters.
    retired_stats: Cell<ArrayStats>,
    /// Monotonic generation incremented on every member `DiskHealth` change
    /// (`Healthy`/`Failed`/`Absent`/`Rebuilding`), shared with every member
    /// disk manager so O(1) transition checks never alias equal counts.
    health_gen: Rc<Cell<u64>>,
    /// Monotonic generation incremented whenever any parity member's
    /// `intent_degraded` flag flips (`false -> true` or cleared on replace).
    intent_degraded_gen: Rc<Cell<u64>>,
    /// Per-op scratch buffers (RMW old data/parity/deltas, reconstruction
    /// shards), recycled instead of freshly allocated on every request. The
    /// whole core is single-threaded cooperative async, so a plain RefCell
    /// free-list suffices — ops check out RAII [`crate::blockdev::PooledBuf`]
    /// handles (borrow released immediately, never held across an await) that
    /// return buffers automatically on drop, including early error returns and
    /// cancelled futures. Every consumer fully overwrites reused contents (see
    /// [`ScratchPool`]).
    scratch: RefCell<ScratchPool>,
}

impl<D: BlockDev> ArrayCore<D> {
    /// Construct an [`ArrayCore`] from validated [`DataMemberInit`] and
    /// [`ParityMemberInit`] descriptors and the pool's persisted `io_align`
    /// (`ArrayMeta::io_align`).
    ///
    /// `parity_cover` is derived strictly as `align_up(max_data_len, io_align)`,
    /// making it invariant across degraded boots where higher-alignment disks
    /// (e.g. 4Kn) are temporarily absent.
    pub fn new(
        layout: ArrayLayout,
        io_align: u32,
        data_members: Vec<DataMemberInit<D>>,
        parity_members: Vec<ParityMemberInit<D>>,
    ) -> Result<Rc<Self>, ArrayError> {
        if data_members.len() != layout.num_data() as usize {
            return Err(ArrayError::Geometry("data device count != layout"));
        }
        if parity_members.len() != layout.num_parity() as usize {
            return Err(ArrayError::Geometry("parity device count != layout"));
        }
        if !io_align.is_power_of_two()
            || !(MIN_IO_ALIGN..=MAX_IO_ALIGN).contains(&io_align)
            || (io_align as u64) > layout.region_size()
        {
            return Err(ArrayError::Geometry("unsupported array io_align"));
        }
        for (m_len, m_align, has_live_dev) in data_members
            .iter()
            .map(|m| {
                (
                    m.len_bytes(),
                    m.io_align(),
                    matches!(
                        m,
                        DataMemberInit::Healthy { .. } | DataMemberInit::Clearing { .. }
                    ),
                )
            })
            .chain(parity_members.iter().map(|m| {
                (
                    m.len_bytes(),
                    m.io_align(),
                    matches!(
                        m,
                        ParityMemberInit::Healthy { .. } | ParityMemberInit::Syncing { .. }
                    ),
                )
            }))
        {
            if !m_align.is_power_of_two() || m_align < MIN_IO_ALIGN || m_align > io_align {
                return Err(ArrayError::Geometry(
                    "member io_align invalid or exceeds array io_align",
                ));
            }
            let req_len_align = if has_live_dev {
                u64::from(m_align)
            } else {
                u64::from(MIN_IO_ALIGN)
            };
            if m_len == 0 || !m_len.is_multiple_of(req_len_align) {
                return Err(ArrayError::Geometry(
                    "member length is zero or not aligned to member io_align",
                ));
            }
        }

        let max_data_len = data_members
            .iter()
            .map(DataMemberInit::len_bytes)
            .max()
            .unwrap_or(0);
        let parity_cover = align_up(max_data_len, io_align as u64);
        if parity_members.iter().any(|p| p.len_bytes() < parity_cover) {
            return Err(ArrayError::Geometry(
                "parity device smaller than aligned max data length",
            ));
        }

        let data_slots: Vec<DataSlot> = data_members.iter().map(DataMemberInit::slot).collect();
        let parity_kinds: Vec<ParityKind> =
            parity_members.iter().map(ParityMemberInit::kind).collect();
        let code =
            ParityCode::with_slots(&data_slots, &parity_kinds).map_err(ArrayError::Parity)?;

        let min_regions = parity_cover.div_ceil(layout.region_size());
        for p in &parity_members {
            if let ParityMemberInit::Healthy { intent, .. }
            | ParityMemberInit::Syncing { intent, .. } = p
            {
                if intent.params().region_size() != layout.region_size() {
                    return Err(ArrayError::Geometry("intent log region size != layout"));
                }
                if intent.params().region_count() < min_regions {
                    return Err(ArrayError::Geometry("intent log covers too few regions"));
                }
            }
        }

        let health_gen = Rc::new(Cell::new(0u64));
        let intent_degraded_gen = Rc::new(Cell::new(0u64));

        let data: Vec<DataDiskManager<D>> = data_members
            .into_iter()
            .enumerate()
            .map(|(i, init)| {
                let id = DiskRef::Data(i as u32);
                let mgr = match init {
                    DataMemberInit::Healthy { slot, dev } => {
                        DataDiskManager::with_slot(id, slot, dev)
                    }
                    DataMemberInit::Clearing { slot, dev } => {
                        DataDiskManager::new_clearing(id, slot, dev)
                    }
                    DataMemberInit::ClearingFailed {
                        slot,
                        len_bytes,
                        io_align,
                    } => DataDiskManager::new_clearing_failed(id, slot, len_bytes, io_align),
                    DataMemberInit::Failed {
                        slot,
                        len_bytes,
                        io_align,
                    } => DataDiskManager::new_failed(id, slot, len_bytes, io_align),
                    DataMemberInit::Absent {
                        slot,
                        len_bytes,
                        io_align,
                    } => DataDiskManager::new_absent(id, slot, len_bytes, io_align),
                };
                mgr.with_health_gen(Rc::clone(&health_gen))
            })
            .collect();

        let parity: Vec<ParityDiskManager<D>> = parity_members
            .into_iter()
            .enumerate()
            .map(|(j, init)| {
                let id = DiskRef::Parity(j as u32);
                let mgr = match init {
                    ParityMemberInit::Healthy { kind, dev, intent } => {
                        ParityDiskManager::new_healthy(id, kind, dev, intent)
                    }
                    ParityMemberInit::Syncing { kind, dev, intent } => {
                        ParityDiskManager::new_syncing(id, kind, dev, intent)
                    }
                    ParityMemberInit::Failed {
                        kind,
                        len_bytes,
                        io_align,
                    } => ParityDiskManager::new_failed(id, kind, len_bytes, io_align),
                    ParityMemberInit::Absent {
                        kind,
                        len_bytes,
                        io_align,
                    } => ParityDiskManager::new_absent(id, kind, len_bytes, io_align),
                };
                mgr.with_transition_gens(Rc::clone(&health_gen), Rc::clone(&intent_degraded_gen))
            })
            .collect();

        let region_count = parity
            .iter()
            .map(|p| p.region_count())
            .max()
            .unwrap_or(0)
            .max(min_regions);

        let default_scratch_bytes = ((data.len() + parity.len()).max(1) * 32 * 1024 * 1024)
            .clamp(16 * 1024 * 1024, 512 * 1024 * 1024);

        Ok(Rc::new(Self {
            layout,
            io_align,
            data: DataMembers::new(data),
            parity,
            parity_cover,
            code,
            locks: RangeLockTable::new(),
            data_rebuild: SweepSlot::new(),
            parity_sync: SweepSlot::new(),
            clear: SweepSlot::new(),
            scrub: SweepSlot::new(),
            verify: SweepSlot::new(),
            recovery: SweepSlot::new(),
            now_ticks: Cell::new(0),
            read_only: Cell::new(false),
            dirty: RefCell::new(RegionDirtyTracker::new(region_count)),
            idle_clear_gate: IdleClearGate::new(),
            retired_stats: Cell::new(ArrayStats::default()),
            health_gen,
            intent_degraded_gen,
            // Default retained scratch budget scales with `(N + P)` (16..512 MiB);
            // the Linux daemon overrides this via `set_scratch_max_bytes` using
            // effective host/cgroup RAM.
            scratch: RefCell::new(ScratchPool::with_max_bytes(default_scratch_bytes)),
        }))
    }

    /// Update the retained byte budget of the core's [`ScratchPool`],
    /// immediately evicting from coldest buckets if current retention exceeds
    /// `max_bytes`.
    pub fn set_scratch_max_bytes(&self, max_bytes: usize) {
        self.scratch.borrow_mut().set_max_bytes(max_bytes);
    }

    /// Decay unused low-watermark buffers in the core's [`ScratchPool`].
    /// Returns bytes freed.
    pub fn trim_scratch(&self) -> usize {
        self.scratch.borrow_mut().trim_surplus()
    }

    /// Current bytes retained in the core's [`ScratchPool`].
    pub fn scratch_retained_bytes(&self) -> usize {
        self.scratch.borrow().retained_bytes()
    }

    pub fn layout(&self) -> &ArrayLayout {
        &self.layout
    }

    /// Put the core into read-only mode (disables sector self-healing rewrites
    /// on fatal read errors so `--read-only` mounts never write to members).
    pub fn set_read_only(&self, read_only: bool) {
        self.read_only.set(read_only);
    }

    /// True iff this core is in read-only mode.
    pub fn is_read_only(&self) -> bool {
        self.read_only.get()
    }

    /// Persisted pool-level I/O alignment in bytes (`ArrayMeta::io_align`).
    pub fn io_align(&self) -> u32 {
        self.io_align
    }

    /// IO-aligned byte extent covered by parity (`align_up(max data len, io_align)`).
    pub fn parity_cover(&self) -> u64 {
        self.parity_cover
    }

    /// Bounded buffer capacity for background sweeps (`rebuild`, `scrub`,
    /// `verify`, `recover`): `SWEEP_CHUNK_BYTES.min(parity_cover.max(io_align))`
    /// so small synthetic disks do not over-allocate 256 KiB per shard.
    #[inline]
    pub(super) fn sweep_buf_len(&self) -> usize {
        SWEEP_CHUNK_BYTES.min(self.parity_cover.max(u64::from(self.io_align))) as usize
    }

    pub(in crate::array) fn make_member_codeword_bufs(&self, buf_len: usize) -> MemberCodewordBufs {
        let slots = self
            .data
            .iter()
            .map(|d| ShardSlot::new_data(d.slot(), MaybeFilled::new_unfilled(buf_len)))
            .chain(
                self.parity
                    .iter()
                    .map(|p| ShardSlot::new_parity(p.kind(), MaybeFilled::new_unfilled(buf_len))),
            )
            .collect();
        MemberCodewordBufs { slots }
    }

    pub(in crate::array) fn make_consistency_bufs(
        &self,
        buf_len: usize,
        with_repair_out: bool,
    ) -> ConsistencyBufs {
        ConsistencyBufs::from_slots(
            self.data.iter().map(|d| d.slot()),
            self.parity.iter().map(|p| p.kind()),
            buf_len,
            with_repair_out,
        )
    }

    pub(in crate::array) fn take_pooled_member_slots(
        &self,
        len: usize,
    ) -> Vec<ShardSlot<PooledBuf<'_, ShardMeta>>> {
        let mut out = Vec::with_capacity(self.data.len() + self.parity.len());
        for d in self.data.iter() {
            out.push(ShardSlot::new_data(
                d.slot(),
                PooledBuf::take(&self.scratch, len),
            ));
        }
        for p in &self.parity {
            out.push(ShardSlot::new_parity(
                p.kind(),
                PooledBuf::take(&self.scratch, len),
            ));
        }
        out
    }

    /// Convert a non-empty byte range `[off, end)` into the covering exclusive
    /// `RangeLockTable` index range quantized in `lock_unit = u64::from(self.io_align)`.
    #[inline]
    pub(super) fn lock_range(&self, off: u64, end: u64) -> std::ops::Range<LockUnit> {
        debug_assert!(off < end, "empty byte range for lock_range");
        let unit = u64::from(self.io_align);
        LockUnit(off / unit)..LockUnit((end - 1) / unit + 1)
    }

    /// Compute the next chunk span for a byte-budgeted background sweep,
    /// clamped by `remaining_extent`, [`SWEEP_CHUNK_BYTES`], and
    /// `align_up(remaining_budget, io_align)`.
    #[inline]
    pub(super) fn clamp_step_span(&self, remaining_extent: u64, remaining_budget: u64) -> usize {
        let align = u64::from(self.io_align);
        let budget = align_up(remaining_budget, align);
        remaining_extent.min(SWEEP_CHUNK_BYTES).min(budget) as usize
    }

    /// Validate a byte cursor against `[0..=limit]`, requiring `io_align`
    /// alignment whenever `cursor < limit` (an unaligned `cursor == limit` is
    /// valid for ragged sub-`io_align` member tails).
    pub(super) fn validate_aligned_cursor(
        &self,
        cursor: u64,
        limit: u64,
        overflow_msg: &'static str,
        align_msg: &'static str,
    ) -> Result<(), ArrayError> {
        if cursor > limit {
            return Err(ArrayError::Geometry(overflow_msg));
        }
        if cursor < limit && !cursor.is_multiple_of(u64::from(self.io_align)) {
            return Err(ArrayError::Geometry(align_msg));
        }
        Ok(())
    }

    /// Validate a replacement spare's alignment and capacity against `min_len`.
    pub(super) fn validate_replacement_dev(
        &self,
        new_dev: &D,
        min_len: u64,
    ) -> Result<(), ArrayError> {
        let dev_align = new_dev.io_align();
        if !dev_align.is_power_of_two() || dev_align < MIN_IO_ALIGN || dev_align > self.io_align {
            return Err(ArrayError::Geometry(
                "replacement device io_align exceeds array io_align",
            ));
        }
        if !new_dev.len_bytes().is_multiple_of(u64::from(dev_align)) {
            return Err(ArrayError::Geometry(
                "replacement device length is not aligned to its io_align",
            ));
        }
        if new_dev.len_bytes() < min_len {
            return Err(ArrayError::Geometry("replacement device too small"));
        }
        Ok(())
    }

    /// Archive an evicted member's physical counters so [`Self::stats`] stays
    /// strictly monotonic across replacements.
    pub(super) fn archive_retired_metrics(&self, evicted_metrics: DiskMetrics) {
        let mut retired = self.retired_stats.get();
        retired.add_disk(&evicted_metrics);
        self.retired_stats.set(retired);
    }

    /// Clamp `span` so it does not straddle the `io_align`-rounded EOF of any
    /// missing data disk (`Failed`, `Absent`, or `Rebuilding`; skips `Clearing`
    /// and `ClearingFailed`, which contribute implicit `0` everywhere),
    /// preserving per-stripe recoverability across ragged arrays regardless of
    /// chunk size.
    pub(super) fn clamp_to_unhealthy_data_boundary(&self, off: u64, span: usize) -> usize {
        let align = u64::from(self.io_align);
        let mut clamped_end = off + span as u64;
        for d in self.data.iter() {
            if d.is_missing() {
                let d_end = align_up(d.len(), align);
                if off < d_end && d_end < clamped_end {
                    clamped_end = d_end;
                }
            }
        }
        (clamped_end - off) as usize
    }

    /// Configure the intent-log physical location for parity disk `idx`.
    pub fn set_parity_intent_location(&self, idx: usize, loc: IntentLocation) {
        self.parity[idx].set_intent_location(loc);
    }

    /// True if parity disk `idx` has latched `intent_degraded` after an
    /// external intent log IO error.
    pub fn parity_intent_degraded(&self, idx: usize) -> bool {
        self.parity.get(idx).is_some_and(|p| p.intent_degraded())
    }

    /// Exported logical I/O alignment for `vdev`: always the pool's persisted
    /// `io_align` (`ArrayMeta::io_align`), invariant across healthy boots,
    /// degraded boots, and 4Kn hot-replacements.
    pub fn vdev_io_align(&self, vdev: usize) -> Option<u32> {
        self.data.get(VdevIdx(vdev)).map(|_| self.io_align)
    }

    /// Array-level activity totals, summed on demand from `Self::retired_stats`
    /// plus every active member's own [`DiskMetrics`] — strictly monotonic
    /// across hot replacements while each replacement spare starts with fresh
    /// physical counters.
    pub fn stats(&self) -> ArrayStats {
        let mut out = self.retired_stats.get();
        for d in self.all_members() {
            out.add_disk(&d.metrics());
        }
        out
    }

    /// Per-disk activity counters, data disks then parity disks (each owned
    /// by the disk that produced them; this is the un-summed form of
    /// [`Self::stats`], for per-member status).
    pub fn disk_metrics(&self) -> Vec<(DiskRef, DiskMetrics)> {
        self.all_members().map(|d| (d.id(), d.metrics())).collect()
    }

    /// Every member (data then parity) as a typed [`MemberRef`], for health
    /// and metric aggregation without exposing raw backing handles.
    fn all_members(&self) -> impl Iterator<Item = MemberRef<'_, D>> {
        self.data
            .iter()
            .map(MemberRef::Data)
            .chain(self.parity.iter().map(MemberRef::Parity))
    }

    /// True iff every data and parity member is strictly [`DiskHealth::Healthy`].
    pub(super) fn all_healthy(&self) -> bool {
        self.all_members().all(MemberRef::healthy)
    }

    /// True iff `scrub_step` is permitted (requires every data and parity
    /// member strictly [`DiskHealth::Healthy`]).
    pub fn can_scrub(&self) -> bool {
        self.all_healthy()
    }

    /// True iff read-only `verify_step` is permitted: zero `Clearing` or
    /// `ClearingFailed` data members exist (preventing spurious mismatches
    /// across unzeroed parity tails) and at least `missing_data + 1` parity
    /// members are strictly [`DiskHealth::Healthy`].
    pub fn can_verify(&self) -> bool {
        if self.data.iter().any(|d| d.is_clearing_or_failed()) {
            return false;
        }
        let missing_data = self.missing_data_count();
        let healthy_parity = self.healthy_parity_count();
        healthy_parity > missing_data
    }

    /// Live (non-Failed) parity disks — those that take writes, intent marks,
    /// and flushes. For a parity disk "not Failed" and "accepts writes"
    /// coincide (a Syncing parity disk keeps receiving delta writes).
    fn writable_parity(&self) -> impl Iterator<Item = &ParityDiskManager<D>> {
        self.parity.iter().filter(|p| p.accepts_writes())
    }

    /// Strictly healthy parity disks with non-degraded intent logs — the ONLY
    /// parity disks eligible to clear dirty bits or record a clean shutdown
    /// (`clear_idle` and `settle_parity_logs`). A `Syncing` parity disk must
    /// keep its all-dirty log intact until sync finishes and promotes it to
    /// `Healthy`; an external-intent parity disk with `intent_degraded == true`
    /// must never clear dirty bits or claim `clean_shutdown = true`.
    fn healthy_parity(&self) -> impl Iterator<Item = &ParityDiskManager<D>> {
        self.parity
            .iter()
            .filter(|p| p.healthy() && !p.intent_degraded())
    }

    /// Regions dirty on ANY strictly-healthy parity member's log (excludes
    /// `Syncing` parity disks and `intent_degraded` logs; used by boot
    /// recovery, `boot_dirty_regions`, `--read-only` warnings, and `clear_idle`
    /// so a `Syncing` parity disk's all-dirty bitmap never blocks boot
    /// recovery or triggers useless clear passes).
    pub fn healthy_dirty_region_union(&self) -> Bitset {
        let max_rc = self
            .healthy_parity()
            .map(|p| p.region_count())
            .max()
            .unwrap_or(0);
        let mut acc = Bitset::new(max_rc);
        for p in self.healthy_parity() {
            p.union_dirty_into(&mut acc);
        }
        acc
    }

    /// Update the caller-injected logical clock (`now_ticks`) used to timestamp
    /// writes for dwell-based idle clearing (see [`Self::clear_idle`]).
    pub fn set_now_ticks(&self, now_ticks: u64) {
        self.now_ticks.set(now_ticks);
    }

    /// Stamp `write_gen`, `region_write_gen`, and `last_write` for `regions`
    /// (caller holds the stripe lock and region write gate).
    fn stamp_regions(&self, regions: RegionRange) {
        self.dirty
            .borrow_mut()
            .stamp_regions(regions, self.now_ticks.get());
    }

    /// Regions dirty on ANY writable parity member's log (the union), for
    /// status reporting and as recovery's work list. Returns a dense bitset
    /// (OR-fold of each writable log's own bitmap) rather than a per-region
    /// list: a fresh all-dirty array unions in O(bytes) and costs one small
    /// buffer, where a `Vec<u64>`/`BTreeSet<u64>` would materialize every
    /// region index. Iterate the result with `.ones()`.
    pub fn dirty_region_union(&self) -> Bitset {
        let max_rc = self
            .writable_parity()
            .map(|p| p.region_count())
            .max()
            .unwrap_or(0);
        let mut acc = Bitset::new(max_rc);
        for p in self.writable_parity() {
            p.union_dirty_into(&mut acc);
        }
        acc
    }

    /// Run `make_op` concurrently against every WRITABLE parity member (strictly
    /// drain-all, zero heap allocations), applying the one parity-IO failure
    /// policy shared by the flush and recovery paths: a Failed member is
    /// skipped; a FATAL device error fails that parity member (self-marked
    /// inside its IO methods) and degrades-and-continues; the first transient
    /// (non-fatal) error propagates in index order once all in-flight parity
    /// operations finish draining.
    pub(super) async fn join_writable_parity<'a, Fut>(
        &'a self,
        mut make_op: impl FnMut(usize, WritableParity<'a, D>) -> Fut,
    ) -> Result<(), ArrayError>
    where
        Fut: Future<Output = DevResult<()>>,
    {
        let results = join_parity_opt(self.parity.len(), |j| {
            self.parity[j].as_writable().map(|lease| make_op(j, lease))
        })
        .await;
        let mut first_err: Option<ArrayError> = None;
        for res in results.into_iter().flatten() {
            match res {
                Ok(()) => {}
                // Already marked Failed by ParityDiskManager; degrade and continue.
                Err(e) if e.is_fatal() => {}
                Err(e) => {
                    first_err.get_or_insert_with(|| e.into());
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    pub fn health(&self) -> Vec<(DiskRef, DiskHealth)> {
        self.all_members().map(|d| (d.id(), d.health())).collect()
    }

    /// Current health of data disk `vdev`, with zero heap allocations.
    pub fn data_health(&self, vdev: usize) -> Option<DiskHealth> {
        self.data.get(VdevIdx(vdev)).map(|d| d.health())
    }

    /// Current health of member `disk`, with zero heap allocations.
    pub fn disk_health(&self, disk: DiskRef) -> Option<DiskHealth> {
        match disk {
            DiskRef::Data(i) => self.data.get(VdevIdx(i as usize)).map(|d| d.health()),
            DiskRef::Parity(j) => self.parity.get(j as usize).map(|p| p.health()),
        }
    }

    /// Number of member disks currently in [`DiskHealth::Failed`], with zero
    /// heap allocations.
    pub fn failed_disk_count(&self) -> usize {
        self.all_members()
            .filter(|d| d.health() == DiskHealth::Failed)
            .count()
    }

    /// Number of parity members whose intent log has entered
    /// `intent_degraded` mode, with zero heap allocations.
    pub fn intent_degraded_count(&self) -> usize {
        self.parity.iter().filter(|p| p.intent_degraded()).count()
    }

    /// Monotonic generation incremented on every member `DiskHealth` change
    /// (`Healthy`, `Failed`, `Absent`, `Rebuilding`), O(1) and allocation-free.
    pub fn health_transition_gen(&self) -> u64 {
        self.health_gen.get()
    }

    /// Monotonic generation incremented whenever any parity member's
    /// `intent_degraded` flag changes, O(1) and allocation-free.
    pub fn intent_degraded_gen(&self) -> u64 {
        self.intent_degraded_gen.get()
    }

    /// Administratively fail a disk and immediately release its device handle
    /// (plus intent log handle for parity).
    pub fn fail_disk(&self, disk: DiskRef) {
        match disk {
            DiskRef::Data(i) => self.data[VdevIdx(i as usize)].fail(),
            DiskRef::Parity(j) => self.parity[j as usize].fail(),
        }
    }

    /// Mark a member ABSENT (a degraded start where the disk vanished):
    /// immediately drops its device handle (and intent log handle for parity)
    /// so reads, degraded writes, and recovery operate via survivors + parity.
    /// See [`DiskHealth::Absent`].
    pub fn mark_absent(&self, disk: DiskRef) {
        match disk {
            DiskRef::Data(i) => self.data[VdevIdx(i as usize)].mark_absent(),
            DiskRef::Parity(j) => self.parity[j as usize].mark_absent(),
        }
    }

    /// Count of missing data members (`Failed`, `Absent`, or `Rebuilding`;
    /// strictly excludes `Clearing` and `ClearingFailed`, which contribute
    /// implicit `0` and never consume a parity tolerance slot).
    fn missing_data_count(&self) -> usize {
        self.data.iter().filter(|d| d.is_missing()).count()
    }

    /// Count of strictly-`Healthy` parity members.
    fn healthy_parity_count(&self) -> usize {
        self.parity.iter().filter(|p| p.healthy()).count()
    }

    /// True iff strictly-healthy parity members can cover every non-healthy
    /// data member (`missing_data <= num_healthy_parity`).
    fn can_cover_missing_data(&self) -> bool {
        self.missing_data_count() <= self.healthy_parity_count()
    }

    fn check_request(&self, vdev: usize, off: u64, len: usize) -> Result<VdevIdx, ArrayError> {
        let vdev = VdevIdx(vdev);
        let disk = self.data.get(vdev).ok_or(ArrayError::NoSuchDevice)?;
        if disk.is_clearing_or_failed() {
            return Err(ArrayError::InvalidRequest);
        }
        let align = self.io_align as u64;
        if len == 0
            || !off.is_multiple_of(align)
            || !(len as u64).is_multiple_of(align)
            || off
                .checked_add(len as u64)
                .is_none_or(|end| end > disk.len())
        {
            return Err(ArrayError::InvalidRequest);
        }
        Ok(vdev)
    }
}
