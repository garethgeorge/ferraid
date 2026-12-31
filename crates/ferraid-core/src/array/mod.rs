//! The array core: multi-device write orchestration.
//!
//! One `ArrayCore` owns N data devices (each exposed 1:1 as a virtual
//! device), P parity devices, the parity code, the write-intent log, and the
//! stripe-range lock table. All methods take `&self` and are driven
//! cooperatively on a single thread (the coordinator in production, the
//! deterministic executor in simulation); interior mutability is `RefCell`
//! and no borrow is held across an await.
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

use std::cell::RefCell;
use std::future::Future;
use std::ops::Range;
use std::rc::Rc;

use crate::bitset::Bitset;
use crate::blockdev::{AlignedBuf, BlockDev, DevError, PooledBuf, ScratchPool};
use crate::disk_ref::DiskRef;
use crate::intent::{IntentError, IntentLog, REGIONS_PER_PAGE};
use crate::layout::{ArrayLayout, SWEEP_CHUNK_BYTES, align_up};
use crate::meta::{MAX_IO_ALIGN, MIN_IO_ALIGN};
use crate::parity::{
    DataShard, DataSlot, MAX_DATA_DISKS, MAX_PARITY, ParityCode, ParityError, ParityKind,
    ParityShard, ParityShardMut, Shard, ShardId, ShardMut,
};
use crate::sync::join::{JoinOptArray, join_opt_array, join2, opt_future};
use crate::sync::range_lock::RangeLockTable;

/// Stack-bounded concurrent per-disk I/O wave width for data-disk batches.
///
/// Arrays up to `DATA_IO_BATCH` data disks execute all data-disk I/O in a
/// single concurrent wave; larger arrays (`<= MAX_DATA_DISKS`) run sequential
/// waves of `DATA_IO_BATCH` concurrent I/Os with zero heap allocations and a
/// bounded async state-machine size.
pub(super) const DATA_IO_BATCH: usize = 16;

/// Build a drain-all [`JoinOptArray`] over `0..count` parity slots (`count <=
/// MAX_PARITY`). Non-`async` so it adds zero state-machine overhead and drops
/// directly into [`join2`].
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
/// overhead and direct composition inside [`join2`].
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

/// Policy for handling a fatal read error (or loss of `Healthy` status between
/// classification and wave submission) on a data disk believed `Healthy` at the
/// start of [`ArrayCore::try_reconstruct_span_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SurvivorDataPolicy {
    /// Degrade the failed survivor and fall back to unread healthy parity
    /// (used by degraded reads, degraded writes, self-healing, rebuild, and
    /// parity sync).
    FallbackToParity,
    /// Drain the active wave and concurrent parity branch, then abort with the
    /// fatal data error (used by crash recovery: data disks believed healthy
    /// are ground truth and cannot be silently bypassed via parity).
    AbortOnFatalData,
}

/// Non-error outcome of [`ArrayCore::try_reconstruct_span_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReconstructOutcome {
    /// All requested shards are populated in `member_bufs` (value = number of
    /// reconstructed missing shards, `0` when all data shards were already
    /// present or single-missing overwrite skipped RS inversion).
    Ready(usize),
    /// Fewer healthy parities remain than needed to cover the missing data
    /// shards (distinct from a fatal healthy-data read abort).
    InsufficientParity,
}

/// Bitmask of non-healthy parity slots (`1 << j`) that
/// [`ArrayCore::try_reconstruct_span_into`] should also reconstruct alongside
/// all missing data shards (`ParityMask::NONE` reconstructs missing data
/// shards only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ParityMask(pub u8);

impl ParityMask {
    pub(super) const NONE: Self = Self(0);
}

/// Per-parity read state tracked across fallback rounds in
/// [`ArrayCore::try_reconstruct_span_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParityReadState {
    /// Healthy parity not yet read (available as fallback).
    Unread,
    /// Healthy parity read into `member_bufs[n + j]`.
    Present,
    /// Non-healthy parity (`Failed`/`Absent`/`Syncing`) or failed fatally
    /// during this reconstruction.
    Unavailable,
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

/// Internal monomorphized buffer slot adapter allowing
/// `try_reconstruct_span_into` to write directly into either
/// `&mut [AlignedBuf]` (rebuild / recovery) or `&mut [PooledBuf<'_>]`
/// (degraded reads / degraded writes).
pub(super) trait BufSlot {
    fn as_buf(&self) -> &AlignedBuf;
    fn as_buf_mut(&mut self) -> &mut AlignedBuf;
}

impl BufSlot for AlignedBuf {
    #[inline]
    fn as_buf(&self) -> &AlignedBuf {
        self
    }

    #[inline]
    fn as_buf_mut(&mut self) -> &mut AlignedBuf {
        self
    }
}

impl BufSlot for PooledBuf<'_> {
    #[inline]
    fn as_buf(&self) -> &AlignedBuf {
        self
    }

    #[inline]
    fn as_buf_mut(&mut self) -> &mut AlignedBuf {
        self
    }
}

/// Per-member health.
///
/// Role-specific online population states:
/// - `Rebuilding` *(data-only)*: a replacement DATA vdev being refilled from
///   survivors via `data_rebuild`; serves reads by reconstruction from parity
///   and accepts guest writes via reconstruct-write whenever healthy parity
///   covers all non-healthy data disks (parity is written first, spare second;
///   never read directly for RMW).
/// - `Syncing` *(parity-only)*: a replacement or newly added PARITY disk being
///   populated via `parity_sync`; keeps receiving live RMW delta writes and
///   intent marks, keeps its all-dirty intent log, and is never read for
///   reconstruction until promoted to `Healthy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiskHealth {
    Healthy,
    Failed,
    /// The disk's physical device is GONE (a degraded start where the disk
    /// vanished). Its bytes are NOT available — it holds zero backing handle —
    /// so reads, degraded writes, and recovery operate via survivors + parity.
    /// This is a transient degraded state: the member stays `Absent` until the
    /// disk is `replace`d with a new device, or returned and `reattach`ed.
    Absent,
    /// Replacement data disk being refilled online via `data_rebuild`
    /// (**data only**).
    Rebuilding,
    /// Replacement or newly added parity disk being populated online via
    /// `parity_sync` (**parity only**); accepts live parity writes and intent
    /// marks, never read for reconstruction until promoted to `Healthy`.
    Syncing,
    /// Newly added data disk being zeroed online; contributes implicit `0` to
    /// parity and is withheld from guest ublk exposure until promoted to
    /// `Healthy`.
    Clearing,
    /// Failed or absent clearing data disk (zero backing handle held). Keeps
    /// `MemberState::Clearing` in config so it never consumes a parity
    /// tolerance slot; contributes implicit `0` until removed offline.
    ClearingFailed,
}

impl DiskHealth {
    /// Human-readable lowercase name.
    pub fn name(&self) -> &'static str {
        match self {
            DiskHealth::Healthy => "healthy",
            DiskHealth::Failed => "failed",
            DiskHealth::Absent => "absent",
            DiskHealth::Rebuilding => "rebuilding",
            DiskHealth::Syncing => "syncing",
            DiskHealth::Clearing => "clearing",
            DiskHealth::ClearingFailed => "clearing_failed",
        }
    }
}

use crate::blockdev::DevResult;
use crate::disk::data::HealthyData;
pub use crate::disk::parity::{ExternalIntentErrorPolicy, IntentLocation, MarkDirtyOutcome};
use crate::disk::{DataDiskManager, DiskMetrics, HealthyParity, ParityDiskManager, WritableParity};
use std::cell::Cell;

/// RAII guard stamping `regions` on every exit path from a write (dropped
/// strictly BEFORE the stripe lock and `IdleClearGate` write guard).
struct WriteStampGuard<'a, D: BlockDev> {
    core: &'a ArrayCore<D>,
    regions: Range<u64>,
}

impl<D: BlockDev> Drop for WriteStampGuard<'_, D> {
    fn drop(&mut self) {
        self.core.stamp_regions(self.regions.clone());
    }
}

// The background sweeps live in their own submodules; each owns its state +
// progress/report types and its `impl ArrayCore` step method (child modules
// can reach ArrayCore's private fields/methods, so no accessors).
mod clear;
mod data_rebuild;
mod dirty_tracker;
mod parity_sync;
mod recover;
mod scrub;
pub mod status;
mod sweep;
mod verify;

pub use clear::{ClearDiskSnapshot, ClearPhase, ClearReport, ClearTargetInit};
pub use data_rebuild::DataRebuildReport;
pub use parity_sync::ParitySyncReport;
pub use recover::RecoveryReport;
pub use scrub::{SCRUB_REPAIR_SAMPLE_CAP, ScrubReport};
pub use status::{BoundedSample, OpKind, OpUnit, Progress};
pub use verify::{VERIFY_MISMATCH_SAMPLE_CAP, VerifyReport};

use clear::{ClearBufs, ClearState};
use data_rebuild::DataRebuildState;
use dirty_tracker::{IdleClearGate, RegionDirtyTracker};
use parity_sync::ParitySyncState;
use recover::RecoverState;
use sweep::{ConsistencyBufs, MemberCodewordBufs, SweepSlot};

/// Unforgeable zero-sized flush proof tokens.
///
/// Keeping the token types and the ONLY methods that mint them inside a private
/// submodule ensures neither sibling submodules (`recover`, `rebuild`, `scrub`,
/// `verify`) nor other methods in `array/mod.rs` can forge a proof without
/// actually awaiting the covering device flushes.
mod flush_proof {
    use super::{ArrayCore, ArrayError, DATA_IO_BATCH};
    use crate::blockdev::BlockDev;
    use crate::sync::join::{join_opt_array, join2};

    /// Zero-sized proof that every writable parity disk has completed `flush()`
    /// (with the degrade-and-continue parity error policy).
    #[must_use]
    pub(super) struct ParityFlushedProof(());

    /// Zero-sized proof that every writable data disk and every writable parity
    /// disk has completed `flush()`.
    #[must_use]
    pub(super) struct AllWritableFlushedProof(());

    impl<D: BlockDev> ArrayCore<D> {
        /// Flush every writable parity disk concurrently (degrade-and-continue
        /// on fatal parity errors) and mint a [`ParityFlushedProof`].
        ///
        /// Used by crash recovery, which never writes data disks (data disks'
        /// durable bytes are ground truth).
        pub(super) async fn flush_writable_parity(&self) -> Result<ParityFlushedProof, ArrayError> {
            self.join_writable_parity(|_, p| p.flush()).await?;
            Ok(ParityFlushedProof(()))
        }

        /// Flush every writable data disk and every writable parity disk
        /// concurrently (whole devices — no ranged barrier exists) and mint an
        /// [`AllWritableFlushedProof`]. This is the FIRST half of the
        /// settlement ordering invariant: dirty intent bits may only be cleared
        /// once the data and parity they cover are durable, so a torn clear can
        /// only ever re-run recovery (the safe direction). Preserves data-first
        /// error checking and parity degrade-and-continue semantics so one
        /// dying parity disk on `P>=2` never blocks settling survivors.
        pub(super) async fn flush_all_writable(
            &self,
        ) -> Result<AllWritableFlushedProof, ArrayError> {
            let data_flushes = async {
                for chunk in self.data.chunks(DATA_IO_BATCH) {
                    let mut futs = [const { None }; DATA_IO_BATCH];
                    for (k, d) in chunk.iter().enumerate() {
                        if d.writable() {
                            futs[k] = Some(d.flush_writable());
                        }
                    }
                    let results = join_opt_array(futs).await;
                    for res in results.into_iter().flatten() {
                        res?;
                    }
                }
                Ok::<(), ArrayError>(())
            };
            let (data_res, parity_res) =
                join2(data_flushes, self.join_writable_parity(|_, p| p.flush())).await;
            data_res?;
            parity_res?;
            Ok(AllWritableFlushedProof(()))
        }

        /// CANARY ONLY: skips the pre-clear whole-device flush in `clear_idle`
        /// so the fuzz harness proves it catches a `clear_idle` write hole.
        /// Never ships enabled.
        #[cfg(feature = "canary-clear-idle-no-flush")]
        pub(super) fn canary_skip_all_writable_flush(&self) -> AllWritableFlushedProof {
            AllWritableFlushedProof(())
        }
    }
}

use flush_proof::{AllWritableFlushedProof, ParityFlushedProof};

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
    data: Vec<DataDiskManager<D>>,
    /// Each parity disk owns its own algebraic state and write-intent log.
    parity: Vec<ParityDiskManager<D>>,
    /// IO-aligned parity coverage: `align_up(max data len, io_align)`.
    parity_cover: u64,
    code: RefCell<ParityCode>,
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
    /// free-list suffices — ops check out RAII [`PooledBuf`] handles (borrow
    /// released immediately, never held across an await) that return buffers
    /// automatically on drop, including early error returns and cancelled
    /// futures. Every consumer fully overwrites reused contents (see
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
        let parity_cover = crate::layout::align_up(max_data_len, io_align as u64);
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

        let scratch_cap = ((data.len() + parity.len()) * 4).max(64);

        Ok(Rc::new(Self {
            layout,
            io_align,
            data,
            parity,
            parity_cover,
            code: RefCell::new(code),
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
            // Scale retained scratch buffers with `(N + P)` (min 64) so
            // concurrent RMW writes and wide degraded reads/writes avoid
            // `alloc_zeroed`/`dealloc` churn; beyond that, `get()` falls back
            // to plain allocation.
            scratch: RefCell::new(ScratchPool::new(scratch_cap)),
        }))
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

    /// Convert a non-empty byte range `[off, end)` into the covering exclusive
    /// `RangeLockTable` index range quantized in `lock_unit = u64::from(self.io_align)`.
    #[inline]
    pub(super) fn lock_range(&self, off: u64, end: u64) -> Range<u64> {
        debug_assert!(off < end, "empty byte range for lock_range");
        let unit = u64::from(self.io_align);
        (off / unit)..((end - 1) / unit + 1)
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
        for d in &self.data {
            if d.is_missing() {
                let d_end = align_up(d.len(), align);
                if off < d_end && d_end < clamped_end {
                    clamped_end = d_end;
                }
            }
        }
        (clamped_end - off) as usize
    }

    /// Configure the intent-log physical location and external error policy
    /// for parity disk `idx`.
    pub fn set_parity_intent_location(
        &self,
        idx: usize,
        loc: IntentLocation,
        policy: ExternalIntentErrorPolicy,
    ) {
        self.parity[idx].set_intent_location(loc, policy);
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
        self.data.get(vdev).map(|_| self.io_align)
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
    /// coincide (a Rebuilding parity disk keeps receiving delta writes).
    fn writable_parity(&self) -> impl Iterator<Item = &ParityDiskManager<D>> {
        self.parity.iter().filter(|p| p.accepts_writes())
    }

    /// Strictly healthy parity disks with non-degraded intent logs — the ONLY
    /// parity disks eligible to clear dirty bits or record a clean shutdown
    /// (`clear_idle` and `settle_parity_logs`). A `Rebuilding` parity disk must
    /// keep its all-dirty log intact until rebuild finishes and promotes it to
    /// `Healthy`; an external-intent parity disk with `intent_degraded == true` must
    /// never clear dirty bits or claim `clean_shutdown = true`.
    fn healthy_parity(&self) -> impl Iterator<Item = &ParityDiskManager<D>> {
        self.parity
            .iter()
            .filter(|p| p.healthy() && !p.intent_degraded())
    }

    /// Regions dirty on ANY strictly-healthy parity member's log (excludes
    /// `Rebuilding` parity disks and `intent_degraded` logs; used by boot
    /// recovery, `boot_dirty_regions`, `--read-only` warnings, and `clear_idle`
    /// so a `Rebuilding`/`Syncing` parity disk's all-dirty bitmap never blocks
    /// boot recovery or triggers useless clear passes).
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
    fn stamp_regions(&self, regions: Range<u64>) {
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

    /// Durably mark `regions` dirty on every WRITABLE parity member's own
    /// log, returning only when each mark is durable on its own disk. Fatal
    /// `OnDisk` errors or concurrent parity replacement return
    /// [`MarkDirtyOutcome::ParityFailedOrReplaced`], while `External`
    /// `DegradeIntent` errors return [`MarkDirtyOutcome::ExternalDegraded`];
    /// only transient errors and `External` `FailClosed` errors propagate.
    /// Zero writable parity members ⇒ nothing to protect, no IO.
    async fn mark_regions_dirty(&self, regions: Range<u64>) -> Result<(), ArrayError> {
        for p in self.writable_parity() {
            match p.mark_dirty(regions.clone()).await? {
                MarkDirtyOutcome::Marked
                | MarkDirtyOutcome::ParityFailedOrReplaced
                | MarkDirtyOutcome::ExternalDegraded => {}
            }
        }
        Ok(())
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
        self.data.get(vdev).map(|d| d.health())
    }

    /// Current health of member `disk`, with zero heap allocations.
    pub fn disk_health(&self, disk: DiskRef) -> Option<DiskHealth> {
        match disk {
            DiskRef::Data(i) => self.data.get(i as usize).map(|d| d.health()),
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
            DiskRef::Data(i) => self.data[i as usize].fail(),
            DiskRef::Parity(j) => self.parity[j as usize].fail(),
        }
    }

    /// Mark a member ABSENT (a degraded start where the disk vanished):
    /// immediately drops its device handle (and intent log handle for parity)
    /// so reads, degraded writes, and recovery operate via survivors + parity.
    /// See [`DiskHealth::Absent`].
    pub fn mark_absent(&self, disk: DiskRef) {
        match disk {
            DiskRef::Data(i) => self.data[i as usize].mark_absent(),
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

    fn check_request(&self, vdev: usize, off: u64, len: usize) -> Result<(), ArrayError> {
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
        Ok(())
    }

    /// Read `buf.len()` bytes at `off` on vdev. Healthy reads are plain
    /// passthrough (no lock: readers never affect parity consistency, and
    /// with no hashes there is no data-landed/hash-not-yet-updated window to
    /// protect against). On a fatal read error on a healthy disk, attempts
    /// parity-backed sector self-healing (reconstruct, rewrite, flush, verify
    /// read) under the stripe lock before failing the disk. Unhealthy vdevs
    /// are served by reconstruction.
    pub async fn read(
        &self,
        vdev: usize,
        off: u64,
        buf: &mut AlignedBuf,
    ) -> Result<(), ArrayError> {
        self.check_request(vdev, off, buf.len())?;
        self.data[vdev].note_guest_read(buf.len() as u64);

        let Some(lease) = self.data[vdev].as_healthy() else {
            return self.degraded_read(vdev, off, buf).await;
        };

        match lease.read_no_fail(off, buf).await {
            Ok(()) => Ok(()),
            Err(e) if e.is_fatal() => self.heal_or_degraded_read(vdev, lease, off, buf, e).await,
            Err(e) => Err(e.into()),
        }
    }

    /// Attempt parity-backed sector self-healing after a fatal read error on a
    /// healthy data disk. Reconstructs `[off, off + len)` from surviving disks
    /// and parity under the stripe lock, rewrites `buf`, flushes, and performs
    /// a verify read. Only marks `vdev` `Failed` if reconstruction cannot cover
    /// it or if the rewrite/flush/verify-read/equality check fails — and when
    /// reconstruction succeeded, still returns the reconstructed bytes.
    async fn heal_or_degraded_read(
        &self,
        vdev: usize,
        lease: HealthyData<'_, D>,
        off: u64,
        buf: &mut AlignedBuf,
        orig_err: DevError,
    ) -> Result<(), ArrayError> {
        let end = off + buf.len() as u64;
        let _guard = self.locks.lock(self.lock_range(off, end)).await;
        if !lease.is_valid() {
            return self.degraded_read_locked(vdev, off, buf).await;
        }
        self.heal_vdev_locked(vdev, lease, off, buf, orig_err).await
    }

    async fn heal_vdev_locked(
        &self,
        vdev: usize,
        lease: HealthyData<'_, D>,
        off: u64,
        buf: &mut AlignedBuf,
        orig_err: DevError,
    ) -> Result<(), ArrayError> {
        if let Err(e) = self
            .reconstruct_vdev_range_into(vdev, off, buf, Some(vdev))
            .await
        {
            // Keep `vdev` healthy if reconstruction only hit a transient
            // survivor error so a retry can still heal; otherwise fail `vdev`
            // on its original fatal read error.
            if !matches!(&e, ArrayError::Dev(de) if !de.is_fatal()) {
                lease.mark_failed_if_valid(&orig_err);
            }
            return Err(e);
        }
        self.data[vdev].note_degraded_read();

        // In `--read-only` mode, never write to any member (backing fds may be
        // `O_RDONLY` and pre-crash parity may be dirty/unrecovered): fail the
        // disk with its original fatal read error and return the reconstructed
        // bytes with zero device writes.
        if self.read_only.get() {
            lease.mark_failed_if_valid(&orig_err);
            return Ok(());
        }

        // IdleClearGate is unnecessary here: under RangeLockTable, the bytes
        // being rewritten are identical to what parity already encodes.
        if lease.is_valid() {
            let mut verify_buf = ScratchPool::take_pooled(&self.scratch, buf.len());
            let healed = match lease.write(off, buf).await {
                Ok(()) => match lease.flush().await {
                    Ok(()) => match lease.read_no_fail(off, &mut verify_buf).await {
                        Ok(()) => verify_buf.as_slice() == buf.as_slice(),
                        Err(_) => false,
                    },
                    Err(_) => false,
                },
                Err(_) => false,
            };
            if healed {
                log::info!(
                    "self-healed bad sector on {:?} at off={off} len={}",
                    self.data[vdev].id(),
                    buf.len()
                );
            } else {
                lease.mark_failed_if_valid(&orig_err);
            }
        }
        Ok(())
    }

    /// Write `data.len()` bytes at `off` on vdev, maintaining parity.
    ///
    /// - Healthy `vdev`: RMW over `[off, off + len)` (data written strictly
    ///   first, then parity). If a fatal read or write error fails `vdev` and
    ///   healthy parity still covers all missing data disks, seamlessly fails
    ///   over to degraded reconstruct-write within the same request.
    /// - Non-healthy `vdev` (`Failed`, `Absent`, or `Rebuilding`): unified
    ///   reconstruct-write whenever `missing_data <= num_healthy_parity`
    ///   (parity written first; if `Rebuilding`, spare written only after
    ///   parity succeeds).
    ///
    /// Returns when writes have completed (accepted, not durable — see `flush`).
    pub async fn write(&self, vdev: usize, off: u64, data: &AlignedBuf) -> Result<(), ArrayError> {
        self.check_request(vdev, off, data.len())?;
        let disk = &self.data[vdev];
        let len = data.len();
        if !disk.healthy() && !self.can_cover_missing_data() {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        disk.note_guest_write(len as u64);
        let end = off + len as u64;

        let regions = self.layout.region_index(off)..self.layout.region_index(end - 1) + 1;
        // Wait until no `clear_idle` is actively clearing any covered region
        // and atomically register `in_flight_writes[r]` via RAII guard BEFORE
        // `mark_regions_dirty`. Acquired before `self.locks` so a writer
        // waiting on an intent-log clear does not hold stripe locks, and
        // dropped AFTER `WriteStampGuard` so `write_gen += 1` always precedes
        // decrementing `in_flight_writes[r]`.
        let _write_gate = self.idle_clear_gate.enter_write(regions.clone()).await;

        let _guard = self.locks.lock(self.lock_range(off, end)).await;

        // Re-check after waiting on clear gate / stripe lock: if non-healthy
        // and parity cannot cover missing data, reject before dirtying regions.
        if !disk.healthy() && !self.can_cover_missing_data() {
            return Err(ArrayError::Dev(DevError::Dead));
        }

        // Write-hole protection: the covered regions must be durably marked
        // dirty on every writable parity member's own log BEFORE any
        // data/parity write below lands (already-durable regions cost no IO).
        // CANARY: the feature deliberately opens the write hole so the fuzz
        // harness can prove it detects one. Never ships enabled.
        #[cfg(not(feature = "canary-skip-intent"))]
        self.mark_regions_dirty(regions.clone()).await?;

        // Acquire a generation-stamped `Healthy` capability lease; if `vdev`
        // is `Failed`, `Absent`, or `Rebuilding`, run unified reconstruct-write.
        let Some(data_lease) = disk.as_healthy() else {
            return self.degraded_write_locked(vdev, off, data, regions).await;
        };

        // Concurrently read old data and old parity over the exact write range
        // (strictly drain-all, zero heap allocations). Failed/non-writable
        // parity slots stay `None` and are never read, written, or rolled back.
        // Scratch buffers come from the recycle pool via RAII `PooledBuf`;
        // full reads overwrite any reused contents.
        let mut old_data = ScratchPool::take_pooled(&self.scratch, len);
        let mut active_parity: [Option<(WritableParity<'_, D>, PooledBuf<'_>)>; MAX_PARITY] =
            [const { None }; MAX_PARITY];
        for (j, p) in self.parity.iter().enumerate() {
            if let Some(p_lease) = p.as_writable() {
                let buf = ScratchPool::take_pooled(&self.scratch, len);
                active_parity[j] = Some((p_lease, buf));
            }
        }
        let (data_read_res, parity_read_res) = join2(
            data_lease.read(off, &mut old_data),
            join_parity_mut(&mut active_parity[..self.parity.len()], |_, slot| {
                slot.as_mut().map(|(p_lease, buf)| p_lease.read(off, buf))
            }),
        )
        .await;
        // Check data read first (a fatal error self-marked the data disk Failed).
        // If fatal and healthy parity still covers all missing data disks,
        // seamlessly fail over to degraded reconstruct-write in this request.
        if let Err(e) = data_read_res {
            if e.is_fatal() && self.can_cover_missing_data() {
                drop(old_data);
                drop(active_parity);
                return self.degraded_write_locked(vdev, off, data, regions).await;
            }
            return Err(e.into());
        }
        let mut parity_read_err: Option<ArrayError> = None;
        for (j, res) in parity_read_res.into_iter().enumerate() {
            match res {
                None | Some(Ok(())) => {}
                Some(Err(e)) if e.is_fatal() => {
                    // Already self-marked Failed; drop lease and recycle buffer.
                    active_parity[j] = None;
                }
                Some(Err(e)) => {
                    active_parity[j] = None;
                    parity_read_err.get_or_insert_with(|| e.into());
                }
            }
        }
        if let Some(e) = parity_read_err {
            return Err(e);
        }

        // Re-verify the data lease before computing deltas or issuing any
        // write: if it died or was replaced while reading parity, fail over to
        // degraded reconstruct-write when covered, else abort cleanly.
        if !data_lease.is_valid() {
            if self.can_cover_missing_data() {
                drop(old_data);
                drop(active_parity);
                return self.degraded_write_locked(vdev, off, data, regions).await;
            }
            return Err(ArrayError::Dev(DevError::Dead));
        }

        // delta = old ⊕ new over the written range, computed IN PLACE:
        // nothing reads old_data past this point, so it becomes the delta
        // (one allocation and one full copy saved on every write).
        crate::parity::xor_into(old_data.as_mut_slice(), data.as_slice());
        let delta = old_data;

        // Fold the per-parity deltas directly into each leased writable
        // parity's old parity buffer in place (`buf` becomes the new parity).
        // `apply_delta` uses no scratch buffers and takes the SIMD XOR fast
        // path automatically when `coeff == 1`.
        {
            let code = self.code.borrow();
            let d_slot = disk.slot();
            for (p_lease, buf) in active_parity.iter_mut().flatten() {
                code.apply_delta(d_slot, p_lease.kind(), delta.as_slice(), buf.as_mut_slice())?;
            }
        }
        // Stamp regions BEFORE issuing `data_lease.write` and again on every
        // exit path (via `_stamp_guard`, which drops BEFORE `_guard` releases
        // the stripe lock and strictly before `_write_gate`): guarantees
        // `clear_idle` never clears a region whose write overlapped or followed
        // its flush, even on transient errors or when `dwell_ticks == 0`.
        self.stamp_regions(regions.clone());
        let _stamp_guard = WriteStampGuard {
            core: self,
            regions: regions.clone(),
        };

        // Write new data STRICTLY FIRST, then concurrent new parity writes
        // (exact range). On a FATAL data write failure the disk self-marks
        // Failed before any parity is written; if healthy parity still covers
        // all missing data disks, seamlessly fail over to reconstruct-write
        // within the same request (zero -EIO to the guest). A transient data
        // error never fails over and propagates before parity is touched.
        // A FATAL parity write failure only degrades redundancy — the write
        // still succeeds.
        // CANARY: swallow the data-write error (treat a failed write as
        // acked). Only reachable when a write actually errors, so the fuzz
        // harness can only trip it via the fault-injection phase — proving
        // that coverage catches a bug the crash-only phases cannot. Never
        // ships enabled.
        #[cfg(not(feature = "canary-ignore-write-error"))]
        if let Err(e) = data_lease.write(off, data).await {
            if e.is_fatal() && self.can_cover_missing_data() {
                drop(delta);
                drop(active_parity);
                return self.degraded_write_locked(vdev, off, data, regions).await;
            }
            return Err(e.into());
        }
        #[cfg(feature = "canary-ignore-write-error")]
        let _ = data_lease.write(off, data).await;

        let parity_write_res = join_parity_opt(self.parity.len(), |j| {
            active_parity[j]
                .as_ref()
                .filter(|(p_lease, _)| p_lease.is_valid())
                .map(|(p_lease, buf)| p_lease.write(off, buf))
        })
        .await;
        let mut wrote_parity = [false; MAX_PARITY];
        let mut parity_err: Option<ArrayError> = None;
        for (j, res) in parity_write_res.into_iter().enumerate() {
            match res {
                None => {}
                Some(Ok(())) => wrote_parity[j] = true,
                Some(Err(e)) if e.is_fatal() => {}
                Some(Err(e)) => {
                    parity_err.get_or_insert_with(|| e.into());
                }
            }
        }
        if let Some(e) = parity_err {
            // Data write and EVERY parity slot `k in 0..MAX_PARITY` where
            // `wrote_parity[k]` is true landed, while at least one parity write
            // failed transiently. Because parity writes ran concurrently, a
            // higher-index parity (e.g. `k = 1`) may have succeeded even when
            // `k = 0` failed transiently — so iterate ALL `k in 0..MAX_PARITY`
            // (never `..failed_j`), roll back data + every written parity
            // concurrently (drain-all!) under the held stripe lock, and pin
            // `regions` in `parity_unsettled` so `clear_idle` preserves dirty
            // bits across crashes if rollback itself hits a fault.
            {
                let code = self.code.borrow();
                let d_slot = disk.slot();
                for (k, slot) in active_parity.iter_mut().enumerate() {
                    if wrote_parity[k]
                        && let Some((p_lease, buf)) = slot
                    {
                        let _ = code.apply_delta(
                            d_slot,
                            p_lease.kind(),
                            delta.as_slice(),
                            buf.as_mut_slice(),
                        );
                    }
                }
            }
            let mut orig_data = delta;
            crate::parity::xor_into(orig_data.as_mut_slice(), data.as_slice());

            let (data_rb_res, parity_rb_res) = join2(
                opt_future(
                    data_lease
                        .is_valid()
                        .then(|| data_lease.write(off, &orig_data)),
                ),
                join_parity_opt(self.parity.len(), |k| {
                    if !wrote_parity[k] {
                        return None;
                    }
                    active_parity[k]
                        .as_ref()
                        .filter(|(p_lease, _)| p_lease.is_valid())
                        .map(|(p_lease, buf)| p_lease.write(off, buf))
                }),
            )
            .await;
            if let Some(Err(de)) = data_rb_res {
                // Fatal errors already self-marked `disk` Failed; transient
                // rollback errors leave `disk` out of sync with parity, so fail
                // it explicitly to prevent silent degraded-read / RMW corruption.
                data_lease.mark_failed_if_valid(&de);
            }
            for (k, res) in parity_rb_res.into_iter().enumerate() {
                if let Some(Err(pe)) = res
                    && let Some((p_lease, _)) = &active_parity[k]
                {
                    p_lease.mark_failed_if_valid(&pe);
                }
            }
            self.dirty.borrow_mut().pin_unsettled_range(regions);
            return Err(e);
        }
        // `delta` and `active_parity` return to `self.scratch` automatically via `PooledBuf::drop`.

        Ok(())
    }

    /// Roll back every parity slot in `wrote_parity` to the old parity encoded
    /// from `member_bufs[..n]`, failing any parity slot whose rollback write
    /// errors (fatal or transient) so surviving parities never diverge online.
    async fn rollback_degraded_parities(
        &self,
        off: u64,
        member_bufs: &mut [PooledBuf<'_>],
        writable_leases: &[Option<WritableParity<'_, D>>; MAX_PARITY],
        wrote_parity: &[bool; MAX_PARITY],
    ) {
        let n = self.data.len();
        let (data_bufs, parity_bufs) = member_bufs.split_at_mut(n);
        if self
            .encode_parity_with_override(data_bufs, None, parity_bufs)
            .is_err()
        {
            for (k, slot) in writable_leases.iter().enumerate() {
                if wrote_parity[k]
                    && let Some(p_lease) = slot
                {
                    p_lease.mark_failed_if_valid(&DevError::Dead);
                }
            }
            return;
        }
        let parity_rb_res = join_parity_opt(self.parity.len(), |k| {
            if !wrote_parity[k] {
                return None;
            }
            writable_leases[k]
                .filter(|p_lease| p_lease.is_valid())
                .map(|p_lease| p_lease.write(off, &parity_bufs[k]))
        })
        .await;
        for (k, res) in parity_rb_res.into_iter().enumerate() {
            if let Some(Err(pe)) = res
                && let Some(p_lease) = &writable_leases[k]
            {
                p_lease.mark_failed_if_valid(&pe);
            }
        }
    }

    /// Unified reconstruct-write for a non-`Healthy` (`Failed`, `Absent`, or
    /// `Rebuilding`) target `vdev`. Caller holds `_write_gate`, stripe lock
    /// `_guard`, and has already durably marked `regions` dirty.
    ///
    /// - `missing == 1`: reads `N - 1` healthy data disks (`read_zero_extended`)
    ///   over `[off, off + len)` (zero parity reads), plugs `data` at `vdev`,
    ///   encodes parities, writes all writable parities.
    /// - `missing >= 2`: reads `N - missing` healthy data disks + `missing`
    ///   healthy parities, reconstructs the old data shards via
    ///   `reconstruct_subset`, plugs `data` at `vdev`, encodes parities,
    ///   writes all writable parities (rolling back any written parities from
    ///   the preserved old codeword on transient partial parity write error).
    /// - Parity-first ordering for `Rebuilding` `vdev`: writes parities FIRST,
    ///   and writes `data` onto the rebuilding spare only after surviving
    ///   healthy parity writes succeed (calling `mark_failed_if_valid` if the
    ///   post-parity spare write fails even transiently).
    async fn degraded_write_locked(
        &self,
        vdev: usize,
        off: u64,
        data: &AlignedBuf,
        regions: Range<u64>,
    ) -> Result<(), ArrayError> {
        if !self.can_cover_missing_data() {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        let len = data.len();
        let n = self.data.len();
        let p = self.parity.len();
        let total = n + p;

        // Capture a generation-pinned `WritableData` lease if `vdev` is
        // `Rebuilding` (returns `None` for `Failed` / `Absent`; preserved if
        // `data_rebuild_step` concurrently promotes `Rebuilding -> Healthy`).
        let spare_lease = self.data[vdev].as_writable();

        let mut member_bufs: Vec<PooledBuf<'_>> = (0..total)
            .map(|_| ScratchPool::take_pooled(&self.scratch, len))
            .collect();
        let mut reconstructed = [false; MAX_DATA_DISKS + MAX_PARITY];
        let reconstructed_count = self
            .reconstruct_span_into(
                off,
                len,
                ParityMask::NONE,
                Some(vdev),
                Some(vdev),
                &mut member_bufs,
                &mut reconstructed[..total],
            )
            .await?;

        if !self.can_cover_missing_data() {
            return Err(ArrayError::Dev(DevError::Dead));
        }

        {
            let (data_bufs, parity_bufs) = member_bufs.split_at_mut(n);
            self.encode_parity_with_override(
                data_bufs,
                Some((vdev, data.as_slice())),
                parity_bufs,
            )?;
        }

        // Stamp regions BEFORE issuing parity writes and again on every exit
        // path (before `_guard` and `_write_gate` drop).
        self.stamp_regions(regions.clone());
        let _stamp_guard = WriteStampGuard {
            core: self,
            regions: regions.clone(),
        };

        let mut writable_leases: [Option<WritableParity<'_, D>>; MAX_PARITY] =
            [const { None }; MAX_PARITY];
        for (j, pm) in self.parity.iter().enumerate() {
            writable_leases[j] = pm.as_writable();
        }
        let parity_write_res = join_parity_opt(self.parity.len(), |j| {
            writable_leases[j]
                .filter(|p_lease| p_lease.is_valid())
                .map(|p_lease| p_lease.write(off, &member_bufs[n + j]))
        })
        .await;

        let mut wrote_parity = [false; MAX_PARITY];
        let mut parity_dev_err: Option<DevError> = None;
        let mut wrote_healthy_parity = 0usize;
        for (j, res) in parity_write_res.into_iter().enumerate() {
            match res {
                None => {}
                Some(Ok(())) => {
                    wrote_parity[j] = true;
                    if self.parity[j].healthy() {
                        wrote_healthy_parity += 1;
                    }
                }
                Some(Err(e)) if e.is_fatal() => {}
                Some(Err(e)) => {
                    parity_dev_err.get_or_insert(e);
                }
            }
        }

        if let Some(dev_err) = parity_dev_err {
            if wrote_parity.iter().any(|&w| w) {
                if reconstructed_count > 0 {
                    // `missing >= 2`: `member_bufs[..n]` still holds the complete
                    // reconstructed old data codeword; roll back every written
                    // parity so surviving parities stay mutually consistent.
                    self.rollback_degraded_parities(
                        off,
                        &mut member_bufs,
                        &writable_leases,
                        &wrote_parity,
                    )
                    .await;
                } else {
                    // `missing == 1`: we skipped parity reads on the fast path.
                    // Try reading one unwritten strictly-Healthy parity `u` to
                    // recover `old_vdev` and roll back every written parity so
                    // surviving healthy parities (and any `Rebuilding` `vdev`)
                    // never diverge online without a crash.
                    let mut recovered_old = false;
                    for u in 0..p {
                        if wrote_parity[u] {
                            continue;
                        }
                        let Some(u_lease) = self.parity[u].as_healthy() else {
                            continue;
                        };
                        if u_lease
                            .read(off, member_bufs[n + u].as_buf_mut())
                            .await
                            .is_ok()
                        {
                            let mut dp = [true; MAX_DATA_DISKS];
                            dp[vdev] = false;
                            let mut ps = [ParityReadState::Unread; MAX_PARITY];
                            ps[u] = ParityReadState::Present;
                            let mut rec = [false; MAX_DATA_DISKS + MAX_PARITY];
                            rec[vdev] = true;
                            if self
                                .reconstruct_codeword_sync(
                                    &mut member_bufs,
                                    &dp[..n],
                                    &ps[..p],
                                    &rec[..total],
                                )
                                .is_ok()
                            {
                                recovered_old = true;
                                break;
                            }
                        }
                    }
                    if recovered_old {
                        self.rollback_degraded_parities(
                            off,
                            &mut member_bufs,
                            &writable_leases,
                            &wrote_parity,
                        )
                        .await;
                    } else if (0..p).any(|u| !wrote_parity[u] && self.parity[u].healthy()) {
                        // Healthy parities are split between NEW (`wrote_parity`)
                        // and OLD (unwritten healthy parity `u` whose read failed):
                        // fail every written parity so surviving healthy parity
                        // stays consistent with OLD (and any `Rebuilding` `vdev`).
                        for (k, slot) in writable_leases.iter().enumerate() {
                            if wrote_parity[k]
                                && let Some(p_lease) = slot
                            {
                                p_lease.mark_failed_if_valid(&dev_err);
                            }
                        }
                    } else {
                        // Every surviving Healthy parity holds NEW (only a
                        // Rebuilding parity failed transiently, or the unwritten
                        // Healthy parity failed fatally during rollback read):
                        // fail every unwritten writable parity AND fail any
                        // unwritten `Rebuilding` `vdev` spare so it cannot later
                        // promote stale OLD bytes against NEW parity.
                        for (j, slot) in writable_leases.iter().enumerate() {
                            if !wrote_parity[j]
                                && let Some(p_lease) = slot
                            {
                                p_lease.mark_failed_if_valid(&dev_err);
                            }
                        }
                        if let Some(spare) = &spare_lease {
                            spare.mark_failed_if_valid(&dev_err);
                        }
                    }
                }
            }
            self.dirty.borrow_mut().pin_unsettled_range(regions);
            return Err(dev_err.into());
        }

        if wrote_healthy_parity < self.missing_data_count() {
            if wrote_parity.iter().any(|&w| w) {
                if reconstructed_count > 0 {
                    self.rollback_degraded_parities(
                        off,
                        &mut member_bufs,
                        &writable_leases,
                        &wrote_parity,
                    )
                    .await;
                } else {
                    for (k, slot) in writable_leases.iter().enumerate() {
                        if wrote_parity[k]
                            && let Some(p_lease) = slot
                        {
                            p_lease.mark_failed_if_valid(&DevError::Dead);
                        }
                    }
                }
            }
            self.dirty.borrow_mut().pin_unsettled_range(regions);
            return Err(ArrayError::Dev(DevError::Dead));
        }

        // Parity-first ordering for `Rebuilding` `vdev`: only mirror `data` to
        // the spare AFTER surviving parity writes succeed. Any error (even
        // transient) fails the spare so it can never silently diverge from
        // parity; the write still succeeds because parity holds `data`.
        if let Some(spare_lease) = spare_lease
            && spare_lease.is_valid()
            && let Err(e) = spare_lease.write(off, data).await
        {
            spare_lease.mark_failed_if_valid(&e);
        }

        Ok(())
    }

    /// Durability barrier for vdev: everything acked on it before this call
    /// survives a crash once this returns.
    ///
    /// Flushes `vdev` (when `Healthy` or `Rebuilding`) concurrently with all
    /// writable parity disks. If `vdev` is `Failed`/`Absent` (or fails fatally
    /// during flush), succeeds iff parity flush succeeded and surviving
    /// healthy parities still cover all non-healthy data disks.
    pub async fn flush(&self, vdev: usize) -> Result<(), ArrayError> {
        let disk = self.data.get(vdev).ok_or(ArrayError::NoSuchDevice)?;
        if disk.is_clearing_or_failed() {
            return Err(ArrayError::InvalidRequest);
        }
        if !disk.healthy() && !self.can_cover_missing_data() {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        let data_lease = disk.as_writable();
        let (data_res, parity_res) = join2(
            opt_future(data_lease.map(|l| l.flush())),
            self.join_writable_parity(|_, p| p.flush()),
        )
        .await;
        // Transient data flush error always propagates (disk stayed live with
        // unflushed volatile cache). Fatal data flush error already self-marked
        // `disk` Failed and fails over seamlessly if healthy parity still
        // covers `missing_data`.
        let mut fatal_data_err: Option<DevError> = None;
        if let Some(Err(e)) = data_res {
            if !e.is_fatal() {
                return Err(e.into());
            }
            fatal_data_err = Some(e);
        }
        parity_res?;
        if !disk.healthy() && !self.can_cover_missing_data() {
            return Err(fatal_data_err.unwrap_or(DevError::Dead).into());
        }
        // The intent log is deliberately NOT touched here: dirty regions are
        // recovery's problem by construction, and guest fsyncs must not pay
        // for metadata IO.
        Ok(())
    }

    /// Flush every writable data disk and every writable parity disk
    /// (including active rebuilding members).
    pub async fn flush_all(&self) -> Result<(), ArrayError> {
        let _ = self.flush_all_writable().await?;
        Ok(())
    }

    /// True if any `Failed` or `Absent` data member accepted writes during this
    /// boot that were never confirmed durable by `flush()`.
    ///
    /// Explicitly checks `Failed | Absent` (never `Clearing` / `ClearingFailed`)
    /// so `clear_idle()` and `settle()` are never frozen during an online clear.
    fn has_unflushed_failed_data(&self) -> bool {
        self.data.iter().any(|d| {
            matches!(d.health(), DiskHealth::Failed | DiskHealth::Absent)
                && d.has_unflushed_writes()
        })
    }

    /// Shared parity-log settlement engine invoked strictly after a flush proof
    /// (`AllWritableFlushedProof` or `ParityFlushedProof`) has been minted.
    ///
    /// - Only iterates strictly-healthy, non-degraded parity members
    ///   (`healthy_parity()`), so `Rebuilding` and `intent_degraded` logs keep
    ///   their dirty bits intact.
    /// - Clears dirty regions satisfying `!tracker.is_unsettled(r) && should_clear(r)`.
    /// - Records `clean_shutdown = 1` ONLY when the parity log is still
    ///   non-degraded after clearing, zero unsettled regions exist, AND its own
    ///   dirty bitmap is now completely empty.
    async fn settle_logs_inner(
        &self,
        mut should_clear: impl FnMut(u64) -> bool,
    ) -> Result<(), ArrayError> {
        if self.has_unflushed_failed_data() {
            return Ok(());
        }
        for p in self.healthy_parity() {
            if p.has_dirty_regions() {
                let to_clear: Vec<u64> = {
                    let tracker = self.dirty.borrow();
                    p.dirty_regions()
                        .into_iter()
                        .filter(|&r| !tracker.is_unsettled(r) && should_clear(r))
                        .collect()
                };
                if !to_clear.is_empty() {
                    match p.clear_dirty(&to_clear).await {
                        Ok(()) => {}
                        Err(IntentError::Dev(e)) if e.is_fatal() => continue,
                        Err(e) => return Err(e.into()),
                    }
                }
            }
            if !p.intent_degraded()
                && !self.dirty.borrow().has_any_unsettled()
                && !p.has_dirty_regions()
            {
                match p.set_clean_shutdown().await {
                    Ok(()) => {}
                    Err(IntentError::Dev(e)) if e.is_fatal() => continue,
                    Err(e) => return Err(e.into()),
                }
            }
        }
        Ok(())
    }

    /// The SECOND half of the settlement invariant (clean-shutdown path): clear
    /// every non-unsettled dirty bit and record `clean_shutdown = 1` strictly
    /// after [`Self::flush_all_writable`] mints [`AllWritableFlushedProof`].
    async fn settle_parity_logs(&self, _proof: AllWritableFlushedProof) -> Result<(), ArrayError> {
        self.settle_logs_inner(|_| true).await
    }

    /// Recovery settlement: strictly after [`Self::flush_writable_parity`]
    /// mints [`ParityFlushedProof`], clear ONLY dirty regions present in the
    /// positive `recovered_clean` allowlist (and not pinned unsettled in
    /// [`RegionDirtyTracker`]). Unrecoverable regions stay dirty on disk with
    /// `!was_clean_shutdown()`.
    async fn settle_recovered_parity_logs(
        &self,
        _proof: ParityFlushedProof,
        recovered_clean: &Bitset,
    ) -> Result<(), ArrayError> {
        self.settle_logs_inner(|r| recovered_clean.get(r)).await?;
        let mut tracker = self.dirty.borrow_mut();
        for r in recovered_clean.ones() {
            if !tracker.is_unsettled(r) {
                tracker.on_region_cleared(r);
            }
        }
        Ok(())
    }

    /// Full settle for clean shutdown: flush every device, then clear every
    /// strictly-healthy parity member's log and record its clean shutdown (the
    /// flush-first/clear-last invariant — see `flush_all_writable`).
    /// Refuses while crash recovery is active so unvisited dirty regions are
    /// never cleared or marked cleanly shut down.
    /// The caller guarantees quiescence (no in-flight writes).
    pub async fn settle(&self) -> Result<(), ArrayError> {
        if self.recovery.is_active() {
            return Err(ArrayError::Geometry("recovery in progress"));
        }
        let proof = self.flush_all_writable().await?;
        if self.recovery.is_active() {
            return Err(ArrayError::Geometry("recovery in progress"));
        }
        self.settle_parity_logs(proof).await?;
        self.dirty.borrow_mut().on_settled();
        Ok(())
    }

    /// Clear one bitmap page's eligible regions (`page_regions`, all sharing
    /// `r / REGIONS_PER_PAGE`) across eligible parity intent logs strictly
    /// after [`Self::flush_all_writable`] minted `_proof`.
    ///
    /// Issues at most one `p.clear_dirty(&p_batch)` call (one bitmap page
    /// write and one flush) per eligible parity disk for the entire page
    /// batch. Marks `cleared_flags[i] = true` for each region cleared on at
    /// least one non-degraded parity and returns `Ok(cleared_count)` only when
    /// zero parities returned a transient/non-fatal error; on any transient
    /// error returns `Err` immediately so the caller leaves all regions in the
    /// page batch eligible in [`RegionDirtyTracker`].
    async fn clear_idle_page_on_parity(
        &self,
        _proof: &AllWritableFlushedProof,
        page_regions: &[u64],
        cleared_flags: &mut [bool],
        p_batch: &mut Vec<u64>,
        p_indices: &mut Vec<usize>,
    ) -> Result<u64, ArrayError> {
        debug_assert_eq!(page_regions.len(), cleared_flags.len());
        cleared_flags.fill(false);

        #[cfg(not(feature = "canary-rebuilding-parity-clear"))]
        let parity_iter = self.healthy_parity();
        // CANARY: clears dirty bits on Rebuilding parity disks as well as
        // strictly healthy ones. Never ships enabled.
        #[cfg(feature = "canary-rebuilding-parity-clear")]
        let parity_iter = self.writable_parity();

        for p in parity_iter {
            if p.intent_degraded() {
                continue;
            }
            p_batch.clear();
            p_indices.clear();
            for (idx, &r) in page_regions.iter().enumerate() {
                if p.is_dirty(r) {
                    p_batch.push(r);
                    p_indices.push(idx);
                }
            }
            if p_batch.is_empty() {
                continue;
            }
            match p.clear_dirty(p_batch).await {
                Ok(()) => {
                    if !p.intent_degraded() {
                        for &idx in p_indices.iter() {
                            cleared_flags[idx] = true;
                        }
                    }
                }
                // Already recorded error + marked Failed by ParityDiskManager.
                Err(IntentError::Dev(e)) if e.is_fatal() => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(cleared_flags.iter().filter(|&&c| c).count() as u64)
    }

    /// Dwell-based lazy clearing: durably clear regions that have been
    /// write-idle for at least `dwell_ticks` on strictly-healthy parity disks.
    /// `now_ticks` is caller-injected logical time (the daemon passes a
    /// monotonic millisecond clock from its periodic tick; the sim passes
    /// whatever it likes — no wall clock in this crate); it also refreshes the
    /// clock used to stamp writes. Bounds crash-recovery cost on long-running
    /// arrays without paying intent IO on the hot path. Returns the number of
    /// regions cleared.
    ///
    /// Ordering per bitmap page (the settle rule, made concurrent-safe without
    /// full-region stripe locks): snapshot `write_gen` and flush data + parity
    /// FIRST (once, for the whole batch), skipping busy regions
    /// (`in_flight_writes[r] > 0 || clearing[r]`) in the candidate pass; then
    /// group candidates by bitmap page (`r / REGIONS_PER_PAGE`), synchronously
    /// re-check `recovery.is_active()`, `has_unflushed_failed_data()`,
    /// `can_clear_after_flush(...)`, and acquire non-blocking RAII
    /// `IdleClearGuard`s via `try_begin_clear(r)` for all still-eligible
    /// regions in that page before calling `clear_idle_page_on_parity` (1
    /// bitmap write + 1 flush per parity disk per page). A torn clear merely
    /// re-runs recovery for that region — the safe direction.
    pub async fn clear_idle(&self, now_ticks: u64, dwell_ticks: u64) -> Result<u64, ArrayError> {
        if self.recovery.is_active() {
            return Err(ArrayError::Geometry("recovery in progress"));
        }
        if self.has_unflushed_failed_data() {
            return Ok(0);
        }
        self.now_ticks.set(now_ticks);
        let now = now_ticks;

        // Snapshot write generation BEFORE flushing so any write whose data
        // could land during/after `flush_all_writable` is unconditionally
        // detected synchronously before setting `clearing[r] = true` below
        // (even if `dwell_ticks == 0`).
        let gen_before = self.dirty.borrow().current_write_gen();

        // Candidate pass (no locks): dirty on any strictly-HEALTHY parity log,
        // no in-flight write or active clear on the region, not pinned
        // unsettled, and idle past the dwell. `Bitset::ones()` yields strictly
        // ascending indices, so regions sharing a bitmap page are contiguous.
        let candidates: Vec<u64> = {
            let tracker = self.dirty.borrow();
            #[cfg(not(feature = "canary-rebuilding-parity-clear"))]
            let dirty = self.healthy_dirty_region_union();
            // CANARY: includes Rebuilding parity disks in the candidate pass so
            // `clear_idle` strips un-rebuilt dirty bits before rebuild finishes.
            // Never ships enabled.
            #[cfg(feature = "canary-rebuilding-parity-clear")]
            let dirty = self.dirty_region_union();
            dirty
                .ones()
                .filter(|&r| {
                    !self.idle_clear_gate.is_busy(r)
                        && tracker.is_candidate_for_clear(r, now, dwell_ticks)
                })
                .collect()
        };
        if candidates.is_empty() {
            return Ok(0);
        }

        // One whole-device flush pass covers every candidate's data+parity
        // (flush-first half of the settlement invariant).
        // CANARY: skips the flush so the fuzz harness proves it catches a
        // `clear_idle` write hole. Never ships enabled.
        #[cfg(not(feature = "canary-clear-idle-no-flush"))]
        let proof = self.flush_all_writable().await?;
        #[cfg(feature = "canary-clear-idle-no-flush")]
        let proof = self.canary_skip_all_writable_flush();

        if self.recovery.is_active() {
            return Err(ArrayError::Geometry("recovery in progress"));
        }
        if self.has_unflushed_failed_data() {
            return Ok(0);
        }

        let mut cleared = 0u64;
        let mut page_regions = Vec::new();
        let mut clear_guards = Vec::new();
        let mut cleared_flags = Vec::new();
        let mut p_batch = Vec::new();
        let mut p_indices = Vec::new();

        for page_candidates in
            candidates.chunk_by(|a, b| a / REGIONS_PER_PAGE == b / REGIONS_PER_PAGE)
        {
            // Re-check all preconditions synchronously (zero `.await` between
            // checks and acquiring `clear_guards`): skip if recovery started,
            // unflushed failed data appeared, any write touched or pinned `r`
            // since `gen_before`, or any write/clear is active on `r`.
            if self.recovery.is_active() {
                return Err(ArrayError::Geometry("recovery in progress"));
            }
            if self.has_unflushed_failed_data() {
                return Ok(cleared);
            }

            page_regions.clear();
            clear_guards.clear();
            {
                let tracker = self.dirty.borrow();
                for &r in page_candidates {
                    if !tracker.can_clear_after_flush(r, gen_before, now, dwell_ticks) {
                        continue;
                    }
                    if let Some(guard) = self.idle_clear_gate.try_begin_clear(r) {
                        page_regions.push(r);
                        clear_guards.push(guard);
                    }
                }
            }
            if page_regions.is_empty() {
                continue;
            }

            cleared_flags.resize(page_regions.len(), false);
            let cleared_in_page = self
                .clear_idle_page_on_parity(
                    &proof,
                    &page_regions,
                    &mut cleared_flags,
                    &mut p_batch,
                    &mut p_indices,
                )
                .await?;
            if cleared_in_page > 0 {
                let mut tracker = self.dirty.borrow_mut();
                for (&r, &was_cleared) in page_regions.iter().zip(cleared_flags.iter()) {
                    if was_cleared {
                        tracker.on_region_cleared(r);
                    }
                }
                cleared += cleared_in_page;
            }
            // Drop all clear guards strictly AFTER evicting stamps and
            // releasing `self.dirty.borrow_mut()` so parked writers wake with
            // zero `RefCell` borrows held.
            clear_guards.clear();
        }
        Ok(cleared)
    }

    /// Encode the parity half of a codeword from the data `shards` into
    /// `parity_out` (one equal-length buffer per parity member), with zero heap
    /// allocations.
    fn encode_parity(
        &self,
        shards: &[AlignedBuf],
        parity_out: &mut [AlignedBuf],
    ) -> Result<(), ArrayError> {
        self.encode_parity_with_override(shards, None, parity_out)
    }

    /// Encode parity shards from `shards`, optionally substituting `override_slot`
    /// (`(vdev_idx, slice)`) without copying `slice` into `shards`.
    fn encode_parity_with_override<B: BufSlot>(
        &self,
        shards: &[B],
        override_slot: Option<(usize, &[u8])>,
        parity_out: &mut [B],
    ) -> Result<(), ArrayError> {
        let slot0 = DataSlot::new(0).expect("slot 0 is valid");
        let n = self.data.len();
        let p_len = self.parity.len();
        let mut data_shards = [DataShard::new(slot0, &[]); MAX_DATA_DISKS];
        for (i, ((dst, d), b)) in data_shards[..n]
            .iter_mut()
            .zip(self.data.iter())
            .zip(shards.iter())
            .enumerate()
        {
            let slice = match override_slot {
                Some((ov_idx, ov_bytes)) if ov_idx == i => ov_bytes,
                _ => b.as_buf().as_slice(),
            };
            *dst = DataShard::new(d.slot(), slice);
        }
        let mut par_shards: [ParityShardMut<'_>; MAX_PARITY] =
            std::array::from_fn(|_| ParityShardMut::new(ParityKind::P, &mut []));
        for ((dst, p), b) in par_shards[..p_len]
            .iter_mut()
            .zip(self.parity.iter())
            .zip(parity_out.iter_mut())
        {
            *dst = ParityShardMut::new(p.kind(), b.as_buf_mut().as_mut_slice());
        }
        self.code
            .borrow()
            .encode(&data_shards[..n], &mut par_shards[..p_len])?;
        Ok(())
    }

    /// Verify a full codeword (`shards` vs `stored_parity`) synchronously on
    /// the call stack with zero heap allocations (kept out of async state
    /// machines).
    pub(super) fn verify_codeword_sync(
        &self,
        shards: &[AlignedBuf],
        stored_parity: &[AlignedBuf],
    ) -> Result<bool, ArrayError> {
        let slot0 = DataSlot::new(0).expect("slot 0 is valid");
        let n = self.data.len();
        let p_len = self.parity.len();
        let mut data_shards = [DataShard::new(slot0, &[]); MAX_DATA_DISKS];
        for ((dst, d), b) in data_shards[..n]
            .iter_mut()
            .zip(self.data.iter())
            .zip(shards.iter())
        {
            *dst = DataShard::new(d.slot(), b.as_slice());
        }
        let mut parity_shards = [ParityShard::new(ParityKind::P, &[]); MAX_PARITY];
        for ((dst, p), b) in parity_shards[..p_len]
            .iter_mut()
            .zip(self.parity.iter())
            .zip(stored_parity.iter())
        {
            *dst = ParityShard::new(p.kind(), b.as_slice());
        }
        let mut code = self.code.borrow_mut();
        Ok(code.verify(&data_shards[..n], &parity_shards[..p_len])?)
    }

    /// Reconstruct any missing data shards from surviving data + `missing_data`
    /// healthy parities and verify the remaining healthy parity syndromes
    /// (`>= 1`) synchronously on the call stack with zero heap allocations.
    pub(super) fn verify_degraded_codeword_sync(
        &self,
        shards: &mut [AlignedBuf],
        stored_parity: &[AlignedBuf],
        data_present: &[bool],
        parity_present: &[bool],
    ) -> Result<bool, ArrayError> {
        let slot0 = DataSlot::new(0).expect("slot 0 is valid");
        let n = self.data.len();
        let p_len = self.parity.len();
        let missing_data = data_present[..n].iter().filter(|&&ok| !ok).count();
        let present_parity = parity_present[..p_len].iter().filter(|&&ok| ok).count();
        if present_parity <= missing_data {
            return Err(ArrayError::Geometry(
                "verify requires at least missing_data + 1 healthy parity disks",
            ));
        }

        let mut code = self.code.borrow_mut();
        let mut check_parities = [ParityShard::new(ParityKind::P, &[]); MAX_PARITY];
        let mut check_cnt = 0usize;

        if missing_data > 0 {
            let mut present = [Shard::data(slot0, &[]); MAX_DATA_DISKS + MAX_PARITY];
            let mut missing: [ShardMut<'_>; MAX_PARITY] =
                std::array::from_fn(|_| ShardMut::data(slot0, &mut []));
            let mut p_cnt = 0usize;
            let mut m_cnt = 0usize;
            for (i, buf) in shards[..n].iter_mut().enumerate() {
                let sid = ShardId::Data(self.data[i].slot());
                if data_present[i] {
                    present[p_cnt] = Shard::new(sid, buf.as_slice());
                    p_cnt += 1;
                } else {
                    missing[m_cnt] = ShardMut::new(sid, buf.as_mut_slice());
                    m_cnt += 1;
                }
            }
            let mut solve_used = 0usize;
            for j in 0..p_len {
                if !parity_present[j] {
                    continue;
                }
                let kind = self.parity[j].kind();
                if solve_used < missing_data {
                    present[p_cnt] = Shard::new(ShardId::Parity(kind), stored_parity[j].as_slice());
                    p_cnt += 1;
                    solve_used += 1;
                } else {
                    check_parities[check_cnt] = ParityShard::new(kind, stored_parity[j].as_slice());
                    check_cnt += 1;
                }
            }
            debug_assert_eq!(solve_used, missing_data);
            debug_assert!(check_cnt >= 1);
            code.reconstruct_subset(&present[..p_cnt], &mut missing[..m_cnt])?;
        } else {
            for j in 0..p_len {
                if parity_present[j] {
                    check_parities[check_cnt] =
                        ParityShard::new(self.parity[j].kind(), stored_parity[j].as_slice());
                    check_cnt += 1;
                }
            }
        }

        let mut data_shards = [DataShard::new(slot0, &[]); MAX_DATA_DISKS];
        for ((dst, d), b) in data_shards[..n]
            .iter_mut()
            .zip(self.data.iter())
            .zip(shards[..n].iter())
        {
            *dst = DataShard::new(d.slot(), b.as_slice());
        }
        Ok(code.verify_subset(&data_shards[..n], &check_parities[..check_cnt])?)
    }

    /// Reconstruct only the needed missing shards in `member_bufs`
    /// synchronously on the call stack with zero heap allocations (kept out of
    /// async state machines), omitting unneeded parity shards via
    /// [`ParityCode::reconstruct_subset`].
    fn reconstruct_codeword_sync<B: BufSlot>(
        &self,
        member_bufs: &mut [B],
        data_present: &[bool],
        parity_state: &[ParityReadState],
        reconstructed: &[bool],
    ) -> Result<(), ArrayError> {
        let n = self.data.len();
        let slot0 = DataSlot::new(0).expect("slot 0 is valid");
        let mut present = [Shard::data(slot0, &[]); MAX_DATA_DISKS + MAX_PARITY];
        let mut missing: [ShardMut<'_>; MAX_PARITY] =
            std::array::from_fn(|_| ShardMut::data(slot0, &mut []));
        let mut p_len = 0usize;
        let mut m_len = 0usize;
        for (idx, buf) in member_bufs.iter_mut().enumerate() {
            if idx < n {
                let sid = ShardId::Data(self.data[idx].slot());
                if data_present[idx] {
                    present[p_len] = Shard::new(sid, buf.as_buf().as_slice());
                    p_len += 1;
                } else if reconstructed[idx] {
                    missing[m_len] = ShardMut::new(sid, buf.as_buf_mut().as_mut_slice());
                    m_len += 1;
                }
            } else {
                let j = idx - n;
                let sid = ShardId::Parity(self.parity[j].kind());
                if parity_state[j] == ParityReadState::Present {
                    present[p_len] = Shard::new(sid, buf.as_buf().as_slice());
                    p_len += 1;
                } else if reconstructed[idx] {
                    missing[m_len] = ShardMut::new(sid, buf.as_buf_mut().as_mut_slice());
                    m_len += 1;
                }
            }
        }
        let mut code = self.code.borrow_mut();
        code.reconstruct_subset(&present[..p_len], &mut missing[..m_len])?;
        Ok(())
    }

    /// Pick exactly `count` unread healthy parity members in `P -> Q -> R`
    /// order, sizing their buffers to `span` and marking any newly non-healthy
    /// slots `Unavailable`. Returns `None` if fewer than `count` healthy unread
    /// parities remain.
    fn pick_unread_parities<B: BufSlot>(
        &self,
        count: usize,
        span: usize,
        parity_state: &mut [ParityReadState; MAX_PARITY],
        parity_bufs: &mut [B],
    ) -> Option<[Option<HealthyParity<'_, D>>; MAX_PARITY]> {
        let mut leases: [Option<HealthyParity<'_, D>>; MAX_PARITY] = [const { None }; MAX_PARITY];
        let mut picked = 0usize;
        for kind in ParityKind::ALL {
            if picked == count {
                break;
            }
            let Some((j, m)) = self
                .parity
                .iter()
                .enumerate()
                .find(|(_, m)| m.kind() == kind)
            else {
                continue;
            };
            if parity_state[j] != ParityReadState::Unread {
                continue;
            }
            if let Some(lease) = m.as_healthy() {
                parity_bufs[j].as_buf_mut().set_len(span);
                leases[j] = Some(lease);
                picked += 1;
            } else {
                parity_state[j] = ParityReadState::Unavailable;
            }
        }
        (picked >= count).then_some(leases)
    }

    /// Minimal-parity concurrent survivor gather and reconstruction over an
    /// arbitrary `io_align`-aligned byte span `[off, off + span)`.
    ///
    /// - When `overwrite_vdev` is `Some(v)` (degraded reconstruct-write), `v`
    ///   is excluded from old-data reads; if ONLY `v` is missing (`missing <= 1`),
    ///   **0** parities are read and `reconstruct_subset` is skipped
    ///   (`Ok(ReconstructOutcome::Ready(0))`). If `>= 2` data disks are missing
    ///   (or a survivor fails fatally mid-read under `FallbackToParity`), reads
    ///   `missing` healthy parities and reconstructs all missing old data
    ///   shards into `member_bufs[0..N]`.
    /// - When `overwrite_vdev` is `None` (reads, self-healing, rebuild,
    ///   recovery), reads `missing` healthy parities (`0` when all data disks
    ///   are healthy) and reconstructs the shards required by `need`.
    /// - When `skip_healthy_vdev` is `Some(v)`, treats `v` as missing even
    ///   while still `Healthy` (used by read-error sector self-healing).
    /// - Under [`SurvivorDataPolicy::AbortOnFatalData`] (recovery), any fatal
    ///   read error on a healthy data disk — or loss of `Healthy` status
    ///   between Step 1 classification and Step 2 wave submission — drains the
    ///   active wave and concurrent parity branch and returns `Err(data_fatal)`
    ///   without conflating it with [`ReconstructOutcome::InsufficientParity`].
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn try_reconstruct_span_into<B: BufSlot>(
        &self,
        off: u64,
        span: usize,
        parity_mask: ParityMask,
        policy: SurvivorDataPolicy,
        skip_healthy_vdev: Option<usize>,
        overwrite_vdev: Option<usize>,
        member_bufs: &mut [B],
        reconstructed: &mut [bool],
    ) -> Result<ReconstructOutcome, ArrayError> {
        if span == 0 {
            return Err(ArrayError::InvalidRequest);
        }
        let n = self.data.len();
        let p = self.parity.len();
        let total = n + p;
        debug_assert_eq!(member_bufs.len(), total);
        debug_assert_eq!(reconstructed.len(), total);
        reconstructed.fill(false);

        let (data_bufs, parity_bufs) = member_bufs.split_at_mut(n);

        // Step 1: Classify data members (zero-extension past disk end vs
        // healthy vs already missing) and select only the minimal needed
        // healthy parities in `P -> Q -> R` order.
        let mut data_present = [false; MAX_DATA_DISKS];
        let mut expected_healthy = [false; MAX_DATA_DISKS];
        let mut initial_missing_data = 0usize;
        for (i, m) in self.data.iter().enumerate() {
            if overwrite_vdev == Some(i) {
                initial_missing_data += 1;
            } else if m.is_clearing_or_failed() || off >= m.len() {
                let b = data_bufs[i].as_buf_mut();
                b.set_len(span);
                b.zero();
                data_present[i] = true;
            } else if skip_healthy_vdev == Some(i) || !m.healthy() {
                initial_missing_data += 1;
            } else {
                expected_healthy[i] = true;
            }
        }
        let needed_parity_for = |missing: usize| -> usize {
            if overwrite_vdev.is_some() && missing <= 1 {
                0
            } else {
                missing
            }
        };
        let initial_needed_parity = needed_parity_for(initial_missing_data);

        let mut parity_state = [ParityReadState::Unread; MAX_PARITY];
        let mut healthy_parities = 0usize;
        for (j, m) in self.parity.iter().enumerate() {
            if m.healthy() {
                healthy_parities += 1;
            } else {
                parity_state[j] = ParityReadState::Unavailable;
            }
        }
        if initial_needed_parity > healthy_parities {
            return Ok(ReconstructOutcome::InsufficientParity);
        }

        let Some(initial_parity_leases) =
            self.pick_unread_parities(initial_needed_parity, span, &mut parity_state, parity_bufs)
        else {
            return Ok(ReconstructOutcome::InsufficientParity);
        };

        // Step 2: Concurrently read all healthy data disks (excluding
        // `skip_healthy_vdev` / `overwrite_vdev`) and the selected
        // `initial_needed_parity` healthy parities (0 parities when all data
        // are healthy or on single-missing reconstruct-write!). Strictly
        // drain-all so no in-flight io_uring future drops early.
        let ((data_transient, data_fatal), parity_results) = {
            let parity_read_fut = join_parity_mut(&mut parity_bufs[..p], |j, buf| {
                initial_parity_leases[j].map(|lease| lease.read(off, buf.as_buf_mut()))
            });
            let data_present_slice = &mut data_present[..n];
            let expected_healthy_slice = &expected_healthy[..n];
            let data_read_fut = async {
                let mut transient_err: Option<DevError> = None;
                let mut fatal_err: Option<DevError> = None;
                for (((data_chunk, bufs_chunk), present_chunk), expected_chunk) in self
                    .data
                    .chunks(DATA_IO_BATCH)
                    .zip(data_bufs.chunks_mut(DATA_IO_BATCH))
                    .zip(data_present_slice.chunks_mut(DATA_IO_BATCH))
                    .zip(expected_healthy_slice.chunks(DATA_IO_BATCH))
                {
                    let mut futs = [const { None }; DATA_IO_BATCH];
                    let mut missing_expected_healthy = false;
                    for (((dst, disk), buf), &was_healthy) in futs
                        .iter_mut()
                        .zip(data_chunk.iter())
                        .zip(bufs_chunk.iter_mut())
                        .zip(expected_chunk.iter())
                    {
                        if !was_healthy {
                            continue;
                        }
                        if let Some(lease) = disk.as_healthy() {
                            let b = buf.as_buf_mut();
                            b.set_len(span);
                            *dst = Some(lease.read_zero_extended(off, b));
                        } else if policy == SurvivorDataPolicy::AbortOnFatalData {
                            missing_expected_healthy = true;
                            break;
                        }
                    }
                    let results = join_opt_array(futs).await;
                    for (k, res) in results.into_iter().enumerate() {
                        match res {
                            None => {}
                            Some(Ok(())) => present_chunk[k] = true,
                            // Fatal read error already self-marked the disk Failed:
                            // under `AbortOnFatalData`, latch the fatal error and
                            // abort after draining; under `FallbackToParity`, leave
                            // `present_chunk[k] == false` for Step 3 fallback.
                            Some(Err(e)) if e.is_fatal() => {
                                if policy == SurvivorDataPolicy::AbortOnFatalData {
                                    fatal_err.get_or_insert(e);
                                }
                            }
                            Some(Err(e)) => {
                                transient_err.get_or_insert(e);
                            }
                        }
                    }
                    if missing_expected_healthy {
                        fatal_err.get_or_insert(DevError::Dead);
                    }
                    if transient_err.is_some() || fatal_err.is_some() {
                        break;
                    }
                }
                (transient_err, fatal_err)
            };
            join2(data_read_fut, parity_read_fut).await
        };

        let mut parity_transient: Option<DevError> = None;
        for (j, res) in parity_results.into_iter().enumerate() {
            match res {
                None => {}
                Some(Ok(())) => parity_state[j] = ParityReadState::Present,
                Some(Err(e)) if e.is_fatal() => parity_state[j] = ParityReadState::Unavailable,
                Some(Err(e)) => {
                    parity_transient.get_or_insert(e);
                }
            }
        }
        if let Some(e) = data_fatal {
            return Err(e.into());
        }
        if let Some(e) = data_transient.or(parity_transient) {
            return Err(e.into());
        }

        // Step 3: Fallback loop — if any survivor read failed fatally (either a
        // data disk under `FallbackToParity` or one of the initially-selected
        // parities), preserve all already-read shards and read only the minimum
        // additional unread healthy parities (`P -> Q -> R`) needed to cover
        // `needed_parity`.
        let missing_data = data_present[..n].iter().filter(|&&ok| !ok).count();
        let needed_parity = needed_parity_for(missing_data);
        loop {
            let present_parity = parity_state[..p]
                .iter()
                .filter(|&&s| s == ParityReadState::Present)
                .count();
            if present_parity >= needed_parity {
                break;
            }
            let need_more = needed_parity - present_parity;
            let Some(next_leases) =
                self.pick_unread_parities(need_more, span, &mut parity_state, parity_bufs)
            else {
                return Ok(ReconstructOutcome::InsufficientParity);
            };

            let results = join_parity_mut(&mut parity_bufs[..p], |j, buf| {
                next_leases[j].map(|lease| lease.read(off, buf.as_buf_mut()))
            })
            .await;
            let mut transient_err: Option<DevError> = None;
            for (j, res) in results.into_iter().enumerate() {
                match res {
                    None => {}
                    Some(Ok(())) => parity_state[j] = ParityReadState::Present,
                    Some(Err(e)) if e.is_fatal() => parity_state[j] = ParityReadState::Unavailable,
                    Some(Err(e)) => {
                        transient_err.get_or_insert(e);
                    }
                }
            }
            if let Some(e) = transient_err {
                return Err(e.into());
            }
        }

        // Single-missing reconstruct-write has all `N - 1` other data shards in
        // `data_bufs` and needs no RS inversion.
        if overwrite_vdev.is_some() && missing_data <= 1 {
            return Ok(ReconstructOutcome::Ready(0));
        }

        // Step 4: Mark ONLY the exact shards that must be reconstructed
        // (all missing data shards + every requested non-healthy parity bit in
        // `parity_mask`). Deliberately-skipped healthy parities stay false!
        let mut reconstructed_count = 0usize;
        for i in 0..n {
            if !data_present[i] {
                data_bufs[i].as_buf_mut().set_len(span);
                reconstructed[i] = true;
                reconstructed_count += 1;
            }
        }
        for j in 0..p {
            if (parity_mask.0 & (1u8 << j)) != 0 && parity_state[j] == ParityReadState::Unavailable
            {
                parity_bufs[j].as_buf_mut().set_len(span);
                reconstructed[n + j] = true;
                reconstructed_count += 1;
            }
        }
        if reconstructed_count == 0 {
            return Ok(ReconstructOutcome::Ready(0));
        }

        self.reconstruct_codeword_sync(
            member_bufs,
            &data_present[..n],
            &parity_state[..p],
            reconstructed,
        )?;

        if overwrite_vdev.is_none() {
            for (i, &was_rebuilt) in reconstructed[..n].iter().enumerate() {
                if was_rebuilt {
                    self.data[i].note_reconstructed(span as u64);
                }
            }
            for (j, &was_rebuilt) in reconstructed[n..total].iter().enumerate() {
                if was_rebuilt {
                    self.parity[j].note_reconstructed(span as u64);
                }
            }
        }
        Ok(ReconstructOutcome::Ready(reconstructed_count))
    }

    /// Thin `FallbackToParity` wrapper over [`Self::try_reconstruct_span_into`]
    /// mapping [`ReconstructOutcome::InsufficientParity`] to
    /// `Err(ArrayError::Dev(DevError::Dead))`.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn reconstruct_span_into<B: BufSlot>(
        &self,
        off: u64,
        span: usize,
        parity_mask: ParityMask,
        skip_healthy_vdev: Option<usize>,
        overwrite_vdev: Option<usize>,
        member_bufs: &mut [B],
        reconstructed: &mut [bool],
    ) -> Result<usize, ArrayError> {
        match self
            .try_reconstruct_span_into(
                off,
                span,
                parity_mask,
                SurvivorDataPolicy::FallbackToParity,
                skip_healthy_vdev,
                overwrite_vdev,
                member_bufs,
                reconstructed,
            )
            .await?
        {
            ReconstructOutcome::Ready(count) => Ok(count),
            ReconstructOutcome::InsufficientParity => Err(ArrayError::Dev(DevError::Dead)),
        }
    }

    /// Reconstruct exact `[off, off + buf.len())` of `vdev` directly into `buf`
    /// (chunked at [`SWEEP_CHUNK_BYTES`] only when `buf.len() > SWEEP_CHUNK_BYTES`,
    /// and split at non-healthy ragged data disk boundaries) under the caller's
    /// held stripe lock.
    async fn reconstruct_vdev_range_into(
        &self,
        vdev: usize,
        off: u64,
        buf: &mut AlignedBuf,
        skip_healthy_vdev: Option<usize>,
    ) -> Result<(), ArrayError> {
        let end = off + buf.len() as u64;
        let n = self.data.len();
        let total = n + self.parity.len();
        let mut cur = off;

        while cur < end {
            let raw_span = (end - cur).min(SWEEP_CHUNK_BYTES) as usize;
            let span = self.clamp_to_unhealthy_data_boundary(cur, raw_span);
            let mut member_bufs: Vec<PooledBuf<'_>> = (0..total)
                .map(|_| ScratchPool::take_pooled(&self.scratch, span))
                .collect();
            let mut reconstructed = [false; MAX_DATA_DISKS + MAX_PARITY];
            self.reconstruct_span_into(
                cur,
                span,
                ParityMask::NONE,
                skip_healthy_vdev,
                None,
                &mut member_bufs,
                &mut reconstructed[..total],
            )
            .await?;
            let dst_off = (cur - off) as usize;
            buf.as_mut_slice()[dst_off..dst_off + span]
                .copy_from_slice(&member_bufs[vdev].as_slice()[..span]);
            cur += span as u64;
        }
        Ok(())
    }

    /// Serve a read on an unhealthy vdev by reconstruction. Takes the stripe
    /// lock: reconstruction reads survivors + parity, and must not interleave
    /// with a concurrent write's data-landed/parity-not-yet-landed window.
    async fn degraded_read(
        &self,
        vdev: usize,
        off: u64,
        buf: &mut AlignedBuf,
    ) -> Result<(), ArrayError> {
        let end = off + buf.len() as u64;
        let _guard = self.locks.lock(self.lock_range(off, end)).await;
        self.degraded_read_locked(vdev, off, buf).await
    }

    /// Degraded read body; the caller holds the stripe lock for the range.
    async fn degraded_read_locked(
        &self,
        vdev: usize,
        off: u64,
        buf: &mut AlignedBuf,
    ) -> Result<(), ArrayError> {
        if let Some(lease) = self.data[vdev].as_healthy() {
            match lease.read_no_fail(off, buf).await {
                Ok(()) => return Ok(()),
                Err(e) if e.is_fatal() && lease.is_valid() => {
                    return self.heal_vdev_locked(vdev, lease, off, buf, e).await;
                }
                Err(e) if e.is_fatal() => {}
                Err(e) => return Err(e.into()),
            }
        }
        self.data[vdev].note_degraded_read();
        self.reconstruct_vdev_range_into(vdev, off, buf, None).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intent::IntentParams;
    use crate::meta::DEFAULT_IO_ALIGN;
    use crate::test_support::{MemDev, poll_once};

    fn dense_data<D>(devs: Vec<D>) -> Vec<DataMemberInit<D>> {
        devs.into_iter()
            .enumerate()
            .map(|(i, dev)| DataMemberInit::Healthy {
                slot: DataSlot::new(i as u8).unwrap(),
                dev,
            })
            .collect()
    }

    fn dense_parity<D: BlockDev>(
        devs: Vec<D>,
        intents: Vec<IntentLog<D>>,
    ) -> Vec<ParityMemberInit<D>> {
        devs.into_iter()
            .zip(intents)
            .enumerate()
            .map(|(j, (dev, intent))| ParityMemberInit::Healthy {
                kind: ParityKind::try_from(j as u8).unwrap(),
                dev,
                intent,
            })
            .collect()
    }

    fn make_array(n_data: usize, n_parity: usize) -> (Rc<ArrayCore<MemDev>>, MemDev) {
        let region = 8192u64;
        let disk_len = 32 * 1024u64; // 4 regions
        let region_count = disk_len / region;
        let layout = ArrayLayout::new(region, n_data as u32, n_parity as u32).unwrap();
        let d0 = MemDev::with_align(disk_len as usize, 4096);
        let d0_handle = d0.clone();
        let data_devs: Vec<MemDev> = (0..n_data)
            .map(|i| {
                if i == 0 {
                    d0.clone()
                } else {
                    MemDev::with_align(disk_len as usize, 4096)
                }
            })
            .collect();
        let parity_devs: Vec<MemDev> = (0..n_parity)
            .map(|_| MemDev::with_align(disk_len as usize, 4096))
            .collect();
        let params = IntentParams::new([0x42; 16], [0x51; 16], region, region_count);
        let ilen = params.device_len_required() as usize;
        let intents: Vec<IntentLog<MemDev>> = (0..n_parity)
            .map(|_| smol::block_on(IntentLog::create(MemDev::new(ilen), params.clone())).unwrap())
            .collect();
        (
            ArrayCore::new(
                layout,
                DEFAULT_IO_ALIGN,
                dense_data(data_devs),
                dense_parity(parity_devs, intents),
            )
            .unwrap(),
            d0_handle,
        )
    }

    #[test]
    fn sweep_states_retain_and_release_buffers_across_steps() {
        let (core, d0) = make_array(3, 2); // N=3, P=2 => N+2P=7, N+P=5

        // 1. Scrub retains N+2P buffers across steps, releases on cancel & completion.
        smol::block_on(core.scrub_step(4096)).unwrap();
        let scrub_ptrs1 = core.scrub.with_bufs(ConsistencyBufs::buf_ptrs).unwrap();
        assert_eq!(scrub_ptrs1.len(), 7);
        smol::block_on(core.scrub_step(8192)).unwrap();
        let scrub_ptrs2 = core.scrub.with_bufs(ConsistencyBufs::buf_ptrs).unwrap();
        assert_eq!(scrub_ptrs1, scrub_ptrs2);
        assert!(core.cancel_scrub().is_some());
        assert!(!core.scrub.is_active());

        smol::block_on(core.scrub_step(u64::MAX)).unwrap();
        assert!(!core.scrub.is_active());

        // 2. Verify retains N+P buffers across steps, releases on cancel & completion.
        smol::block_on(core.verify_step(4096)).unwrap();
        let ver_ptrs1 = core.verify.with_bufs(ConsistencyBufs::buf_ptrs).unwrap();
        assert_eq!(ver_ptrs1.len(), 5);
        smol::block_on(core.verify_step(8192)).unwrap();
        let ver_ptrs2 = core.verify.with_bufs(ConsistencyBufs::buf_ptrs).unwrap();
        assert_eq!(ver_ptrs1, ver_ptrs2);
        assert!(core.cancel_verify().is_some());
        assert!(!core.verify.is_active());

        smol::block_on(core.verify_step(u64::MAX)).unwrap();
        assert!(!core.verify.is_active());

        // 3. Recover retains N+P buffers across dirty-region steps, releases on completion.
        let mut wbuf = AlignedBuf::new(4096);
        wbuf.as_mut_slice().fill(0xAB);
        for r in 0..3u64 {
            smol::block_on(core.write(0, r * 8192, &wbuf)).unwrap();
        }
        let rep1 = smol::block_on(core.recover_step(1)).unwrap();
        assert!(!rep1.progress.done);
        let rec_ptrs1 = core
            .recovery
            .with_bufs(MemberCodewordBufs::buf_ptrs)
            .unwrap();
        assert_eq!(rec_ptrs1.len(), 5);
        let rep2 = smol::block_on(core.recover_step(1)).unwrap();
        assert!(!rep2.progress.done);
        let rec_ptrs2 = core
            .recovery
            .with_bufs(MemberCodewordBufs::buf_ptrs)
            .unwrap();
        assert_eq!(rec_ptrs1, rec_ptrs2);
        let rep3 = smol::block_on(core.recover_step(10)).unwrap();
        assert!(rep3.progress.done);
        assert!(!core.recovery.is_active());

        // 4. Data rebuild retains N+P buffers across steps, releases on cancel & completion.
        core.fail_disk(DiskRef::Data(1));
        core.replace_data_disk(1, MemDev::with_align(32 * 1024, 4096))
            .unwrap();
        let rb_ptrs0 = core
            .data_rebuild
            .with_bufs(MemberCodewordBufs::buf_ptrs)
            .unwrap();
        assert_eq!(rb_ptrs0.len(), 5);
        smol::block_on(core.data_rebuild_step(8192)).unwrap();
        let rb_ptrs1 = core
            .data_rebuild
            .with_bufs(MemberCodewordBufs::buf_ptrs)
            .unwrap();
        assert_eq!(rb_ptrs0, rb_ptrs1);
        assert!(core.cancel_data_rebuild().is_some());
        assert!(!core.data_rebuild.is_active());

        core.replace_data_disk(1, MemDev::with_align(32 * 1024, 4096))
            .unwrap();
        let rb_done = smol::block_on(core.data_rebuild_step(u64::MAX)).unwrap();
        assert!(rb_done.progress.done);
        assert!(!core.data_rebuild.is_active());

        // 5. Write error path still returns RAII PooledBufs to ScratchPool.
        let free_before = core.scratch.borrow().free_len();
        let eagain = DevError::Io {
            errno: 11,
            transient: true,
        };
        d0.set_fail_write(Some(eagain));
        let err = smol::block_on(core.write(0, 0, &wbuf)).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(e) if e == eagain),
            "expected {eagain:?}, got {err:?}"
        );
        d0.set_fail_write(None);
        assert!(
            core.scratch.borrow().free_len() >= free_before.max(3),
            "RAII PooledBufs must return to scratch pool on write error"
        );
    }

    struct TrackedDevProbe {
        live: Rc<Cell<usize>>,
        fatal_reads: Rc<Cell<bool>>,
        fatal_writes: Rc<Cell<bool>>,
    }

    struct DropCountingDev {
        data: RefCell<Vec<u8>>,
        live: Rc<Cell<usize>>,
        fatal_reads: Rc<Cell<bool>>,
        fatal_writes: Rc<Cell<bool>>,
    }

    impl DropCountingDev {
        fn new(len: usize) -> (Self, TrackedDevProbe) {
            let live = Rc::new(Cell::new(1));
            let fatal_reads = Rc::new(Cell::new(false));
            let fatal_writes = Rc::new(Cell::new(false));
            let dev = Self {
                data: RefCell::new(vec![0u8; len]),
                live: Rc::clone(&live),
                fatal_reads: Rc::clone(&fatal_reads),
                fatal_writes: Rc::clone(&fatal_writes),
            };
            let probe = TrackedDevProbe {
                live,
                fatal_reads,
                fatal_writes,
            };
            (dev, probe)
        }
    }

    impl Drop for DropCountingDev {
        fn drop(&mut self) {
            self.live.set(self.live.get() - 1);
        }
    }

    impl BlockDev for DropCountingDev {
        fn len_bytes(&self) -> u64 {
            self.data.borrow().len() as u64
        }
        fn io_align(&self) -> u32 {
            4096
        }
        async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
            if self.fatal_reads.get() {
                return Err(DevError::Io {
                    errno: 5,
                    transient: false,
                });
            }
            let d = self.data.borrow();
            let off = off as usize;
            let len = buf.len();
            buf.as_mut_slice().copy_from_slice(&d[off..off + len]);
            Ok(())
        }
        async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
            if self.fatal_writes.get() {
                return Err(DevError::Io {
                    errno: 5,
                    transient: false,
                });
            }
            let mut d = self.data.borrow_mut();
            let off = off as usize;
            d[off..off + buf.len()].copy_from_slice(buf.as_slice());
            Ok(())
        }
        async fn flush(&self) -> DevResult<()> {
            Ok(())
        }
    }

    struct TrackedArray {
        core: Rc<ArrayCore<DropCountingDev>>,
        data_probes: Vec<TrackedDevProbe>,
        parity_probes: Vec<TrackedDevProbe>,
        intent_probes: Vec<TrackedDevProbe>,
        params: IntentParams,
        disk_len: usize,
    }

    fn make_tracked_array(n_data: usize, n_parity: usize) -> TrackedArray {
        let region = 8192u64;
        let disk_len = 32 * 1024usize;
        let region_count = disk_len as u64 / region;
        let layout = ArrayLayout::new(region, n_data as u32, n_parity as u32).unwrap();
        let params = IntentParams::new([0x77; 16], [0x81; 16], region, region_count);
        let ilen = params.device_len_required() as usize;

        let mut data_devs = Vec::with_capacity(n_data);
        let mut data_probes = Vec::with_capacity(n_data);
        for _ in 0..n_data {
            let (d, probe) = DropCountingDev::new(disk_len);
            data_devs.push(d);
            data_probes.push(probe);
        }

        let mut parity_devs = Vec::with_capacity(n_parity);
        let mut parity_probes = Vec::with_capacity(n_parity);
        let mut intents = Vec::with_capacity(n_parity);
        let mut intent_probes = Vec::with_capacity(n_parity);
        for _ in 0..n_parity {
            let (p, p_probe) = DropCountingDev::new(disk_len);
            parity_devs.push(p);
            parity_probes.push(p_probe);

            let (m, m_probe) = DropCountingDev::new(ilen);
            intent_probes.push(m_probe);
            let log = smol::block_on(IntentLog::create(m, params.clone())).unwrap();
            intents.push(log);
        }

        let core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            dense_data(data_devs),
            dense_parity(parity_devs, intents),
        )
        .unwrap();
        TrackedArray {
            core,
            data_probes,
            parity_probes,
            intent_probes,
            params,
            disk_len,
        }
    }

    #[test]
    fn fail_disk_and_mark_absent_drop_handles_immediately() {
        let arr = make_tracked_array(2, 2);
        assert_eq!(arr.data_probes[0].live.get(), 1);
        assert_eq!(arr.data_probes[1].live.get(), 1);
        assert_eq!(arr.parity_probes[0].live.get(), 1);
        assert_eq!(arr.intent_probes[0].live.get(), 1);
        assert_eq!(arr.parity_probes[1].live.get(), 1);
        assert_eq!(arr.intent_probes[1].live.get(), 1);

        arr.core.fail_disk(DiskRef::Data(0));
        assert_eq!(arr.data_probes[0].live.get(), 0);
        assert!(!arr.core.data[0].has_dev());
        assert_eq!(arr.core.vdev_io_align(0), Some(4096));
        assert_eq!(arr.data_probes[1].live.get(), 1);

        arr.core.fail_disk(DiskRef::Parity(0));
        assert_eq!(arr.parity_probes[0].live.get(), 0);
        assert_eq!(arr.intent_probes[0].live.get(), 0);
        assert!(!arr.core.parity[0].has_dev());
        assert!(!arr.core.parity[0].has_intent());
        assert_eq!(arr.parity_probes[1].live.get(), 1);
        assert_eq!(arr.intent_probes[1].live.get(), 1);

        arr.core.mark_absent(DiskRef::Data(1));
        assert_eq!(arr.data_probes[1].live.get(), 0);
        assert!(!arr.core.data[1].has_dev());

        arr.core.mark_absent(DiskRef::Parity(1));
        assert_eq!(arr.parity_probes[1].live.get(), 0);
        assert_eq!(arr.intent_probes[1].live.get(), 0);
        assert!(!arr.core.parity[1].has_dev());
        assert!(!arr.core.parity[1].has_intent());
    }

    #[test]
    fn failed_data_init_drops_handle_immediately_and_parity_is_authoritative_at_recovery() {
        let disk_len = 8 * 4096usize;
        let layout = ArrayLayout::new(8192, 2, 1).unwrap();
        let params = IntentParams::new([0x42; 16], [0x51; 16], 8192, 4);
        let d0 = MemDev::with_align(disk_len, 4096);
        let d1 = MemDev::with_align(disk_len, 4096);
        let p0 = MemDev::with_align(disk_len, 4096);
        let m0 = MemDev::with_align(params.device_len_required() as usize, 4096);
        let log0 = smol::block_on(IntentLog::create(m0.clone(), params)).unwrap();
        let core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            dense_data(vec![d0.clone(), d1.clone()]),
            dense_parity(vec![p0.clone()], vec![log0]),
        )
        .unwrap();

        let mut w0 = AlignedBuf::new(4096);
        w0.as_mut_slice().fill(0x55);
        smol::block_on(core.write(0, 0, &w0)).unwrap();
        smol::block_on(core.settle()).unwrap();

        // Fail data-0 and issue a degraded write (0x77) that lands strictly in parity.
        core.fail_disk(DiskRef::Data(0));
        let mut w0_deg = AlignedBuf::new(4096);
        w0_deg.as_mut_slice().fill(0x77);
        smol::block_on(core.write(0, 0, &w0_deg)).unwrap();
        smol::block_on(core.flush(0)).unwrap();

        // Reopen with DataMemberInit::Failed (no backing handle; d0 still has stale 0x55).
        let reopened_log = smol::block_on(IntentLog::open(m0)).unwrap();
        let reopened = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Failed {
                    slot: DataSlot::new(0).unwrap(),
                    len_bytes: disk_len as u64,
                    io_align: DEFAULT_IO_ALIGN,
                },
                DataMemberInit::Healthy {
                    slot: DataSlot::new(1).unwrap(),
                    dev: d1,
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: p0,
                intent: reopened_log,
            }],
        )
        .unwrap();
        assert!(!reopened.data[0].has_dev());
        assert_eq!(reopened.data[0].health(), DiskHealth::Failed);

        let step_done = smol::block_on(reopened.recover()).unwrap();
        assert!(!step_done.was_clean);
        assert!(step_done.progress.done);
        assert_eq!(step_done.unrecoverable_bytes, 0);

        // Parity is authoritative: degraded read returns 0x77, NOT stale 0x55 on d0.
        let mut rbuf = AlignedBuf::new(4096);
        smol::block_on(reopened.read(0, 0, &mut rbuf)).unwrap();
        assert_eq!(rbuf.as_slice(), &[0x77; 4096]);
    }

    #[test]
    fn cancel_rebuild_immediately_drops_spare_handles() {
        let arr = make_tracked_array(2, 2);

        // Data spare cancel drops D immediately.
        arr.core.fail_disk(DiskRef::Data(0));
        let (d_spare, d_probe) = DropCountingDev::new(arr.disk_len);
        arr.core.replace_data_disk(0, d_spare).unwrap();
        assert_eq!(d_probe.live.get(), 1);
        let p = smol::block_on(arr.core.data_rebuild_step(8192)).unwrap();
        assert!(!p.progress.done);
        assert_eq!(d_probe.live.get(), 1);
        assert!(arr.core.cancel_data_rebuild().is_some());
        assert_eq!(d_probe.live.get(), 0);
        assert!(!arr.core.data[0].has_dev());
        assert_eq!(arr.core.data[0].health(), DiskHealth::Failed);

        // Parity spare cancel drops both D and M immediately.
        arr.core.fail_disk(DiskRef::Parity(0));
        let (p_spare, p_probe) = DropCountingDev::new(arr.disk_len);
        let (m_spare, m_probe) = DropCountingDev::new(arr.params.device_len_required() as usize);
        let log = smol::block_on(IntentLog::create(m_spare, arr.params.clone())).unwrap();
        arr.core.replace_parity_disk(0, p_spare, log).unwrap();
        assert_eq!(p_probe.live.get(), 1);
        assert_eq!(m_probe.live.get(), 1);
        let p = smol::block_on(arr.core.parity_sync_step(8192)).unwrap();
        assert!(!p.progress.done);
        assert!(arr.core.cancel_parity_sync().is_some());
        assert_eq!(p_probe.live.get(), 0);
        assert_eq!(m_probe.live.get(), 0);
        assert!(!arr.core.parity[0].has_dev());
        assert!(!arr.core.parity[0].has_intent());
        assert_eq!(arr.core.parity[0].health(), DiskHealth::Failed);
    }

    #[test]
    fn fatal_io_errors_immediately_drop_data_and_parity_handles() {
        let arr = make_tracked_array(2, 2);
        let mut wbuf = AlignedBuf::new(4096);
        wbuf.as_mut_slice().fill(0x33);
        smol::block_on(arr.core.write(0, 0, &wbuf)).unwrap();

        // 1. Sticky fatal read error on Data(0): self-heal verify read fails,
        //    absorbs read via reconstruction, and drops D0 immediately.
        arr.data_probes[0].fatal_reads.set(true);
        let mut rbuf = AlignedBuf::new(4096);
        smol::block_on(arr.core.read(0, 0, &mut rbuf)).unwrap();
        assert_eq!(rbuf.as_slice(), &[0x33; 4096]);
        assert_eq!(arr.data_probes[0].live.get(), 0);
        assert!(!arr.core.data[0].has_dev());
        assert_eq!(arr.core.data[0].health(), DiskHealth::Failed);

        // 2a. Fatal write error on Data(1) with P=2 covering both failed data
        //     disks: seamlessly fails over to degraded reconstruct-write while
        //     dropping D1 immediately.
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };
        let mut wbuf2 = AlignedBuf::new(4096);
        wbuf2.as_mut_slice().fill(0x44);
        arr.data_probes[1].fatal_writes.set(true);
        smol::block_on(arr.core.write(1, 0, &wbuf2)).unwrap();
        assert_eq!(arr.data_probes[1].live.get(), 0);
        assert!(!arr.core.data[1].has_dev());
        assert_eq!(arr.core.data[1].health(), DiskHealth::Failed);
        smol::block_on(arr.core.read(1, 0, &mut rbuf)).unwrap();
        assert_eq!(rbuf.as_slice(), &[0x44; 4096]);
        smol::block_on(arr.core.read(0, 0, &mut rbuf)).unwrap();
        assert_eq!(rbuf.as_slice(), &[0x33; 4096]);

        // 2b. Fatal write error when parity cannot cover (P=1, Data(0) already
        //     failed): returns Err(eio) and drops D1 immediately.
        let arr_p1 = make_tracked_array(2, 1);
        arr_p1.core.fail_disk(DiskRef::Data(0));
        arr_p1.data_probes[1].fatal_writes.set(true);
        let err = smol::block_on(arr_p1.core.write(1, 0, &wbuf)).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(e) if e == eio),
            "expected {eio:?}, got {err:?}"
        );
        assert_eq!(arr_p1.data_probes[1].live.get(), 0);
        assert!(!arr_p1.core.data[1].has_dev());
        assert_eq!(arr_p1.core.data[1].health(), DiskHealth::Failed);

        // 3. Fatal payload write error on Parity(0) and fatal intent write error on Parity(1).
        let arr2 = make_tracked_array(2, 2);
        arr2.parity_probes[0].fatal_writes.set(true);
        arr2.intent_probes[1].fatal_writes.set(true);
        smol::block_on(arr2.core.write(0, 0, &wbuf)).unwrap();

        assert_eq!(arr2.parity_probes[0].live.get(), 0);
        assert_eq!(arr2.intent_probes[0].live.get(), 0);
        assert!(!arr2.core.parity[0].has_dev());
        assert!(!arr2.core.parity[0].has_intent());
        assert_eq!(arr2.core.parity[0].health(), DiskHealth::Failed);

        assert_eq!(arr2.parity_probes[1].live.get(), 0);
        assert_eq!(arr2.intent_probes[1].live.get(), 0);
        assert!(!arr2.core.parity[1].has_dev());
        assert!(!arr2.core.parity[1].has_intent());
        assert_eq!(arr2.core.parity[1].health(), DiskHealth::Failed);

        // 4. Fatal write error on syncing parity spare during parity_sync_step drops D and M.
        let arr3 = make_tracked_array(2, 1);
        arr3.core.fail_disk(DiskRef::Parity(0));
        let (p_spare, p_probe) = DropCountingDev::new(arr3.disk_len);
        let (m_spare, m_probe) = DropCountingDev::new(arr3.params.device_len_required() as usize);
        let log = smol::block_on(IntentLog::create(m_spare, arr3.params.clone())).unwrap();
        arr3.core.replace_parity_disk(0, p_spare, log).unwrap();
        p_probe.fatal_writes.set(true);
        let err = smol::block_on(arr3.core.parity_sync_step(4096)).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(e) if e == eio),
            "expected {eio:?}, got {err:?}"
        );
        assert_eq!(p_probe.live.get(), 0);
        assert_eq!(m_probe.live.get(), 0);
        assert!(!arr3.core.parity[0].has_dev());
        assert!(!arr3.core.parity[0].has_intent());
        assert_eq!(arr3.core.parity[0].health(), DiskHealth::Failed);

        // 5. Fatal write error on rebuilding data spare during data_rebuild_step drops D.
        let arr4 = make_tracked_array(2, 1);
        arr4.core.fail_disk(DiskRef::Data(0));
        let (d_spare, d_probe) = DropCountingDev::new(arr4.disk_len);
        arr4.core.replace_data_disk(0, d_spare).unwrap();
        d_probe.fatal_writes.set(true);
        let err = smol::block_on(arr4.core.data_rebuild_step(4096)).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(e) if e == eio),
            "expected {eio:?}, got {err:?}"
        );
        assert_eq!(d_probe.live.get(), 0);
        assert!(!arr4.core.data[0].has_dev());
        assert_eq!(arr4.core.data[0].health(), DiskHealth::Failed);
    }

    #[test]
    fn sparse_slots_q_only_and_p_plus_r_write_verify_scrub_degraded() {
        let disk_len = 8 * 4096usize;
        let layout = ArrayLayout::new(16384, 3, 2).unwrap();
        let params = IntentParams::new([0x77; 16], [0x81; 16], 16384, 2);
        let d_slots = [
            DataSlot::new(1).unwrap(),
            DataSlot::new(4).unwrap(),
            DataSlot::new(9).unwrap(),
        ];
        // Non-P parity subset: Q + R.
        let p_kinds = [ParityKind::Q, ParityKind::R];

        let (data_devs, _dp): (Vec<_>, Vec<_>) =
            (0..3).map(|_| DropCountingDev::new(disk_len)).unzip();
        let (parity_devs, _pp): (Vec<_>, Vec<_>) =
            (0..2).map(|_| DropCountingDev::new(disk_len)).unzip();
        let intents: Vec<_> = (0..2)
            .map(|_| {
                let (m, _) = DropCountingDev::new(params.device_len_required() as usize);
                smol::block_on(IntentLog::create(m, params.clone())).unwrap()
            })
            .collect();

        let data_inits: Vec<_> = data_devs
            .into_iter()
            .zip(d_slots)
            .map(|(dev, slot)| DataMemberInit::Healthy { slot, dev })
            .collect();
        let parity_inits: Vec<_> = parity_devs
            .into_iter()
            .zip(intents)
            .zip(p_kinds)
            .map(|((dev, intent), kind)| ParityMemberInit::Healthy { kind, dev, intent })
            .collect();

        let core = ArrayCore::new(layout, DEFAULT_IO_ALIGN, data_inits, parity_inits).unwrap();

        // Write across all 3 data disks using in-place `apply_delta`.
        for v in 0..3 {
            let mut w = AlignedBuf::new(4096);
            w.as_mut_slice().fill((v as u8 + 1) * 0x11);
            smol::block_on(core.write(v, 0, &w)).unwrap();
        }
        smol::block_on(core.settle()).unwrap();

        let ver = smol::block_on(core.verify_step(u64::MAX)).unwrap();
        assert!(ver.progress.done);
        assert_eq!(ver.mismatched_bytes, 0);

        // Fail 2 data disks and verify Q+R reconstructs both accurately.
        core.fail_disk(DiskRef::Data(0));
        core.fail_disk(DiskRef::Data(2));
        let mut r0 = AlignedBuf::new(4096);
        let mut r2 = AlignedBuf::new(4096);
        smol::block_on(core.read(0, 0, &mut r0)).unwrap();
        smol::block_on(core.read(2, 0, &mut r2)).unwrap();
        assert_eq!(r0.as_slice(), &[0x11; 4096]);
        assert_eq!(r2.as_slice(), &[0x33; 4096]);

        // Also verify Q-only single-parity does NOT take an XOR shortcut.
        let layout1 = ArrayLayout::new(16384, 1, 1).unwrap();
        let (d1, _) = DropCountingDev::new(disk_len);
        let (p1, _) = DropCountingDev::new(disk_len);
        let (m1, _) = DropCountingDev::new(params.device_len_required() as usize);
        let log1 = smol::block_on(IntentLog::create(m1, params)).unwrap();
        let q_only = ArrayCore::new(
            layout1,
            DEFAULT_IO_ALIGN,
            vec![DataMemberInit::Healthy {
                slot: DataSlot::new(2).unwrap(),
                dev: d1,
            }],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::Q,
                dev: p1,
                intent: log1,
            }],
        )
        .unwrap();
        let mut wq = AlignedBuf::new(4096);
        wq.as_mut_slice().fill(0x55);
        smol::block_on(q_only.write(0, 0, &wq)).unwrap();
        smol::block_on(q_only.settle()).unwrap();
        let ver_q = smol::block_on(q_only.verify_step(u64::MAX)).unwrap();
        assert!(ver_q.progress.done);
        assert_eq!(ver_q.mismatched_bytes, 0);
        q_only.fail_disk(DiskRef::Data(0));
        let mut rq = AlignedBuf::new(4096);
        smol::block_on(q_only.read(0, 0, &mut rq)).unwrap();
        assert_eq!(rq.as_slice(), &[0x55; 4096]);
    }

    #[test]
    fn data_disk_manager_new_absent_and_absent_to_failed_no_double_count() {
        let d = DataDiskManager::<DropCountingDev>::new_absent(
            DiskRef::Data(0),
            DataSlot::new(0).unwrap(),
            65536,
            4096,
        );
        assert_eq!(d.health(), DiskHealth::Absent);
        assert!(!d.has_dev());
        assert_eq!(d.len(), 65536);
        assert_eq!(d.io_align(), 4096);
        assert_eq!(d.metrics().failed, 1);

        // Absent -> Failed must NOT increment metrics.failed to 2.
        d.fail();
        assert_eq!(d.health(), DiskHealth::Failed);
        assert_eq!(d.metrics().failed, 1);

        // Failed -> Absent must NOT increment metrics.failed either.
        d.mark_absent();
        assert_eq!(d.health(), DiskHealth::Absent);
        assert_eq!(d.metrics().failed, 1);
    }

    #[test]
    fn new_with_member_slots_reconstructs_absent_data_disk() {
        let disk_len = 8 * 4096usize;
        let layout = ArrayLayout::new(16384, 2, 1).unwrap();
        let params = IntentParams::new([0x42; 16], [0x51; 16], 16384, 2);

        // First populate a healthy 2+1 array so parity matches known data.
        let d0 = MemDev::with_align(disk_len, 4096);
        let d1 = MemDev::with_align(disk_len, 4096);
        let p0 = MemDev::with_align(disk_len, 4096);
        let m0 = MemDev::with_align(params.device_len_required() as usize, 4096);
        let log0 = smol::block_on(IntentLog::create(m0.clone(), params.clone())).unwrap();
        let core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            dense_data(vec![d0.clone(), d1]),
            dense_parity(vec![p0.clone()], vec![log0]),
        )
        .unwrap();

        let mut w0 = AlignedBuf::new(4096);
        w0.as_mut_slice().fill(0xAA);
        let mut w1 = AlignedBuf::new(4096);
        w1.as_mut_slice().fill(0x5A);
        smol::block_on(core.write(0, 0, &w0)).unwrap();
        smol::block_on(core.write(1, 0, &w1)).unwrap();
        smol::block_on(core.settle()).unwrap();

        // Reopen with data-1 completely absent via DataMemberInit::Absent.
        let reopened_log = smol::block_on(IntentLog::open(m0)).unwrap();
        let reopened = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: d0.clone(),
                },
                DataMemberInit::Absent {
                    slot: DataSlot::new(1).unwrap(),
                    len_bytes: disk_len as u64,
                    io_align: DEFAULT_IO_ALIGN,
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: p0.clone(),
                intent: reopened_log,
            }],
        )
        .unwrap();

        assert_eq!(reopened.data[0].health(), DiskHealth::Healthy);
        assert_eq!(reopened.data[1].health(), DiskHealth::Absent);
        assert!(!reopened.data[1].has_dev());
        assert_eq!(reopened.data[1].metrics().failed, 1);
        assert_eq!(reopened.stats().disks_failed, 1);
        assert_eq!(reopened.vdev_io_align(1), Some(4096));

        // Reading the absent data disk reconstructs 0x5A from d0 + p0.
        let mut r1 = AlignedBuf::new(4096);
        smol::block_on(reopened.read(1, 0, &mut r1)).unwrap();
        assert_eq!(r1.as_slice(), &[0x5A; 4096]);

        // Booting with ParityMemberInit::Failed and ParityMemberInit::Absent carries zero handles.
        let layout2 = ArrayLayout::new(16384, 2, 2).unwrap();
        let degraded = ArrayCore::new(
            layout2,
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: d0,
                },
                DataMemberInit::Absent {
                    slot: DataSlot::new(1).unwrap(),
                    len_bytes: disk_len as u64,
                    io_align: DEFAULT_IO_ALIGN,
                },
            ],
            vec![
                ParityMemberInit::Failed {
                    kind: ParityKind::P,
                    len_bytes: disk_len as u64,
                    io_align: DEFAULT_IO_ALIGN,
                },
                ParityMemberInit::Absent {
                    kind: ParityKind::Q,
                    len_bytes: disk_len as u64,
                    io_align: DEFAULT_IO_ALIGN,
                },
            ],
        )
        .unwrap();
        assert_eq!(degraded.parity[0].health(), DiskHealth::Failed);
        assert!(!degraded.parity[0].has_dev() && !degraded.parity[0].has_intent());
        assert_eq!(degraded.parity[0].metrics().failed, 1);
        assert_eq!(degraded.parity[1].health(), DiskHealth::Absent);
        assert!(!degraded.parity[1].has_dev() && !degraded.parity[1].has_intent());
        assert_eq!(degraded.parity[1].metrics().failed, 1);
    }

    #[test]
    fn clear_idle_and_settle_evict_dirty_tracker_maps() {
        let (core, _d0) = make_array(2, 1);
        smol::block_on(core.settle()).unwrap();
        assert_eq!(core.dirty.borrow().tracked_stamps_len(), 0);

        let mut w = AlignedBuf::new(4096);
        w.as_mut_slice().fill(0x42);
        for r in 0..4u64 {
            smol::block_on(core.write(0, r * 8192, &w)).unwrap();
        }
        assert_eq!(core.dirty.borrow().tracked_stamps_len(), 4);

        // Clearing idle regions must evict per-region stamps.
        let cleared = smol::block_on(core.clear_idle(100, 10)).unwrap();
        assert_eq!(cleared, 4);
        assert_eq!(core.dirty.borrow().tracked_stamps_len(), 0);

        // `settle()` must likewise evict the stamp map.
        for r in 0..4u64 {
            smol::block_on(core.write(1, r * 8192, &w)).unwrap();
        }
        assert_eq!(core.dirty.borrow().tracked_stamps_len(), 4);
        smol::block_on(core.settle()).unwrap();
        assert_eq!(core.dirty.borrow().tracked_stamps_len(), 0);
    }

    #[test]
    fn beyond_tolerance_recovery_pins_unrecoverable_regions_dirty_and_unclean() {
        let (core, _d0) = make_array(3, 1);
        smol::block_on(core.settle()).unwrap();

        // Dirty regions 0 and 1 (without settling).
        let mut w = AlignedBuf::new(4096);
        w.as_mut_slice().fill(0x55);
        smol::block_on(core.write(0, 0, &w)).unwrap();
        smol::block_on(core.write(2, 8192, &w)).unwrap();
        assert!(core.dirty_region_union().get(0));
        assert!(core.dirty_region_union().get(1));
        assert!(!core.parity[0].was_clean_shutdown());

        // Mark two data disks absent (exceeds P=1).
        core.mark_absent(DiskRef::Data(0));
        core.mark_absent(DiskRef::Data(1));

        let rep = smol::block_on(core.recover()).unwrap();
        assert!(rep.progress.done);
        assert!(!rep.was_clean);
        assert!(rep.unrecoverable_bytes > 0);

        // Unrecoverable regions MUST remain dirty, pinned unsettled, and
        // clean_shutdown MUST stay false.
        assert!(core.dirty_region_union().get(0));
        assert!(core.dirty_region_union().get(1));
        assert!(!core.parity[0].was_clean_shutdown());
        assert!(core.dirty.borrow().is_unsettled(0));
        assert!(core.dirty.borrow().is_unsettled(1));
        assert_eq!(core.dirty.borrow().unsettled_count(), 2);

        // Neither `clear_idle` nor `settle` may clear pinned unrecoverable
        // regions or claim clean shutdown; `settle` still evicts scheduling maps.
        assert_eq!(smol::block_on(core.clear_idle(10_000, 0)).unwrap(), 0);
        smol::block_on(core.settle()).unwrap();
        assert!(core.dirty_region_union().get(0));
        assert!(core.dirty_region_union().get(1));
        assert!(!core.parity[0].was_clean_shutdown());
        assert!(core.dirty.borrow().is_unsettled(0));
        assert!(core.dirty.borrow().is_unsettled(1));
        assert_eq!(core.dirty.borrow().tracked_stamps_len(), 0);
    }

    #[test]
    fn replace_disk_discards_stale_rebuild_when_target_went_absent() {
        let (core, _d0) = make_array(2, 1);
        let mut w0 = AlignedBuf::new(4096);
        w0.as_mut_slice().fill(0xA5);
        let mut w1 = AlignedBuf::new(4096);
        w1.as_mut_slice().fill(0x5A);
        smol::block_on(core.write(0, 0, &w0)).unwrap();
        smol::block_on(core.write(1, 0, &w1)).unwrap();
        smol::block_on(core.settle()).unwrap();

        // Start rebuilding Data(0) and advance 4 KiB.
        core.fail_disk(DiskRef::Data(0));
        core.replace_data_disk(0, MemDev::with_align(32 * 1024, 4096))
            .unwrap();
        let partial = smol::block_on(core.data_rebuild_step(4096)).unwrap();
        assert!(!partial.progress.done);
        assert!(core.data_rebuild_report().is_some());

        // Target vanishes mid-rebuild -> Absent.
        core.mark_absent(DiskRef::Data(0));
        assert_eq!(core.data[0].health(), DiskHealth::Absent);

        // Replacing the now-Absent target must discard the stale rebuild state
        // and succeed instead of failing with "another rebuild or parity sync is in progress".
        core.replace_data_disk(0, MemDev::with_align(32 * 1024, 4096))
            .unwrap();
        let done = smol::block_on(core.data_rebuild_step(u64::MAX)).unwrap();
        assert!(done.progress.done);
        assert_eq!(core.data[0].health(), DiskHealth::Healthy);

        let mut r0 = AlignedBuf::new(4096);
        smol::block_on(core.read(0, 0, &mut r0)).unwrap();
        assert_eq!(r0.as_slice(), &[0xA5; 4096]);

        // Same check for a parity target that goes Absent mid-sync.
        let params = IntentParams::new([0x42; 16], [0x51; 16], 8192, 4);
        let ilen = params.device_len_required() as usize;
        core.fail_disk(DiskRef::Parity(0));
        let log1 = smol::block_on(IntentLog::create(MemDev::new(ilen), params.clone())).unwrap();
        core.replace_parity_disk(0, MemDev::with_align(32 * 1024, 4096), log1)
            .unwrap();
        let p_partial = smol::block_on(core.parity_sync_step(4096)).unwrap();
        assert!(!p_partial.progress.done);

        core.mark_absent(DiskRef::Parity(0));
        assert_eq!(core.parity[0].health(), DiskHealth::Absent);

        let log2 = smol::block_on(IntentLog::create(MemDev::new(ilen), params)).unwrap();
        core.replace_parity_disk(0, MemDev::with_align(32 * 1024, 4096), log2)
            .unwrap();
        let p_done = smol::block_on(core.parity_sync_step(u64::MAX)).unwrap();
        assert!(p_done.progress.done);
        assert_eq!(core.parity[0].health(), DiskHealth::Healthy);
    }

    #[test]
    fn recover_gather_codeword_reconstructs_rebuilding_disk_instead_of_reading_spare() {
        let (core, _d0) = make_array(2, 1);
        let mut w0 = AlignedBuf::new(4096);
        w0.as_mut_slice().fill(0x5A);
        let mut w1 = AlignedBuf::new(4096);
        w1.as_mut_slice().fill(0xA5);
        smol::block_on(core.write(0, 0, &w0)).unwrap();
        smol::block_on(core.write(1, 0, &w1)).unwrap();
        smol::block_on(core.settle()).unwrap();

        // Dirty region 0 with a consistent write to Data(1) (no settle).
        let mut w1_new = AlignedBuf::new(4096);
        w1_new.as_mut_slice().fill(0x3C);
        smol::block_on(core.write(1, 0, &w1_new)).unwrap();
        assert!(core.dirty_region_union().get(0));

        // Fail Data(0) and install an UNFILLED spare containing 0xEE garbage.
        core.fail_disk(DiskRef::Data(0));
        let poisoned_spare = MemDev::with_align(32 * 1024, 4096);
        let mut garbage = AlignedBuf::new(32 * 1024);
        garbage.as_mut_slice().fill(0xEE);
        smol::block_on(poisoned_spare.write_at(0, &garbage)).unwrap();
        core.replace_data_disk(0, poisoned_spare).unwrap();
        assert_eq!(core.data[0].health(), DiskHealth::Rebuilding);

        let reads_before = core.data[0].metrics().dev_reads;
        let rep = smol::block_on(core.recover()).unwrap();
        assert!(rep.progress.done);
        assert_eq!(rep.unrecoverable_bytes, 0);
        assert!(rep.bytes_rewritten > 0);

        // Recovery must NEVER have read the unfilled Rebuilding spare as ground truth.
        assert_eq!(
            core.data[0].metrics().dev_reads,
            reads_before,
            "recover must reconstruct Rebuilding data disk rather than reading unfilled spare"
        );

        // Degraded read of Data(0) must still yield original 0x5A bytes (NOT 0xEE).
        let mut r0 = AlignedBuf::new(4096);
        smol::block_on(core.read(0, 0, &mut r0)).unwrap();
        assert_eq!(r0.as_slice(), &[0x5A; 4096]);

        // Completing rebuild restores Data(0) cleanly and verify reports 0 mismatches.
        let rb = smol::block_on(core.data_rebuild_step(u64::MAX)).unwrap();
        assert!(rb.progress.done);
        let ver = smol::block_on(core.verify_step(u64::MAX)).unwrap();
        assert!(ver.progress.done);
        assert_eq!(ver.mismatched_bytes, 0);
    }

    #[derive(Clone)]
    struct GatedDev {
        inner: MemDev,
        gate_reads: Rc<Cell<bool>>,
    }

    impl GatedDev {
        fn new(len: usize) -> Self {
            Self {
                inner: MemDev::with_align(len, 4096),
                gate_reads: Rc::new(Cell::new(false)),
            }
        }
    }

    impl BlockDev for GatedDev {
        fn len_bytes(&self) -> u64 {
            self.inner.len_bytes()
        }
        fn io_align(&self) -> u32 {
            self.inner.io_align()
        }
        async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
            struct WaitGate(Rc<Cell<bool>>);
            impl std::future::Future for WaitGate {
                type Output = ();
                fn poll(
                    self: std::pin::Pin<&mut Self>,
                    _cx: &mut std::task::Context<'_>,
                ) -> std::task::Poll<()> {
                    if self.0.get() {
                        std::task::Poll::Pending
                    } else {
                        std::task::Poll::Ready(())
                    }
                }
            }
            WaitGate(Rc::clone(&self.gate_reads)).await;
            self.inner.read_at(off, buf).await
        }
        async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
            self.inner.write_at(off, buf).await
        }
        async fn flush(&self) -> DevResult<()> {
            self.inner.flush().await
        }
    }

    fn make_gated_array(
        n_data: usize,
        n_parity: usize,
    ) -> (Rc<ArrayCore<GatedDev>>, Vec<GatedDev>, Vec<GatedDev>) {
        let region = 8192u64;
        let disk_len = 32 * 1024usize;
        let region_count = disk_len as u64 / region;
        let layout = ArrayLayout::new(region, n_data as u32, n_parity as u32).unwrap();
        let data_devs: Vec<GatedDev> = (0..n_data).map(|_| GatedDev::new(disk_len)).collect();
        let parity_devs: Vec<GatedDev> = (0..n_parity).map(|_| GatedDev::new(disk_len)).collect();
        let params = IntentParams::new([0x42; 16], [0x51; 16], region, region_count);
        let ilen = params.device_len_required() as usize;
        let intents: Vec<IntentLog<GatedDev>> = (0..n_parity)
            .map(|_| {
                smol::block_on(IntentLog::create(GatedDev::new(ilen), params.clone())).unwrap()
            })
            .collect();
        let core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            dense_data(data_devs.clone()),
            dense_parity(parity_devs.clone(), intents),
        )
        .unwrap();
        (core, data_devs, parity_devs)
    }

    #[test]
    fn cancel_scrub_mid_await_and_immediate_restart_returns_cancelled_without_mutating_new_run() {
        let (core, data_devs, parity_devs) = make_gated_array(2, 1);
        let mut w = AlignedBuf::new(4096);
        w.as_mut_slice().fill(0x55);
        smol::block_on(core.write(0, 0, &w)).unwrap();
        smol::block_on(core.settle()).unwrap();

        // Corrupt parity at offset 0 directly so scrub has a real mismatch to repair.
        let mut bad = AlignedBuf::new(4096);
        bad.as_mut_slice().fill(0xFF);
        smol::block_on(parity_devs[0].write_at(0, &bad)).unwrap();
        let parity_writes_before = core.parity[0].metrics().dev_writes;

        // Park scrub #1 mid-read on parity[0].
        parity_devs[0].gate_reads.set(true);
        let mut stale_fut = Box::pin(core.scrub_step(16384));
        assert!(poll_once(stale_fut.as_mut()).is_pending());
        assert_eq!(core.scrub_report().unwrap().progress.cursor, 0);

        // Cancel scrub #1 mid-await and IMMEDIATELY start scrub #2.
        let cancelled = core.cancel_scrub().expect("active scrub cancelled");
        assert!(cancelled.aborted);
        assert_eq!(cancelled.progress.cursor, 0);
        assert!(!core.scrub.is_active());

        let mut fresh_fut = Box::pin(core.scrub_step(4096));
        assert!(
            poll_once(fresh_fut.as_mut()).is_pending(),
            "fresh scrub serializes on step_lock until stale step unwinds"
        );

        // Unblock stale read: stale_fut MUST return Cancelled WITHOUT writing
        // parity or installing stale state.
        parity_devs[0].gate_reads.set(false);
        match poll_once(stale_fut.as_mut()) {
            std::task::Poll::Ready(Err(ArrayError::Cancelled)) => {}
            other => panic!("expected Cancelled from stale scrub, got {other:?}"),
        }
        assert_eq!(
            core.parity[0].metrics().dev_writes,
            parity_writes_before,
            "cancelled scrub must not rewrite parity after cancel"
        );
        assert!(!core.scrub.is_active());

        // Fresh scrub #2 acquires step_lock, repairs offset 0, and completes cleanly.
        let rep2_step1 = match poll_once(fresh_fut.as_mut()) {
            std::task::Poll::Ready(Ok(r)) => r,
            other => panic!("expected Ready(Ok) from fresh scrub, got {other:?}"),
        };
        assert!(!rep2_step1.aborted);
        assert_eq!(rep2_step1.progress.cursor, 4096);
        assert_eq!(rep2_step1.repaired_parity, 1);

        let rep2_done = smol::block_on(core.scrub_step(u64::MAX)).unwrap();
        assert!(rep2_done.progress.done);
        assert!(!rep2_done.aborted);
        assert_eq!(rep2_done.repaired_parity, 1);
        assert_eq!(data_devs[0].len_bytes(), 32 * 1024);
    }

    #[test]
    fn cancel_verify_mid_await_and_immediate_restart_returns_cancelled_without_mutating_new_run() {
        let (core, data_devs, _parity_devs) = make_gated_array(2, 1);
        smol::block_on(core.settle()).unwrap();

        // Advance verify #1 by 8 KiB, then park its next step mid-read.
        let step1 = smol::block_on(core.verify_step(8192)).unwrap();
        assert_eq!(step1.progress.cursor, 8192);
        data_devs[0].gate_reads.set(true);
        let mut stale_fut = Box::pin(core.verify_step(16384));
        assert!(poll_once(stale_fut.as_mut()).is_pending());

        // Cancel mid-await and immediately start fresh verify #2.
        let cancelled = core.cancel_verify().expect("active verify cancelled");
        assert!(cancelled.aborted);
        assert_eq!(cancelled.progress.cursor, 8192);

        let mut fresh_fut = Box::pin(core.verify_step(12288));
        assert!(poll_once(fresh_fut.as_mut()).is_pending());

        // Unblock stale read -> returns Cancelled without mutating run #2.
        data_devs[0].gate_reads.set(false);
        match poll_once(stale_fut.as_mut()) {
            std::task::Poll::Ready(Err(ArrayError::Cancelled)) => {}
            other => panic!("expected Cancelled from stale verify, got {other:?}"),
        }
        assert!(!core.verify.is_active());

        // Fresh verify #2 starts cleanly at cursor 0 -> advances to 12 KiB, then finishes.
        let rep2 = match poll_once(fresh_fut.as_mut()) {
            std::task::Poll::Ready(Ok(r)) => r,
            other => panic!("expected Ready(Ok) from fresh verify, got {other:?}"),
        };
        assert!(!rep2.aborted);
        assert_eq!(rep2.progress.cursor, 12288);
        assert_eq!(rep2.clean_bytes, 12288);

        let done = smol::block_on(core.verify_step(u64::MAX)).unwrap();
        assert!(done.progress.done);
        assert!(!done.aborted);
        assert_eq!(done.clean_bytes, 32 * 1024);
    }

    #[test]
    fn cancel_rebuild_mid_await_and_immediate_restart_aba_returns_cancelled_without_mutating_new_run()
     {
        let (core, data_devs, _parity_devs) = make_gated_array(2, 1);
        let mut w0 = AlignedBuf::new(4096);
        w0.as_mut_slice().fill(0xA5);
        let mut w1 = AlignedBuf::new(4096);
        w1.as_mut_slice().fill(0x5A);
        smol::block_on(core.write(0, 0, &w0)).unwrap();
        smol::block_on(core.write(1, 0, &w1)).unwrap();
        smol::block_on(core.settle()).unwrap();

        // Fail Data(0), install spare #1, advance 8 KiB.
        core.fail_disk(DiskRef::Data(0));
        let spare1 = GatedDev::new(32 * 1024);
        core.replace_data_disk(0, spare1).unwrap();
        let rb1_part = smol::block_on(core.data_rebuild_step(8192)).unwrap();
        assert_eq!(rb1_part.progress.cursor, 8192);

        // Park rebuild #1 mid-await during survivor read on Data(1).
        data_devs[1].gate_reads.set(true);
        let mut stale_fut = Box::pin(core.data_rebuild_step(16384));
        assert!(poll_once(stale_fut.as_mut()).is_pending());

        // Cancel rebuild #1 AND immediately restart rebuild #2 on the SAME
        // target slot (true ABA: Data(0) is `DiskHealth::Rebuilding` again!).
        let cancelled = core
            .cancel_data_rebuild()
            .expect("active rebuild cancelled");
        assert_eq!(cancelled.progress.cursor, 8192);
        let spare2 = GatedDev::new(32 * 1024);
        core.replace_data_disk(0, spare2).unwrap();
        assert_eq!(core.data[0].health(), DiskHealth::Rebuilding);
        let run2_buf_ptrs = core
            .data_rebuild
            .with_bufs(MemberCodewordBufs::buf_ptrs)
            .unwrap();
        let spare2_writes_before = core.data[0].metrics().dev_writes;

        let mut fresh_fut = Box::pin(core.data_rebuild_step(u64::MAX));
        assert!(poll_once(fresh_fut.as_mut()).is_pending());

        // Unblock survivor read: stale_fut MUST see generation mismatch, return
        // Cancelled, leave spare2 untouched (0 writes), keep Data(0) Rebuilding
        // at cursor 0, and preserve run #2's retained buffers.
        data_devs[1].gate_reads.set(false);
        match poll_once(stale_fut.as_mut()) {
            std::task::Poll::Ready(Err(ArrayError::Cancelled)) => {}
            other => panic!("expected Cancelled from stale rebuild, got {other:?}"),
        }
        assert_eq!(core.data[0].health(), DiskHealth::Rebuilding);
        assert_eq!(
            core.data[0].metrics().dev_writes,
            spare2_writes_before,
            "cancelled rebuild must not write into restarted rebuild's spare"
        );
        assert_eq!(core.data_rebuild_report().unwrap().progress.cursor, 0);
        assert_eq!(
            core.data_rebuild
                .with_bufs(MemberCodewordBufs::buf_ptrs)
                .unwrap(),
            run2_buf_ptrs,
            "cancelled rebuild drop must not clobber restarted rebuild's buffers"
        );

        // Fresh rebuild #2 acquires step_lock and completes cleanly to Healthy.
        let done = match poll_once(fresh_fut.as_mut()) {
            std::task::Poll::Ready(Ok(r)) => r,
            other => panic!("expected Ready(Ok) from fresh rebuild, got {other:?}"),
        };
        assert!(done.progress.done);
        assert_eq!(done.progress.cursor, 32 * 1024);
        assert_eq!(core.data[0].health(), DiskHealth::Healthy);
        assert!(!core.data_rebuild.is_active());

        let mut r0 = AlignedBuf::new(4096);
        smol::block_on(core.read(0, 0, &mut r0)).unwrap();
        assert_eq!(r0.as_slice(), &[0xA5; 4096]);
    }

    #[test]
    fn degraded_while_waiting_on_step_lock_does_not_install_phantom_consistency_sweep() {
        // 1. Scrub: waiter passes pre-lock health check and parks on step_lock;
        //    in-flight run cancels and a disk fails before waiter acquires lock.
        let (core, data_devs, _parity_devs) = make_gated_array(2, 1);
        smol::block_on(core.settle()).unwrap();

        data_devs[0].gate_reads.set(true);
        let mut fut1 = Box::pin(core.scrub_step(u64::MAX));
        assert!(poll_once(fut1.as_mut()).is_pending());

        let mut waiter = Box::pin(core.scrub_step(4096));
        assert!(poll_once(waiter.as_mut()).is_pending());

        assert!(core.cancel_scrub().is_some());
        core.fail_disk(DiskRef::Data(1));
        data_devs[0].gate_reads.set(false);
        assert!(matches!(
            poll_once(fut1.as_mut()),
            std::task::Poll::Ready(Err(ArrayError::Cancelled))
        ));

        assert!(matches!(
            poll_once(waiter.as_mut()),
            std::task::Poll::Ready(Err(ArrayError::Geometry("scrub requires a healthy array")))
        ));
        assert!(
            core.scrub_report().is_none() && !core.scrub.is_active(),
            "degraded waiter must not install a phantom active scrub"
        );

        // 2. Verify: waiter parks on step_lock while run 1 completes normally,
        //    then a disk fails before waiter polls again.
        let (core2, data_devs2, _parity_devs2) = make_gated_array(2, 1);
        smol::block_on(core2.settle()).unwrap();

        data_devs2[0].gate_reads.set(true);
        let mut v1 = Box::pin(core2.verify_step(u64::MAX));
        assert!(poll_once(v1.as_mut()).is_pending());

        let mut v_waiter = Box::pin(core2.verify_step(4096));
        assert!(poll_once(v_waiter.as_mut()).is_pending());

        data_devs2[0].gate_reads.set(false);
        let rep1 = match poll_once(v1.as_mut()) {
            std::task::Poll::Ready(Ok(r)) => r,
            other => panic!("expected v1 completion, got {other:?}"),
        };
        assert!(rep1.progress.done);
        assert!(!core2.verify.is_active());

        core2.fail_disk(DiskRef::Data(1));
        assert!(matches!(
            poll_once(v_waiter.as_mut()),
            std::task::Poll::Ready(Err(ArrayError::Geometry(
                "verify requires at least missing_data + 1 healthy parity disks"
            )))
        ));
        assert!(
            core2.verify_report().is_none() && !core2.verify.is_active(),
            "degraded waiter must not install a phantom active verify"
        );
    }

    /// `BlockDev` holding a sentinel `Rc<()>` so `ArrayCore` handle-drop tests
    /// prove exact `Rc::strong_count == 1` release on every parity transition.
    struct RcTrackedDev {
        inner: MemDev,
        _token: Rc<()>,
    }

    impl RcTrackedDev {
        fn new(len: usize, align: u32) -> (Self, Rc<()>, MemDev) {
            let token = Rc::new(());
            let inner = MemDev::with_align(len, align);
            let dev = Self {
                inner: inner.clone(),
                _token: Rc::clone(&token),
            };
            (dev, token, inner)
        }
    }

    impl BlockDev for RcTrackedDev {
        fn len_bytes(&self) -> u64 {
            self.inner.len_bytes()
        }
        fn io_align(&self) -> u32 {
            self.inner.io_align()
        }
        async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
            self.inner.read_at(off, buf).await
        }
        async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
            self.inner.write_at(off, buf).await
        }
        async fn flush(&self) -> DevResult<()> {
            self.inner.flush().await
        }
    }

    #[test]
    fn parity_fail_absent_and_cancel_drop_handles_to_rc_strong_count_1() {
        let disk_len = 32 * 1024usize;
        let layout = ArrayLayout::new(8192, 2, 2).unwrap();
        let params = IntentParams::new([0x42; 16], [0x51; 16], 8192, 4);
        let ilen = params.device_len_required() as usize;

        let (d0, _, _) = RcTrackedDev::new(disk_len, 4096);
        let (d1, _, _) = RcTrackedDev::new(disk_len, 4096);
        let (p0, p0_tok, _p0_mem) = RcTrackedDev::new(disk_len, 4096);
        let (i0, i0_tok, _i0_mem) = RcTrackedDev::new(ilen, 4096);
        let (p1, p1_tok, p1_mem) = RcTrackedDev::new(disk_len, 4096);
        let (i1, i1_tok, _i1_mem) = RcTrackedDev::new(ilen, 4096);

        let log0 = smol::block_on(IntentLog::create(i0, params.clone())).unwrap();
        let log1 = smol::block_on(IntentLog::create(i1, params.clone())).unwrap();

        let core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            dense_data(vec![d0, d1]),
            dense_parity(vec![p0, p1], vec![log0, log1]),
        )
        .unwrap();

        assert_eq!(Rc::strong_count(&p0_tok), 2);
        assert_eq!(Rc::strong_count(&i0_tok), 2);
        assert_eq!(Rc::strong_count(&p1_tok), 2);
        assert_eq!(Rc::strong_count(&i1_tok), 2);

        // 1. Administrative fail_disk drops both parity dev and intent to Rc::strong_count == 1.
        core.fail_disk(DiskRef::Parity(0));
        assert_eq!(Rc::strong_count(&p0_tok), 1);
        assert_eq!(Rc::strong_count(&i0_tok), 1);

        // 2. Replace Parity(0) then cancel_parity_sync drops both spare handles to Rc::strong_count == 1.
        let (sp_dev, sp_dev_tok, _) = RcTrackedDev::new(disk_len, 4096);
        let (sp_i, sp_i_tok, _) = RcTrackedDev::new(ilen, 4096);
        let sp_log = smol::block_on(IntentLog::create(sp_i, params.clone())).unwrap();
        core.replace_parity_disk(0, sp_dev, sp_log).unwrap();
        assert_eq!(Rc::strong_count(&sp_dev_tok), 2);
        assert_eq!(Rc::strong_count(&sp_i_tok), 2);
        assert!(core.cancel_parity_sync().is_some());
        assert_eq!(Rc::strong_count(&sp_dev_tok), 1);
        assert_eq!(Rc::strong_count(&sp_i_tok), 1);

        // 3. Replace Parity(0) then mark_absent drops both spare handles to Rc::strong_count == 1.
        let (sp2_dev, sp2_dev_tok, _) = RcTrackedDev::new(disk_len, 4096);
        let (sp2_i, sp2_i_tok, _) = RcTrackedDev::new(ilen, 4096);
        let sp2_log = smol::block_on(IntentLog::create(sp2_i, params.clone())).unwrap();
        core.replace_parity_disk(0, sp2_dev, sp2_log).unwrap();
        core.mark_absent(DiskRef::Parity(0));
        assert_eq!(Rc::strong_count(&sp2_dev_tok), 1);
        assert_eq!(Rc::strong_count(&sp2_i_tok), 1);

        // 4. Fatal payload write error on Parity(1) drops both handles to Rc::strong_count == 1.
        p1_mem.set_fail_write(Some(DevError::Io {
            errno: 5,
            transient: false,
        }));
        let mut wbuf = AlignedBuf::new(4096);
        wbuf.as_mut_slice().fill(0x7E);
        smol::block_on(core.write(0, 0, &wbuf)).unwrap();
        assert_eq!(Rc::strong_count(&p1_tok), 1);
        assert_eq!(Rc::strong_count(&i1_tok), 1);
        assert_eq!(core.parity[1].health(), DiskHealth::Failed);

        // 5. Fatal OnDisk intent write error on a fresh spare drops both handles to Rc::strong_count == 1.
        let (sp3_dev, sp3_dev_tok, _) = RcTrackedDev::new(disk_len, 4096);
        let (sp3_i, sp3_i_tok, sp3_i_mem) = RcTrackedDev::new(ilen, 4096);
        let sp3_log = smol::block_on(IntentLog::create(sp3_i, params)).unwrap();
        core.replace_parity_disk(1, sp3_dev, sp3_log).unwrap();
        assert_eq!(Rc::strong_count(&sp3_dev_tok), 2);
        assert_eq!(Rc::strong_count(&sp3_i_tok), 2);
        sp3_i_mem.set_fail_write(Some(DevError::Io {
            errno: 5,
            transient: false,
        }));
        smol::block_on(core.write(0, 8192, &wbuf)).unwrap();
        assert_eq!(Rc::strong_count(&sp3_dev_tok), 1);
        assert_eq!(Rc::strong_count(&sp3_i_tok), 1);
        assert_eq!(core.parity[1].health(), DiskHealth::Failed);
    }

    #[test]
    fn degraded_512b_boot_with_persisted_4k_io_align_rebuilds_4k_tail_stripe() {
        // Regression test:
        // Pool has persisted io_align = 4096, 64 KiB regions.
        // - Data(0): 512 B logical sector, ragged length = 64 KiB + 512 B (NOT 4 KiB aligned!)
        // - Data(1): 4096 B (4Kn), length = 64 KiB + 4096 B
        // - Parity(0): 512 B logical sector, length = 64 KiB + 4096 B (aligned parity_cover)
        //
        // Step 1: Populate full healthy array, writing into the tail stripe on both disks.
        let base_off = 65536u64;
        let region = 65536u64;
        let d0_len = base_off + 512;
        let d1_len = base_off + 4096;
        let p0_len = base_off + 4096;
        let layout = ArrayLayout::new(region, 2, 1).unwrap();
        let params = IntentParams::new([0x42; 16], [0x51; 16], region, 2);
        let ilen = params.device_len_required() as usize;

        let d0 = MemDev::with_align(d0_len as usize, 512);
        let d1 = MemDev::with_align(d1_len as usize, 4096);
        let p0 = MemDev::with_align(p0_len as usize, 512);
        let i0 = MemDev::with_align(ilen, 512);
        let log0 = smol::block_on(IntentLog::create(i0.clone(), params.clone())).unwrap();

        let core0 = ArrayCore::new(
            layout,
            4096,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: d0.clone(),
                },
                DataMemberInit::Healthy {
                    slot: DataSlot::new(1).unwrap(),
                    dev: d1,
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: p0.clone(),
                intent: log0,
            }],
        )
        .unwrap();
        assert_eq!(core0.parity_cover(), base_off + 4096);
        assert_eq!(core0.vdev_io_align(0), Some(4096));
        assert_eq!(core0.vdev_io_align(1), Some(4096));

        // 512 B guest write is rejected because exported vdev_io_align is the
        // pool's persisted 4096 B io_align (F-3 Option 3A).
        let mut tail_512 = AlignedBuf::new(512);
        tail_512.as_mut_slice().fill(0xAB);
        assert!(matches!(
            smol::block_on(core0.write(0, base_off, &tail_512)),
            Err(ArrayError::InvalidRequest)
        ));

        let mut head_d0 = AlignedBuf::new(4096);
        head_d0.as_mut_slice().fill(0xAB);
        let mut tail_d1 = AlignedBuf::new(4096);
        tail_d1.as_mut_slice().fill(0xCD);
        smol::block_on(core0.write(0, 0, &head_d0)).unwrap();
        smol::block_on(core0.write(1, base_off, &tail_d1)).unwrap();
        smol::block_on(core0.settle()).unwrap();

        // Step 2: Degraded boot where ONLY 512 B disks (d0 and p0) are present;
        // d1 (4Kn) is Absent. Even though every present disk has io_align=512,
        // persisted io_align=4096 keeps parity_cover = 64 KiB + 4096 B and
        // vdev_io_align invariant at 4096 B!
        let reopened_log = smol::block_on(IntentLog::open(i0)).unwrap();
        let deg = ArrayCore::new(
            layout,
            4096,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: d0.clone(),
                },
                DataMemberInit::Absent {
                    slot: DataSlot::new(1).unwrap(),
                    len_bytes: d1_len,
                    io_align: 4096,
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: p0.clone(),
                intent: reopened_log,
            }],
        )
        .unwrap();
        assert_eq!(deg.io_align(), 4096);
        assert_eq!(deg.parity_cover(), base_off + 4096);
        assert_eq!(deg.vdev_io_align(0), Some(4096));
        assert_eq!(deg.vdev_io_align(1), Some(4096));

        // Step 3: Replace absent d1 with a 4Kn spare -> tail rebuild writes
        // 4096 bytes cleanly and restores exact 0xCD payload without InvalidRange!
        let d1_spare = MemDev::with_align(d1_len as usize, 4096);
        deg.replace_data_disk(1, d1_spare).unwrap();
        let rb_d1 = smol::block_on(deg.data_rebuild_step(u64::MAX)).unwrap();
        assert!(rb_d1.progress.done);
        assert_eq!(deg.data[1].health(), DiskHealth::Healthy);

        let mut read_d1_tail = AlignedBuf::new(4096);
        smol::block_on(deg.read(1, base_off, &mut read_d1_tail)).unwrap();
        assert_eq!(read_d1_tail.as_slice(), &[0xCD; 4096]);

        // Step 4: Now fail 512 B p0 and replace it with a 4Kn parity spare!
        // Because parity_cover remained 64 KiB + 4096 B (never shrunk to +512 B),
        // parity sync writes the full 4096 B tail cleanly to the 4Kn spare.
        deg.fail_disk(DiskRef::Parity(0));
        let p0_4k_spare = MemDev::with_align(p0_len as usize, 4096);
        let i0_4k = MemDev::with_align(ilen, 4096);
        let p0_log = smol::block_on(IntentLog::create(i0_4k, params.clone())).unwrap();
        deg.replace_parity_disk(0, p0_4k_spare, p0_log).unwrap();
        assert_eq!(deg.vdev_io_align(0), Some(4096));
        assert_eq!(deg.vdev_io_align(1), Some(4096));
        let rb_p0 = smol::block_on(deg.parity_sync_step(u64::MAX)).unwrap();
        assert!(rb_p0.progress.done);
        assert_eq!(deg.parity[0].health(), DiskHealth::Healthy);

        let ver = smol::block_on(deg.verify_step(u64::MAX)).unwrap();
        assert!(ver.progress.done);
        assert_eq!(ver.mismatched_bytes, 0);

        // Step 5: A 512 B-only array (io_align = 512) exports 512 B alignment,
        // accepts 512 B tail writes, and cleanly rejects a 4Kn spare at replace_data_disk.
        let i_512 = MemDev::with_align(ilen, 512);
        let log_512 = smol::block_on(IntentLog::create(i_512, params)).unwrap();
        let array_512 = ArrayCore::new(
            ArrayLayout::new(region, 1, 1).unwrap(),
            512,
            vec![DataMemberInit::Healthy {
                slot: DataSlot::new(0).unwrap(),
                dev: d0,
            }],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: p0,
                intent: log_512,
            }],
        )
        .unwrap();
        assert_eq!(array_512.parity_cover(), d0_len);
        assert_eq!(array_512.vdev_io_align(0), Some(512));
        smol::block_on(array_512.write(0, base_off, &tail_512)).unwrap();
        array_512.fail_disk(DiskRef::Data(0));
        let err = array_512
            .replace_data_disk(0, MemDev::with_align((base_off + 4096) as usize, 4096))
            .unwrap_err();
        assert!(
            matches!(
                err,
                ArrayError::Geometry("replacement device io_align exceeds array io_align")
            ),
            "unexpected error: {err:?}"
        );

        // Step 6: Live member whose length is not aligned to its own io_align
        // (e.g. 512-ragged 4Kn device) is rejected at ArrayCore::new and
        // replace_disk_at_cursor, preventing unaligned O_DIRECT tail reads.
        struct RaggedLenDev {
            inner: MemDev,
            len: u64,
            align: u32,
        }
        impl BlockDev for RaggedLenDev {
            fn len_bytes(&self) -> u64 {
                self.len
            }
            fn io_align(&self) -> u32 {
                self.align
            }
            async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
                self.inner.read_at(off, buf).await
            }
            async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
                self.inner.write_at(off, buf).await
            }
            async fn flush(&self) -> DevResult<()> {
                self.inner.flush().await
            }
        }
        let bad_4k_data = RaggedLenDev {
            inner: MemDev::with_align((base_off + 4096) as usize, 4096),
            len: base_off + 512,
            align: 4096,
        };
        let p0_wrapped = RaggedLenDev {
            inner: MemDev::with_align(p0_len as usize, 4096),
            len: p0_len,
            align: 4096,
        };
        let i_bad = RaggedLenDev {
            inner: MemDev::with_align(ilen, 4096),
            len: ilen as u64,
            align: 4096,
        };
        let log_bad = smol::block_on(IntentLog::create(
            i_bad,
            IntentParams::new([0x42; 16], [0x51; 16], region, 2),
        ))
        .unwrap();
        let bad_err = ArrayCore::new(
            ArrayLayout::new(region, 1, 1).unwrap(),
            4096,
            vec![DataMemberInit::Healthy {
                slot: DataSlot::new(0).unwrap(),
                dev: bad_4k_data,
            }],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: p0_wrapped,
                intent: log_bad,
            }],
        )
        .err()
        .expect("unaligned 4Kn live member must be rejected");
        assert!(
            matches!(
                bad_err,
                ArrayError::Geometry("member length is zero or not aligned to member io_align")
            ),
            "unexpected unaligned 4Kn member error: {bad_err:?}"
        );

        // Replacing a 512-ragged data disk in a 4Kn-aligned array with a 4Kn spare
        // is also rejected because the fixed logical vdev length is not 4Kn-aligned.
        deg.fail_disk(DiskRef::Data(0));
        let ragged_replace_err = deg
            .replace_data_disk(0, MemDev::with_align((base_off + 4096) as usize, 4096))
            .unwrap_err();
        assert!(
            matches!(
                ragged_replace_err,
                ArrayError::Geometry("data member length is not aligned to replacement io_align")
            ),
            "unexpected ragged data 4Kn replace error: {ragged_replace_err:?}"
        );
    }

    #[test]
    fn interrupted_recovery_blocks_settle_and_clear_idle_preserving_dirty_and_unclean() {
        // F-2 / F-13a regression test: while crash recovery is active (paused
        // mid-sweep or after a transient step error), `settle()` and
        // `clear_idle()` MUST refuse with `Geometry("recovery in progress")`
        // and leave unvisited dirty regions untouched with `!was_clean_shutdown()`.
        let (core, d0) = make_array(2, 1);
        smol::block_on(core.settle()).unwrap();

        let mut w = AlignedBuf::new(4096);
        w.as_mut_slice().fill(0x5A);
        for r in 0..4u64 {
            smol::block_on(core.write(0, r * 8192, &w)).unwrap();
        }
        assert_eq!(core.dirty_region_union().count_ones(), 4);
        assert!(!core.parity[0].was_clean_shutdown());

        // 1. Mid-recovery pause after 1 of 4 regions: `recovery` is active.
        let step1 = smol::block_on(core.recover_step(1)).unwrap();
        assert!(!step1.progress.done);
        assert!(core.recovery.is_active());

        assert!(matches!(
            smol::block_on(core.settle()),
            Err(ArrayError::Geometry("recovery in progress"))
        ));
        assert!(matches!(
            smol::block_on(core.clear_idle(100_000, 0)),
            Err(ArrayError::Geometry("recovery in progress"))
        ));
        assert_eq!(core.dirty_region_union().count_ones(), 4);
        assert!(!core.parity[0].was_clean_shutdown());

        // 2. Transient read error interrupts `recover_step`, leaving recovery active.
        d0.fail_read.set(Some(DevError::Io {
            errno: 5,
            transient: true,
        }));
        assert!(matches!(
            smol::block_on(core.recover_step(1)),
            Err(ArrayError::Dev(DevError::Io {
                transient: true,
                ..
            }))
        ));
        assert!(core.recovery.is_active());

        assert!(matches!(
            smol::block_on(core.settle()),
            Err(ArrayError::Geometry("recovery in progress"))
        ));
        assert!(matches!(
            smol::block_on(core.clear_idle(200_000, 0)),
            Err(ArrayError::Geometry("recovery in progress"))
        ));
        assert_eq!(core.dirty_region_union().count_ones(), 4);
        assert!(!core.parity[0].was_clean_shutdown());

        // 3. Clearing the fault lets recovery finish cleanly; settle/clear_idle work again.
        d0.fail_read.set(None);
        let done = smol::block_on(core.recover()).unwrap();
        assert!(done.progress.done);
        assert!(!core.recovery.is_active());
        assert_eq!(core.dirty_region_union().count_ones(), 0);
        assert!(core.parity[0].was_clean_shutdown());
        assert_eq!(smol::block_on(core.clear_idle(300_000, 0)).unwrap(), 0);
        smol::block_on(core.settle()).unwrap();
    }

    /// `MemDev` wrapper that fails the Nth `write_at` call after a countdown
    /// with a configurable error (used to inject transient rollback write faults).
    #[derive(Clone)]
    struct CountdownWriteDev {
        inner: MemDev,
        fail_after_writes: Rc<Cell<Option<(u32, DevError)>>>,
    }

    impl CountdownWriteDev {
        fn new(len: usize) -> Self {
            Self {
                inner: MemDev::with_align(len, 4096),
                fail_after_writes: Rc::new(Cell::new(None)),
            }
        }

        fn arm_write_fail(&self, skip_writes: u32, err: DevError) {
            self.fail_after_writes.set(Some((skip_writes, err)));
        }
    }

    impl BlockDev for CountdownWriteDev {
        fn len_bytes(&self) -> u64 {
            self.inner.len_bytes()
        }
        fn io_align(&self) -> u32 {
            self.inner.io_align()
        }
        async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
            self.inner.read_at(off, buf).await
        }
        async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
            if let Some((skip, err)) = self.fail_after_writes.get() {
                if skip == 0 {
                    self.fail_after_writes.set(None);
                    return Err(err);
                }
                self.fail_after_writes.set(Some((skip - 1, err)));
            }
            self.inner.write_at(off, buf).await
        }
        async fn flush(&self) -> DevResult<()> {
            self.inner.flush().await
        }
    }

    #[test]
    fn transient_rollback_write_failure_marks_affected_disk_failed() {
        // F-4 / F-13b regression test: if a guest write hits a transient error
        // on Parity(1) and the subsequent rollback write fails transiently on
        // Data(0) or Parity(0), that member MUST be marked Failed rather than
        // staying Healthy with silent data/parity mismatch.
        let disk_len = 32 * 1024usize;
        let layout = ArrayLayout::new(8192, 2, 2).unwrap();
        let params = IntentParams::new([0x42; 16], [0x51; 16], 8192, 4);
        let ilen = params.device_len_required() as usize;
        let transient_io = DevError::Io {
            errno: 5,
            transient: true,
        };

        let make_p2 = || {
            let d0 = CountdownWriteDev::new(disk_len);
            let d1 = CountdownWriteDev::new(disk_len);
            let p0 = CountdownWriteDev::new(disk_len);
            let p1 = CountdownWriteDev::new(disk_len);
            let i0 = CountdownWriteDev::new(ilen);
            let i1 = CountdownWriteDev::new(ilen);
            let log0 = smol::block_on(IntentLog::create(i0, params.clone())).unwrap();
            let log1 = smol::block_on(IntentLog::create(i1, params.clone())).unwrap();
            let core = ArrayCore::new(
                layout,
                DEFAULT_IO_ALIGN,
                dense_data(vec![d0.clone(), d1.clone()]),
                dense_parity(vec![p0.clone(), p1.clone()], vec![log0, log1]),
            )
            .unwrap();
            let mut w0 = AlignedBuf::new(4096);
            w0.as_mut_slice().fill(0x11);
            let mut w1 = AlignedBuf::new(4096);
            w1.as_mut_slice().fill(0x22);
            smol::block_on(core.write(0, 0, &w0)).unwrap();
            smol::block_on(core.write(1, 0, &w1)).unwrap();
            smol::block_on(core.settle()).unwrap();
            (core, d0, p0, p1)
        };

        let mut new_data = AlignedBuf::new(4096);
        new_data.as_mut_slice().fill(0x99);

        // Subcase A: Data(0) rollback write fails transiently -> Data(0) becomes Failed;
        // Parity(0) rolls back cleanly so degraded read of Data(0) reconstructs 0x11.
        let (core_a, d0_a, _p0_a, p1_a) = make_p2();
        p1_a.arm_write_fail(0, transient_io);
        d0_a.arm_write_fail(1, transient_io); // 1st write succeeds (new data), 2nd fails (rollback)
        assert!(matches!(
            smol::block_on(core_a.write(0, 0, &new_data)),
            Err(ArrayError::Dev(DevError::Io {
                transient: true,
                ..
            }))
        ));
        assert_eq!(core_a.data[0].health(), DiskHealth::Failed);
        assert!(!core_a.data[0].has_dev());
        assert_eq!(core_a.parity[0].health(), DiskHealth::Healthy);
        assert_eq!(core_a.parity[1].health(), DiskHealth::Healthy);
        assert!(core_a.dirty.borrow().is_unsettled(0));

        let mut r0 = AlignedBuf::new(4096);
        smol::block_on(core_a.read(0, 0, &mut r0)).unwrap();
        assert_eq!(r0.as_slice(), &[0x11; 4096]);

        // Subcase B: Parity(0) rollback write fails transiently -> Parity(0) becomes Failed
        // (and drops handles); Data(0) rolls back cleanly and stays Healthy.
        let (core_b, _d0_b, p0_b, p1_b) = make_p2();
        p1_b.arm_write_fail(0, transient_io);
        p0_b.arm_write_fail(1, transient_io); // 1st write succeeds (new parity), 2nd fails (rollback)
        assert!(matches!(
            smol::block_on(core_b.write(0, 0, &new_data)),
            Err(ArrayError::Dev(DevError::Io {
                transient: true,
                ..
            }))
        ));
        assert_eq!(core_b.data[0].health(), DiskHealth::Healthy);
        assert_eq!(core_b.parity[0].health(), DiskHealth::Failed);
        assert!(!core_b.parity[0].has_dev() && !core_b.parity[0].has_intent());
        assert_eq!(core_b.parity[1].health(), DiskHealth::Healthy);
        assert!(core_b.dirty.borrow().is_unsettled(0));

        let mut r0_b = AlignedBuf::new(4096);
        smol::block_on(core_b.read(0, 0, &mut r0_b)).unwrap();
        assert_eq!(r0_b.as_slice(), &[0x11; 4096]);
    }

    #[test]
    fn vdev_io_align_invariant_across_healthy_degraded_and_4kn_replace() {
        // F-3 / F-13c regression test: even when every initial member is 512e,
        // a pool with persisted `io_align = 4096` exports 4096 across healthy
        // boot, degraded boot (Absent member), and 4Kn parity hot-replacement.
        let disk_len = 32 * 1024usize;
        let layout = ArrayLayout::new(8192, 2, 1).unwrap();
        let params = IntentParams::new([0x42; 16], [0x51; 16], 8192, 4);
        let ilen = params.device_len_required() as usize;

        let d0 = MemDev::with_align(disk_len, 512);
        let d1 = MemDev::with_align(disk_len, 512);
        let p0 = MemDev::with_align(disk_len, 512);
        let i0 = MemDev::with_align(ilen, 512);
        let log0 = smol::block_on(IntentLog::create(i0.clone(), params.clone())).unwrap();

        // 1. Healthy boot with all 512e disks: still exports persisted 4096.
        let healthy = ArrayCore::new(
            layout,
            4096,
            dense_data(vec![d0.clone(), d1.clone()]),
            dense_parity(vec![p0.clone()], vec![log0]),
        )
        .unwrap();
        assert_eq!(healthy.vdev_io_align(0), Some(4096));
        assert_eq!(healthy.vdev_io_align(1), Some(4096));
        assert_eq!(healthy.vdev_io_align(2), None);
        assert!(matches!(
            smol::block_on(healthy.write(0, 0, &AlignedBuf::new(512))),
            Err(ArrayError::InvalidRequest)
        ));
        let mut w = AlignedBuf::new(4096);
        w.as_mut_slice().fill(0x77);
        smol::block_on(healthy.write(0, 0, &w)).unwrap();
        smol::block_on(healthy.settle()).unwrap();

        // 2. Degraded boot with Data(1) Absent: alignment stays 4096 (no 512 -> 4096 jump).
        let reopened_log = smol::block_on(IntentLog::open(i0)).unwrap();
        let degraded = ArrayCore::new(
            layout,
            4096,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: d0,
                },
                DataMemberInit::Absent {
                    slot: DataSlot::new(1).unwrap(),
                    len_bytes: disk_len as u64,
                    io_align: 4096,
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: p0,
                intent: reopened_log,
            }],
        )
        .unwrap();
        assert_eq!(degraded.vdev_io_align(0), Some(4096));
        assert_eq!(degraded.vdev_io_align(1), Some(4096));

        // 3. Hot-replace 512e Parity(0) with a 4Kn spare: alignment remains 4096
        //    before, during, and after rebuild/sync.
        degraded.replace_data_disk(1, d1).unwrap();
        assert!(
            smol::block_on(degraded.data_rebuild_step(u64::MAX))
                .unwrap()
                .progress
                .done
        );
        degraded.fail_disk(DiskRef::Parity(0));
        let p0_4k = MemDev::with_align(disk_len, 4096);
        let i0_4k = MemDev::with_align(ilen, 4096);
        let p0_log = smol::block_on(IntentLog::create(i0_4k, params)).unwrap();
        degraded.replace_parity_disk(0, p0_4k, p0_log).unwrap();
        assert_eq!(degraded.vdev_io_align(0), Some(4096));
        assert_eq!(degraded.vdev_io_align(1), Some(4096));
        assert!(
            smol::block_on(degraded.parity_sync_step(u64::MAX))
                .unwrap()
                .progress
                .done
        );
        assert_eq!(degraded.vdev_io_align(0), Some(4096));
        assert_eq!(degraded.vdev_io_align(1), Some(4096));
    }

    #[test]
    fn write_parked_on_stripe_lock_reconstruct_writes_or_rejects_after_rebuilding_swap() {
        // 1. Parity covers Rebuilding Data(0) (P=2): parked write transitions
        //    to reconstruct-write (never reading zeroed spare for RMW), writes
        //    P & Q first, and updates the spare with `0xAA`.
        let (core, _d0) = make_array(3, 2);
        let mut init = AlignedBuf::new(4096);
        init.as_mut_slice().fill(0x55);
        smol::block_on(core.write(0, 0, &init)).unwrap();
        let mut d1_init = AlignedBuf::new(4096);
        d1_init.as_mut_slice().fill(0x11);
        smol::block_on(core.write(1, 0, &d1_init)).unwrap();

        let lock_guard = smol::block_on(core.locks.lock(0..1));
        let mut new_data = AlignedBuf::new(4096);
        new_data.as_mut_slice().fill(0xAA);
        let mut w_fut = Box::pin(core.write(0, 0, &new_data));
        assert!(poll_once(w_fut.as_mut()).is_pending());

        core.fail_disk(DiskRef::Data(0));
        let spare = MemDev::with_align(32 * 1024, 4096);
        core.replace_data_disk(0, spare.clone()).unwrap();
        drop(lock_guard);

        smol::block_on(w_fut).unwrap();
        // Spare received `0xAA` and degraded read reconstructs `0xAA` from P/Q + D1/D2.
        let mut spare_after = AlignedBuf::new(4096);
        smol::block_on(spare.read_at(0, &mut spare_after)).unwrap();
        assert_eq!(spare_after.as_slice(), &[0xAA; 4096]);
        let mut r0 = AlignedBuf::new(4096);
        smol::block_on(core.read(0, 0, &mut r0)).unwrap();
        assert_eq!(r0.as_slice(), &[0xAA; 4096]);

        // 2. When parity does NOT cover Rebuilding Data(0) (both P and Q failed),
        //    the parked write rejects with DevError::Dead and leaves spare untouched.
        let (core2, _) = make_array(3, 2);
        smol::block_on(core2.write(0, 0, &init)).unwrap();
        let lock_guard2 = smol::block_on(core2.locks.lock(0..1));
        let mut w_fut2 = Box::pin(core2.write(0, 0, &new_data));
        assert!(poll_once(w_fut2.as_mut()).is_pending());
        core2.fail_disk(DiskRef::Data(0));
        let spare2 = MemDev::with_align(32 * 1024, 4096);
        core2.replace_data_disk(0, spare2.clone()).unwrap();
        core2.fail_disk(DiskRef::Parity(0));
        core2.fail_disk(DiskRef::Parity(1));
        drop(lock_guard2);

        let err = smol::block_on(w_fut2).unwrap_err();
        assert!(matches!(err, ArrayError::Dev(DevError::Dead)), "{err:?}");
        let mut spare2_after = AlignedBuf::new(4096);
        smol::block_on(spare2.read_at(0, &mut spare2_after)).unwrap();
        assert!(spare2_after.as_slice().iter().all(|&b| b == 0));
    }

    #[test]
    fn degraded_read_parked_on_stripe_lock_survives_rebuilding_to_healthy_promotion() {
        let (core, _d0) = make_array(3, 2);
        let mut expected = AlignedBuf::new(4096);
        for (i, b) in expected.as_mut_slice().iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(31).wrapping_add(7);
        }
        smol::block_on(core.write(0, 0, &expected)).unwrap();

        // Fail Data(0) and replace with a spare, then rebuild the full disk.
        core.fail_disk(DiskRef::Data(0));
        let spare = MemDev::with_align(32 * 1024, 4096);
        core.replace_data_disk(0, spare).unwrap();

        // Hold block 0's lock so `read(0, 0, ...)` takes `degraded_read` and
        // parks before reconstructing.
        let lock_guard = smol::block_on(core.locks.lock(0..1));
        let mut out = AlignedBuf::new(4096);
        let mut r_fut = Box::pin(core.read(0, 0, &mut out));
        assert!(poll_once(r_fut.as_mut()).is_pending());

        // Promote Rebuilding -> Healthy after writing the rebuilt bytes to the
        // spare (simulating completion happening while the reader was parked on
        // the lock).
        smol::block_on(core.data[0].write_rebuilding(0, &expected)).unwrap();
        assert!(core.data[0].promote_rebuilding_to_healthy());
        drop(lock_guard);

        smol::block_on(r_fut).unwrap();
        assert_eq!(out.as_slice(), expected.as_slice());
    }

    #[test]
    fn scrub_step_parked_on_stripe_lock_aborts_on_fail_and_rebuilding_swap() {
        let (core, _d0) = make_array(3, 2);
        let mut init = AlignedBuf::new(4096);
        init.as_mut_slice().fill(0x3C);
        smol::block_on(core.write(0, 0, &init)).unwrap();
        let mut p_before = AlignedBuf::new(4096);
        let mut q_before = AlignedBuf::new(4096);
        smol::block_on(core.parity[0].as_healthy().unwrap().read(0, &mut p_before)).unwrap();
        smol::block_on(core.parity[1].as_healthy().unwrap().read(0, &mut q_before)).unwrap();

        let lock_guard = smol::block_on(core.locks.lock(0..1));
        let mut s_fut = Box::pin(core.scrub_step(4096));
        assert!(poll_once(s_fut.as_mut()).is_pending());

        core.fail_disk(DiskRef::Data(0));
        let spare = MemDev::with_align(32 * 1024, 4096);
        core.replace_data_disk(0, spare).unwrap();
        drop(lock_guard);

        let err = smol::block_on(s_fut).unwrap_err();
        assert!(
            matches!(err, ArrayError::Geometry("scrub requires a healthy array")),
            "{err:?}"
        );

        let mut p_after = AlignedBuf::new(4096);
        let mut q_after = AlignedBuf::new(4096);
        smol::block_on(core.parity[0].as_healthy().unwrap().read(0, &mut p_after)).unwrap();
        smol::block_on(core.parity[1].as_healthy().unwrap().read(0, &mut q_after)).unwrap();
        assert_eq!(p_after.as_slice(), p_before.as_slice());
        assert_eq!(q_after.as_slice(), q_before.as_slice());
    }

    #[test]
    fn set_now_ticks_stamps_writes_and_clear_idle_decoupled_from_range_lock() {
        let (core, _d0) = make_array(2, 1);
        smol::block_on(core.settle()).unwrap();

        // Advance logical clock via `set_now_ticks` before writing (without any
        // prior `clear_idle` call): the write is stamped at t=1000.
        core.set_now_ticks(1000);
        let mut w = AlignedBuf::new(4096);
        w.as_mut_slice().fill(0x42);
        smol::block_on(core.write(0, 0, &w)).unwrap();
        assert!(core.dirty_region_union().get(0));

        // At t=1050 with dwell=100, region 0 is NOT idle yet (1050 - 1000 < 100).
        assert_eq!(smol::block_on(core.clear_idle(1050, 100)).unwrap(), 0);
        assert!(core.dirty_region_union().get(0));

        // Hold a RangeLock inside region 0 (e.g. concurrent scrub/degraded_read):
        // decoupled `clear_idle` MUST STILL clear region 0 without blocking on `locks`!
        let _stripe_lock = smol::block_on(core.locks.lock(0..1));
        assert_eq!(smol::block_on(core.clear_idle(1100, 100)).unwrap(), 1);
        assert!(!core.dirty_region_union().get(0));
        drop(_stripe_lock);

        // Conversely, while `IdleClearGate` marks region 0 as clearing, a
        // guest write on region 0 parks before `mark_regions_dirty` and completes
        // cleanly once the clear guard drops.
        let clear_guard = core
            .idle_clear_gate
            .try_begin_clear(0)
            .expect("region 0 idle for clear");
        let mut w_fut = Box::pin(core.write(0, 0, &w));
        assert!(poll_once(w_fut.as_mut()).is_pending());
        assert!(
            !core.dirty_region_union().get(0),
            "parked write must not mark_regions_dirty while clearing[0] is active"
        );
        // Stripe lock is NOT held by the parked writer!
        assert_eq!(core.locks.locked_ranges(), 0);
        drop(clear_guard);
        smol::block_on(w_fut).unwrap();
        assert!(core.dirty_region_union().get(0));
    }

    #[test]
    fn retired_stats_keeps_array_stats_monotonic_across_data_and_parity_replace() {
        let (core, d0) = make_array(2, 2);
        let mut w = AlignedBuf::new(4096);
        w.as_mut_slice().fill(0x77);
        smol::block_on(core.write(0, 0, &w)).unwrap();

        // Inject a transient read error on Data(0) so read_errors > 0 and last_error is populated.
        let eagain = DevError::Io {
            errno: 11,
            transient: true,
        };
        d0.fail_read.set(Some(eagain));
        let mut rbuf = AlignedBuf::new(4096);
        let err = smol::block_on(core.read(0, 0, &mut rbuf)).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(e) if e == eagain),
            "expected {eagain:?}, got {err:?}"
        );
        d0.fail_read.set(None);

        // Fail and replace Data(0).
        core.fail_disk(DiskRef::Data(0));
        let d0_before = core.data[0].metrics();
        assert!(d0_before.dev_writes > 0);
        assert_eq!(d0_before.read_errors, 1);
        assert_eq!(d0_before.failed, 1);
        assert!(d0_before.last_error.is_some());
        let stats_before_data_replace = core.stats();

        core.replace_data_disk(0, MemDev::with_align(32 * 1024, 4096))
            .unwrap();
        let d0_after = core.data[0].metrics();
        assert_eq!(d0_after.dev_reads, 0);
        assert_eq!(d0_after.dev_writes, 0);
        assert_eq!(d0_after.read_errors, 0);
        assert_eq!(d0_after.failed, 0);
        assert_eq!(d0_after.last_error, None);
        assert_eq!(d0_after.guest_reads, d0_before.guest_reads);
        assert_eq!(d0_after.guest_writes, d0_before.guest_writes);
        assert_eq!(core.stats(), stats_before_data_replace);
        assert!(
            smol::block_on(core.data_rebuild_step(u64::MAX))
                .unwrap()
                .progress
                .done
        );

        // Fail and replace Parity(0): intent_* and dev_* are archived into retired_stats.
        core.fail_disk(DiskRef::Parity(0));
        let p0_before = core.parity[0].metrics();
        assert!(p0_before.intent_writes > 0);
        assert!(p0_before.intent_write_bytes > 0);
        assert_eq!(
            p0_before.intent_bytes,
            p0_before.intent_read_bytes + p0_before.intent_write_bytes
        );
        assert_eq!(p0_before.failed, 1);
        let stats_before_parity_replace = core.stats();

        let params = IntentParams::new([0x42; 16], [0x51; 16], 8192, 4);
        let p_spare = MemDev::with_align(32 * 1024, 4096);
        let i_spare = MemDev::with_align(params.device_len_required() as usize, 4096);
        let log = smol::block_on(IntentLog::create(i_spare, params)).unwrap();
        core.replace_parity_disk(0, p_spare, log).unwrap();

        let p0_after = core.parity[0].metrics();
        assert_eq!(p0_after.dev_reads, 0);
        assert_eq!(p0_after.dev_writes, 0);
        assert_eq!(p0_after.intent_reads, 0);
        assert_eq!(p0_after.intent_writes, 0);
        assert_eq!(p0_after.intent_bytes, 0);
        assert_eq!(p0_after.intent_read_bytes, 0);
        assert_eq!(p0_after.intent_write_bytes, 0);
        assert_eq!(p0_after.failed, 0);
        assert_eq!(core.stats(), stats_before_parity_replace);
        assert_eq!(core.stats().disks_failed, 2);
    }

    #[test]
    fn recover_step_bytes_reports_live_progress_and_preserves_unrecoverable_unsettled() {
        // 2D+1P array with 4 KiB io_align, 16 KiB regions, 32 KiB disks.
        let disk_len = 32 * 1024usize;
        let layout = ArrayLayout::new(16384, 2, 1).unwrap();
        let params = IntentParams::new([0x42; 16], [0x51; 16], 16384, 2);
        let ilen = params.device_len_required() as usize;

        let d0 = MemDev::with_align(disk_len, 4096);
        let d1 = MemDev::with_align(disk_len, 4096);
        let p0 = MemDev::with_align(disk_len, 4096);
        let i0 = MemDev::with_align(ilen, 4096);
        let log0 = smol::block_on(IntentLog::create(i0, params)).unwrap();
        let core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            dense_data(vec![d0.clone(), d1.clone()]),
            dense_parity(vec![p0.clone()], vec![log0]),
        )
        .unwrap();

        // Dirty BOTH regions (32 KiB total).
        let mut w = AlignedBuf::new(4096);
        w.as_mut_slice().fill(0x55);
        smol::block_on(core.write(0, 0, &w)).unwrap();
        smol::block_on(core.write(0, 16384, &w)).unwrap();

        // Plan call with 0 bytes reports exact total_bytes without completing.
        let plan = smol::block_on(core.recover_step_bytes(0)).unwrap();
        assert!(!plan.progress.done);
        assert_eq!(plan.progress.cursor, 0);
        assert_eq!(plan.progress.total, 2);
        assert_eq!(plan.total_bytes, 32768);
        assert_eq!(plan.bytes_rewritten, 0);

        // Step 8 KiB: halfway through region 0 -> live bytes_rewritten == 8192,
        // region cursor still 0.
        let s1 = smol::block_on(core.recover_step_bytes(8192)).unwrap();
        assert!(!s1.progress.done);
        assert_eq!(s1.progress.cursor, 0);
        assert_eq!(s1.bytes_rewritten, 8192);
        assert_eq!(s1.total_bytes, 32768);
        assert_eq!(core.recovery_report(), Some(s1));

        // Inject a transient read error on the next chunk: retry must resume
        // at offset 8192 without double-counting bytes 0..8192.
        let eio_transient = DevError::Io {
            errno: 5,
            transient: true,
        };
        d0.fail_read.set(Some(eio_transient));
        let err = smol::block_on(core.recover_step_bytes(8192)).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(e) if e == eio_transient),
            "expected {eio_transient:?}, got {err:?}"
        );
        d0.fail_read.set(None);
        assert_eq!(core.recovery_report(), Some(s1));

        // Step 12 KiB: finishes region 0 (+8 KiB -> cursor=1) and does
        // first 4 KiB of region 1 (bytes_rewritten=20480).
        let s2 = smol::block_on(core.recover_step_bytes(12288)).unwrap();
        assert!(!s2.progress.done);
        assert_eq!(s2.progress.cursor, 1);
        assert_eq!(s2.bytes_rewritten, 20480);
        assert_eq!(s2.total_bytes, 32768);

        // Finish remaining 12 KiB via recover_step_bytes.
        let s3 = smol::block_on(core.recover_step_bytes(u64::MAX)).unwrap();
        assert!(s3.progress.done);
        assert_eq!(s3.progress.cursor, 2);
        assert_eq!(s3.bytes_rewritten, 32768);
        assert_eq!(s3.total_bytes, 32768);
        assert!(core.dirty_region_union().is_empty());
        assert!(core.parity[0].was_clean_shutdown());

        // Part B: Unrecoverable span in batch 1 of a region MUST pin that
        // region unsettled and prevent clearing its dirty bit even when batch 2
        // completes the rest of the region cleanly!
        // Build a ragged 2D+1P array where Data(0)=16 KiB (region 0 full) and
        // Data(1)=8 KiB (first half of region 0); both Data(0) and Data(1)
        // are Absent -> [0..8 KiB) has 2 missing shards (> P=1 -> unrecoverable!),
        // while [8 KiB..16 KiB) only has Data(0) missing (Data(1) zero-extends -> recoverable!).
        let params_b = IntentParams::new([0x43; 16], [0x52; 16], 16384, 1);
        let p0_b = MemDev::with_align(16384, 4096);
        let i0_b = MemDev::with_align(params_b.device_len_required() as usize, 4096);
        let log_b = smol::block_on(IntentLog::create(i0_b, params_b)).unwrap();
        smol::block_on(log_b.mark_dirty(0..1)).unwrap();
        let deg = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            vec![
                DataMemberInit::Absent {
                    slot: DataSlot::new(0).unwrap(),
                    len_bytes: 16384,
                    io_align: 4096,
                },
                DataMemberInit::Absent {
                    slot: DataSlot::new(1).unwrap(),
                    len_bytes: 8192,
                    io_align: 4096,
                },
            ],
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: p0_b,
                intent: log_b,
            }],
        )
        .unwrap();

        // Batch 1 (8 KiB): [0..8 KiB) is unrecoverable!
        let b1 = smol::block_on(deg.recover_step_bytes(8192)).unwrap();
        assert!(!b1.progress.done);
        assert_eq!(b1.progress.cursor, 0);
        assert_eq!(b1.bytes_rewritten, 0);
        assert_eq!(b1.unrecoverable_bytes, 8192);
        assert_eq!(b1.total_bytes, 16384);

        // Batch 2 (8 KiB): [8 KiB..16 KiB) reconstructs cleanly, finishing region 0!
        // Because batch 1 recorded `region_unrecoverable = true`, region 0 MUST
        // stay pinned unsettled and dirty with `!was_clean_shutdown()`.
        let b2 = smol::block_on(deg.recover_step_bytes(8192)).unwrap();
        assert!(b2.progress.done);
        assert_eq!(b2.progress.cursor, 1);
        assert_eq!(b2.bytes_rewritten, 8192);
        assert_eq!(b2.unrecoverable_bytes, 8192);
        assert_eq!(b2.total_bytes, 16384);
        assert!(
            deg.dirty.borrow().is_unsettled(0),
            "unrecoverable span in earlier batch must keep region pinned unsettled"
        );
        assert!(
            deg.dirty_region_union().get(0),
            "dirty bit must NEVER be cleared on a region with an unrecoverable span"
        );
        assert!(!deg.parity[0].was_clean_shutdown());
    }

    #[test]
    fn wide_multi_wave_array_exceeding_data_io_batch_roundtrips_all_ops() {
        // Exercises N > DATA_IO_BATCH (19 data + 2 parity) so every chunked
        // wave loop in try_reconstruct_span_into, flush_all_writable, sweep,
        // recover, degraded_read, and rebuild spans multiple DATA_IO_BATCH waves.
        let n_data = DATA_IO_BATCH + 3;
        let (core, _) = make_array(n_data, 2);

        // Write unique patterns to disks in both wave 0 and wave 1 (incl. last disk).
        for v in [0usize, DATA_IO_BATCH - 1, DATA_IO_BATCH, n_data - 1] {
            let mut wbuf = AlignedBuf::new(4096);
            wbuf.as_mut_slice().fill((v as u8 + 1) ^ 0x5A);
            smol::block_on(core.write(v, 0, &wbuf)).unwrap();
        }
        smol::block_on(core.flush_all()).unwrap();

        // Verify & scrub across both waves.
        let ver = smol::block_on(core.verify_step(u64::MAX)).unwrap();
        assert!(ver.progress.done);
        assert_eq!(ver.mismatched_bytes, 0);

        let scr = smol::block_on(core.scrub_step(u64::MAX)).unwrap();
        assert!(scr.progress.done);
        assert_eq!(scr.repaired_parity, 0);

        // Recover across both waves (still dirty before settle).
        let rec = smol::block_on(core.recover()).unwrap();
        assert!(rec.progress.done);
        assert!(!rec.was_clean);

        // Fail one disk in wave 0 and one disk in wave 1 -> degraded_read both!
        core.fail_disk(DiskRef::Data(0));
        core.fail_disk(DiskRef::Data((n_data - 1) as u32));
        for v in [0usize, n_data - 1] {
            let mut rbuf = AlignedBuf::new(4096);
            smol::block_on(core.read(v, 0, &mut rbuf)).unwrap();
            assert_eq!(rbuf.as_slice(), &[(v as u8 + 1) ^ 0x5A; 4096]);
        }

        // Rebuild wave-1 disk and verify content + full verify_step after rebuilding wave-0 disk.
        let spare_hi = MemDev::with_align(32 * 1024, 4096);
        core.replace_data_disk(n_data - 1, spare_hi).unwrap();
        assert!(
            smol::block_on(core.data_rebuild_step(u64::MAX))
                .unwrap()
                .progress
                .done
        );

        let spare_lo = MemDev::with_align(32 * 1024, 4096);
        core.replace_data_disk(0, spare_lo).unwrap();
        assert!(
            smol::block_on(core.data_rebuild_step(u64::MAX))
                .unwrap()
                .progress
                .done
        );

        let ver2 = smol::block_on(core.verify_step(u64::MAX)).unwrap();
        assert!(ver2.progress.done);
        assert_eq!(ver2.mismatched_bytes, 0);
    }

    #[test]
    fn transition_generations_advance_monotonically_across_health_and_intent_edges() {
        let region = 8192u64;
        let disk_len = 32 * 1024u64;
        let region_count = disk_len / region;
        let layout = ArrayLayout::new(region, 2, 2).unwrap();
        let params = IntentParams::new([0x42; 16], [0x51; 16], region, region_count);
        let ilen = params.device_len_required() as usize;
        let intent0_dev = MemDev::new(ilen);
        let intent1_dev = MemDev::new(ilen);
        let core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            dense_data(vec![
                MemDev::with_align(disk_len as usize, 4096),
                MemDev::with_align(disk_len as usize, 4096),
            ]),
            dense_parity(
                vec![
                    MemDev::with_align(disk_len as usize, 4096),
                    MemDev::with_align(disk_len as usize, 4096),
                ],
                vec![
                    smol::block_on(IntentLog::create(intent0_dev.clone(), params.clone())).unwrap(),
                    smol::block_on(IntentLog::create(intent1_dev, params.clone())).unwrap(),
                ],
            ),
        )
        .unwrap();
        assert_eq!(core.health_transition_gen(), 0);
        assert_eq!(core.intent_degraded_gen(), 0);

        // 1. Fail data-0 (gen 0 -> 1); idempotent re-fail does NOT bump.
        core.fail_disk(DiskRef::Data(0));
        assert_eq!(core.health_transition_gen(), 1);
        core.fail_disk(DiskRef::Data(0));
        assert_eq!(core.health_transition_gen(), 1);

        // 2. Replace data-0 (Failed -> Rebuilding: gen 1 -> 2), then fail data-1 (gen 2 -> 3).
        let sp0 = MemDev::with_align(disk_len as usize, 4096);
        core.replace_data_disk_at_cursor(0, sp0, 0).unwrap();
        assert_eq!(core.health_transition_gen(), 2);
        assert_eq!(core.failed_disk_count(), 0);
        core.fail_disk(DiskRef::Data(1));
        assert_eq!(core.health_transition_gen(), 3);
        assert_eq!(core.failed_disk_count(), 1);

        // 3. Cancel data-0 rebuild (Rebuilding -> Failed: gen 3 -> 4).
        core.cancel_data_rebuild();
        assert_eq!(core.health_transition_gen(), 4);

        // 4. Rebuild data-0 to Healthy (install: 4 -> 5, promote: 5 -> 6).
        let sp0b = MemDev::with_align(disk_len as usize, 4096);
        core.replace_data_disk_at_cursor(0, sp0b, 0).unwrap();
        assert_eq!(core.health_transition_gen(), 5);
        assert!(
            smol::block_on(core.data_rebuild_step(u64::MAX))
                .unwrap()
                .progress
                .done
        );
        assert_eq!(core.health_transition_gen(), 6);

        // 5. External intent EIO on parity-0 bumps intent_degraded_gen (0 -> 1) without failing parity-0;
        //    replacing parity-0 clears intent_degraded and bumps intent_degraded_gen (1 -> 2).
        //    First settle/clear so the write issues a real intent-log write!
        smol::block_on(core.recover()).unwrap();
        smol::block_on(core.settle()).unwrap();
        core.set_parity_intent_location(
            0,
            IntentLocation::External,
            ExternalIntentErrorPolicy::DegradeIntent,
        );
        intent0_dev.set_fail_write(Some(DevError::Io {
            errno: 5,
            transient: false,
        }));
        let mut buf = AlignedBuf::new(4096);
        buf.as_mut_slice().fill(0x33);
        smol::block_on(core.write(0, 0, &buf)).unwrap();
        assert!(core.parity_intent_degraded(0));
        assert_eq!(core.intent_degraded_gen(), 1);

        core.fail_disk(DiskRef::Parity(0));
        let g_before_par_rep = core.health_transition_gen();
        let sp_p0 = MemDev::with_align(disk_len as usize, 4096);
        let sp_p0_int = smol::block_on(IntentLog::create(MemDev::new(ilen), params)).unwrap();
        core.replace_parity_disk_at_cursor(0, sp_p0, sp_p0_int, 0)
            .unwrap();
        assert_eq!(core.health_transition_gen(), g_before_par_rep + 1);
        assert!(!core.parity_intent_degraded(0));
        assert_eq!(core.intent_degraded_gen(), 2);
    }

    #[test]
    fn guest_write_survives_ondisk_intent_eio_after_concurrent_parity_replace() {
        use std::task::{Poll, Waker};

        struct WriteGate {
            armed: Cell<bool>,
            parked: Cell<bool>,
            outcome: Cell<Option<DevResult<()>>>,
            waker: RefCell<Option<Waker>>,
        }

        impl WriteGate {
            fn new() -> Rc<Self> {
                Rc::new(Self {
                    armed: Cell::new(false),
                    parked: Cell::new(false),
                    outcome: Cell::new(None),
                    waker: RefCell::new(None),
                })
            }

            fn arm(&self) {
                self.armed.set(true);
            }

            fn release(&self, res: DevResult<()>) {
                self.armed.set(false);
                self.outcome.set(Some(res));
                if let Some(w) = self.waker.borrow_mut().take() {
                    w.wake();
                }
            }

            async fn wait(&self) -> DevResult<()> {
                if !self.armed.get() {
                    return Ok(());
                }
                std::future::poll_fn(|cx| {
                    if let Some(res) = self.outcome.take() {
                        Poll::Ready(res)
                    } else {
                        self.parked.set(true);
                        *self.waker.borrow_mut() = Some(cx.waker().clone());
                        Poll::Pending
                    }
                })
                .await
            }
        }

        #[derive(Clone)]
        struct GateDev {
            inner: MemDev,
            write_gate: Option<Rc<WriteGate>>,
        }

        impl GateDev {
            fn plain(len: usize) -> Self {
                Self {
                    inner: MemDev::with_align(len, 4096),
                    write_gate: None,
                }
            }

            fn gated(len: usize, gate: Rc<WriteGate>) -> Self {
                Self {
                    inner: MemDev::with_align(len, 4096),
                    write_gate: Some(gate),
                }
            }
        }

        impl BlockDev for GateDev {
            fn len_bytes(&self) -> u64 {
                self.inner.len_bytes()
            }

            fn io_align(&self) -> u32 {
                self.inner.io_align()
            }

            async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
                self.inner.read_at(off, buf).await
            }

            async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
                if let Some(g) = &self.write_gate {
                    g.wait().await?;
                }
                self.inner.write_at(off, buf).await
            }

            async fn flush(&self) -> DevResult<()> {
                self.inner.flush().await
            }
        }

        let region = 8192u64;
        let disk_len = 32 * 1024usize;
        let region_count = (disk_len as u64) / region;
        let layout = ArrayLayout::new(region, 2, 1).unwrap();
        let params = IntentParams::new([0x42; 16], [0x51; 16], region, region_count);
        let ilen = params.device_len_required() as usize;

        let d0 = GateDev::plain(disk_len);
        let d1 = GateDev::plain(disk_len);
        let p0 = GateDev::plain(disk_len);
        let intent_gate = WriteGate::new();
        let i0 = GateDev::gated(ilen, Rc::clone(&intent_gate));
        let log0 = smol::block_on(IntentLog::create(i0, params.clone())).unwrap();

        let core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            dense_data(vec![d0.clone(), d1]),
            dense_parity(vec![p0], vec![log0]),
        )
        .unwrap();
        core.set_parity_intent_location(
            0,
            IntentLocation::OnDisk,
            ExternalIntentErrorPolicy::DegradeIntent,
        );

        // Arm the intent write gate and park a guest write inside OnDisk parity mark_dirty.
        intent_gate.arm();
        let mut wbuf = AlignedBuf::new(4096);
        wbuf.as_mut_slice().fill(0xA5);
        let mut w_fut = Box::pin(core.write(0, 0, &wbuf));
        assert!(poll_once(w_fut.as_mut()).is_pending());
        assert!(
            intent_gate.parked.get(),
            "guest write should be parked inside OnDisk parity mark_dirty"
        );

        // Concurrently fail parity-0 and install a syncing spare (accepts_writes() == true!).
        core.fail_disk(DiskRef::Parity(0));
        let spare_p = GateDev::plain(disk_len);
        let spare_i = GateDev::plain(ilen);
        let spare_log = smol::block_on(IntentLog::create(spare_i, params.clone())).unwrap();
        smol::block_on(spare_log.mark_dirty(0..region_count)).unwrap();
        core.replace_parity_disk(0, spare_p, spare_log).unwrap();
        assert_eq!(core.parity[0].health(), DiskHealth::Syncing);
        assert!(core.parity[0].accepts_writes());

        // Release old parity-0's parked intent write with fatal EIO.
        // Guest write MUST succeed cleanly instead of returning -EIO, and the
        // syncing spare MUST remain Syncing with clean metrics.
        intent_gate.release(Err(DevError::Io {
            errno: 5,
            transient: false,
        }));
        smol::block_on(w_fut).expect("guest write must succeed despite retired OnDisk intent EIO");

        assert_eq!(core.parity[0].health(), DiskHealth::Syncing);
        let pm = core.parity[0].metrics();
        assert_eq!(pm.intent_errors, 0);
        assert!(pm.last_error.is_none());

        let mut rbuf = AlignedBuf::new(4096);
        smol::block_on(core.read(0, 0, &mut rbuf)).unwrap();
        assert_eq!(rbuf.as_slice(), &[0xA5; 4096]);

        // Converse check: External + FailClosed parity concurrently admin-failed
        // (without replacement) during fatal mark_dirty EIO MUST still fail closed!
        let gate2 = WriteGate::new();
        let i_ext = GateDev::gated(ilen, Rc::clone(&gate2));
        let log_ext = smol::block_on(IntentLog::create(i_ext, params)).unwrap();
        let core2 = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            dense_data(vec![GateDev::plain(disk_len), GateDev::plain(disk_len)]),
            dense_parity(vec![GateDev::plain(disk_len)], vec![log_ext]),
        )
        .unwrap();
        core2.set_parity_intent_location(
            0,
            IntentLocation::External,
            ExternalIntentErrorPolicy::FailClosed,
        );
        gate2.arm();
        let mut w_fut2 = Box::pin(core2.write(0, 0, &wbuf));
        assert!(poll_once(w_fut2.as_mut()).is_pending());
        assert!(gate2.parked.get());

        // Admin fails parity-0 without replacing it (`!accepts_writes()`), then EIO lands.
        core2.fail_disk(DiskRef::Parity(0));
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };
        gate2.release(Err(eio));
        let res2 = smol::block_on(w_fut2);
        assert!(
            matches!(res2, Err(ArrayError::Intent(IntentError::Dev(e))) if e == eio),
            "External+FailClosed fatal EIO must not be swallowed when parity fails concurrently: {res2:?}"
        );
    }

    #[test]
    fn replace_disk_rejection_matrix_leaves_state_unchanged() {
        let (core, _d0) = make_array(2, 2);
        let disk_len = 32 * 1024usize;
        let params = IntentParams::new([0x42; 16], [0x51; 16], 8192, 4);
        let make_intent = |p: IntentParams| {
            let idev = MemDev::with_align(p.device_len_required() as usize, 4096);
            smol::block_on(IntentLog::create(idev, p)).unwrap()
        };
        let snapshot = |c: &ArrayCore<MemDev>| {
            (
                c.data.iter().map(|d| d.health()).collect::<Vec<_>>(),
                c.parity.iter().map(|p| p.health()).collect::<Vec<_>>(),
                c.data_rebuild_report(),
                c.parity_sync_report(),
                c.retired_stats.get(),
            )
        };

        // 1. Healthy target.
        let before = snapshot(&core);
        let err = core
            .replace_data_disk(0, MemDev::with_align(disk_len, 4096))
            .unwrap_err();
        assert!(
            matches!(err, ArrayError::Geometry("replace target is not failed")),
            "unexpected error: {err:?}"
        );
        assert_eq!(snapshot(&core), before);

        // Fail Data(0), Data(1), and Parity(0) to test remaining cases.
        core.fail_disk(DiskRef::Data(0));
        core.fail_disk(DiskRef::Data(1));
        core.fail_disk(DiskRef::Parity(0));
        let before = snapshot(&core);

        // 2. Undersized spare.
        let err = core
            .replace_data_disk(0, MemDev::with_align(disk_len - 4096, 4096))
            .unwrap_err();
        assert!(
            matches!(err, ArrayError::Geometry("replacement device too small")),
            "unexpected error: {err:?}"
        );
        assert_eq!(snapshot(&core), before);

        // 3. Parity replace with mismatched intent geometry (wrong region_size and region_count).
        let wrong_rsize = IntentParams::new([0x42; 16], [0x51; 16], 4096, 8);
        let err = core
            .replace_parity_disk(
                0,
                MemDev::with_align(disk_len, 4096),
                make_intent(wrong_rsize),
            )
            .unwrap_err();
        assert!(
            matches!(err, ArrayError::Geometry("replacement intent log geometry")),
            "unexpected error: {err:?}"
        );
        assert_eq!(snapshot(&core), before);

        let wrong_rcount = IntentParams::new([0x42; 16], [0x51; 16], 8192, 2);
        let err = core
            .replace_parity_disk(
                0,
                MemDev::with_align(disk_len, 4096),
                make_intent(wrong_rcount),
            )
            .unwrap_err();
        assert!(
            matches!(err, ArrayError::Geometry("replacement intent log geometry")),
            "unexpected error: {err:?}"
        );
        assert_eq!(snapshot(&core), before);

        // 4. Start a data rebuild on Data(0), then reject rebuilding target,
        //    concurrent data rebuild, and concurrent parity replace (mutual exclusion).
        core.replace_data_disk(0, MemDev::with_align(disk_len, 4096))
            .unwrap();
        let before = snapshot(&core);
        let err = core
            .replace_data_disk(0, MemDev::with_align(disk_len, 4096))
            .unwrap_err();
        assert!(
            matches!(err, ArrayError::Geometry("replace target is not failed")),
            "unexpected error: {err:?}"
        );
        assert_eq!(snapshot(&core), before);

        let err = core
            .replace_data_disk(1, MemDev::with_align(disk_len, 4096))
            .unwrap_err();
        assert!(
            matches!(
                err,
                ArrayError::Geometry("another rebuild or parity sync is in progress")
            ),
            "unexpected error: {err:?}"
        );
        assert_eq!(snapshot(&core), before);

        let err = core
            .replace_parity_disk(0, MemDev::with_align(disk_len, 4096), make_intent(params))
            .unwrap_err();
        assert!(
            matches!(
                err,
                ArrayError::Geometry("another rebuild or parity sync is in progress")
            ),
            "unexpected error: {err:?}"
        );
        assert_eq!(snapshot(&core), before);
    }

    #[test]
    fn degraded_read_4k_avoids_read_amplification_and_large_read_chunks_at_sweep_chunk() {
        let disk_len = 512 * 1024usize; // 512 KiB (> SWEEP_CHUNK_BYTES = 256 KiB)
        let region = 256 * 1024u64;
        let layout = ArrayLayout::new(region, 3, 1).unwrap();
        let params = IntentParams::new([0x42; 16], [0x51; 16], region, 2);
        let ilen = params.device_len_required() as usize;

        let data_devs: Vec<MemDev> = (0..3).map(|_| MemDev::with_align(disk_len, 4096)).collect();
        let parity_devs = vec![MemDev::with_align(disk_len, 4096)];
        let intents = vec![smol::block_on(IntentLog::create(MemDev::new(ilen), params)).unwrap()];
        let core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            dense_data(data_devs),
            dense_parity(parity_devs, intents),
        )
        .unwrap();

        // Populate distinct per-page patterns across the full 512 KiB extent on all 3 data disks.
        let mut expected_d0 = vec![0u8; disk_len];
        for v in 0..3usize {
            let mut full = AlignedBuf::new(disk_len);
            for (idx, b) in full.as_mut_slice().iter_mut().enumerate() {
                *b = ((idx / 4096) as u8)
                    .wrapping_mul(17)
                    .wrapping_add((v as u8 + 1) * 31)
                    ^ (idx as u8);
            }
            if v == 0 {
                expected_d0.copy_from_slice(full.as_slice());
            }
            smol::block_on(core.write(v, 0, &full)).unwrap();
        }
        smol::block_on(core.settle()).unwrap();

        core.fail_disk(DiskRef::Data(0));

        // 1. Single 4 KiB degraded read at offset 4096 must read EXACTLY 4 KiB
        //    per healthy survivor (zero 64 KiB / 256 KiB read amplification).
        let d1_before = core.data[1].metrics();
        let d2_before = core.data[2].metrics();
        let p0_before = core.parity[0].metrics();
        let d0_before = core.data[0].metrics();

        let mut r4k = AlignedBuf::new(4096);
        smol::block_on(core.read(0, 4096, &mut r4k)).unwrap();
        assert_eq!(r4k.as_slice(), &expected_d0[4096..8192]);

        assert_eq!(
            core.data[1].metrics().dev_read_bytes - d1_before.dev_read_bytes,
            4096
        );
        assert_eq!(core.data[1].metrics().dev_reads - d1_before.dev_reads, 1);
        assert_eq!(
            core.data[2].metrics().dev_read_bytes - d2_before.dev_read_bytes,
            4096
        );
        assert_eq!(core.data[2].metrics().dev_reads - d2_before.dev_reads, 1);
        assert_eq!(
            core.parity[0].metrics().dev_read_bytes - p0_before.dev_read_bytes,
            4096
        );
        assert_eq!(core.parity[0].metrics().dev_reads - p0_before.dev_reads, 1);
        assert_eq!(
            core.data[0].metrics().reconstructed_bytes - d0_before.reconstructed_bytes,
            4096
        );

        // 2. Large degraded read (> SWEEP_CHUNK_BYTES = 256 KiB): 320 KiB chunks
        //    cleanly into 256 KiB + 64 KiB (2 reads per survivor, exact 320 KiB total).
        let d1_mid = core.data[1].metrics();
        let p0_mid = core.parity[0].metrics();
        let large_len = (SWEEP_CHUNK_BYTES + 64 * 1024) as usize;
        let mut r_large = AlignedBuf::new(large_len);
        smol::block_on(core.read(0, 0, &mut r_large)).unwrap();
        assert_eq!(r_large.as_slice(), &expected_d0[..large_len]);
        assert_eq!(
            core.data[1].metrics().dev_read_bytes - d1_mid.dev_read_bytes,
            large_len as u64
        );
        assert_eq!(core.data[1].metrics().dev_reads - d1_mid.dev_reads, 2);
        assert_eq!(
            core.parity[0].metrics().dev_read_bytes - p0_mid.dev_read_bytes,
            large_len as u64
        );
        assert_eq!(core.parity[0].metrics().dev_reads - p0_mid.dev_reads, 2);
    }

    #[test]
    fn range_lock_table_decoupled_to_io_align_allows_concurrent_disjoint_writes_in_same_window() {
        // Part A (io_align = 4096): non-overlapping 4 KiB writes within the same
        // 64 KiB / 256 KiB window do not contend on RangeLockTable.
        let disk_len = 256 * 1024usize;
        let region = 256 * 1024u64;
        let layout = ArrayLayout::new(region, 2, 1).unwrap();
        let params = IntentParams::new([0x42; 16], [0x51; 16], region, 1);
        let ilen = params.device_len_required() as usize;
        let core = ArrayCore::new(
            layout,
            4096,
            dense_data(vec![
                MemDev::with_align(disk_len, 4096),
                MemDev::with_align(disk_len, 4096),
            ]),
            dense_parity(
                vec![MemDev::with_align(disk_len, 4096)],
                vec![smol::block_on(IntentLog::create(MemDev::new(ilen), params)).unwrap()],
            ),
        )
        .unwrap();

        // Hold lock strictly on [0, 4096) (lock range 0..1).
        let guard_0_4k = smol::block_on(core.locks.lock(core.lock_range(0, 4096)));

        // Disjoint 4 KiB write at [4096, 8192) on Data(1) (same 64/256 KiB window)
        // must acquire immediately and complete while [0, 4096) stays locked!
        let mut w_adj = AlignedBuf::new(4096);
        w_adj.as_mut_slice().fill(0xAB);
        let mut adj_fut = Box::pin(core.write(1, 4096, &w_adj));
        assert!(
            matches!(poll_once(adj_fut.as_mut()), std::task::Poll::Ready(Ok(()))),
            "disjoint 4 KiB write at [4096, 8192) must not contend with lock on [0, 4096)"
        );

        // Overlapping 8 KiB write at [0, 8192) MUST park behind [0, 4096).
        let mut w_ov = AlignedBuf::new(8192);
        w_ov.as_mut_slice().fill(0xCD);
        let mut ov_fut = Box::pin(core.write(0, 0, &w_ov));
        assert!(
            poll_once(ov_fut.as_mut()).is_pending(),
            "overlapping write at [0, 8192) must park behind lock on [0, 4096)"
        );

        drop(guard_0_4k);
        smol::block_on(ov_fut).unwrap();
        assert_eq!(core.locks.locked_ranges(), 0);

        // Verify parity consistency after concurrent/overlapping writes.
        let ver = smol::block_on(core.verify_step(u64::MAX)).unwrap();
        assert!(ver.progress.done);
        assert_eq!(ver.mismatched_bytes, 0);

        // Part B (io_align = 512): adjacent 512 B sectors within the same 4 KiB
        // page do not contend on RangeLockTable.
        let disk_512 = 32 * 1024usize;
        let region_512 = 8192u64;
        let layout_512 = ArrayLayout::new(region_512, 2, 1).unwrap();
        let params_512 = IntentParams::new([0x43; 16], [0x52; 16], region_512, 4);
        let ilen_512 = params_512.device_len_required() as usize;
        let core_512 = ArrayCore::new(
            layout_512,
            512,
            dense_data(vec![
                MemDev::with_align(disk_512, 512),
                MemDev::with_align(disk_512, 512),
            ]),
            dense_parity(
                vec![MemDev::with_align(disk_512, 512)],
                vec![smol::block_on(IntentLog::create(MemDev::new(ilen_512), params_512)).unwrap()],
            ),
        )
        .unwrap();

        let guard_0_512 = smol::block_on(core_512.locks.lock(core_512.lock_range(0, 512)));
        let mut w512_adj = AlignedBuf::new(512);
        w512_adj.as_mut_slice().fill(0x55);
        let mut adj512_fut = Box::pin(core_512.write(1, 512, &w512_adj));
        assert!(
            matches!(
                poll_once(adj512_fut.as_mut()),
                std::task::Poll::Ready(Ok(()))
            ),
            "disjoint 512 B write at [512, 1024) must not contend with lock on [0, 512)"
        );

        let mut w512_ov = AlignedBuf::new(512);
        w512_ov.as_mut_slice().fill(0x77);
        let mut ov512_fut = Box::pin(core_512.write(0, 0, &w512_ov));
        assert!(
            poll_once(ov512_fut.as_mut()).is_pending(),
            "overlapping 512 B write at [0, 512) must park behind lock on [0, 512)"
        );

        drop(guard_0_512);
        smol::block_on(ov512_fut).unwrap();
        let ver_512 = smol::block_on(core_512.verify_step(u64::MAX)).unwrap();
        assert!(ver_512.progress.done);
        assert_eq!(ver_512.mismatched_bytes, 0);
    }

    #[test]
    fn clear_idle_batches_per_bitmap_page_and_preserves_eligibility_on_partial_transient_err() {
        let region = 8192u64;
        let disk_len = 32 * 1024u64; // 4 regions, all on bitmap page 0
        let region_count = disk_len / region;
        let layout = ArrayLayout::new(region, 2, 2).unwrap();
        let data_devs = vec![
            MemDev::with_align(disk_len as usize, 4096),
            MemDev::with_align(disk_len as usize, 4096),
        ];
        let parity_devs = vec![
            MemDev::with_align(disk_len as usize, 4096),
            MemDev::with_align(disk_len as usize, 4096),
        ];
        let params = IntentParams::new([0x44; 16], [0x55; 16], region, region_count);
        let ilen = params.device_len_required() as usize;
        let p0_intent_dev = MemDev::new(ilen);
        let p1_intent_dev = MemDev::new(ilen);
        let intents = vec![
            smol::block_on(IntentLog::create(p0_intent_dev.clone(), params.clone())).unwrap(),
            smol::block_on(IntentLog::create(p1_intent_dev.clone(), params)).unwrap(),
        ];
        let core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            dense_data(data_devs),
            dense_parity(parity_devs, intents),
        )
        .unwrap();
        smol::block_on(core.settle()).unwrap();

        let mut w = AlignedBuf::new(4096);
        w.as_mut_slice().fill(0x3C);

        // Part 1: Dirty all 4 regions on bitmap page 0 -> clear_idle must issue
        // exactly 1 intent write + 1 intent flush per parity disk (not 4).
        for r in 0..4u64 {
            smol::block_on(core.write(0, r * region, &w)).unwrap();
        }
        assert_eq!(core.dirty.borrow().tracked_stamps_len(), 4);

        let p0_m_before = core.parity[0].metrics();
        let p1_m_before = core.parity[1].metrics();
        let p0_flushes_before = p0_intent_dev.flushes.get();
        let p1_flushes_before = p1_intent_dev.flushes.get();

        let cleared = smol::block_on(core.clear_idle(100, 10)).unwrap();
        assert_eq!(cleared, 4);
        assert!(core.dirty_region_union().is_empty());
        assert_eq!(core.dirty.borrow().tracked_stamps_len(), 0);

        let p0_m_after = core.parity[0].metrics();
        let p1_m_after = core.parity[1].metrics();
        assert_eq!(
            p0_m_after.intent_writes - p0_m_before.intent_writes,
            1,
            "P0 must batch 4 same-page clears into 1 bitmap page write"
        );
        assert_eq!(
            p0_m_after.intent_flushes - p0_m_before.intent_flushes,
            1,
            "P0 must batch 4 same-page clears into 1 intent flush"
        );
        assert_eq!(p0_intent_dev.flushes.get() - p0_flushes_before, 1);
        assert_eq!(
            p1_m_after.intent_writes - p1_m_before.intent_writes,
            1,
            "P1 must batch 4 same-page clears into 1 bitmap page write"
        );
        assert_eq!(
            p1_m_after.intent_flushes - p1_m_before.intent_flushes,
            1,
            "P1 must batch 4 same-page clears into 1 intent flush"
        );
        assert_eq!(p1_intent_dev.flushes.get() - p1_flushes_before, 1);

        // Part 2: Partial transient error (P0 succeeds, P1 hits transient EAGAIN):
        // clear_idle returns Err, does NOT evict RegionDirtyTracker stamps, and
        // a retry after fault clears finishes P1 in 1 batched flush with 0 IO on P0.
        for r in 0..4u64 {
            smol::block_on(core.write(1, r * region, &w)).unwrap();
        }
        assert_eq!(core.dirty.borrow().tracked_stamps_len(), 4);

        p1_intent_dev.set_fail_flush(Some(DevError::Io {
            errno: 11,
            transient: true,
        }));
        let err = smol::block_on(core.clear_idle(200, 10)).unwrap_err();
        assert!(
            matches!(err, ArrayError::Intent(IntentError::Dev(e)) if !e.is_fatal()),
            "expected transient intent error, got {err:?}"
        );
        assert!(
            !core.parity[0].has_dirty_regions(),
            "P0 cleared its bitmap page before P1 failed"
        );
        assert_eq!(
            core.parity[1].dirty_regions(),
            vec![0, 1, 2, 3],
            "P1 must still hold all 4 regions dirty after transient flush error"
        );
        assert_eq!(
            core.dirty.borrow().tracked_stamps_len(),
            4,
            "partial transient failure must keep all 4 regions tracked in RegionDirtyTracker"
        );

        // Clear fault on P1 and retry: P0 does 0 IO, P1 clears all 4 in 1 flush.
        p1_intent_dev.set_fail_flush(None);
        let p0_flushes_retry = p0_intent_dev.flushes.get();
        let p1_flushes_retry = p1_intent_dev.flushes.get();
        let p0_writes_retry = core.parity[0].metrics().intent_writes;
        let p1_writes_retry = core.parity[1].metrics().intent_writes;

        let cleared_retry = smol::block_on(core.clear_idle(200, 10)).unwrap();
        assert_eq!(cleared_retry, 4);
        assert!(core.dirty_region_union().is_empty());
        assert_eq!(core.dirty.borrow().tracked_stamps_len(), 0);
        assert_eq!(
            p0_intent_dev.flushes.get() - p0_flushes_retry,
            0,
            "P0 already clean; retry must issue 0 flushes on P0"
        );
        assert_eq!(
            core.parity[0].metrics().intent_writes - p0_writes_retry,
            0,
            "P0 already clean; retry must issue 0 writes on P0"
        );
        assert_eq!(
            p1_intent_dev.flushes.get() - p1_flushes_retry,
            1,
            "P1 retry must clear all 4 regions in 1 flush"
        );
        assert_eq!(
            core.parity[1].metrics().intent_writes - p1_writes_retry,
            1,
            "P1 retry must clear all 4 regions in 1 write"
        );

        // Part 3: Busy/unsettled regions inside a bitmap page are skipped while
        // the remaining eligible regions in the same page still batch into 1 flush.
        for r in 0..4u64 {
            smol::block_on(core.write(0, r * region, &w)).unwrap();
        }
        core.dirty.borrow_mut().pin_unsettled(2);
        let write_gate_r1 = smol::block_on(core.idle_clear_gate.enter_write(1..2));
        let p0_flushes_part3 = p0_intent_dev.flushes.get();
        let p1_flushes_part3 = p1_intent_dev.flushes.get();

        let cleared_part3 = smol::block_on(core.clear_idle(300, 10)).unwrap();
        assert_eq!(cleared_part3, 2, "only regions 0 and 3 are eligible");
        assert_eq!(p0_intent_dev.flushes.get() - p0_flushes_part3, 1);
        assert_eq!(p1_intent_dev.flushes.get() - p1_flushes_part3, 1);
        assert!(!core.dirty_region_union().get(0));
        assert!(core.dirty_region_union().get(1));
        assert!(core.dirty_region_union().get(2));
        assert!(!core.dirty_region_union().get(3));
        drop(write_gate_r1);
    }

    #[test]
    fn scratch_pool_scales_with_member_count() {
        let (small, _) = make_array(2, 1);
        assert_eq!(small.scratch.borrow().max_held(), 64);

        let (wide, _) = make_array(20, 2);
        assert_eq!(wide.scratch.borrow().max_held(), (20 + 2) * 4);
    }

    #[test]
    fn recover_populates_new_all_dirty_parity_and_preserves_existing_clean_parity() {
        let region = 64 * 1024u64;
        let dev_len = 256 * 1024u64;
        let rc = dev_len / region;
        let uuid = [0x61; 16];

        // Start with 2D+1P, populate and settle so P is completely clean & valid.
        let d0 = MemDev::new(dev_len as usize);
        let d1 = MemDev::new(dev_len as usize);
        let p0 = MemDev::new(dev_len as usize);
        let i0_dev = MemDev::new(crate::intent::device_len_required(rc) as usize);
        {
            let layout1 = ArrayLayout::new(region, 2, 1).unwrap();
            let i0 = smol::block_on(IntentLog::create(
                i0_dev.clone(),
                IntentParams::new(uuid, [0x70; 16], region, rc),
            ))
            .unwrap();
            let core1 = ArrayCore::new(
                layout1,
                4096,
                vec![
                    DataMemberInit::Healthy {
                        slot: DataSlot::new(0).unwrap(),
                        dev: d0.clone(),
                    },
                    DataMemberInit::Healthy {
                        slot: DataSlot::new(1).unwrap(),
                        dev: d1.clone(),
                    },
                ],
                vec![ParityMemberInit::Healthy {
                    kind: ParityKind::P,
                    dev: p0.clone(),
                    intent: i0,
                }],
            )
            .unwrap();
            let mut b0 = AlignedBuf::new(4096);
            b0.as_mut_slice().fill(0x3A);
            let mut b1 = AlignedBuf::new(4096);
            b1.as_mut_slice().fill(0xC5);
            for r in 0..rc {
                smol::block_on(core1.write(0, r * region, &b0)).unwrap();
                smol::block_on(core1.write(1, r * region, &b1)).unwrap();
            }
            smol::block_on(core1.settle()).unwrap();
        }

        // Attach a freshly added Q disk whose intent log is ALL-DIRTY and whose
        // backing bytes hold garbage, while P's intent log stays clean.
        let q_dev = MemDev::new(dev_len as usize);
        q_dev.data.borrow_mut().fill(0xAA);
        let i1_dev = MemDev::new(crate::intent::device_len_required(rc) as usize);
        let i0_reopened = smol::block_on(IntentLog::open(i0_dev.clone())).unwrap();
        assert!(i0_reopened.was_clean_shutdown());
        assert!(i0_reopened.dirty_regions().is_empty());
        let i1 = smol::block_on(IntentLog::create_with_dirty_regions(
            i1_dev.clone(),
            IntentParams::new(uuid, [0x71; 16], region, rc),
            0..rc,
        ))
        .unwrap();

        let p0_bytes_before = p0.data.borrow().clone();

        let layout2 = ArrayLayout::new(region, 2, 2).unwrap();
        let core2 = ArrayCore::new(
            layout2,
            4096,
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: d0,
                },
                DataMemberInit::Healthy {
                    slot: DataSlot::new(1).unwrap(),
                    dev: d1,
                },
            ],
            vec![
                ParityMemberInit::Healthy {
                    kind: ParityKind::P,
                    dev: p0.clone(),
                    intent: i0_reopened,
                },
                ParityMemberInit::Healthy {
                    kind: ParityKind::Q,
                    dev: q_dev,
                    intent: i1,
                },
            ],
        )
        .unwrap();
        let rec = smol::block_on(core2.recover()).unwrap();
        assert!(rec.progress.done);
        assert!(!rec.was_clean);
        assert_eq!(rec.progress.cursor, rc);
        assert_eq!(rec.unrecoverable_bytes, 0);

        // Union recovery writes identical P bytes from ground-truth data (so
        // existing healthy P remains byte-for-byte valid throughout) while
        // populating Q and settling both intent logs cleanly.
        assert_eq!(*p0.data.borrow(), p0_bytes_before);
        assert!(
            core2.parity[1].metrics().dev_writes > 0,
            "new dirty parity Q must be populated"
        );
        let i0_after = smol::block_on(IntentLog::open(i0_dev)).unwrap();
        let i1_after = smol::block_on(IntentLog::open(i1_dev)).unwrap();
        assert!(i0_after.was_clean_shutdown() && i0_after.dirty_regions().is_empty());
        assert!(i1_after.was_clean_shutdown() && i1_after.dirty_regions().is_empty());

        // Full P+Q verify confirms both P and newly populated Q match data.
        let ver = smol::block_on(core2.verify_step(u64::MAX)).unwrap();
        assert!(ver.progress.done);
        assert_eq!(ver.mismatched_bytes, 0);
        assert_eq!(ver.clean_bytes, dev_len);
    }

    #[test]
    fn disk_health_matches_health_and_bounds_checks() {
        let arr = make_tracked_array(2, 1);
        arr.core.fail_disk(DiskRef::Data(1));
        arr.core.fail_disk(DiskRef::Parity(0));
        for (dref, expected) in arr.core.health() {
            assert_eq!(arr.core.disk_health(dref), Some(expected));
        }
        assert_eq!(arr.core.disk_health(DiskRef::Data(2)), None);
        assert_eq!(arr.core.disk_health(DiskRef::Parity(1)), None);
    }

    #[test]
    fn degraded_recovery_reads_healthy_data_once_and_aborts_on_fatal_healthy_data_across_waves() {
        // 1. Degraded recovery reads every healthy data disk ONCE per chunk
        //    (no double-read) and only the minimal healthy parity (P, not Q).
        let (core, data_devs, _parity_devs) = make_gated_array(3, 2);
        let mut w0 = AlignedBuf::new(4096);
        w0.as_mut_slice().fill(0x11);
        let mut w1 = AlignedBuf::new(4096);
        w1.as_mut_slice().fill(0x22);
        let mut w2 = AlignedBuf::new(4096);
        w2.as_mut_slice().fill(0x33);
        smol::block_on(core.write(0, 0, &w0)).unwrap();
        smol::block_on(core.write(1, 0, &w1)).unwrap();
        smol::block_on(core.write(2, 0, &w2)).unwrap();
        smol::block_on(core.settle()).unwrap();

        // Dirty region 0 only, then fail Data(0) before recovery.
        w1.as_mut_slice().fill(0x44);
        smol::block_on(core.write(1, 0, &w1)).unwrap();
        core.fail_disk(DiskRef::Data(0));

        let d1_reads_before = core.data[1].metrics().dev_reads;
        let d2_reads_before = core.data[2].metrics().dev_reads;
        let p0_reads_before = core.parity[0].metrics().dev_reads;
        let p1_reads_before = core.parity[1].metrics().dev_reads;

        let rep = smol::block_on(core.recover()).unwrap();
        assert!(rep.progress.done);
        assert_eq!(rep.unrecoverable_bytes, 0);
        assert_eq!(rep.bytes_rewritten, 8192);
        // Region size (8192) <= SWEEP_CHUNK_BYTES => exactly 1 chunk read per survivor.
        assert_eq!(
            core.data[1].metrics().dev_reads - d1_reads_before,
            1,
            "healthy survivor Data(1) must be read once (no double-read)"
        );
        assert_eq!(
            core.data[2].metrics().dev_reads - d2_reads_before,
            1,
            "healthy survivor Data(2) must be read once (no double-read)"
        );
        assert_eq!(core.parity[0].metrics().dev_reads - p0_reads_before, 1);
        assert_eq!(core.parity[1].metrics().dev_reads - p1_reads_before, 0);
        let mut r0 = AlignedBuf::new(4096);
        smol::block_on(core.read(0, 0, &mut r0)).unwrap();
        assert_eq!(r0.as_slice(), &[0x11; 4096]);

        // 2. Fatal read error on a healthy data disk aborts degraded recovery
        //    under `AbortOnFatalData` even when spare parity Q could absorb it.
        w2.as_mut_slice().fill(0x55);
        smol::block_on(core.write(2, 0, &w2)).unwrap();
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };
        data_devs[1].inner.fail_read.set(Some(eio));
        let err = smol::block_on(core.recover()).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(e) if e == eio),
            "fatal healthy-data read must abort recovery, got {err:?}"
        );
        assert_eq!(core.data[1].health(), DiskHealth::Failed);
        assert!(core.dirty_region_union().get(0));

        // 3. Across N > DATA_IO_BATCH (19 data + 2 parity) waves:
        //    (a) fatal read error in wave 2 aborts recovery instead of falling back to Q.
        let n_data = DATA_IO_BATCH + 3;
        let (wide_eio, wide_eio_devs, _) = make_gated_array(n_data, 2);
        smol::block_on(wide_eio.write(0, 0, &w0)).unwrap();
        smol::block_on(wide_eio.settle()).unwrap();
        smol::block_on(wide_eio.write(1, 0, &w1)).unwrap();
        wide_eio.fail_disk(DiskRef::Data(0));
        wide_eio_devs[DATA_IO_BATCH + 1]
            .inner
            .fail_read
            .set(Some(eio));
        let err = smol::block_on(wide_eio.recover()).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(e) if e == eio),
            "fatal read in wave 2 must abort recovery, got {err:?}"
        );
        assert_eq!(
            wide_eio.data[DATA_IO_BATCH + 1].health(),
            DiskHealth::Failed
        );

        //    (b) disk classified Healthy in Step 1 returning `as_healthy() == None`
        //        in wave 2 drains wave 2 + concurrent parity branch and returns
        //        `Err(DevError::Dead)` (never `InsufficientParity`).
        let (wide_dead, wide_dead_devs, _) = make_gated_array(n_data, 2);
        smol::block_on(wide_dead.write(0, 0, &w0)).unwrap();
        smol::block_on(wide_dead.settle()).unwrap();
        smol::block_on(wide_dead.write(1, 0, &w1)).unwrap();
        wide_dead.fail_disk(DiskRef::Data(0));

        // Park wave 1 on Data(1) so Step 1 finishes with Data(17) Healthy,
        // then fail Data(17) externally before wave 2 begins.
        wide_dead_devs[1].gate_reads.set(true);
        let d16_reads_before = wide_dead.data[DATA_IO_BATCH].metrics().dev_reads;
        let p0_reads_before = wide_dead.parity[0].metrics().dev_reads;
        let mut rec_fut = Box::pin(wide_dead.recover_step(1));
        assert!(poll_once(rec_fut.as_mut()).is_pending());

        wide_dead.fail_disk(DiskRef::Data((DATA_IO_BATCH + 1) as u32));
        wide_dead_devs[1].gate_reads.set(false);
        let err = smol::block_on(rec_fut).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(DevError::Dead)),
            "expected DevError::Dead when Step-1 Healthy disk loses health before wave 2, got {err:?}"
        );
        // Active wave-2 peer (Data(16)) and concurrent parity read (P0) both drained.
        assert_eq!(
            wide_dead.data[DATA_IO_BATCH].metrics().dev_reads - d16_reads_before,
            1
        );
        assert_eq!(wide_dead.parity[0].metrics().dev_reads - p0_reads_before, 1);
    }

    #[test]
    fn parity_sync_preserves_fatal_flush_io_and_handles_dead_targets_and_cancel_guards() {
        let region = 8192u64;
        let disk_len = 32 * 1024usize;
        let params = IntentParams::new([0x42; 16], [0x51; 16], region, disk_len as u64 / region);
        let ilen = params.device_len_required() as usize;
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };

        // 1. Bug #1: fatal flush EIO during `try_promote_finished_parities` is
        //    preserved instead of replaced with `DevError::Dead`, and clears slot.
        let (core, _) = make_array(2, 1);
        core.fail_disk(DiskRef::Parity(0));
        let sp = MemDev::with_align(disk_len, 4096);
        let sp_log = smol::block_on(IntentLog::create(MemDev::new(ilen), params.clone())).unwrap();
        core.replace_parity_disk_at_cursor(0, sp.clone(), sp_log, disk_len as u64)
            .unwrap();
        // Replacement sync refuses `detach_parity_sync`.
        assert!(core.detach_parity_sync().is_none());
        assert!(
            core.parity_sync_report()
                .unwrap()
                .includes_target(DiskRef::Parity(0))
        );
        assert!(
            !core
                .parity_sync_report()
                .unwrap()
                .includes_target(DiskRef::Parity(1))
        );
        sp.set_fail_flush(Some(eio));
        let err = smol::block_on(core.parity_sync_step(0)).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(e) if e == eio),
            "expected preserved fatal flush EIO, got {err:?}"
        );
        assert_eq!(core.parity[0].health(), DiskHealth::Failed);
        assert!(!core.parity_sync.is_active());

        // 2. Bug #2a: `parity_sync_regions` fails with `DevError::Dead` when
        //    target is already dead at entry (even if regions are non-empty).
        let sp2 = MemDev::with_align(disk_len, 4096);
        let sp2_log = smol::block_on(IntentLog::create(MemDev::new(ilen), params.clone())).unwrap();
        core.replace_parity_disk_at_cursor(0, sp2, sp2_log, 16384)
            .unwrap();
        core.fail_disk(DiskRef::Parity(0));
        let err = smol::block_on(core.parity_sync_regions(&[0])).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(DevError::Dead)),
            "dead target at parity_sync_regions entry must fail with Dead, got {err:?}"
        );
        assert!(!core.parity_sync.is_active());

        // 3. Bug #2b + Bug #1 external fail mid-flush: `fail_disk` arriving while
        //    `flush_syncing` is parked (returning `Ok(())`) returns `Err(Dead)`
        //    and clears the active slot without promoting to `Healthy`.
        struct FlushGatedDev {
            inner: MemDev,
            gate_flush: Rc<Cell<bool>>,
        }
        impl BlockDev for FlushGatedDev {
            fn len_bytes(&self) -> u64 {
                self.inner.len_bytes()
            }
            fn io_align(&self) -> u32 {
                self.inner.io_align()
            }
            async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
                self.inner.read_at(off, buf).await
            }
            async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
                self.inner.write_at(off, buf).await
            }
            async fn flush(&self) -> DevResult<()> {
                struct Wait(Rc<Cell<bool>>);
                impl std::future::Future for Wait {
                    type Output = ();
                    fn poll(
                        self: std::pin::Pin<&mut Self>,
                        _cx: &mut std::task::Context<'_>,
                    ) -> std::task::Poll<()> {
                        if self.0.get() {
                            std::task::Poll::Pending
                        } else {
                            std::task::Poll::Ready(())
                        }
                    }
                }
                Wait(Rc::clone(&self.gate_flush)).await;
                self.inner.flush().await
            }
        }
        let mk_fg = |len: usize| {
            let gate = Rc::new(Cell::new(false));
            (
                FlushGatedDev {
                    inner: MemDev::with_align(len, 4096),
                    gate_flush: Rc::clone(&gate),
                },
                gate,
            )
        };
        let layout = ArrayLayout::new(region, 2, 1).unwrap();
        let (d0, _) = mk_fg(disk_len);
        let (d1, _) = mk_fg(disk_len);
        let (p0, p0_gate) = mk_fg(disk_len);
        let (i0, _) = mk_fg(ilen);
        let log0 = smol::block_on(IntentLog::create(i0, params.clone())).unwrap();
        let fg_core = ArrayCore::new(
            layout,
            DEFAULT_IO_ALIGN,
            dense_data(vec![d0, d1]),
            vec![ParityMemberInit::Syncing {
                kind: ParityKind::P,
                dev: p0,
                intent: log0,
            }],
        )
        .unwrap();
        fg_core.start_parity_sync_at_cursor(&[(0, 16384)]).unwrap();
        // Newly-added parity sync refuses `cancel_parity_sync`.
        assert!(fg_core.cancel_parity_sync().is_none());

        // Park `parity_sync_regions` inside `flush_syncing`, fail parity externally,
        // release flush with `Ok(())` -> must return `Err(Dead)` and clear slot.
        p0_gate.set(true);
        let mut reg_fut = Box::pin(fg_core.parity_sync_regions(&[0]));
        assert!(poll_once(reg_fut.as_mut()).is_pending());
        fg_core.fail_disk(DiskRef::Parity(0));
        p0_gate.set(false);
        let err = smol::block_on(reg_fut).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(DevError::Dead)),
            "mid-flush fail_disk during parity_sync_regions must return Dead, got {err:?}"
        );
        assert!(!fg_core.parity_sync.is_active());

        // Also verify mid-flush `fail_disk` during `try_promote_finished_parities`
        // never promotes to `Healthy` and returns `Err(Dead)`.
        let (p0_rep, rep_gate) = mk_fg(disk_len);
        let (i0_rep, _) = mk_fg(ilen);
        let log_rep = smol::block_on(IntentLog::create(i0_rep, params)).unwrap();
        fg_core
            .replace_parity_disk_at_cursor(0, p0_rep, log_rep, disk_len as u64)
            .unwrap();
        rep_gate.set(true);
        let mut prom_fut = Box::pin(fg_core.parity_sync_step(0));
        assert!(poll_once(prom_fut.as_mut()).is_pending());
        fg_core.fail_disk(DiskRef::Parity(0));
        rep_gate.set(false);
        let err = smol::block_on(prom_fut).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(DevError::Dead)),
            "mid-flush fail_disk during promotion must return Dead, got {err:?}"
        );
        assert_eq!(fg_core.parity[0].health(), DiskHealth::Failed);
        assert!(!fg_core.parity_sync.is_active());
    }

    #[test]
    fn degraded_write_rolls_back_or_fails_written_parity_when_healthy_writes_fall_short() {
        let region = 8192u64;
        let disk_len = 32 * 1024usize;
        let params = IntentParams::new([0x42; 16], [0x51; 16], region, disk_len as u64 / region);
        let ilen = params.device_len_required() as usize;
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };

        // 1. `reconstructed_count > 0` (2 missing data disks on P=2):
        //    P succeeds while Q fails fatally, leaving `wrote_healthy_parity (1) <
        //    missing_data_count() (2)`. Rollback must restore exact old P bytes
        //    and pin the region unsettled so surviving parity has zero divergence.
        let d0 = MemDev::with_align(disk_len, 4096);
        let d1 = MemDev::with_align(disk_len, 4096);
        let d2 = MemDev::with_align(disk_len, 4096);
        let p0 = MemDev::with_align(disk_len, 4096);
        let p1 = MemDev::with_align(disk_len, 4096);
        let i0 = smol::block_on(IntentLog::create(MemDev::new(ilen), params.clone())).unwrap();
        let i1 = smol::block_on(IntentLog::create(MemDev::new(ilen), params.clone())).unwrap();

        let core = ArrayCore::new(
            ArrayLayout::new(region, 3, 2).unwrap(),
            DEFAULT_IO_ALIGN,
            dense_data(vec![d0, d1, d2]),
            dense_parity(vec![p0.clone(), p1.clone()], vec![i0, i1]),
        )
        .unwrap();

        let mut b0 = AlignedBuf::new(4096);
        b0.as_mut_slice().fill(0x11);
        let mut b1 = AlignedBuf::new(4096);
        b1.as_mut_slice().fill(0x22);
        let mut b2 = AlignedBuf::new(4096);
        b2.as_mut_slice().fill(0x33);
        smol::block_on(core.write(0, 0, &b0)).unwrap();
        smol::block_on(core.write(1, 0, &b1)).unwrap();
        smol::block_on(core.write(2, 0, &b2)).unwrap();
        smol::block_on(core.settle()).unwrap();

        let old_p0 = p0.data.borrow()[0..4096].to_vec();
        core.fail_disk(DiskRef::Data(0));
        core.fail_disk(DiskRef::Data(1));
        assert_eq!(core.missing_data_count(), 2);

        // P succeeds, Q fails fatally.
        p1.set_fail_write(Some(eio));
        let mut new_b0 = AlignedBuf::new(4096);
        new_b0.as_mut_slice().fill(0x99);
        let err = smol::block_on(core.write(0, 0, &new_b0)).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(DevError::Dead)),
            "expected Dead when healthy parity writes < missing_data, got {err:?}"
        );
        assert_eq!(core.parity[0].health(), DiskHealth::Healthy);
        assert_eq!(core.parity[1].health(), DiskHealth::Failed);
        assert_eq!(
            &p0.data.borrow()[0..4096],
            old_p0.as_slice(),
            "rollback must restore old P bytes when Q fails fatally"
        );
        // Region 0 is pinned unsettled (cannot be cleared by clear_idle).
        assert_eq!(smol::block_on(core.clear_idle(10_000, 0)).unwrap(), 0);
        assert!(core.dirty_region_union().get(0));

        // 2. `reconstructed_count == 0` (1 missing data disk, P is Syncing and
        //    succeeds while Healthy Q fails fatally): `wrote_healthy_parity (0) <
        //    missing_data_count() (1)` with no cached old codeword -> must mark
        //    written Syncing P Failed so no unacked NEW bytes survive on P.
        let p_sync = MemDev::with_align(disk_len, 4096);
        let q_healthy = MemDev::with_align(disk_len, 4096);
        let is0 = smol::block_on(IntentLog::create(MemDev::new(ilen), params.clone())).unwrap();
        let iq0 = smol::block_on(IntentLog::create(MemDev::new(ilen), params)).unwrap();
        let core2 = ArrayCore::new(
            ArrayLayout::new(region, 2, 2).unwrap(),
            DEFAULT_IO_ALIGN,
            dense_data(vec![
                MemDev::with_align(disk_len, 4096),
                MemDev::with_align(disk_len, 4096),
            ]),
            vec![
                ParityMemberInit::Syncing {
                    kind: ParityKind::P,
                    dev: p_sync,
                    intent: is0,
                },
                ParityMemberInit::Healthy {
                    kind: ParityKind::Q,
                    dev: q_healthy.clone(),
                    intent: iq0,
                },
            ],
        )
        .unwrap();

        smol::block_on(core2.write(0, 0, &b0)).unwrap();
        core2.fail_disk(DiskRef::Data(0));
        assert_eq!(core2.missing_data_count(), 1);

        q_healthy.set_fail_write(Some(eio));
        let err = smol::block_on(core2.write(0, 0, &new_b0)).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(DevError::Dead)),
            "expected Dead when only Syncing P wrote and Healthy Q failed, got {err:?}"
        );
        assert_eq!(
            core2.parity[0].health(),
            DiskHealth::Failed,
            "written Syncing P must be marked Failed when healthy parity writes fall short"
        );
        assert_eq!(core2.parity[1].health(), DiskHealth::Failed);
    }

    #[test]
    fn heal_vdev_transient_survivor_error_preserves_target_health() {
        let region = 8192u64;
        let disk_len = 32 * 1024usize;
        let params = IntentParams::new([0x42; 16], [0x51; 16], region, disk_len as u64 / region);
        let d0 = MemDev::with_align(disk_len, 4096);
        let d1 = MemDev::with_align(disk_len, 4096);
        let p0 = MemDev::with_align(disk_len, 4096);
        let log0 = smol::block_on(IntentLog::create(
            MemDev::new(params.device_len_required() as usize),
            params,
        ))
        .unwrap();
        let core = ArrayCore::new(
            ArrayLayout::new(region, 2, 1).unwrap(),
            DEFAULT_IO_ALIGN,
            dense_data(vec![d0.clone(), d1.clone()]),
            dense_parity(vec![p0], vec![log0]),
        )
        .unwrap();

        let mut b0 = AlignedBuf::new(4096);
        b0.as_mut_slice().fill(0xAA);
        let mut b1 = AlignedBuf::new(4096);
        b1.as_mut_slice().fill(0x55);
        smol::block_on(core.write(0, 0, &b0)).unwrap();
        smol::block_on(core.write(1, 0, &b1)).unwrap();
        smol::block_on(core.settle()).unwrap();

        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };
        let eagain = DevError::Io {
            errno: 11,
            transient: true,
        };
        d0.fail_read.set(Some(eio));
        d1.fail_read.set(Some(eagain));

        let mut out = AlignedBuf::new(4096);
        let err = smol::block_on(core.read(0, 0, &mut out)).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(e) if e == eagain),
            "expected transient survivor error, got {err:?}"
        );
        assert_eq!(
            core.data[0].health(),
            DiskHealth::Healthy,
            "transient survivor read error during self-heal must leave target Healthy"
        );
        assert_eq!(core.data[1].health(), DiskHealth::Healthy);

        // Once the transient survivor error clears, retry reconstructs the exact bytes.
        d1.fail_read.set(None);
        smol::block_on(core.read(0, 0, &mut out)).unwrap();
        assert_eq!(out.as_slice(), &[0xAA; 4096]);
    }

    #[test]
    fn write_handles_data_lease_invalidation_mid_parity_read() {
        // 1. Data lease invalidated mid-parity-read while healthy parity still covers
        //    missing data: seamlessly fails over to degraded_write_locked.
        let (core1, _data_devs1, parity_devs1) = make_gated_array(2, 1);
        smol::block_on(core1.settle()).unwrap();

        let mut w = AlignedBuf::new(4096);
        w.as_mut_slice().fill(0xCD);
        parity_devs1[0].gate_reads.set(true);
        let mut w_fut1 = Box::pin(core1.write(0, 0, &w));
        assert!(poll_once(w_fut1.as_mut()).is_pending());

        core1.fail_disk(DiskRef::Data(0));
        parity_devs1[0].gate_reads.set(false);
        smol::block_on(w_fut1).unwrap();

        let mut r = AlignedBuf::new(4096);
        smol::block_on(core1.read(0, 0, &mut r)).unwrap();
        assert_eq!(r.as_slice(), &[0xCD; 4096]);

        // 2. Data lease invalidated mid-parity-read AND parity also lost before
        //    parity read returns: cannot cover missing data -> returns Dead.
        let (core2, _data_devs2, parity_devs2) = make_gated_array(2, 1);
        smol::block_on(core2.settle()).unwrap();

        parity_devs2[0].gate_reads.set(true);
        let mut w_fut2 = Box::pin(core2.write(0, 0, &w));
        assert!(poll_once(w_fut2.as_mut()).is_pending());

        core2.fail_disk(DiskRef::Data(0));
        core2.fail_disk(DiskRef::Parity(0));
        parity_devs2[0].gate_reads.set(false);
        let err = smol::block_on(w_fut2).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(DevError::Dead)),
            "expected Dead when data lease invalidates without parity cover, got {err:?}"
        );
    }

    #[test]
    fn degraded_read_after_concurrent_rebuild_promotion_handles_fatal_and_transient_reads() {
        let disk_len = 32 * 1024usize;
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };
        let eagain = DevError::Io {
            errno: 11,
            transient: true,
        };

        let mut expected = AlignedBuf::new(4096);
        expected.as_mut_slice().fill(0x7A);

        // 1. Fatal read on promoted spare with valid lease enters heal_vdev_locked
        //    and returns reconstructed bytes.
        let (core1, _, _) = make_gated_array(2, 1);
        smol::block_on(core1.write(0, 0, &expected)).unwrap();
        smol::block_on(core1.settle()).unwrap();
        core1.fail_disk(DiskRef::Data(0));
        let sp1 = GatedDev::new(disk_len);
        core1
            .replace_data_disk_at_cursor(0, sp1.clone(), disk_len as u64)
            .unwrap();

        let lock1 = smol::block_on(core1.locks.lock(0..1));
        let mut out1 = AlignedBuf::new(4096);
        let mut r_fut1 = Box::pin(core1.read(0, 0, &mut out1));
        assert!(poll_once(r_fut1.as_mut()).is_pending());

        // Promote Rebuilding -> Healthy while reader is parked on stripe lock.
        let rep1 = smol::block_on(core1.data_rebuild_step(0)).unwrap();
        assert!(rep1.progress.done);
        assert_eq!(core1.data[0].health(), DiskHealth::Healthy);
        sp1.inner.fail_read.set(Some(eio));
        drop(lock1);

        smol::block_on(r_fut1).unwrap();
        assert_eq!(out1.as_slice(), expected.as_slice());

        // 2. Fatal read on promoted spare whose lease is invalidated mid-read
        //    falls through to degraded reconstruction and returns reconstructed bytes.
        let (core2, _, _) = make_gated_array(2, 1);
        smol::block_on(core2.write(0, 0, &expected)).unwrap();
        smol::block_on(core2.settle()).unwrap();
        core2.fail_disk(DiskRef::Data(0));
        let sp2 = GatedDev::new(disk_len);
        core2
            .replace_data_disk_at_cursor(0, sp2.clone(), disk_len as u64)
            .unwrap();

        let lock2 = smol::block_on(core2.locks.lock(0..1));
        let mut out2 = AlignedBuf::new(4096);
        let mut r_fut2 = Box::pin(core2.read(0, 0, &mut out2));
        assert!(poll_once(r_fut2.as_mut()).is_pending());

        let rep2 = smol::block_on(core2.data_rebuild_step(0)).unwrap();
        assert!(rep2.progress.done);
        sp2.gate_reads.set(true);
        drop(lock2);
        // Reader acquires Healthy lease and parks inside lease.read_no_fail().
        assert!(poll_once(r_fut2.as_mut()).is_pending());

        // Invalidate the lease while read_no_fail is parked, then fail the read fatally.
        core2.fail_disk(DiskRef::Data(0));
        sp2.inner.fail_read.set(Some(eio));
        sp2.gate_reads.set(false);
        smol::block_on(r_fut2).unwrap();
        assert_eq!(out2.as_slice(), expected.as_slice());

        // 3. Transient read error on promoted spare propagates and keeps disk Healthy.
        let (core3, _, _) = make_gated_array(2, 1);
        smol::block_on(core3.write(0, 0, &expected)).unwrap();
        smol::block_on(core3.settle()).unwrap();
        core3.fail_disk(DiskRef::Data(0));
        let sp3 = GatedDev::new(disk_len);
        core3
            .replace_data_disk_at_cursor(0, sp3.clone(), disk_len as u64)
            .unwrap();

        let lock3 = smol::block_on(core3.locks.lock(0..1));
        let mut out3 = AlignedBuf::new(4096);
        let mut r_fut3 = Box::pin(core3.read(0, 0, &mut out3));
        assert!(poll_once(r_fut3.as_mut()).is_pending());

        let rep3 = smol::block_on(core3.data_rebuild_step(0)).unwrap();
        assert!(rep3.progress.done);
        sp3.inner.fail_read.set(Some(eagain));
        drop(lock3);

        let err = smol::block_on(r_fut3).unwrap_err();
        assert!(
            matches!(err, ArrayError::Dev(e) if e == eagain),
            "expected transient read error on promoted spare, got {err:?}"
        );
        assert_eq!(core3.data[0].health(), DiskHealth::Healthy);
    }

    #[test]
    fn array_core_new_and_validate_replacement_dev_reject_invalid_geometry() {
        struct FakeGeomDev {
            len: u64,
            align: u32,
        }
        impl BlockDev for FakeGeomDev {
            fn len_bytes(&self) -> u64 {
                self.len
            }
            fn io_align(&self) -> u32 {
                self.align
            }
            async fn read_at(&self, _off: u64, _buf: &mut AlignedBuf) -> DevResult<()> {
                Ok(())
            }
            async fn write_at(&self, _off: u64, _buf: &AlignedBuf) -> DevResult<()> {
                Ok(())
            }
            async fn flush(&self) -> DevResult<()> {
                Ok(())
            }
        }

        let region = 8192u64;
        let len = 16384u64;
        let layout = ArrayLayout::new(region, 2, 1).unwrap();
        let make_log = |rsize: u64, rcount: u64| {
            let p = IntentParams::new([0x42; 16], [0x51; 16], rsize, rcount);
            let idev = MemDev::with_align(p.device_len_required() as usize, 4096);
            smol::block_on(IntentLog::create(idev, p)).unwrap()
        };
        let healthy_data = |l: u64, a: u32| -> Vec<DataMemberInit<MemDev>> {
            vec![
                DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: MemDev::with_align(l as usize, a),
                },
                DataMemberInit::Healthy {
                    slot: DataSlot::new(1).unwrap(),
                    dev: MemDev::with_align(l as usize, a),
                },
            ]
        };
        let healthy_parity = |l: u64, a: u32, log: IntentLog<MemDev>| {
            vec![ParityMemberInit::Healthy {
                kind: ParityKind::P,
                dev: MemDev::with_align(l as usize, a),
                intent: log,
            }]
        };

        // 1. Wrong data count / wrong parity count.
        assert!(matches!(
            ArrayCore::new(
                layout,
                4096,
                vec![DataMemberInit::Healthy {
                    slot: DataSlot::new(0).unwrap(),
                    dev: MemDev::with_align(len as usize, 4096),
                }],
                healthy_parity(len, 4096, make_log(region, 2)),
            ),
            Err(ArrayError::Geometry("data device count != layout"))
        ));
        assert!(matches!(
            ArrayCore::<MemDev>::new(layout, 4096, healthy_data(len, 4096), vec![]),
            Err(ArrayError::Geometry("parity device count != layout"))
        ));

        // 2. Unsupported array io_align (non-power-of-two, < MIN, > MAX, > region_size).
        for bad_align in [3000u32, MIN_IO_ALIGN / 2, MAX_IO_ALIGN * 2, 16384] {
            assert!(
                matches!(
                    ArrayCore::new(
                        layout,
                        bad_align,
                        healthy_data(len, 4096),
                        healthy_parity(len, 4096, make_log(region, 2)),
                    ),
                    Err(ArrayError::Geometry("unsupported array io_align"))
                ),
                "bad_align={bad_align} must be rejected"
            );
        }

        // 3. Invalid member io_align (non-power-of-two, < MIN, > array io_align).
        for bad_m_align in [3000u32, MIN_IO_ALIGN / 2, 8192] {
            assert!(
                matches!(
                    ArrayCore::new(
                        layout,
                        4096,
                        vec![
                            DataMemberInit::Failed {
                                slot: DataSlot::new(0).unwrap(),
                                len_bytes: len,
                                io_align: bad_m_align,
                            },
                            DataMemberInit::Healthy {
                                slot: DataSlot::new(1).unwrap(),
                                dev: MemDev::with_align(len as usize, 4096),
                            },
                        ],
                        healthy_parity(len, 4096, make_log(region, 2)),
                    ),
                    Err(ArrayError::Geometry(
                        "member io_align invalid or exceeds array io_align"
                    ))
                ),
                "bad_m_align={bad_m_align} must be rejected"
            );
        }

        // 4. Zero member length and unaligned member length (failed vs live).
        for bad_len in [0u64, 100u64] {
            assert!(matches!(
                ArrayCore::new(
                    layout,
                    4096,
                    vec![
                        DataMemberInit::Failed {
                            slot: DataSlot::new(0).unwrap(),
                            len_bytes: bad_len,
                            io_align: 4096,
                        },
                        DataMemberInit::Healthy {
                            slot: DataSlot::new(1).unwrap(),
                            dev: MemDev::with_align(len as usize, 4096),
                        },
                    ],
                    healthy_parity(len, 4096, make_log(region, 2)),
                ),
                Err(ArrayError::Geometry(
                    "member length is zero or not aligned to member io_align"
                ))
            ));
        }
        assert!(matches!(
            ArrayCore::new(
                layout,
                4096,
                vec![
                    DataMemberInit::Healthy {
                        slot: DataSlot::new(0).unwrap(),
                        dev: FakeGeomDev {
                            len: 4096 + 512,
                            align: 4096,
                        },
                    },
                    DataMemberInit::Healthy {
                        slot: DataSlot::new(1).unwrap(),
                        dev: FakeGeomDev { len, align: 4096 },
                    },
                ],
                vec![ParityMemberInit::Absent {
                    kind: ParityKind::P,
                    len_bytes: len,
                    io_align: 4096,
                }],
            ),
            Err(ArrayError::Geometry(
                "member length is zero or not aligned to member io_align"
            ))
        ));

        // 5. Parity smaller than aligned max data length.
        assert!(matches!(
            ArrayCore::new(
                layout,
                4096,
                healthy_data(len, 4096),
                healthy_parity(len - 4096, 4096, make_log(region, 2)),
            ),
            Err(ArrayError::Geometry(
                "parity device smaller than aligned max data length"
            ))
        ));

        // 6. Intent log region size mismatch and insufficient region count.
        assert!(matches!(
            ArrayCore::new(
                layout,
                4096,
                healthy_data(len, 4096),
                healthy_parity(len, 4096, make_log(4096, 4)),
            ),
            Err(ArrayError::Geometry("intent log region size != layout"))
        ));
        assert!(matches!(
            ArrayCore::new(
                layout,
                4096,
                healthy_data(len, 4096),
                healthy_parity(len, 4096, make_log(region, 1)),
            ),
            Err(ArrayError::Geometry("intent log covers too few regions"))
        ));

        // 7. validate_replacement_dev rejections via replace_data_disk_at_cursor.
        let fake_core = ArrayCore::new(
            layout,
            4096,
            vec![
                DataMemberInit::Failed {
                    slot: DataSlot::new(0).unwrap(),
                    len_bytes: len,
                    io_align: 4096,
                },
                DataMemberInit::Healthy {
                    slot: DataSlot::new(1).unwrap(),
                    dev: FakeGeomDev { len, align: 4096 },
                },
            ],
            vec![ParityMemberInit::Absent {
                kind: ParityKind::P,
                len_bytes: len,
                io_align: 4096,
            }],
        )
        .unwrap();

        for bad_align in [3000u32, MIN_IO_ALIGN / 2, 8192] {
            assert!(
                matches!(
                    fake_core.replace_data_disk_at_cursor(
                        0,
                        FakeGeomDev {
                            len,
                            align: bad_align,
                        },
                        0,
                    ),
                    Err(ArrayError::Geometry(
                        "replacement device io_align exceeds array io_align"
                    ))
                ),
                "replacement bad_align={bad_align} must be rejected"
            );
        }
        assert!(matches!(
            fake_core.replace_data_disk_at_cursor(
                0,
                FakeGeomDev {
                    len: len + 512,
                    align: 4096,
                },
                0,
            ),
            Err(ArrayError::Geometry(
                "replacement device length is not aligned to its io_align"
            ))
        ));
        assert!(matches!(
            fake_core.replace_data_disk_at_cursor(
                0,
                FakeGeomDev {
                    len: len - 4096,
                    align: 4096,
                },
                0,
            ),
            Err(ArrayError::Geometry("replacement device too small"))
        ));
    }

    #[test]
    fn disk_health_names_and_intent_degraded_count() {
        assert_eq!(DiskHealth::Healthy.name(), "healthy");
        assert_eq!(DiskHealth::Failed.name(), "failed");
        assert_eq!(DiskHealth::Absent.name(), "absent");
        assert_eq!(DiskHealth::Rebuilding.name(), "rebuilding");
        assert_eq!(DiskHealth::Syncing.name(), "syncing");
        assert_eq!(DiskHealth::Clearing.name(), "clearing");
        assert_eq!(DiskHealth::ClearingFailed.name(), "clearing_failed");

        let region = 8192u64;
        let disk_len = 32 * 1024usize;
        let params = IntentParams::new([0x42; 16], [0x51; 16], region, disk_len as u64 / region);
        let ilen = params.device_len_required() as usize;
        let i0_dev = MemDev::with_align(ilen, 4096);
        let i1_dev = MemDev::with_align(ilen, 4096);
        let i0 = smol::block_on(IntentLog::create(i0_dev.clone(), params.clone())).unwrap();
        let i1 = smol::block_on(IntentLog::create(i1_dev.clone(), params.clone())).unwrap();

        let core = ArrayCore::new(
            ArrayLayout::new(region, 2, 2).unwrap(),
            DEFAULT_IO_ALIGN,
            dense_data(vec![
                MemDev::with_align(disk_len, 4096),
                MemDev::with_align(disk_len, 4096),
            ]),
            dense_parity(
                vec![
                    MemDev::with_align(disk_len, 4096),
                    MemDev::with_align(disk_len, 4096),
                ],
                vec![i0, i1],
            ),
        )
        .unwrap();

        core.set_parity_intent_location(
            0,
            IntentLocation::External,
            ExternalIntentErrorPolicy::DegradeIntent,
        );
        core.set_parity_intent_location(
            1,
            IntentLocation::External,
            ExternalIntentErrorPolicy::DegradeIntent,
        );
        assert_eq!(core.intent_degraded_count(), 0);

        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };
        let mut w = AlignedBuf::new(4096);
        w.as_mut_slice().fill(0x42);

        i0_dev.set_fail_write(Some(eio));
        smol::block_on(core.write(0, 0, &w)).unwrap();
        assert_eq!(core.intent_degraded_count(), 1);

        i1_dev.set_fail_write(Some(eio));
        smol::block_on(core.write(0, region, &w)).unwrap();
        assert_eq!(core.intent_degraded_count(), 2);

        // Replacing parity 0 clears its intent_degraded latch, dropping count to 1.
        core.fail_disk(DiskRef::Parity(0));
        let fresh_log = smol::block_on(IntentLog::create(MemDev::new(ilen), params)).unwrap();
        core.replace_parity_disk(0, MemDev::with_align(disk_len, 4096), fresh_log)
            .unwrap();
        assert_eq!(core.intent_degraded_count(), 1);
    }
}
