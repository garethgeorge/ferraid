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
//! Data disks are always ground truth. There are no per-granule content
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
//! 1. lock the covered granule range (stripe lock — serializes against
//!    writes to the same granules on *any* vdev, which share parity bytes)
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
//! `parity_cover`, and the final granule is clamped to `span = (parity_cover -
//! gstart).min(granule_size)` when `parity_cover` is not a multiple of
//! `granule_size`. Recovery, reconstruction, rebuild, and scrub all apply this
//! same convention.
//!
//! ## Initial sync
//! Freshly-created arrays have never-synced parity, and nothing else in the
//! format records that. The formatter therefore marks EVERY region dirty at
//! create time; the first `recover()` performs the initial parity sync using
//! the ordinary dirty-region machinery. Never skip this: without it, a
//! degraded read of never-written space would "reconstruct" garbage.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::rc::Rc;

use crate::bitset::Bitset;
use crate::blockdev::{AlignedBuf, BlockDev, DevError, PooledBuf, ScratchPool};
use crate::disk_ref::DiskRef;
use crate::intent::{IntentError, IntentLog};
use crate::layout::ArrayLayout;
use crate::parity::{ParityCode, ParityError};
use crate::range_lock::RangeLockTable;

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

/// Array-level activity totals (sums of every disk's [`DiskMetrics`]).
/// Serde value type: this exact struct is what status carries over the wire.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArrayStats {
    // Guest-level totals across all data vdevs
    pub guest_reads: u64,
    pub guest_writes: u64,
    pub guest_read_bytes: u64,
    pub guest_write_bytes: u64,
    pub degraded_reads: u64,
    pub reconstructed_granules: u64,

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

/// Per-member health.
///
/// `Rebuilding` semantics differ by role. A rebuilding DATA vdev serves
/// reads by reconstruction (correct regardless of rebuild progress) and
/// rejects guest writes — an RMW old-data read against the unfilled spare
/// would fold garbage into shared parity. A rebuilding PARITY disk keeps
/// receiving live RMW delta writes: behind the rebuild cursor they keep the
/// rebuilt region current, ahead of it they scribble on garbage the rebuild
/// overwrites anyway.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiskHealth {
    Healthy,
    Failed,
    /// The disk's physical device is GONE (a degraded start where the disk
    /// vanished). Its bytes are NOT available — the caller backs the slot with
    /// an inert placeholder purely to keep the positional geometry — so
    /// recovery reconstructs an `Absent` disk's shards from the survivors
    /// instead of reading the placeholder (reading it would fold garbage into
    /// parity and destroy the real data's reconstructability). Otherwise
    /// behaves like `Failed` (no writes, no trust, reads reconstruct). This is
    /// a transient degraded state: the member stays `Absent` until the disk is
    /// `replace`d with a new device, or returned and `reattach`ed. A merely
    /// `Failed` disk whose device is still readable is NOT absent — recovery
    /// reads its frozen bytes.
    Absent,
    Rebuilding,
}

impl DiskHealth {
    /// Human-readable lowercase name.
    pub fn name(&self) -> &'static str {
        match self {
            DiskHealth::Healthy => "healthy",
            DiskHealth::Failed => "failed",
            DiskHealth::Absent => "absent",
            DiskHealth::Rebuilding => "rebuilding",
        }
    }
}

use crate::blockdev::DevResult;
pub use crate::disk::parity::{ExternalIntentErrorPolicy, IntentLocation};
use crate::disk::{DataDiskManager, DiskMetrics, ManagedDisk, ParityDiskManager};
use std::cell::Cell;

// The background sweeps live in their own submodules; each owns its state +
// progress/report types and its `impl ArrayCore` step method (child modules
// can reach ArrayCore's private fields/methods, so no accessors).
mod rebuild;
mod recover;
mod scrub;
pub mod status;
mod verify;

pub use rebuild::RebuildReport;
pub use recover::RecoveryReport;
pub use scrub::{SCRUB_REPAIR_SAMPLE_CAP, ScrubReport};
pub use status::{BoundedSample, OpKind, OpReport, OpUnit, Progress};
pub use verify::{VERIFY_MISMATCH_SAMPLE_CAP, VerifyReport};

use rebuild::RebuildState;
use recover::RecoverState;
use scrub::ScrubState;
use verify::VerifyState;

pub struct ArrayCore<D: BlockDev, M: BlockDev = D> {
    layout: ArrayLayout,
    data: Vec<DataDiskManager<D>>,
    /// Each parity disk owns its own write-intent log (see `ParityDiskManager`).
    parity: Vec<ParityDiskManager<D, M>>,
    /// IO-aligned parity coverage: `align_up(max data len, io_align)`.
    parity_cover: u64,
    code: RefCell<ParityCode>,
    locks: RangeLockTable,
    rebuild: RefCell<Option<RebuildState>>,
    /// In-flight scrub state: report plus retained `N + 2P` sweep buffers.
    scrub: RefCell<Option<ScrubState>>,
    /// In-flight read-only verify state: report plus retained `N + P` sweep buffers.
    verify: RefCell<Option<VerifyState>>,
    recover_state: RefCell<Option<RecoverState>>,
    /// Caller-injected logical time (the daemon feeds a monotonic clock, the
    /// sim feeds test-chosen ticks). Consumed by the dwell logic.
    now_ticks: Cell<u64>,
    /// Monotonic write generation counter. Bumped under the stripe lock BEFORE
    /// `disk.write_at` and again on write exit so `clear_idle` can detect any
    /// write that overlapped or followed `flush_all_writable()` — even when
    /// `dwell_ticks == 0` or a parity write failed transiently.
    write_gen: Cell<u64>,
    /// Per-region latest `write_gen` observed under the stripe lock.
    region_write_gen: RefCell<BTreeMap<u64, u64>>,
    /// Regions where `disk.write_at` succeeded but a writable parity write
    /// failed transiently (leaving `data != parity` in that region). Pinned
    /// here so `clear_idle` and `settle_parity_logs` NEVER clear their dirty
    /// bits until `recover()` recomputes parity from data.
    parity_unsettled: RefCell<BTreeSet<u64>>,
    /// Per-region tick of the most recent write, for dwell-based clearing.
    /// Absent entry == "not written since open" (idle).
    ///
    /// Mostly informational: this map only *schedules* clearing (which
    /// regions `clear_idle` considers, and the conservative skip of regions
    /// re-stamped after its flush — sound because writes stamp under their
    /// stripe lock before acking). Crash safety never rests on it — the
    /// durable intent bitset is the source of truth: recovery recomputes
    /// every region whose bit is set, and bits are only cleared after the
    /// covering flush. Losing or over-stamping this map can only delay
    /// clearing or cause extra recovery work, never a write hole.
    last_write: RefCell<BTreeMap<u64, u64>>,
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

impl<D: BlockDev, M: BlockDev> ArrayCore<D, M> {
    pub fn new(
        layout: ArrayLayout,
        data_devs: Vec<D>,
        parity_devs: Vec<D>,
        intents: Vec<IntentLog<M>>,
    ) -> Result<Rc<Self>, ArrayError> {
        Self::new_with_optional_intents(
            layout,
            data_devs,
            parity_devs,
            intents.into_iter().map(Some).collect(),
        )
    }

    /// Construct an `ArrayCore` where parity slots that are already `Failed`
    /// at boot (dead drives or inert stand-ins) may supply `None` instead of
    /// opening/formatting an intent log. Any `None` parity slot starts
    /// `DiskHealth::Failed` immediately so zero IO ever reaches it until
    /// `replace_disk` installs a fresh device and intent log.
    pub fn new_with_optional_intents(
        layout: ArrayLayout,
        data_devs: Vec<D>,
        parity_devs: Vec<D>,
        intents: Vec<Option<IntentLog<M>>>,
    ) -> Result<Rc<Self>, ArrayError> {
        if data_devs.len() != layout.num_data() as usize {
            return Err(ArrayError::Geometry("data device count != layout"));
        }
        if parity_devs.len() != layout.num_parity() as usize {
            return Err(ArrayError::Geometry("parity device count != layout"));
        }
        if intents.len() != parity_devs.len() {
            return Err(ArrayError::Geometry("intent log count != parity count"));
        }
        let g = layout.granule_size();
        let max_data_len = data_devs.iter().map(|d| d.len_bytes()).max().unwrap_or(0);
        let io_align = data_devs
            .iter()
            .chain(parity_devs.iter())
            .map(|d| d.io_align() as u64)
            .max()
            .unwrap_or(crate::blockdev::BLOCK_ALIGN as u64)
            .max(2);
        if !io_align.is_power_of_two() || io_align > g {
            return Err(ArrayError::Geometry("unsupported device io_align"));
        }
        let parity_cover = crate::layout::align_up(max_data_len, io_align);
        if parity_devs.iter().any(|p| p.len_bytes() < parity_cover) {
            return Err(ArrayError::Geometry(
                "parity device smaller than aligned max data length",
            ));
        }
        let code =
            ParityCode::new(data_devs.len(), parity_devs.len()).map_err(ArrayError::Parity)?;
        for intent in intents.iter().flatten() {
            if intent.params().region_size() != layout.region_size() {
                return Err(ArrayError::Geometry("intent log region size != layout"));
            }
            if intent.params().region_count() < parity_cover.div_ceil(layout.region_size()) {
                return Err(ArrayError::Geometry("intent log covers too few regions"));
            }
        }

        let data = data_devs
            .into_iter()
            .enumerate()
            .map(|(i, d)| DataDiskManager::new(DiskRef::Data(i as u32), d))
            .collect();
        let parity = parity_devs
            .into_iter()
            .zip(intents)
            .enumerate()
            .map(|(j, (d, intent))| match intent {
                Some(log) => ParityDiskManager::new(DiskRef::Parity(j as u32), d, log),
                None => ParityDiskManager::new_failed_without_intent(DiskRef::Parity(j as u32), d),
            })
            .collect();

        Ok(Rc::new(Self {
            layout,
            data,
            parity,
            parity_cover,
            code: RefCell::new(code),
            locks: RangeLockTable::new(),
            rebuild: RefCell::new(None),
            scrub: RefCell::new(None),
            verify: RefCell::new(None),
            recover_state: RefCell::new(None),
            now_ticks: Cell::new(0),
            write_gen: Cell::new(0),
            region_write_gen: RefCell::new(BTreeMap::new()),
            parity_unsettled: RefCell::new(BTreeSet::new()),
            last_write: RefCell::new(BTreeMap::new()),
            // 32 buffers comfortably covers the deepest realistic op overlap
            // (queue-depth writes at 3-ish buffers each is bounded by the
            // ublk queue depth upstream); beyond that, get() falls back to
            // plain allocation.
            scratch: RefCell::new(ScratchPool::new(32)),
        }))
    }

    pub fn layout(&self) -> &ArrayLayout {
        &self.layout
    }

    /// IO-aligned byte extent covered by parity (`align_up(max data len, io_align)`).
    pub fn parity_cover(&self) -> u64 {
        self.parity_cover
    }

    /// Byte length of the codeword at `granule` (clamped to `parity_cover` on
    /// the final partial granule). Always non-zero, even, and a multiple of
    /// `io_align` for `granule < parity_cover.div_ceil(granule_size)`.
    pub(super) fn granule_span(&self, granule: u64) -> usize {
        let g = self.layout.granule_size();
        let gstart = self.layout.granule_start(granule);
        self.parity_cover.saturating_sub(gstart).min(g) as usize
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

    pub fn vdev_len(&self, vdev: usize) -> Option<u64> {
        self.data.get(vdev).map(|d| d.len())
    }

    /// Effective logical IO alignment for `vdev`: the maximum of `vdev`'s own
    /// alignment and every parity member's alignment (since RMW writes touch
    /// parity at the exact `[off, off+len)` of the guest write).
    pub fn vdev_io_align(&self, vdev: usize) -> Option<u32> {
        let d_align = self.data.get(vdev)?.io_align();
        let p_align = self
            .parity
            .iter()
            .map(|p| p.io_align())
            .max()
            .unwrap_or(d_align);
        Some(d_align.max(p_align))
    }

    /// Array-level activity totals, summed on demand from every disk's own
    /// [`DiskMetrics`] — metrics are owned by the disk that produced them,
    /// never accumulated in a global bag.
    pub fn stats(&self) -> ArrayStats {
        let mut out = ArrayStats::default();
        for d in self.all_disks() {
            let m = d.metrics();
            out.guest_reads += m.guest_reads;
            out.guest_writes += m.guest_writes;
            out.guest_read_bytes += m.guest_read_bytes;
            out.guest_write_bytes += m.guest_write_bytes;
            out.degraded_reads += m.degraded_reads;
            out.reconstructed_granules += m.reconstructed_granules;
            out.dev_reads += m.dev_reads;
            out.dev_writes += m.dev_writes;
            out.dev_read_bytes += m.dev_read_bytes;
            out.dev_write_bytes += m.dev_write_bytes;
            out.dev_flushes += m.dev_flushes;
            out.intent_reads += m.intent_reads;
            out.intent_writes += m.intent_writes;
            out.intent_bytes += m.intent_bytes;
            out.intent_flushes += m.intent_flushes;
            out.inflight = out.inflight.saturating_add(m.inflight);
            out.disks_failed += m.failed;
            out.read_errors += m.read_errors;
            out.write_errors += m.write_errors;
            out.transient_errors += m.transient_errors;
            out.intent_errors += m.intent_errors;
        }
        out
    }

    /// Per-disk activity counters, data disks then parity disks (each owned
    /// by the disk that produced them; this is the un-summed form of
    /// [`Self::stats`], for per-member status).
    pub fn disk_metrics(&self) -> Vec<(DiskRef, DiskMetrics)> {
        self.all_disks().map(|d| (d.id(), d.metrics())).collect()
    }

    /// Every disk (data then parity) as `&ManagedDisk`, for health and metric
    /// aggregation.
    fn all_disks(&self) -> impl Iterator<Item = &ManagedDisk<D>> {
        self.data
            .iter()
            .map(|d| d.disk())
            .chain(self.parity.iter().map(|p| p.disk()))
    }

    /// Live (non-Failed) parity disks — those that take writes, intent marks,
    /// and flushes. For a parity disk "not Failed" and "accepts writes"
    /// coincide (a Rebuilding parity disk keeps receiving delta writes).
    fn writable_parity(&self) -> impl Iterator<Item = &ParityDiskManager<D, M>> {
        self.parity.iter().filter(|p| p.accepts_writes())
    }

    /// Strictly healthy parity disks with non-degraded intent logs — the ONLY
    /// parity disks eligible to clear dirty bits or record a clean shutdown
    /// (`clear_idle` and `settle_parity_logs`). A `Rebuilding` parity disk must
    /// keep its all-dirty log intact until rebuild finishes and promotes it to
    /// `Healthy`; an external-intent parity disk with `intent_degraded == true` must
    /// never clear dirty bits or claim `clean_shutdown = true`.
    fn healthy_parity(&self) -> impl Iterator<Item = &ParityDiskManager<D, M>> {
        self.parity
            .iter()
            .filter(|p| p.healthy() && !p.intent_degraded())
    }

    /// Regions dirty on ANY strictly-healthy parity member's log (used by
    /// `clear_idle` so a `Rebuilding` parity disk's all-dirty bitmap neither
    /// gets cleared nor triggers useless flush passes).
    #[cfg_attr(feature = "canary-rebuilding-parity-clear", allow(dead_code))]
    fn healthy_dirty_region_union(&self) -> Bitset {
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

    /// Stamp `write_gen`, `region_write_gen`, and `last_write` for `regions`
    /// (caller holds the stripe lock).
    fn stamp_regions(&self, regions: Range<u64>) {
        let wgen = self.write_gen.get().wrapping_add(1);
        self.write_gen.set(wgen);
        let now = self.now_ticks.get();
        let mut rgen = self.region_write_gen.borrow_mut();
        let mut lw = self.last_write.borrow_mut();
        for r in regions {
            rgen.insert(r, wgen);
            lw.insert(r, now);
        }
    }

    /// Live (non-Failed) data disks — those that receive flushes. A Rebuilding
    /// data disk is flushed to make its rebuilt content durable even though it
    /// rejects guest writes.
    fn writable_data(&self) -> impl Iterator<Item = &DataDiskManager<D>> {
        self.data.iter().filter(|d| d.writable())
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
    /// log, returning only when each mark is durable on its own disk. A
    /// fatal log-IO error fails that parity member (classified and recorded
    /// inside `ParityDiskManager::mark_dirty`); a transient error fails the
    /// request. Zero writable parity members ⇒ nothing to protect, no IO.
    async fn mark_regions_dirty(&self, regions: Range<u64>) -> Result<(), ArrayError> {
        for p in self.writable_parity() {
            match p.mark_dirty(regions.clone()).await {
                Ok(()) => {}
                // OnDisk: fatal intent IO error already recorded and
                // marked this parity disk Failed (`!p.accepts_writes()`).
                // External + FailClosed keeps the parity disk Healthy and MUST
                // propagate the error to fail the guest write closed.
                Err(IntentError::Dev(e)) if e.is_fatal() && !p.accepts_writes() => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }

    fn member(&self, disk: DiskRef) -> &ManagedDisk<D> {
        match disk {
            DiskRef::Data(i) => self.data[i as usize].disk(),
            DiskRef::Parity(j) => self.parity[j as usize].disk(),
        }
    }

    /// Run `op` against every WRITABLE parity member in index order, applying
    /// the one parity-IO failure policy shared by the write, flush, and
    /// recovery paths: a Failed member is skipped; a FATAL device error fails
    /// that parity member (the disk self-marks inside its IO methods) and the
    /// loop continues (redundancy degrades, the operation still completes — a
    /// lost parity disk never fails a guest write); a transient error aborts
    /// and propagates. Centralizing this keeps the policy in one place
    /// instead of re-deriving it at every parity-touching site.
    async fn for_each_writable_parity<F>(&self, mut op: F) -> Result<(), ArrayError>
    where
        F: AsyncFnMut(usize, &ParityDiskManager<D, M>) -> DevResult<()>,
    {
        for (j, p) in self.parity.iter().enumerate() {
            if !p.accepts_writes() {
                continue;
            }
            match op(j, p).await {
                Ok(()) => {}
                // Already marked Failed by ManagedDisk; degrade and continue.
                Err(e) if e.is_fatal() => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }

    pub fn health(&self) -> Vec<(DiskRef, DiskHealth)> {
        self.all_disks().map(|d| (d.id(), d.health())).collect()
    }

    /// Current health of data disk `vdev`, with zero heap allocations.
    pub fn data_health(&self, vdev: usize) -> Option<DiskHealth> {
        self.data.get(vdev).map(|d| d.health())
    }

    /// Number of member disks currently in [`DiskHealth::Failed`], with zero
    /// heap allocations.
    pub fn failed_disk_count(&self) -> usize {
        self.all_disks()
            .filter(|d| d.health() == DiskHealth::Failed)
            .count()
    }

    /// Number of parity members whose intent log has entered
    /// `intent_degraded` mode, with zero heap allocations.
    pub fn intent_degraded_count(&self) -> usize {
        (0..self.parity.len())
            .filter(|&j| self.parity_intent_degraded(j))
            .count()
    }

    /// Administratively fail a disk and immediately release its device handle
    /// (plus intent log handle for parity).
    pub fn fail_disk(&self, disk: DiskRef) {
        match disk {
            DiskRef::Data(i) => self.data[i as usize].fail(),
            DiskRef::Parity(j) => self.parity[j as usize].fail(),
        }
    }

    /// Transition a member to `Failed` while retaining a data member's device
    /// handle so `recover()` can read its frozen bytes before releasing it via
    /// `release_failed_devices()`. Failed parity members are never read by
    /// recovery and drop both device and intent handles immediately.
    pub fn fail_disk_for_recovery(&self, disk: DiskRef) {
        match disk {
            DiskRef::Data(i) => self.data[i as usize].mark_failed_for_recovery(),
            DiskRef::Parity(j) => self.parity[j as usize].fail(),
        }
    }

    /// Mark a member ABSENT (a degraded start where the disk vanished and its
    /// slot holds an inert stand-in): immediately drops its device handle (and
    /// intent log handle for parity) so recovery reconstructs it from the
    /// survivors rather than reading the stand-in. See [`DiskHealth::Absent`].
    pub fn mark_absent(&self, disk: DiskRef) {
        match disk {
            DiskRef::Data(i) => self.data[i as usize].mark_absent(),
            DiskRef::Parity(j) => self.parity[j as usize].mark_absent(),
        }
    }

    /// Release all device (and parity intent) handles on members currently in
    /// `Failed` or `Absent` state (called once `recover_step` finishes).
    pub(super) fn release_failed_devices(&self) {
        for d in &self.data {
            if matches!(d.health(), DiskHealth::Failed | DiskHealth::Absent) {
                d.drop_dev();
            }
        }
        for p in &self.parity {
            if matches!(p.health(), DiskHealth::Failed | DiskHealth::Absent) {
                p.drop_dev();
                p.drop_intent();
            }
        }
    }

    fn check_request(&self, vdev: usize, off: u64, len: usize) -> Result<(), ArrayError> {
        let disk = self.data.get(vdev).ok_or(ArrayError::NoSuchDevice)?;
        let align = self.vdev_io_align(vdev).unwrap_or(disk.io_align()) as u64;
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
    /// protect against). Unhealthy vdevs are served by reconstruction.
    pub async fn read(
        &self,
        vdev: usize,
        off: u64,
        buf: &mut AlignedBuf,
    ) -> Result<(), ArrayError> {
        self.check_request(vdev, off, buf.len())?;
        self.data[vdev].note_guest_read(buf.len() as u64);

        if !self.data[vdev].healthy() {
            return self.degraded_read(vdev, off, buf).await;
        }

        match self.data[vdev].read_at(off, buf).await {
            Ok(()) => Ok(()),
            // The disk marked itself Failed; serve the read by reconstruction.
            Err(e) if e.is_fatal() => self.degraded_read(vdev, off, buf).await,
            Err(e) => Err(e.into()),
        }
    }

    /// Write `data.len()` bytes at `off` on vdev, maintaining parity.
    /// Returns when data and parity writes have completed (accepted, not
    /// durable — see `flush`).
    pub async fn write(&self, vdev: usize, off: u64, data: &AlignedBuf) -> Result<(), ArrayError> {
        self.check_request(vdev, off, data.len())?;
        let disk = &self.data[vdev];
        // Failed disks cannot accept writes; rebuilding disks cannot either —
        // the RMW old-data read would see the unfilled spare.
        if !disk.accepts_guest_writes() {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        let len = data.len();
        disk.note_guest_write(len as u64);
        let end = off + len as u64;

        let granules = self.layout.granule_index(off)..self.layout.granule_index(end - 1) + 1;
        let _guard = self.locks.lock(granules.clone()).await;

        // Write-hole protection: the covered regions must be durably marked
        // dirty on every writable parity member's own log BEFORE any
        // data/parity write below lands (already-durable regions cost no IO).
        let regions = self.layout.region_index(off)..self.layout.region_index(end - 1) + 1;
        // CANARY: the feature deliberately opens the write hole so the fuzz
        // harness can prove it detects one. Never ships enabled.
        #[cfg(not(feature = "canary-skip-intent"))]
        self.mark_regions_dirty(regions.clone()).await?;

        // Old data over the exact write range (the request never extends
        // past the vdev, so no zero-extension is needed here). Any error
        // fails the request; a fatal one also failed the disk (self-marked).
        // Scratch buffers come from the recycle pool via RAII `PooledBuf`;
        // the full read_at overwrites any reused contents.
        let mut old_data = ScratchPool::take_pooled(&self.scratch, len);
        disk.read_at(off, &mut old_data).await?;

        // Old parity over the exact range, per healthy parity device. A
        // failed parity member's buffer is never read or written below, but
        // a REUSED buffer holds stale garbage where a fresh one held zeros —
        // so zero the skipped ones to keep the contents-invariant identical.
        let mut old_parity: Vec<PooledBuf<'_>> = (0..self.parity.len())
            .map(|_| ScratchPool::take_pooled(&self.scratch, len))
            .collect();
        for (j, p) in self.parity.iter().enumerate() {
            if !p.accepts_writes() {
                old_parity[j].zero();
            }
        }
        self.for_each_writable_parity(async |j, p| p.read_at(off, &mut old_parity[j]).await)
            .await?;

        // delta = old ⊕ new over the written range, computed IN PLACE:
        // nothing reads old_data past this point, so it becomes the delta
        // (one allocation and one full copy saved on every write).
        crate::parity::xor_into(old_data.as_mut_slice(), data.as_slice());
        let delta = old_data;

        // Patch the per-parity deltas onto the old parity in place:
        // old_parity[j] becomes the new parity.
        if self.code.borrow().is_xor() {
            // XOR (P = 1) fast path: the single parity's delta IS the data
            // delta — the generic path below would memcpy it into a scratch
            // buffer only to xor that scratch in. Fold it straight in. A
            // Failed parity member keeps its zeroed placeholder and is
            // skipped by the write fan-out below, exactly as the generic
            // path leaves it.
            crate::parity::xor_into(old_parity[0].as_mut_slice(), delta.as_slice());
        } else {
            // RS: per-parity deltas (linear RS on the sparse delta). Pool
            // scratch is safe: encode_delta overwrites every output shard.
            let mut pdeltas: Vec<PooledBuf<'_>> = (0..self.parity.len())
                .map(|_| ScratchPool::take_pooled(&self.scratch, len))
                .collect();
            {
                let mut code = self.code.borrow_mut();
                let mut outs: Vec<&mut [u8]> =
                    pdeltas.iter_mut().map(|b| b.as_mut_slice()).collect();
                code.encode_delta(vdev, delta.as_slice(), &mut outs)?;
            }
            for (j, pd) in pdeltas.iter().enumerate() {
                crate::parity::xor_into(old_parity[j].as_mut_slice(), pd.as_slice());
            }
            // `pdeltas` return to `self.scratch` automatically on scope exit.
        }
        // The delta's last read was the parity patch above; return it early.
        drop(delta);

        // Stamp regions BEFORE issuing `disk.write_at` and again on every exit
        // path (via `_stamp_guard`, which drops BEFORE `_guard` releases the
        // stripe lock): guarantees `clear_idle` never clears a region whose
        // write overlapped or followed its flush, even on transient errors or
        // when `dwell_ticks == 0`.
        struct WriteStampGuard<'a, D: BlockDev, M: BlockDev> {
            core: &'a ArrayCore<D, M>,
            regions: Range<u64>,
        }
        impl<D: BlockDev, M: BlockDev> Drop for WriteStampGuard<'_, D, M> {
            fn drop(&mut self) {
                self.core.stamp_regions(self.regions.clone());
            }
        }
        self.stamp_regions(regions.clone());
        let _stamp_guard = WriteStampGuard {
            core: self,
            regions: regions.clone(),
        };

        // Write new data and new parity (exact range). The ordering is
        // load-bearing: a FATAL data write failure marks the disk Failed
        // (self-marked in ManagedDisk) and fails the request BEFORE any
        // parity write is issued (nothing acked, old parity still
        // consistent); a transient data error fails the request without
        // failing the disk. A FATAL parity write failure only degrades
        // redundancy — the write still succeeds.
        // CANARY: swallow the data-write error (treat a failed write as
        // acked). Only reachable when a write actually errors, so the fuzz
        // harness can only trip it via the fault-injection phase — proving
        // that coverage catches a bug the crash-only phases cannot. Never
        // ships enabled.
        #[cfg(not(feature = "canary-ignore-write-error"))]
        disk.write_at(off, data).await?;
        #[cfg(feature = "canary-ignore-write-error")]
        let _ = disk.write_at(off, data).await;
        if let Err(e) = self
            .for_each_writable_parity(async |j, p| p.write_at(off, &old_parity[j]).await)
            .await
        {
            // Data write landed (at least in volatile cache), but a parity
            // write failed transiently (`data != parity` in these regions).
            // Pin them unsettled so `clear_idle` and `settle_parity_logs`
            // never clear their dirty bits — recovery must recompute parity.
            self.parity_unsettled.borrow_mut().extend(regions);
            return Err(e);
        }
        // `old_parity` returns to `self.scratch` automatically via `PooledBuf::drop`.

        Ok(())
    }

    /// Durability barrier for vdev: everything acked on it before this call
    /// survives a crash once this returns. Parity devices are flushed too so
    /// redundancy of the flushed data is itself durable.
    pub async fn flush(&self, vdev: usize) -> Result<(), ArrayError> {
        let disk = self.data.get(vdev).ok_or(ArrayError::NoSuchDevice)?;
        if !disk.healthy() {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        // A fatal flush error fails the disk (self-marked) and the request.
        disk.flush().await?;
        self.for_each_writable_parity(async |_, p| p.flush().await)
            .await?;
        // The intent log is deliberately NOT touched here: dirty regions are
        // recovery's problem by construction, and guest fsyncs must not pay
        // for metadata IO.
        Ok(())
    }

    /// Flush every writable data disk, then every writable parity disk
    /// (whole devices — no ranged barrier exists). This is the FIRST half of
    /// the settlement ordering invariant: dirty intent bits may only be
    /// cleared once the data and parity they cover are durable, so a torn
    /// clear can only ever re-run recovery (the safe direction). Parity flush
    /// uses the degrade-and-continue policy so one dying parity disk on `P>=2`
    /// never blocks settling survivors.
    async fn flush_all_writable(&self) -> Result<(), ArrayError> {
        for d in self.writable_data() {
            d.flush().await?;
        }
        self.for_each_writable_parity(async |_, p| p.flush().await)
            .await?;
        Ok(())
    }

    /// The SECOND half of the settlement invariant: each strictly-HEALTHY
    /// parity member's log clears its own settled dirty bits and records its
    /// own clean shutdown — LAST, strictly after the covering flushes.
    ///
    /// - `Rebuilding` parity members are skipped: their all-dirty intent log
    ///   must remain intact until rebuild finishes and promotes them `Healthy`.
    /// - Regions pinned in `parity_unsettled` (from a transient parity write
    ///   error) stay dirty, and `set_clean_shutdown` is skipped for any parity
    ///   disk that still carries dirty bits so the next boot's `recover()`
    ///   recomputes them from data.
    /// - A fatal intent-log IO error marks that parity disk `Failed` (via
    ///   `ParityDiskManager`) and continues to the surviving parity disks so
    ///   one flaky parity disk never wedges recovery or clean stop on `P>=2`.
    async fn settle_parity_logs(&self) -> Result<(), ArrayError> {
        let unsettled = self.parity_unsettled.borrow().clone();
        for p in self.healthy_parity() {
            if p.intent_degraded() {
                continue;
            }
            let dirty: Vec<u64> = p
                .dirty_regions()
                .into_iter()
                .filter(|r| !unsettled.contains(r))
                .collect();
            if !dirty.is_empty() {
                match p.clear_dirty(&dirty).await {
                    Ok(()) => {}
                    Err(IntentError::Dev(e)) if e.is_fatal() => continue,
                    Err(e) => return Err(e.into()),
                }
            }
            if !p.intent_degraded() && p.dirty_regions().is_empty() {
                match p.set_clean_shutdown().await {
                    Ok(()) => {}
                    Err(IntentError::Dev(e)) if e.is_fatal() => continue,
                    Err(e) => return Err(e.into()),
                }
            }
        }
        Ok(())
    }

    /// Full settle for clean shutdown: flush every device, then clear every
    /// strictly-healthy parity member's log and record its clean shutdown (the
    /// flush-first/clear-last invariant — see [`Self::flush_all_writable`]).
    /// The caller guarantees quiescence (no in-flight writes).
    pub async fn settle(&self) -> Result<(), ArrayError> {
        self.flush_all_writable().await?;
        self.settle_parity_logs().await?;
        self.last_write.borrow_mut().clear();
        Ok(())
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
    /// Ordering per region (the settle rule, made concurrent-safe): snapshot
    /// `write_gen` and flush data + parity FIRST (once, for the whole batch),
    /// then under each region's stripe lock skip if the region is pinned
    /// unsettled, if any write touched it since before the flush
    /// (`region_write_gen[r] > gen_before` — closes `dwell_ticks == 0` too),
    /// or if it is no longer idle; only then clear on `healthy_parity()`. A
    /// torn clear merely re-runs recovery for that region — the safe direction.
    pub async fn clear_idle(&self, now_ticks: u64, dwell_ticks: u64) -> Result<u64, ArrayError> {
        self.now_ticks.set(now_ticks);
        let now = now_ticks;
        let is_idle = |lw: &BTreeMap<u64, u64>, r: u64| {
            lw.get(&r)
                .is_none_or(|&t| now.saturating_sub(t) >= dwell_ticks)
        };

        // Snapshot write generation BEFORE flushing so any write whose data
        // could land during/after `flush_all_writable` is unconditionally
        // detected under the per-region stripe lock below (even if
        // `dwell_ticks == 0`).
        let gen_before = self.write_gen.get();

        // Candidate pass (no locks): dirty on any strictly-HEALTHY parity log,
        // not pinned unsettled, and idle past the dwell.
        let candidates: Vec<u64> = {
            let lw = self.last_write.borrow();
            let unsettled = self.parity_unsettled.borrow();
            #[cfg(not(feature = "canary-rebuilding-parity-clear"))]
            let dirty = self.healthy_dirty_region_union();
            // CANARY: includes Rebuilding parity disks in the candidate pass so
            // `clear_idle` strips un-rebuilt dirty bits before rebuild finishes.
            // Never ships enabled.
            #[cfg(feature = "canary-rebuilding-parity-clear")]
            let dirty = self.dirty_region_union();
            dirty
                .ones()
                .filter(|&r| !unsettled.contains(&r) && is_idle(&lw, r))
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
        self.flush_all_writable().await?;

        let gpr = self.layout.granules_per_region();
        let mut cleared = 0u64;
        for r in candidates {
            // One region at a time: the stripe lock is all-or-nothing over
            // one contiguous range (no hold-and-wait ⇒ no deadlock).
            let _guard = self.locks.lock(r * gpr..(r + 1) * gpr).await;
            // Re-check under the lock: skip if pinned unsettled, if any write
            // touched this region since before our flush (handles `dwell == 0`
            // and transient errors), or if re-stamped within the dwell.
            if self.parity_unsettled.borrow().contains(&r)
                || self
                    .region_write_gen
                    .borrow()
                    .get(&r)
                    .is_some_and(|&g| g > gen_before)
                || !is_idle(&self.last_write.borrow(), r)
            {
                continue;
            }
            let mut cleared_any = false;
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
                if p.is_dirty(r) {
                    match p.clear_dirty(&[r]).await {
                        Ok(()) => {
                            if !p.intent_degraded() {
                                cleared_any = true;
                            }
                        }
                        // Already recorded error + marked Failed by ParityDiskManager.
                        Err(IntentError::Dev(e)) if e.is_fatal() => continue,
                        Err(e) => return Err(e.into()),
                    }
                }
            }
            if cleared_any {
                self.last_write.borrow_mut().remove(&r);
                cleared += 1;
            }
        }
        Ok(cleared)
    }

    /// Read the data half of the codeword at granule start `gstart`: one shard
    /// per data disk matching each buffer's current visible length (`span <=
    /// granule_size`, clamped to `parity_cover` on the final partial granule),
    /// applying the zero-extension convention unconditionally via
    /// `read_zero_extended` (a disk shorter than the offset contributes
    /// implicit zeros — see the module docs; this is THE definition, don't
    /// re-derive it with length guards at call sites). A fatal read error marks
    /// the disk Failed (self-marked) and propagates; the caller decides whether
    /// that aborts the sweep.
    async fn read_data_codeword(
        &self,
        gstart: u64,
        shards: &mut [AlignedBuf],
    ) -> Result<(), ArrayError> {
        debug_assert_eq!(shards.len(), self.data.len());
        debug_assert!(
            shards
                .iter()
                .all(|s| !s.is_empty() && s.len() as u64 <= self.layout.granule_size())
        );
        for (disk, shard) in self.data.iter().zip(shards.iter_mut()) {
            disk.read_zero_extended(gstart, shard).await?;
        }
        Ok(())
    }

    /// Encode the parity half of a codeword from the data `shards` into
    /// `parity_out` (one equal-length buffer per parity member).
    fn encode_parity(
        &self,
        shards: &[AlignedBuf],
        parity_out: &mut [AlignedBuf],
    ) -> Result<(), ArrayError> {
        let refs: Vec<&[u8]> = shards.iter().map(|b| b.as_slice()).collect();
        let mut outs: Vec<&mut [u8]> = parity_out.iter_mut().map(|b| b.as_mut_slice()).collect();
        self.code.borrow_mut().encode(&refs, &mut outs)?;
        Ok(())
    }

    /// Reconstruct the codeword contents (exact `span = (parity_cover -
    /// gstart).min(granule_size)` bytes) of every non-healthy member at
    /// `granule` into caller-supplied reusable per-member buffers (`0..N` data,
    /// `N..N+P` parity).
    ///
    /// On success, `is_present[idx]` is `true` for surviving (or ragged
    /// zero-extended) members and `false` for reconstructed members; every
    /// reconstructed member's shard is stored in `member_bufs[idx]` with
    /// `len() == span`. Returns the number of missing members reconstructed.
    pub(super) async fn reconstruct_missing_into(
        &self,
        granule: u64,
        member_bufs: &mut [AlignedBuf],
        is_present: &mut [bool],
    ) -> Result<usize, ArrayError> {
        let gstart = self.layout.granule_start(granule);
        let span = self.granule_span(granule);
        if span == 0 {
            return Err(ArrayError::InvalidRequest);
        }
        let n = self.data.len();
        let total = n + self.parity.len();
        debug_assert_eq!(member_bufs.len(), total);
        debug_assert_eq!(is_present.len(), total);

        let mut present_count = 0usize;
        'retry: for _ in 0..=total {
            is_present.fill(false);
            present_count = 0;

            for (i, m) in self.data.iter().enumerate() {
                if gstart >= m.len() {
                    member_bufs[i].set_len(span);
                    member_bufs[i].zero();
                    is_present[i] = true;
                    present_count += 1;
                } else if m.healthy() {
                    member_bufs[i].set_len(span);
                    if let Err(e) = m.read_zero_extended(gstart, &mut member_bufs[i]).await {
                        if e.is_fatal() {
                            continue 'retry;
                        }
                        return Err(e.into());
                    }
                    is_present[i] = true;
                    present_count += 1;
                }
            }
            for (j, m) in self.parity.iter().enumerate() {
                let idx = n + j;
                if m.healthy() {
                    member_bufs[idx].set_len(span);
                    if let Err(e) = m.read_at(gstart, &mut member_bufs[idx]).await {
                        if e.is_fatal() {
                            continue 'retry;
                        }
                        return Err(e.into());
                    }
                    is_present[idx] = true;
                    present_count += 1;
                }
            }
            break;
        }

        if present_count < n {
            // More failures than parity can absorb.
            return Err(ArrayError::Dev(DevError::Dead));
        }

        let missing_count = total - present_count;
        if missing_count == 0 {
            return Ok(0);
        }

        for (idx, buf) in member_bufs.iter_mut().enumerate() {
            if !is_present[idx] {
                buf.set_len(span);
            }
        }
        {
            let mut present: Vec<(crate::parity::ShardId, &[u8])> =
                Vec::with_capacity(present_count);
            let mut missing: Vec<(crate::parity::ShardId, &mut [u8])> =
                Vec::with_capacity(missing_count);
            for (idx, buf) in member_bufs.iter_mut().enumerate() {
                let sid = if idx < n {
                    crate::parity::ShardId::Data(idx)
                } else {
                    crate::parity::ShardId::Parity(idx - n)
                };
                if is_present[idx] {
                    present.push((sid, buf.as_slice()));
                } else {
                    missing.push((sid, buf.as_mut_slice()));
                }
            }
            let mut code = self.code.borrow_mut();
            code.reconstruct(span, &present, &mut missing)?;
        }

        for (idx, &present) in is_present.iter().enumerate() {
            if !present {
                let d = if idx < n {
                    DiskRef::Data(idx as u32)
                } else {
                    DiskRef::Parity((idx - n) as u32)
                };
                self.member(d).note_reconstructed();
            }
        }
        Ok(missing_count)
    }

    /// Reconstruct the codeword contents (exact `span = (parity_cover -
    /// gstart).min(granule_size)` bytes) of every non-healthy member at
    /// `granule` from the healthy survivors. Exact when the survivors are
    /// intact (erasure repair of known-missing members); with no content
    /// hashes there is no way to detect a silently-corrupt survivor. Fails
    /// cleanly if more than P members are missing.
    async fn reconstruct_missing(
        &self,
        granule: u64,
    ) -> Result<Vec<(DiskRef, PooledBuf<'_>)>, ArrayError> {
        let gstart = self.layout.granule_start(granule);
        let span = self.granule_span(granule);
        if span == 0 {
            return Err(ArrayError::InvalidRequest);
        }
        let n = self.data.len();
        let total = n + self.parity.len();

        // Gather survivor shards, retrying if a nominally-healthy member
        // turns out dead mid-gather (it gets marked failed and the next
        // attempt reconstructs without it).
        let mut present_bufs: Vec<(DiskRef, PooledBuf<'_>)> = Vec::new();
        let mut missing_ids: Vec<DiskRef> = Vec::new();
        'retry: for _ in 0..=total {
            // Clearing recycles any survivors gathered by a failed attempt.
            present_bufs.clear();
            missing_ids.clear();

            // Per-disk policy differs from the sweeps: a fatal error on a
            // survivor (which marked itself Failed) RETRIES the gather with
            // the remaining survivors; a transient error propagates.
            for (i, m) in self.data.iter().enumerate() {
                let id = DiskRef::Data(i as u32);
                if gstart >= m.len() {
                    // Ragged-array zero-extension: past this data disk's end
                    // its shard is identically zero regardless of health, so
                    // treat it as present zeros rather than wasting a parity
                    // shard or reconstructing against stale parity.
                    let mut buf = ScratchPool::take_pooled(&self.scratch, span);
                    buf.zero();
                    present_bufs.push((id, buf));
                } else if m.healthy() {
                    // Pool scratch: read_zero_extended fully overwrites
                    // (zero-filling its own tail past the device end).
                    let mut buf = ScratchPool::take_pooled(&self.scratch, span);
                    if let Err(e) = m.read_zero_extended(gstart, &mut buf).await {
                        if e.is_fatal() {
                            continue 'retry;
                        }
                        return Err(e.into());
                    }
                    present_bufs.push((id, buf));
                } else {
                    missing_ids.push(id);
                }
            }
            for (j, m) in self.parity.iter().enumerate() {
                let id = DiskRef::Parity(j as u32);
                if m.healthy() {
                    let mut buf = ScratchPool::take_pooled(&self.scratch, span);
                    if let Err(e) = m.read_at(gstart, &mut buf).await {
                        if e.is_fatal() {
                            continue 'retry;
                        }
                        return Err(e.into());
                    }
                    present_bufs.push((id, buf));
                } else {
                    missing_ids.push(id);
                }
            }
            break;
        }

        if present_bufs.len() < n {
            // More failures than parity can absorb.
            return Err(ArrayError::Dev(DevError::Dead));
        }

        if missing_ids.is_empty() {
            return Ok(Vec::new());
        }

        // Pool scratch is safe: both codec paths overwrite every missing
        // shard in full (XOR copies-then-xors; RS decode copy_from_slices).
        let mut missing_bufs: Vec<PooledBuf<'_>> = (0..missing_ids.len())
            .map(|_| ScratchPool::take_pooled(&self.scratch, span))
            .collect();
        {
            let to_shard = |d: DiskRef| match d {
                DiskRef::Data(i) => crate::parity::ShardId::Data(i as usize),
                DiskRef::Parity(j) => crate::parity::ShardId::Parity(j as usize),
            };
            let present: Vec<(crate::parity::ShardId, &[u8])> = present_bufs
                .iter()
                .map(|(d, b)| (to_shard(*d), b.as_slice()))
                .collect();
            let mut missing: Vec<(crate::parity::ShardId, &mut [u8])> = missing_ids
                .iter()
                .zip(missing_bufs.iter_mut())
                .map(|(d, b)| (to_shard(*d), b.as_mut_slice()))
                .collect();
            let mut code = self.code.borrow_mut();
            code.reconstruct(span, &present, &mut missing)?;
        }

        // Survivor shards are done; recycle them immediately via RAII drop.
        drop(present_bufs);

        let out: Vec<(DiskRef, PooledBuf<'_>)> =
            missing_ids.into_iter().zip(missing_bufs).collect();
        for (d, _) in &out {
            self.member(*d).note_reconstructed();
        }
        Ok(out)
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
        let range = self.layout.granule_index(off)..self.layout.granule_index(end - 1) + 1;
        let _guard = self.locks.lock(range).await;
        self.degraded_read_locked(vdev, off, buf).await
    }

    /// Degraded read body; the caller holds the stripe lock for the range.
    async fn degraded_read_locked(
        &self,
        vdev: usize,
        off: u64,
        buf: &mut AlignedBuf,
    ) -> Result<(), ArrayError> {
        self.data[vdev].note_degraded_read();
        let end = off + buf.len() as u64;
        let want = DiskRef::Data(vdev as u32);

        for granule in self.layout.granule_index(off)..self.layout.granule_index(end - 1) + 1 {
            let rebuilt = self.reconstruct_missing(granule).await?;
            let (_, content) = rebuilt
                .iter()
                .find(|(d, _)| *d == want)
                .ok_or(ArrayError::Dev(DevError::Dead))?;
            let gstart = self.layout.granule_start(granule);
            let from = off.max(gstart);
            let to = end.min(gstart + content.len() as u64);
            buf.as_mut_slice()[(from - off) as usize..(to - off) as usize].copy_from_slice(
                &content.as_slice()[(from - gstart) as usize..(to - gstart) as usize],
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intent::IntentParams;

    struct MemDev {
        data: RefCell<Vec<u8>>,
        fail_writes: Rc<Cell<bool>>,
    }

    impl MemDev {
        fn new(len: usize) -> Self {
            Self {
                data: RefCell::new(vec![0u8; len]),
                fail_writes: Rc::new(Cell::new(false)),
            }
        }

        fn with_fail_flag(len: usize, fail_writes: Rc<Cell<bool>>) -> Self {
            Self {
                data: RefCell::new(vec![0u8; len]),
                fail_writes,
            }
        }
    }

    impl BlockDev for MemDev {
        fn len_bytes(&self) -> u64 {
            self.data.borrow().len() as u64
        }
        fn io_align(&self) -> u32 {
            4096
        }
        async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
            let d = self.data.borrow();
            let off = off as usize;
            let len = buf.len();
            buf.as_mut_slice().copy_from_slice(&d[off..off + len]);
            Ok(())
        }
        async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
            if self.fail_writes.get() {
                return Err(DevError::Io {
                    errno: 11,
                    transient: true,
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

    fn make_array(
        n_data: usize,
        n_parity: usize,
    ) -> (Rc<ArrayCore<MemDev, MemDev>>, Rc<Cell<bool>>) {
        let granule = 4096u64;
        let region = 8192u64;
        let disk_len = 32 * 1024u64; // 8 granules, 4 regions
        let region_count = disk_len / region;
        let layout = ArrayLayout::new(granule, region, n_data as u32, n_parity as u32).unwrap();
        let d0_fail = Rc::new(Cell::new(false));
        let data_devs: Vec<MemDev> = (0..n_data)
            .map(|i| {
                if i == 0 {
                    MemDev::with_fail_flag(disk_len as usize, Rc::clone(&d0_fail))
                } else {
                    MemDev::new(disk_len as usize)
                }
            })
            .collect();
        let parity_devs: Vec<MemDev> = (0..n_parity)
            .map(|_| MemDev::new(disk_len as usize))
            .collect();
        let params = IntentParams::new([0x42; 16], region, region_count);
        let ilen = params.device_len_required() as usize;
        let intents: Vec<IntentLog<MemDev>> = (0..n_parity)
            .map(|_| smol::block_on(IntentLog::create(MemDev::new(ilen), params.clone())).unwrap())
            .collect();
        (
            ArrayCore::new(layout, data_devs, parity_devs, intents).unwrap(),
            d0_fail,
        )
    }

    #[test]
    fn sweep_states_retain_and_release_buffers_across_steps() {
        let (core, d0_fail) = make_array(3, 2); // N=3, P=2 => N+2P=7, N+P=5

        // 1. Scrub retains N+2P buffers across steps, releases on cancel & completion.
        smol::block_on(core.scrub_step(1)).unwrap();
        let scrub_ptrs1 = core.scrub.borrow().as_ref().unwrap().buf_ptrs();
        assert_eq!(scrub_ptrs1.len(), 7);
        smol::block_on(core.scrub_step(2)).unwrap();
        let scrub_ptrs2 = core.scrub.borrow().as_ref().unwrap().buf_ptrs();
        assert_eq!(scrub_ptrs1, scrub_ptrs2);
        assert!(core.cancel_scrub().is_some());
        assert!(core.scrub.borrow().is_none());

        smol::block_on(core.scrub_step(100)).unwrap();
        assert!(core.scrub.borrow().is_none());

        // 2. Verify retains N+P buffers across steps, releases on cancel & completion.
        smol::block_on(core.verify_step(1)).unwrap();
        let ver_ptrs1 = core.verify.borrow().as_ref().unwrap().buf_ptrs();
        assert_eq!(ver_ptrs1.len(), 5);
        smol::block_on(core.verify_step(2)).unwrap();
        let ver_ptrs2 = core.verify.borrow().as_ref().unwrap().buf_ptrs();
        assert_eq!(ver_ptrs1, ver_ptrs2);
        assert!(core.cancel_verify().is_some());
        assert!(core.verify.borrow().is_none());

        smol::block_on(core.verify_step(100)).unwrap();
        assert!(core.verify.borrow().is_none());

        // 3. Recover retains N+P buffers across dirty-region steps, releases on completion.
        let mut wbuf = AlignedBuf::new(4096);
        wbuf.as_mut_slice().fill(0xAB);
        for r in 0..3u64 {
            smol::block_on(core.write(0, r * 8192, &wbuf)).unwrap();
        }
        let rep1 = smol::block_on(core.recover_step(1)).unwrap();
        assert!(!rep1.progress.done);
        let rec_ptrs1 = core.recover_state.borrow().as_ref().unwrap().buf_ptrs();
        assert_eq!(rec_ptrs1.len(), 5);
        let rep2 = smol::block_on(core.recover_step(1)).unwrap();
        assert!(!rep2.progress.done);
        let rec_ptrs2 = core.recover_state.borrow().as_ref().unwrap().buf_ptrs();
        assert_eq!(rec_ptrs1, rec_ptrs2);
        let rep3 = smol::block_on(core.recover_step(10)).unwrap();
        assert!(rep3.progress.done);
        assert!(core.recover_state.borrow().is_none());

        // 4. Rebuild retains N+P buffers across steps, releases on cancel & completion.
        core.fail_disk(DiskRef::Data(1));
        core.replace_disk(DiskRef::Data(1), MemDev::new(32 * 1024), None)
            .unwrap();
        let rb_ptrs0 = core.rebuild.borrow().as_ref().unwrap().buf_ptrs();
        assert_eq!(rb_ptrs0.len(), 5);
        smol::block_on(core.rebuild_step(2)).unwrap();
        let rb_ptrs1 = core.rebuild.borrow().as_ref().unwrap().buf_ptrs();
        assert_eq!(rb_ptrs0, rb_ptrs1);
        assert!(core.cancel_rebuild().is_some());
        assert!(core.rebuild.borrow().is_none());

        core.replace_disk(DiskRef::Data(1), MemDev::new(32 * 1024), None)
            .unwrap();
        let rb_done = smol::block_on(core.rebuild_step(100)).unwrap();
        assert!(rb_done.progress.done);
        assert!(core.rebuild.borrow().is_none());

        // 5. Write error path still returns RAII PooledBufs to ScratchPool.
        let free_before = core.scratch.borrow().free_len();
        d0_fail.set(true);
        assert!(smol::block_on(core.write(0, 0, &wbuf)).is_err());
        d0_fail.set(false);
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
        core: Rc<ArrayCore<DropCountingDev, DropCountingDev>>,
        data_probes: Vec<TrackedDevProbe>,
        parity_probes: Vec<TrackedDevProbe>,
        intent_probes: Vec<TrackedDevProbe>,
        params: IntentParams,
        disk_len: usize,
    }

    fn make_tracked_array(n_data: usize, n_parity: usize) -> TrackedArray {
        let granule = 4096u64;
        let region = 8192u64;
        let disk_len = 32 * 1024usize;
        let region_count = disk_len as u64 / region;
        let layout = ArrayLayout::new(granule, region, n_data as u32, n_parity as u32).unwrap();
        let params = IntentParams::new([0x77; 16], region, region_count);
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

        let core = ArrayCore::new(layout, data_devs, parity_devs, intents).unwrap();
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
    fn fail_disk_for_recovery_retains_data_handle_until_recover_completes() {
        // 1. Clean-shutdown fast path: Data(0) stays open before recover(), then
        //    drops immediately upon completion; Parity(0) drops immediately.
        let clean = make_tracked_array(2, 2);
        smol::block_on(clean.core.settle()).unwrap();
        clean.core.fail_disk_for_recovery(DiskRef::Data(0));
        clean.core.fail_disk_for_recovery(DiskRef::Parity(0));
        assert_eq!(clean.data_probes[0].live.get(), 1);
        assert!(clean.core.data[0].has_dev());
        assert_eq!(clean.parity_probes[0].live.get(), 0);
        assert_eq!(clean.intent_probes[0].live.get(), 0);
        assert!(!clean.core.parity[0].has_dev());
        assert!(!clean.core.parity[0].has_intent());

        let rep = smol::block_on(clean.core.recover()).unwrap();
        assert!(rep.was_clean);
        assert!(rep.progress.done);
        assert_eq!(clean.data_probes[0].live.get(), 0);
        assert!(!clean.core.data[0].has_dev());

        // 2. Dirty-region recovery: Data(0) holds frozen bytes, stays open
        //    across intermediate recover_step(1), and drops on completion.
        let dirty = make_tracked_array(2, 1);
        let mut w0 = AlignedBuf::new(4096);
        w0.as_mut_slice().fill(0x55);
        smol::block_on(dirty.core.write(0, 0, &w0)).unwrap();
        smol::block_on(dirty.core.settle()).unwrap();

        let mut w1 = AlignedBuf::new(4096);
        w1.as_mut_slice().fill(0xAA);
        smol::block_on(dirty.core.write(1, 0, &w1)).unwrap();
        smol::block_on(dirty.core.write(1, 8192, &w1)).unwrap();

        dirty.core.fail_disk_for_recovery(DiskRef::Data(0));
        assert_eq!(dirty.data_probes[0].live.get(), 1);
        assert!(dirty.core.data[0].has_dev());

        let step1 = smol::block_on(dirty.core.recover_step(1)).unwrap();
        assert!(!step1.progress.done);
        assert_eq!(dirty.data_probes[0].live.get(), 1);
        assert!(dirty.core.data[0].has_dev());

        let step_done = smol::block_on(dirty.core.recover()).unwrap();
        assert!(!step_done.was_clean);
        assert!(step_done.progress.done);
        assert_eq!(dirty.data_probes[0].live.get(), 0);
        assert!(!dirty.core.data[0].has_dev());

        // Reconstructed degraded read of Data(0) matches its frozen 0x55 bytes.
        let mut rbuf = AlignedBuf::new(4096);
        smol::block_on(dirty.core.read(0, 0, &mut rbuf)).unwrap();
        assert_eq!(rbuf.as_slice(), &[0x55; 4096]);
    }

    #[test]
    fn cancel_rebuild_immediately_drops_spare_handles() {
        let arr = make_tracked_array(2, 2);

        // Data spare cancel drops D immediately.
        arr.core.fail_disk(DiskRef::Data(0));
        let (d_spare, d_probe) = DropCountingDev::new(arr.disk_len);
        arr.core
            .replace_disk(DiskRef::Data(0), d_spare, None)
            .unwrap();
        assert_eq!(d_probe.live.get(), 1);
        let p = smol::block_on(arr.core.rebuild_step(2)).unwrap();
        assert!(!p.progress.done);
        assert_eq!(d_probe.live.get(), 1);
        assert!(arr.core.cancel_rebuild().is_some());
        assert_eq!(d_probe.live.get(), 0);
        assert!(!arr.core.data[0].has_dev());
        assert_eq!(arr.core.data[0].health(), DiskHealth::Failed);

        // Parity spare cancel drops both D and M immediately.
        arr.core.fail_disk(DiskRef::Parity(0));
        let (p_spare, p_probe) = DropCountingDev::new(arr.disk_len);
        let (m_spare, m_probe) = DropCountingDev::new(arr.params.device_len_required() as usize);
        let log = smol::block_on(IntentLog::create(m_spare, arr.params.clone())).unwrap();
        arr.core
            .replace_disk(DiskRef::Parity(0), p_spare, Some(log))
            .unwrap();
        assert_eq!(p_probe.live.get(), 1);
        assert_eq!(m_probe.live.get(), 1);
        let p = smol::block_on(arr.core.rebuild_step(2)).unwrap();
        assert!(!p.progress.done);
        assert!(arr.core.cancel_rebuild().is_some());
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

        // 1. Fatal read error on Data(0): absorbed via degraded read, drops D0 immediately.
        arr.data_probes[0].fatal_reads.set(true);
        let mut rbuf = AlignedBuf::new(4096);
        smol::block_on(arr.core.read(0, 0, &mut rbuf)).unwrap();
        assert_eq!(rbuf.as_slice(), &[0x33; 4096]);
        assert_eq!(arr.data_probes[0].live.get(), 0);
        assert!(!arr.core.data[0].has_dev());
        assert_eq!(arr.core.data[0].health(), DiskHealth::Failed);

        // 2. Fatal write error on Data(1): drops D1 immediately.
        arr.data_probes[1].fatal_writes.set(true);
        assert!(smol::block_on(arr.core.write(1, 0, &wbuf)).is_err());
        assert_eq!(arr.data_probes[1].live.get(), 0);
        assert!(!arr.core.data[1].has_dev());
        assert_eq!(arr.core.data[1].health(), DiskHealth::Failed);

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

        // 4. Fatal write error on rebuilding parity spare during rebuild_step drops D and M.
        let arr3 = make_tracked_array(2, 1);
        arr3.core.fail_disk(DiskRef::Parity(0));
        let (p_spare, p_probe) = DropCountingDev::new(arr3.disk_len);
        let (m_spare, m_probe) = DropCountingDev::new(arr3.params.device_len_required() as usize);
        let log = smol::block_on(IntentLog::create(m_spare, arr3.params.clone())).unwrap();
        arr3.core
            .replace_disk(DiskRef::Parity(0), p_spare, Some(log))
            .unwrap();
        p_probe.fatal_writes.set(true);
        assert!(smol::block_on(arr3.core.rebuild_step(1)).is_err());
        assert_eq!(p_probe.live.get(), 0);
        assert_eq!(m_probe.live.get(), 0);
        assert!(!arr3.core.parity[0].has_dev());
        assert!(!arr3.core.parity[0].has_intent());
        assert_eq!(arr3.core.parity[0].health(), DiskHealth::Failed);

        // 5. Fatal write error on rebuilding data spare during rebuild_step drops D.
        let arr4 = make_tracked_array(2, 1);
        arr4.core.fail_disk(DiskRef::Data(0));
        let (d_spare, d_probe) = DropCountingDev::new(arr4.disk_len);
        arr4.core
            .replace_disk(DiskRef::Data(0), d_spare, None)
            .unwrap();
        d_probe.fatal_writes.set(true);
        assert!(smol::block_on(arr4.core.rebuild_step(1)).is_err());
        assert_eq!(d_probe.live.get(), 0);
        assert!(!arr4.core.data[0].has_dev());
        assert_eq!(arr4.core.data[0].health(), DiskHealth::Failed);
    }
}
