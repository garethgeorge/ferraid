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
//! Parity is defined over granule-aligned content. A data disk whose length
//! is not granule-aligned (or which is shorter than the longest data disk)
//! contributes implicit zeros up to `parity_cover`; parity devices must
//! cover `align_up(max data len, granule)`. Recovery, reconstruction, and
//! scrub must apply the same convention.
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

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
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

#[derive(Debug, Default, Clone, Copy)]
pub struct ArrayStats {
    pub reads: u64,
    pub writes: u64,
    pub degraded_reads: u64,
    pub reconstructed_granules: u64,
    pub disks_failed: u64,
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskHealth {
    Healthy,
    Failed,
    Rebuilding,
}

/// Whether a device error is grounds for failing the disk.
fn is_fatal(e: &DevError) -> bool {
    matches!(
        e,
        DevError::Dead
            | DevError::Io {
                transient: false,
                ..
            }
    )
}

struct Member<D: BlockDev> {
    /// RefCell so `replace_disk` can swap in a spare; only ever borrowed
    /// mutably when the member is Failed (no IO can be touching it).
    dev: RefCell<D>,
    len: u64,
    health: Cell<DiskHealth>,
}

// Holding the dev `Ref` across the await is deliberate and sound here:
// everything runs on one cooperative thread, shared borrows may overlap
// freely, and the only `borrow_mut` (`replace_disk`) is gated on the member
// being Failed — a state in which no IO path touches the device.
#[allow(clippy::await_holding_refcell_ref)]
impl<D: BlockDev> Member<D> {
    fn new(dev: D) -> Self {
        let len = dev.len_bytes();
        Self {
            dev: RefCell::new(dev),
            len,
            health: Cell::new(DiskHealth::Healthy),
        }
    }

    fn healthy(&self) -> bool {
        self.health.get() == DiskHealth::Healthy
    }

    /// Failed members take no writes; Rebuilding ones do — for a parity
    /// spare, live RMW deltas keep already-rebuilt regions current (regions
    /// ahead of the cursor get garbage that the rebuild overwrites anyway).
    fn writable(&self) -> bool {
        self.health.get() != DiskHealth::Failed
    }

    fn io_align(&self) -> u32 {
        self.dev.borrow().io_align()
    }

    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        self.dev.borrow().read_at(off, buf).await
    }

    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        self.dev.borrow().write_at(off, buf).await
    }

    async fn flush(&self) -> DevResult<()> {
        self.dev.borrow().flush().await
    }

    /// Zero-extended read: bytes past `len` read as zeros.
    async fn read_zero_extended(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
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
}

use crate::blockdev::DevResult;
use std::cell::Cell;

/// Progress of an in-flight rebuild.
#[derive(Debug, Clone, Copy)]
pub struct RebuildProgress {
    pub target: DiskRef,
    pub cursor_granule: u64,
    pub total_granules: u64,
    pub done: bool,
}

#[derive(Clone, Copy)]
struct RebuildState {
    target: DiskRef,
    cursor: u64,
    total: u64,
}

pub struct ArrayCore<D: BlockDev, M: BlockDev = D> {
    layout: ArrayLayout,
    data: Vec<Member<D>>,
    parity: Vec<Member<D>>,
    /// Granule-aligned parity coverage: `align_up(max data len, granule)`.
    parity_cover: u64,
    code: RefCell<ParityCode>,
    /// One write-intent log PER parity member, index-aligned with `parity`.
    /// Log `j` lives on parity disk `j`'s tail and describes only disk `j`'s
    /// consistency (see `intent.rs` module docs). The `RefCell` exists so
    /// `replace_parity_disk` can swap in a fresh log; the only `borrow_mut`
    /// is gated on the member being Failed and uses `try_borrow_mut` (an
    /// in-flight mark on the dying disk surfaces as a retryable error, never
    /// a panic).
    intents: Vec<RefCell<IntentLog<M>>>,
    locks: RangeLockTable,
    stats: RefCell<ArrayStats>,
    rebuild: RefCell<Option<RebuildState>>,
    scrub: RefCell<Option<ScrubState>>,
    /// Caller-injected logical time (the daemon feeds a monotonic clock, the
    /// sim feeds test-chosen ticks). Consumed by the dwell logic.
    now_ticks: Cell<u64>,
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
}

impl<D: BlockDev, M: BlockDev> ArrayCore<D, M> {
    pub fn new(
        layout: ArrayLayout,
        data_devs: Vec<D>,
        parity_devs: Vec<D>,
        intents: Vec<IntentLog<M>>,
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
        let parity_cover = crate::layout::align_up(max_data_len, g);
        if parity_devs.iter().any(|p| p.len_bytes() < parity_cover) {
            return Err(ArrayError::Geometry(
                "parity device smaller than granule-aligned max data length",
            ));
        }
        let code =
            ParityCode::new(data_devs.len(), parity_devs.len()).map_err(ArrayError::Parity)?;
        for intent in &intents {
            if intent.params().region_size() != layout.region_size() {
                return Err(ArrayError::Geometry("intent log region size != layout"));
            }
            if intent.params().region_count() < parity_cover.div_ceil(layout.region_size()) {
                return Err(ArrayError::Geometry("intent log covers too few regions"));
            }
        }

        let data = data_devs.into_iter().map(Member::new).collect();
        let parity = parity_devs.into_iter().map(Member::new).collect();

        Ok(Rc::new(Self {
            layout,
            data,
            parity,
            parity_cover,
            code: RefCell::new(code),
            intents: intents.into_iter().map(RefCell::new).collect(),
            locks: RangeLockTable::new(),
            stats: RefCell::new(ArrayStats::default()),
            rebuild: RefCell::new(None),
            scrub: RefCell::new(None),
            now_ticks: Cell::new(0),
            last_write: RefCell::new(BTreeMap::new()),
        }))
    }

    pub fn layout(&self) -> &ArrayLayout {
        &self.layout
    }

    pub fn vdev_len(&self, vdev: usize) -> Option<u64> {
        self.data.get(vdev).map(|d| d.len)
    }

    pub fn stats(&self) -> ArrayStats {
        *self.stats.borrow()
    }

    /// Regions dirty on ANY writable parity member's log (the union), for
    /// status reporting and as recovery's work list.
    pub fn dirty_region_union(&self) -> Vec<u64> {
        let mut set = BTreeSet::new();
        for (j, p) in self.parity.iter().enumerate() {
            if p.writable() {
                set.extend(self.intents[j].borrow().dirty_regions());
            }
        }
        set.into_iter().collect()
    }

    /// Durably mark `regions` dirty on every WRITABLE parity member's own
    /// log, returning only when each mark is durable on its own disk. A
    /// fatal log-IO error fails that parity member (its log shares the
    /// disk); a transient error fails the request. Zero writable parity
    /// members ⇒ nothing to protect, no IO (guest writes proceed exactly as
    /// they did when parity write failures degraded redundancy).
    // Shared intent borrows are held across awaits: single-threaded
    // cooperative model, and the only borrow_mut (replace) is gated on
    // Failed + try_borrow_mut. See `intents` field docs.
    #[allow(clippy::await_holding_refcell_ref)]
    async fn mark_regions_dirty(&self, regions: Range<u64>) -> Result<(), ArrayError> {
        for (j, p) in self.parity.iter().enumerate() {
            if !p.writable() {
                continue;
            }
            let res = self.intents[j].borrow().mark_dirty(regions.clone()).await;
            match res {
                Ok(()) => {}
                Err(IntentError::Dev(e)) if is_fatal(&e) => {
                    self.mark_failed(DiskRef::Parity(j as u32), &e);
                }
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }

    fn member(&self, disk: DiskRef) -> &Member<D> {
        match disk {
            DiskRef::Data(i) => &self.data[i as usize],
            DiskRef::Parity(j) => &self.parity[j as usize],
        }
    }

    /// Mark a member failed after a fatal device error.
    fn mark_failed(&self, disk: DiskRef, err: &DevError) {
        let m = self.member(disk);
        if m.health.get() == DiskHealth::Healthy {
            log::error!("disk {disk:?} failed: {err}");
            m.health.set(DiskHealth::Failed);
            self.stats.borrow_mut().disks_failed += 1;
        }
    }

    pub fn health(&self) -> Vec<(DiskRef, DiskHealth)> {
        let mut out = Vec::new();
        for (i, m) in self.data.iter().enumerate() {
            out.push((DiskRef::Data(i as u32), m.health.get()));
        }
        for (j, m) in self.parity.iter().enumerate() {
            out.push((DiskRef::Parity(j as u32), m.health.get()));
        }
        out
    }

    /// Test/CLI hook: administratively fail a disk.
    pub fn fail_disk(&self, disk: DiskRef) {
        self.mark_failed(disk, &DevError::Dead);
    }

    fn check_request(&self, vdev: usize, off: u64, len: usize) -> Result<(), ArrayError> {
        let disk = self.data.get(vdev).ok_or(ArrayError::NoSuchDevice)?;
        let align = disk.io_align() as u64;
        if len == 0
            || !off.is_multiple_of(align)
            || !(len as u64).is_multiple_of(align)
            || off.checked_add(len as u64).is_none_or(|end| end > disk.len)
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
        self.stats.borrow_mut().reads += 1;

        if !self.data[vdev].healthy() {
            return self.degraded_read(vdev, off, buf).await;
        }

        match self.data[vdev].read_at(off, buf).await {
            Ok(()) => Ok(()),
            Err(e) if is_fatal(&e) => {
                self.mark_failed(DiskRef::Data(vdev as u32), &e);
                self.degraded_read(vdev, off, buf).await
            }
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
        if !disk.healthy() {
            return Err(ArrayError::Dev(DevError::Dead));
        }
        let len = data.len();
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
        // past the vdev, so no zero-extension is needed here).
        let mut old_data = AlignedBuf::new(len);
        if let Err(e) = disk.read_at(off, &mut old_data).await {
            if is_fatal(&e) {
                self.mark_failed(DiskRef::Data(vdev as u32), &e);
            }
            return Err(e.into());
        }

        // Old parity over the exact range, per healthy parity device (failed
        // ones keep a zeroed placeholder and are skipped below).
        let mut old_parity: Vec<AlignedBuf> = Vec::with_capacity(self.parity.len());
        for (j, p) in self.parity.iter().enumerate() {
            let mut buf = AlignedBuf::new(len);
            if p.writable()
                && let Err(e) = p.read_at(off, &mut buf).await
            {
                if is_fatal(&e) {
                    self.mark_failed(DiskRef::Parity(j as u32), &e);
                } else {
                    return Err(e.into());
                }
            }
            old_parity.push(buf);
        }

        // delta = old ⊕ new over the written range.
        let mut delta = AlignedBuf::new(len);
        delta.as_mut_slice().copy_from_slice(old_data.as_slice());
        crate::parity::xor_into(delta.as_mut_slice(), data.as_slice());

        // Per-parity deltas (linear RS on the sparse delta), patched onto
        // the old parity in place: old_parity[j] becomes the new parity.
        let mut pdeltas: Vec<AlignedBuf> = (0..self.parity.len())
            .map(|_| AlignedBuf::new(len))
            .collect();
        {
            let mut code = self.code.borrow_mut();
            let mut outs: Vec<&mut [u8]> = pdeltas.iter_mut().map(|b| b.as_mut_slice()).collect();
            code.encode_delta(vdev, delta.as_slice(), &mut outs)?;
        }
        for (j, pd) in pdeltas.iter().enumerate() {
            crate::parity::xor_into(old_parity[j].as_mut_slice(), pd.as_slice());
        }

        // Write new data and new parity (exact range). A data write failure
        // fails the disk and the request (nothing acked, old parity still
        // consistent); a FATAL parity write failure degrades redundancy but
        // the write still succeeds.
        if let Err(e) = disk.write_at(off, data).await {
            self.mark_failed(DiskRef::Data(vdev as u32), &e);
            return Err(e.into());
        }
        for (j, p) in self.parity.iter().enumerate() {
            if !p.writable() {
                continue;
            }
            if let Err(e) = p.write_at(off, &old_parity[j]).await {
                if is_fatal(&e) {
                    self.mark_failed(DiskRef::Parity(j as u32), &e);
                } else {
                    return Err(e.into());
                }
            }
        }

        // Stamp the touched regions for dwell-based clearing (still under
        // the stripe lock, so `clear_idle`'s under-lock re-check sees it).
        {
            let now = self.now_ticks.get();
            let mut lw = self.last_write.borrow_mut();
            for r in regions {
                lw.insert(r, now);
            }
        }

        self.stats.borrow_mut().writes += 1;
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
        if let Err(e) = disk.flush().await {
            if is_fatal(&e) {
                self.mark_failed(DiskRef::Data(vdev as u32), &e);
            }
            return Err(e.into());
        }
        for (j, p) in self.parity.iter().enumerate() {
            if !p.writable() {
                continue;
            }
            if let Err(e) = p.flush().await {
                if is_fatal(&e) {
                    self.mark_failed(DiskRef::Parity(j as u32), &e);
                } else {
                    return Err(e.into());
                }
            }
        }
        // The intent log is deliberately NOT touched here: dirty regions are
        // recovery's problem by construction, and guest fsyncs must not pay
        // for metadata IO.
        Ok(())
    }

    /// Full settle for clean shutdown: flush every device, then clear every
    /// writable parity member's log and record its clean shutdown. The
    /// caller guarantees quiescence (no in-flight writes).
    // Shared intent borrows across awaits: see `intents` field docs.
    #[allow(clippy::await_holding_refcell_ref)]
    pub async fn settle(&self) -> Result<(), ArrayError> {
        for d in &self.data {
            if d.writable() {
                d.flush().await?;
            }
        }
        for p in &self.parity {
            if p.writable() {
                p.flush().await?;
            }
        }
        // Only after data+parity are durable is it safe to stop considering
        // these regions crash-suspect. Each log clears its own bits.
        for (j, p) in self.parity.iter().enumerate() {
            if !p.writable() {
                continue;
            }
            let intent = self.intents[j].borrow();
            let dirty = intent.dirty_regions();
            if !dirty.is_empty() {
                intent.clear_dirty(&dirty).await?;
            }
            intent.set_clean_shutdown().await?;
        }
        self.last_write.borrow_mut().clear();
        Ok(())
    }

    /// Dwell-based lazy clearing: durably clear regions that have been
    /// write-idle for at least `dwell_ticks`. `now_ticks` is caller-injected
    /// logical time (the daemon passes a monotonic millisecond clock from
    /// its periodic tick; the sim passes whatever it likes — no wall clock
    /// in this crate); it also refreshes the clock used to stamp writes.
    /// Bounds crash-recovery cost on long-running arrays without paying
    /// intent IO on the hot path. Returns the number of regions cleared.
    ///
    /// Ordering per region (the settle rule, made concurrent-safe): flush
    /// data + parity FIRST (once, for the whole batch), then re-check
    /// idleness under the region's stripe lock (a write that landed after
    /// the flush re-stamped it and is skipped), then clear. A torn clear
    /// merely re-runs recovery for that region — the safe direction.
    // Shared intent borrows across awaits: see `intents` field docs.
    #[allow(clippy::await_holding_refcell_ref)]
    pub async fn clear_idle(&self, now_ticks: u64, dwell_ticks: u64) -> Result<u64, ArrayError> {
        self.now_ticks.set(now_ticks);
        let now = now_ticks;
        let is_idle = |lw: &BTreeMap<u64, u64>, r: u64| {
            lw.get(&r)
                .is_none_or(|&t| now.saturating_sub(t) >= dwell_ticks)
        };

        // Candidate pass (no locks): dirty on any writable log AND idle.
        let candidates: Vec<u64> = {
            let lw = self.last_write.borrow();
            self.dirty_region_union()
                .into_iter()
                .filter(|&r| is_idle(&lw, r))
                .collect()
        };
        if candidates.is_empty() {
            return Ok(0);
        }

        // One whole-device flush pass covers every candidate's data+parity.
        for d in &self.data {
            if d.writable() {
                d.flush().await?;
            }
        }
        for p in &self.parity {
            if p.writable() {
                p.flush().await?;
            }
        }

        let gpr = self.layout.granules_per_region();
        let mut cleared = 0u64;
        for r in candidates {
            // One region at a time: the stripe lock is all-or-nothing over
            // one contiguous range (no hold-and-wait ⇒ no deadlock).
            let _guard = self.locks.lock(r * gpr..(r + 1) * gpr).await;
            // Re-check under the lock: a write that landed after our flush
            // re-stamped the region (its data may be unflushed — skip it).
            if !is_idle(&self.last_write.borrow(), r) {
                continue;
            }
            for (j, p) in self.parity.iter().enumerate() {
                if !p.writable() {
                    continue;
                }
                let intent = self.intents[j].borrow();
                if intent.is_dirty(r) {
                    intent.clear_dirty(&[r]).await?;
                }
            }
            self.last_write.borrow_mut().remove(&r);
            cleared += 1;
        }
        Ok(cleared)
    }

    /// Crash recovery, run once after assembly and before serving IO.
    ///
    /// The work list is the RAM-level UNION of every writable parity
    /// member's own dirty list (divergent per-disk bitmaps are normal —
    /// torn marks/clears — and union-recompute is wasteful at worst, never
    /// wrong). For every region in it: recompute parity from the durable
    /// data disk contents and rewrite every writable parity member, flush
    /// parity, then each log clears its own bits and records its own clean
    /// shutdown. Data disks are never modified — whatever data landed before
    /// the crash is the truth; parity is rebuilt to match it. Idempotent: a
    /// crash during recovery leaves the regions dirty and the next recovery
    /// redoes them. This same path performs the initial parity sync of a
    /// fresh array (the formatter marks every region dirty at create).
    // Shared intent borrows across awaits: see `intents` field docs.
    #[allow(clippy::await_holding_refcell_ref)]
    pub async fn recover(&self) -> Result<RecoveryReport, ArrayError> {
        let dirty = self.dirty_region_union();
        let all_clean = self
            .parity
            .iter()
            .enumerate()
            .filter(|(_, p)| p.writable())
            .all(|(j, _)| self.intents[j].borrow().was_clean_shutdown());
        if all_clean && dirty.is_empty() {
            return Ok(RecoveryReport {
                was_clean: true,
                regions_recovered: 0,
                granules_rewritten: 0,
            });
        }

        let g = self.layout.granule_size();
        let gsize = g as usize;
        let n_data = self.data.len();
        let mut granules_rewritten = 0u64;

        let mut shards: Vec<AlignedBuf> = (0..n_data).map(|_| AlignedBuf::new(gsize)).collect();
        let mut parity_out: Vec<AlignedBuf> = (0..self.parity.len())
            .map(|_| AlignedBuf::new(gsize))
            .collect();

        for &region in &dirty {
            let rstart = region * self.layout.region_size();
            let rend = (rstart + self.layout.region_size()).min(self.parity_cover);
            let mut gstart = rstart;
            while gstart < rend {
                // Rebuild the codeword at this granule position from data.
                for (i, disk) in self.data.iter().enumerate() {
                    if gstart < disk.len {
                        disk.read_zero_extended(gstart, &mut shards[i]).await?;
                    } else {
                        shards[i].zero();
                    }
                }
                {
                    let mut code = self.code.borrow_mut();
                    let refs: Vec<&[u8]> = shards.iter().map(|b| b.as_slice()).collect();
                    let mut outs: Vec<&mut [u8]> =
                        parity_out.iter_mut().map(|b| b.as_mut_slice()).collect();
                    code.encode(&refs, &mut outs)?;
                }
                for (j, p) in self.parity.iter().enumerate() {
                    if p.writable() {
                        p.write_at(gstart, &parity_out[j]).await?;
                    }
                }

                granules_rewritten += 1;
                gstart += g;
            }
        }

        // Durability order: parity first, then each log clears its own bits.
        for p in &self.parity {
            if p.writable() {
                p.flush().await?;
            }
        }
        for (j, p) in self.parity.iter().enumerate() {
            if !p.writable() {
                continue;
            }
            let intent = self.intents[j].borrow();
            let own_dirty = intent.dirty_regions();
            if !own_dirty.is_empty() {
                intent.clear_dirty(&own_dirty).await?;
            }
            intent.set_clean_shutdown().await?;
        }

        Ok(RecoveryReport {
            was_clean: false,
            regions_recovered: dirty.len() as u64,
            granules_rewritten,
        })
    }

    /// Reconstruct the full granule contents of every non-healthy member at
    /// `granule` from the healthy survivors. Exact when the survivors are
    /// intact (erasure repair of known-missing members); with no content
    /// hashes there is no way to detect a silently-corrupt survivor. Fails
    /// cleanly if more than P members are missing.
    async fn reconstruct_missing(
        &self,
        granule: u64,
    ) -> Result<Vec<(DiskRef, AlignedBuf)>, ArrayError> {
        let gsize = self.layout.granule_size() as usize;
        let gstart = self.layout.granule_start(granule);
        let n = self.data.len();
        let total = n + self.parity.len();

        // Gather survivor shards, retrying if a nominally-healthy member
        // turns out dead mid-gather (it gets marked failed and the next
        // attempt reconstructs without it).
        let mut present_bufs: Vec<(DiskRef, AlignedBuf)> = Vec::new();
        let mut missing_ids: Vec<DiskRef> = Vec::new();
        'retry: for _ in 0..=total {
            present_bufs.clear();
            missing_ids.clear();

            for (i, m) in self.data.iter().enumerate() {
                let id = DiskRef::Data(i as u32);
                if m.healthy() {
                    let mut buf = AlignedBuf::new(gsize);
                    if gstart < m.len
                        && let Err(e) = m.read_zero_extended(gstart, &mut buf).await
                    {
                        if is_fatal(&e) {
                            self.mark_failed(id, &e);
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
                    let mut buf = AlignedBuf::new(gsize);
                    if let Err(e) = m.read_at(gstart, &mut buf).await {
                        if is_fatal(&e) {
                            self.mark_failed(id, &e);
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

        let mut missing_bufs: Vec<AlignedBuf> = (0..missing_ids.len())
            .map(|_| AlignedBuf::new(gsize))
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
            code.reconstruct(gsize, &present, &mut missing)?;
        }

        let out: Vec<(DiskRef, AlignedBuf)> = missing_ids.into_iter().zip(missing_bufs).collect();
        self.stats.borrow_mut().reconstructed_granules += out.len() as u64;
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
        self.stats.borrow_mut().degraded_reads += 1;
        let g = self.layout.granule_size();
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
            let to = end.min(gstart + g);
            buf.as_mut_slice()[(from - off) as usize..(to - off) as usize].copy_from_slice(
                &content.as_slice()[(from - gstart) as usize..(to - gstart) as usize],
            );
        }
        Ok(())
    }

    /// Swap a fresh device in for a Failed member and begin rebuilding.
    /// Rebuild state is in-memory only: a crash mid-rebuild requires the
    /// operator to run replace again (rebuild restarts from zero).
    ///
    /// For a PARITY member the caller must supply `new_intent`: a freshly
    /// formatted, ALL-DIRTY intent log on the spare's own tail window (the
    /// old log died with the old disk and described nothing else). All-dirty
    /// is what makes a crash mid-/post-rebuild safe: every region of the new
    /// disk is recovery-suspect until the standard settle/dwell clearing
    /// certifies it. `new_intent` must be `None` for a data member.
    pub fn replace_disk(
        &self,
        disk: DiskRef,
        new_dev: D,
        new_intent: Option<IntentLog<M>>,
    ) -> Result<(), ArrayError> {
        let m = self.member(disk);
        if m.health.get() != DiskHealth::Failed {
            return Err(ArrayError::Geometry("replace target is not failed"));
        }
        if self.rebuild.borrow().is_some() {
            return Err(ArrayError::Geometry("another rebuild is in progress"));
        }
        let required = match disk {
            DiskRef::Data(_) => m.len,
            DiskRef::Parity(_) => self.parity_cover,
        };
        if new_dev.len_bytes() < required {
            return Err(ArrayError::Geometry("replacement device too small"));
        }
        match (disk, new_intent) {
            (DiskRef::Data(_), None) => {}
            (DiskRef::Data(_), Some(_)) => {
                return Err(ArrayError::Geometry("data replace takes no intent log"));
            }
            (DiskRef::Parity(_), None) => {
                return Err(ArrayError::Geometry(
                    "parity replace requires an intent log",
                ));
            }
            (DiskRef::Parity(j), Some(intent)) => {
                if intent.params().region_size() != self.layout.region_size()
                    || intent.params().region_count()
                        < self.parity_cover.div_ceil(self.layout.region_size())
                {
                    return Err(ArrayError::Geometry("replacement intent log geometry"));
                }
                // The member is Failed, so `mark_regions_dirty` skips it —
                // but a mark that was already mid-flight on the dying disk
                // may still hold a borrow; surface that as a retryable
                // error instead of panicking.
                let Ok(mut slot) = self.intents[j as usize].try_borrow_mut() else {
                    return Err(ArrayError::Geometry(
                        "intent log busy (in-flight IO on the failed disk); retry",
                    ));
                };
                *slot = intent;
            }
        }
        // Safe: the member is Failed, so no IO holds a borrow on its dev.
        *m.dev.borrow_mut() = new_dev;
        m.health.set(DiskHealth::Rebuilding);
        let total = match disk {
            DiskRef::Data(_) => m.len.div_ceil(self.layout.granule_size()),
            DiskRef::Parity(_) => self.parity_cover / self.layout.granule_size(),
        };
        *self.rebuild.borrow_mut() = Some(RebuildState {
            target: disk,
            cursor: 0,
            total,
        });
        Ok(())
    }

    /// Advance the in-flight rebuild by up to `max_granules` granules.
    /// Resumable and executor-agnostic: the caller (coordinator, sim, or
    /// CLI-driven loop) decides pacing. Coexists with live IO via the
    /// stripe locks.
    pub async fn rebuild_step(&self, max_granules: u64) -> Result<RebuildProgress, ArrayError> {
        let Some(mut st) = *self.rebuild.borrow() else {
            return Err(ArrayError::Geometry("no rebuild in progress"));
        };
        let g = self.layout.granule_size();
        let target = self.member(st.target);

        for _ in 0..max_granules {
            if st.cursor >= st.total {
                break;
            }
            let granule = st.cursor;
            let gstart = self.layout.granule_start(granule);
            {
                let _guard = self.locks.lock(granule..granule + 1).await;
                let rebuilt = self.reconstruct_missing(granule).await?;
                let (_, content) = rebuilt
                    .iter()
                    .find(|(d, _)| *d == st.target)
                    .ok_or(ArrayError::Geometry("rebuild target not missing"))?;

                // Write the granule, clamped to the device end for a data
                // disk's tail granule.
                let write_len = match st.target {
                    DiskRef::Data(_) => (target.len - gstart).min(g) as usize,
                    DiskRef::Parity(_) => g as usize,
                };
                let mut wbuf = AlignedBuf::new(write_len);
                wbuf.as_mut_slice()
                    .copy_from_slice(&content.as_slice()[..write_len]);
                target.write_at(gstart, &wbuf).await?;
            }
            st.cursor += 1;
            *self.rebuild.borrow_mut() = Some(st);
        }

        let done = st.cursor >= st.total;
        if done {
            target.flush().await?;
            target.health.set(DiskHealth::Healthy);
            *self.rebuild.borrow_mut() = None;
            log::info!(
                "rebuild of {:?} complete ({} granules)",
                st.target,
                st.total
            );
        }
        Ok(RebuildProgress {
            target: st.target,
            cursor_granule: st.cursor,
            total_granules: st.total,
            done,
        })
    }
}

/// Outcome of [`ArrayCore::recover`].
#[derive(Debug, Clone, Copy)]
pub struct RecoveryReport {
    pub was_clean: bool,
    pub regions_recovered: u64,
    pub granules_rewritten: u64,
}

/// Cumulative scrub counters (also the progress report).
#[derive(Debug, Clone, Copy, Default)]
pub struct ScrubReport {
    pub cursor_granule: u64,
    pub total_granules: u64,
    pub done: bool,
    /// Codeword-consistent granule positions.
    pub clean: u64,
    /// Inconsistent positions where parity was rewritten from data.
    pub repaired_parity: u64,
}

#[derive(Clone, Copy)]
struct ScrubState {
    cursor: u64,
    report: ScrubReport,
}

impl<D: BlockDev, M: BlockDev> ArrayCore<D, M> {
    /// Advance a scrub by up to `max_granules` granule positions.
    ///
    /// Starts implicitly at position zero; resumable and executor-agnostic.
    /// Requires an all-healthy array (degraded arrays should rebuild first).
    ///
    /// UNRAID-style policy: per granule position, check codeword consistency
    /// (parity recomputed from data == stored parity). On mismatch, the data
    /// disks are trusted and parity is rewritten to match them. With no
    /// content hashes there is no attribution: a silently-corrupt DATA disk
    /// is indistinguishable from stale parity, and scrub will adopt the
    /// corrupt data as truth. This is the accepted trade of the design.
    pub async fn scrub_step(&self, max_granules: u64) -> Result<ScrubReport, ArrayError> {
        if self
            .data
            .iter()
            .chain(self.parity.iter())
            .any(|m| !m.healthy())
        {
            return Err(ArrayError::Geometry("scrub requires a healthy array"));
        }

        let g = self.layout.granule_size();
        let gsize = g as usize;
        let total = self.parity_cover / g;
        let mut st = self.scrub.borrow().unwrap_or(ScrubState {
            cursor: 0,
            report: ScrubReport {
                total_granules: total,
                ..Default::default()
            },
        });

        let n = self.data.len();
        let p = self.parity.len();
        let mut shards: Vec<AlignedBuf> = (0..n).map(|_| AlignedBuf::new(gsize)).collect();
        let mut stored_parity: Vec<AlignedBuf> = (0..p).map(|_| AlignedBuf::new(gsize)).collect();
        let mut parity_out: Vec<AlignedBuf> = (0..p).map(|_| AlignedBuf::new(gsize)).collect();

        for _ in 0..max_granules {
            if st.cursor >= total {
                break;
            }
            let granule = st.cursor;
            let gstart = self.layout.granule_start(granule);
            // The lock serializes against live RMW writes over the same
            // parity bytes; without it a read-check-rewrite could clobber a
            // concurrent write's parity delta.
            let _guard = self.locks.lock(granule..granule + 1).await;

            for (i, m) in self.data.iter().enumerate() {
                if gstart < m.len {
                    m.read_zero_extended(gstart, &mut shards[i]).await?;
                } else {
                    shards[i].zero();
                }
            }
            for (j, m) in self.parity.iter().enumerate() {
                m.read_at(gstart, &mut stored_parity[j]).await?;
            }

            let codeword_ok = {
                let refs: Vec<&[u8]> = shards.iter().map(|b| b.as_slice()).collect();
                let prefs: Vec<&[u8]> = stored_parity.iter().map(|b| b.as_slice()).collect();
                let mut code = self.code.borrow_mut();
                code.verify(&refs, &prefs)?
            };

            if codeword_ok {
                st.report.clean += 1;
            } else {
                log::warn!(
                    "scrub: inconsistent stripe at granule {granule}; rewriting parity from data"
                );
                {
                    let refs: Vec<&[u8]> = shards.iter().map(|b| b.as_slice()).collect();
                    let mut outs: Vec<&mut [u8]> =
                        parity_out.iter_mut().map(|b| b.as_mut_slice()).collect();
                    let mut code = self.code.borrow_mut();
                    code.encode(&refs, &mut outs)?;
                }
                for (j, m) in self.parity.iter().enumerate() {
                    m.write_at(gstart, &parity_out[j]).await?;
                }
                st.report.repaired_parity += 1;
            }

            st.cursor += 1;
            *self.scrub.borrow_mut() = Some(st);
        }

        st.report.cursor_granule = st.cursor;
        st.report.done = st.cursor >= total;
        if st.report.done {
            // Make repairs durable.
            for m in self.parity.iter() {
                m.flush().await?;
            }
            *self.scrub.borrow_mut() = None;
        } else {
            *self.scrub.borrow_mut() = Some(st);
        }
        Ok(st.report)
    }
}
