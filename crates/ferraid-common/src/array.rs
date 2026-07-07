//! The array core: multi-device write orchestration.
//!
//! One `ArrayCore` owns N data devices (each exposed 1:1 as a virtual
//! device), P parity devices, the parity code, the blocksum store, and the
//! stripe-range lock table. All methods take `&self` and are driven
//! cooperatively on a single thread (the coordinator in production, the
//! deterministic executor in simulation); interior mutability is `RefCell`
//! and no borrow is held across an await.
//!
//! ## Write path (RMW)
//! For a write to vdev `i` at `[off, off+len)`:
//! 1. lock the covered granule range (stripe lock — serializes against
//!    writes to the same granules on *any* vdev, which share parity bytes)
//! 2. read old data over the granule-aligned expansion (needed both for the
//!    parity delta and to re-hash partially-covered granules)
//! 3. read old parity over the expansion from every parity device
//! 4. `delta = old ⊕ new`; per-parity delta via linear RS; patch buffers
//! 5. write new data (exact range) and new parity (exact range)
//! 6. update blocksums for every touched granule on the data disk and all
//!    parity disks (RAM cache; persisted at settle/flush-dirty time)
//! 7. return (ack) — durability is `flush`'s job
//!
//! ## Zero-extension convention
//! Parity and granule hashes are defined over granule-aligned content. A
//! data disk whose length is not granule-aligned contributes implicit zeros
//! from its end to the granule boundary; parity devices must cover
//! `align_up(max data len, granule)`. Scrub/recovery must apply the same
//! convention when re-hashing tail granules.

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::blocksum::{BlocksumError, BlocksumStore, DiskRef, hash_granule};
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
    /// The blocksum store failed.
    Blocksum(BlocksumError),
    /// The write-intent log failed.
    Intent(IntentError),
    /// The parity engine rejected the operation (a bug if reachable).
    Parity(ParityError),
    /// A verified read found content that does not match its blocksum.
    VerifyMismatch { vdev: usize, granule: u64 },
    /// Geometry mismatch between layout, devices, and blocksum store.
    Geometry(&'static str),
}

impl std::fmt::Display for ArrayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ArrayError::InvalidRequest => write!(f, "invalid offset/length"),
            ArrayError::NoSuchDevice => write!(f, "no such virtual device"),
            ArrayError::Dev(e) => write!(f, "device error: {e}"),
            ArrayError::Blocksum(e) => write!(f, "blocksum error: {e}"),
            ArrayError::Intent(e) => write!(f, "intent log error: {e}"),
            ArrayError::Parity(e) => write!(f, "parity error: {e}"),
            ArrayError::VerifyMismatch { vdev, granule } => {
                write!(f, "blocksum mismatch on vdev {vdev} granule {granule}")
            }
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
impl From<BlocksumError> for ArrayError {
    fn from(e: BlocksumError) -> Self {
        ArrayError::Blocksum(e)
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

/// Read-verification policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VerifyMode {
    /// Never verify on the read path (scrub-only).
    Off,
    /// Verify granules the read fully covers — zero read amplification.
    #[default]
    Aligned,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ArrayStats {
    pub reads: u64,
    pub writes: u64,
    pub verified_granules: u64,
    pub verify_failures: u64,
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
    verify: VerifyMode,
    data: Vec<Member<D>>,
    parity: Vec<Member<D>>,
    /// Granule-aligned parity coverage: `align_up(max data len, granule)`.
    parity_cover: u64,
    code: RefCell<ParityCode>,
    sums: BlocksumStore<M>,
    intent: IntentLog<M>,
    array_seed: u64,
    locks: RangeLockTable,
    stats: RefCell<ArrayStats>,
    rebuild: RefCell<Option<RebuildState>>,
    scrub: RefCell<Option<ScrubState>>,
}

impl<D: BlockDev, M: BlockDev> ArrayCore<D, M> {
    pub fn new(
        layout: ArrayLayout,
        data_devs: Vec<D>,
        parity_devs: Vec<D>,
        sums: BlocksumStore<M>,
        intent: IntentLog<M>,
        verify: VerifyMode,
    ) -> Result<Rc<Self>, ArrayError> {
        if data_devs.len() != layout.num_data() as usize {
            return Err(ArrayError::Geometry("data device count != layout"));
        }
        if parity_devs.len() != layout.num_parity() as usize {
            return Err(ArrayError::Geometry("parity device count != layout"));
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
        let array_seed = sums.params().array_seed();
        if intent.params().region_size() != layout.region_size() {
            return Err(ArrayError::Geometry("intent log region size != layout"));
        }
        if intent.params().region_count() < parity_cover.div_ceil(layout.region_size()) {
            return Err(ArrayError::Geometry("intent log covers too few regions"));
        }

        let data = data_devs.into_iter().map(Member::new).collect();
        let parity = parity_devs.into_iter().map(Member::new).collect();

        Ok(Rc::new(Self {
            layout,
            verify,
            data,
            parity,
            parity_cover,
            code: RefCell::new(code),
            sums,
            intent,
            array_seed,
            locks: RangeLockTable::new(),
            stats: RefCell::new(ArrayStats::default()),
            rebuild: RefCell::new(None),
            scrub: RefCell::new(None),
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

    pub fn blocksums(&self) -> &BlocksumStore<M> {
        &self.sums
    }

    pub fn intent(&self) -> &IntentLog<M> {
        &self.intent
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

    /// Read `buf.len()` bytes at `off` on vdev, zero-extended reads are not
    /// needed here (requests never extend past the device).
    pub async fn read(
        &self,
        vdev: usize,
        off: u64,
        buf: &mut AlignedBuf,
    ) -> Result<(), ArrayError> {
        self.check_request(vdev, off, buf.len())?;
        self.stats.borrow_mut().reads += 1;

        // Unhealthy vdevs are served by reconstruction.
        if !self.data[vdev].healthy() {
            return self.degraded_read(vdev, off, buf).await;
        }

        let verify_whole = match self.verify {
            VerifyMode::Off => false,
            VerifyMode::Aligned => {
                let g = self.layout.granule_size();
                let end = off + buf.len() as u64;
                off.is_multiple_of(g) && (end.is_multiple_of(g) || end == self.data[vdev].len)
            }
        };

        if !verify_whole {
            return match self.data[vdev].read_at(off, buf).await {
                Ok(()) => Ok(()),
                Err(e) if is_fatal(&e) => {
                    self.mark_failed(DiskRef::Data(vdev as u32), &e);
                    self.degraded_read(vdev, off, buf).await
                }
                Err(e) => Err(e.into()),
            };
        }

        // Lock so we never race a write's data-write/hash-update gap; the
        // degraded fallback reuses the held lock (non-reentrant).
        let end = off + buf.len() as u64;
        let range = self.layout.granule_index(off)..self.layout.granule_index(end - 1) + 1;
        let _guard = self.locks.lock(range.clone()).await;
        match self.data[vdev].read_at(off, buf).await {
            Ok(()) => self.verify_granules(vdev, off, buf.as_slice(), range).await,
            Err(e) if is_fatal(&e) => {
                self.mark_failed(DiskRef::Data(vdev as u32), &e);
                self.degraded_read_locked(vdev, off, buf).await
            }
            Err(e) => Err(e.into()),
        }
    }

    async fn verify_granules(
        &self,
        vdev: usize,
        off: u64,
        content: &[u8],
        granules: Range<u64>,
    ) -> Result<(), ArrayError> {
        let g = self.layout.granule_size() as usize;
        let disk_len = self.data[vdev].len;
        for granule in granules {
            let gstart = self.layout.granule_start(granule);
            let buf_off = (gstart - off) as usize;
            let avail = content.len() - buf_off;
            let stored = self.sums.get(DiskRef::Data(vdev as u32), granule).await?;
            if stored == crate::blocksum::HASH_UNKNOWN {
                continue; // never written (or metadata degraded) — nothing to check
            }
            let actual = if avail >= g {
                hash_granule(self.array_seed, &content[buf_off..buf_off + g])
            } else {
                // Tail granule: hash with the zero-extension convention.
                debug_assert_eq!(gstart + avail as u64, disk_len);
                let mut tmp = vec![0u8; g];
                tmp[..avail].copy_from_slice(&content[buf_off..]);
                hash_granule(self.array_seed, &tmp)
            };
            self.stats.borrow_mut().verified_granules += 1;
            if actual != stored {
                self.stats.borrow_mut().verify_failures += 1;
                return Err(ArrayError::VerifyMismatch { vdev, granule });
            }
        }
        Ok(())
    }

    /// Write `data.len()` bytes at `off` on vdev, maintaining parity and
    /// blocksums. Returns when data and parity writes have completed
    /// (accepted, not durable — see `flush`).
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
        let g = self.layout.granule_size();

        let granules = self.layout.granule_index(off)..self.layout.granule_index(end - 1) + 1;
        let _guard = self.locks.lock(granules.clone()).await;

        // Write-hole protection: the covered regions must be durably marked
        // dirty on the intent log BEFORE any data/parity write below lands.
        // `mark_dirty` returns only once the marking is durable (already-
        // durable regions cost no IO).
        let regions = self.layout.region_index(off)..self.layout.region_index(end - 1) + 1;
        #[cfg(not(feature = "canary-skip-intent"))]
        self.intent.mark_dirty(regions).await?;
        // CANARY: deliberately opens the write hole so the fuzz harness can
        // prove it detects one. Never ships enabled.
        #[cfg(feature = "canary-skip-intent")]
        drop(regions);

        // Granule-aligned expansion, the working extent for this op.
        let exp_start = crate::layout::align_down(off, g);
        let exp_end = crate::layout::align_up(end, g).min(self.parity_cover);
        let exp_len = (exp_end - exp_start) as usize;
        let sub = (off - exp_start) as usize; // write range within the extent

        // Old data over the extent, zero-extended past the disk's end.
        let mut old_data = AlignedBuf::new(exp_len);
        if let Err(e) = disk.read_zero_extended(exp_start, &mut old_data).await {
            if is_fatal(&e) {
                self.mark_failed(DiskRef::Data(vdev as u32), &e);
            }
            return Err(e.into());
        }

        // Old parity over the extent, per healthy parity device (failed ones
        // keep a zeroed placeholder and are skipped below).
        let mut old_parity: Vec<AlignedBuf> = Vec::with_capacity(self.parity.len());
        for (j, p) in self.parity.iter().enumerate() {
            let mut buf = AlignedBuf::new(exp_len);
            if p.writable()
                && let Err(e) = p.read_at(exp_start, &mut buf).await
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
        delta
            .as_mut_slice()
            .copy_from_slice(&old_data.as_slice()[sub..sub + len]);
        crate::parity::xor_into(delta.as_mut_slice(), data.as_slice());

        // Per-parity deltas (linear RS on the sparse delta).
        let mut pdeltas: Vec<AlignedBuf> = (0..self.parity.len())
            .map(|_| AlignedBuf::new(len))
            .collect();
        {
            let mut code = self.code.borrow_mut();
            let mut outs: Vec<&mut [u8]> = pdeltas.iter_mut().map(|b| b.as_mut_slice()).collect();
            code.encode_delta(vdev, delta.as_slice(), &mut outs)?;
        }

        // Patch RAM copies to the new content (for hashing + parity writes).
        old_data.as_mut_slice()[sub..sub + len].copy_from_slice(data.as_slice());
        for (j, pd) in pdeltas.iter().enumerate() {
            crate::parity::xor_into(
                &mut old_parity[j].as_mut_slice()[sub..sub + len],
                pd.as_slice(),
            );
        }

        // Write new data (exact range) and new parity (exact range). A data
        // write failure fails the disk and the request (nothing acked, old
        // parity still consistent); a parity write failure degrades
        // redundancy but the write still succeeds.
        if let Err(e) = disk.write_at(off, data).await {
            self.mark_failed(DiskRef::Data(vdev as u32), &e);
            return Err(e.into());
        }
        for (j, p) in self.parity.iter().enumerate() {
            if !p.writable() {
                continue;
            }
            let mut pbuf = AlignedBuf::new(len);
            pbuf.as_mut_slice()
                .copy_from_slice(&old_parity[j].as_slice()[sub..sub + len]);
            if let Err(e) = p.write_at(off, &pbuf).await {
                if is_fatal(&e) {
                    self.mark_failed(DiskRef::Parity(j as u32), &e);
                } else {
                    return Err(e.into());
                }
            }
        }

        // Blocksums for every touched granule: data disk + healthy parity.
        for granule in granules {
            let goff = (self.layout.granule_start(granule) - exp_start) as usize;
            let gsize = g as usize;
            let dh = hash_granule(self.array_seed, &old_data.as_slice()[goff..goff + gsize]);
            self.sums
                .put(DiskRef::Data(vdev as u32), granule, dh)
                .await?;
            for (j, pb) in old_parity.iter().enumerate() {
                if !self.parity[j].writable() {
                    continue;
                }
                let ph = hash_granule(self.array_seed, &pb.as_slice()[goff..goff + gsize]);
                self.sums
                    .put(DiskRef::Parity(j as u32), granule, ph)
                    .await?;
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
        // Blocksum SSD state is deliberately NOT flushed here: crash
        // recovery recomputes hashes for intent-dirty regions (M5).
        Ok(())
    }

    /// Full settle for clean shutdown: flush every device, persist the
    /// blocksum cache, then clear the intent log and record a clean
    /// shutdown. The caller guarantees quiescence (no in-flight writes).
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
        self.sums.flush_dirty().await?;
        // Only after data+parity+blocksums are durable is it safe to stop
        // considering these regions crash-suspect.
        let dirty = self.intent.dirty_regions();
        if !dirty.is_empty() {
            self.intent.clear_dirty(&dirty).await?;
        }
        self.intent.set_clean_shutdown().await?;
        Ok(())
    }

    /// Crash recovery, run once after assembly and before serving IO.
    ///
    /// For every intent-dirty region: recompute parity from the durable data
    /// disk contents and rewrite it, recompute the blocksums of every
    /// touched granule (data and parity), then persist everything and clear
    /// the log. Data disks are never modified — whatever data landed before
    /// the crash is the truth; parity and hashes are rebuilt to match it.
    /// Idempotent: a crash during recovery leaves the regions dirty and the
    /// next recovery redoes them.
    pub async fn recover(&self) -> Result<RecoveryReport, ArrayError> {
        let dirty = self.intent.dirty_regions();
        if self.intent.was_clean_shutdown() && dirty.is_empty() {
            return Ok(RecoveryReport {
                was_clean: true,
                regions_recovered: 0,
                granules_rewritten: 0,
                hashes_healed: 0,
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

                // Recompute blocksums from the rebuilt truth.
                let granule = self.layout.granule_index(gstart);
                for (i, disk) in self.data.iter().enumerate() {
                    if gstart < disk.len {
                        let h = hash_granule(self.array_seed, shards[i].as_slice());
                        self.sums.put(DiskRef::Data(i as u32), granule, h).await?;
                    }
                }
                for (j, pb) in parity_out.iter().enumerate() {
                    let h = hash_granule(self.array_seed, pb.as_slice());
                    self.sums.put(DiskRef::Parity(j as u32), granule, h).await?;
                }

                granules_rewritten += 1;
                gstart += g;
            }
        }

        // Heal hash entries lost to torn table pages. Every stripe is now
        // consistent (dirty regions recomputed, clean regions untouched by
        // the crash), so disk content is trustworthy to hash directly.
        let mut hashes_healed = 0u64;
        let mut gbuf = AlignedBuf::new(self.layout.granule_size() as usize);
        for (disk, range) in self.sums.scan_invalid().await? {
            for granule in range {
                let gstart = self.layout.granule_start(granule);
                match disk {
                    DiskRef::Data(i) => {
                        let m = &self.data[i as usize];
                        if gstart >= m.len {
                            continue;
                        }
                        m.read_zero_extended(gstart, &mut gbuf).await?;
                    }
                    DiskRef::Parity(j) => {
                        if gstart >= self.parity_cover {
                            continue;
                        }
                        self.parity[j as usize].read_at(gstart, &mut gbuf).await?;
                    }
                }
                let h = hash_granule(self.array_seed, gbuf.as_slice());
                self.sums.put(disk, granule, h).await?;
                hashes_healed += 1;
            }
        }

        // Durability order: parity + blocksums first, then clear the log.
        for p in &self.parity {
            if p.writable() {
                p.flush().await?;
            }
        }
        self.sums.flush_dirty().await?;
        self.intent.clear_dirty(&dirty).await?;
        self.intent.set_clean_shutdown().await?;

        Ok(RecoveryReport {
            was_clean: false,
            regions_recovered: dirty.len() as u64,
            granules_rewritten,
            hashes_healed,
        })
    }

    /// Reconstruct the full granule contents of every non-healthy member at
    /// `granule` from the healthy survivors. Each reconstructed granule is
    /// verified against its stored blocksum (when known) — the blocksums are
    /// what make reconstruction trustworthy. Fails cleanly if more than P
    /// members are missing.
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

        // Verify every reconstruction against its stored blocksum. A failed
        // disk's stored hash still describes its logical content: writes to
        // other members never change it.
        let out: Vec<(DiskRef, AlignedBuf)> = missing_ids.into_iter().zip(missing_bufs).collect();
        for (id, buf) in &out {
            let granule_exists = match *id {
                DiskRef::Data(i) => gstart < self.data[i as usize].len,
                DiskRef::Parity(_) => true,
            };
            if !granule_exists {
                continue;
            }
            let stored = self.sums.get(*id, granule).await?;
            if stored != crate::blocksum::HASH_UNKNOWN
                && hash_granule(self.array_seed, buf.as_slice()) != stored
            {
                self.stats.borrow_mut().verify_failures += 1;
                return Err(ArrayError::VerifyMismatch {
                    vdev: usize::MAX,
                    granule,
                });
            }
        }
        self.stats.borrow_mut().reconstructed_granules += out.len() as u64;
        Ok(out)
    }

    /// Serve a read on an unhealthy vdev by reconstruction.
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
    pub fn replace_disk(&self, disk: DiskRef, new_dev: D) -> Result<(), ArrayError> {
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

                // Hash covers the full granule (zero-extension convention).
                let h = hash_granule(self.array_seed, content.as_slice());
                self.sums.put(st.target, granule, h).await?;
            }
            st.cursor += 1;
            *self.rebuild.borrow_mut() = Some(st);
        }

        let done = st.cursor >= st.total;
        if done {
            target.flush().await?;
            self.sums.flush_dirty().await?;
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
    /// Hash entries recomputed because their table page was torn by the
    /// crash (a page spans many regions, so clean-region entries can be
    /// collateral damage of a dirty-region page write).
    pub hashes_healed: u64,
}

/// Cumulative scrub counters (also the progress report).
#[derive(Debug, Clone, Copy, Default)]
pub struct ScrubReport {
    pub cursor_granule: u64,
    pub total_granules: u64,
    pub done: bool,
    pub clean: u64,
    /// UNKNOWN hashes adopted from verified-consistent stripes.
    pub adopted: u64,
    pub repaired_data: u64,
    pub repaired_parity: u64,
    /// Stripes with damage beyond what hash evidence + parity can fix.
    /// Never "repaired" — reported for operator attention.
    pub unrecoverable: u64,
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
    /// Per stripe, the arbitration policy (PLAN.md decision tree, healthy-
    /// array subset):
    /// - hashes verify + codeword consistent → clean; adopt UNKNOWN hashes
    /// - ≤P members mismatch their hash → treat as erasures, reconstruct
    ///   from verified members, require the reconstruction to match the
    ///   stored hash, rewrite (repair)
    /// - all hashes verify but the codeword is inconsistent → data (hash-
    ///   verified) is trusted, parity is rewritten
    /// - anything else → unrecoverable: reported, never guessed at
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

        for _ in 0..max_granules {
            if st.cursor >= total {
                break;
            }
            let granule = st.cursor;
            let gstart = self.layout.granule_start(granule);
            let _guard = self.locks.lock(granule..granule + 1).await;

            let n = self.data.len();
            let p = self.parity.len();

            // Read every member's granule and compare with stored hashes.
            let mut contents: Vec<AlignedBuf> = Vec::with_capacity(n + p);
            let mut ids: Vec<DiskRef> = Vec::with_capacity(n + p);
            for (i, m) in self.data.iter().enumerate() {
                let mut buf = AlignedBuf::new(gsize);
                if gstart < m.len {
                    m.read_zero_extended(gstart, &mut buf).await?;
                }
                contents.push(buf);
                ids.push(DiskRef::Data(i as u32));
            }
            for (j, m) in self.parity.iter().enumerate() {
                let mut buf = AlignedBuf::new(gsize);
                m.read_at(gstart, &mut buf).await?;
                contents.push(buf);
                ids.push(DiskRef::Parity(j as u32));
            }

            let mut verified: Vec<bool> = Vec::with_capacity(n + p);
            let mut unknown: Vec<bool> = Vec::with_capacity(n + p);
            for (id, content) in ids.iter().zip(contents.iter()) {
                // A data granule wholly past its disk's end has no table
                // entry; treat as verified zeros.
                if let DiskRef::Data(i) = *id
                    && gstart >= self.data[i as usize].len
                {
                    verified.push(true);
                    unknown.push(false);
                    continue;
                }
                let stored = self.sums.get(*id, granule).await?;
                if stored == crate::blocksum::HASH_UNKNOWN {
                    verified.push(false);
                    unknown.push(true);
                } else {
                    verified.push(hash_granule(self.array_seed, content.as_slice()) == stored);
                    unknown.push(false);
                }
            }

            let codeword_ok = {
                let refs: Vec<&[u8]> = contents[..n].iter().map(|b| b.as_slice()).collect();
                let prefs: Vec<&[u8]> = contents[n..].iter().map(|b| b.as_slice()).collect();
                let mut code = self.code.borrow_mut();
                code.verify(&refs, &prefs)?
            };

            let mismatched: Vec<usize> = (0..n + p)
                .filter(|&k| !verified[k] && !unknown[k])
                .collect();

            if mismatched.is_empty() && codeword_ok {
                // Clean stripe; adopt any UNKNOWN hashes from consistent
                // content (heals blocksum-metadata loss).
                let mut adopted_here = false;
                for k in 0..n + p {
                    if unknown[k] {
                        let h = hash_granule(self.array_seed, contents[k].as_slice());
                        self.sums.put(ids[k], granule, h).await?;
                        adopted_here = true;
                    }
                }
                if adopted_here {
                    st.report.adopted += 1;
                } else {
                    st.report.clean += 1;
                }
            } else if mismatched.is_empty() {
                // Every hash verifies but the codeword is inconsistent. If
                // ALL data members are hash-verified the data is the truth:
                // rewrite parity. Otherwise (UNKNOWNs in play) it is
                // ambiguous.
                if (0..n).all(|k| verified[k]) {
                    log::warn!(
                        "scrub: consistent-hash write hole at granule {granule}; rewriting parity"
                    );
                    let mut pout: Vec<AlignedBuf> =
                        (0..p).map(|_| AlignedBuf::new(gsize)).collect();
                    {
                        let refs: Vec<&[u8]> = contents[..n].iter().map(|b| b.as_slice()).collect();
                        let mut outs: Vec<&mut [u8]> =
                            pout.iter_mut().map(|b| b.as_mut_slice()).collect();
                        let mut code = self.code.borrow_mut();
                        code.encode(&refs, &mut outs)?;
                    }
                    for (j, buf) in pout.iter().enumerate() {
                        self.parity[j].write_at(gstart, buf).await?;
                        let h = hash_granule(self.array_seed, buf.as_slice());
                        self.sums.put(DiskRef::Parity(j as u32), granule, h).await?;
                    }
                    st.report.repaired_parity += 1;
                } else {
                    log::error!("scrub: unattributable inconsistency at granule {granule}");
                    st.report.unrecoverable += 1;
                }
            } else if mismatched.len() <= p {
                // Hash evidence locates the corruption: reconstruct the
                // mismatched members as erasures. UNKNOWN-hash members may
                // serve as present shards — every repair is still gated on
                // the reconstruction matching the mismatched member's
                // STORED hash, so a corrupt unknown shard poisons the
                // reconstruction detectably (2^-128 false accept) and the
                // stripe falls through to unrecoverable instead.
                let to_shard = |d: DiskRef| match d {
                    DiskRef::Data(i) => crate::parity::ShardId::Data(i as usize),
                    DiskRef::Parity(j) => crate::parity::ShardId::Parity(j as usize),
                };
                let missing_idx: Vec<usize> = (0..n + p)
                    .filter(|&k| !verified[k] && !unknown[k])
                    .collect();
                let mut rebuilt: Vec<AlignedBuf> =
                    missing_idx.iter().map(|_| AlignedBuf::new(gsize)).collect();
                {
                    let present: Vec<(crate::parity::ShardId, &[u8])> = (0..n + p)
                        .filter(|&k| verified[k] || unknown[k])
                        .map(|k| (to_shard(ids[k]), contents[k].as_slice()))
                        .collect();
                    let mut missing: Vec<(crate::parity::ShardId, &mut [u8])> = missing_idx
                        .iter()
                        .zip(rebuilt.iter_mut())
                        .map(|(&k, b)| (to_shard(ids[k]), b.as_mut_slice()))
                        .collect();
                    let mut code = self.code.borrow_mut();
                    code.reconstruct(gsize, &present, &mut missing)?;
                }

                let mut evidence_holds = true;
                for (&k, buf) in missing_idx.iter().zip(rebuilt.iter()) {
                    let stored = self.sums.get(ids[k], granule).await?;
                    if hash_granule(self.array_seed, buf.as_slice()) != stored {
                        evidence_holds = false;
                    }
                }

                if evidence_holds {
                    for (&k, buf) in missing_idx.iter().zip(rebuilt.iter()) {
                        let id = ids[k];
                        let write_len = match id {
                            DiskRef::Data(i) => {
                                let dlen = self.data[i as usize].len;
                                if gstart >= dlen {
                                    continue;
                                }
                                (dlen - gstart).min(g) as usize
                            }
                            DiskRef::Parity(_) => gsize,
                        };
                        let mut wbuf = AlignedBuf::new(write_len);
                        wbuf.as_mut_slice()
                            .copy_from_slice(&buf.as_slice()[..write_len]);
                        self.member(id).write_at(gstart, &wbuf).await?;
                        match id {
                            DiskRef::Data(_) => st.report.repaired_data += 1,
                            DiskRef::Parity(_) => st.report.repaired_parity += 1,
                        }
                        log::warn!("scrub: repaired {id:?} at granule {granule}");
                    }
                } else {
                    log::error!(
                        "scrub: reconstruction contradicts stored hashes at granule {granule}"
                    );
                    st.report.unrecoverable += 1;
                }
            } else {
                log::error!(
                    "scrub: damage beyond tolerance at granule {granule} ({} mismatched)",
                    mismatched.len()
                );
                st.report.unrecoverable += 1;
            }

            st.cursor += 1;
            *self.scrub.borrow_mut() = Some(st);
        }

        st.report.cursor_granule = st.cursor;
        st.report.done = st.cursor >= total;
        if st.report.done {
            // Make repairs and adopted hashes durable.
            for m in self.data.iter().chain(self.parity.iter()) {
                m.flush().await?;
            }
            self.sums.flush_dirty().await?;
            *self.scrub.borrow_mut() = None;
        } else {
            *self.scrub.borrow_mut() = Some(st);
        }
        Ok(st.report)
    }
}
