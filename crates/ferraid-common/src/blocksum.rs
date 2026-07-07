//! XXH3-128 blocksum store: per-granule content hashes for every disk (data
//! and parity), cached in RAM with dirty tracking and persisted to SSD in
//! self-verifying pages (see [`crate::format`]).
//!
//! # On-device layout
//!
//! ```text
//! page 0   superblock slot A   \  A/B pair: a torn superblock write leaves the
//! page 1   superblock slot B   /  other slot intact; open picks the newest valid
//! page 2   ┐
//!   ...     │  one contiguous table per disk, in DiskRef order (all data disks
//!   ...     │  by index, then all parity disks by index). Each table is
//!   ...     ┘  ceil(granule_count / ENTRIES_PER_PAGE) single-slot SVP pages.
//! ```
//!
//! A blocksum table page is single-slot: there is no A/B redundancy, because a
//! torn table page simply fails SVP validation and every entry it held degrades
//! to [`HASH_UNKNOWN`] (the intent log, M5, makes that recoverable). The
//! guarantee this module provides is narrower and absolute: **a page never
//! validates carrying a mix of pre-crash and post-crash entries** — SVP's
//! whole-page trailer gives us that for free.
//!
//! # Concurrency
//!
//! Every method takes `&self`; all mutable state lives behind a `RefCell`. The
//! single hard rule (single-threaded cooperative model): **never hold a
//! `RefCell` borrow across an `await`**. Each method copies what it needs out
//! of the cell, drops the borrow, awaits device IO, then re-borrows.

use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::format::svp::{self, PAGE_SIZE, PAYLOAD_CAPACITY, PageRole, seal_page};

use xxhash_rust::xxh3::xxh3_128_with_seed;

/// A per-granule content hash: XXH3-128, little-endian.
pub type GranuleHash = [u8; 16];

/// The reserved "never written / unknown" hash value.
pub const HASH_UNKNOWN: GranuleHash = [0u8; 16];

/// Value substituted for a real content hash that happens to be all-zero, so a
/// genuine hash is never mistaken for [`HASH_UNKNOWN`]. The 2^-128 chance of a
/// collision is remapped deterministically to this constant.
const HASH_ZERO_REMAP: GranuleHash = [0xffu8; 16];

/// Number of 16-byte hash entries that fit in one table page's payload.
pub const ENTRIES_PER_PAGE: usize = PAYLOAD_CAPACITY / 16;
const ENTRIES_PER_PAGE_U64: u64 = ENTRIES_PER_PAGE as u64;

/// Default cache budget in resident pages (~256 MiB of tables). Generous: small
/// arrays stay fully resident; clean pages are evicted LRU past this, dirty
/// pages are pinned.
pub const DEFAULT_MAX_RESIDENT: usize = 64 * 1024;

/// Retained-buffer cap for the store's page-IO buffer pool.
const BUF_POOL_CAP: usize = 8;

/// XXH3-128 of a granule's content, seeded with `array_seed`.
///
/// Never returns [`HASH_UNKNOWN`]: an all-zero digest (probability 2^-128) is
/// remapped to [`HASH_ZERO_REMAP`] so "unknown" and "hashed to zero" stay
/// distinguishable. Deterministic and stable across calls.
pub fn hash_granule(array_seed: u64, data: &[u8]) -> GranuleHash {
    remap_sentinel(xxh3_128_with_seed(data, array_seed).to_le_bytes())
}

/// Remap the all-zero digest to the reserved constant; pass everything else
/// through unchanged. Split out so its determinism is unit-testable.
fn remap_sentinel(hash: GranuleHash) -> GranuleHash {
    if hash == HASH_UNKNOWN {
        HASH_ZERO_REMAP
    } else {
        hash
    }
}

/// Identifies one member disk of the array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiskRef {
    /// Data disk `n` (0-based).
    Data(u32),
    /// Parity disk `n` (0-based).
    Parity(u32),
}

impl DiskRef {
    /// Serialized role byte: 0 = data, 1 = parity.
    const fn role_byte(self) -> u8 {
        match self {
            DiskRef::Data(_) => 0,
            DiskRef::Parity(_) => 1,
        }
    }

    const fn index(self) -> u32 {
        match self {
            DiskRef::Data(i) | DiskRef::Parity(i) => i,
        }
    }

    const fn from_parts(role: u8, index: u32) -> Option<DiskRef> {
        match role {
            0 => Some(DiskRef::Data(index)),
            1 => Some(DiskRef::Parity(index)),
            _ => None,
        }
    }
}

/// Geometry the store persists in its superblock and hashes against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlocksumParams {
    array_uuid: [u8; 16],
    array_seed: u64,
    granule_size: u64,
    /// `(disk, granule_count)`, kept sorted by [`DiskRef`] (data-then-parity).
    disks: Vec<(DiskRef, u64)>,
}

impl BlocksumParams {
    /// Build params. `disks` is sorted into canonical DiskRef order so the
    /// on-device table order is independent of caller ordering.
    pub fn new(
        array_uuid: [u8; 16],
        array_seed: u64,
        granule_size: u64,
        mut disks: Vec<(DiskRef, u64)>,
    ) -> Self {
        disks.sort_by_key(|&(d, _)| d);
        Self {
            array_uuid,
            array_seed,
            granule_size,
            disks,
        }
    }

    /// The array UUID.
    pub fn array_uuid(&self) -> &[u8; 16] {
        &self.array_uuid
    }

    /// The seed mixed into every granule hash.
    pub fn array_seed(&self) -> u64 {
        self.array_seed
    }

    /// Granule size in bytes (metadata for the array core; unused internally).
    pub fn granule_size(&self) -> u64 {
        self.granule_size
    }

    /// The disks and their granule counts, in canonical order.
    pub fn disks(&self) -> &[(DiskRef, u64)] {
        &self.disks
    }

    /// Granule count of `disk`, if present.
    pub fn granule_count(&self, disk: DiskRef) -> Option<u64> {
        self.disks
            .iter()
            .find(|&&(d, _)| d == disk)
            .map(|&(_, gc)| gc)
    }

    /// Minimum SSD length in bytes required to hold this store's pages.
    pub fn device_len_required(&self) -> u64 {
        let mut pages = 2u64; // superblock A + B
        for &(_, gc) in &self.disks {
            pages += gc.div_ceil(ENTRIES_PER_PAGE_U64);
        }
        pages * PAGE_SIZE as u64
    }
}

/// One disk's table placement within the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DiskTable {
    disk: DiskRef,
    granule_count: u64,
    start_page: u64,
    page_count: u64,
}

/// The full device page map: superblock slots plus per-disk tables.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TableLayout {
    tables: Vec<DiskTable>,
    total_pages: u64,
}

/// Where a `(disk, granule)` lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Loc {
    /// Absolute device page number.
    page_no: u64,
    /// Entry index within that page.
    local_idx: usize,
    /// How many entries this page holds (full page, or a partial last page).
    entry_count: usize,
}

impl TableLayout {
    /// Lay tables out contiguously from page 2 in canonical disk order.
    fn build(params: &BlocksumParams) -> Result<Self, BlocksumError> {
        if params.disks.is_empty() {
            return Err(BlocksumError::InvalidParams);
        }
        let mut tables = Vec::with_capacity(params.disks.len());
        let mut next = 2u64;
        let mut prev: Option<DiskRef> = None;
        for &(disk, gc) in &params.disks {
            if prev == Some(disk) {
                return Err(BlocksumError::InvalidParams); // duplicate disk
            }
            prev = Some(disk);
            let page_count = gc.div_ceil(ENTRIES_PER_PAGE_U64);
            tables.push(DiskTable {
                disk,
                granule_count: gc,
                start_page: next,
                page_count,
            });
            next += page_count;
        }
        Ok(Self {
            tables,
            total_pages: next,
        })
    }

    fn table_for(&self, disk: DiskRef) -> Option<&DiskTable> {
        self.tables.iter().find(|t| t.disk == disk)
    }

    /// Map `(disk, granule)` to its device page and in-page position.
    fn locate(&self, disk: DiskRef, granule: u64) -> Result<Loc, BlocksumError> {
        let t = self
            .table_for(disk)
            .ok_or(BlocksumError::UnknownDisk(disk))?;
        if granule >= t.granule_count {
            return Err(BlocksumError::GranuleOutOfRange { disk, granule });
        }
        let local_page = granule / ENTRIES_PER_PAGE_U64;
        let local_idx = (granule % ENTRIES_PER_PAGE_U64) as usize;
        let page_no = t.start_page + local_page;
        let remaining = t.granule_count - local_page * ENTRIES_PER_PAGE_U64;
        let entry_count = remaining.min(ENTRIES_PER_PAGE_U64) as usize;
        Ok(Loc {
            page_no,
            local_idx,
            entry_count,
        })
    }
}

/// Errors from the blocksum store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlocksumError {
    /// A device IO error (these propagate; a torn/invalid *page* does not).
    Dev(DevError),
    /// Neither superblock slot validated on `open`.
    NoValidSuperblock,
    /// A superblock validated but its payload is malformed or inconsistent.
    CorruptSuperblock,
    /// The device is too small for the store's geometry.
    DeviceTooSmall,
    /// Invalid params (no disks, duplicate disk, or unusable IO alignment).
    InvalidParams,
    /// Too many disks to fit the superblock in one page.
    TooManyDisks,
    /// `get`/`put` named a disk not in the array.
    UnknownDisk(DiskRef),
    /// `get`/`put` granule index is beyond the disk's granule count.
    GranuleOutOfRange { disk: DiskRef, granule: u64 },
}

impl std::fmt::Display for BlocksumError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BlocksumError::Dev(e) => write!(f, "device error: {e}"),
            BlocksumError::NoValidSuperblock => f.write_str("no valid superblock slot"),
            BlocksumError::CorruptSuperblock => f.write_str("superblock payload is corrupt"),
            BlocksumError::DeviceTooSmall => f.write_str("device too small for geometry"),
            BlocksumError::InvalidParams => f.write_str("invalid blocksum params"),
            BlocksumError::TooManyDisks => f.write_str("too many disks for one superblock page"),
            BlocksumError::UnknownDisk(d) => write!(f, "unknown disk {d:?}"),
            BlocksumError::GranuleOutOfRange { disk, granule } => {
                write!(f, "granule {granule} out of range for {disk:?}")
            }
        }
    }
}

impl std::error::Error for BlocksumError {}

impl From<DevError> for BlocksumError {
    fn from(e: DevError) -> Self {
        BlocksumError::Dev(e)
    }
}

/// Snapshot of cache occupancy and the running invalid-page counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    /// Table pages currently held in RAM.
    pub resident_pages: usize,
    /// Of those, how many are dirty (pending flush; pinned in cache).
    pub dirty_pages: usize,
    /// Table pages that failed SVP validation on load over this store's life.
    pub invalid_pages_encountered: u64,
}

/// A resident table page: its decoded entries plus bookkeeping.
struct CachePage {
    entries: Box<[GranuleHash]>,
    dirty: bool,
    last_used: u64,
    /// Set when the page failed SVP validation at load; consumed by
    /// [`BlocksumStore::scan_invalid`].
    was_invalid: bool,
}

/// A page just read from the device, decoded.
struct LoadedPage {
    entries: Box<[GranuleHash]>,
    valid: bool,
}

/// All interior-mutable store state, behind one `RefCell`.
struct State {
    pages: BTreeMap<u64, CachePage>,
    lru_tick: u64,
    max_resident: usize,
    invalid_pages_encountered: u64,
    /// Monotonic epoch stamped on the next page write.
    next_epoch: u64,
}

/// A blocksum store over an SSD [`BlockDev`].
pub struct BlocksumStore<D: BlockDev> {
    dev: D,
    params: BlocksumParams,
    layout: TableLayout,
    state: RefCell<State>,
    /// Page-sized scratch buffers, reused across sequential IO.
    bufs: RefCell<Vec<AlignedBuf>>,
}

impl<D: BlockDev> BlocksumStore<D> {
    /// Format a fresh store: write both superblock slots and all-`UNKNOWN`
    /// tables, then flush. Fails if the device is too small or the geometry is
    /// invalid.
    pub async fn create(dev: D, params: BlocksumParams) -> Result<Self, BlocksumError> {
        check_alignment(&dev)?;
        let layout = TableLayout::build(&params)?;
        let required = layout.total_pages * PAGE_SIZE as u64;
        if dev.len_bytes() < required {
            return Err(BlocksumError::DeviceTooSmall);
        }

        let sb_payload = encode_superblock(&params, &layout)?;
        let mut buf = AlignedBuf::new(PAGE_SIZE);
        let mut epoch = 0u64;

        // Superblock A (epoch 1) then B (epoch 2): identical content, distinct
        // epochs so a future open deterministically prefers B.
        for slot in 0..2u64 {
            epoch += 1;
            seal_page(
                PageRole::BlocksumSuperblock,
                &params.array_uuid,
                epoch,
                &sb_payload,
                buf.as_mut_slice(),
            )
            .map_err(|_| BlocksumError::CorruptSuperblock)?;
            dev.write_at(slot * PAGE_SIZE as u64, &buf).await?;
        }

        // All-UNKNOWN tables. `payload` stays all-zero (== HASH_UNKNOWN entries)
        // throughout; we only vary how many entries each page declares.
        let payload = [0u8; PAYLOAD_CAPACITY];
        for t in &layout.tables {
            for lp in 0..t.page_count {
                let remaining = t.granule_count - lp * ENTRIES_PER_PAGE_U64;
                let ec = remaining.min(ENTRIES_PER_PAGE_U64) as usize;
                epoch += 1;
                seal_page(
                    PageRole::BlocksumTable,
                    &params.array_uuid,
                    epoch,
                    &payload[..ec * 16],
                    buf.as_mut_slice(),
                )
                .expect("table payload fits");
                dev.write_at((t.start_page + lp) * PAGE_SIZE as u64, &buf)
                    .await?;
            }
        }

        dev.flush().await?;
        Ok(Self::from_parts(dev, params, layout, epoch))
    }

    /// Open an existing store: read both superblock slots, take the newest that
    /// validates, and rebuild geometry from its payload.
    pub async fn open(dev: D) -> Result<Self, BlocksumError> {
        check_alignment(&dev)?;
        let mut buf = AlignedBuf::new(PAGE_SIZE);
        let mut best: Option<(u64, BlocksumParams, TableLayout)> = None;

        for slot in 0..2u64 {
            dev.read_at(slot * PAGE_SIZE as u64, &mut buf).await?;
            let Ok((header, payload)) = svp::read_page(buf.as_slice()) else {
                continue; // torn/corrupt slot
            };
            if header.role != PageRole::BlocksumSuperblock.as_u8() {
                continue;
            }
            let Ok((params, layout)) = decode_superblock(&header.uuid, payload) else {
                continue;
            };
            if best.as_ref().is_none_or(|(e, ..)| header.epoch > *e) {
                best = Some((header.epoch, params, layout));
            }
        }

        let (max_epoch, params, layout) = best.ok_or(BlocksumError::NoValidSuperblock)?;
        Ok(Self::from_parts(dev, params, layout, max_epoch))
    }

    fn from_parts(dev: D, params: BlocksumParams, layout: TableLayout, last_epoch: u64) -> Self {
        Self {
            dev,
            params,
            layout,
            state: RefCell::new(State {
                pages: BTreeMap::new(),
                lru_tick: 0,
                max_resident: DEFAULT_MAX_RESIDENT,
                invalid_pages_encountered: 0,
                next_epoch: last_epoch,
            }),
            bufs: RefCell::new(Vec::new()),
        }
    }

    /// The persisted geometry.
    pub fn params(&self) -> &BlocksumParams {
        &self.params
    }

    /// Read the stored hash for `(disk, granule)`, loading the containing table
    /// page on a cache miss. An invalid page reads as [`HASH_UNKNOWN`].
    pub async fn get(&self, disk: DiskRef, granule: u64) -> Result<GranuleHash, BlocksumError> {
        let loc = self.layout.locate(disk, granule)?;
        // Fast path: page resident.
        {
            let mut state = self.state.borrow_mut();
            if state.pages.contains_key(&loc.page_no) {
                let tick = bump_tick(&mut state);
                let p = state.pages.get_mut(&loc.page_no).unwrap();
                p.last_used = tick;
                return Ok(p.entries[loc.local_idx]);
            }
        }
        // Miss: load (await), then read.
        self.load_and_insert(&loc).await?;
        let state = self.state.borrow();
        let p = state.pages.get(&loc.page_no).expect("resident after load");
        Ok(p.entries[loc.local_idx])
    }

    /// Update the stored hash for `(disk, granule)`, loading the page on a
    /// miss, and mark it dirty (pinned until [`flush_dirty`](Self::flush_dirty)).
    pub async fn put(
        &self,
        disk: DiskRef,
        granule: u64,
        hash: GranuleHash,
    ) -> Result<(), BlocksumError> {
        let loc = self.layout.locate(disk, granule)?;
        {
            let mut state = self.state.borrow_mut();
            if state.pages.contains_key(&loc.page_no) {
                let tick = bump_tick(&mut state);
                let p = state.pages.get_mut(&loc.page_no).unwrap();
                p.entries[loc.local_idx] = hash;
                p.dirty = true;
                p.last_used = tick;
                return Ok(());
            }
        }
        self.load_and_insert(&loc).await?;
        let mut state = self.state.borrow_mut();
        let tick = bump_tick(&mut state);
        let p = state
            .pages
            .get_mut(&loc.page_no)
            .expect("resident after load");
        p.entries[loc.local_idx] = hash;
        p.dirty = true;
        p.last_used = tick;
        Ok(())
    }

    /// Write every dirty page (fresh epoch each), then `dev.flush()`. Returns
    /// the number of pages written. A device write error re-dirties that page
    /// and aborts; a `put` interleaved mid-flush simply re-dirties its page for
    /// the next call.
    pub async fn flush_dirty(&self) -> Result<usize, BlocksumError> {
        let dirty_pages: Vec<u64> = {
            let state = self.state.borrow();
            state
                .pages
                .iter()
                .filter(|(_, p)| p.dirty)
                .map(|(&k, _)| k)
                .collect()
        };
        if dirty_pages.is_empty() {
            return Ok(0);
        }

        let mut written = 0usize;
        let mut payload = [0u8; PAYLOAD_CAPACITY];
        for page_no in dirty_pages {
            // Snapshot payload + epoch under a short borrow; optimistically
            // clear the dirty flag. A racing put re-sets it during the write.
            let (payload_len, epoch) = {
                let mut state = self.state.borrow_mut();
                let still_dirty = matches!(state.pages.get(&page_no), Some(p) if p.dirty);
                if !still_dirty {
                    continue;
                }
                state.next_epoch += 1;
                let epoch = state.next_epoch;
                let p = state.pages.get_mut(&page_no).unwrap();
                p.dirty = false;
                for (i, h) in p.entries.iter().enumerate() {
                    payload[i * 16..i * 16 + 16].copy_from_slice(h);
                }
                (p.entries.len() * 16, epoch)
            };

            let mut buf = self.take_buf();
            seal_page(
                PageRole::BlocksumTable,
                &self.params.array_uuid,
                epoch,
                &payload[..payload_len],
                buf.as_mut_slice(),
            )
            .expect("table payload fits");
            let res = self.dev.write_at(page_no * PAGE_SIZE as u64, &buf).await;
            self.return_buf(buf);

            match res {
                Ok(()) => written += 1,
                Err(e) => {
                    // Re-dirty so a retry rewrites it.
                    let mut state = self.state.borrow_mut();
                    if let Some(p) = state.pages.get_mut(&page_no) {
                        p.dirty = true;
                    }
                    return Err(BlocksumError::Dev(e));
                }
            }
        }

        self.dev.flush().await?;
        Ok(written)
    }

    /// Sweep every table page (loading absent ones — SSD reads only) and
    /// report the granule ranges of pages that failed SVP validation, then
    /// clear those flags. A torn table-page write destroys entries for
    /// granules OUTSIDE the crash's dirty regions too (a page spans many
    /// regions), so recovery calls this after its dirty-region pass and
    /// recomputes exactly the reported granules from disk content.
    pub async fn scan_invalid(
        &self,
    ) -> Result<Vec<(DiskRef, std::ops::Range<u64>)>, BlocksumError> {
        let tables: Vec<DiskTable> = self.layout.tables.clone();
        let mut out = Vec::new();
        for t in tables {
            for k in 0..t.page_count {
                let first = k * ENTRIES_PER_PAGE_U64;
                let entry_count = (t.granule_count - first).min(ENTRIES_PER_PAGE_U64) as usize;
                let loc = Loc {
                    page_no: t.start_page + k,
                    local_idx: 0,
                    entry_count,
                };
                let resident = self.state.borrow().pages.contains_key(&loc.page_no);
                if !resident {
                    self.load_and_insert(&loc).await?;
                }
                let mut state = self.state.borrow_mut();
                let page = state
                    .pages
                    .get_mut(&loc.page_no)
                    .expect("resident after load");
                if page.was_invalid {
                    page.was_invalid = false;
                    out.push((t.disk, first..first + entry_count as u64));
                }
            }
        }
        Ok(out)
    }

    /// Adjust the resident-page budget (evicting clean LRU pages if needed).
    pub fn set_max_resident(&self, max: usize) {
        let mut state = self.state.borrow_mut();
        state.max_resident = max.max(1);
        maybe_evict(&mut state);
    }

    /// Cache occupancy and the invalid-page counter.
    pub fn cache_stats(&self) -> CacheStats {
        let state = self.state.borrow();
        CacheStats {
            resident_pages: state.pages.len(),
            dirty_pages: state.pages.values().filter(|p| p.dirty).count(),
            invalid_pages_encountered: state.invalid_pages_encountered,
        }
    }

    /// Read a table page from the device, decode it, and insert it into the
    /// cache if no concurrent load beat us to it.
    async fn load_and_insert(&self, loc: &Loc) -> Result<(), BlocksumError> {
        let mut buf = self.take_buf();
        let read = self
            .dev
            .read_at(loc.page_no * PAGE_SIZE as u64, &mut buf)
            .await;
        let loaded = match read {
            Ok(()) => decode_table_page(&self.params.array_uuid, buf.as_slice(), loc.entry_count),
            Err(e) => {
                self.return_buf(buf);
                return Err(BlocksumError::Dev(e));
            }
        };
        self.return_buf(buf);

        let mut state = self.state.borrow_mut();
        if !state.pages.contains_key(&loc.page_no) {
            if !loaded.valid {
                state.invalid_pages_encountered += 1;
            }
            let tick = bump_tick(&mut state);
            state.pages.insert(
                loc.page_no,
                CachePage {
                    entries: loaded.entries,
                    // An invalid page is re-sealed on the next flush.
                    dirty: !loaded.valid,
                    last_used: tick,
                    was_invalid: !loaded.valid,
                },
            );
            // Protect the page we just loaded: the caller reads it next, and
            // if it were the sole clean page under a tiny budget it would
            // otherwise be evicted immediately.
            evict_impl(&mut state, Some(loc.page_no));
        }
        Ok(())
    }

    fn take_buf(&self) -> AlignedBuf {
        self.bufs
            .borrow_mut()
            .pop()
            .unwrap_or_else(|| AlignedBuf::new(PAGE_SIZE))
    }

    fn return_buf(&self, buf: AlignedBuf) {
        let mut pool = self.bufs.borrow_mut();
        if pool.len() < BUF_POOL_CAP {
            pool.push(buf);
        }
    }
}

/// Advance and return the LRU clock.
fn bump_tick(state: &mut State) -> u64 {
    state.lru_tick += 1;
    state.lru_tick
}

/// Evict clean pages, least-recently-used first, until within budget. Dirty
/// pages are pinned, so the budget may be exceeded when everything is dirty.
fn maybe_evict(state: &mut State) {
    evict_impl(state, None);
}

/// Eviction core; `keep` names a page that must not be evicted (the one a
/// caller is about to read).
fn evict_impl(state: &mut State, keep: Option<u64>) {
    while state.pages.len() > state.max_resident {
        let victim = state
            .pages
            .iter()
            .filter(|(k, p)| !p.dirty && Some(**k) != keep)
            .min_by_key(|(_, p)| p.last_used)
            .map(|(&k, _)| k);
        match victim {
            Some(k) => {
                state.pages.remove(&k);
            }
            None => break, // nothing evictable (all dirty / all protected)
        }
    }
}

/// Decode a device page into `entry_count` entries. A page that fails SVP
/// validation yields all-`UNKNOWN` entries and `valid = false`.
fn decode_table_page(uuid: &[u8; 16], page: &[u8], entry_count: usize) -> LoadedPage {
    match svp::open_page(PageRole::BlocksumTable, uuid, page) {
        Ok((_epoch, payload)) => {
            let mut entries = vec![HASH_UNKNOWN; entry_count].into_boxed_slice();
            for (i, e) in entries.iter_mut().enumerate() {
                let s = i * 16;
                if s + 16 <= payload.len() {
                    e.copy_from_slice(&payload[s..s + 16]);
                }
            }
            LoadedPage {
                entries,
                valid: true,
            }
        }
        Err(_) => LoadedPage {
            entries: vec![HASH_UNKNOWN; entry_count].into_boxed_slice(),
            valid: false,
        },
    }
}

// ---- superblock payload codec (fixed little-endian layout) ------------------
//
// [0..16)  array_uuid
// [16..24) array_seed        u64
// [24..32) granule_size      u64
// [32..36) disk_count        u32
// [36..)   entries, 24 bytes each:
//          [0]     role byte (0 data, 1 parity)
//          [1..4)  reserved
//          [4..8)  index      u32
//          [8..16) granule_count u64
//          [16..24) start_page u64

const SB_HEADER: usize = 36;
const SB_ENTRY: usize = 24;

fn encode_superblock(
    params: &BlocksumParams,
    layout: &TableLayout,
) -> Result<Vec<u8>, BlocksumError> {
    let n = layout.tables.len();
    let total = SB_HEADER + SB_ENTRY * n;
    if total > PAYLOAD_CAPACITY {
        return Err(BlocksumError::TooManyDisks);
    }
    let mut buf = vec![0u8; total];
    buf[0..16].copy_from_slice(&params.array_uuid);
    buf[16..24].copy_from_slice(&params.array_seed.to_le_bytes());
    buf[24..32].copy_from_slice(&params.granule_size.to_le_bytes());
    buf[32..36].copy_from_slice(&(n as u32).to_le_bytes());
    for (i, t) in layout.tables.iter().enumerate() {
        let b = SB_HEADER + SB_ENTRY * i;
        buf[b] = t.disk.role_byte();
        buf[b + 4..b + 8].copy_from_slice(&t.disk.index().to_le_bytes());
        buf[b + 8..b + 16].copy_from_slice(&t.granule_count.to_le_bytes());
        buf[b + 16..b + 24].copy_from_slice(&t.start_page.to_le_bytes());
    }
    Ok(buf)
}

fn decode_superblock(
    header_uuid: &[u8; 16],
    payload: &[u8],
) -> Result<(BlocksumParams, TableLayout), BlocksumError> {
    if payload.len() < SB_HEADER {
        return Err(BlocksumError::CorruptSuperblock);
    }
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&payload[0..16]);
    if &uuid != header_uuid {
        return Err(BlocksumError::CorruptSuperblock);
    }
    let array_seed = u64::from_le_bytes(payload[16..24].try_into().unwrap());
    let granule_size = u64::from_le_bytes(payload[24..32].try_into().unwrap());
    let disk_count = u32::from_le_bytes(payload[32..36].try_into().unwrap()) as usize;

    let need = SB_HEADER + SB_ENTRY * disk_count;
    if payload.len() < need {
        return Err(BlocksumError::CorruptSuperblock);
    }

    let mut disks = Vec::with_capacity(disk_count);
    let mut stored_starts = Vec::with_capacity(disk_count);
    for i in 0..disk_count {
        let b = SB_HEADER + SB_ENTRY * i;
        let role = payload[b];
        let index = u32::from_le_bytes(payload[b + 4..b + 8].try_into().unwrap());
        let gc = u64::from_le_bytes(payload[b + 8..b + 16].try_into().unwrap());
        let start = u64::from_le_bytes(payload[b + 16..b + 24].try_into().unwrap());
        let disk = DiskRef::from_parts(role, index).ok_or(BlocksumError::CorruptSuperblock)?;
        disks.push((disk, gc));
        stored_starts.push((disk, start));
    }

    let params = BlocksumParams::new(uuid, array_seed, granule_size, disks);
    let layout = TableLayout::build(&params)?;
    // Cross-check the recomputed layout against the stored offsets.
    for (disk, start) in stored_starts {
        match layout.table_for(disk) {
            Some(t) if t.start_page == start => {}
            _ => return Err(BlocksumError::CorruptSuperblock),
        }
    }
    Ok((params, layout))
}

/// Reject devices whose IO alignment does not divide the page size.
fn check_alignment<D: BlockDev>(dev: &D) -> Result<(), BlocksumError> {
    let align = dev.io_align() as u64;
    if align == 0 || !(PAGE_SIZE as u64).is_multiple_of(align) {
        return Err(BlocksumError::InvalidParams);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const UUID: [u8; 16] = [9u8; 16];

    #[test]
    fn entries_per_page_is_251() {
        assert_eq!(ENTRIES_PER_PAGE, 251);
    }

    #[test]
    fn hash_granule_is_stable_and_seed_sensitive() {
        let data = b"the quick brown granule";
        let a = hash_granule(0, data);
        assert_eq!(a, hash_granule(0, data), "stable across calls");
        assert_ne!(a, hash_granule(1, data), "seed changes the hash");
        assert_ne!(a, hash_granule(0, b"different"), "content changes the hash");
        assert_ne!(a, HASH_UNKNOWN);
    }

    #[test]
    fn sentinel_remap_is_deterministic() {
        assert_eq!(remap_sentinel(HASH_UNKNOWN), HASH_ZERO_REMAP);
        assert_eq!(remap_sentinel(HASH_ZERO_REMAP), HASH_ZERO_REMAP);
        let real = [1u8; 16];
        assert_eq!(remap_sentinel(real), real);
        assert_ne!(HASH_ZERO_REMAP, HASH_UNKNOWN);
    }

    fn geometry() -> BlocksumParams {
        // Data(0): 251 granules -> 1 page.
        // Data(1): 252 granules -> 2 pages (251 + 1).
        // Parity(0): 500 granules -> 2 pages (251 + 249).
        BlocksumParams::new(
            UUID,
            0xABCD,
            65536,
            vec![
                (DiskRef::Parity(0), 500),
                (DiskRef::Data(1), 252),
                (DiskRef::Data(0), 251),
            ],
        )
    }

    #[test]
    fn params_sorts_disks_data_then_parity() {
        let p = geometry();
        assert_eq!(
            p.disks(),
            &[
                (DiskRef::Data(0), 251),
                (DiskRef::Data(1), 252),
                (DiskRef::Parity(0), 500),
            ]
        );
        assert_eq!(p.granule_count(DiskRef::Data(1)), Some(252));
        assert_eq!(p.granule_count(DiskRef::Parity(1)), None);
    }

    #[test]
    fn table_layout_offsets() {
        let p = geometry();
        let l = TableLayout::build(&p).unwrap();
        // Contiguous from page 2, in canonical order.
        assert_eq!(l.table_for(DiskRef::Data(0)).unwrap().start_page, 2);
        assert_eq!(l.table_for(DiskRef::Data(0)).unwrap().page_count, 1);
        assert_eq!(l.table_for(DiskRef::Data(1)).unwrap().start_page, 3);
        assert_eq!(l.table_for(DiskRef::Data(1)).unwrap().page_count, 2);
        assert_eq!(l.table_for(DiskRef::Parity(0)).unwrap().start_page, 5);
        assert_eq!(l.table_for(DiskRef::Parity(0)).unwrap().page_count, 2);
        assert_eq!(l.total_pages, 7);
        assert_eq!(p.device_len_required(), 7 * PAGE_SIZE as u64);
    }

    #[test]
    fn locate_across_pages_and_partial_last_page() {
        let l = TableLayout::build(&geometry()).unwrap();

        // Data(1): first page full (251 entries), second page partial (1).
        let g0 = l.locate(DiskRef::Data(1), 0).unwrap();
        assert_eq!(
            (g0.page_no, g0.local_idx, g0.entry_count),
            (3, 0, ENTRIES_PER_PAGE)
        );
        let g250 = l.locate(DiskRef::Data(1), 250).unwrap();
        assert_eq!(
            (g250.page_no, g250.local_idx, g250.entry_count),
            (3, 250, ENTRIES_PER_PAGE)
        );
        let g251 = l.locate(DiskRef::Data(1), 251).unwrap();
        assert_eq!((g251.page_no, g251.local_idx, g251.entry_count), (4, 0, 1));

        // Parity(0): 500 granules -> page 5 (251) + page 6 (249 partial).
        let last = l.locate(DiskRef::Parity(0), 499).unwrap();
        assert_eq!(
            (last.page_no, last.local_idx, last.entry_count),
            (6, 248, 249)
        );

        // Out of range and unknown disk.
        assert_eq!(
            l.locate(DiskRef::Data(1), 252),
            Err(BlocksumError::GranuleOutOfRange {
                disk: DiskRef::Data(1),
                granule: 252
            })
        );
        assert_eq!(
            l.locate(DiskRef::Data(9), 0),
            Err(BlocksumError::UnknownDisk(DiskRef::Data(9)))
        );
    }

    #[test]
    fn superblock_roundtrip() {
        let p = geometry();
        let l = TableLayout::build(&p).unwrap();
        let payload = encode_superblock(&p, &l).unwrap();
        let (p2, l2) = decode_superblock(&UUID, &payload).unwrap();
        assert_eq!(p, p2);
        assert_eq!(l.total_pages, l2.total_pages);
        assert_eq!(l.tables.len(), l2.tables.len());
    }

    #[test]
    fn superblock_rejects_wrong_uuid_and_short_payload() {
        let p = geometry();
        let l = TableLayout::build(&p).unwrap();
        let payload = encode_superblock(&p, &l).unwrap();
        let mut other = UUID;
        other[0] ^= 1;
        assert_eq!(
            decode_superblock(&other, &payload),
            Err(BlocksumError::CorruptSuperblock)
        );
        assert_eq!(
            decode_superblock(&UUID, &payload[..10]),
            Err(BlocksumError::CorruptSuperblock)
        );
    }

    #[test]
    fn empty_params_rejected() {
        let p = BlocksumParams::new(UUID, 0, 4096, vec![]);
        assert_eq!(
            TableLayout::build(&p).unwrap_err(),
            BlocksumError::InvalidParams
        );
    }

    #[test]
    fn duplicate_disk_rejected() {
        let p = BlocksumParams::new(
            UUID,
            0,
            4096,
            vec![(DiskRef::Data(0), 1), (DiskRef::Data(0), 2)],
        );
        assert_eq!(
            TableLayout::build(&p).unwrap_err(),
            BlocksumError::InvalidParams
        );
    }
}
