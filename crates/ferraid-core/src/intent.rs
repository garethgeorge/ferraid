//! The mdraid-style write-intent log: a durable dirty-region bitmap over the
//! array's positional offset space.
//!
//! The array core marks a region dirty — *durably* — before any data or
//! parity write into that region is allowed to land. Crash recovery then
//! recomputes parity for exactly the dirty regions. Marking a clean region
//! costs one page write + one flush; re-marking an already-durable-dirty
//! region costs zero IO (the steady state). Clearing is lazy and batched by
//! the caller once a region's data and parity are durable.
//!
//! # On-device layout
//!
//! ```text
//! page 0   header slot A   \  A/B pair: a torn header write leaves the other
//! page 1   header slot B   /  slot intact; open picks the newest valid slot.
//! page 2   bitmap pair 0 slot A  ┐  pair k occupies pages 2+2k and 3+2k and
//! page 3   bitmap pair 0 slot B  │  covers 4040 * 8 = 32320 regions.
//! page 4   bitmap pair 1 slot A  │  Each persist writes the *other* slot with
//! page 5   bitmap pair 1 slot B  ┘  a bumped epoch; open picks the newest
//!  ...                             valid slot of each pair.
//! ```
//!
//! Each page is a [`SealedPage`] (`[body (4080 B) | XXH3-128 (16 B)]`) managed
//! via `AbPair`. Header pages ([`IntentHeaderPage`], [`PageRole::IntentHeader`])
//! carry the array GUID, region count, region size, parity epoch, and
//! clean-shutdown flag. Bitmap pages ([`IntentBitmapPage`],
//! [`PageRole::IntentBitmap`]) carry 4040 bytes (`32,320` bits) of bitmap;
//! region `r` lives in pair `r / REGIONS_PER_PAGE`, at bit `r % 8` of byte
//! `r / 8` of a single flat bitmap. If *both* slots of a bitmap pair fail
//! validation, that page's regions are treated as **all dirty** (the
//! conservative direction) and a counter is surfaced.
//!
//! # The mark-durability contract (a race the API must prevent)
//!
//! [`IntentLog::mark_dirty`] must not let *any* caller proceed until its
//! regions are durable on the device. The dangerous interleaving: task A marks
//! region `r` (sets a RAM bit, starts the page write, yields at an await); task
//! B calls `mark_dirty(r)`, naively sees the RAM bit and returns; B's data
//! write then lands while the intent page write is still in flight — crash
//! there is a write hole.
//!
//! We defeat this with one invariant: **a region's RAM bit is set only after
//! the flush that made it durable completes.** A set bit therefore *always*
//! means durable-dirty. The three-state machine falls out of this plus a
//! single global persist slot:
//!
//! - `Clean`          — bit unset, and no persist batch is in flight.
//! - `MarkingInFlight`— bit unset while a persist batch (this region's or any
//!   other's) holds the [`crate::sync::AsyncMutex`]. A caller here
//!   *waits* on that mutex; it can never observe a premature bit.
//! - `DirtyDurable`   — bit set (post-flush). Re-marking skips, zero IO.
//!
//! Serializing every persist through one slot also prevents a subtler bug: two
//! concurrent read-modify-write updates to the *same* 4 KiB bitmap page would
//! otherwise clobber each other's bits. One batch persists at a time, writing
//! every affected page once + one `dev.flush()`, then transitions its regions
//! to `DirtyDurable` and wakes waiters. On persist failure it reverts (nothing
//! committed) and wakes waiters so they retry or fail.
//!
//! # Torn-write asymmetry (why A/B fallback is always the safe direction)
//!
//! Every slot is written to the *non-live* half of its `AbPair`, so a torn
//! write falls back to the previous durable state. Both loss directions are
//! safe here:
//!
//! - A **lost mark** reads back clean — but we flush *before* returning, so the
//!   caller never proceeded and nothing was written into the region. Recovery
//!   is not even needed. Safe.
//! - A **lost clear** reads back still-dirty — recovery recomputes that region
//!   unnecessarily. Wasteful but never wrong. Safe.
//!
//! # Per-disk scope (not a mirror)
//!
//! In production one log lives on each parity member's intent device/file, and
//! describes ONLY that disk's own consistency: region `r` clean in disk `j`'s
//! log means "parity disk `j` is consistent with the data disks over region
//! `r`". The array core marks a region on **every writable parity member's
//! log** before writing (each `mark_dirty` returns only when durable on its
//! own device), and recovery recomputes each disk's own dirty regions. There
//! is deliberately **no cross-disk reconciliation**: a parity disk that missed
//! writes is Failed and rebuilt in full, so its stale bitmap never speaks for
//! anyone else, and a disk whose log is unreadable is simply treated as
//! all-dirty *for that disk*. With zero writable parity members the array has
//! no parity to keep consistent and marks are vacuously unnecessary (the core
//! skips them).
//!
//! # Concurrency
//!
//! Every method takes `&self`; all mutable state lives behind one `RefCell`.
//! The single hard rule (single-threaded cooperative model): **never hold a
//! `RefCell` borrow across an `await`**. Each method copies what it needs out
//! of the cell, drops the borrow, awaits device IO, then re-borrows.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::ops::Range;

use zerocopy::little_endian::{U16, U32, U64};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use crate::bitset::{Bitset, bit_index};
use crate::blockdev::{AlignedBuf, BlockDev, BufPool, DevError};
use crate::format::ab_pair::AbPair;
use crate::format::sealed::{
    EpochSealedRecord, FORMAT_MAGIC, FORMAT_VERSION, PAGE_SIZE, PageRole, SEALED_BODY_LEN,
    SealedPage, SealedRecord, check_common_header, is_all_zero,
};
use crate::sync::AsyncMutex;

/// Bitmap bytes covered by one [`IntentBitmapPage`].
const PAIR_BYTES: u64 = 4040;

/// Regions covered by one bitmap page (`PAIR_BYTES * 8 = 32_320`).
pub const REGIONS_PER_PAGE: u64 = PAIR_BYTES * 8;

/// On-disk v2 write-intent header page body (`4080` bytes before `XXH3-128`).
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct IntentHeaderPage {
    pub magic: [u8; 8],
    pub format_version: U32,
    pub role: u8,
    pub clean_shutdown: u8,
    pub reserved: U16,
    pub array_guid: [u8; 16],
    pub epoch: U64,
    pub region_count: U64,
    pub region_size: U64,
    pub parity_epoch: U64,
    pub parity_part_uuid: [u8; 16],
    pub reserved_tail: [u8; 4000],
}

const _: () = assert!(size_of::<IntentHeaderPage>() == SEALED_BODY_LEN);
const _: () = assert!(align_of::<IntentHeaderPage>() == 1);
const _: () = assert!(core::mem::offset_of!(IntentHeaderPage, parity_part_uuid) == 64);
const _: () = assert!(core::mem::offset_of!(IntentHeaderPage, reserved_tail) == 80);

impl IntentHeaderPage {
    /// Construct a valid v2 header body for `params`, `epoch`, and `clean_shutdown`.
    pub fn new(params: &IntentParams, epoch: u64, clean_shutdown: bool) -> Self {
        Self {
            magic: FORMAT_MAGIC,
            format_version: U32::new(FORMAT_VERSION),
            role: PageRole::IntentHeader as u8,
            clean_shutdown: u8::from(clean_shutdown),
            reserved: U16::ZERO,
            array_guid: params.array_uuid,
            epoch: U64::new(epoch),
            region_count: U64::new(params.region_count),
            region_size: U64::new(params.region_size),
            parity_epoch: U64::new(params.parity_epoch),
            parity_part_uuid: params.parity_part_uuid,
            reserved_tail: [0u8; 4000],
        }
    }
}

/// On-disk v2 write-intent bitmap page body (`4080` bytes before `XXH3-128`).
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct IntentBitmapPage {
    pub magic: [u8; 8],
    pub format_version: U32,
    pub role: u8,
    pub reserved: [u8; 3],
    pub array_guid: [u8; 16],
    pub epoch: U64,
    pub bits: [u8; 4040],
}

const _: () = assert!(size_of::<IntentBitmapPage>() == SEALED_BODY_LEN);
const _: () = assert!(align_of::<IntentBitmapPage>() == 1);

impl IntentBitmapPage {
    /// Construct a valid v2 bitmap body copying `src_bits` (zero-padded to 4040 bytes).
    pub fn new(array_guid: [u8; 16], epoch: u64, src_bits: &[u8]) -> Self {
        let mut bits = [0u8; 4040];
        let n = src_bits.len().min(bits.len());
        bits[..n].copy_from_slice(&src_bits[..n]);
        Self {
            magic: FORMAT_MAGIC,
            format_version: U32::new(FORMAT_VERSION),
            role: PageRole::IntentBitmap as u8,
            reserved: [0u8; 3],
            array_guid,
            epoch: U64::new(epoch),
            bits,
        }
    }
}

/// Number of bitmap page pairs needed to cover `region_count` regions.
const fn num_pairs(region_count: u64) -> u64 {
    region_count.div_ceil(REGIONS_PER_PAGE)
}

/// Length of the flat RAM bitmap, in bytes.
const fn bits_len(region_count: u64) -> usize {
    region_count.div_ceil(8) as usize
}

/// Checked minimum device length to hold header + all bitmap pairs. Returns
/// `None` if `region_count` would overflow `u64` byte arithmetic.
const fn checked_device_len_required(region_count: u64) -> Option<u64> {
    let pairs = num_pairs(region_count);
    let Some(two_pairs) = pairs.checked_mul(2) else {
        return None;
    };
    let Some(pages) = two_pairs.checked_add(2) else {
        return None;
    };
    pages.checked_mul(PAGE_SIZE as u64)
}

/// Minimum device length to hold header + all bitmap pairs (saturates to
/// `u64::MAX` on overflow so bounds comparisons safely fail `DeviceTooSmall`).
pub const fn device_len_required(region_count: u64) -> u64 {
    match checked_device_len_required(region_count) {
        Some(n) => n,
        None => u64::MAX,
    }
}

/// Device page number of bitmap `pair`, slot `slot` (0 = A, 1 = B).
const fn bitmap_page_no(pair: u64, slot: u8) -> u64 {
    2 + 2 * pair + slot as u64
}

/// Byte range of the flat bitmap covered by bitmap `pair` (the last pair may
/// be short).
fn pair_byte_range(pair: u64, region_count: u64) -> (usize, usize) {
    let start = (pair * PAIR_BYTES) as usize;
    let end = ((pair + 1) * PAIR_BYTES).min(bits_len(region_count) as u64) as usize;
    (start, end)
}

/// Validated domain representation of an [`IntentHeaderPage`], produced ONLY
/// after verifying magic, version, role, zeroed reserved fields, non-zero
/// `array_guid`/`parity_part_uuid`, valid geometry, and backing `dev_len`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedIntentHeader {
    pub params: IntentParams,
    pub epoch: u64,
    pub clean_shutdown: bool,
}

impl SealedRecord for ParsedIntentHeader {
    type Wire = IntentHeaderPage;
    /// Backing device length in bytes (`dev.len_bytes()`), checked against
    /// `checked_device_len_required(region_count)` BEFORE A/B epoch selection.
    type Context = u64;
    const ROLE: PageRole = PageRole::IntentHeader;

    fn parse_wire(h: &IntentHeaderPage, dev_len: u64) -> Option<Self> {
        if !check_common_header(h.magic, h.format_version.get(), h.role, Self::ROLE)
            || h.clean_shutdown > 1
            || !is_all_zero(h.reserved.as_bytes())
            || !is_all_zero(&h.reserved_tail)
            || is_all_zero(&h.array_guid)
            || is_all_zero(&h.parity_part_uuid)
        {
            return None;
        }
        let epoch = h.epoch.get();
        if epoch == 0 {
            return None;
        }
        let params = IntentParams::new(
            h.array_guid,
            h.parity_part_uuid,
            h.region_size.get(),
            h.region_count.get(),
        )
        .with_epoch(h.parity_epoch.get());
        let req_len = params.validate_geometry().ok()?;
        if dev_len < req_len {
            return None;
        }
        Some(Self {
            params,
            epoch,
            clean_shutdown: h.clean_shutdown != 0,
        })
    }
}

impl EpochSealedRecord for ParsedIntentHeader {
    fn epoch(&self) -> u64 {
        self.epoch
    }
}

/// Validated domain representation of an [`IntentBitmapPage`], produced ONLY
/// after verifying magic, version, role, zeroed `reserved`, non-zero matching
/// `array_guid`, and positive `epoch`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedIntentBitmap {
    pub epoch: u64,
    pub bits: [u8; 4040],
}

impl SealedRecord for ParsedIntentBitmap {
    type Wire = IntentBitmapPage;
    /// Expected `array_guid` from the validated header slot.
    type Context = [u8; 16];
    const ROLE: PageRole = PageRole::IntentBitmap;

    fn parse_wire(b: &IntentBitmapPage, expected_array_guid: [u8; 16]) -> Option<Self> {
        if !check_common_header(b.magic, b.format_version.get(), b.role, Self::ROLE)
            || !is_all_zero(&b.reserved)
            || is_all_zero(&b.array_guid)
            || b.array_guid != expected_array_guid
        {
            return None;
        }
        let epoch = b.epoch.get();
        if epoch == 0 {
            return None;
        }
        Some(Self {
            epoch,
            bits: b.bits,
        })
    }
}

impl EpochSealedRecord for ParsedIntentBitmap {
    fn epoch(&self) -> u64 {
        self.epoch
    }
}

/// Geometry and member identity the intent log persists in its header. Fields
/// are private; build via [`IntentParams::new`] (no ordering — construction
/// sorts nothing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntentParams {
    array_uuid: [u8; 16],
    parity_part_uuid: [u8; 16],
    region_size: u64,
    region_count: u64,
    parity_epoch: u64,
}

impl IntentParams {
    /// Build params bound to `array_uuid` and a specific parity member's
    /// non-zero `parity_part_uuid`. `region_size` is the dirty-region unit
    /// (metadata for the array core; the log only records it). `region_count`
    /// regions are tracked, one bit each. `parity_epoch` defaults to `0`
    /// (chain [`Self::with_epoch`] to bind a specific parity epoch).
    pub fn new(
        array_uuid: [u8; 16],
        parity_part_uuid: [u8; 16],
        region_size: u64,
        region_count: u64,
    ) -> Self {
        Self {
            array_uuid,
            parity_part_uuid,
            region_size,
            region_count,
            parity_epoch: 0,
        }
    }

    /// Bind this intent log to `epoch` (persisted in the v2 header).
    pub fn with_epoch(mut self, epoch: u64) -> Self {
        self.parity_epoch = epoch;
        self
    }

    /// The array UUID.
    pub fn array_uuid(&self) -> &[u8; 16] {
        &self.array_uuid
    }

    /// The owning parity member's partition UUID bound into the header.
    pub fn parity_part_uuid(&self) -> &[u8; 16] {
        &self.parity_part_uuid
    }

    /// The dirty-region unit in bytes.
    pub fn region_size(&self) -> u64 {
        self.region_size
    }

    /// The number of regions tracked.
    pub fn region_count(&self) -> u64 {
        self.region_count
    }

    /// The parity member epoch bound into the header.
    pub fn parity_epoch(&self) -> u64 {
        self.parity_epoch
    }

    /// Minimum device length in bytes required to hold this log.
    pub fn device_len_required(&self) -> u64 {
        device_len_required(self.region_count)
    }

    /// Validate all parameter invariants (non-zero UUIDs, valid power-of-two
    /// `region_size`, non-overflowing extent, representable RAM bitmap/pair
    /// counts) and return the minimum required device length in bytes.
    fn validate_geometry(&self) -> Result<u64, IntentError> {
        if is_all_zero(&self.array_uuid)
            || is_all_zero(&self.parity_part_uuid)
            || self.region_count == 0
            || self.region_size == 0
            || !self.region_size.is_power_of_two()
            || self.region_count.checked_mul(self.region_size).is_none()
        {
            return Err(IntentError::InvalidParams);
        }
        usize::try_from(self.region_count.div_ceil(8)).map_err(|_| IntentError::InvalidParams)?;
        usize::try_from(num_pairs(self.region_count)).map_err(|_| IntentError::InvalidParams)?;
        checked_device_len_required(self.region_count).ok_or(IntentError::InvalidParams)
    }

    /// Whether these persisted intent-log parameters match `expected`:
    /// compares `array_uuid`, `parity_part_uuid`, `region_size`,
    /// `region_count`, and (unless the `canary-stale-parity-epoch`
    /// falsifiability bug is compiled in) `parity_epoch`.
    pub fn matches_expected(&self, expected: &IntentParams) -> bool {
        if self.array_uuid != expected.array_uuid
            || self.parity_part_uuid != expected.parity_part_uuid
            || self.region_size != expected.region_size
            || self.region_count != expected.region_count
        {
            return false;
        }
        #[cfg(not(feature = "canary-stale-parity-epoch"))]
        if self.parity_epoch != expected.parity_epoch {
            return false;
        }
        true
    }
}

/// Errors from the intent log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntentError {
    /// A device IO error (these propagate; a torn/invalid *page* does not).
    Dev(DevError),
    /// Neither header slot validated on `open`.
    NoValidHeader,
    /// A header validated but its payload is malformed or inconsistent.
    CorruptHeader,
    /// The device is too small for the log's geometry.
    DeviceTooSmall,
    /// Invalid params (zero region count/size, non-power-of-two region size, or unusable IO alignment).
    InvalidParams,
    /// A region index is beyond `region_count`.
    RegionOutOfRange { region: u64 },
    /// `set_clean_shutdown` was called while regions are still dirty.
    DirtyRegionsPresent,
}

impl std::fmt::Display for IntentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IntentError::Dev(e) => write!(f, "device error: {e}"),
            IntentError::NoValidHeader => f.write_str("no valid intent-log header slot"),
            IntentError::CorruptHeader => f.write_str("intent-log header payload is corrupt"),
            IntentError::DeviceTooSmall => f.write_str("device too small for intent-log geometry"),
            IntentError::InvalidParams => f.write_str("invalid intent-log params"),
            IntentError::RegionOutOfRange { region } => {
                write!(f, "region {region} out of range")
            }
            IntentError::DirtyRegionsPresent => {
                f.write_str("cannot record clean shutdown while regions are dirty")
            }
        }
    }
}

impl std::error::Error for IntentError {}

impl From<DevError> for IntentError {
    fn from(e: DevError) -> Self {
        IntentError::Dev(e)
    }
}

/// Snapshot of intent-log activity counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntentStats {
    /// Regions currently dirty (RAM state).
    pub dirty_count: u64,
    /// Bitmap page pairs found with *both* slots invalid on load (treated as
    /// all-dirty), over this log's life.
    pub invalid_page_pairs_seen: u64,
    /// `mark_dirty` calls that persisted a batch (one page-write burst + flush).
    pub marks_persisted: u64,
    /// `mark_dirty` calls that returned with zero IO of their own (all regions
    /// already durable, or another batch persisted them while this call waited).
    pub marks_elided: u64,
}

/// Whether a batch of bits is being set (mark) or cleared (clear).
#[derive(Clone, Copy)]
enum BitOp {
    Set,
    Clear,
}

/// RAII guard returning checked-out `AlignedBuf`s to `BufPool` on completion,
/// early error, or future drop.
struct PersistJobGuard<'a> {
    pool: &'a RefCell<BufPool>,
    jobs: Vec<(u64, AlignedBuf)>,
}

impl Drop for PersistJobGuard<'_> {
    fn drop(&mut self) {
        // Use `try_borrow_mut` so unwinding while `self.pool` is already
        // borrowed drops the buffers cleanly instead of double-panicking.
        if let Ok(mut pool) = self.pool.try_borrow_mut() {
            for (_, buf) in self.jobs.drain(..) {
                pool.put(buf);
            }
        }
    }
}

/// All interior-mutable log state, behind one `RefCell`. Serialization of
/// persist batches is provided by [`IntentLog::persist_lock`], not by this
/// struct.
struct State {
    /// Dirty bitmap: bit set == region is `DirtyDurable`. `Bitset` maintains
    /// its own popcount, so `bits.count_ones()` is the live dirty count.
    bits: Bitset,
    /// The clean-shutdown flag as last made durable (cleared by the first mark).
    clean_shutdown: bool,
    /// A/B pair tracking the header slots `(page 0, page 1)`.
    header_pair: AbPair,
    /// A/B pair tracking each bitmap pair `(page 2+2k, page 3+2k)`.
    bitmap_pairs: Vec<AbPair>,
    invalid_page_pairs_seen: u64,
    marks_persisted: u64,
    marks_elided: u64,
}

type PlannedJobs = (
    Vec<(u64, AlignedBuf)>,
    Vec<(usize, u8, u64)>,
    Option<(u8, u64)>,
);

impl State {
    /// Build the sealed page buffers for a bit-flip batch without mutating
    /// `self` (bits, `header_pair`, or `bitmap_pairs`). Returns `(jobs,
    /// pair_updates, header_update)` to commit strictly after `dev.flush()`.
    fn build_bit_jobs(
        &self,
        params: &IntentParams,
        regions: &[u64],
        op: BitOp,
        header_clear: bool,
        bufs: &mut BufPool,
    ) -> Result<PlannedJobs, IntentError> {
        let header_plan = if header_clear {
            Some(
                self.header_pair
                    .next_write_slot()
                    .ok_or(IntentError::CorruptHeader)?,
            )
        } else {
            None
        };

        let rc = params.region_count;
        let pairs: BTreeSet<u64> = regions.iter().map(|&r| r / REGIONS_PER_PAGE).collect();
        let mut pair_plans = Vec::with_capacity(pairs.len());
        for &k in &pairs {
            let k_usize = k as usize;
            let plan = self.bitmap_pairs[k_usize]
                .next_write_slot()
                .ok_or(IntentError::CorruptHeader)?;
            pair_plans.push((k, k_usize, plan));
        }

        let mut jobs = Vec::with_capacity(pair_plans.len() + usize::from(header_clear));
        let mut pair_updates = Vec::with_capacity(pair_plans.len());

        for (k, k_usize, (slot, page_no, epoch)) in pair_plans {
            let (start, end) = pair_byte_range(k, rc);
            let mut page =
                IntentBitmapPage::new(params.array_uuid, epoch, self.bits.byte_slice(start, end));
            for &r in regions {
                if r / REGIONS_PER_PAGE != k {
                    continue;
                }
                let (byte, mask) = bit_index(r);
                let local_byte = byte - start;
                match op {
                    BitOp::Set => page.bits[local_byte] |= mask,
                    BitOp::Clear => page.bits[local_byte] &= !mask,
                }
            }
            let mut buf = bufs.get();
            SealedPage::seal_into(&page, &mut buf);
            jobs.push((page_no, buf));
            pair_updates.push((k_usize, slot, epoch));
        }

        let header_update = if let Some((slot, page_no, epoch)) = header_plan {
            let page = IntentHeaderPage::new(params, epoch, false);
            let mut buf = bufs.get();
            SealedPage::seal_into(&page, &mut buf);
            jobs.push((page_no, buf));
            Some((slot, epoch))
        } else {
            None
        };

        Ok((jobs, pair_updates, header_update))
    }
}

/// One device's decoded on-device image, as read by [`read_image`].
struct IntentImage {
    params: IntentParams,
    clean_shutdown: bool,
    /// Flat bitmap (both-slots-invalid pairs already forced all-dirty, per
    /// the conservative rule).
    bits: Vec<u8>,
    header_pair: AbPair,
    bitmap_pairs: Vec<AbPair>,
    invalid_pairs: u64,
}

/// Read one device's full log image: newest valid header slot (validated in
/// full — including reserved bytes, non-zero UUIDs, geometry, and `dev_len` —
/// inside [`ParsedIntentHeader::parse_wire`] BEFORE A/B epoch selection), then
/// every bitmap pair (newest valid slot; both-invalid → all-dirty).
/// `Ok(None)` means "no valid header" (torn/blank/corrupt — the caller decides
/// whether to recreate all-dirty); `Err` is a real device error.
async fn read_image<D: BlockDev>(dev: &D) -> Result<Option<IntentImage>, IntentError> {
    let Some((header_pair, hdr)) =
        AbPair::open_parsed::<ParsedIntentHeader, D>(dev, 0, 1, dev.len_bytes()).await?
    else {
        return Ok(None);
    };

    let region_count = hdr.params.region_count();
    let array_uuid = *hdr.params.array_uuid();
    let np = num_pairs(region_count);
    let blen = bits_len(region_count);
    let np_usize = usize::try_from(np).map_err(|_| IntentError::CorruptHeader)?;
    let mut bits = vec![0u8; blen];
    let mut bitmap_pairs = Vec::with_capacity(np_usize);
    let mut invalid_pairs = 0u64;

    for k in 0..np {
        let page_a = bitmap_page_no(k, 0);
        let page_b = bitmap_page_no(k, 1);
        let (start, end) = pair_byte_range(k, region_count);
        match AbPair::open_parsed::<ParsedIntentBitmap, D>(dev, page_a, page_b, array_uuid).await? {
            Some((pair, page)) => {
                bitmap_pairs.push(pair);
                let n = end - start;
                bits[start..end].copy_from_slice(&page.bits[..n]);
            }
            None => {
                // Both slots invalid: conservatively all-dirty. Initialize live=1,
                // epoch=0 so the next write targets slot 0 at epoch 1.
                invalid_pairs += 1;
                bitmap_pairs.push(AbPair::new(page_a, page_b, 1, 0));
                bits[start..end].fill(0xFF);
            }
        }
    }

    Ok(Some(IntentImage {
        params: hdr.params,
        clean_shutdown: hdr.clean_shutdown,
        bits,
        header_pair,
        bitmap_pairs,
        invalid_pairs,
    }))
}

/// A write-intent log over one [`BlockDev`].
pub struct IntentLog<D: BlockDev> {
    dev: D,
    params: IntentParams,
    state: RefCell<State>,
    /// Serializes persist batches (bitmap/header page writes + one flush) so
    /// concurrent marks of the same page never clobber each other, and no
    /// caller sees a dirty bit before the flush that made it durable completes.
    persist_lock: AsyncMutex,
    /// Page-sized scratch buffers, reused across sequential IO.
    bufs: RefCell<BufPool>,
}

impl<D: BlockDev> IntentLog<D> {
    /// Format a fresh log: an all-clean bitmap with `clean_shutdown = true`,
    /// both A/B slots written for every page, then flushed once.
    pub async fn create(dev: D, params: IntentParams) -> Result<Self, IntentError> {
        Self::create_with_dirty_regions(dev, params, std::iter::empty()).await
    }

    /// Format a fresh log initialized with `dirty_regions` already set and
    /// `clean_shutdown = dirty.is_empty()` across both A/B slots in a single
    /// flush. Used when growing or recreating a parity intent log so there is
    /// never a durable all-clean window before dirty bits are persisted.
    pub async fn create_with_dirty_regions(
        dev: D,
        params: IntentParams,
        dirty_regions: impl IntoIterator<Item = u64>,
    ) -> Result<Self, IntentError> {
        check_alignment(&dev)?;
        let req_len = params.validate_geometry()?;
        if dev.len_bytes() < req_len {
            return Err(IntentError::DeviceTooSmall);
        }

        let mut bits = Bitset::new(params.region_count);
        for r in dirty_regions {
            if r >= params.region_count {
                return Err(IntentError::RegionOutOfRange { region: r });
            }
            bits.set(r);
        }
        let clean_shutdown = bits.is_empty();
        let header_pair = AbPair::init_both_unflushed(&dev, 0, 1, |epoch| {
            IntentHeaderPage::new(&params, epoch, clean_shutdown)
        })
        .await?;

        let np = num_pairs(params.region_count);
        let np_usize = usize::try_from(np).map_err(|_| IntentError::InvalidParams)?;
        let mut bitmap_pairs = Vec::with_capacity(np_usize);
        for k in 0..np {
            let (start, end) = pair_byte_range(k, params.region_count);
            let slice = bits.byte_slice(start, end);
            let pair = AbPair::init_both_unflushed(
                &dev,
                bitmap_page_no(k, 0),
                bitmap_page_no(k, 1),
                |epoch| IntentBitmapPage::new(params.array_uuid, epoch, slice),
            )
            .await?;
            bitmap_pairs.push(pair);
        }
        dev.flush().await?;

        let state = State {
            bits,
            clean_shutdown,
            header_pair,
            bitmap_pairs,
            invalid_page_pairs_seen: 0,
            marks_persisted: 0,
            marks_elided: 0,
        };
        Ok(Self {
            dev,
            params,
            state: RefCell::new(state),
            persist_lock: AsyncMutex::new(),
            bufs: RefCell::new(BufPool::new(PAGE_SIZE, 0)),
        })
    }

    /// Open an existing log: pick the newest valid header slot for geometry,
    /// then load every bitmap pair (newest valid slot; both-invalid → the
    /// page's regions are treated as all dirty and counted). A device with no
    /// valid header at all is [`IntentError::NoValidHeader`] — the caller
    /// (assembly) recreates the log all-dirty and recovers this disk in full.
    pub async fn open(dev: D) -> Result<Self, IntentError> {
        check_alignment(&dev)?;
        let img = read_image(&dev).await?.ok_or(IntentError::NoValidHeader)?;
        let region_count = img.params.region_count();

        let state = State {
            bits: Bitset::from_bytes(region_count, &img.bits),
            clean_shutdown: img.clean_shutdown,
            header_pair: img.header_pair,
            bitmap_pairs: img.bitmap_pairs,
            invalid_page_pairs_seen: img.invalid_pairs,
            marks_persisted: 0,
            marks_elided: 0,
        };
        Ok(Self {
            dev,
            params: img.params,
            state: RefCell::new(state),
            persist_lock: AsyncMutex::new(),
            bufs: RefCell::new(BufPool::new(PAGE_SIZE, 0)),
        })
    }

    /// Wrap or transform the underlying block device while preserving all
    /// in-memory bitmap/epoch state. Used by [`crate::disk::ParityDiskManager`]
    /// to attach [`crate::disk::IntentMeteredDev`] without re-opening the log.
    pub(crate) fn map_dev<M2: BlockDev>(self, f: impl FnOnce(D) -> M2) -> IntentLog<M2> {
        IntentLog {
            dev: f(self.dev),
            params: self.params,
            state: self.state,
            persist_lock: self.persist_lock,
            bufs: self.bufs,
        }
    }

    /// The persisted geometry.
    pub fn params(&self) -> &IntentParams {
        &self.params
    }

    /// True if the log recorded a clean shutdown (as of open; cleared durably by
    /// the first mark).
    pub fn was_clean_shutdown(&self) -> bool {
        self.state.borrow().clean_shutdown
    }

    /// Whether `region` is dirty in RAM (a set bit always means durable-dirty).
    pub fn is_dirty(&self, region: u64) -> bool {
        self.state.borrow().bits.get(region)
    }

    /// True iff at least one region is currently dirty in RAM (O(1), zero allocation).
    pub(crate) fn has_dirty_regions(&self) -> bool {
        !self.state.borrow().bits.is_empty()
    }

    /// All dirty regions, ascending — the recovery work list.
    pub fn dirty_regions(&self) -> Vec<u64> {
        self.state.borrow().bits.ones().collect()
    }

    /// OR this log's dirty bitmap into `acc` (the recovery-union accumulator),
    /// without materializing a per-region list. `acc` must be at least as long
    /// as this log's region count for every dirty bit to land.
    pub(crate) fn union_dirty_into(&self, acc: &mut Bitset) {
        acc.union_with(&self.state.borrow().bits);
    }

    /// Activity counters.
    pub fn stats(&self) -> IntentStats {
        let st = self.state.borrow();
        IntentStats {
            dirty_count: st.bits.count_ones(),
            invalid_page_pairs_seen: st.invalid_page_pairs_seen,
            marks_persisted: st.marks_persisted,
            marks_elided: st.marks_elided,
        }
    }

    /// Durably mark `[regions.start, regions.end)` dirty. Returns only when
    /// every region is `DirtyDurable` (see the module docs). Zero IO if all are
    /// already durable-dirty. The first mark after a clean period also durably
    /// clears the clean-shutdown flag in the same flush.
    pub async fn mark_dirty(&self, regions: Range<u64>) -> Result<(), IntentError> {
        if regions.start >= regions.end {
            return Ok(());
        }
        if regions.end > self.params.region_count {
            return Err(IntentError::RegionOutOfRange {
                region: regions.end - 1,
            });
        }

        // Fast path: every requested region already durable-dirty -> zero IO,
        // no serialization. Safe because a set bit is always post-flush. This
        // MUST stay outside `persist_lock` — it is the reason the mutex is
        // payload-free (see async_mutex.rs).
        {
            let mut st = self.state.borrow_mut();
            if regions.clone().all(|r| st.bits.get(r)) {
                st.marks_elided += 1;
                return Ok(());
            }
        }

        // Under the lock, re-decide (some regions may have gone durable while we
        // waited on another batch) and persist. On a write error nothing is
        // committed, so the regions revert to Clean and a retry re-persists.
        self.persist_bit_op(regions, BitOp::Set).await?;
        Ok(())
    }

    /// Durably clear the given regions. The caller guarantees quiescence (no
    /// writes in flight into these regions). A lost clear is safe: on a write
    /// error the bits stay set, so the region reads back dirty and recovery
    /// recomputes it.
    pub async fn clear_dirty(&self, regions: &[u64]) -> Result<(), IntentError> {
        if regions.is_empty() {
            return Ok(());
        }
        for &r in regions {
            if r >= self.params.region_count {
                return Err(IntentError::RegionOutOfRange { region: r });
            }
        }
        self.persist_bit_op(regions.iter().copied(), BitOp::Clear)
            .await?;
        Ok(())
    }

    /// Shared body of [`mark_dirty`](Self::mark_dirty) and
    /// [`clear_dirty`](Self::clear_dirty): under `persist_lock`, filter
    /// `regions` to those a `BitOp::Set`/`BitOp::Clear` would actually flip,
    /// write the affected bitmap page(s) (plus a clean-flag-clearing header page
    /// on the first mark after a clean period) + one flush, then commit the bit
    /// changes to RAM. `Set` also maintains the `marks_persisted`/`marks_elided`
    /// counters; `Clear` touches neither.
    async fn persist_bit_op(
        &self,
        regions: impl Iterator<Item = u64>,
        op: BitOp,
    ) -> Result<bool, IntentError> {
        // For `Set` the post-op bit is 1, so a region flips iff currently clear;
        // for `Clear` it is 0, so a region flips iff currently set.
        let target = matches!(op, BitOp::Set);
        self.persist(
            move |st, bufs| {
                let changed: Vec<u64> = regions.filter(|&r| st.bits.get(r) != target).collect();
                if changed.is_empty() {
                    if target {
                        st.marks_elided += 1;
                    }
                    return Ok(None);
                }
                // Clear the durable clean-shutdown flag in the same flush on the
                // first mark of a clean period.
                let header_clear = target && st.clean_shutdown;
                let (jobs, pair_updates, header_update) =
                    st.build_bit_jobs(&self.params, &changed, op, header_clear, bufs)?;
                Ok(Some((jobs, (changed, pair_updates, header_update))))
            },
            move |st, (changed, pair_updates, header_update)| {
                for &r in &changed {
                    match op {
                        BitOp::Set => st.bits.set(r),
                        BitOp::Clear => st.bits.clear(r),
                    };
                }
                for &(k, slot, epoch) in &pair_updates {
                    st.bitmap_pairs[k].commit_flip(slot, epoch);
                }
                if let Some((slot, epoch)) = header_update {
                    st.header_pair.commit_flip(slot, epoch);
                    st.clean_shutdown = false;
                }
                if target {
                    st.marks_persisted += 1;
                }
            },
        )
        .await
    }

    /// Record a clean shutdown: requires zero dirty regions; durably sets the
    /// flag in a new header slot.
    pub async fn set_clean_shutdown(&self) -> Result<(), IntentError> {
        self.persist(
            |st, bufs| {
                if !st.bits.is_empty() {
                    return Err(IntentError::DirtyRegionsPresent);
                }
                let (slot, page_no, epoch) = st
                    .header_pair
                    .next_write_slot()
                    .ok_or(IntentError::CorruptHeader)?;
                let page = IntentHeaderPage::new(&self.params, epoch, true);
                let mut buf = bufs.get();
                SealedPage::seal_into(&page, &mut buf);
                Ok(Some((vec![(page_no, buf)], (slot, epoch))))
            },
            |st, (slot, epoch)| {
                st.header_pair.commit_flip(slot, epoch);
                st.clean_shutdown = true;
            },
        )
        .await?;
        Ok(())
    }

    /// The persist envelope every durable mutation flows through, and the one
    /// place that encodes the load-bearing ordering invariant.
    ///
    /// Under `persist_lock` (which serializes batches so concurrent
    /// read-modify-writes of the same page cannot clobber each other, and no
    /// caller observes a dirty bit before the flush that made it durable
    /// completes), `build` inspects and prepares `State` and returns one of:
    /// `Err` (propagated), `Ok(None)` (elided — no IO, resolves to `Ok(false)`),
    /// or `Ok(Some((jobs, token)))` (the sealed page buffers to write plus a
    /// `commit` token). The pages are written and flushed, and **only if that
    /// whole burst succeeds** is `commit` run to advance RAM state (dirty bits,
    /// `AbPair` live-slot/epoch pointers, clean flag, counters). On any write
    /// error nothing is committed and the lock releases as the guard drops, so
    /// the caller's regions stay in their prior state and a retry re-persists.
    async fn persist<T>(
        &self,
        build: impl FnOnce(
            &mut State,
            &mut BufPool,
        ) -> Result<Option<(Vec<(u64, AlignedBuf)>, T)>, IntentError>,
        commit: impl FnOnce(&mut State, T),
    ) -> Result<bool, IntentError> {
        let _persist = self.persist_lock.lock().await;

        let (jobs, token) = {
            let mut st = self.state.borrow_mut();
            let mut bufs = self.bufs.borrow_mut();
            match build(&mut st, &mut bufs)? {
                Some(v) => v,
                None => return Ok(false),
            }
        };

        let jobs = PersistJobGuard {
            pool: &self.bufs,
            jobs,
        };
        for (page_no, buf) in &jobs.jobs {
            self.dev.write_at(*page_no * PAGE_SIZE as u64, buf).await?;
        }
        self.dev.flush().await?;
        drop(jobs);

        let mut st = self.state.borrow_mut();
        commit(&mut st, token);
        Ok(true)
    }
}

/// Reject devices whose IO alignment does not divide the page size.
fn check_alignment<D: BlockDev>(dev: &D) -> Result<(), IntentError> {
    let align = dev.io_align() as u64;
    if align == 0 || !(PAGE_SIZE as u64).is_multiple_of(align) {
        return Err(IntentError::InvalidParams);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blockdev::DevError;
    use crate::test_support::{MemDev, block_on};

    const UUID: [u8; 16] = [0x5a; 16];
    const PARITY_UUID: [u8; 16] = [0x7c; 16];

    #[test]
    fn geometry_constants() {
        assert_eq!(REGIONS_PER_PAGE, 32_320);
        assert_eq!(PAIR_BYTES, 4040);
        // One pair fits <= 32_320 regions: header (2) + one pair (2) = 4 pages.
        assert_eq!(device_len_required(1), 4 * PAGE_SIZE as u64);
        assert_eq!(device_len_required(32_320), 4 * PAGE_SIZE as u64);
        // 32_321 needs a second pair.
        assert_eq!(num_pairs(32_321), 2);
        assert_eq!(device_len_required(32_321), 6 * PAGE_SIZE as u64);
    }

    #[test]
    fn page_numbers() {
        assert_eq!(bitmap_page_no(0, 0), 2);
        assert_eq!(bitmap_page_no(0, 1), 3);
        assert_eq!(bitmap_page_no(1, 0), 4);
        assert_eq!(bitmap_page_no(3, 1), 2 + 6 + 1);
    }

    #[test]
    fn bit_index_math() {
        assert_eq!(bit_index(0), (0, 0b0000_0001));
        assert_eq!(bit_index(7), (0, 0b1000_0000));
        assert_eq!(bit_index(8), (1, 0b0000_0001));
        assert_eq!(bit_index(10), (1, 0b0000_0100));
        assert_eq!(bit_index(4095), (511, 0b1000_0000));
    }

    #[test]
    fn pair_byte_ranges_including_partial_last_page() {
        // 40000 regions -> 2 pairs; last pair is partial.
        let rc = 40000u64;
        assert_eq!(num_pairs(rc), 2);
        assert_eq!(bits_len(rc), 5000); // ceil(40000/8)
        assert_eq!(pair_byte_range(0, rc), (0, 4040));
        // Pair 1 covers regions 32320..40000 (7680 regions -> 960 bytes).
        assert_eq!(pair_byte_range(1, rc), (4040, 5000));

        // A single-pair, sub-byte geometry: 5 regions -> 1 byte of bitmap.
        assert_eq!(bits_len(5), 1);
        assert_eq!(pair_byte_range(0, 5), (0, 1));
    }

    #[test]
    fn header_and_bitmap_page_sealed_roundtrip_and_validation() {
        assert_eq!(size_of::<IntentHeaderPage>(), SEALED_BODY_LEN);
        assert_eq!(size_of::<IntentBitmapPage>(), SEALED_BODY_LEN);

        let params = IntentParams::new(UUID, PARITY_UUID, 64 * 1024 * 1024, 12345)
            .with_epoch(0x0123_4567_89AB_CDEF);
        let dev_len = params.device_len_required();
        let hdr = IntentHeaderPage::new(&params, 7, false);
        let bytes = SealedPage::seal_to_bytes(&hdr);
        let parsed = ParsedIntentHeader::decode_page(&bytes, dev_len).unwrap();
        assert_eq!(parsed.epoch(), 7);
        assert_eq!(parsed.params, params);
        assert!(!parsed.clean_shutdown);
        assert_eq!(parsed.params.array_uuid(), &UUID);
        assert_eq!(parsed.params.parity_part_uuid(), &PARITY_UUID);
        assert_eq!(parsed.params.region_count(), 12345);
        assert_eq!(parsed.params.region_size(), 64 * 1024 * 1024);
        assert_eq!(parsed.params.parity_epoch(), 0x0123_4567_89AB_CDEF);

        // Reject invalid header variants (even when validly sealed).
        let mut bad_magic = hdr;
        bad_magic.magic = *b"BADMAGIC";
        assert_eq!(ParsedIntentHeader::parse_wire(&bad_magic, dev_len), None);

        let mut bad_ver = hdr;
        bad_ver.format_version = U32::new(FORMAT_VERSION + 1);
        assert_eq!(ParsedIntentHeader::parse_wire(&bad_ver, dev_len), None);

        let mut bad_role = hdr;
        bad_role.role = PageRole::IntentBitmap as u8;
        assert_eq!(ParsedIntentHeader::parse_wire(&bad_role, dev_len), None);

        let mut bad_clean = hdr;
        bad_clean.clean_shutdown = 2;
        assert_eq!(ParsedIntentHeader::parse_wire(&bad_clean, dev_len), None);

        let mut zero_epoch = hdr;
        zero_epoch.epoch = U64::new(0);
        assert_eq!(ParsedIntentHeader::parse_wire(&zero_epoch, dev_len), None);

        let mut bad_reserved = hdr;
        bad_reserved.reserved = U16::new(1);
        assert_eq!(ParsedIntentHeader::parse_wire(&bad_reserved, dev_len), None);

        for idx in [0usize, 512, hdr.reserved_tail.len() - 1] {
            let mut bad_tail = hdr;
            bad_tail.reserved_tail[idx] = 0x80;
            assert_eq!(
                ParsedIntentHeader::parse_wire(&bad_tail, dev_len),
                None,
                "non-zero reserved_tail[{idx}] must be rejected"
            );
        }

        let mut zero_array = hdr;
        zero_array.array_guid = [0u8; 16];
        assert_eq!(ParsedIntentHeader::parse_wire(&zero_array, dev_len), None);

        let mut zero_parity = hdr;
        zero_parity.parity_part_uuid = [0u8; 16];
        assert_eq!(ParsedIntentHeader::parse_wire(&zero_parity, dev_len), None);

        // Oversize region_count for dev_len must be rejected in parse_wire.
        assert_eq!(ParsedIntentHeader::parse_wire(&hdr, dev_len - 1), None);

        // Bitmap page roundtrip, array_guid check, and non-zero reserved rejection.
        let bm = IntentBitmapPage::new(UUID, 9, &[0b1010_0101, 0xFF]);
        let bm_bytes = SealedPage::seal_to_bytes(&bm);
        let bm_parsed = ParsedIntentBitmap::decode_page(&bm_bytes, UUID).unwrap();
        assert_eq!(bm_parsed.epoch(), 9);
        assert_eq!(&bm_parsed.bits[..2], &[0b1010_0101, 0xFF]);

        let mut other_uuid = UUID;
        other_uuid[0] ^= 1;
        assert_eq!(ParsedIntentBitmap::parse_wire(&bm, other_uuid), None);

        for idx in 0..3 {
            let mut bad_bm_res = bm;
            bad_bm_res.reserved[idx] = 1;
            assert_eq!(
                ParsedIntentBitmap::decode_page(&SealedPage::seal_to_bytes(&bad_bm_res), UUID),
                None,
                "non-zero bitmap reserved[{idx}] must be rejected"
            );
        }
    }

    #[test]
    fn intent_params_epoch_builder_defaults_to_zero() {
        let p0 = IntentParams::new(UUID, PARITY_UUID, 65536, 16);
        assert_eq!(p0.parity_epoch(), 0);
        assert_eq!(p0.parity_part_uuid(), &PARITY_UUID);
        let p5 = p0.clone().with_epoch(5);
        assert_eq!(p5.parity_epoch(), 5);
        assert_ne!(p0, p5);
    }

    #[test]
    fn intent_params_matches_expected_checks_geometry_parity_uuid_and_epoch() {
        let base = IntentParams::new(UUID, PARITY_UUID, 65536, 16).with_epoch(2);
        assert!(base.matches_expected(&base));

        let mut other_uuid = UUID;
        other_uuid[0] ^= 0xFF;
        assert!(!base.matches_expected(
            &IntentParams::new(other_uuid, PARITY_UUID, 65536, 16).with_epoch(2)
        ));
        let mut other_parity = PARITY_UUID;
        other_parity[0] ^= 0xFF;
        assert!(
            !base.matches_expected(&IntentParams::new(UUID, other_parity, 65536, 16).with_epoch(2))
        );
        assert!(
            !base.matches_expected(&IntentParams::new(UUID, PARITY_UUID, 32768, 16).with_epoch(2))
        );
        assert!(
            !base.matches_expected(&IntentParams::new(UUID, PARITY_UUID, 65536, 32).with_epoch(2))
        );

        let stale_epoch = IntentParams::new(UUID, PARITY_UUID, 65536, 16).with_epoch(3);
        #[cfg(not(feature = "canary-stale-parity-epoch"))]
        assert!(!base.matches_expected(&stale_epoch));
        #[cfg(feature = "canary-stale-parity-epoch")]
        assert!(base.matches_expected(&stale_epoch));
    }

    #[test]
    fn checked_device_len_handles_extreme_region_counts() {
        // Even at u64::MAX regions, 2*PAGE_SIZE / REGIONS_PER_PAGE < 1 so
        // checked arithmetic computes the exact byte length without panicking
        // or wrapping.
        let max_len = checked_device_len_required(u64::MAX).expect("exact u64 length");
        assert_eq!(device_len_required(u64::MAX), max_len);
        assert!(max_len > (1u64 << 60));
        assert_eq!(checked_device_len_required(1), Some(4 * PAGE_SIZE as u64));
    }

    #[test]
    fn create_rejects_invalid_params_and_flush_failure_does_not_commit() {
        let dev_len = device_len_required(4) as usize;
        // Non-power-of-two region_size
        let bad_rs = IntentParams::new(UUID, PARITY_UUID, 12288, 4);
        assert!(matches!(
            block_on(IntentLog::create(MemDev::new(dev_len), bad_rs)).err(),
            Some(IntentError::InvalidParams)
        ));
        // Zero array_uuid
        let zero_array = IntentParams::new([0u8; 16], PARITY_UUID, 4096, 4);
        assert!(matches!(
            block_on(IntentLog::create(MemDev::new(dev_len), zero_array)).err(),
            Some(IntentError::InvalidParams)
        ));
        // Zero parity_part_uuid
        let zero_parity = IntentParams::new(UUID, [0u8; 16], 4096, 4);
        assert!(matches!(
            block_on(IntentLog::create(MemDev::new(dev_len), zero_parity)).err(),
            Some(IntentError::InvalidParams)
        ));

        let params = IntentParams::new(UUID, PARITY_UUID, 4096, 8);
        let dev = MemDev::new(device_len_required(8) as usize);
        let log = block_on(IntentLog::create(dev, params)).unwrap();
        log.dev.set_fail_flush(Some(DevError::Io {
            errno: 5,
            transient: false,
        }));
        assert!(matches!(
            block_on(log.mark_dirty(1..3)).err(),
            Some(IntentError::Dev(_))
        ));
        assert!(log.dirty_regions().is_empty());
        assert!(log.was_clean_shutdown());
        assert_eq!(log.state.borrow().header_pair.live_slot(), 1);
        assert_eq!(log.state.borrow().header_pair.epoch(), 2);
        assert_eq!(log.state.borrow().bitmap_pairs[0].live_slot(), 1);
        assert_eq!(log.state.borrow().bitmap_pairs[0].epoch(), 2);

        // Once flush works, retry succeeds and flips both pairs to slot 0, epoch 3.
        log.dev.set_fail_flush(None);
        block_on(log.mark_dirty(1..3)).unwrap();
        assert_eq!(log.dirty_regions(), vec![1, 2]);
        assert!(!log.was_clean_shutdown());
        assert_eq!(log.state.borrow().header_pair.live_slot(), 0);
        assert_eq!(log.state.borrow().header_pair.epoch(), 3);
        assert_eq!(log.state.borrow().bitmap_pairs[0].live_slot(), 0);
        assert_eq!(log.state.borrow().bitmap_pairs[0].epoch(), 3);
    }

    #[test]
    fn open_falls_back_to_intact_slot_a_when_higher_epoch_slot_b_fails_parse_wire() {
        let params = IntentParams::new(UUID, PARITY_UUID, 4096, 16).with_epoch(3);
        let dev = MemDev::new(device_len_required(16) as usize);
        let log = block_on(IntentLog::create(dev.clone(), params.clone())).unwrap();
        // Flip header to Slot A at epoch 3 (clean_shutdown = false) and mark region 2 dirty.
        block_on(log.mark_dirty(2..3)).unwrap();
        assert_eq!(log.state.borrow().header_pair.live_slot(), 0);
        assert_eq!(log.state.borrow().header_pair.epoch(), 3);
        drop(log);

        let base_slot_b = IntentHeaderPage::new(&params, 99, true);
        let hostile_slot_b_variants: Vec<(&str, IntentHeaderPage)> = vec![
            ("zero region_count", {
                let mut h = base_slot_b;
                h.region_count = U64::new(0);
                h
            }),
            ("non-power-of-two region_size", {
                let mut h = base_slot_b;
                h.region_size = U64::new(12288);
                h
            }),
            ("overflowing region_count * region_size", {
                let mut h = base_slot_b;
                h.region_count = U64::new(u64::MAX);
                h.region_size = U64::new(4096);
                h
            }),
            ("oversize region_count for dev_len", {
                let mut h = base_slot_b;
                h.region_count = U64::new(REGIONS_PER_PAGE * 4);
                h
            }),
            ("non-zero header reserved u16", {
                let mut h = base_slot_b;
                h.reserved = U16::new(0x0001);
                h
            }),
            ("non-zero header reserved_tail", {
                let mut h = base_slot_b;
                h.reserved_tail[3999] = 0x42;
                h
            }),
            ("zero array_guid", {
                let mut h = base_slot_b;
                h.array_guid = [0u8; 16];
                h
            }),
            ("zero parity_part_uuid", {
                let mut h = base_slot_b;
                h.parity_part_uuid = [0u8; 16];
                h
            }),
        ];

        for (label, bad_b) in hostile_slot_b_variants {
            let sealed_b = SealedPage::seal_to_bytes(&bad_b);
            dev.data.borrow_mut()[PAGE_SIZE..2 * PAGE_SIZE].copy_from_slice(&sealed_b);

            let opened = block_on(IntentLog::open(dev.clone()))
                .unwrap_or_else(|e| panic!("case '{label}' must fall back to Slot A, got {e:?}"));
            assert_eq!(
                opened.state.borrow().header_pair.live_slot(),
                0,
                "case '{label}' must select intact Slot A"
            );
            assert_eq!(opened.state.borrow().header_pair.epoch(), 3);
            assert_eq!(opened.params(), &params);
            assert!(!opened.was_clean_shutdown());
            assert_eq!(opened.dirty_regions(), vec![2]);
        }

        // Also verify higher-epoch validly-sealed bitmap Slot B with non-zero
        // `reserved` falls back to intact bitmap Slot A (preserving dirty region 2).
        let mut bad_bm = IntentBitmapPage::new(UUID, 99, &[]);
        bad_bm.reserved[2] = 0xFF;
        let sealed_bm = SealedPage::seal_to_bytes(&bad_bm);
        dev.data.borrow_mut()[3 * PAGE_SIZE..4 * PAGE_SIZE].copy_from_slice(&sealed_bm);
        let opened = block_on(IntentLog::open(dev)).unwrap();
        assert_eq!(opened.stats().invalid_page_pairs_seen, 0);
        assert_eq!(opened.state.borrow().bitmap_pairs[0].live_slot(), 0);
        assert_eq!(opened.dirty_regions(), vec![2]);
    }

    #[test]
    fn corrupt_bitmap_pair_forces_all_dirty_and_resets_pair_to_slot_0_epoch_1() {
        let rc = REGIONS_PER_PAGE + 4;
        let dev = MemDev::new(device_len_required(rc) as usize);
        let log = block_on(IntentLog::create(
            dev.clone(),
            IntentParams::new(UUID, PARITY_UUID, 4096, rc),
        ))
        .unwrap();
        drop(log);

        // Corrupt both slots of pair 1 (pages 4 & 5), and test wrong array_guid in pair 0 slot B.
        {
            let mut b = dev.data.borrow_mut();
            b[4 * PAGE_SIZE..6 * PAGE_SIZE].fill(0);
        }
        let mut wrong_guid = UUID;
        wrong_guid[0] ^= 0xAA;
        let bad_bm = SealedPage::seal_to_bytes(&IntentBitmapPage::new(wrong_guid, 99, &[0xFF; 8]));
        dev.data.borrow_mut()[3 * PAGE_SIZE..4 * PAGE_SIZE].copy_from_slice(&bad_bm);

        let opened = block_on(IntentLog::open(dev)).unwrap();
        assert_eq!(opened.stats().invalid_page_pairs_seen, 1);
        assert_eq!(
            opened.dirty_regions(),
            (REGIONS_PER_PAGE..rc).collect::<Vec<_>>()
        );
        // Pair 1 was initialized to live_slot=1, epoch=0 -> next write targets slot 0 at epoch 1.
        assert_eq!(
            opened.state.borrow().bitmap_pairs[1].next_write_slot(),
            Some((0, 4, 1))
        );
        block_on(opened.clear_dirty(&[REGIONS_PER_PAGE, REGIONS_PER_PAGE + 1])).unwrap();
        assert_eq!(opened.state.borrow().bitmap_pairs[1].live_slot(), 0);
        assert_eq!(opened.state.borrow().bitmap_pairs[1].epoch(), 1);
    }

    #[test]
    fn clean_shutdown_transitions_and_malformed_header_variants() {
        let rc = 8u64;
        let dev = MemDev::new(device_len_required(rc) as usize);
        let params = IntentParams::new(UUID, PARITY_UUID, 4096, rc);
        let log = block_on(IntentLog::create(dev.clone(), params.clone())).unwrap();
        assert!(log.was_clean_shutdown());
        assert!(!log.is_dirty(0));
        assert!(!log.has_dirty_regions());

        // Marking a region dirty transitions was_clean_shutdown -> false.
        block_on(log.mark_dirty(0..1)).unwrap();
        assert!(!log.was_clean_shutdown());
        assert!(log.is_dirty(0));
        assert!(log.has_dirty_regions());

        // Setting clean shutdown while dirty regions remain MUST be rejected.
        assert_eq!(
            block_on(log.set_clean_shutdown()),
            Err(IntentError::DirtyRegionsPresent)
        );

        // Clearing all dirty regions allows set_clean_shutdown -> true;
        // marking dirty again transitions was_clean_shutdown -> false.
        block_on(log.clear_dirty(&[0])).unwrap();
        assert!(!log.has_dirty_regions());
        block_on(log.set_clean_shutdown()).unwrap();
        assert!(log.was_clean_shutdown());
        block_on(log.mark_dirty(1..2)).unwrap();
        assert!(!log.was_clean_shutdown());
        drop(log);

        // Malformed higher-epoch header variants (invalid clean_shutdown,
        // non-zero reserved_tail, zero array_guid) are rejected cleanly and
        // fall back to intact slot A.
        let valid_a = SealedPage::seal_to_bytes(&IntentHeaderPage::new(&params, 1, false));
        let mut cases = Vec::new();

        let mut bad_clean = IntentHeaderPage::new(&params, 99, false);
        bad_clean.clean_shutdown = 2;
        cases.push(SealedPage::seal_to_bytes(&bad_clean));

        let mut bad_tail = IntentHeaderPage::new(&params, 99, false);
        bad_tail.reserved_tail[17] = 1;
        cases.push(SealedPage::seal_to_bytes(&bad_tail));

        let mut zero_guid = IntentHeaderPage::new(&params, 99, false);
        zero_guid.array_guid = [0u8; 16];
        cases.push(SealedPage::seal_to_bytes(&zero_guid));

        for bad_b in cases {
            let d = MemDev::new(device_len_required(rc) as usize);
            {
                let mut b = d.data.borrow_mut();
                b[0..PAGE_SIZE].copy_from_slice(&valid_a);
                b[PAGE_SIZE..2 * PAGE_SIZE].copy_from_slice(&bad_b);
            }
            let opened = block_on(IntentLog::open(d)).expect("intact slot A fallback");
            assert_eq!(opened.params(), &params);
            assert!(!opened.was_clean_shutdown());
        }
    }

    #[test]
    fn create_with_dirty_persists_partial_bitmap_in_single_flush() {
        let rc = 10u64;
        let params = IntentParams::new([0x33; 16], [0x44; 16], 64 << 10, rc).with_epoch(2);

        let dev = MemDev::new(device_len_required(rc) as usize);
        let log = block_on(IntentLog::create_with_dirty_regions(
            dev.clone(),
            params.clone(),
            6..10,
        ))
        .unwrap();
        assert!(!log.was_clean_shutdown());
        assert_eq!(log.dirty_regions(), vec![6, 7, 8, 9]);
        assert_eq!(dev.flushes.get(), 1);
        drop(log);

        let reopened = block_on(IntentLog::open(dev)).unwrap();
        assert_eq!(reopened.params(), &params);
        assert!(!reopened.was_clean_shutdown());
        assert_eq!(reopened.dirty_regions(), vec![6, 7, 8, 9]);
    }
}
