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
//! page 3   bitmap pair 0 slot B  │  covers PAYLOAD_CAPACITY*8 = 32128 regions.
//! page 4   bitmap pair 1 slot A  │  Each persist writes the *other* slot with
//! page 5   bitmap pair 1 slot B  ┘  a bumped epoch; open picks the newest
//!  ...                             valid slot of each pair.
//! ```
//!
//! The header (SVP role [`PageRole::IntentLog`]) carries the array UUID, region
//! count, region size, and the clean-shutdown flag. Bitmap pages (SVP role
//! [`PageRole::IntentBitmap`]) carry the raw bits; region `r` lives in pair
//! `r / REGIONS_PER_PAGE`, at bit `r % 8` of byte `r / 8` of a single flat
//! bitmap. If *both* slots of a bitmap pair fail SVP validation, that page's
//! regions are treated as **all dirty** (the conservative direction) and a
//! counter is surfaced.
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
//!   other's) holds the slot. A caller here *waits* (registers a waker,
//!   modelled on [`crate::range_lock`]); it can never observe a premature bit.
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
//! Every slot is written to the *non-live* half of its A/B pair, so a torn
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
//! In production one log lives in the tail metadata window of **each parity
//! disk**, and it describes ONLY that disk's own consistency: region `r`
//! clean in disk `j`'s log means "parity disk `j` is consistent with the
//! data disks over region `r`". The array core marks a region on **every
//! writable parity member's log** before writing (each `mark_dirty` returns
//! only when durable on its own disk), and recovery recomputes each disk's
//! own dirty regions. There is deliberately **no cross-disk reconciliation**:
//! a parity disk that missed writes is Failed and rebuilt in full, so its
//! stale bitmap never speaks for anyone else, and a disk whose log is
//! unreadable is simply treated as all-dirty *for that disk*. With zero
//! writable parity members the array has no parity to keep consistent and
//! marks are vacuously unnecessary (the core skips them).
//!
//! # Concurrency
//!
//! Every method takes `&self`; all mutable state lives behind one `RefCell`.
//! The single hard rule (single-threaded cooperative model): **never hold a
//! `RefCell` borrow across an `await`**. Each method copies what it needs out
//! of the cell, drops the borrow, awaits device IO, then re-borrows.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::ops::Range;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use crate::blockdev::{AlignedBuf, BlockDev, DevError};
use crate::format::svp::{self, PAGE_SIZE, PAYLOAD_CAPACITY, PageRole, seal_page};

/// Regions covered by one bitmap page's payload (`PAYLOAD_CAPACITY * 8`).
pub const REGIONS_PER_PAGE: u64 = (PAYLOAD_CAPACITY as u64) * 8;

/// Bitmap bytes covered by one page (== one bitmap page's payload length).
const PAIR_BYTES: u64 = PAYLOAD_CAPACITY as u64;

/// Retained-buffer cap for the log's page-IO buffer pool.
const BUF_POOL_CAP: usize = 4;

// ---- fixed header payload codec ---------------------------------------------
//
// [0..16)  array_uuid       [u8; 16]
// [16..24) region_count     u64
// [24..32) region_size      u64
// [32]     clean_shutdown   u8  (0 or 1)

const HDR_LEN: usize = 33;

/// Number of bitmap page pairs needed to cover `region_count` regions.
const fn num_pairs(region_count: u64) -> u64 {
    region_count.div_ceil(REGIONS_PER_PAGE)
}

/// Length of the flat RAM bitmap, in bytes.
const fn bits_len(region_count: u64) -> usize {
    region_count.div_ceil(8) as usize
}

/// Minimum device length to hold header + all bitmap pairs.
pub const fn device_len_required(region_count: u64) -> u64 {
    (2 + 2 * num_pairs(region_count)) * PAGE_SIZE as u64
}

/// Device page number of header slot `slot` (0 = A, 1 = B).
const fn header_page_no(slot: u8) -> u64 {
    slot as u64
}

/// Device page number of bitmap `pair`, slot `slot` (0 = A, 1 = B).
const fn bitmap_page_no(pair: u64, slot: u8) -> u64 {
    2 + 2 * pair + slot as u64
}

/// The `(byte, bit-mask)` of region `r` in the flat bitmap.
const fn bit_index(r: u64) -> (usize, u8) {
    ((r / 8) as usize, 1u8 << (r % 8))
}

/// Byte range of the flat bitmap covered by bitmap `pair` (the last pair may
/// be short).
fn pair_byte_range(pair: u64, region_count: u64) -> (usize, usize) {
    let start = (pair * PAIR_BYTES) as usize;
    let end = ((pair + 1) * PAIR_BYTES).min(bits_len(region_count) as u64) as usize;
    (start, end)
}

/// Pick the newer of two A/B slots by epoch: `Some(0|1)`, or `None` if neither
/// validated. Ties (unreachable with unique epochs) resolve to slot A.
fn pick_newer(a: Option<u64>, b: Option<u64>) -> Option<u8> {
    match (a, b) {
        (Some(ea), Some(eb)) => Some(if eb > ea { 1 } else { 0 }),
        (Some(_), None) => Some(0),
        (None, Some(_)) => Some(1),
        (None, None) => None,
    }
}

/// A decoded, hash-verified header slot.
#[derive(Clone, Copy)]
struct HeaderSlot {
    epoch: u64,
    uuid: [u8; 16],
    region_count: u64,
    region_size: u64,
    clean_shutdown: bool,
}

fn encode_header(
    uuid: &[u8; 16],
    region_count: u64,
    region_size: u64,
    clean_shutdown: bool,
) -> Vec<u8> {
    let mut b = vec![0u8; HDR_LEN];
    b[0..16].copy_from_slice(uuid);
    b[16..24].copy_from_slice(&region_count.to_le_bytes());
    b[24..32].copy_from_slice(&region_size.to_le_bytes());
    b[32] = clean_shutdown as u8;
    b
}

/// Decode a header payload, cross-checking its UUID against the SVP header's.
fn decode_header(
    header_uuid: &[u8; 16],
    payload: &[u8],
) -> Result<([u8; 16], u64, u64, bool), IntentError> {
    if payload.len() < HDR_LEN {
        return Err(IntentError::CorruptHeader);
    }
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&payload[0..16]);
    if &uuid != header_uuid {
        return Err(IntentError::CorruptHeader);
    }
    let region_count = u64::from_le_bytes(payload[16..24].try_into().unwrap());
    let region_size = u64::from_le_bytes(payload[24..32].try_into().unwrap());
    let clean_shutdown = payload[32] != 0;
    Ok((uuid, region_count, region_size, clean_shutdown))
}

/// Geometry the intent log persists in its header. Fields are private; build
/// via [`IntentParams::new`] (no ordering — construction sorts nothing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntentParams {
    array_uuid: [u8; 16],
    region_size: u64,
    region_count: u64,
}

impl IntentParams {
    /// Build params. `region_size` is the dirty-region unit (metadata for the
    /// array core; the log only records it). `region_count` regions are
    /// tracked, one bit each.
    pub fn new(array_uuid: [u8; 16], region_size: u64, region_count: u64) -> Self {
        Self {
            array_uuid,
            region_size,
            region_count,
        }
    }

    /// The array UUID.
    pub fn array_uuid(&self) -> &[u8; 16] {
        &self.array_uuid
    }

    /// The dirty-region unit in bytes.
    pub fn region_size(&self) -> u64 {
        self.region_size
    }

    /// The number of regions tracked.
    pub fn region_count(&self) -> u64 {
        self.region_count
    }

    /// Minimum device length in bytes required to hold this log.
    pub fn device_len_required(&self) -> u64 {
        device_len_required(self.region_count)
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
    /// Invalid params (zero region count/size, or unusable IO alignment).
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

/// A single page to seal and write during a persist batch.
struct PageJob {
    page_no: u64,
    role: PageRole,
    epoch: u64,
    payload: Vec<u8>,
}

/// All interior-mutable log state, behind one `RefCell`.
struct State {
    /// Flat dirty bitmap: bit set == region is `DirtyDurable`.
    bits: Vec<u8>,
    /// Running popcount of `bits`.
    dirty_count: u64,
    /// The clean-shutdown flag as last made durable (cleared by the first mark).
    clean_shutdown: bool,
    /// Live (newest-valid) header slot; the next header write targets `1 - it`.
    header_live: u8,
    /// Live slot per bitmap pair; the next write targets `1 - it`.
    pair_live: Vec<u8>,
    /// Monotonic epoch stamped on the next page write.
    next_epoch: u64,
    /// True while a persist batch holds the serialization slot.
    persisting: bool,
    /// Parked waiters, woken (and drained) whenever the slot is released.
    waiters: BTreeMap<u64, Waker>,
    next_waiter_id: u64,
    invalid_page_pairs_seen: u64,
    marks_persisted: u64,
    marks_elided: u64,
}

impl State {
    fn get_bit(&self, r: u64) -> bool {
        let (byte, mask) = bit_index(r);
        self.bits[byte] & mask != 0
    }

    fn set_bit(&mut self, r: u64) {
        let (byte, mask) = bit_index(r);
        self.bits[byte] |= mask;
    }

    fn clear_bit(&mut self, r: u64) {
        let (byte, mask) = bit_index(r);
        self.bits[byte] &= !mask;
    }

    /// Drop and wake every parked waiter; they re-race for the slot.
    fn wake_all(&mut self) {
        while let Some((_, w)) = self.waiters.pop_first() {
            w.wake();
        }
    }

    /// Release the persist slot and wake waiters (call under a borrow, once a
    /// batch is done or aborted).
    fn release_slot(&mut self) {
        self.persisting = false;
        self.wake_all();
    }

    /// Build the pages a bit-flip batch must write, assigning target slots and
    /// fresh epochs. Does *not* mutate `bits` — the page image is the current
    /// durable bitmap with this batch's changes applied on top, so the caller
    /// commits `bits` only after the flush succeeds. Returns the jobs, the
    /// `(pair, target_slot)` updates to apply on commit, and (if `header_clear`)
    /// the target header slot.
    fn build_bit_jobs(
        &mut self,
        params: &IntentParams,
        regions: &[u64],
        op: BitOp,
        header_clear: bool,
    ) -> (Vec<PageJob>, Vec<(u64, u8)>, Option<u8>) {
        let rc = params.region_count;
        let pairs: BTreeSet<u64> = regions.iter().map(|&r| r / REGIONS_PER_PAGE).collect();
        let mut jobs = Vec::with_capacity(pairs.len() + header_clear as usize);
        let mut pair_slots = Vec::with_capacity(pairs.len());

        for &k in &pairs {
            let (start, end) = pair_byte_range(k, rc);
            let mut payload = self.bits[start..end].to_vec();
            for &r in regions {
                if r / REGIONS_PER_PAGE != k {
                    continue;
                }
                let local_byte = (r / 8) as usize - start;
                let mask = 1u8 << (r % 8);
                match op {
                    BitOp::Set => payload[local_byte] |= mask,
                    BitOp::Clear => payload[local_byte] &= !mask,
                }
            }
            let slot = 1 - self.pair_live[k as usize];
            self.next_epoch += 1;
            jobs.push(PageJob {
                page_no: bitmap_page_no(k, slot),
                role: PageRole::IntentBitmap,
                epoch: self.next_epoch,
                payload,
            });
            pair_slots.push((k, slot));
        }

        let header_slot = if header_clear {
            let slot = 1 - self.header_live;
            self.next_epoch += 1;
            jobs.push(PageJob {
                page_no: header_page_no(slot),
                role: PageRole::IntentLog,
                epoch: self.next_epoch,
                payload: encode_header(&params.array_uuid, rc, params.region_size, false),
            });
            Some(slot)
        } else {
            None
        };

        (jobs, pair_slots, header_slot)
    }
}

/// One device's decoded on-device image, as read by [`read_image`].
struct IntentImage {
    uuid: [u8; 16],
    region_count: u64,
    region_size: u64,
    clean_shutdown: bool,
    /// Flat bitmap (both-slots-invalid pairs already forced all-dirty, per
    /// the conservative rule).
    bits: Vec<u8>,
    /// Newest-valid header slot (the next header write targets the other).
    header_live: u8,
    /// Newest-valid slot per bitmap pair (the next write targets the other —
    /// REQUIRED so a torn write can only ever fall back to the state read
    /// here, never to something older).
    pair_live: Vec<u8>,
    max_epoch: u64,
    invalid_pairs: u64,
}

/// Read one device's full log image: newest valid header slot for geometry,
/// then every bitmap pair (newest valid slot; both-invalid → all-dirty).
/// `Ok(None)` means "no valid header" (torn/blank — the caller decides
/// whether that is fatal); `Err` is a real device error.
async fn read_image<D: BlockDev>(dev: &D) -> Result<Option<IntentImage>, IntentError> {
    let mut buf = AlignedBuf::new(PAGE_SIZE);

    let mut hdr_slots: [Option<HeaderSlot>; 2] = [None, None];
    for slot in 0..2u64 {
        dev.read_at(header_page_no(slot as u8) * PAGE_SIZE as u64, &mut buf)
            .await?;
        let Ok((header, payload)) = svp::read_page(buf.as_slice()) else {
            continue;
        };
        if header.role != PageRole::IntentLog.as_u8() {
            continue;
        }
        let Ok((uuid, region_count, region_size, clean_shutdown)) =
            decode_header(&header.uuid, payload)
        else {
            continue;
        };
        hdr_slots[slot as usize] = Some(HeaderSlot {
            epoch: header.epoch,
            uuid,
            region_count,
            region_size,
            clean_shutdown,
        });
    }
    let Some(live) = pick_newer(hdr_slots[0].map(|h| h.epoch), hdr_slots[1].map(|h| h.epoch))
    else {
        return Ok(None);
    };
    let hdr = hdr_slots[live as usize].unwrap();
    let mut max_epoch = hdr.epoch;
    let uuid = hdr.uuid;
    let region_count = hdr.region_count;
    if region_count == 0 || hdr.region_size == 0 {
        return Err(IntentError::CorruptHeader);
    }
    if dev.len_bytes() < device_len_required(region_count) {
        return Err(IntentError::DeviceTooSmall);
    }

    let np = num_pairs(region_count);
    let mut bits = vec![0u8; bits_len(region_count)];
    let mut pair_live = vec![0u8; np as usize];
    let mut invalid_pairs = 0u64;

    for k in 0..np {
        let (start, end) = pair_byte_range(k, region_count);
        let mut slots: [Option<(u64, Vec<u8>)>; 2] = [None, None];
        for slot in 0..2u64 {
            dev.read_at(bitmap_page_no(k, slot as u8) * PAGE_SIZE as u64, &mut buf)
                .await?;
            if let Ok((epoch, payload)) =
                svp::open_page(PageRole::IntentBitmap, &uuid, buf.as_slice())
            {
                slots[slot as usize] = Some((epoch, payload.to_vec()));
            }
        }
        match pick_newer(
            slots[0].as_ref().map(|s| s.0),
            slots[1].as_ref().map(|s| s.0),
        ) {
            Some(slot) => {
                let (epoch, payload) = slots[slot as usize].take().unwrap();
                max_epoch = max_epoch.max(epoch);
                pair_live[k as usize] = slot;
                let n = payload.len().min(end - start);
                bits[start..start + n].copy_from_slice(&payload[..n]);
            }
            None => {
                // Both slots invalid: conservatively all-dirty. Next write
                // targets slot A.
                invalid_pairs += 1;
                pair_live[k as usize] = 1;
                let region_start = k * REGIONS_PER_PAGE;
                let region_end = ((k + 1) * REGIONS_PER_PAGE).min(region_count);
                for r in region_start..region_end {
                    let (byte, mask) = bit_index(r);
                    bits[byte] |= mask;
                }
            }
        }
    }

    Ok(Some(IntentImage {
        uuid,
        region_count,
        region_size: hdr.region_size,
        clean_shutdown: hdr.clean_shutdown,
        bits,
        header_live: live,
        pair_live,
        max_epoch,
        invalid_pairs,
    }))
}

/// Write a complete log image (BOTH slots of the header and of every bitmap
/// pair) to the device, then flush it. Epochs are consumed from `epoch`
/// upward; returns the next unused epoch. Used by [`IntentLog::create`].
async fn write_full_image<D: BlockDev>(
    dev: &D,
    params: &IntentParams,
    bits: &[u8],
    clean_shutdown: bool,
    mut epoch: u64,
) -> Result<u64, IntentError> {
    let np = num_pairs(params.region_count);
    let mut buf = AlignedBuf::new(PAGE_SIZE);

    // Header slots A then B: identical payload, distinct epochs so open
    // deterministically prefers B.
    let hdr = encode_header(
        &params.array_uuid,
        params.region_count,
        params.region_size,
        clean_shutdown,
    );
    for slot in 0..2u64 {
        epoch += 1;
        seal_page(
            PageRole::IntentLog,
            &params.array_uuid,
            epoch,
            &hdr,
            buf.as_mut_slice(),
        )
        .map_err(|_| IntentError::CorruptHeader)?;
        dev.write_at(header_page_no(slot as u8) * PAGE_SIZE as u64, &buf)
            .await?;
    }

    for k in 0..np {
        let (start, end) = pair_byte_range(k, params.region_count);
        for slot in 0..2u64 {
            epoch += 1;
            seal_page(
                PageRole::IntentBitmap,
                &params.array_uuid,
                epoch,
                &bits[start..end],
                buf.as_mut_slice(),
            )
            .expect("bitmap payload fits");
            dev.write_at(bitmap_page_no(k, slot as u8) * PAGE_SIZE as u64, &buf)
                .await?;
        }
    }

    dev.flush().await?;
    Ok(epoch)
}

/// A write-intent log over one [`BlockDev`] (in production: a
/// [`crate::dev_adapters::WindowedDev`] over one parity disk's tail
/// metadata window).
pub struct IntentLog<D: BlockDev> {
    dev: D,
    params: IntentParams,
    state: RefCell<State>,
    /// Page-sized scratch buffers, reused across sequential IO.
    bufs: RefCell<Vec<AlignedBuf>>,
}

impl<D: BlockDev> IntentLog<D> {
    /// Format a fresh log: an all-clean bitmap with `clean_shutdown = true`,
    /// both A/B slots written for every page, then flushed.
    pub async fn create(dev: D, params: IntentParams) -> Result<Self, IntentError> {
        check_alignment(&dev)?;
        if params.region_count == 0 || params.region_size == 0 {
            return Err(IntentError::InvalidParams);
        }
        if dev.len_bytes() < params.device_len_required() {
            return Err(IntentError::DeviceTooSmall);
        }

        let bits = vec![0u8; bits_len(params.region_count)];
        let epoch = write_full_image(&dev, &params, &bits, true, 0).await?;

        let np = num_pairs(params.region_count);
        let state = State {
            bits,
            dirty_count: 0,
            clean_shutdown: true,
            header_live: 1,
            pair_live: vec![1u8; np as usize],
            next_epoch: epoch,
            persisting: false,
            waiters: BTreeMap::new(),
            next_waiter_id: 0,
            invalid_page_pairs_seen: 0,
            marks_persisted: 0,
            marks_elided: 0,
        };
        Ok(Self {
            dev,
            params,
            state: RefCell::new(state),
            bufs: RefCell::new(Vec::new()),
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
        let params = IntentParams::new(img.uuid, img.region_size, img.region_count);

        let dirty_count: u64 = img.bits.iter().map(|b| b.count_ones() as u64).sum();
        let state = State {
            bits: img.bits,
            dirty_count,
            clean_shutdown: img.clean_shutdown,
            header_live: img.header_live,
            pair_live: img.pair_live,
            next_epoch: img.max_epoch,
            persisting: false,
            waiters: BTreeMap::new(),
            next_waiter_id: 0,
            invalid_page_pairs_seen: img.invalid_pairs,
            marks_persisted: 0,
            marks_elided: 0,
        };
        Ok(Self {
            dev,
            params,
            state: RefCell::new(state),
            bufs: RefCell::new(Vec::new()),
        })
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
        if region >= self.params.region_count {
            return false;
        }
        self.state.borrow().get_bit(region)
    }

    /// All dirty regions, ascending — the recovery work list.
    pub fn dirty_regions(&self) -> Vec<u64> {
        let st = self.state.borrow();
        let rc = self.params.region_count;
        let mut out = Vec::with_capacity(st.dirty_count as usize);
        for (bi, &byte) in st.bits.iter().enumerate() {
            if byte == 0 {
                continue;
            }
            for b in 0..8u32 {
                let r = bi as u64 * 8 + b as u64;
                if r >= rc {
                    break;
                }
                if byte & (1u8 << b) != 0 {
                    out.push(r);
                }
            }
        }
        out
    }

    /// Activity counters.
    pub fn stats(&self) -> IntentStats {
        let st = self.state.borrow();
        IntentStats {
            dirty_count: st.dirty_count,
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
        // no serialization. Safe because a set bit is always post-flush.
        {
            let mut st = self.state.borrow_mut();
            if regions.clone().all(|r| st.get_bit(r)) {
                st.marks_elided += 1;
                return Ok(());
            }
        }

        // Take the persist slot (waits for any in-flight batch).
        self.acquire_slot().await;

        // Re-decide under the slot: some regions may have gone durable while we
        // waited on another batch.
        let (jobs, pair_slots, header_slot, marked) = {
            let mut st = self.state.borrow_mut();
            let marked: Vec<u64> = regions.clone().filter(|&r| !st.get_bit(r)).collect();
            if marked.is_empty() {
                st.release_slot();
                st.marks_elided += 1;
                return Ok(());
            }
            let header_clear = st.clean_shutdown;
            let (jobs, pair_slots, header_slot) =
                st.build_bit_jobs(&self.params, &marked, BitOp::Set, header_clear);
            (jobs, pair_slots, header_slot, marked)
        };

        match self.write_jobs(&jobs).await {
            Ok(()) => {
                let mut st = self.state.borrow_mut();
                for &r in &marked {
                    if !st.get_bit(r) {
                        st.set_bit(r);
                        st.dirty_count += 1;
                    }
                }
                for &(pair, slot) in &pair_slots {
                    st.pair_live[pair as usize] = slot;
                }
                if let Some(slot) = header_slot {
                    st.header_live = slot;
                    st.clean_shutdown = false;
                }
                st.marks_persisted += 1;
                st.release_slot();
                Ok(())
            }
            Err(e) => {
                // Nothing committed: revert to Clean by leaving `bits`/live
                // untouched, release, propagate.
                self.state.borrow_mut().release_slot();
                Err(e)
            }
        }
    }

    /// Durably clear the given regions. The caller guarantees quiescence (no
    /// writes in flight into these regions). A lost clear is safe: the region
    /// reads back dirty and recovery recomputes it.
    pub async fn clear_dirty(&self, regions: &[u64]) -> Result<(), IntentError> {
        if regions.is_empty() {
            return Ok(());
        }
        for &r in regions {
            if r >= self.params.region_count {
                return Err(IntentError::RegionOutOfRange { region: r });
            }
        }

        self.acquire_slot().await;

        let (jobs, pair_slots, cleared) = {
            let mut st = self.state.borrow_mut();
            let cleared: Vec<u64> = regions.iter().copied().filter(|&r| st.get_bit(r)).collect();
            if cleared.is_empty() {
                st.release_slot();
                return Ok(());
            }
            let (jobs, pair_slots, _) =
                st.build_bit_jobs(&self.params, &cleared, BitOp::Clear, false);
            (jobs, pair_slots, cleared)
        };

        match self.write_jobs(&jobs).await {
            Ok(()) => {
                let mut st = self.state.borrow_mut();
                for &r in &cleared {
                    if st.get_bit(r) {
                        st.clear_bit(r);
                        st.dirty_count -= 1;
                    }
                }
                for &(pair, slot) in &pair_slots {
                    st.pair_live[pair as usize] = slot;
                }
                st.release_slot();
                Ok(())
            }
            Err(e) => {
                self.state.borrow_mut().release_slot();
                Err(e)
            }
        }
    }

    /// Record a clean shutdown: requires zero dirty regions; durably sets the
    /// flag in a new header slot.
    pub async fn set_clean_shutdown(&self) -> Result<(), IntentError> {
        self.acquire_slot().await;

        let (job, slot) = {
            let mut st = self.state.borrow_mut();
            if st.dirty_count != 0 {
                st.release_slot();
                return Err(IntentError::DirtyRegionsPresent);
            }
            let slot = 1 - st.header_live;
            st.next_epoch += 1;
            let job = PageJob {
                page_no: header_page_no(slot),
                role: PageRole::IntentLog,
                epoch: st.next_epoch,
                payload: encode_header(
                    &self.params.array_uuid,
                    self.params.region_count,
                    self.params.region_size,
                    true,
                ),
            };
            (job, slot)
        };

        match self.write_jobs(std::slice::from_ref(&job)).await {
            Ok(()) => {
                let mut st = self.state.borrow_mut();
                st.header_live = slot;
                st.clean_shutdown = true;
                st.release_slot();
                Ok(())
            }
            Err(e) => {
                self.state.borrow_mut().release_slot();
                Err(e)
            }
        }
    }

    /// Seal and write every job, then one `dev.flush()`. Any write error aborts
    /// before the flush (the caller reverts).
    async fn write_jobs(&self, jobs: &[PageJob]) -> Result<(), IntentError> {
        for job in jobs {
            let mut buf = self.take_buf();
            seal_page(
                job.role,
                &self.params.array_uuid,
                job.epoch,
                &job.payload,
                buf.as_mut_slice(),
            )
            .expect("intent payload fits");
            let res = self
                .dev
                .write_at(job.page_no * PAGE_SIZE as u64, &buf)
                .await;
            self.return_buf(buf);
            res?;
        }
        self.dev.flush().await?;
        Ok(())
    }

    /// Acquire the global persist slot, waiting (waker-parked) if a batch holds
    /// it. Serializes all bitmap/header IO so concurrent read-modify-writes of a
    /// page can never clobber each other.
    fn acquire_slot(&self) -> AcquireSlot<'_, D> {
        AcquireSlot {
            log: self,
            waiter_id: None,
        }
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

/// Future that resolves once the persist slot is held. Cancel-safe: dropping it
/// while parked deregisters the waiter (it never leaves `persisting` set,
/// because it only sets the flag at the moment it resolves `Ready`).
struct AcquireSlot<'a, D: BlockDev> {
    log: &'a IntentLog<D>,
    waiter_id: Option<u64>,
}

impl<D: BlockDev> Future for AcquireSlot<'_, D> {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = &mut *self;
        let mut st = this.log.state.borrow_mut();
        if !st.persisting {
            st.persisting = true;
            if let Some(id) = this.waiter_id.take() {
                st.waiters.remove(&id);
            }
            Poll::Ready(())
        } else {
            let id = match this.waiter_id {
                Some(id) => id,
                None => {
                    let id = st.next_waiter_id;
                    st.next_waiter_id += 1;
                    this.waiter_id = Some(id);
                    id
                }
            };
            st.waiters.insert(id, cx.waker().clone());
            Poll::Pending
        }
    }
}

impl<D: BlockDev> Drop for AcquireSlot<'_, D> {
    fn drop(&mut self) {
        if let Some(id) = self.waiter_id.take() {
            self.log.state.borrow_mut().waiters.remove(&id);
        }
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

    const UUID: [u8; 16] = [0x5a; 16];

    #[test]
    fn geometry_constants() {
        assert_eq!(REGIONS_PER_PAGE, 32128);
        assert_eq!(PAIR_BYTES, 4016);
        // One pair fits <= 32128 regions: header (2) + one pair (2) = 4 pages.
        assert_eq!(device_len_required(1), 4 * PAGE_SIZE as u64);
        assert_eq!(device_len_required(32128), 4 * PAGE_SIZE as u64);
        // 32129 needs a second pair.
        assert_eq!(num_pairs(32129), 2);
        assert_eq!(device_len_required(32129), 6 * PAGE_SIZE as u64);
    }

    #[test]
    fn page_numbers() {
        assert_eq!(header_page_no(0), 0);
        assert_eq!(header_page_no(1), 1);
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
        assert_eq!(pair_byte_range(0, rc), (0, 4016));
        // Pair 1 covers regions 32128..40000 (7872 regions -> 984 bytes).
        assert_eq!(pair_byte_range(1, rc), (4016, 5000));

        // A single-pair, sub-byte geometry: 5 regions -> 1 byte of bitmap.
        assert_eq!(bits_len(5), 1);
        assert_eq!(pair_byte_range(0, 5), (0, 1));
    }

    #[test]
    fn header_roundtrip() {
        let payload = encode_header(&UUID, 12345, 64 * 1024 * 1024, false);
        assert_eq!(payload.len(), HDR_LEN);
        let (uuid, rc, rs, cs) = decode_header(&UUID, &payload).unwrap();
        assert_eq!(uuid, UUID);
        assert_eq!(rc, 12345);
        assert_eq!(rs, 64 * 1024 * 1024);
        assert!(!cs);

        let clean = encode_header(&UUID, 1, 1, true);
        assert!(decode_header(&UUID, &clean).unwrap().3);
    }

    #[test]
    fn header_rejects_wrong_uuid_and_short_payload() {
        let payload = encode_header(&UUID, 1, 1, true);
        let mut other = UUID;
        other[0] ^= 1;
        assert_eq!(
            decode_header(&other, &payload),
            Err(IntentError::CorruptHeader)
        );
        assert_eq!(
            decode_header(&UUID, &payload[..10]),
            Err(IntentError::CorruptHeader)
        );
    }

    #[test]
    fn slot_pick_by_epoch() {
        // B newer.
        assert_eq!(pick_newer(Some(1), Some(2)), Some(1));
        // A newer.
        assert_eq!(pick_newer(Some(9), Some(2)), Some(0));
        // Only one valid.
        assert_eq!(pick_newer(Some(5), None), Some(0));
        assert_eq!(pick_newer(None, Some(5)), Some(1));
        // Neither valid.
        assert_eq!(pick_newer(None, None), None);
        // Tie -> slot A (unreachable with unique epochs, but defined).
        assert_eq!(pick_newer(Some(3), Some(3)), Some(0));
    }
}
