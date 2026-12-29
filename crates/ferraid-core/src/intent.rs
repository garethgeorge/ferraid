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
//! Each slot is a 4 KiB [`SealedFrame`] (`[SealedHeader (32 B) | payload | zero pad]`)
//! managed via [`AbSlot`]. Header slots (`PageRole::IntentHeader`, strict CBOR)
//! carry the array GUID, owning parity partition UUID, epoch, region count,
//! region size, parity epoch, and clean-shutdown flag. Bitmap slots
//! ([`IntentBitmapBody`], `PageRole::IntentBitmap`, raw `zerocopy` bypassing
//! CBOR) carry 4040 bytes (`32,320` bits) of bitmap; region `r` lives in pair
//! `r / REGIONS_PER_PAGE`, at bit `r % 8` of byte `r / 8` of a single flat
//! bitmap. If *both* slots of a bitmap pair fail validation, that page's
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
//! Every slot is written to the *non-live* half of its `AbSlot`, so a torn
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

use core::fmt;
use core::mem::{align_of, offset_of, size_of};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::ops::Range;

use serde::{Deserialize, Serialize};
use zerocopy::little_endian::U64;
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use crate::bitset::{Bitset, bit_index};
use crate::blockdev::{AlignedBuf, BlockDev, BufPool, DevError};
use crate::format::ab_slot::{AbSlot, AbSlotWriteError};
use crate::format::cbor::{CborError, CborSchema, bytes16};
use crate::format::sealed::{
    EpochPayload, FrameError, PAGE_SIZE, PageRole, PayloadCodec, SEALED_HEADER_LEN, SealedFrame,
    is_all_zero,
};
use crate::meta::Guid;
use crate::sync::AsyncMutex;

/// Bitmap bytes covered by one [`IntentBitmapBody`].
const PAIR_BYTES: u64 = 4040;

/// Regions covered by one bitmap page (`PAIR_BYTES * 8 = 32_320`).
pub const REGIONS_PER_PAGE: u64 = PAIR_BYTES * 8;

/// Exact payload byte length of a raw [`IntentBitmapBody`] (`4096 - 32 = 4064`).
pub const INTENT_BITMAP_BODY_LEN: usize = PAGE_SIZE - SEALED_HEADER_LEN;

/// Frozen private v2 CBOR wire DTO for [`PageRole::IntentHeader`] slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct IntentHeaderWire {
    #[serde(with = "bytes16")]
    array_guid: [u8; 16],
    #[serde(with = "bytes16")]
    parity_part_uuid: [u8; 16],
    epoch: u64,
    region_count: u64,
    region_size: u64,
    parity_epoch: u64,
    clean_shutdown: bool,
}

/// Specific reason a v2 `IntentHeader` slot payload failed decoding or validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntentHeaderError {
    /// CBOR syntax, type, unknown field, or trailing-byte error.
    Cbor(CborError),
    /// Header `epoch` must be strictly positive (`>= 1`).
    ZeroEpoch,
    /// Invalid geometry or zero `array_guid` / `parity_part_uuid`.
    InvalidParams,
    /// Backing device is smaller than `device_len_required(region_count)`.
    DeviceTooSmall,
}

impl fmt::Display for IntentHeaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IntentHeaderError::Cbor(e) => write!(f, "{e}"),
            IntentHeaderError::ZeroEpoch => f.write_str("intent header epoch must be non-zero"),
            IntentHeaderError::InvalidParams => f.write_str("invalid intent header params"),
            IntentHeaderError::DeviceTooSmall => {
                f.write_str("device too small for intent header geometry")
            }
        }
    }
}

impl std::error::Error for IntentHeaderError {}

impl From<CborError> for IntentHeaderError {
    fn from(e: CborError) -> Self {
        Self::Cbor(e)
    }
}

/// Validated identity and epoch fields from a v2 `IntentHeader` slot, used by
/// offline ownership checks and partition probes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntentHeaderSummary {
    pub epoch: u64,
    pub array_guid: Guid,
    pub parity_part_uuid: Guid,
}

/// Raw 4064-byte `zerocopy` payload body of a v2 [`PageRole::IntentBitmap`]
/// frame (`32 B SealedHeader + 4064 B body = 4096 B`, zero CBOR overhead).
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct IntentBitmapBody {
    pub array_guid: [u8; 16],
    pub epoch: U64,
    pub bits: [u8; 4040],
}

const _: () = assert!(size_of::<IntentBitmapBody>() == INTENT_BITMAP_BODY_LEN);
const _: () = assert!(align_of::<IntentBitmapBody>() == 1);
const _: () = assert!(offset_of!(IntentBitmapBody, array_guid) == 0);
const _: () = assert!(offset_of!(IntentBitmapBody, epoch) == 16);
const _: () = assert!(offset_of!(IntentBitmapBody, bits) == 24);

/// Specific reason a v2 `IntentBitmap` slot payload failed decoding or encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntentBitmapError {
    /// Payload length was not exact [`INTENT_BITMAP_BODY_LEN`] (`4064`).
    BadPayloadLen(usize),
    /// Header `array_guid` was all zeros.
    ZeroArrayGuid,
    /// `array_guid` did not match the owning array's GUID.
    UnexpectedArrayGuid,
    /// Bitmap slot `epoch` must be strictly positive (`>= 1`).
    ZeroEpoch,
    /// Output slice was shorter than [`INTENT_BITMAP_BODY_LEN`].
    BufferTooSmall,
}

impl fmt::Display for IntentBitmapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IntentBitmapError::BadPayloadLen(n) => {
                write!(
                    f,
                    "unexpected intent bitmap payload length {n} (expected {INTENT_BITMAP_BODY_LEN})"
                )
            }
            IntentBitmapError::ZeroArrayGuid => {
                f.write_str("intent bitmap array_guid must be non-zero")
            }
            IntentBitmapError::UnexpectedArrayGuid => {
                f.write_str("intent bitmap array_guid mismatch")
            }
            IntentBitmapError::ZeroEpoch => f.write_str("intent bitmap epoch must be non-zero"),
            IntentBitmapError::BufferTooSmall => {
                f.write_str("intent bitmap output buffer too small")
            }
        }
    }
}

impl std::error::Error for IntentBitmapError {}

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

/// Byte offset of bitmap `pair`, slot `slot` (0 = A, 1 = B).
const fn bitmap_slot_off(pair: u64, slot: u8) -> u64 {
    bitmap_page_no(pair, slot) * PAGE_SIZE as u64
}

/// Byte range of the flat bitmap covered by bitmap `pair` (the last pair may
/// be short).
fn pair_byte_range(pair: u64, region_count: u64) -> (usize, usize) {
    let start = (pair * PAIR_BYTES) as usize;
    let end = ((pair + 1) * PAIR_BYTES).min(bits_len(region_count) as u64) as usize;
    (start, end)
}

/// Validated domain representation of a v2 `IntentHeader` slot, produced ONLY
/// after verifying the [`SealedFrame`], strict CBOR schema, non-zero
/// `array_guid`/`parity_part_uuid`, positive `epoch`, valid geometry, and
/// optional backing `dev_len`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedIntentHeader {
    pub params: IntentParams,
    pub epoch: u64,
    pub clean_shutdown: bool,
}

impl CborSchema for ParsedIntentHeader {
    type Wire = IntentHeaderWire;
    /// Optional backing device length (`Some(dev.len_bytes())` on `IntentLog::open`
    /// to enforce `dev_len >= device_len_required(region_count)` BEFORE A/B epoch
    /// selection; `None` for single-page ownership inspection).
    type Context = Option<u64>;
    type Error = IntentHeaderError;
    const ROLE: PageRole = PageRole::IntentHeader;
    const MAX_SLOT_BYTES: usize = PAGE_SIZE;

    fn from_wire(h: IntentHeaderWire, dev_len: Option<u64>) -> Result<Self, Self::Error> {
        if h.epoch == 0 {
            return Err(IntentHeaderError::ZeroEpoch);
        }
        let params = IntentParams::new(
            h.array_guid,
            h.parity_part_uuid,
            h.region_size,
            h.region_count,
        )
        .with_epoch(h.parity_epoch);
        let req_len = params
            .validate_geometry()
            .map_err(|_| IntentHeaderError::InvalidParams)?;
        if let Some(len) = dev_len
            && len < req_len
        {
            return Err(IntentHeaderError::DeviceTooSmall);
        }
        Ok(Self {
            params,
            epoch: h.epoch,
            clean_shutdown: h.clean_shutdown,
        })
    }

    fn to_wire(&self) -> Result<IntentHeaderWire, Self::Error> {
        if self.epoch == 0 {
            return Err(IntentHeaderError::ZeroEpoch);
        }
        self.params
            .validate_geometry()
            .map_err(|_| IntentHeaderError::InvalidParams)?;
        Ok(IntentHeaderWire {
            array_guid: self.params.array_uuid,
            parity_part_uuid: self.params.parity_part_uuid,
            epoch: self.epoch,
            region_count: self.params.region_count,
            region_size: self.params.region_size,
            parity_epoch: self.params.parity_epoch,
            clean_shutdown: self.clean_shutdown,
        })
    }
}

impl EpochPayload for ParsedIntentHeader {
    fn epoch(&self) -> u64 {
        self.epoch
    }
}

/// Authenticate and decode one 4 KiB v2 `IntentHeader` page, returning its
/// validated identity and epoch summary. When `dev_len` is `Some(len)`, also
/// enforces `params.device_len_required() <= len` (matching [`IntentLog::open`]).
pub fn decode_intent_header_page(buf: &[u8], dev_len: Option<u64>) -> Option<IntentHeaderSummary> {
    let hdr = SealedFrame::decode_aligned::<ParsedIntentHeader>(buf, dev_len).ok()?;
    Some(IntentHeaderSummary {
        epoch: hdr.epoch,
        array_guid: Guid::from_bytes(*hdr.params.array_uuid()),
        parity_part_uuid: Guid::from_bytes(*hdr.params.parity_part_uuid()),
    })
}

/// Validate, encode, and seal a v2 `IntentHeader` into a 4 KiB page array.
pub fn encode_intent_header_page(
    params: &IntentParams,
    epoch: u64,
    clean_shutdown: bool,
) -> Result<[u8; PAGE_SIZE], FrameError<IntentHeaderError>> {
    let rec = ParsedIntentHeader {
        params: params.clone(),
        epoch,
        clean_shutdown,
    };
    let mut page = [0u8; PAGE_SIZE];
    let written = SealedFrame::encode_into_aligned(&rec, &mut page)?;
    debug_assert_eq!(written, PAGE_SIZE);
    Ok(page)
}

/// Validated domain representation of a v2 `IntentBitmap` slot, bypassing CBOR
/// directly via [`PayloadCodec`] over [`IntentBitmapBody`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedIntentBitmap {
    pub array_guid: [u8; 16],
    pub epoch: u64,
    pub bits: [u8; 4040],
}

impl ParsedIntentBitmap {
    pub(crate) fn from_slice(array_guid: [u8; 16], epoch: u64, src_bits: &[u8]) -> Self {
        let mut bits = [0u8; 4040];
        let n = src_bits.len().min(bits.len());
        bits[..n].copy_from_slice(&src_bits[..n]);
        Self {
            array_guid,
            epoch,
            bits,
        }
    }
}

impl PayloadCodec for ParsedIntentBitmap {
    /// Expected `array_guid` from the validated header slot.
    type Context = [u8; 16];
    type Error = IntentBitmapError;
    const ROLE: PageRole = PageRole::IntentBitmap;
    const MAX_SLOT_BYTES: usize = PAGE_SIZE;

    fn decode_payload(payload: &[u8], expected_array_guid: [u8; 16]) -> Result<Self, Self::Error> {
        if payload.len() != INTENT_BITMAP_BODY_LEN {
            return Err(IntentBitmapError::BadPayloadLen(payload.len()));
        }
        let body =
            IntentBitmapBody::ref_from_bytes(payload).expect("4064-byte align-1 IntentBitmapBody");
        if is_all_zero(&body.array_guid) {
            return Err(IntentBitmapError::ZeroArrayGuid);
        }
        if body.array_guid != expected_array_guid {
            return Err(IntentBitmapError::UnexpectedArrayGuid);
        }
        let epoch = body.epoch.get();
        if epoch == 0 {
            return Err(IntentBitmapError::ZeroEpoch);
        }
        Ok(Self {
            array_guid: body.array_guid,
            epoch,
            bits: body.bits,
        })
    }

    fn encode_payload_into(&self, dst: &mut [u8]) -> Result<usize, Self::Error> {
        if dst.len() < INTENT_BITMAP_BODY_LEN {
            return Err(IntentBitmapError::BufferTooSmall);
        }
        if is_all_zero(&self.array_guid) {
            return Err(IntentBitmapError::ZeroArrayGuid);
        }
        if self.epoch == 0 {
            return Err(IntentBitmapError::ZeroEpoch);
        }
        dst[0..16].copy_from_slice(&self.array_guid);
        dst[16..24].copy_from_slice(&self.epoch.to_le_bytes());
        dst[24..INTENT_BITMAP_BODY_LEN].copy_from_slice(&self.bits);
        Ok(INTENT_BITMAP_BODY_LEN)
    }
}

impl EpochPayload for ParsedIntentBitmap {
    fn epoch(&self) -> u64 {
        self.epoch
    }
}

/// Encode and seal a v2 `IntentBitmap` into a 4 KiB page array.
pub fn encode_intent_bitmap_page(
    array_guid: [u8; 16],
    epoch: u64,
    bits: &[u8],
) -> Result<[u8; PAGE_SIZE], FrameError<IntentBitmapError>> {
    let rec = ParsedIntentBitmap::from_slice(array_guid, epoch, bits);
    let mut page = [0u8; PAGE_SIZE];
    let written = SealedFrame::encode_into_aligned(&rec, &mut page)?;
    debug_assert_eq!(written, PAGE_SIZE);
    Ok(page)
}

/// Authenticate and decode a 4 KiB v2 `IntentBitmap` page, returning
/// `(epoch, bits)`.
pub fn decode_intent_bitmap_page(
    buf: &[u8],
    expected_array_guid: [u8; 16],
) -> Result<(u64, [u8; 4040]), FrameError<IntentBitmapError>> {
    let rec = SealedFrame::decode_aligned::<ParsedIntentBitmap>(buf, expected_array_guid)?;
    Ok((rec.epoch, rec.bits))
}

fn map_ab_write_err<E>(err: AbSlotWriteError<E>) -> IntentError {
    match err {
        AbSlotWriteError::Dev(e) => IntentError::Dev(e),
        AbSlotWriteError::Frame(_) => IntentError::InvalidParams,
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
    /// A/B slot pair tracking the header slots `(offset 0, offset 4096)`.
    header_pair: AbSlot,
    /// A/B slot pair tracking each bitmap pair `(offset (2+2k)*4096, offset (3+2k)*4096)`.
    bitmap_pairs: Vec<AbSlot>,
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

        for (k, k_usize, (slot, byte_off, epoch)) in pair_plans {
            let (start, end) = pair_byte_range(k, rc);
            let mut bm = ParsedIntentBitmap::from_slice(
                params.array_uuid,
                epoch,
                self.bits.byte_slice(start, end),
            );
            for &r in regions {
                if r / REGIONS_PER_PAGE != k {
                    continue;
                }
                let (byte, mask) = bit_index(r);
                let local_byte = byte - start;
                match op {
                    BitOp::Set => bm.bits[local_byte] |= mask,
                    BitOp::Clear => bm.bits[local_byte] &= !mask,
                }
            }
            let mut buf = bufs.get();
            let written = SealedFrame::encode_into_aligned(&bm, buf.as_mut_slice())
                .map_err(|_| IntentError::CorruptHeader)?;
            debug_assert_eq!(written, PAGE_SIZE);
            jobs.push((byte_off, buf));
            pair_updates.push((k_usize, slot, epoch));
        }

        let header_update = if let Some((slot, byte_off, epoch)) = header_plan {
            let hdr = ParsedIntentHeader {
                params: params.clone(),
                epoch,
                clean_shutdown: false,
            };
            let mut buf = bufs.get();
            let written = SealedFrame::encode_into_aligned(&hdr, buf.as_mut_slice())
                .map_err(|_| IntentError::CorruptHeader)?;
            debug_assert_eq!(written, PAGE_SIZE);
            jobs.push((byte_off, buf));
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
    header_pair: AbSlot,
    bitmap_pairs: Vec<AbSlot>,
    invalid_pairs: u64,
}

/// Read one device's full log image: newest valid header slot (validated in
/// full — including strict CBOR, non-zero UUIDs, geometry, and `dev_len` —
/// inside `ParsedIntentHeader::from_wire` BEFORE A/B epoch selection), then
/// every bitmap pair (newest valid slot; both-invalid → all-dirty).
/// `Ok(None)` means "no valid header" (torn/blank/corrupt — the caller decides
/// whether to recreate all-dirty); `Err` is a real device error.
async fn read_image<D: BlockDev>(dev: &D) -> Result<Option<IntentImage>, IntentError> {
    let Some((header_pair, hdr)) =
        AbSlot::open::<ParsedIntentHeader, D>(dev, 0, PAGE_SIZE as u64, Some(dev.len_bytes()))
            .await?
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
        let off_a = bitmap_slot_off(k, 0);
        let off_b = bitmap_slot_off(k, 1);
        let (start, end) = pair_byte_range(k, region_count);
        match AbSlot::open::<ParsedIntentBitmap, D>(dev, off_a, off_b, array_uuid).await? {
            Some((pair, page)) => {
                bitmap_pairs.push(pair);
                let n = end - start;
                bits[start..end].copy_from_slice(&page.bits[..n]);
            }
            None => {
                // Both slots invalid: conservatively all-dirty. Initialize live=1,
                // epoch=0 so the next write targets slot 0 at epoch 1.
                invalid_pairs += 1;
                bitmap_pairs.push(AbSlot::new(off_a, off_b, PAGE_SIZE as u32, 1, 0));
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
        let header_pair =
            AbSlot::init_both_unflushed(&dev, 0, PAGE_SIZE as u64, |epoch| ParsedIntentHeader {
                params: params.clone(),
                epoch,
                clean_shutdown,
            })
            .await
            .map_err(map_ab_write_err)?;

        let np = num_pairs(params.region_count);
        let np_usize = usize::try_from(np).map_err(|_| IntentError::InvalidParams)?;
        let mut bitmap_pairs = Vec::with_capacity(np_usize);
        for k in 0..np {
            let (start, end) = pair_byte_range(k, params.region_count);
            let slice = bits.byte_slice(start, end);
            let pair = AbSlot::init_both_unflushed(
                &dev,
                bitmap_slot_off(k, 0),
                bitmap_slot_off(k, 1),
                |epoch| ParsedIntentBitmap::from_slice(params.array_uuid, epoch, slice),
            )
            .await
            .map_err(map_ab_write_err)?;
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
                let (slot, byte_off, epoch) = st
                    .header_pair
                    .next_write_slot()
                    .ok_or(IntentError::CorruptHeader)?;
                let hdr = ParsedIntentHeader {
                    params: self.params.clone(),
                    epoch,
                    clean_shutdown: true,
                };
                let mut buf = bufs.get();
                let written = SealedFrame::encode_into_aligned(&hdr, buf.as_mut_slice())
                    .map_err(|_| IntentError::CorruptHeader)?;
                debug_assert_eq!(written, PAGE_SIZE);
                Ok(Some((vec![(byte_off, buf)], (slot, epoch))))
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
    /// `AbSlot` live-slot/epoch pointers, clean flag, counters). On any write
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
        for (byte_off, buf) in &jobs.jobs {
            self.dev.write_at(*byte_off, buf).await?;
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
    use crate::format::cbor::encode_to_vec;
    use crate::format::sealed::seal_raw_aligned;
    use crate::test_support::{MemDev, block_on};

    const UUID: [u8; 16] = [0x5a; 16];
    const PARITY_UUID: [u8; 16] = [0x7c; 16];

    #[test]
    fn geometry_constants() {
        assert_eq!(REGIONS_PER_PAGE, 32_320);
        assert_eq!(PAIR_BYTES, 4040);
        assert_eq!(size_of::<IntentBitmapBody>(), INTENT_BITMAP_BODY_LEN);
        assert_eq!(INTENT_BITMAP_BODY_LEN, 4064);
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
    fn header_cbor_and_raw_bitmap_roundtrip_unknown_fields_and_bit_flips() {
        let params = IntentParams::new(UUID, PARITY_UUID, 64 * 1024 * 1024, 12345)
            .with_epoch(0x0123_4567_89AB_CDEF);
        let dev_len = params.device_len_required();
        let bytes = encode_intent_header_page(&params, 7, false).unwrap();

        let parsed =
            SealedFrame::decode_aligned::<ParsedIntentHeader>(&bytes, Some(dev_len)).unwrap();
        assert_eq!(parsed.epoch(), 7);
        assert_eq!(parsed.params, params);
        assert!(!parsed.clean_shutdown);
        assert_eq!(
            decode_intent_header_page(&bytes, Some(dev_len)),
            Some(IntentHeaderSummary {
                epoch: 7,
                array_guid: Guid::from_bytes(UUID),
                parity_part_uuid: Guid::from_bytes(PARITY_UUID),
            })
        );
        assert!(decode_intent_header_page(&bytes, Some(dev_len - 1)).is_none());
        assert_eq!(
            decode_intent_header_page(&bytes, None),
            Some(IntentHeaderSummary {
                epoch: 7,
                array_guid: Guid::from_bytes(UUID),
                parity_part_uuid: Guid::from_bytes(PARITY_UUID),
            })
        );

        // Single bit flip anywhere across all 4096 bytes of IntentHeader fails.
        for pos in 0..PAGE_SIZE {
            for bit in 0..8u8 {
                let mut mutated = bytes;
                mutated[pos] ^= 1u8 << bit;
                assert!(
                    SealedFrame::decode_aligned::<ParsedIntentHeader>(&mutated, Some(dev_len))
                        .is_err(),
                    "header bit flip at byte {pos} bit {bit} must fail"
                );
            }
        }

        // Unknown CBOR field on IntentHeader is rejected.
        let plen = SealedFrame::inspect_header::<ParsedIntentHeader>(&bytes).unwrap();
        let cbor_slice = &bytes[SEALED_HEADER_LEN..SEALED_HEADER_LEN + plen];
        let mut val: ciborium::Value = ciborium::from_reader(cbor_slice).unwrap();
        val.as_map_mut().unwrap().push((
            ciborium::Value::Text("unexpected_field".into()),
            ciborium::Value::Integer(1.into()),
        ));
        let bad_unknown = seal_raw_aligned(PageRole::IntentHeader, &encode_to_vec(&val).unwrap());
        assert!(matches!(
            SealedFrame::decode_aligned::<ParsedIntentHeader>(&bad_unknown, Some(dev_len)),
            Err(FrameError::Payload(IntentHeaderError::Cbor(
                CborError::Decode(_)
            )))
        ));

        // Trailing CBOR byte inside sealed payload is rejected.
        let mut trailing = cbor_slice.to_vec();
        trailing.push(0x00);
        let bad_trailing = seal_raw_aligned(PageRole::IntentHeader, &trailing);
        assert_eq!(
            SealedFrame::decode_aligned::<ParsedIntentHeader>(&bad_trailing, Some(dev_len)),
            Err(FrameError::Payload(IntentHeaderError::Cbor(
                CborError::TrailingBytes
            )))
        );

        // Oversize region_count for dev_len is rejected.
        assert_eq!(
            SealedFrame::decode_aligned::<ParsedIntentHeader>(&bytes, Some(dev_len - 1)),
            Err(FrameError::Payload(IntentHeaderError::DeviceTooSmall))
        );

        // Raw IntentBitmap roundtrip, single bit flips, wrong array_guid, bad payload_len.
        let bm_bytes = encode_intent_bitmap_page(UUID, 9, &[0b1010_0101, 0xFF]).unwrap();
        let (ep, bits) = decode_intent_bitmap_page(&bm_bytes, UUID).unwrap();
        assert_eq!(ep, 9);
        assert_eq!(&bits[..2], &[0b1010_0101, 0xFF]);

        for pos in 0..PAGE_SIZE {
            for bit in 0..8u8 {
                let mut mutated = bm_bytes;
                mutated[pos] ^= 1u8 << bit;
                assert!(
                    decode_intent_bitmap_page(&mutated, UUID).is_err(),
                    "bitmap bit flip at byte {pos} bit {bit} must fail"
                );
            }
        }

        let mut other_uuid = UUID;
        other_uuid[0] ^= 1;
        assert_eq!(
            decode_intent_bitmap_page(&bm_bytes, other_uuid),
            Err(FrameError::Payload(IntentBitmapError::UnexpectedArrayGuid))
        );

        let short_bm = seal_raw_aligned(PageRole::IntentBitmap, &[0u8; 64]);
        assert_eq!(
            decode_intent_bitmap_page(&short_bm, UUID),
            Err(FrameError::Payload(IntentBitmapError::BadPayloadLen(64)))
        );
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
        let max_len = checked_device_len_required(u64::MAX).expect("exact u64 length");
        assert_eq!(device_len_required(u64::MAX), max_len);
        assert!(max_len > (1u64 << 60));
        assert_eq!(checked_device_len_required(1), Some(4 * PAGE_SIZE as u64));
    }

    #[test]
    fn create_rejects_invalid_params_and_flush_failure_does_not_commit() {
        let dev_len = device_len_required(4) as usize;
        let bad_rs = IntentParams::new(UUID, PARITY_UUID, 12288, 4);
        assert!(matches!(
            block_on(IntentLog::create(MemDev::new(dev_len), bad_rs)).err(),
            Some(IntentError::InvalidParams)
        ));
        let zero_array = IntentParams::new([0u8; 16], PARITY_UUID, 4096, 4);
        assert!(matches!(
            block_on(IntentLog::create(MemDev::new(dev_len), zero_array)).err(),
            Some(IntentError::InvalidParams)
        ));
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
    fn open_falls_back_to_intact_slot_a_when_higher_epoch_slot_b_fails_validation() {
        let params = IntentParams::new(UUID, PARITY_UUID, 4096, 16).with_epoch(3);
        let dev = MemDev::new(device_len_required(16) as usize);
        let log = block_on(IntentLog::create(dev.clone(), params.clone())).unwrap();
        block_on(log.mark_dirty(2..3)).unwrap();
        assert_eq!(log.state.borrow().header_pair.live_slot(), 0);
        assert_eq!(log.state.borrow().header_pair.epoch(), 3);
        drop(log);

        let seal_wire = |w: IntentHeaderWire| -> Vec<u8> {
            seal_raw_aligned(PageRole::IntentHeader, &encode_to_vec(&w).unwrap())
        };
        let base_wire = IntentHeaderWire {
            array_guid: UUID,
            parity_part_uuid: PARITY_UUID,
            epoch: 99,
            region_count: 16,
            region_size: 4096,
            parity_epoch: 3,
            clean_shutdown: true,
        };
        let hostile_slot_b_variants: Vec<(&str, Vec<u8>)> = vec![
            (
                "zero region_count",
                seal_wire(IntentHeaderWire {
                    region_count: 0,
                    ..base_wire
                }),
            ),
            (
                "non-power-of-two region_size",
                seal_wire(IntentHeaderWire {
                    region_size: 12288,
                    ..base_wire
                }),
            ),
            (
                "overflowing region_count * region_size",
                seal_wire(IntentHeaderWire {
                    region_count: u64::MAX,
                    region_size: 4096,
                    ..base_wire
                }),
            ),
            (
                "oversize region_count for dev_len",
                seal_wire(IntentHeaderWire {
                    region_count: REGIONS_PER_PAGE * 4,
                    ..base_wire
                }),
            ),
            (
                "zero array_guid",
                seal_wire(IntentHeaderWire {
                    array_guid: [0u8; 16],
                    ..base_wire
                }),
            ),
            (
                "zero parity_part_uuid",
                seal_wire(IntentHeaderWire {
                    parity_part_uuid: [0u8; 16],
                    ..base_wire
                }),
            ),
            ("unknown CBOR field", {
                let mut v: ciborium::Value =
                    ciborium::from_reader(encode_to_vec(&base_wire).unwrap().as_slice()).unwrap();
                v.as_map_mut().unwrap().push((
                    ciborium::Value::Text("extra".into()),
                    ciborium::Value::Bool(true),
                ));
                seal_raw_aligned(PageRole::IntentHeader, &encode_to_vec(&v).unwrap())
            }),
        ];

        for (label, bad_b) in hostile_slot_b_variants {
            dev.data.borrow_mut()[PAGE_SIZE..2 * PAGE_SIZE].copy_from_slice(&bad_b);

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

        // Higher-epoch validly-sealed bitmap Slot B with wrong array_guid falls back to Slot A.
        let mut wrong_guid = UUID;
        wrong_guid[0] ^= 0xFF;
        let bad_bm = encode_intent_bitmap_page(wrong_guid, 99, &[]).unwrap();
        dev.data.borrow_mut()[3 * PAGE_SIZE..4 * PAGE_SIZE].copy_from_slice(&bad_bm);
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
        let bad_bm = encode_intent_bitmap_page(wrong_guid, 99, &[0xFF; 8]).unwrap();
        dev.data.borrow_mut()[3 * PAGE_SIZE..4 * PAGE_SIZE].copy_from_slice(&bad_bm);

        let opened = block_on(IntentLog::open(dev)).unwrap();
        assert_eq!(opened.stats().invalid_page_pairs_seen, 1);
        assert_eq!(
            opened.dirty_regions(),
            (REGIONS_PER_PAGE..rc).collect::<Vec<_>>()
        );
        // Pair 1 was initialized to live_slot=1, epoch=0 -> next write targets slot 0 (byte off 4*4096) at epoch 1.
        assert_eq!(
            opened.state.borrow().bitmap_pairs[1].next_write_slot(),
            Some((0, 4 * PAGE_SIZE as u64, 1))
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

        block_on(log.mark_dirty(0..1)).unwrap();
        assert!(!log.was_clean_shutdown());
        assert!(log.is_dirty(0));
        assert!(log.has_dirty_regions());

        assert_eq!(
            block_on(log.set_clean_shutdown()),
            Err(IntentError::DirtyRegionsPresent)
        );

        block_on(log.clear_dirty(&[0])).unwrap();
        assert!(!log.has_dirty_regions());
        block_on(log.set_clean_shutdown()).unwrap();
        assert!(log.was_clean_shutdown());
        block_on(log.mark_dirty(1..2)).unwrap();
        assert!(!log.was_clean_shutdown());
        drop(log);

        // Non-zero byte in zero-padding tail of higher-epoch Slot B falls back to Slot A.
        let valid_a = encode_intent_header_page(&params, 1, false).unwrap();
        let mut bad_pad_b = encode_intent_header_page(&params, 99, true).unwrap();
        bad_pad_b[PAGE_SIZE - 1] = 0x01;

        let d = MemDev::new(device_len_required(rc) as usize);
        {
            let mut b = d.data.borrow_mut();
            b[0..PAGE_SIZE].copy_from_slice(&valid_a);
            b[PAGE_SIZE..2 * PAGE_SIZE].copy_from_slice(&bad_pad_b);
        }
        let opened = block_on(IntentLog::open(d)).expect("intact slot A fallback");
        assert_eq!(opened.params(), &params);
        assert!(!opened.was_clean_shutdown());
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

    #[test]
    fn golden_v2_intent_header_and_bitmap_bytes_are_stable() {
        const EXPECTED_HDR_HEX: &str = concat!(
            "46455252414944000200020082000000dd362151f4f626332d27c01772a6d032",
            "a76a61727261795f677569645011111111111111111111111111111111707061",
            "726974795f706172745f75756964502222222222222222222222222222222265",
            "65706f6368056c726567696f6e5f636f756e7418406b726567696f6e5f73697a",
            "651940006c7061726974795f65706f6368036e636c65616e5f73687574646f77",
            "6ef5",
        );
        const EXPECTED_BM_PREFIX_HEX: &str = concat!(
            "464552524149440002000300e00f0000417ff8b9814680beee6e62e8bb2cfad9",
            "111111111111111111111111111111110900000000000000a53c0000",
        );

        let params = IntentParams::new([0x11; 16], [0x22; 16], 16384, 64).with_epoch(3);
        let hdr = encode_intent_header_page(&params, 5, true).unwrap();
        let plen = SealedFrame::inspect_header::<ParsedIntentHeader>(&hdr).unwrap();
        let hdr_used = &hdr[..SEALED_HEADER_LEN + plen];
        assert!(hdr[SEALED_HEADER_LEN + plen..].iter().all(|&b| b == 0));
        let hdr_hex: String = hdr_used.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hdr_hex, EXPECTED_HDR_HEX);

        let parsed_hdr = SealedFrame::decode_aligned::<ParsedIntentHeader>(
            &hdr,
            Some(params.device_len_required()),
        )
        .unwrap();
        assert_eq!(parsed_hdr.params, params);
        assert_eq!(parsed_hdr.epoch, 5);
        assert!(parsed_hdr.clean_shutdown);

        let bm = encode_intent_bitmap_page([0x11; 16], 9, &[0xA5, 0x3C]).unwrap();
        let bm_prefix_hex: String = bm[..60].iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(bm_prefix_hex, EXPECTED_BM_PREFIX_HEX);
        assert!(bm[58..].iter().all(|&b| b == 0));

        let (ep, bits) = decode_intent_bitmap_page(&bm, [0x11; 16]).unwrap();
        assert_eq!(ep, 9);
        assert_eq!(&bits[..2], &[0xA5, 0x3C]);
        assert!(bits[2..].iter().all(|&b| b == 0));
    }
}
