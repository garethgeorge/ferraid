//! The mdraid-style write-intent log: a durable dirty-region bitmap over the
//! array's positional offset space.
//!
//! # On-device layout (v2 `FERRAID\0`, `4 KiB` contiguous A/B pairs)
//!
//! ```text
//! page 0   header slot A (CBOR IntentHeaderDoc)  \ A/B pair (`AbLayout::single_page(0)`)
//! page 1   header slot B (CBOR IntentHeaderDoc)  /
//! page 2   bitmap pair 0 slot A (raw zerocopy)   ┐ pair k at `(2 + 2k) * 4 KiB`,
//! page 3   bitmap pair 0 slot B (raw zerocopy)   │ 4040 B = 32,320 regions per page
//!  ...                                           ┘
//! ```
//!
//! Every page is a 4 KiB v2 [`SealedFrame`] managed via [`AbSlot`]. Header pages
//! use `Cbor<IntentHeaderDoc>`; bitmap pages use raw `zerocopy`
//! [`IntentBitmapCodec`] (`4,064 B` body = `array_guid[16] + epoch: U64 +
//! bits[4040]`) sealed directly into pooled `AlignedBuf`s (`0` codec allocs).
//!
//! # Mark-durability contract
//!
//! A region's RAM bit is set strictly **after** `dev.flush()` succeeds, and
//! every persist batch is serialized behind `persist_lock: AsyncMutex`.
//! Re-marking an already-durable-dirty region elides outside `persist_lock`
//! with zero I/O. Never hold a `RefCell` borrow across an `await`.

use core::mem::{align_of, size_of};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::io;
use std::ops::Range;

use serde::{Deserialize, Serialize};
use zerocopy::little_endian::U64;
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use crate::bitset::{Bitset, bit_index};
use crate::blockdev::{AlignedBuf, BlockDev, BufPool, DevError};
use crate::format::ab_slot::{AbLayout, AbSlot, AbSlotWriteError, Slot};
use crate::format::sealed::{
    Cbor, Codec, PAGE_SIZE, PageRole, SEALED_HEADER_LEN, SealedFrame, is_all_zero,
};
use crate::meta::{PayloadPartUuid, PoolGuid};
use crate::sync::AsyncMutex;

/// Bitmap bytes covered by one [`IntentBitmapBody`].
const PAIR_BYTES: u64 = 4040;

/// Regions covered by one bitmap page (`PAIR_BYTES * 8 = 32_320`).
pub const REGIONS_PER_PAGE: u64 = PAIR_BYTES * 8;

/// Contiguous `4 KiB` A/B layout for the intent header pair (pages 0 & 1).
pub const INTENT_HEADER_LAYOUT: AbLayout = AbLayout::single_page(PageRole::IntentHeader, 0);

/// Frozen v2 CBOR storage DTO for an intent header page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct IntentHeaderDoc {
    array_guid: PoolGuid,
    epoch: u64,
    clean_shutdown: bool,
    region_count: u64,
    region_size: u64,
    parity_epoch: u64,
    parity_part_uuid: PayloadPartUuid,
}

impl IntentHeaderDoc {
    fn try_from_params(
        params: &IntentParams,
        epoch: u64,
        clean_shutdown: bool,
    ) -> Result<Self, IntentError> {
        let array_guid =
            PoolGuid::from_bytes(params.array_uuid).map_err(|_| IntentError::InvalidParams)?;
        let parity_part_uuid = PayloadPartUuid::from_bytes(params.parity_part_uuid)
            .map_err(|_| IntentError::InvalidParams)?;
        Ok(Self {
            array_guid,
            epoch,
            clean_shutdown,
            region_count: params.region_count,
            region_size: params.region_size,
            parity_epoch: params.parity_epoch,
            parity_part_uuid,
        })
    }
}

/// Raw `zerocopy` `4,064 B` payload body of a v2 intent bitmap page
/// (`4,064 + 32 B SealedHeader = 4,096 B`).
#[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct IntentBitmapBody {
    pub array_guid: [u8; 16],
    pub epoch: U64,
    pub bits: [u8; 4040],
}

const _: () = assert!(size_of::<IntentBitmapBody>() == PAGE_SIZE - SEALED_HEADER_LEN);
const _: () = assert!(align_of::<IntentBitmapBody>() == 1);

impl IntentBitmapBody {
    /// Construct a bitmap body copying `src_bits` (zero-padded to 4040 bytes).
    pub fn new(array_guid: [u8; 16], epoch: u64, src_bits: &[u8]) -> Self {
        let mut bits = [0u8; 4040];
        let n = src_bits.len().min(bits.len());
        bits[..n].copy_from_slice(&src_bits[..n]);
        Self {
            array_guid,
            epoch: U64::new(epoch),
            bits,
        }
    }
}

/// Zero-allocation raw `zerocopy` [`Codec`] for [`IntentBitmapBody`].
pub struct IntentBitmapCodec;

impl Codec for IntentBitmapCodec {
    type Value = IntentBitmapBody;
    type Error = ();

    fn encode<W: io::Write>(val: &IntentBitmapBody, w: &mut W) -> Result<(), ()> {
        w.write_all(val.as_bytes()).map_err(|_| ())
    }

    fn decode(payload: &[u8]) -> Result<IntentBitmapBody, ()> {
        IntentBitmapBody::read_from_bytes(payload).map_err(|_| ())
    }
}

const fn num_pairs(region_count: u64) -> u64 {
    region_count.div_ceil(REGIONS_PER_PAGE)
}

const fn bits_len(region_count: u64) -> usize {
    region_count.div_ceil(8) as usize
}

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

fn bitmap_layout(pair: u64) -> Option<AbLayout> {
    let base_page = pair.checked_mul(2)?.checked_add(2)?;
    let base_off = base_page.checked_mul(PAGE_SIZE as u64)?;
    base_off.checked_add(2 * PAGE_SIZE as u64)?;
    Some(AbLayout::single_page(PageRole::IntentBitmap, base_off))
}

fn pair_byte_range(pair: u64, region_count: u64) -> (usize, usize) {
    let start = (pair * PAIR_BYTES) as usize;
    let end = ((pair + 1) * PAIR_BYTES).min(bits_len(region_count) as u64) as usize;
    (start, end)
}

/// Validated domain representation of an intent header page, produced ONLY
/// after verifying v2 framing, XXH3-128, zero padding, CBOR schema, non-zero
/// GUIDs, geometry, and backing `dev_len`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedIntentHeader {
    pub params: IntentParams,
    pub epoch: u64,
    pub clean_shutdown: bool,
}

impl ParsedIntentHeader {
    fn try_from_doc(doc: IntentHeaderDoc, dev_len: u64) -> Result<Self, ()> {
        if doc.epoch == 0 {
            return Err(());
        }
        let params = IntentParams::new(
            *doc.array_guid.as_bytes(),
            *doc.parity_part_uuid.as_bytes(),
            doc.region_size,
            doc.region_count,
        )
        .with_epoch(doc.parity_epoch);
        let req_len = params.validate_geometry().map_err(|_| ())?;
        if dev_len < req_len {
            return Err(());
        }
        Ok(Self {
            params,
            epoch: doc.epoch,
            clean_shutdown: doc.clean_shutdown,
        })
    }
}

/// Verify and decode a single 4 KiB v2 intent header page against `dev_len`.
pub fn decode_intent_header_page(buf: &[u8], dev_len: u64) -> Option<ParsedIntentHeader> {
    let doc = SealedFrame::decode_aligned::<Cbor<IntentHeaderDoc>>(
        PageRole::IntentHeader,
        buf,
        PAGE_SIZE,
    )
    .ok()?;
    ParsedIntentHeader::try_from_doc(doc, dev_len).ok()
}

/// Encode a single 4 KiB v2 intent header page.
pub fn encode_intent_header_page(
    params: &IntentParams,
    epoch: u64,
    clean_shutdown: bool,
) -> Result<AlignedBuf, IntentError> {
    if epoch == 0 {
        return Err(IntentError::InvalidParams);
    }
    params.validate_geometry()?;
    let doc = IntentHeaderDoc::try_from_params(params, epoch, clean_shutdown)?;
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    SealedFrame::encode_into_aligned::<Cbor<IntentHeaderDoc>>(
        PageRole::IntentHeader,
        &doc,
        buf.as_mut_slice(),
    )
    .map_err(|_| IntentError::CorruptHeader)?;
    Ok(buf)
}

fn validate_bitmap(
    raw: IntentBitmapBody,
    expected_array_guid: [u8; 16],
) -> Result<(u64, IntentBitmapBody), ()> {
    let epoch = raw.epoch.get();
    if epoch == 0 || is_all_zero(&raw.array_guid) || raw.array_guid != expected_array_guid {
        return Err(());
    }
    Ok((epoch, raw))
}

/// Verify and decode a single 4 KiB v2 intent bitmap page for `expected_array_guid`.
pub fn decode_intent_bitmap_page(
    buf: &[u8],
    expected_array_guid: [u8; 16],
) -> Option<IntentBitmapBody> {
    let raw =
        SealedFrame::decode_aligned::<IntentBitmapCodec>(PageRole::IntentBitmap, buf, PAGE_SIZE)
            .ok()?;
    validate_bitmap(raw, expected_array_guid)
        .ok()
        .map(|(_, b)| b)
}

/// Encode a single 4 KiB v2 intent bitmap page.
pub fn encode_intent_bitmap_page(array_guid: [u8; 16], epoch: u64, src_bits: &[u8]) -> AlignedBuf {
    let body = IntentBitmapBody::new(array_guid, epoch, src_bits);
    let mut buf = AlignedBuf::new(PAGE_SIZE);
    SealedFrame::encode_into_aligned::<IntentBitmapCodec>(
        PageRole::IntentBitmap,
        &body,
        buf.as_mut_slice(),
    )
    .expect("IntentBitmapBody fits in 4 KiB page");
    buf
}

/// Geometry and member identity persisted in an intent log header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntentParams {
    array_uuid: [u8; 16],
    parity_part_uuid: [u8; 16],
    region_size: u64,
    region_count: u64,
    parity_epoch: u64,
}

impl IntentParams {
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

    pub fn with_epoch(mut self, epoch: u64) -> Self {
        self.parity_epoch = epoch;
        self
    }

    pub fn array_uuid(&self) -> &[u8; 16] {
        &self.array_uuid
    }

    pub fn parity_part_uuid(&self) -> &[u8; 16] {
        &self.parity_part_uuid
    }

    pub fn region_size(&self) -> u64 {
        self.region_size
    }

    pub fn region_count(&self) -> u64 {
        self.region_count
    }

    pub fn parity_epoch(&self) -> u64 {
        self.parity_epoch
    }

    pub fn device_len_required(&self) -> u64 {
        device_len_required(self.region_count)
    }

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

    /// Whether these persisted parameters match `expected` (including
    /// `parity_epoch` unless `canary-stale-parity-epoch` is enabled).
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
    Dev(DevError),
    NoValidHeader,
    CorruptHeader,
    DeviceTooSmall,
    InvalidParams,
    RegionOutOfRange { region: u64 },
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
            IntentError::RegionOutOfRange { region } => write!(f, "region {region} out of range"),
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

fn map_ab_err<E>(err: AbSlotWriteError<E>) -> IntentError {
    match err {
        AbSlotWriteError::DevWrite(e) | AbSlotWriteError::DevFlush(e) => IntentError::Dev(e),
        AbSlotWriteError::DeviceTooSmall { .. } => IntentError::DeviceTooSmall,
        AbSlotWriteError::Frame(_) => IntentError::CorruptHeader,
    }
}

/// Snapshot of intent-log activity counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntentStats {
    pub dirty_count: u64,
    pub invalid_page_pairs_seen: u64,
    pub marks_persisted: u64,
    pub marks_elided: u64,
}

#[derive(Clone, Copy)]
enum BitOp {
    Set,
    Clear,
}

struct PersistJobGuard<'a> {
    pool: &'a RefCell<BufPool>,
    jobs: Vec<(u64, AlignedBuf)>,
}

impl Drop for PersistJobGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut pool) = self.pool.try_borrow_mut() {
            for (_, buf) in self.jobs.drain(..) {
                pool.put(buf);
            }
        }
    }
}

struct State {
    bits: Bitset,
    clean_shutdown: bool,
    header_pair: AbSlot,
    bitmap_pairs: Vec<AbSlot>,
    invalid_page_pairs_seen: u64,
    marks_persisted: u64,
    marks_elided: u64,
}

type PlannedJobs = (
    Vec<(u64, AlignedBuf)>,
    Vec<(usize, Slot, u64)>,
    Option<(Slot, u64)>,
);

impl State {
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

        for (k, k_usize, (slot, slot_off, epoch)) in pair_plans {
            let (start, end) = pair_byte_range(k, rc);
            let mut body =
                IntentBitmapBody::new(params.array_uuid, epoch, self.bits.byte_slice(start, end));
            for &r in regions {
                if r / REGIONS_PER_PAGE != k {
                    continue;
                }
                let (byte, mask) = bit_index(r);
                let local_byte = byte - start;
                match op {
                    BitOp::Set => body.bits[local_byte] |= mask,
                    BitOp::Clear => body.bits[local_byte] &= !mask,
                }
            }
            let mut buf = bufs.get();
            SealedFrame::encode_into_aligned::<IntentBitmapCodec>(
                PageRole::IntentBitmap,
                &body,
                buf.as_mut_slice(),
            )
            .map_err(|_| IntentError::CorruptHeader)?;
            jobs.push((slot_off, buf));
            pair_updates.push((k_usize, slot, epoch));
        }

        let header_update = if let Some((slot, slot_off, epoch)) = header_plan {
            let doc = IntentHeaderDoc::try_from_params(params, epoch, false)?;
            let mut buf = bufs.get();
            SealedFrame::encode_into_aligned::<Cbor<IntentHeaderDoc>>(
                PageRole::IntentHeader,
                &doc,
                buf.as_mut_slice(),
            )
            .map_err(|_| IntentError::CorruptHeader)?;
            jobs.push((slot_off, buf));
            Some((slot, epoch))
        } else {
            None
        };

        Ok((jobs, pair_updates, header_update))
    }
}

struct IntentImage {
    params: IntentParams,
    clean_shutdown: bool,
    bits: Vec<u8>,
    header_pair: AbSlot,
    bitmap_pairs: Vec<AbSlot>,
    invalid_pairs: u64,
}

async fn read_image<D: BlockDev>(dev: &D) -> Result<Option<IntentImage>, IntentError> {
    let dev_len = dev.len_bytes();
    let Some((header_pair, hdr)) =
        AbSlot::open::<Cbor<IntentHeaderDoc>, _, _, D>(dev, INTENT_HEADER_LAYOUT, |doc| {
            ParsedIntentHeader::try_from_doc(doc, dev_len).map(|h| (h.epoch, h))
        })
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
        let layout = bitmap_layout(k).ok_or(IntentError::CorruptHeader)?;
        let (start, end) = pair_byte_range(k, region_count);
        match AbSlot::open::<IntentBitmapCodec, _, _, D>(dev, layout, |raw| {
            validate_bitmap(raw, array_uuid)
        })
        .await?
        {
            Some((pair, body)) => {
                bitmap_pairs.push(pair);
                let n = end - start;
                bits[start..end].copy_from_slice(&body.bits[..n]);
            }
            None => {
                invalid_pairs += 1;
                bitmap_pairs.push(AbSlot::new(layout, Slot::B, 0));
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
    persist_lock: AsyncMutex,
    bufs: RefCell<BufPool>,
}

impl<D: BlockDev> IntentLog<D> {
    /// Format a fresh all-clean log with `clean_shutdown = true`.
    pub async fn create(dev: D, params: IntentParams) -> Result<Self, IntentError> {
        Self::create_with_dirty_regions(dev, params, std::iter::empty()).await
    }

    /// Format a fresh log initialized with `dirty_regions` in a single flush.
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
        // Validate GUIDs once before writing.
        let _ = IntentHeaderDoc::try_from_params(&params, 1, clean_shutdown)?;
        let header_pair = AbSlot::init_both_unflushed::<Cbor<IntentHeaderDoc>, D>(
            &dev,
            INTENT_HEADER_LAYOUT,
            |ep| {
                IntentHeaderDoc::try_from_params(&params, ep, clean_shutdown)
                    .expect("params validated above")
            },
        )
        .await
        .map_err(map_ab_err)?;

        let np = num_pairs(params.region_count);
        let np_usize = usize::try_from(np).map_err(|_| IntentError::InvalidParams)?;
        let mut bitmap_pairs = Vec::with_capacity(np_usize);
        for k in 0..np {
            let layout = bitmap_layout(k).ok_or(IntentError::InvalidParams)?;
            let (start, end) = pair_byte_range(k, params.region_count);
            let slice = bits.byte_slice(start, end);
            let pair = AbSlot::init_both_unflushed::<IntentBitmapCodec, D>(&dev, layout, |ep| {
                IntentBitmapBody::new(params.array_uuid, ep, slice)
            })
            .await
            .map_err(map_ab_err)?;
            bitmap_pairs.push(pair);
        }
        dev.flush().await?;

        Ok(Self {
            dev,
            params,
            state: RefCell::new(State {
                bits,
                clean_shutdown,
                header_pair,
                bitmap_pairs,
                invalid_page_pairs_seen: 0,
                marks_persisted: 0,
                marks_elided: 0,
            }),
            persist_lock: AsyncMutex::new(),
            bufs: RefCell::new(BufPool::new(PAGE_SIZE, 0)),
        })
    }

    /// Open an existing log (missing/corrupt header returns `NoValidHeader`).
    pub async fn open(dev: D) -> Result<Self, IntentError> {
        check_alignment(&dev)?;
        let img = read_image(&dev).await?.ok_or(IntentError::NoValidHeader)?;
        let region_count = img.params.region_count();
        Ok(Self {
            dev,
            params: img.params,
            state: RefCell::new(State {
                bits: Bitset::from_bytes(region_count, &img.bits),
                clean_shutdown: img.clean_shutdown,
                header_pair: img.header_pair,
                bitmap_pairs: img.bitmap_pairs,
                invalid_page_pairs_seen: img.invalid_pairs,
                marks_persisted: 0,
                marks_elided: 0,
            }),
            persist_lock: AsyncMutex::new(),
            bufs: RefCell::new(BufPool::new(PAGE_SIZE, 0)),
        })
    }

    pub(crate) fn map_dev<M2: BlockDev>(self, f: impl FnOnce(D) -> M2) -> IntentLog<M2> {
        IntentLog {
            dev: f(self.dev),
            params: self.params,
            state: self.state,
            persist_lock: self.persist_lock,
            bufs: self.bufs,
        }
    }

    pub fn params(&self) -> &IntentParams {
        &self.params
    }

    pub fn was_clean_shutdown(&self) -> bool {
        self.state.borrow().clean_shutdown
    }

    pub fn is_dirty(&self, region: u64) -> bool {
        self.state.borrow().bits.get(region)
    }

    pub(crate) fn has_dirty_regions(&self) -> bool {
        !self.state.borrow().bits.is_empty()
    }

    pub fn dirty_regions(&self) -> Vec<u64> {
        self.state.borrow().bits.ones().collect()
    }

    pub(crate) fn union_dirty_into(&self, acc: &mut Bitset) {
        acc.union_with(&self.state.borrow().bits);
    }

    pub fn stats(&self) -> IntentStats {
        let st = self.state.borrow();
        IntentStats {
            dirty_count: st.bits.count_ones(),
            invalid_page_pairs_seen: st.invalid_page_pairs_seen,
            marks_persisted: st.marks_persisted,
            marks_elided: st.marks_elided,
        }
    }

    /// Durably mark `[regions.start, regions.end)` dirty.
    pub async fn mark_dirty(&self, regions: Range<u64>) -> Result<(), IntentError> {
        if regions.start >= regions.end {
            return Ok(());
        }
        if regions.end > self.params.region_count {
            return Err(IntentError::RegionOutOfRange {
                region: regions.end - 1,
            });
        }
        {
            let mut st = self.state.borrow_mut();
            if regions.clone().all(|r| st.bits.get(r)) {
                st.marks_elided += 1;
                return Ok(());
            }
        }
        Box::pin(self.persist_bit_op(regions, BitOp::Set)).await?;
        Ok(())
    }

    /// Durably clear the given regions.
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

    async fn persist_bit_op(
        &self,
        regions: impl Iterator<Item = u64>,
        op: BitOp,
    ) -> Result<bool, IntentError> {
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

    /// Record a clean shutdown (requires zero dirty regions).
    pub async fn set_clean_shutdown(&self) -> Result<(), IntentError> {
        self.persist(
            |st, bufs| {
                if !st.bits.is_empty() {
                    return Err(IntentError::DirtyRegionsPresent);
                }
                let (slot, slot_off, epoch) = st
                    .header_pair
                    .next_write_slot()
                    .ok_or(IntentError::CorruptHeader)?;
                let doc = IntentHeaderDoc::try_from_params(&self.params, epoch, true)?;
                let mut buf = bufs.get();
                SealedFrame::encode_into_aligned::<Cbor<IntentHeaderDoc>>(
                    PageRole::IntentHeader,
                    &doc,
                    buf.as_mut_slice(),
                )
                .map_err(|_| IntentError::CorruptHeader)?;
                Ok(Some((vec![(slot_off, buf)], (slot, epoch))))
            },
            |st, (slot, epoch)| {
                st.header_pair.commit_flip(slot, epoch);
                st.clean_shutdown = true;
            },
        )
        .await?;
        Ok(())
    }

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
        for (slot_off, buf) in &jobs.jobs {
            self.dev.write_at(*slot_off, buf).await?;
        }
        self.dev.flush().await?;
        drop(jobs);

        let mut st = self.state.borrow_mut();
        commit(&mut st, token);
        Ok(true)
    }
}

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
    use crate::blockdev::{DevError, UnfilledBuf};
    use crate::format::sealed::CborError;
    use crate::test_support::{MemDev, block_on};

    const UUID: [u8; 16] = [0x5a; 16];
    const PARITY_UUID: [u8; 16] = [0x7c; 16];

    #[test]
    fn geometry_constants_and_checked_overflow() {
        assert_eq!(REGIONS_PER_PAGE, 32_320);
        assert_eq!(PAIR_BYTES, 4040);
        assert_eq!(device_len_required(1), 4 * PAGE_SIZE as u64);
        assert_eq!(device_len_required(32_320), 4 * PAGE_SIZE as u64);
        assert_eq!(device_len_required(32_321), 6 * PAGE_SIZE as u64);
        assert_eq!(pair_byte_range(0, 40000), (0, 4040));
        assert_eq!(pair_byte_range(1, 40000), (4040, 5000));
        assert_eq!(pair_byte_range(0, 5), (0, 1));
        assert!(checked_device_len_required(u64::MAX).unwrap() > (1u64 << 60));
    }

    #[test]
    fn header_and_bitmap_roundtrip_golden_wire_names_and_validation() {
        let params =
            IntentParams::new(UUID, PARITY_UUID, 64 << 20, 12345).with_epoch(0x0123_4567_89AB_CDEF);
        let dev_len = params.device_len_required();
        let bytes = encode_intent_header_page(&params, 7, false).unwrap();
        let parsed = decode_intent_header_page(bytes.as_slice(), dev_len).unwrap();
        assert_eq!(parsed.epoch, 7);
        assert_eq!(parsed.params, params);
        assert!(!parsed.clean_shutdown);

        // Pin CBOR header wire names.
        let plen = SealedFrame::inspect_header::<CborError>(
            bytes.as_slice(),
            PageRole::IntentHeader,
            PAGE_SIZE,
        )
        .unwrap();
        let cbor_val: ciborium::Value =
            ciborium::from_reader(&bytes.as_slice()[32..32 + plen]).unwrap();
        let dbg = format!("{cbor_val:?}");
        for tok in [
            "\"array_guid\"",
            "\"epoch\"",
            "\"clean_shutdown\"",
            "\"region_count\"",
            "\"region_size\"",
            "\"parity_epoch\"",
            "\"parity_part_uuid\"",
        ] {
            assert!(dbg.contains(tok), "missing wire token {tok} in {dbg}");
        }

        // Rejects dev_len too small and corrupt header/padding.
        assert_eq!(
            decode_intent_header_page(bytes.as_slice(), dev_len - 1),
            None
        );
        let mut flipped = bytes.as_slice().to_vec();
        flipped[PAGE_SIZE - 1] = 1;
        assert_eq!(decode_intent_header_page(&flipped, dev_len), None);

        // Bitmap roundtrip & array_guid check.
        let bm_buf = encode_intent_bitmap_page(UUID, 9, &[0b1010_0101, 0xFF]);
        let bm = decode_intent_bitmap_page(bm_buf.as_slice(), UUID).unwrap();
        assert_eq!(bm.epoch.get(), 9);
        assert_eq!(&bm.bits[..2], &[0b1010_0101, 0xFF]);
        let mut other = UUID;
        other[0] ^= 1;
        assert_eq!(decode_intent_bitmap_page(bm_buf.as_slice(), other), None);
    }

    #[test]
    fn intent_params_matches_expected_checks_geometry_and_epoch() {
        let base = IntentParams::new(UUID, PARITY_UUID, 65536, 16).with_epoch(2);
        assert!(base.matches_expected(&base));
        let mut other = UUID;
        other[0] ^= 0xFF;
        assert!(
            !base.matches_expected(&IntentParams::new(other, PARITY_UUID, 65536, 16).with_epoch(2))
        );
        assert!(
            !base.matches_expected(&IntentParams::new(UUID, PARITY_UUID, 32768, 16).with_epoch(2))
        );
        let stale = IntentParams::new(UUID, PARITY_UUID, 65536, 16).with_epoch(3);
        #[cfg(not(feature = "canary-stale-parity-epoch"))]
        assert!(!base.matches_expected(&stale));
        #[cfg(feature = "canary-stale-parity-epoch")]
        assert!(base.matches_expected(&stale));
    }

    #[test]
    fn create_flush_failure_fallback_corrupt_pair_and_clean_shutdown() {
        let dev_len = device_len_required(8) as usize;
        assert!(matches!(
            block_on(IntentLog::create(
                MemDev::new(dev_len),
                IntentParams::new(UUID, PARITY_UUID, 12288, 4)
            )),
            Err(IntentError::InvalidParams)
        ));
        assert!(matches!(
            block_on(IntentLog::create(
                MemDev::new(dev_len),
                IntentParams::new([0u8; 16], PARITY_UUID, 4096, 4)
            )),
            Err(IntentError::InvalidParams)
        ));

        let params = IntentParams::new(UUID, PARITY_UUID, 4096, 8);
        let dev = MemDev::new(dev_len);
        let log = block_on(IntentLog::create(dev.clone(), params.clone())).unwrap();
        assert!(log.was_clean_shutdown());

        // Flush failure leaves state uncommitted.
        log.dev.set_fail_flush(Some(DevError::Io {
            errno: 5,
            transient: false,
        }));
        assert!(matches!(
            block_on(log.mark_dirty(1..3)),
            Err(IntentError::Dev(_))
        ));
        assert!(log.dirty_regions().is_empty());
        assert_eq!(
            (
                log.state.borrow().header_pair.live_slot(),
                log.state.borrow().header_pair.epoch()
            ),
            (Slot::B, 2)
        );

        // Retry commits cleanly.
        log.dev.set_fail_flush(None);
        block_on(log.mark_dirty(1..3)).unwrap();
        assert_eq!(log.dirty_regions(), vec![1, 2]);
        assert!(!log.was_clean_shutdown());
        assert_eq!(
            block_on(log.set_clean_shutdown()),
            Err(IntentError::DirtyRegionsPresent)
        );
        block_on(log.clear_dirty(&[1, 2])).unwrap();
        block_on(log.set_clean_shutdown()).unwrap();
        assert!(log.was_clean_shutdown());

        // Higher-epoch hostile Slot B header (oversize region_count for dev_len) falls back to Slot A.
        block_on(log.mark_dirty(2..3)).unwrap();
        assert_eq!(log.state.borrow().header_pair.live_slot(), Slot::A);
        let live_ep = log.state.borrow().header_pair.epoch();
        let hostile_doc = IntentHeaderDoc {
            array_guid: PoolGuid::from_bytes(UUID).unwrap(),
            epoch: 99,
            clean_shutdown: true,
            region_count: REGIONS_PER_PAGE * 4,
            region_size: 4096,
            parity_epoch: 0,
            parity_part_uuid: PayloadPartUuid::from_bytes(PARITY_UUID).unwrap(),
        };
        let hostile_buf = SealedFrame::encode_to_aligned::<Cbor<IntentHeaderDoc>>(
            PageRole::IntentHeader,
            &hostile_doc,
            PAGE_SIZE,
        )
        .unwrap();
        dev.data.borrow_mut()[PAGE_SIZE..2 * PAGE_SIZE].copy_from_slice(hostile_buf.as_slice());
        drop(log);
        let reopened = block_on(IntentLog::open(dev)).unwrap();
        assert_eq!(reopened.state.borrow().header_pair.epoch(), live_ep);
        assert_eq!(reopened.dirty_regions(), vec![2]);

        // Both-corrupt bitmap pair falls back to all-dirty and resets next write to Slot::A @ epoch 1.
        let rc = REGIONS_PER_PAGE + 4;
        let dev2 = MemDev::new(device_len_required(rc) as usize);
        let _ = block_on(IntentLog::create_with_dirty_regions(
            dev2.clone(),
            IntentParams::new(UUID, PARITY_UUID, 4096, rc),
            std::iter::empty(),
        ))
        .unwrap();
        dev2.data.borrow_mut()[4 * PAGE_SIZE..6 * PAGE_SIZE].fill(0);
        let opened2 = block_on(IntentLog::open(dev2)).unwrap();
        assert_eq!(opened2.stats().invalid_page_pairs_seen, 1);
        assert_eq!(
            opened2.dirty_regions(),
            (REGIONS_PER_PAGE..rc).collect::<Vec<_>>()
        );
        assert_eq!(
            opened2.state.borrow().bitmap_pairs[1].next_write_slot(),
            Some((Slot::A, 4 * PAGE_SIZE as u64, 1))
        );
    }

    #[test]
    fn map_ab_err_and_boundary_guards() {
        let io_err = DevError::Io {
            errno: 5,
            transient: false,
        };
        assert_eq!(
            map_ab_err::<CborError>(AbSlotWriteError::DevWrite(io_err)),
            IntentError::Dev(io_err)
        );
        assert_eq!(
            map_ab_err::<CborError>(AbSlotWriteError::DevFlush(io_err)),
            IntentError::Dev(io_err)
        );
        assert_eq!(
            map_ab_err::<CborError>(AbSlotWriteError::DeviceTooSmall {
                required: 16384,
                available: 4096,
            }),
            IntentError::DeviceTooSmall
        );
        assert_eq!(
            map_ab_err::<CborError>(AbSlotWriteError::Frame(
                crate::format::sealed::FrameError::Truncated
            )),
            IntentError::CorruptHeader
        );

        let dev_len = device_len_required(8) as usize;
        let params = IntentParams::new(UUID, PARITY_UUID, 4096, 8);

        // Device smaller than required geometry is rejected.
        assert_eq!(
            block_on(IntentLog::create(
                MemDev::new(dev_len - 4096),
                params.clone()
            ))
            .err()
            .unwrap(),
            IntentError::DeviceTooSmall
        );

        // Out-of-range initial dirty region is rejected.
        assert_eq!(
            block_on(IntentLog::create_with_dirty_regions(
                MemDev::new(dev_len),
                params.clone(),
                [8],
            ))
            .err()
            .unwrap(),
            IntentError::RegionOutOfRange { region: 8 }
        );

        // Incompatible device alignments (0 and non-divisor 8192) are rejected.
        struct BadAlignDev(u32);
        impl BlockDev for BadAlignDev {
            fn len_bytes(&self) -> u64 {
                device_len_required(8)
            }
            fn io_align(&self) -> u32 {
                self.0
            }
            async fn read_at(&self, _off: u64, _buf: &mut UnfilledBuf) -> Result<(), DevError> {
                unreachable!()
            }
            async fn write_at(&self, _off: u64, _buf: &AlignedBuf) -> Result<(), DevError> {
                unreachable!()
            }
            async fn flush(&self) -> Result<(), DevError> {
                unreachable!()
            }
        }
        assert_eq!(
            block_on(IntentLog::create(BadAlignDev(0), params.clone()))
                .err()
                .unwrap(),
            IntentError::InvalidParams
        );
        assert_eq!(
            block_on(IntentLog::create(BadAlignDev(8192), params.clone()))
                .err()
                .unwrap(),
            IntentError::InvalidParams
        );

        // mark_dirty / clear_dirty empty ranges, out-of-range, and all-dirty elision.
        let log = block_on(IntentLog::create(MemDev::new(dev_len), params)).unwrap();
        assert_eq!(block_on(log.mark_dirty(3..3)), Ok(()));
        #[allow(clippy::reversed_empty_ranges)]
        let reversed = 5..2;
        assert_eq!(block_on(log.mark_dirty(reversed)), Ok(()));
        assert_eq!(log.stats().marks_persisted, 0);
        assert_eq!(
            block_on(log.mark_dirty(0..9)),
            Err(IntentError::RegionOutOfRange { region: 8 })
        );
        block_on(log.mark_dirty(2..5)).unwrap();
        assert_eq!(log.stats().marks_persisted, 1);
        assert_eq!(log.stats().marks_elided, 0);
        // Already-dirty range elides IO and bumps marks_elided.
        block_on(log.mark_dirty(3..5)).unwrap();
        assert_eq!(log.stats().marks_persisted, 1);
        assert_eq!(log.stats().marks_elided, 1);

        assert_eq!(block_on(log.clear_dirty(&[])), Ok(()));
        assert_eq!(
            block_on(log.clear_dirty(&[8])),
            Err(IntentError::RegionOutOfRange { region: 8 })
        );
    }
}
