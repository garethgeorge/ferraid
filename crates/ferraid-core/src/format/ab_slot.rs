//! Generalized A/B torn-write state machine for pairs of variable-length
//! [`SealedFrame`] slots (4 KiB single-page or multi-page up to 64 KiB).
//!
//! Shared by write-intent logs (4 KiB header & bitmap pairs) and config
//! mirrors (64 KiB A/B slots) so every persistent A/B slot pair uses one
//! read/pick/flip/commit state machine:
//! - [`AbSlot::read_slots`] reads Page 0 of each slot first; single-page
//!   records finish with zero extra I/O, while multi-page records pre-check
//!   [`crate::format::sealed::SealedHeader`] on Page 0 before issuing one
//!   contiguous read for the remaining pages `[4096..aligned_len)`.
//! - [`AbSlot::open`] validates each slot's checksum, zero-padding tail, AND
//!   domain payload BEFORE comparing epochs; the higher valid epoch wins (ties
//!   break to slot `0`). A multi-page torn write or semantically malformed
//!   higher-epoch slot fails validation and falls back cleanly to the intact
//!   older slot.
//! - [`AbSlot::next_write_slot`] returns `(1 - live_slot, byte_off, epoch + 1)`
//!   without mutating `self`.
//! - [`AbSlot::commit_flip`] advances `live_slot` and `epoch` strictly after
//!   `dev.flush()` succeeds.

use core::fmt;

use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use crate::format::sealed::{
    EpochPayload, FrameError, PAGE_SIZE, PayloadCodec, SealedFrame, is_all_zero,
};

/// Outcome of reading and validating one A/B slot in [`AbSlot::read_slots`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotRead<R, E> {
    /// Device ends before `slot_off + PAGE_SIZE`.
    OutOfRange,
    /// Page 0 of the slot is all zero bytes (never written).
    Blank,
    /// Header, checksum, zero-padding tail, length, or payload validation failed.
    Corrupt(FrameError<E>),
    /// Fully authenticated and domain-validated record.
    Valid(R),
}

/// Error returned by [`AbSlot::init_both_unflushed`] and [`AbSlot::init_both`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AbSlotWriteError<E> {
    /// Backing block-device write or flush failed.
    Dev(DevError),
    /// Record framing or payload encoding failed before the write.
    Frame(FrameError<E>),
}

impl<E: fmt::Display> fmt::Display for AbSlotWriteError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AbSlotWriteError::Dev(e) => write!(f, "device error: {e}"),
            AbSlotWriteError::Frame(e) => write!(f, "frame encode error: {e}"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for AbSlotWriteError<E> {}

/// Tracks an A/B pair of [`SealedFrame`] slots at explicit byte offsets on a
/// [`BlockDev`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbSlot {
    slot_a_off: u64,
    slot_b_off: u64,
    max_slot_bytes: u32,
    live_slot: u8,
    epoch: u64,
}

impl AbSlot {
    /// Construct an `AbSlot` from explicit byte offsets, maximum slot capacity
    /// (a positive multiple of [`PAGE_SIZE`]), active slot (`0` or `1`), and
    /// durable epoch.
    pub fn new(
        slot_a_off: u64,
        slot_b_off: u64,
        max_slot_bytes: u32,
        live_slot: u8,
        epoch: u64,
    ) -> Self {
        debug_assert!(live_slot <= 1, "AbSlot slot must be 0 or 1");
        debug_assert!(
            max_slot_bytes as usize >= PAGE_SIZE
                && (max_slot_bytes as usize).is_multiple_of(PAGE_SIZE),
            "AbSlot max_slot_bytes must be a positive multiple of PAGE_SIZE"
        );
        Self {
            slot_a_off,
            slot_b_off,
            max_slot_bytes,
            live_slot,
            epoch,
        }
    }

    /// Currently active (newest durable) slot: `0` (A) or `1` (B).
    pub fn live_slot(&self) -> u8 {
        self.live_slot
    }

    /// Durable epoch of the active slot.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Byte offset of `slot` (`0` -> `slot_a_off`, `1` -> `slot_b_off`).
    pub fn slot_off(&self, slot: u8) -> u64 {
        debug_assert!(slot <= 1, "AbSlot slot must be 0 or 1");
        if slot == 0 {
            self.slot_a_off
        } else {
            self.slot_b_off
        }
    }

    /// Maximum byte size of each slot.
    pub fn max_slot_bytes(&self) -> u32 {
        self.max_slot_bytes
    }

    /// Read, authenticate, and strictly decode both slots at `slot_a_off` and
    /// `slot_b_off` under `ctx`.
    ///
    /// - Single-page records issue exactly 1 read (`4096 B`) per slot.
    /// - Multi-page records pre-check [`crate::format::sealed::SealedHeader`]
    ///   on Page 0, then issue 1 contiguous read for `[4096..aligned_len)`.
    /// - Framing, checksum, padding, and domain errors yield
    ///   [`SlotRead::Corrupt`]; device I/O errors propagate immediately via `?`.
    pub async fn read_slots<R: PayloadCodec, D: BlockDev>(
        dev: &D,
        slot_a_off: u64,
        slot_b_off: u64,
        ctx: R::Context,
    ) -> DevResult<[SlotRead<R, R::Error>; 2]> {
        const {
            assert!(R::MAX_SLOT_BYTES >= PAGE_SIZE && R::MAX_SLOT_BYTES.is_multiple_of(PAGE_SIZE));
            assert!(R::MAX_SLOT_BYTES <= u32::MAX as usize);
        }
        let dev_len = dev.len_bytes();
        let mut page0 = AlignedBuf::new(PAGE_SIZE);
        let mut out = [SlotRead::OutOfRange, SlotRead::OutOfRange];

        for (dst, slot_off) in out.iter_mut().zip([slot_a_off, slot_b_off]) {
            let Some(page0_end) = slot_off.checked_add(PAGE_SIZE as u64) else {
                *dst = SlotRead::OutOfRange;
                continue;
            };
            if page0_end > dev_len {
                *dst = SlotRead::OutOfRange;
                continue;
            }
            dev.read_at(slot_off, &mut page0).await?;
            if is_all_zero(page0.as_slice()) {
                *dst = SlotRead::Blank;
                continue;
            }
            let payload_len = match SealedFrame::inspect_header::<R>(page0.as_slice()) {
                Ok(n) => n,
                Err(e) => {
                    *dst = SlotRead::Corrupt(e);
                    continue;
                }
            };
            let Some(aligned_len) = SealedFrame::aligned_len(payload_len) else {
                *dst = SlotRead::Corrupt(FrameError::PayloadTooLarge(
                    payload_len.try_into().unwrap_or(u32::MAX),
                ));
                continue;
            };
            if aligned_len > R::MAX_SLOT_BYTES {
                *dst = SlotRead::Corrupt(FrameError::PayloadTooLarge(
                    payload_len.try_into().unwrap_or(u32::MAX),
                ));
                continue;
            }
            let Some(slot_end) = slot_off.checked_add(aligned_len as u64) else {
                *dst = SlotRead::Corrupt(FrameError::Truncated);
                continue;
            };
            if slot_end > dev_len {
                *dst = SlotRead::Corrupt(FrameError::Truncated);
                continue;
            }
            let decoded = if aligned_len == PAGE_SIZE {
                SealedFrame::decode_aligned::<R>(page0.as_slice(), ctx)
            } else {
                let tail_len = aligned_len - PAGE_SIZE;
                let mut tail = AlignedBuf::new(tail_len);
                dev.read_at(page0_end, &mut tail).await?;
                let mut full = vec![0u8; aligned_len];
                full[..PAGE_SIZE].copy_from_slice(page0.as_slice());
                full[PAGE_SIZE..].copy_from_slice(tail.as_slice());
                SealedFrame::decode_aligned::<R>(&full, ctx)
            };
            *dst = match decoded {
                Ok(val) => SlotRead::Valid(val),
                Err(e) => SlotRead::Corrupt(e),
            };
        }

        Ok(out)
    }

    /// Read both slots via [`Self::read_slots`] BEFORE comparing epochs,
    /// returning the highest-epoch valid `(AbSlot, R)` with `epoch > 0` (ties
    /// resolve to slot `0`), or `Ok(None)` if neither slot validates.
    pub async fn open<R: EpochPayload, D: BlockDev>(
        dev: &D,
        slot_a_off: u64,
        slot_b_off: u64,
        ctx: R::Context,
    ) -> DevResult<Option<(Self, R)>> {
        let [slot_a, slot_b] = Self::read_slots::<R, D>(dev, slot_a_off, slot_b_off, ctx).await?;
        let parsed_a = match slot_a {
            SlotRead::Valid(r) if r.epoch() > 0 => Some(r),
            _ => None,
        };
        let parsed_b = match slot_b {
            SlotRead::Valid(r) if r.epoch() > 0 => Some(r),
            _ => None,
        };

        let (live_slot, val) = match (parsed_a, parsed_b) {
            (Some(a), Some(b)) if b.epoch() > a.epoch() => (1u8, b),
            (Some(a), _) => (0u8, a),
            (None, Some(b)) => (1u8, b),
            (None, None) => return Ok(None),
        };
        let epoch = val.epoch();
        Ok(Some((
            Self::new(
                slot_a_off,
                slot_b_off,
                R::MAX_SLOT_BYTES as u32,
                live_slot,
                epoch,
            ),
            val,
        )))
    }

    /// Plan the next write: `(target_slot = 1 - live_slot, slot_off(target_slot), epoch + 1)`
    /// **without** mutating `self`. Returns `None` on `u64` epoch overflow.
    pub fn next_write_slot(&self) -> Option<(u8, u64, u64)> {
        let target = 1 - self.live_slot;
        let next_epoch = self.epoch.checked_add(1)?;
        Some((target, self.slot_off(target), next_epoch))
    }

    /// Advance `live_slot` and `epoch`. Must be called **only after**
    /// `dev.flush()` succeeds for the frame written to `slot`.
    pub fn commit_flip(&mut self, slot: u8, new_epoch: u64) {
        debug_assert!(slot <= 1, "AbSlot slot must be 0 or 1");
        self.live_slot = slot;
        self.epoch = new_epoch;
    }

    /// Initialize both slots without flushing: writes `epoch = 1` at
    /// `slot_a_off` and `epoch = 2` at `slot_b_off`, returning
    /// `AbSlot { live_slot: 1, epoch: 2 }`.
    ///
    /// Reuses a single `R::MAX_SLOT_BYTES` [`AlignedBuf`] across both writes.
    pub async fn init_both_unflushed<R: PayloadCodec, D: BlockDev, F: FnMut(u64) -> R>(
        dev: &D,
        slot_a_off: u64,
        slot_b_off: u64,
        mut make_record: F,
    ) -> Result<Self, AbSlotWriteError<R::Error>> {
        const {
            assert!(R::MAX_SLOT_BYTES >= PAGE_SIZE && R::MAX_SLOT_BYTES.is_multiple_of(PAGE_SIZE));
            assert!(R::MAX_SLOT_BYTES <= u32::MAX as usize);
        }
        let mut buf = AlignedBuf::new(R::MAX_SLOT_BYTES);

        for (epoch, slot_off) in [(1u64, slot_a_off), (2u64, slot_b_off)] {
            buf.set_len(R::MAX_SLOT_BYTES);
            let record = make_record(epoch);
            let aligned_len = SealedFrame::encode_into_aligned(&record, buf.as_mut_slice())
                .map_err(AbSlotWriteError::Frame)?;
            buf.set_len(aligned_len);
            dev.write_at(slot_off, &buf)
                .await
                .map_err(AbSlotWriteError::Dev)?;
        }

        Ok(Self::new(
            slot_a_off,
            slot_b_off,
            R::MAX_SLOT_BYTES as u32,
            1,
            2,
        ))
    }

    /// Initialize both slots (`epoch = 1` and `epoch = 2`) and flush the device.
    pub async fn init_both<R: PayloadCodec, D: BlockDev, F: FnMut(u64) -> R>(
        dev: &D,
        slot_a_off: u64,
        slot_b_off: u64,
        make_record: F,
    ) -> Result<Self, AbSlotWriteError<R::Error>> {
        let ab = Self::init_both_unflushed(dev, slot_a_off, slot_b_off, make_record).await?;
        dev.flush().await.map_err(AbSlotWriteError::Dev)?;
        Ok(ab)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use serde::{Deserialize, Serialize};

    use super::*;
    use crate::format::cbor::{CborError, CborSchema};
    use crate::format::sealed::PageRole;
    use crate::test_support::{MemDev, block_on};

    const STRIDE_4K: u64 = PAGE_SIZE as u64;
    const STRIDE_64K: u64 = 64 * 1024;

    /// `MemDev` wrapper counting `read_at` calls so tests can assert exact I/O counts.
    #[derive(Clone)]
    struct CountingDev {
        inner: MemDev,
        reads: Rc<Cell<u64>>,
    }

    impl CountingDev {
        fn new(len: usize) -> Self {
            Self {
                inner: MemDev::new(len),
                reads: Rc::new(Cell::new(0)),
            }
        }
        fn reads(&self) -> u64 {
            self.reads.get()
        }
        fn reset_reads(&self) {
            self.reads.set(0);
        }
    }

    impl BlockDev for CountingDev {
        fn len_bytes(&self) -> u64 {
            self.inner.len_bytes()
        }
        fn io_align(&self) -> u32 {
            self.inner.io_align()
        }
        async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
            self.reads.set(self.reads.get() + 1);
            self.inner.read_at(off, buf).await
        }
        async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
            self.inner.write_at(off, buf).await
        }
        async fn flush(&self) -> DevResult<()> {
            self.inner.flush().await
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct SmallWire {
        epoch: u64,
        value: u64,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct SmallRecord {
        epoch: u64,
        value: u64,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum TestRecordErr {
        Cbor(CborError),
        ZeroEpoch,
        ValueTooLarge(u64),
    }

    impl fmt::Display for TestRecordErr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                TestRecordErr::Cbor(e) => write!(f, "{e}"),
                TestRecordErr::ZeroEpoch => f.write_str("epoch must be non-zero"),
                TestRecordErr::ValueTooLarge(v) => write!(f, "value {v} exceeds bound"),
            }
        }
    }

    impl From<CborError> for TestRecordErr {
        fn from(e: CborError) -> Self {
            Self::Cbor(e)
        }
    }

    impl CborSchema for SmallRecord {
        type Wire = SmallWire;
        type Context = u64; // max allowed value
        type Error = TestRecordErr;
        const ROLE: PageRole = PageRole::IntentHeader;
        const MAX_SLOT_BYTES: usize = PAGE_SIZE;

        fn from_wire(wire: SmallWire, max_value: u64) -> Result<Self, Self::Error> {
            if wire.epoch == 0 {
                return Err(TestRecordErr::ZeroEpoch);
            }
            if wire.value > max_value {
                return Err(TestRecordErr::ValueTooLarge(wire.value));
            }
            Ok(Self {
                epoch: wire.epoch,
                value: wire.value,
            })
        }

        fn to_wire(&self) -> Result<SmallWire, Self::Error> {
            Ok(SmallWire {
                epoch: self.epoch,
                value: self.value,
            })
        }
    }

    impl EpochPayload for SmallRecord {
        fn epoch(&self) -> u64 {
            self.epoch
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct MultiWire {
        epoch: u64,
        tag: u64,
        blob: Vec<u8>,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct MultiRecord {
        epoch: u64,
        tag: u64,
        blob: Vec<u8>,
    }

    impl CborSchema for MultiRecord {
        type Wire = MultiWire;
        type Context = ();
        type Error = TestRecordErr;
        const ROLE: PageRole = PageRole::Config;
        const MAX_SLOT_BYTES: usize = STRIDE_64K as usize;

        fn from_wire(wire: MultiWire, _ctx: ()) -> Result<Self, Self::Error> {
            if wire.epoch == 0 {
                return Err(TestRecordErr::ZeroEpoch);
            }
            Ok(Self {
                epoch: wire.epoch,
                tag: wire.tag,
                blob: wire.blob,
            })
        }

        fn to_wire(&self) -> Result<MultiWire, Self::Error> {
            Ok(MultiWire {
                epoch: self.epoch,
                tag: self.tag,
                blob: self.blob.clone(),
            })
        }
    }

    impl EpochPayload for MultiRecord {
        fn epoch(&self) -> u64 {
            self.epoch
        }
    }

    fn multi_record(epoch: u64, tag: u64, blob_len: usize) -> MultiRecord {
        let blob = (0..blob_len)
            .map(|i| (i.wrapping_mul(31).wrapping_add(tag as usize)) as u8)
            .collect();
        MultiRecord { epoch, tag, blob }
    }

    #[test]
    fn stride_4k_init_open_flip_and_overflow() {
        let dev = CountingDev::new(4 * PAGE_SIZE);
        let pair_unflushed = block_on(AbSlot::init_both_unflushed(&dev, 0, STRIDE_4K, |ep| {
            SmallRecord {
                epoch: ep,
                value: ep * 100,
            }
        }))
        .unwrap();
        assert_eq!(dev.inner.flushes.get(), 0);
        assert_eq!(pair_unflushed.live_slot(), 1);
        assert_eq!(pair_unflushed.epoch(), 2);
        assert_eq!(pair_unflushed.slot_off(0), 0);
        assert_eq!(pair_unflushed.slot_off(1), STRIDE_4K);
        assert_eq!(pair_unflushed.max_slot_bytes(), PAGE_SIZE as u32);

        let mut slot = block_on(AbSlot::init_both(
            &dev,
            2 * STRIDE_4K,
            3 * STRIDE_4K,
            |ep| SmallRecord {
                epoch: ep,
                value: ep * 10,
            },
        ))
        .unwrap();
        assert_eq!(dev.inner.flushes.get(), 1);

        // Single-page open issues exactly 2 reads (1 per slot, zero extra I/O).
        dev.reset_reads();
        let (opened, rec) = block_on(AbSlot::open::<SmallRecord, _>(
            &dev,
            2 * STRIDE_4K,
            3 * STRIDE_4K,
            u64::MAX,
        ))
        .unwrap()
        .expect("valid A/B pair");
        assert_eq!(dev.reads(), 2);
        assert_eq!(opened, slot);
        assert_eq!(rec.value, 20);

        // next_write_slot is pure and non-mutating.
        assert_eq!(slot.next_write_slot(), Some((0, 2 * STRIDE_4K, 3)));
        assert_eq!(slot.next_write_slot(), Some((0, 2 * STRIDE_4K, 3)));
        assert_eq!(slot.live_slot(), 1);
        assert_eq!(slot.epoch(), 2);

        // Write slot 0 at epoch 3, flush, then commit_flip.
        let (target_slot, target_off, new_epoch) = slot.next_write_slot().unwrap();
        let mut buf = AlignedBuf::new(PAGE_SIZE);
        SealedFrame::encode_into_aligned(
            &SmallRecord {
                epoch: new_epoch,
                value: 333,
            },
            buf.as_mut_slice(),
        )
        .unwrap();
        block_on(dev.write_at(target_off, &buf)).unwrap();
        block_on(dev.flush()).unwrap();
        slot.commit_flip(target_slot, new_epoch);
        assert_eq!(slot.live_slot(), 0);
        assert_eq!(slot.epoch(), 3);

        let (opened2, rec2) = block_on(AbSlot::open::<SmallRecord, _>(
            &dev,
            2 * STRIDE_4K,
            3 * STRIDE_4K,
            u64::MAX,
        ))
        .unwrap()
        .unwrap();
        assert_eq!(opened2, slot);
        assert_eq!(rec2.value, 333);

        // u64::MAX epoch overflow returns None cleanly.
        let max_slot = AbSlot::new(0, STRIDE_4K, PAGE_SIZE as u32, 0, u64::MAX);
        assert_eq!(max_slot.next_write_slot(), None);
    }

    #[test]
    fn stride_64k_single_page_no_extra_read_and_multi_page_exact_read() {
        let dev = CountingDev::new(2 * STRIDE_64K as usize);

        // 1. Small payloads in 64 KiB slots only read 1 page per slot (2 reads total).
        let ab = block_on(AbSlot::init_both(&dev, 0, STRIDE_64K, |ep| {
            multi_record(ep, ep * 10, 64)
        }))
        .unwrap();
        assert_eq!(ab.max_slot_bytes(), STRIDE_64K as u32);
        dev.reset_reads();
        let (opened, rec) = block_on(AbSlot::open::<MultiRecord, _>(&dev, 0, STRIDE_64K, ()))
            .unwrap()
            .unwrap();
        assert_eq!(
            dev.reads(),
            2,
            "single-page 64 KiB slots must issue 1 read/slot"
        );
        assert_eq!(opened.live_slot(), 1);
        assert_eq!(opened.epoch(), 2);
        assert_eq!(rec.tag, 20);

        // 2. Multi-page payload (3 pages = 12 KiB) in slot 0 at epoch 3:
        //    slot 0 takes 2 reads (page 0 + 1 contiguous 8 KiB tail), slot 1 takes 1 read -> 3 total.
        let big = multi_record(3, 300, 9000);
        let encoded_big = SealedFrame::encode_to_aligned(&big).unwrap();
        assert!(encoded_big.len() > PAGE_SIZE);
        block_on(dev.write_at(0, &encoded_big)).unwrap();
        block_on(dev.flush()).unwrap();

        dev.reset_reads();
        let (opened_m, rec_m) = block_on(AbSlot::open::<MultiRecord, _>(&dev, 0, STRIDE_64K, ()))
            .unwrap()
            .unwrap();
        assert_eq!(
            dev.reads(),
            3,
            "multi-page slot 0 (2 reads) + single-page slot 1 (1 read)"
        );
        assert_eq!(opened_m.live_slot(), 0);
        assert_eq!(opened_m.epoch(), 3);
        assert_eq!(rec_m, big);
    }

    #[test]
    fn multi_page_torn_write_falls_back_to_intact_slot() {
        let dev = CountingDev::new(2 * STRIDE_64K as usize);

        // Write valid multi-page Slot A at epoch 5 and Slot B at epoch 4.
        let rec_a = multi_record(5, 50, 10_000);
        let rec_b_old = multi_record(4, 40, 10_000);
        let buf_a = SealedFrame::encode_to_aligned(&rec_a).unwrap();
        let buf_b_old = SealedFrame::encode_to_aligned(&rec_b_old).unwrap();
        assert!(buf_a.len() >= 3 * PAGE_SIZE);
        block_on(dev.write_at(0, &buf_a)).unwrap();
        block_on(dev.write_at(STRIDE_64K, &buf_b_old)).unwrap();
        block_on(dev.flush()).unwrap();

        // Simulate a torn write of Slot B at epoch 6: ONLY Page 0 of epoch 6
        // reaches media, while Pages 1..N still hold stale epoch 4 bytes!
        let rec_b_new = multi_record(6, 60, 10_000);
        let buf_b_new = SealedFrame::encode_to_aligned(&rec_b_new).unwrap();
        let mut page0_only = AlignedBuf::new(PAGE_SIZE);
        page0_only
            .as_mut_slice()
            .copy_from_slice(&buf_b_new.as_slice()[..PAGE_SIZE]);
        block_on(dev.write_at(STRIDE_64K, &page0_only)).unwrap();

        let slots = block_on(AbSlot::read_slots::<MultiRecord, _>(
            &dev,
            0,
            STRIDE_64K,
            (),
        ))
        .unwrap();
        assert_eq!(slots[0], SlotRead::Valid(rec_a.clone()));
        assert_eq!(slots[1], SlotRead::Corrupt(FrameError::ChecksumMismatch));

        let (opened, winner) = block_on(AbSlot::open::<MultiRecord, _>(&dev, 0, STRIDE_64K, ()))
            .unwrap()
            .expect("intact Slot A must win over torn multi-page Slot B");
        assert_eq!(opened.live_slot(), 0);
        assert_eq!(opened.epoch(), 5);
        assert_eq!(winner, rec_a);
    }

    #[test]
    fn equal_epoch_tie_breaks_to_slot_0_and_context_rejection_falls_back() {
        let dev = MemDev::with_pages(2);
        // Blank device -> [Blank, Blank] and open -> None.
        assert_eq!(
            block_on(AbSlot::read_slots::<SmallRecord, _>(
                &dev,
                0,
                STRIDE_4K,
                u64::MAX
            ))
            .unwrap(),
            [SlotRead::Blank, SlotRead::Blank]
        );
        assert_eq!(
            block_on(AbSlot::open::<SmallRecord, _>(&dev, 0, STRIDE_4K, u64::MAX)).unwrap(),
            None
        );

        // Equal epoch 7 in both slots -> slot 0 wins.
        let b0 = SealedFrame::encode_to_aligned(&SmallRecord {
            epoch: 7,
            value: 111,
        })
        .unwrap();
        let b1 = SealedFrame::encode_to_aligned(&SmallRecord {
            epoch: 7,
            value: 222,
        })
        .unwrap();
        block_on(dev.write_at(0, &b0)).unwrap();
        block_on(dev.write_at(STRIDE_4K, &b1)).unwrap();

        let (opened, rec) = block_on(AbSlot::open::<SmallRecord, _>(&dev, 0, STRIDE_4K, u64::MAX))
            .unwrap()
            .unwrap();
        assert_eq!(opened.live_slot(), 0);
        assert_eq!(opened.epoch(), 7);
        assert_eq!(rec.value, 111);

        // Higher-epoch slot 1 exceeding context bound (value > 500) falls back to slot 0.
        let b1_bad = SealedFrame::encode_to_aligned(&SmallRecord {
            epoch: 99,
            value: 1000,
        })
        .unwrap();
        block_on(dev.write_at(STRIDE_4K, &b1_bad)).unwrap();
        let (opened2, rec2) = block_on(AbSlot::open::<SmallRecord, _>(&dev, 0, STRIDE_4K, 500))
            .unwrap()
            .unwrap();
        assert_eq!(opened2.live_slot(), 0);
        assert_eq!(opened2.epoch(), 7);
        assert_eq!(rec2.value, 111);
    }

    #[test]
    fn out_of_range_and_truncated_multi_page_slot() {
        // 1-page device with 64 KiB stride: slot 0 is Blank, slot 1 is OutOfRange.
        let small = MemDev::with_pages(1);
        assert_eq!(
            block_on(AbSlot::read_slots::<MultiRecord, _>(
                &small,
                0,
                STRIDE_64K,
                ()
            ))
            .unwrap(),
            [SlotRead::Blank, SlotRead::OutOfRange]
        );

        // Write Page 0 of a 3-page record onto a 1-page device -> Corrupt(Truncated).
        let big = multi_record(1, 1, 9000);
        let enc = SealedFrame::encode_to_aligned(&big).unwrap();
        small
            .data
            .borrow_mut()
            .copy_from_slice(&enc.as_slice()[..PAGE_SIZE]);
        assert_eq!(
            block_on(AbSlot::read_slots::<MultiRecord, _>(
                &small,
                0,
                STRIDE_64K,
                ()
            ))
            .unwrap(),
            [
                SlotRead::Corrupt(FrameError::Truncated),
                SlotRead::OutOfRange
            ]
        );
    }
}
