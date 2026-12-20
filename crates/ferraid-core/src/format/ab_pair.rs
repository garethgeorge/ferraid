//! Shared A/B torn-write state machine for pairs of [`SealedPage`] slots.
//!
//! Used by both write-intent logs (header pair + bitmap pairs) and config
//! mirrors so every persistent A/B slot pair shares one read/pick/flip/commit
//! state machine:
//! - On open, [`AbPair::open_parsed`] reads both slots, verifies each slot's
//!   checksum AND runs [`EpochSealedRecord::parse_wire`] BEFORE comparing
//!   epochs; the higher valid epoch wins (ties break to slot 0). A validly
//!   sealed higher-epoch slot with invalid payload/geometry/reserved bytes
//!   fails `parse_wire` and falls back to the intact older slot.
//! - On mutation, [`AbPair::next_write_slot`] selects the *inactive* slot
//!   (`1 - live_slot`) and `epoch + 1` **without** mutating `self`.
//! - [`AbPair::commit_flip`] updates `live_slot` and `epoch` **only after**
//!   `dev.flush()` completes, guaranteeing a failed write never advances the
//!   in-memory live pointer past what is durable.

use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use crate::format::sealed::{EpochSealedRecord, PAGE_SIZE, SealedPage};

/// Tracks an A/B pair of 4 KiB pages on a [`BlockDev`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbPair {
    page_a: u64,
    page_b: u64,
    live_slot: u8,
    epoch: u64,
}

impl AbPair {
    /// Construct an `AbPair` from explicit page numbers, active slot (`0` or
    /// `1`), and durable epoch.
    pub fn new(page_a: u64, page_b: u64, live_slot: u8, epoch: u64) -> Self {
        debug_assert!(live_slot <= 1, "AbPair slot must be 0 or 1");
        Self {
            page_a,
            page_b,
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

    /// Device page number corresponding to `slot` (`0` -> `page_a`, `1` -> `page_b`).
    pub fn page_no(&self, slot: u8) -> u64 {
        debug_assert!(slot <= 1, "AbPair slot must be 0 or 1");
        if slot == 0 { self.page_a } else { self.page_b }
    }

    /// Read and checksum-verify both slots (`page_a` and `page_b`).
    ///
    /// Invalid or torn slots yield `None` in their respective entry; device IO
    /// errors propagate immediately.
    pub async fn read_slots<T: FromBytes + Immutable + KnownLayout + Copy, D: BlockDev>(
        dev: &D,
        page_a: u64,
        page_b: u64,
    ) -> DevResult<[Option<T>; 2]> {
        let mut buf = AlignedBuf::new(PAGE_SIZE);
        let off_a = page_a
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(DevError::InvalidRange)?;
        dev.read_at(off_a, &mut buf).await?;
        let slot_a = SealedPage::open::<T>(buf.as_slice()).copied();

        let off_b = page_b
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(DevError::InvalidRange)?;
        dev.read_at(off_b, &mut buf).await?;
        let slot_b = SealedPage::open::<T>(buf.as_slice()).copied();

        Ok([slot_a, slot_b])
    }

    /// Read both slots (`page_a` and `page_b`), verify each slot's XXH3-128
    /// trailer and parse it strictly via [`EpochSealedRecord::parse_wire`]
    /// under `ctx` BEFORE comparing epochs, and return the highest-epoch valid
    /// `(AbPair, R)` (ties resolve to slot 0), or `Ok(None)` if neither slot
    /// validates.
    ///
    /// Never returns raw unvalidated wire bytes: a validly-sealed higher-epoch
    /// slot with malformed payload, non-zero reserved bytes, or out-of-bounds
    /// geometry is rejected during `parse_wire`, falling back to the intact
    /// lower-epoch slot.
    pub async fn open_parsed<R, D>(
        dev: &D,
        page_a: u64,
        page_b: u64,
        ctx: R::Context<'_>,
    ) -> DevResult<Option<(Self, R)>>
    where
        R: EpochSealedRecord,
        for<'a> R::Context<'a>: Copy,
        D: BlockDev,
    {
        let mut buf = AlignedBuf::new(PAGE_SIZE);

        let off_a = page_a
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(DevError::InvalidRange)?;
        dev.read_at(off_a, &mut buf).await?;
        let parsed_a = R::decode_page(buf.as_slice(), ctx).filter(|r| r.epoch() > 0);

        let off_b = page_b
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(DevError::InvalidRange)?;
        dev.read_at(off_b, &mut buf).await?;
        let parsed_b = R::decode_page(buf.as_slice(), ctx).filter(|r| r.epoch() > 0);

        let winner = match (parsed_a, parsed_b) {
            (Some(a), Some(b)) => {
                let ea = a.epoch();
                let eb = b.epoch();
                if eb > ea {
                    Some((1u8, eb, b))
                } else {
                    Some((0u8, ea, a))
                }
            }
            (Some(a), None) => {
                let ea = a.epoch();
                Some((0u8, ea, a))
            }
            (None, Some(b)) => {
                let eb = b.epoch();
                Some((1u8, eb, b))
            }
            (None, None) => None,
        };

        Ok(
            winner
                .map(|(live_slot, epoch, val)| (Self::new(page_a, page_b, live_slot, epoch), val)),
        )
    }

    /// Plan the next write: `(target_slot = 1 - live_slot, page_no(target_slot), epoch + 1)`
    /// **without** mutating `self`. Returns `None` on `u64` epoch overflow.
    pub fn next_write_slot(&self) -> Option<(u8, u64, u64)> {
        let target = 1 - self.live_slot;
        let next_epoch = self.epoch.checked_add(1)?;
        Some((target, self.page_no(target), next_epoch))
    }

    /// Advance `live_slot` and `epoch`. Must be called **only after**
    /// `dev.flush()` succeeds for the page written to `slot`.
    pub fn commit_flip(&mut self, slot: u8, new_epoch: u64) {
        debug_assert!(slot <= 1, "AbPair slot must be 0 or 1");
        self.live_slot = slot;
        self.epoch = new_epoch;
    }

    /// Initialize both slots without flushing: writes slot A at `epoch = 1`
    /// and slot B at `epoch = 2`, returning `AbPair { live_slot: 1, epoch: 2 }`.
    pub async fn init_both_unflushed<T: IntoBytes + Immutable, D: BlockDev, F: FnMut(u64) -> T>(
        dev: &D,
        page_a: u64,
        page_b: u64,
        mut make_page: F,
    ) -> DevResult<Self> {
        let mut buf = AlignedBuf::new(PAGE_SIZE);

        let val_a = make_page(1);
        SealedPage::seal_into(&val_a, &mut buf);
        let off_a = page_a
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(DevError::InvalidRange)?;
        dev.write_at(off_a, &buf).await?;

        let val_b = make_page(2);
        SealedPage::seal_into(&val_b, &mut buf);
        let off_b = page_b
            .checked_mul(PAGE_SIZE as u64)
            .ok_or(DevError::InvalidRange)?;
        dev.write_at(off_b, &buf).await?;

        Ok(Self::new(page_a, page_b, 1, 2))
    }

    /// Initialize both slots (`epoch = 1` and `epoch = 2`) and flush the device.
    pub async fn init_both<T: IntoBytes + Immutable, D: BlockDev, F: FnMut(u64) -> T>(
        dev: &D,
        page_a: u64,
        page_b: u64,
        make_page: F,
    ) -> DevResult<Self> {
        let pair = Self::init_both_unflushed(dev, page_a, page_b, make_page).await?;
        dev.flush().await?;
        Ok(pair)
    }
}

#[cfg(test)]
mod tests {
    use zerocopy::little_endian::{U32, U64};

    use super::*;
    use crate::format::sealed::{
        FORMAT_MAGIC, FORMAT_VERSION, PageRole, SEALED_BODY_LEN, SealedRecord, check_common_header,
        is_all_zero,
    };
    use crate::test_support::{MemDev, block_on};

    #[derive(Debug, FromBytes, IntoBytes, Immutable, KnownLayout, Clone, Copy, PartialEq, Eq)]
    #[repr(C)]
    struct TestPage {
        magic: [u8; 8],
        version: U32,
        role: u8,
        pad: [u8; 3],
        epoch: U64,
        value: U64,
        tail: [u8; SEALED_BODY_LEN - 32],
    }

    const _: () = assert!(size_of::<TestPage>() == SEALED_BODY_LEN);

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct ParsedTestPage {
        epoch: u64,
        value: u64,
    }

    impl SealedRecord for ParsedTestPage {
        type Wire = TestPage;
        type Context<'a> = u64; // max allowed value
        const ROLE: PageRole = PageRole::Config;

        fn parse_wire(p: &TestPage, max_value: u64) -> Option<Self> {
            let epoch = u64::from(p.epoch);
            let value = u64::from(p.value);
            if check_common_header(p.magic, u32::from(p.version), p.role, Self::ROLE)
                && is_all_zero(&p.pad)
                && is_all_zero(&p.tail)
                && epoch > 0
                && value <= max_value
            {
                Some(Self { epoch, value })
            } else {
                None
            }
        }
    }

    impl EpochSealedRecord for ParsedTestPage {
        fn epoch(&self) -> u64 {
            self.epoch
        }
    }

    fn make_test_page(epoch: u64, value: u64) -> TestPage {
        TestPage {
            magic: FORMAT_MAGIC,
            version: U32::new(FORMAT_VERSION),
            role: PageRole::Config as u8,
            pad: [0; 3],
            epoch: U64::new(epoch),
            value: U64::new(value),
            tail: [0u8; SEALED_BODY_LEN - 32],
        }
    }

    #[test]
    fn init_both_unflushed_and_flushed_and_open() {
        let dev = MemDev::with_pages(4);
        let pair_unflushed = block_on(AbPair::init_both_unflushed(&dev, 0, 1, |ep| {
            make_test_page(ep, ep * 100)
        }))
        .unwrap();
        assert_eq!(dev.flushes.get(), 0);
        assert_eq!(pair_unflushed.live_slot(), 1);
        assert_eq!(pair_unflushed.epoch(), 2);
        assert_eq!(pair_unflushed.page_no(0), 0);
        assert_eq!(pair_unflushed.page_no(1), 1);

        let pair = block_on(AbPair::init_both(&dev, 2, 3, |ep| {
            make_test_page(ep, ep * 10)
        }))
        .unwrap();
        assert_eq!(dev.flushes.get(), 1);
        assert_eq!(pair.live_slot(), 1);
        assert_eq!(pair.epoch(), 2);
        assert_eq!(pair.page_no(0), 2);
        assert_eq!(pair.page_no(1), 3);

        let (opened_pair, page) = block_on(AbPair::open_parsed::<ParsedTestPage, _>(
            &dev,
            2,
            3,
            u64::MAX,
        ))
        .unwrap()
        .expect("valid A/B pair");
        assert_eq!(opened_pair, pair);
        assert_eq!(page.epoch, 2);
        assert_eq!(page.value, 20);
    }

    #[test]
    fn next_write_slot_does_not_mutate_and_commit_flip_advances() {
        let dev = MemDev::with_pages(2);
        let mut pair =
            block_on(AbPair::init_both(&dev, 0, 1, |ep| make_test_page(ep, ep))).unwrap();
        assert_eq!(pair.live_slot(), 1);
        assert_eq!(pair.epoch(), 2);

        // Calling next_write_slot multiple times is pure / non-mutating.
        let plan1 = pair.next_write_slot().unwrap();
        let plan2 = pair.next_write_slot().unwrap();
        assert_eq!(plan1, (0, 0, 3));
        assert_eq!(plan1, plan2);
        assert_eq!(pair.live_slot(), 1);
        assert_eq!(pair.epoch(), 2);

        // Write slot 0 at epoch 3, flush, then commit_flip.
        let (target_slot, target_page, new_epoch) = plan1;
        let mut buf = AlignedBuf::new(PAGE_SIZE);
        SealedPage::seal_into(&make_test_page(new_epoch, 333), &mut buf);
        block_on(dev.write_at(target_page * PAGE_SIZE as u64, &buf)).unwrap();
        block_on(dev.flush()).unwrap();
        pair.commit_flip(target_slot, new_epoch);

        assert_eq!(pair.live_slot(), 0);
        assert_eq!(pair.epoch(), 3);
        assert_eq!(pair.next_write_slot(), Some((1, 1, 4)));

        let (opened_pair, opened_page) = block_on(AbPair::open_parsed::<ParsedTestPage, _>(
            &dev,
            0,
            1,
            u64::MAX,
        ))
        .unwrap()
        .unwrap();
        assert_eq!(opened_pair, pair);
        assert_eq!(opened_page.value, 333);

        // Overflow at u64::MAX returns None without mutating.
        let max_pair = AbPair::new(0, 1, 0, u64::MAX);
        assert_eq!(max_pair.next_write_slot(), None);
    }

    #[test]
    fn one_slot_corruption_and_parse_wire_rejection_fall_back() {
        let dev = MemDev::with_pages(2);
        let mut pair = block_on(AbPair::init_both(&dev, 0, 1, |ep| {
            make_test_page(ep, ep * 100)
        }))
        .unwrap();

        // Advance slot 0 to epoch 3, then corrupt slot 0 -> must fall back to slot 1 (epoch 2).
        let (s, p, ep) = pair.next_write_slot().unwrap();
        let mut buf = AlignedBuf::new(PAGE_SIZE);
        SealedPage::seal_into(&make_test_page(ep, 300), &mut buf);
        block_on(dev.write_at(p * PAGE_SIZE as u64, &buf)).unwrap();
        block_on(dev.flush()).unwrap();
        pair.commit_flip(s, ep);

        // Flip a bit in slot 0 (page 0).
        dev.data.borrow_mut()[42] ^= 0x01;
        let (opened, val) = block_on(AbPair::open_parsed::<ParsedTestPage, _>(&dev, 0, 1, 1000))
            .unwrap()
            .expect("falls back to slot 1");
        assert_eq!(opened.live_slot(), 1);
        assert_eq!(opened.epoch(), 2);
        assert_eq!(val.value, 200);

        // Write a valid-checksum page with wrong role into slot 1 -> must fail parse_wire and fall
        // back to nothing (since slot 0 is corrupt and slot 1 fails parse_wire).
        let mut bad_role = make_test_page(99, 999);
        bad_role.role = PageRole::IntentBitmap as u8;
        SealedPage::seal_into(&bad_role, &mut buf);
        block_on(dev.write_at(PAGE_SIZE as u64, &buf)).unwrap();
        assert!(
            block_on(AbPair::open_parsed::<ParsedTestPage, _>(&dev, 0, 1, 1000))
                .unwrap()
                .is_none()
        );

        // Restore slot 0 with valid epoch 5, while slot 1 has higher epoch 99
        // with non-zero reserved pad or out-of-bounds value -> MUST fall back to slot 0!
        SealedPage::seal_into(&make_test_page(5, 500), &mut buf);
        block_on(dev.write_at(0, &buf)).unwrap();

        let mut bad_pad = make_test_page(99, 500);
        bad_pad.pad[2] = 0xAA;
        SealedPage::seal_into(&bad_pad, &mut buf);
        block_on(dev.write_at(PAGE_SIZE as u64, &buf)).unwrap();
        let (opened2, val2) = block_on(AbPair::open_parsed::<ParsedTestPage, _>(&dev, 0, 1, 1000))
            .unwrap()
            .expect("picks intact slot 0 over higher-epoch non-zero-reserved slot 1");
        assert_eq!(opened2.live_slot(), 0);
        assert_eq!(opened2.epoch(), 5);
        assert_eq!(val2.value, 500);

        // Higher-epoch slot 1 exceeding context bound (value > max_value) -> falls back to slot 0.
        SealedPage::seal_into(&make_test_page(100, 1001), &mut buf);
        block_on(dev.write_at(PAGE_SIZE as u64, &buf)).unwrap();
        let (opened3, val3) = block_on(AbPair::open_parsed::<ParsedTestPage, _>(&dev, 0, 1, 1000))
            .unwrap()
            .expect("picks intact slot 0 over higher-epoch out-of-bounds slot 1");
        assert_eq!(opened3.live_slot(), 0);
        assert_eq!(opened3.epoch(), 5);
        assert_eq!(val3.value, 500);
    }

    #[test]
    fn equal_epoch_tie_picks_slot_0_and_both_corrupt_returns_none() {
        let dev = MemDev::with_pages(2);
        // Blank device -> None.
        assert!(
            block_on(AbPair::open_parsed::<ParsedTestPage, _>(
                &dev,
                0,
                1,
                u64::MAX
            ))
            .unwrap()
            .is_none()
        );

        // Write equal epoch 7 into both slots with distinct values.
        let mut buf = AlignedBuf::new(PAGE_SIZE);
        SealedPage::seal_into(&make_test_page(7, 111), &mut buf);
        block_on(dev.write_at(0, &buf)).unwrap();
        SealedPage::seal_into(&make_test_page(7, 222), &mut buf);
        block_on(dev.write_at(PAGE_SIZE as u64, &buf)).unwrap();

        let (opened, val) = block_on(AbPair::open_parsed::<ParsedTestPage, _>(
            &dev,
            0,
            1,
            u64::MAX,
        ))
        .unwrap()
        .unwrap();
        assert_eq!(opened.live_slot(), 0);
        assert_eq!(opened.epoch(), 7);
        assert_eq!(val.value, 111);
    }
}
