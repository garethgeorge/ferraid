//! Unified contiguous A/B torn-write state machine (`AbLayout` + `AbSlot`).
//!
//! Every persistent v2 A/B container uses one contiguous layout:
//! ```text
//! Slot A: [base_off                  .. base_off + slot_bytes)
//! Slot B: [base_off + slot_bytes     .. base_off + 2 * slot_bytes)
//! ```
//!
//! - `Config` & `TaskCheckpoints`: `base_off = 0`, `slot_bytes = META_SLOT_BYTES` (`512 KiB`,
//!   `1 MiB` total container == `DEFAULT_META_PARTITION_BYTES`).
//! - `IntentHeader` & `IntentBitmap(k)`: `slot_bytes = PAGE_SIZE` (`4 KiB`).
//!
//! Because `slot_bytes` is a fixed constant per format version (never derived from
//! `dev.len_bytes()`), partition growth (e.g. `gparted`) never shifts Slot B, and
//! single-page records always complete in 1 read / 1 write.

use core::fmt;

use crate::blockdev::{AlignedBuf, BlockDev, DevError, DevResult, MaybeFilled};
use crate::format::sealed::{
    Codec, FrameError, PAGE_SIZE, PageRole, SealedFrame, aligned_frame_len, is_all_zero,
};

/// Hardcoded per-slot size for v2 `Config` and `TaskCheckpoints` containers
/// (`512 KiB` per slot -> `1 MiB` minimum container).
pub const META_SLOT_BYTES: u64 = 512 * 1024;

/// Strictly two valid A/B slots (`A = 0`, `B = 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Slot {
    A = 0,
    B = 1,
}

impl Slot {
    pub const ALL: [Self; 2] = [Self::A, Self::B];

    pub const fn other(self) -> Self {
        match self {
            Self::A => Self::B,
            Self::B => Self::A,
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Validated contiguous A/B slot layout on a [`BlockDev`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbLayout {
    role: PageRole,
    base_off: u64,
    slot_bytes: u64,
}

impl AbLayout {
    /// Construct a contiguous A/B layout with `slot_bytes >= PAGE_SIZE` and
    /// `PAGE_SIZE`-aligned `base_off` and `slot_bytes`.
    pub const fn new(role: PageRole, base_off: u64, slot_bytes: u64) -> Self {
        assert!(slot_bytes >= PAGE_SIZE as u64);
        assert!(slot_bytes.is_multiple_of(PAGE_SIZE as u64));
        assert!(base_off.is_multiple_of(PAGE_SIZE as u64));
        match slot_bytes.checked_mul(2) {
            Some(total) => assert!(base_off.checked_add(total).is_some()),
            None => panic!("AbLayout slot_bytes * 2 overflow"),
        }
        Self {
            role,
            base_off,
            slot_bytes,
        }
    }

    /// Standard `512 KiB` A/B metadata layout (`1 MiB` container) for `Config`
    /// and `TaskCheckpoints`.
    pub const fn meta(role: PageRole) -> Self {
        Self::new(role, 0, META_SLOT_BYTES)
    }

    /// Single `4 KiB` A/B page pair at `base_off` (`IntentHeader`, `IntentBitmap`).
    pub const fn single_page(role: PageRole, base_off: u64) -> Self {
        Self::new(role, base_off, PAGE_SIZE as u64)
    }

    pub const fn role(&self) -> PageRole {
        self.role
    }

    pub const fn slot_bytes(&self) -> u64 {
        self.slot_bytes
    }

    pub const fn min_container_bytes(&self) -> u64 {
        self.base_off + self.slot_bytes * 2
    }

    pub const fn slot_off(&self, slot: Slot) -> u64 {
        self.base_off + (slot as u64) * self.slot_bytes
    }
}

/// Outcome of reading and decoding one A/B slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotRead<R, E> {
    OutOfRange,
    Blank,
    Corrupt(FrameError<E>),
    Valid(R),
}

/// Error from writing one A/B slot, distinguishing pre-flush write errors
/// (`DevWrite`: zero bytes guaranteed durable) from post-write flush errors
/// (`DevFlush`: bytes reached volatile cache before flush failed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AbSlotWriteError<E> {
    DevWrite(DevError),
    DevFlush(DevError),
    Frame(FrameError<E>),
    DeviceTooSmall { required: u64, available: u64 },
}

impl<E: fmt::Display> fmt::Display for AbSlotWriteError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DevWrite(e) => write!(f, "slot write failed: {e}"),
            Self::DevFlush(e) => write!(f, "slot flush failed: {e}"),
            Self::Frame(e) => write!(f, "slot frame error: {e}"),
            Self::DeviceTooSmall {
                required,
                available,
            } => write!(
                f,
                "device too small for A/B container ({available} B < {required} B)"
            ),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for AbSlotWriteError<E> {}

/// Tracks the live slot and monotonic epoch of an A/B pair on a [`BlockDev`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbSlot {
    layout: AbLayout,
    live_slot: Slot,
    epoch: u64,
}

impl AbSlot {
    pub fn new(layout: AbLayout, live_slot: Slot, epoch: u64) -> Self {
        Self {
            layout,
            live_slot,
            epoch,
        }
    }

    pub fn live_slot(&self) -> Slot {
        self.live_slot
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn slot_off(&self, slot: Slot) -> u64 {
        self.layout.slot_off(slot)
    }

    /// Read and decode both slots (`Slot::A` then `Slot::B`).
    /// Single-page frames complete in 1 read; multi-page frames read page 0 first,
    /// validate `payload_len <= slot_bytes - 32` strictly before allocating, and
    /// fetch the contiguous tail in 1 additional `read_at`.
    pub async fn read_slots<C: Codec, D: BlockDev>(
        dev: &D,
        layout: AbLayout,
    ) -> DevResult<[SlotRead<C::Value, C::Error>; 2]> {
        let dev_len = dev.len_bytes();
        let max_slot = usize::try_from(layout.slot_bytes).unwrap_or(usize::MAX);
        let mut page0 = MaybeFilled::new_unfilled(PAGE_SIZE);
        let mut out = [SlotRead::OutOfRange, SlotRead::OutOfRange];

        for slot in Slot::ALL {
            let off = layout.slot_off(slot);
            if off
                .checked_add(PAGE_SIZE as u64)
                .is_none_or(|e| e > dev_len)
            {
                continue;
            }
            page0.read_from(dev, off).await?;
            let page0_bytes = page0.as_filled().expect("read_from returned Ok").as_slice();
            if is_all_zero(page0_bytes) {
                out[slot.index()] = SlotRead::Blank;
                continue;
            }
            let plen =
                match SealedFrame::inspect_header::<C::Error>(page0_bytes, layout.role, max_slot) {
                    Ok(n) => n,
                    Err(e) => {
                        out[slot.index()] = SlotRead::Corrupt(e);
                        continue;
                    }
                };
            let Some(aligned_len) = aligned_frame_len(plen) else {
                out[slot.index()] = SlotRead::Corrupt(FrameError::PayloadTooLarge(plen as u32));
                continue;
            };
            if aligned_len == PAGE_SIZE {
                out[slot.index()] =
                    match SealedFrame::decode_aligned::<C>(layout.role, page0_bytes, max_slot) {
                        Ok(v) => SlotRead::Valid(v),
                        Err(e) => SlotRead::Corrupt(e),
                    };
                continue;
            }
            if off
                .checked_add(aligned_len as u64)
                .is_none_or(|e| e > dev_len)
            {
                out[slot.index()] = SlotRead::Corrupt(FrameError::Truncated);
                continue;
            }
            let tail_len = aligned_len - PAGE_SIZE;
            let mut tail = MaybeFilled::new_unfilled(tail_len);
            tail.read_from(dev, off + PAGE_SIZE as u64).await?;
            let tail_bytes = tail.as_filled().expect("read_from returned Ok").as_slice();
            let mut full = Vec::with_capacity(aligned_len);
            full.extend_from_slice(page0_bytes);
            full.extend_from_slice(tail_bytes);
            out[slot.index()] = match SealedFrame::decode_aligned::<C>(layout.role, &full, max_slot)
            {
                Ok(v) => SlotRead::Valid(v),
                Err(e) => SlotRead::Corrupt(e),
            };
        }
        Ok(out)
    }

    fn pick_winner<V, T, E, CE>(
        layout: AbLayout,
        slots: [SlotRead<V, CE>; 2],
        validate: &impl Fn(V) -> Result<(u64, T), E>,
    ) -> Option<(Self, T)> {
        let mut best: Option<(Slot, u64, T)> = None;
        for (slot, sr) in Slot::ALL.into_iter().zip(slots) {
            let SlotRead::Valid(v) = sr else { continue };
            let Ok((epoch, parsed)) = validate(v) else {
                continue;
            };
            if epoch == 0 {
                continue;
            }
            if best.as_ref().is_none_or(|(_, b_ep, _)| epoch > *b_ep) {
                best = Some((slot, epoch, parsed));
            }
        }
        best.map(|(slot, epoch, val)| (Self::new(layout, slot, epoch), val))
    }

    /// Read both slots, validate every `Valid` value BEFORE comparing epochs,
    /// and pick highest `epoch >= 1` (ties break to `Slot::A`).
    pub async fn open<C: Codec, T, E, D: BlockDev>(
        dev: &D,
        layout: AbLayout,
        validate: impl Fn(C::Value) -> Result<(u64, T), E>,
    ) -> DevResult<Option<(Self, T)>> {
        let slots = Self::read_slots::<C, D>(dev, layout).await?;
        Ok(Self::pick_winner(layout, slots, &validate))
    }

    /// Lockless slot reader with 1 bounded retry when neither slot decodes
    /// cleanly (excluding all-blank / out-of-range containers), closing both
    /// the 2-commit ABA race and concurrent `init_both` / variable-length torn
    /// writes.
    pub async fn read_slots_lockless<C: Codec, D: BlockDev>(
        dev: &D,
        layout: AbLayout,
    ) -> DevResult<[SlotRead<C::Value, C::Error>; 2]> {
        for attempt in 0..2 {
            let slots = Self::read_slots::<C, D>(dev, layout).await?;
            let should_retry = !slots.iter().any(|s| matches!(s, SlotRead::Valid(_)))
                && !matches!(
                    slots,
                    [SlotRead::Blank, SlotRead::Blank]
                        | [SlotRead::OutOfRange, SlotRead::OutOfRange]
                );
            if should_retry && attempt == 0 {
                continue;
            }
            return Ok(slots);
        }
        unreachable!()
    }

    /// Lockless reader helper: runs [`Self::read_slots_lockless`] and picks
    /// the highest valid epoch (`>= 1`). Returns `(winner, both_blank)`.
    pub async fn open_lockless<C: Codec, T, E, D: BlockDev>(
        dev: &D,
        layout: AbLayout,
        validate: impl Fn(C::Value) -> Result<(u64, T), E>,
    ) -> DevResult<(Option<(Self, T)>, bool)> {
        let slots = Self::read_slots_lockless::<C, D>(dev, layout).await?;
        let both_blank = matches!(slots, [SlotRead::Blank, SlotRead::Blank]);
        Ok((Self::pick_winner(layout, slots, &validate), both_blank))
    }

    /// Plan next write `(inactive_slot, slot_off, epoch + 1)` without mutating `self`.
    pub fn next_write_slot(&self) -> Option<(Slot, u64, u64)> {
        let target = self.live_slot.other();
        let next_epoch = self.epoch.checked_add(1)?;
        Some((target, self.layout.slot_off(target), next_epoch))
    }

    /// Advance `live_slot` and `epoch` strictly AFTER `dev.flush()` succeeds.
    pub fn commit_flip(&mut self, slot: Slot, new_epoch: u64) {
        self.live_slot = slot;
        self.epoch = new_epoch;
    }

    fn check_write_bounds<E>(dev_len: u64, layout: AbLayout) -> Result<(), AbSlotWriteError<E>> {
        let required = layout.min_container_bytes();
        if dev_len < required {
            return Err(AbSlotWriteError::DeviceTooSmall {
                required,
                available: dev_len,
            });
        }
        Ok(())
    }

    /// Write a pre-sealed contiguous `frame` to `slot` and flush, cleanly
    /// separating `DevWrite` from `DevFlush`.
    pub(crate) async fn write_frame<D: BlockDev, E>(
        dev: &D,
        layout: AbLayout,
        slot: Slot,
        frame: &AlignedBuf,
    ) -> Result<(), AbSlotWriteError<E>> {
        Self::check_write_bounds(dev.len_bytes(), layout)?;
        debug_assert!(frame.len() as u64 <= layout.slot_bytes);
        dev.write_at(layout.slot_off(slot), frame)
            .await
            .map_err(AbSlotWriteError::DevWrite)?;
        dev.flush().await.map_err(AbSlotWriteError::DevFlush)?;
        Ok(())
    }

    /// Encode `val` via `C::encode` and write + flush into `slot`.
    pub async fn write_slot<C: Codec, D: BlockDev>(
        dev: &D,
        layout: AbLayout,
        slot: Slot,
        val: &C::Value,
    ) -> Result<(), AbSlotWriteError<C::Error>> {
        Self::check_write_bounds(dev.len_bytes(), layout)?;
        let max_slot = usize::try_from(layout.slot_bytes).unwrap_or(usize::MAX);
        let frame = SealedFrame::encode_to_aligned::<C>(layout.role, val, max_slot)
            .map_err(AbSlotWriteError::Frame)?;
        Self::write_frame(dev, layout, slot, &frame).await
    }

    /// Initialize both slots (`Slot::A` @ `epoch = 1`, `Slot::B` @ `epoch = 2`)
    /// without flushing.
    pub async fn init_both_unflushed<C: Codec, D: BlockDev>(
        dev: &D,
        layout: AbLayout,
        mut make_val: impl FnMut(u64) -> C::Value,
    ) -> Result<Self, AbSlotWriteError<C::Error>> {
        Self::check_write_bounds(dev.len_bytes(), layout)?;
        let max_slot = usize::try_from(layout.slot_bytes).unwrap_or(usize::MAX);
        for (slot, ep) in [(Slot::A, 1u64), (Slot::B, 2u64)] {
            let val = make_val(ep);
            let frame = SealedFrame::encode_to_aligned::<C>(layout.role, &val, max_slot)
                .map_err(AbSlotWriteError::Frame)?;
            dev.write_at(layout.slot_off(slot), &frame)
                .await
                .map_err(AbSlotWriteError::DevWrite)?;
        }
        Ok(Self::new(layout, Slot::B, 2))
    }

    /// Initialize both slots (`epoch = 1` and `epoch = 2`) and flush.
    pub async fn init_both<C: Codec, D: BlockDev>(
        dev: &D,
        layout: AbLayout,
        make_val: impl FnMut(u64) -> C::Value,
    ) -> Result<Self, AbSlotWriteError<C::Error>> {
        let ab = Self::init_both_unflushed::<C, D>(dev, layout, make_val).await?;
        dev.flush().await.map_err(AbSlotWriteError::DevFlush)?;
        Ok(ab)
    }
}

#[cfg(test)]
mod tests {
    use serde::{Deserialize, Serialize};

    use super::*;
    use crate::format::sealed::Cbor;
    use crate::test_support::{MemDev, block_on};

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Rec {
        epoch: u64,
        data: String,
    }

    #[test]
    fn contiguous_single_and_multipage_lifecycle_fallback_and_bounds() {
        let layout = AbLayout::new(PageRole::Config, 0, 16 * 1024);
        let dev = MemDev::new(layout.min_container_bytes() as usize);

        // Blank device reports both_blank.
        let (win, both_blank) = block_on(AbSlot::open_lockless::<Cbor<Rec>, _, (), _>(
            &dev,
            layout,
            |r| Ok((r.epoch, r)),
        ))
        .unwrap();
        assert!(win.is_none() && both_blank);

        // Init both & verify epoch 2 wins in Slot::B.
        let mut ab = block_on(AbSlot::init_both::<Cbor<Rec>, _>(&dev, layout, |ep| Rec {
            epoch: ep,
            data: format!("v{ep}"),
        }))
        .unwrap();
        assert_eq!(ab.live_slot(), Slot::B);
        assert_eq!(ab.epoch(), 2);

        // Write multi-page (> 4 KiB) record to Slot::A at epoch 3.
        let (target, _, ep3) = ab.next_write_slot().unwrap();
        assert_eq!((target, ep3), (Slot::A, 3));
        let big = Rec {
            epoch: ep3,
            data: "A".repeat(9000),
        };
        block_on(AbSlot::write_slot::<Cbor<Rec>, _>(
            &dev, layout, target, &big,
        ))
        .unwrap();
        ab.commit_flip(target, ep3);

        let (opened, val) = block_on(AbSlot::open::<Cbor<Rec>, _, (), _>(&dev, layout, |r| {
            Ok((r.epoch, r))
        }))
        .unwrap()
        .unwrap();
        assert_eq!(opened, ab);
        assert_eq!(val, big);

        // Corrupt tail page of multi-page Slot::A -> falls back to intact Slot::B (epoch 2).
        dev.data.borrow_mut()[PAGE_SIZE + 128] ^= 0x55;
        let (fb, fb_val) = block_on(AbSlot::open::<Cbor<Rec>, _, (), _>(&dev, layout, |r| {
            Ok((r.epoch, r))
        }))
        .unwrap()
        .unwrap();
        assert_eq!(fb.live_slot(), Slot::B);
        assert_eq!(fb.epoch(), 2);
        assert_eq!(fb_val.data, "v2");

        // Shrink-back: overwrite Slot::A with 1-page record at epoch 4 (stale pages 1..2 ignored).
        let small4 = Rec {
            epoch: 4,
            data: "tiny".into(),
        };
        block_on(AbSlot::write_slot::<Cbor<Rec>, _>(
            &dev,
            layout,
            Slot::A,
            &small4,
        ))
        .unwrap();
        let (s4, v4) = block_on(AbSlot::open::<Cbor<Rec>, _, (), _>(&dev, layout, |r| {
            Ok((r.epoch, r))
        }))
        .unwrap()
        .unwrap();
        assert_eq!(
            (s4.live_slot(), s4.epoch(), v4.data.as_str()),
            (Slot::A, 4, "tiny")
        );

        // Semantic validation runs BEFORE epoch comparison: higher epoch rejected falls back.
        let bad5 = Rec {
            epoch: 5,
            data: "reject-me".into(),
        };
        block_on(AbSlot::write_slot::<Cbor<Rec>, _>(
            &dev,
            layout,
            Slot::B,
            &bad5,
        ))
        .unwrap();
        let (kept, _) = block_on(AbSlot::open::<Cbor<Rec>, _, (), _>(&dev, layout, |r| {
            if r.data == "reject-me" {
                Err(())
            } else {
                Ok((r.epoch, r))
            }
        }))
        .unwrap()
        .unwrap();
        assert_eq!((kept.live_slot(), kept.epoch()), (Slot::A, 4));

        // Equal-epoch tie breaks to Slot::A.
        let tie_b = Rec {
            epoch: 4,
            data: "b".into(),
        };
        block_on(AbSlot::write_slot::<Cbor<Rec>, _>(
            &dev,
            layout,
            Slot::B,
            &tie_b,
        ))
        .unwrap();
        let (tie, tie_val) = block_on(AbSlot::open::<Cbor<Rec>, _, (), _>(&dev, layout, |r| {
            Ok((r.epoch, r))
        }))
        .unwrap()
        .unwrap();
        assert_eq!((tie.live_slot(), tie_val.data.as_str()), (Slot::A, "tiny"));

        // Truncated backing (Slot::B out of range): Slot::A still readable; writes fail DeviceTooSmall.
        let short = MemDev::new(layout.slot_bytes() as usize);
        short.data.borrow_mut()[..PAGE_SIZE].copy_from_slice(&dev.data.borrow()[..PAGE_SIZE]);
        let slots = block_on(AbSlot::read_slots::<Cbor<Rec>, _>(&short, layout)).unwrap();
        assert!(matches!(slots[0], SlotRead::Valid(_)));
        assert!(matches!(slots[1], SlotRead::OutOfRange));
        assert!(matches!(
            block_on(AbSlot::write_slot::<Cbor<Rec>, _>(
                &short,
                layout,
                Slot::A,
                &small4
            )),
            Err(AbSlotWriteError::DeviceTooSmall { .. })
        ));

        // DevWrite vs DevFlush distinction.
        let eio = DevError::Io {
            errno: 5,
            transient: false,
        };
        dev.set_fail_flush(Some(eio));
        assert!(matches!(
            block_on(AbSlot::write_slot::<Cbor<Rec>, _>(
                &dev,
                layout,
                Slot::B,
                &small4
            )),
            Err(AbSlotWriteError::DevFlush(e)) if e == eio
        ));
        dev.set_fail_flush(None);
        dev.set_fail_write(Some(eio));
        assert!(matches!(
            block_on(AbSlot::write_slot::<Cbor<Rec>, _>(
                &dev,
                layout,
                Slot::B,
                &small4
            )),
            Err(AbSlotWriteError::DevWrite(e)) if e == eio
        ));

        // Overflow at u64::MAX returns None without mutating.
        assert_eq!(
            AbSlot::new(layout, Slot::A, u64::MAX).next_write_slot(),
            None
        );
    }
}
