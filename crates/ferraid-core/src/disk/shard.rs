//! Stripe-scoped shard buffer provenance tracking built directly on
//! [`MaybeFilled<ShardMeta>`].
//!
//! Every shard buffer in reconstruction, verification, scrub, recovery,
//! rebuild, parity sync, and RMW writes carries its exact [`SlotId`] plus a
//! single source of truth (`FillState<ShardMeta>`) recording the stripe byte
//! offset and [`ShardKind`] (`Survivor`, `Reconstructed`, or `Encoded`). There
//! are zero duplicate `filled: bool` / `reconstructed: bool` flags or wildcard
//! origin variants.

use std::future::Future;

use crate::blockdev::{AlignedBuf, BlockDev, BufRole, DevResult, MaybeFilled};
use crate::disk::data::HealthyData;
use crate::disk::parity::ParityLease;
use crate::parity::{DataSlot, ParityKind};

/// Typed member slot identity bound to a [`ShardSlot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotId {
    Data(DataSlot),
    Parity(ParityKind),
}

/// Exact provenance of a filled shard buffer within a stripe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShardKind {
    /// Read verbatim from a healthy backing disk or zero-extended past EOF /
    /// from an implicit-zero clearing data slot.
    Survivor,
    /// Produced by erasure reconstruction (`parity_solve_into`).
    Reconstructed,
    /// Freshly encoded parity produced from a complete data codeword or delta
    /// update (`parity_solve_into` / `parity_update_in_place`). Never trusted
    /// as a codeword input during erasure solve or verification.
    Encoded,
}

/// Fill metadata stored inside `MaybeFilled<ShardMeta>`.
///
/// `ShardKind`'s unused enum discriminants give `FillState<ShardMeta>` a niche
/// (`size_of::<MaybeFilled<ShardMeta>>() == 40`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShardMeta {
    off: u64,
    kind: ShardKind,
}

/// Slot-tagged shard buffer whose fill state and provenance live strictly
/// inside `buf`'s [`MaybeFilled<ShardMeta>`].
pub(crate) struct ShardSlot<B> {
    id: SlotId,
    buf: B,
}

impl<B> ShardSlot<B> {
    pub(crate) fn new_data(slot: DataSlot, buf: B) -> Self {
        Self {
            id: SlotId::Data(slot),
            buf,
        }
    }

    pub(crate) fn new_parity(kind: ParityKind, buf: B) -> Self {
        Self {
            id: SlotId::Parity(kind),
            buf,
        }
    }
}

impl<B: AsRef<MaybeFilled<ShardMeta>>> ShardSlot<B> {
    pub(crate) fn len(&self) -> usize {
        self.buf.as_ref().len()
    }

    pub(crate) fn is_filled(&self) -> bool {
        self.buf.as_ref().is_filled()
    }

    #[cfg(test)]
    pub(crate) fn addr(&self) -> usize {
        self.buf.as_ref().addr()
    }

    fn check_filled_meta(
        &self,
        expected_id: SlotId,
        off: u64,
        span: usize,
        ctx: &str,
    ) -> Option<ShardKind> {
        assert_eq!(self.id, expected_id, "{ctx} slot id mismatch");
        let (buf, meta) = self.buf.as_ref().filled_meta()?;
        assert_eq!(meta.off, off, "{ctx} offset mismatch for {expected_id:?}");
        assert_eq!(buf.len(), span, "{ctx} span mismatch for {expected_id:?}");
        Some(meta.kind)
    }

    fn checked_buf(
        &self,
        expected_id: SlotId,
        off: u64,
        span: usize,
    ) -> Option<(&AlignedBuf, ShardKind)> {
        let kind = self.check_filled_meta(expected_id, off, span, "shard")?;
        let buf = self.buf.as_ref().as_filled().expect("checked filled");
        Some((buf, kind))
    }

    /// Borrow a filled `Survivor` buffer matching `(expected_id, off, span)`.
    pub(crate) fn survivor_buf(
        &self,
        expected_id: SlotId,
        off: u64,
        span: usize,
    ) -> Option<&AlignedBuf> {
        let (buf, kind) = self.checked_buf(expected_id, off, span)?;
        (kind == ShardKind::Survivor).then_some(buf)
    }

    /// Borrow a filled `Survivor` or `Reconstructed` data buffer matching
    /// `(expected_slot, off, span)` for parity encoding or range output.
    pub(crate) fn old_codeword_data_buf(
        &self,
        expected_slot: DataSlot,
        off: u64,
        span: usize,
    ) -> Option<&AlignedBuf> {
        let (buf, kind) = self.checked_buf(SlotId::Data(expected_slot), off, span)?;
        matches!(kind, ShardKind::Survivor | ShardKind::Reconstructed).then_some(buf)
    }

    /// Borrow a filled `Reconstructed` buffer matching `(expected_id, off, span)`.
    pub(crate) fn reconstructed_buf(
        &self,
        expected_id: SlotId,
        off: u64,
        span: usize,
    ) -> Option<&AlignedBuf> {
        let (buf, kind) = self.checked_buf(expected_id, off, span)?;
        (kind == ShardKind::Reconstructed).then_some(buf)
    }

    /// Borrow a filled `Encoded` parity buffer matching `(expected_kind, off, span)`.
    pub(crate) fn encoded_buf(
        &self,
        expected_kind: ParityKind,
        off: u64,
        span: usize,
    ) -> Option<&AlignedBuf> {
        let (buf, kind) = self.checked_buf(SlotId::Parity(expected_kind), off, span)?;
        (kind == ShardKind::Encoded).then_some(buf)
    }
}

impl<B: AsRef<MaybeFilled<ShardMeta>> + AsMut<MaybeFilled<ShardMeta>>> ShardSlot<B> {
    /// Demote to unfilled and set visible length to `span` (`<= capacity()`).
    pub(crate) fn prepare(&mut self, span: usize) {
        self.buf.as_mut().reset_unfilled(span);
    }

    /// Zero-fill `span` bytes and stamp `Survivor` provenance at `off`.
    pub(crate) fn fill_zero_survivor(&mut self, off: u64, span: usize) {
        self.buf.as_mut().fill_zero_with(
            span,
            ShardMeta {
                off,
                kind: ShardKind::Survivor,
            },
        );
    }

    /// Shrink a filled shard buffer to `len` while preserving its metadata.
    pub(crate) fn truncate_filled(&mut self, len: usize) {
        self.buf.as_mut().truncate_filled(len);
    }

    /// Build a [`BufRole`] for a data shard in `parity_solve_into`.
    ///
    /// Returns `(role, is_output)`. Filled buffers must be `Survivor` at
    /// `(expected, off, span)`; unfilled buffers become `Output(..., Reconstructed)`.
    // Borrows self mutably without moving the underlying pinned AlignedBuf.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn into_data_solve_role(
        &mut self,
        expected: DataSlot,
        off: u64,
        span: usize,
    ) -> (BufRole<'_, ShardMeta>, bool) {
        let kind_opt = self.check_filled_meta(SlotId::Data(expected), off, span, "data solve");
        let mf = self.buf.as_mut();
        match kind_opt {
            Some(kind) => {
                assert_eq!(
                    kind,
                    ShardKind::Survivor,
                    "data solve input must be Survivor for {expected:?}, got {kind:?}"
                );
                (
                    BufRole::Input(mf.as_filled().expect("checked filled").as_slice()),
                    false,
                )
            }
            None => {
                assert_eq!(
                    mf.len(),
                    span,
                    "data solve output span mismatch for {expected:?}"
                );
                (
                    BufRole::Output(
                        mf,
                        ShardMeta {
                            off,
                            kind: ShardKind::Reconstructed,
                        },
                    ),
                    true,
                )
            }
        }
    }

    /// Build a [`BufRole`] for a parity shard in `parity_solve_into`.
    ///
    /// Returns `(role, is_output)`. When `want_out` is true, requests
    /// `Output(..., Reconstructed)` (refusing to overwrite a `Survivor`). When
    /// `want_out` is false, strictly accepts `Survivor` as `Input` and maps
    /// `Unfilled`, `Encoded`, and `Reconstructed` to `Absent`.
    // Borrows self mutably without moving the underlying pinned AlignedBuf.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn into_parity_solve_role(
        &mut self,
        expected: ParityKind,
        off: u64,
        span: usize,
        want_out: bool,
    ) -> (BufRole<'_, ShardMeta>, bool) {
        let kind_opt = self.check_filled_meta(SlotId::Parity(expected), off, span, "parity solve");
        let mf = self.buf.as_mut();
        if want_out {
            if let Some(kind) = kind_opt {
                assert_ne!(
                    kind,
                    ShardKind::Survivor,
                    "refusing to overwrite Survivor parity {expected:?} during solve"
                );
            }
            assert_eq!(
                mf.len(),
                span,
                "parity solve output span mismatch for {expected:?}"
            );
            (
                BufRole::Output(
                    mf,
                    ShardMeta {
                        off,
                        kind: ShardKind::Reconstructed,
                    },
                ),
                true,
            )
        } else if kind_opt == Some(ShardKind::Survivor) {
            (
                BufRole::Input(mf.as_filled().expect("checked filled").as_slice()),
                false,
            )
        } else {
            (BufRole::Absent, false)
        }
    }

    /// Build an `Output(..., Encoded)` role for parity encoding.
    // Borrows self mutably without moving the underlying pinned AlignedBuf.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn into_parity_encode_output(
        &mut self,
        expected: ParityKind,
        off: u64,
        span: usize,
    ) -> BufRole<'_, ShardMeta> {
        assert_eq!(
            self.id,
            SlotId::Parity(expected),
            "parity encode slot mismatch"
        );
        let mf = self.buf.as_mut();
        assert_eq!(
            mf.len(),
            span,
            "parity encode span mismatch for {expected:?}"
        );
        BufRole::Output(
            mf,
            ShardMeta {
                off,
                kind: ShardKind::Encoded,
            },
        )
    }

    /// Verify `(expected, off, span, expect_kind)` and return the underlying
    /// buffer paired with its target `new_kind` metadata for transactional
    /// [`crate::blockdev::parity_update_in_place`].
    // Borrows self mutably without moving the underlying pinned AlignedBuf.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn into_parity_update_target(
        &mut self,
        expected: ParityKind,
        off: u64,
        span: usize,
        expect_kind: ShardKind,
        new_kind: ShardKind,
    ) -> (&mut MaybeFilled<ShardMeta>, ShardMeta) {
        let kind = self
            .check_filled_meta(SlotId::Parity(expected), off, span, "parity update")
            .expect("parity update target must be filled");
        assert_eq!(
            kind, expect_kind,
            "parity update kind mismatch for {expected:?}"
        );
        (
            self.buf.as_mut(),
            ShardMeta {
                off,
                kind: new_kind,
            },
        )
    }

    /// Zero-extended read from a healthy data lease, stamping `Survivor`
    /// provenance at `off` strictly on `Ok(())`.
    pub(crate) fn read_data_zero_extended<D: BlockDev>(
        &mut self,
        lease: HealthyData<'_, D>,
        off: u64,
        span: usize,
    ) -> impl Future<Output = DevResult<()>> {
        assert_eq!(
            self.id,
            SlotId::Data(lease.slot()),
            "read_data_zero_extended slot mismatch"
        );
        let mf = self.buf.as_mut();
        mf.reset_unfilled(span);
        lease.read_zero_extended_with(
            off,
            mf,
            ShardMeta {
                off,
                kind: ShardKind::Survivor,
            },
        )
    }

    /// Exact read from a healthy data lease, stamping `Survivor` provenance at
    /// `off` strictly on `Ok(())`.
    pub(crate) fn read_data<D: BlockDev>(
        &mut self,
        lease: HealthyData<'_, D>,
        off: u64,
        span: usize,
    ) -> impl Future<Output = DevResult<()>> {
        assert_eq!(
            self.id,
            SlotId::Data(lease.slot()),
            "read_data slot mismatch"
        );
        let mf = self.buf.as_mut();
        mf.reset_unfilled(span);
        lease.read_with(
            off,
            mf,
            ShardMeta {
                off,
                kind: ShardKind::Survivor,
            },
        )
    }

    /// Read from a parity lease, stamping `Survivor` provenance at `off`
    /// strictly on `Ok(())`.
    pub(crate) fn read_parity<D: BlockDev, const REQUIRE_HEALTHY: bool>(
        &mut self,
        lease: ParityLease<'_, D, REQUIRE_HEALTHY>,
        off: u64,
        span: usize,
    ) -> impl Future<Output = DevResult<()>> {
        assert_eq!(
            self.id,
            SlotId::Parity(lease.kind()),
            "read_parity slot mismatch"
        );
        let mf = self.buf.as_mut();
        mf.reset_unfilled(span);
        lease.read_with(
            off,
            mf,
            ShardMeta {
                off,
                kind: ShardKind::Survivor,
            },
        )
    }

    #[cfg(test)]
    pub(crate) fn fill_from_slice_with_kind(&mut self, off: u64, kind: ShardKind, src: &[u8]) {
        self.buf
            .as_mut()
            .fill_from_slice_with(src, ShardMeta { off, kind });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_slot_rejects_encoded_as_survivor_and_maps_encoded_absent_in_solve() {
        let p_kind = ParityKind::P;
        let mut slot = ShardSlot::new_parity(p_kind, MaybeFilled::new_unfilled(4096));
        slot.fill_from_slice_with_kind(0, ShardKind::Encoded, &[0xAB; 4096]);
        assert!(slot.encoded_buf(p_kind, 0, 4096).is_some());
        assert!(slot.survivor_buf(SlotId::Parity(p_kind), 0, 4096).is_none());
        assert!(
            slot.reconstructed_buf(SlotId::Parity(p_kind), 0, 4096)
                .is_none()
        );

        let (role, is_out) = slot.into_parity_solve_role(p_kind, 0, 4096, false);
        assert!(!is_out);
        assert!(matches!(role, BufRole::Absent));
    }

    #[test]
    #[should_panic(expected = "shard slot id mismatch")]
    fn shard_slot_panics_on_mismatched_slot_id() {
        let d0 = DataSlot::new(0).unwrap();
        let d1 = DataSlot::new(1).unwrap();
        let mut slot = ShardSlot::new_data(d0, MaybeFilled::new_unfilled(4096));
        slot.fill_zero_survivor(0, 4096);
        let _ = slot.survivor_buf(SlotId::Data(d1), 0, 4096);
    }

    #[test]
    #[should_panic(expected = "shard offset mismatch")]
    fn shard_slot_panics_on_mismatched_offset() {
        let d0 = DataSlot::new(0).unwrap();
        let mut slot = ShardSlot::new_data(d0, MaybeFilled::new_unfilled(4096));
        slot.fill_zero_survivor(0, 4096);
        let _ = slot.survivor_buf(SlotId::Data(d0), 4096, 4096);
    }

    #[test]
    #[should_panic(expected = "data solve input must be Survivor")]
    fn shard_slot_panics_on_non_survivor_data_solve_input() {
        let d0 = DataSlot::new(0).unwrap();
        let mut slot = ShardSlot::new_data(d0, MaybeFilled::new_unfilled(4096));
        slot.fill_from_slice_with_kind(0, ShardKind::Reconstructed, &[0x11; 4096]);
        let _ = slot.into_data_solve_role(d0, 0, 4096);
    }

    #[test]
    #[should_panic(expected = "refusing to overwrite Survivor parity")]
    fn shard_slot_refuses_to_overwrite_survivor_parity_in_solve() {
        let mut slot = ShardSlot::new_parity(ParityKind::P, MaybeFilled::new_unfilled(4096));
        slot.fill_zero_survivor(0, 4096);
        let _ = slot.into_parity_solve_role(ParityKind::P, 0, 4096, true);
    }

    #[test]
    #[should_panic(expected = "shard slot id mismatch")]
    fn shard_slot_panics_on_mismatched_slot_id_when_unfilled() {
        let d0 = DataSlot::new(0).unwrap();
        let d1 = DataSlot::new(1).unwrap();
        let slot = ShardSlot::new_data(d0, MaybeFilled::new_unfilled(4096));
        let _ = slot.survivor_buf(SlotId::Data(d1), 0, 4096);
    }

    #[test]
    #[should_panic(expected = "data solve output span mismatch")]
    fn shard_slot_panics_on_unfilled_data_output_span_mismatch() {
        let d0 = DataSlot::new(0).unwrap();
        let mut slot = ShardSlot::new_data(d0, MaybeFilled::new_unfilled(4096));
        let _ = slot.into_data_solve_role(d0, 0, 8192);
    }

    #[test]
    #[should_panic(expected = "parity solve output span mismatch")]
    fn shard_slot_panics_on_unfilled_parity_output_span_mismatch() {
        let mut slot = ShardSlot::new_parity(ParityKind::P, MaybeFilled::new_unfilled(4096));
        let _ = slot.into_parity_solve_role(ParityKind::P, 0, 8192, true);
    }

    #[test]
    #[should_panic(expected = "parity update kind mismatch")]
    fn shard_slot_panics_on_parity_update_kind_mismatch() {
        let mut slot = ShardSlot::new_parity(ParityKind::P, MaybeFilled::new_unfilled(4096));
        slot.fill_from_slice_with_kind(0, ShardKind::Encoded, &[0x22; 4096]);
        let _ = slot.into_parity_update_target(
            ParityKind::P,
            0,
            4096,
            ShardKind::Survivor,
            ShardKind::Encoded,
        );
    }
}
