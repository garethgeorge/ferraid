//! Codeword encoding, verification, minimal-parity concurrent survivor gather,
//! and erasure reconstruction for [`ArrayCore`].

use crate::blockdev::{AlignedBuf, BlockDev, BufRole, DevError, MaybeFilled, parity_solve_into};
use crate::disk::HealthyParity;
use crate::disk::shard::{ShardMeta, ShardSlot, SlotId};
use crate::layout::SWEEP_CHUNK_BYTES;
use crate::parity::{
    DataShard, DataSlot, MAX_DATA_DISKS, MAX_PARITY, Parities, ParityKind, VerifyRequest,
};
use crate::sync::join::{join_opt_array, join2};

use super::{ArrayCore, ArrayError, DATA_IO_BATCH, VdevIdx, join_parity_mut};

/// Policy for handling a fatal read error (or loss of `Healthy` status between
/// classification and wave submission) on a data disk believed `Healthy` at the
/// start of [`ArrayCore::try_reconstruct_span_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SurvivorDataPolicy {
    /// Degrade the failed survivor and fall back to unread healthy parity
    /// (used by degraded reads, degraded writes, self-healing, rebuild, and
    /// parity sync).
    FallbackToParity,
    /// Drain the active wave and concurrent parity branch, then abort with the
    /// fatal data error (used by crash recovery: data disks believed healthy
    /// are ground truth and cannot be silently bypassed via parity).
    AbortOnFatalData,
}

/// Non-error outcome of [`ArrayCore::try_reconstruct_span_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReconstructOutcome {
    /// All requested shards are populated in `member_slots` (value = number of
    /// reconstructed missing shards, `0` when all data shards were already
    /// present or single-missing overwrite skipped RS inversion).
    Ready(usize),
    /// Fewer healthy parities remain than needed to cover the missing data
    /// shards (distinct from a fatal healthy-data read abort).
    InsufficientParity,
}

/// Bitmask of non-healthy parity slots (`1 << j`) that
/// [`ArrayCore::try_reconstruct_span_into`] should also reconstruct alongside
/// all missing data shards (`ParityMask::NONE` reconstructs missing data
/// shards only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ParityMask(pub u8);

impl ParityMask {
    pub(super) const NONE: Self = Self(0);
}

fn fold_parity_results(
    results: [Option<crate::blockdev::DevResult<()>>; MAX_PARITY],
    present_mask: &mut u8,
    unavailable_mask: &mut u8,
) -> Option<DevError> {
    let mut transient_err: Option<DevError> = None;
    for (j, res) in results.into_iter().enumerate() {
        match res {
            None => {}
            Some(Ok(())) => *present_mask |= 1u8 << j,
            Some(Err(e)) if e.is_fatal() => *unavailable_mask |= 1u8 << j,
            Some(Err(e)) => {
                transient_err.get_or_insert(e);
            }
        }
    }
    transient_err
}

/// Fast-path stack buffer capacity for common (`<= 16`-disk) arrays.
const FAST_DATA_DISKS: usize = 16;

impl<D: BlockDev> ArrayCore<D> {
    /// Encode the parity half of a codeword from the filled data `shards` into
    /// `parity_out` (one slot per parity member), with zero heap allocations.
    pub(super) fn encode_parity<B>(
        &self,
        off: u64,
        span: usize,
        shards: &[ShardSlot<B>],
        parity_out: &mut [ShardSlot<B>],
    ) -> Result<(), ArrayError>
    where
        B: AsRef<MaybeFilled<ShardMeta>> + AsMut<MaybeFilled<ShardMeta>>,
    {
        self.encode_parity_with_override(off, span, shards, None, parity_out)
    }

    /// Encode parity shards from `shards` (validating `Survivor | Reconstructed`
    /// provenance), optionally substituting `override_slot` (`(vdev_idx, slice)`)
    /// without copying `slice` into `shards`. Unconditionally resets every
    /// `parity_out` slot to `span` before encoding and stamps `Encoded`.
    pub(super) fn encode_parity_with_override<B>(
        &self,
        off: u64,
        span: usize,
        shards: &[ShardSlot<B>],
        override_slot: Option<(VdevIdx, &[u8])>,
        parity_out: &mut [ShardSlot<B>],
    ) -> Result<(), ArrayError>
    where
        B: AsRef<MaybeFilled<ShardMeta>> + AsMut<MaybeFilled<ShardMeta>>,
    {
        assert_eq!(parity_out.len(), self.parity.len());
        for p in &mut *parity_out {
            p.prepare(span);
        }
        if self.data.len() <= FAST_DATA_DISKS {
            self.encode_parity_with_cap::<FAST_DATA_DISKS, B>(
                off,
                span,
                shards,
                override_slot,
                parity_out,
            )
        } else {
            self.encode_parity_wide(off, span, shards, override_slot, parity_out)
        }
    }

    #[inline(never)]
    fn encode_parity_wide<B>(
        &self,
        off: u64,
        span: usize,
        shards: &[ShardSlot<B>],
        override_slot: Option<(VdevIdx, &[u8])>,
        parity_out: &mut [ShardSlot<B>],
    ) -> Result<(), ArrayError>
    where
        B: AsRef<MaybeFilled<ShardMeta>> + AsMut<MaybeFilled<ShardMeta>>,
    {
        self.encode_parity_with_cap::<MAX_DATA_DISKS, B>(
            off,
            span,
            shards,
            override_slot,
            parity_out,
        )
    }

    #[inline(always)]
    fn encode_parity_with_cap<const CAP: usize, B>(
        &self,
        off: u64,
        span: usize,
        shards: &[ShardSlot<B>],
        override_slot: Option<(VdevIdx, &[u8])>,
        parity_out: &mut [ShardSlot<B>],
    ) -> Result<(), ArrayError>
    where
        B: AsRef<MaybeFilled<ShardMeta>> + AsMut<MaybeFilled<ShardMeta>>,
    {
        let n = self.data.len();
        let mut data_roles =
            [const { DataShard::new(DataSlot::ZERO, BufRole::<'_, ShardMeta>::Absent) }; CAP];
        for ((dst, (vdev_idx, d)), s) in data_roles[..n]
            .iter_mut()
            .zip(self.data.enumerated())
            .zip(shards.iter())
        {
            let slice = match override_slot {
                Some((ov_idx, ov_bytes)) if ov_idx == vdev_idx => ov_bytes,
                _ => s
                    .old_codeword_data_buf(d.slot(), off, span)
                    .expect(
                        "data shard must hold Survivor or Reconstructed bytes before parity encode",
                    )
                    .as_slice(),
            };
            *dst = DataShard::new(d.slot(), BufRole::Input(slice));
        }
        let mut parity_roles: Parities<BufRole<'_, ShardMeta>> = Parities::default();
        for (p, slot) in self.parity.iter().zip(parity_out.iter_mut()) {
            parity_roles[p.kind()] = slot.into_parity_encode_output(p.kind(), off, span);
        }
        parity_solve_into(&self.code, &mut data_roles[..n], parity_roles)?;
        Ok(())
    }

    /// Verify a healthy or degraded codeword synchronously on the call stack
    /// with zero scratch and zero heap allocations (kept out of async state
    /// machines), strictly accepting `Survivor` shards.
    pub(super) fn verify_codeword_sync<B: AsRef<MaybeFilled<ShardMeta>>>(
        &self,
        off: u64,
        span: usize,
        data_slots: &[ShardSlot<B>],
        parity_slots: &[ShardSlot<B>],
    ) -> Result<bool, ArrayError> {
        if self.data.len() <= FAST_DATA_DISKS {
            self.verify_codeword_with_cap::<FAST_DATA_DISKS, B>(off, span, data_slots, parity_slots)
        } else {
            self.verify_codeword_wide(off, span, data_slots, parity_slots)
        }
    }

    #[inline(never)]
    fn verify_codeword_wide<B: AsRef<MaybeFilled<ShardMeta>>>(
        &self,
        off: u64,
        span: usize,
        data_slots: &[ShardSlot<B>],
        parity_slots: &[ShardSlot<B>],
    ) -> Result<bool, ArrayError> {
        self.verify_codeword_with_cap::<MAX_DATA_DISKS, B>(off, span, data_slots, parity_slots)
    }

    #[inline(always)]
    fn verify_codeword_with_cap<const CAP: usize, B: AsRef<MaybeFilled<ShardMeta>>>(
        &self,
        off: u64,
        span: usize,
        data_slots: &[ShardSlot<B>],
        parity_slots: &[ShardSlot<B>],
    ) -> Result<bool, ArrayError> {
        let n = self.data.len();
        let p_len = self.parity.len();
        let mut data_shards = [DataShard::new(DataSlot::ZERO, None); CAP];
        let mut missing_data = 0usize;
        for ((dst, d), s) in data_shards[..n]
            .iter_mut()
            .zip(self.data.iter())
            .zip(data_slots[..n].iter())
        {
            let slice = s
                .survivor_buf(SlotId::Data(d.slot()), off, span)
                .map(AlignedBuf::as_slice);
            if slice.is_none() {
                missing_data += 1;
            }
            *dst = DataShard::new(d.slot(), slice);
        }
        let mut parity = Parities::default();
        let mut present_parity = 0usize;
        for (p, s) in self.parity.iter().zip(parity_slots[..p_len].iter()) {
            if let Some(buf) = s.survivor_buf(SlotId::Parity(p.kind()), off, span) {
                parity[p.kind()] = Some(buf.as_slice());
                present_parity += 1;
            }
        }
        if present_parity <= missing_data {
            return Err(ArrayError::Geometry(
                "verify requires at least missing_data + 1 healthy parity disks",
            ));
        }
        Ok(self.code.verify(VerifyRequest {
            data: &data_shards[..n],
            parity,
        })?)
    }

    /// Reconstruct missing data shards and any parity slots in
    /// `parity_reconstruct_mask` synchronously on the call stack with zero heap
    /// allocations, deriving all roles strictly from `ShardSlot` provenance.
    /// Returns the number of output shards reconstructed.
    pub(super) fn reconstruct_codeword_sync<B>(
        &self,
        off: u64,
        span: usize,
        slots: &mut [ShardSlot<B>],
        parity_reconstruct_mask: ParityMask,
    ) -> Result<usize, ArrayError>
    where
        B: AsRef<MaybeFilled<ShardMeta>> + AsMut<MaybeFilled<ShardMeta>>,
    {
        if self.data.len() <= FAST_DATA_DISKS {
            self.reconstruct_codeword_with_cap::<FAST_DATA_DISKS, B>(
                off,
                span,
                slots,
                parity_reconstruct_mask,
            )
        } else {
            self.reconstruct_codeword_wide(off, span, slots, parity_reconstruct_mask)
        }
    }

    #[inline(never)]
    fn reconstruct_codeword_wide<B>(
        &self,
        off: u64,
        span: usize,
        slots: &mut [ShardSlot<B>],
        parity_reconstruct_mask: ParityMask,
    ) -> Result<usize, ArrayError>
    where
        B: AsRef<MaybeFilled<ShardMeta>> + AsMut<MaybeFilled<ShardMeta>>,
    {
        self.reconstruct_codeword_with_cap::<MAX_DATA_DISKS, B>(
            off,
            span,
            slots,
            parity_reconstruct_mask,
        )
    }

    #[inline(always)]
    fn reconstruct_codeword_with_cap<const CAP: usize, B>(
        &self,
        off: u64,
        span: usize,
        slots: &mut [ShardSlot<B>],
        parity_reconstruct_mask: ParityMask,
    ) -> Result<usize, ArrayError>
    where
        B: AsRef<MaybeFilled<ShardMeta>> + AsMut<MaybeFilled<ShardMeta>>,
    {
        let n = self.data.len();
        let (data_slots, parity_slots) = slots.split_at_mut(n);
        let mut data_roles =
            [const { DataShard::new(DataSlot::ZERO, BufRole::<'_, ShardMeta>::Absent) }; CAP];
        let mut out_count = 0usize;

        for ((dst, d), slot) in data_roles[..n]
            .iter_mut()
            .zip(self.data.iter())
            .zip(data_slots.iter_mut())
        {
            let (role, is_out) = slot.into_data_solve_role(d.slot(), off, span);
            out_count += usize::from(is_out);
            *dst = DataShard::new(d.slot(), role);
        }

        let mut parity_roles: Parities<BufRole<'_, ShardMeta>> = Parities::default();
        for (j, (p, slot)) in self.parity.iter().zip(parity_slots.iter_mut()).enumerate() {
            let want_out = (parity_reconstruct_mask.0 & (1u8 << j)) != 0;
            let (role, is_out) = slot.into_parity_solve_role(p.kind(), off, span, want_out);
            out_count += usize::from(is_out);
            parity_roles[p.kind()] = role;
        }

        if out_count == 0 {
            return Ok(0);
        }
        parity_solve_into(&self.code, &mut data_roles[..n], parity_roles)?;
        Ok(out_count)
    }

    /// Pick exactly `count` unread healthy parity members in `P -> Q -> R`
    /// order, marking any newly non-healthy slots in `unavailable_mask`.
    /// Returns `None` if fewer than `count` healthy unread parities remain.
    fn pick_unread_parities(
        &self,
        count: usize,
        present_mask: u8,
        unavailable_mask: &mut u8,
    ) -> Option<[Option<HealthyParity<'_, D>>; MAX_PARITY]> {
        let mut leases: [Option<HealthyParity<'_, D>>; MAX_PARITY] = [const { None }; MAX_PARITY];
        let mut picked = 0usize;
        for kind in ParityKind::ALL {
            if picked == count {
                break;
            }
            let Some((j, m)) = self
                .parity
                .iter()
                .enumerate()
                .find(|(_, m)| m.kind() == kind)
            else {
                continue;
            };
            let bit = 1u8 << j;
            if (*unavailable_mask & bit) != 0 || (present_mask & bit) != 0 {
                continue;
            }
            if let Some(lease) = m.as_healthy() {
                leases[j] = Some(lease);
                picked += 1;
            } else {
                *unavailable_mask |= bit;
            }
        }
        (picked >= count).then_some(leases)
    }

    /// Minimal-parity concurrent survivor gather and reconstruction over an
    /// arbitrary `io_align`-aligned byte span `[off, off + span)`.
    ///
    /// Unconditionally resets every slot in `slots` to unfilled `span` on entry
    /// so no stale provenance from a prior stripe can ever leak across stripes.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn try_reconstruct_span_into<B>(
        &self,
        off: u64,
        span: usize,
        parity_mask: ParityMask,
        policy: SurvivorDataPolicy,
        skip_healthy_vdev: Option<VdevIdx>,
        overwrite_vdev: Option<VdevIdx>,
        slots: &mut [ShardSlot<B>],
    ) -> Result<ReconstructOutcome, ArrayError>
    where
        B: AsRef<MaybeFilled<ShardMeta>> + AsMut<MaybeFilled<ShardMeta>>,
    {
        if span == 0 {
            return Err(ArrayError::InvalidRequest);
        }
        let n = self.data.len();
        let p = self.parity.len();
        let total = n + p;
        debug_assert_eq!(slots.len(), total);
        for s in &mut *slots {
            s.prepare(span);
        }

        let (data_slots, parity_slots) = slots.split_at_mut(n);

        // Step 1: Classify data members (zero-extension past disk end vs
        // healthy vs already missing) and select only the minimal needed
        // healthy parities in `P -> Q -> R` order.
        let mut expected_healthy = [false; MAX_DATA_DISKS];
        let mut initial_missing_data = 0usize;
        for (vdev_idx, m) in self.data.enumerated() {
            let i = vdev_idx.as_usize();
            if overwrite_vdev == Some(vdev_idx) {
                initial_missing_data += 1;
            } else if m.is_clearing_or_failed() || off >= m.len() {
                data_slots[i].fill_zero_survivor(off, span);
            } else if skip_healthy_vdev == Some(vdev_idx) || !m.healthy() {
                initial_missing_data += 1;
            } else {
                expected_healthy[i] = true;
            }
        }
        let needed_parity_for = |missing: usize| -> usize {
            if overwrite_vdev.is_some() && missing <= 1 {
                0
            } else {
                missing
            }
        };
        let initial_needed_parity = needed_parity_for(initial_missing_data);

        let mut parity_present_mask = 0u8;
        let mut parity_unavailable_mask = 0u8;
        let mut healthy_parities = 0usize;
        for (j, m) in self.parity.iter().enumerate() {
            if m.healthy() {
                healthy_parities += 1;
            } else {
                parity_unavailable_mask |= 1u8 << j;
            }
        }
        if initial_needed_parity > healthy_parities {
            return Ok(ReconstructOutcome::InsufficientParity);
        }

        let Some(initial_parity_leases) = self.pick_unread_parities(
            initial_needed_parity,
            parity_present_mask,
            &mut parity_unavailable_mask,
        ) else {
            return Ok(ReconstructOutcome::InsufficientParity);
        };

        // Step 2: Concurrently read all healthy data disks (excluding
        // `skip_healthy_vdev` / `overwrite_vdev`) and the selected
        // `initial_needed_parity` healthy parities (strictly drain-all).
        let ((data_transient, data_fatal), parity_results) = {
            let parity_read_fut = join_parity_mut(&mut parity_slots[..p], |j, slot| {
                initial_parity_leases[j].map(|lease| slot.read_parity(lease, off, span))
            });
            let expected_healthy_slice = &expected_healthy[..n];
            let data_read_fut = async {
                let mut transient_err: Option<DevError> = None;
                let mut fatal_err: Option<DevError> = None;
                for ((data_chunk, slots_chunk), expected_chunk) in self
                    .data
                    .chunks(DATA_IO_BATCH)
                    .zip(data_slots.chunks_mut(DATA_IO_BATCH))
                    .zip(expected_healthy_slice.chunks(DATA_IO_BATCH))
                {
                    let mut futs = [const { None }; DATA_IO_BATCH];
                    let mut missing_expected_healthy = false;
                    for (((dst, disk), slot), &was_healthy) in futs
                        .iter_mut()
                        .zip(data_chunk.iter())
                        .zip(slots_chunk.iter_mut())
                        .zip(expected_chunk.iter())
                    {
                        if !was_healthy {
                            continue;
                        }
                        if let Some(lease) = disk.as_healthy() {
                            *dst = Some(slot.read_data_zero_extended(lease, off, span));
                        } else if policy == SurvivorDataPolicy::AbortOnFatalData {
                            missing_expected_healthy = true;
                            break;
                        }
                    }
                    let results = join_opt_array(futs).await;
                    for res in results {
                        match res {
                            None | Some(Ok(())) => {}
                            // Fatal read error already self-marked the disk Failed:
                            // under `AbortOnFatalData`, latch the fatal error and
                            // abort after draining; under `FallbackToParity`, leave
                            // the slot unfilled for Step 3 fallback.
                            Some(Err(e)) if e.is_fatal() => {
                                if policy == SurvivorDataPolicy::AbortOnFatalData {
                                    fatal_err.get_or_insert(e);
                                }
                            }
                            Some(Err(e)) => {
                                transient_err.get_or_insert(e);
                            }
                        }
                    }
                    if missing_expected_healthy {
                        fatal_err.get_or_insert(DevError::Dead);
                    }
                    if transient_err.is_some() || fatal_err.is_some() {
                        break;
                    }
                }
                (transient_err, fatal_err)
            };
            join2(data_read_fut, parity_read_fut).await
        };

        let parity_transient = fold_parity_results(
            parity_results,
            &mut parity_present_mask,
            &mut parity_unavailable_mask,
        );
        if let Some(e) = data_fatal {
            return Err(e.into());
        }
        if let Some(e) = data_transient.or(parity_transient) {
            return Err(e.into());
        }

        // Step 3: Fallback loop — preserve already-read `Survivor` shards and
        // read only the minimum additional unread healthy parities (`P -> Q -> R`).
        let missing_data = data_slots[..n].iter().filter(|s| !s.is_filled()).count();
        let needed_parity = needed_parity_for(missing_data);
        loop {
            let present_parity = parity_present_mask.count_ones() as usize;
            if present_parity >= needed_parity {
                break;
            }
            let need_more = needed_parity - present_parity;
            let Some(next_leases) = self.pick_unread_parities(
                need_more,
                parity_present_mask,
                &mut parity_unavailable_mask,
            ) else {
                return Ok(ReconstructOutcome::InsufficientParity);
            };

            let results = join_parity_mut(&mut parity_slots[..p], |j, slot| {
                next_leases[j].map(|lease| slot.read_parity(lease, off, span))
            })
            .await;
            if let Some(e) = fold_parity_results(
                results,
                &mut parity_present_mask,
                &mut parity_unavailable_mask,
            ) {
                return Err(e.into());
            }
        }

        // Single-missing reconstruct-write has all `N - 1` other data shards in
        // `data_slots` and needs no RS inversion.
        if overwrite_vdev.is_some() && missing_data <= 1 {
            return Ok(ReconstructOutcome::Ready(0));
        }

        // Step 4: Reconstruct every unfilled data shard plus every requested
        // unavailable parity bit in `parity_mask`.
        let effective_parity_mask = ParityMask(parity_mask.0 & parity_unavailable_mask);
        let reconstructed_count =
            self.reconstruct_codeword_sync(off, span, slots, effective_parity_mask)?;

        if overwrite_vdev.is_none() && reconstructed_count > 0 {
            for (i, d) in self.data.iter().enumerate() {
                if slots[i]
                    .reconstructed_buf(SlotId::Data(d.slot()), off, span)
                    .is_some()
                {
                    d.note_reconstructed(span as u64);
                }
            }
            for (j, pm) in self.parity.iter().enumerate() {
                if slots[n + j]
                    .reconstructed_buf(SlotId::Parity(pm.kind()), off, span)
                    .is_some()
                {
                    pm.note_reconstructed(span as u64);
                }
            }
        }
        Ok(ReconstructOutcome::Ready(reconstructed_count))
    }

    /// Thin `FallbackToParity` wrapper over [`Self::try_reconstruct_span_into`]
    /// mapping [`ReconstructOutcome::InsufficientParity`] to
    /// `Err(ArrayError::Dev(DevError::Dead))`.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn reconstruct_span_into<B>(
        &self,
        off: u64,
        span: usize,
        parity_mask: ParityMask,
        skip_healthy_vdev: Option<VdevIdx>,
        overwrite_vdev: Option<VdevIdx>,
        slots: &mut [ShardSlot<B>],
    ) -> Result<usize, ArrayError>
    where
        B: AsRef<MaybeFilled<ShardMeta>> + AsMut<MaybeFilled<ShardMeta>>,
    {
        match self
            .try_reconstruct_span_into(
                off,
                span,
                parity_mask,
                SurvivorDataPolicy::FallbackToParity,
                skip_healthy_vdev,
                overwrite_vdev,
                slots,
            )
            .await?
        {
            ReconstructOutcome::Ready(count) => Ok(count),
            ReconstructOutcome::InsufficientParity => Err(ArrayError::Dev(DevError::Dead)),
        }
    }

    /// Reconstruct exact `[off, off + buf.len())` of `vdev` directly into `buf`
    /// via a [`crate::blockdev::FillCursor`] (chunked at [`SWEEP_CHUNK_BYTES`]
    /// only when `buf.len() > SWEEP_CHUNK_BYTES`, and split at non-healthy
    /// ragged data disk boundaries) under the caller's held stripe lock.
    pub(super) async fn reconstruct_vdev_range_into<'b>(
        &self,
        vdev: VdevIdx,
        off: u64,
        buf: &'b mut MaybeFilled,
        skip_healthy_vdev: Option<VdevIdx>,
    ) -> Result<&'b AlignedBuf, ArrayError> {
        let total_len = buf.len();
        let end = off + total_len as u64;
        let mut cur = off;
        let mut cursor = buf.start_fill();

        while cur < end {
            let raw_span = (end - cur).min(SWEEP_CHUNK_BYTES) as usize;
            let span = self.clamp_to_unhealthy_data_boundary(cur, raw_span);
            let mut member_slots = self.take_pooled_member_slots(span);
            self.reconstruct_span_into(
                cur,
                span,
                ParityMask::NONE,
                skip_healthy_vdev,
                None,
                &mut member_slots,
            )
            .await?;
            let filled = member_slots[vdev.as_usize()]
                .old_codeword_data_buf(self.data[vdev].slot(), cur, span)
                .expect("reconstructed vdev shard must be filled");
            cursor.write_next(&filled.as_slice()[..span]);
            cur += span as u64;
        }
        Ok(cursor.finish())
    }
}
