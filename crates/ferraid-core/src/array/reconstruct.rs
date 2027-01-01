//! Codeword encoding, verification, minimal-parity concurrent survivor gather,
//! and erasure reconstruction for [`ArrayCore`].

use crate::blockdev::{
    AlignedBuf, BlockDev, BufRole, DevError, MaybeFilled, PooledBuf, ScratchPool, parity_solve_into,
};
use crate::disk::HealthyParity;
use crate::layout::SWEEP_CHUNK_BYTES;
use crate::parity::{
    DataShard, DataSlot, MAX_DATA_DISKS, MAX_PARITY, Parities, ParityKind, VerifyRequest,
};
use crate::sync::join::{join_opt_array, join2};

use super::{ArrayCore, ArrayError, DATA_IO_BATCH, join_parity_mut};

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
    /// All requested shards are populated in `member_bufs` (value = number of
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

/// Per-parity read state tracked across fallback rounds in
/// [`ArrayCore::try_reconstruct_span_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ParityReadState {
    /// Healthy parity not yet read (available as fallback).
    Unread,
    /// Healthy parity read into `member_bufs[n + j]`.
    Present,
    /// Non-healthy parity (`Failed`/`Absent`/`Syncing`) or failed fatally
    /// during this reconstruction.
    Unavailable,
}

/// Fast-path stack buffer capacity for common (`<= 16`-disk) arrays.
const FAST_DATA_DISKS: usize = 16;

impl<D: BlockDev> ArrayCore<D> {
    /// Encode the parity half of a codeword from the filled data `shards` into
    /// `parity_out` (one buffer per parity member), with zero heap allocations.
    pub(super) fn encode_parity(
        &self,
        shards: &[MaybeFilled],
        parity_out: &mut [MaybeFilled],
    ) -> Result<(), ArrayError> {
        self.encode_parity_with_override(shards, None, parity_out)
    }

    /// Encode parity shards from `shards`, optionally substituting `override_slot`
    /// (`(vdev_idx, slice)`) without copying `slice` into `shards`.
    pub(super) fn encode_parity_with_override<B: AsRef<MaybeFilled> + AsMut<MaybeFilled>>(
        &self,
        shards: &[B],
        override_slot: Option<(usize, &[u8])>,
        parity_out: &mut [B],
    ) -> Result<(), ArrayError> {
        assert_eq!(parity_out.len(), self.parity.len());
        if self.data.len() <= FAST_DATA_DISKS {
            self.encode_parity_with_cap::<FAST_DATA_DISKS, B>(shards, override_slot, parity_out)
        } else {
            self.encode_parity_wide(shards, override_slot, parity_out)
        }
    }

    #[inline(never)]
    fn encode_parity_wide<B: AsRef<MaybeFilled> + AsMut<MaybeFilled>>(
        &self,
        shards: &[B],
        override_slot: Option<(usize, &[u8])>,
        parity_out: &mut [B],
    ) -> Result<(), ArrayError> {
        self.encode_parity_with_cap::<MAX_DATA_DISKS, B>(shards, override_slot, parity_out)
    }

    #[inline(always)]
    fn encode_parity_with_cap<const CAP: usize, B: AsRef<MaybeFilled> + AsMut<MaybeFilled>>(
        &self,
        shards: &[B],
        override_slot: Option<(usize, &[u8])>,
        parity_out: &mut [B],
    ) -> Result<(), ArrayError> {
        let n = self.data.len();
        let mut data_roles = [const { DataShard::new(DataSlot::ZERO, BufRole::Absent) }; CAP];
        for (i, ((dst, d), b)) in data_roles[..n]
            .iter_mut()
            .zip(self.data.iter())
            .zip(shards.iter())
            .enumerate()
        {
            let slice = match override_slot {
                Some((ov_idx, ov_bytes)) if ov_idx == i => ov_bytes,
                _ => b
                    .as_ref()
                    .as_filled()
                    .expect("data shard must be filled before parity encode")
                    .as_slice(),
            };
            *dst = DataShard::new(d.slot(), BufRole::Input(slice));
        }
        let mut parity_roles: Parities<BufRole<'_>> = Parities::default();
        for (p, b) in self.parity.iter().zip(parity_out.iter_mut()) {
            parity_roles[p.kind()] = BufRole::Output(b.as_mut(), ());
        }
        parity_solve_into(&self.code, &mut data_roles[..n], parity_roles)?;
        Ok(())
    }

    /// Verify a healthy or degraded codeword synchronously on the call stack
    /// with zero scratch and zero heap allocations (kept out of async state
    /// machines).
    ///
    /// When `data_present` / `parity_present` are `None`, every configured data
    /// and parity shard must be filled. Otherwise, requires at least
    /// `missing_data + 1` present parity shards.
    pub(super) fn verify_codeword_sync(
        &self,
        shards: &[MaybeFilled],
        stored_parity: &[MaybeFilled],
        data_present: Option<&[bool]>,
        parity_present: Option<&[bool]>,
    ) -> Result<bool, ArrayError> {
        if self.data.len() <= FAST_DATA_DISKS {
            self.verify_codeword_with_cap::<FAST_DATA_DISKS>(
                shards,
                stored_parity,
                data_present,
                parity_present,
            )
        } else {
            self.verify_codeword_wide(shards, stored_parity, data_present, parity_present)
        }
    }

    #[inline(never)]
    fn verify_codeword_wide(
        &self,
        shards: &[MaybeFilled],
        stored_parity: &[MaybeFilled],
        data_present: Option<&[bool]>,
        parity_present: Option<&[bool]>,
    ) -> Result<bool, ArrayError> {
        self.verify_codeword_with_cap::<MAX_DATA_DISKS>(
            shards,
            stored_parity,
            data_present,
            parity_present,
        )
    }

    #[inline(always)]
    fn verify_codeword_with_cap<const CAP: usize>(
        &self,
        shards: &[MaybeFilled],
        stored_parity: &[MaybeFilled],
        data_present: Option<&[bool]>,
        parity_present: Option<&[bool]>,
    ) -> Result<bool, ArrayError> {
        let n = self.data.len();
        let p_len = self.parity.len();
        let missing_data = data_present.map_or(0, |dp| dp[..n].iter().filter(|&&ok| !ok).count());
        let present_parity =
            parity_present.map_or(p_len, |pp| pp[..p_len].iter().filter(|&&ok| ok).count());
        if present_parity <= missing_data {
            return Err(ArrayError::Geometry(
                "verify requires at least missing_data + 1 healthy parity disks",
            ));
        }

        let mut data_shards = [DataShard::new(DataSlot::ZERO, None); CAP];
        for (i, ((dst, d), b)) in data_shards[..n]
            .iter_mut()
            .zip(self.data.iter())
            .zip(shards[..n].iter())
            .enumerate()
        {
            let slice = if data_present.is_none_or(|dp| dp[i]) {
                Some(
                    b.as_filled()
                        .expect("present data shard must be filled for verify")
                        .as_slice(),
                )
            } else {
                None
            };
            *dst = DataShard::new(d.slot(), slice);
        }
        let mut parity = Parities::default();
        for (j, (p, b)) in self
            .parity
            .iter()
            .zip(stored_parity[..p_len].iter())
            .enumerate()
        {
            if parity_present.is_none_or(|pp| pp[j]) {
                parity[p.kind()] = Some(
                    b.as_filled()
                        .expect("present parity shard must be filled for verify")
                        .as_slice(),
                );
            }
        }
        Ok(self.code.verify(VerifyRequest {
            data: &data_shards[..n],
            parity,
        })?)
    }

    /// Reconstruct only the needed missing shards in `member_bufs`
    /// synchronously on the call stack with zero heap allocations (kept out of
    /// async state machines), omitting unneeded parity shards via
    /// [`crate::blockdev::parity_solve_into`].
    pub(super) fn reconstruct_codeword_sync<B: AsRef<MaybeFilled> + AsMut<MaybeFilled>>(
        &self,
        member_bufs: &mut [B],
        data_present: &[bool],
        parity_state: &[ParityReadState],
        reconstructed: &[bool],
    ) -> Result<(), ArrayError> {
        if self.data.len() <= FAST_DATA_DISKS {
            self.reconstruct_codeword_with_cap::<FAST_DATA_DISKS, B>(
                member_bufs,
                data_present,
                parity_state,
                reconstructed,
            )
        } else {
            self.reconstruct_codeword_wide(member_bufs, data_present, parity_state, reconstructed)
        }
    }

    #[inline(never)]
    fn reconstruct_codeword_wide<B: AsRef<MaybeFilled> + AsMut<MaybeFilled>>(
        &self,
        member_bufs: &mut [B],
        data_present: &[bool],
        parity_state: &[ParityReadState],
        reconstructed: &[bool],
    ) -> Result<(), ArrayError> {
        self.reconstruct_codeword_with_cap::<MAX_DATA_DISKS, B>(
            member_bufs,
            data_present,
            parity_state,
            reconstructed,
        )
    }

    #[inline(always)]
    fn reconstruct_codeword_with_cap<
        const CAP: usize,
        B: AsRef<MaybeFilled> + AsMut<MaybeFilled>,
    >(
        &self,
        member_bufs: &mut [B],
        data_present: &[bool],
        parity_state: &[ParityReadState],
        reconstructed: &[bool],
    ) -> Result<(), ArrayError> {
        let n = self.data.len();
        let (data_bufs, parity_bufs) = member_bufs.split_at_mut(n);
        let mut data_roles = [const { DataShard::new(DataSlot::ZERO, BufRole::Absent) }; CAP];
        let mut out_count = 0usize;

        for (i, ((dst, d), buf)) in data_roles[..n]
            .iter_mut()
            .zip(self.data.iter())
            .zip(data_bufs.iter_mut())
            .enumerate()
        {
            let role = if data_present[i] {
                let mf: &MaybeFilled = buf.as_mut();
                BufRole::Input(
                    mf.as_filled()
                        .expect("present data shard must be filled")
                        .as_slice(),
                )
            } else if reconstructed[i] {
                out_count += 1;
                BufRole::Output(buf.as_mut(), ())
            } else {
                BufRole::Absent
            };
            *dst = DataShard::new(d.slot(), role);
        }

        let mut parity_roles: Parities<BufRole<'_>> = Parities::default();
        for (j, (p, buf)) in self.parity.iter().zip(parity_bufs.iter_mut()).enumerate() {
            let role = if parity_state[j] == ParityReadState::Present {
                let mf: &MaybeFilled = buf.as_mut();
                BufRole::Input(
                    mf.as_filled()
                        .expect("present parity shard must be filled")
                        .as_slice(),
                )
            } else if reconstructed[n + j] {
                out_count += 1;
                BufRole::Output(buf.as_mut(), ())
            } else {
                BufRole::Absent
            };
            parity_roles[p.kind()] = role;
        }

        if out_count == 0 {
            return Ok(());
        }
        parity_solve_into(&self.code, &mut data_roles[..n], parity_roles)?;
        Ok(())
    }

    /// Pick exactly `count` unread healthy parity members in `P -> Q -> R`
    /// order, resetting their buffers to unfilled `span` and marking any newly
    /// non-healthy slots `Unavailable`. Returns `None` if fewer than `count`
    /// healthy unread parities remain.
    fn pick_unread_parities<B: AsRef<MaybeFilled> + AsMut<MaybeFilled>>(
        &self,
        count: usize,
        span: usize,
        parity_state: &mut [ParityReadState; MAX_PARITY],
        parity_bufs: &mut [B],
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
            if parity_state[j] != ParityReadState::Unread {
                continue;
            }
            if let Some(lease) = m.as_healthy() {
                parity_bufs[j].as_mut().reset_unfilled(span);
                leases[j] = Some(lease);
                picked += 1;
            } else {
                parity_state[j] = ParityReadState::Unavailable;
            }
        }
        (picked >= count).then_some(leases)
    }

    /// Minimal-parity concurrent survivor gather and reconstruction over an
    /// arbitrary `io_align`-aligned byte span `[off, off + span)`.
    ///
    /// - When `overwrite_vdev` is `Some(v)` (degraded reconstruct-write), `v`
    ///   is excluded from old-data reads; if ONLY `v` is missing (`missing <= 1`),
    ///   **0** parities are read and `solve` is skipped
    ///   (`Ok(ReconstructOutcome::Ready(0))`). If `>= 2` data disks are missing
    ///   (or a survivor fails fatally mid-read under `FallbackToParity`), reads
    ///   `missing` healthy parities and reconstructs all missing old data
    ///   shards into `member_bufs[0..N]`.
    /// - When `overwrite_vdev` is `None` (reads, self-healing, rebuild,
    ///   recovery), reads `missing` healthy parities (`0` when all data disks
    ///   are healthy) and reconstructs the shards required by `parity_mask`.
    /// - When `skip_healthy_vdev` is `Some(v)`, treats `v` as missing even
    ///   while still `Healthy` (used by read-error sector self-healing).
    /// - Under [`SurvivorDataPolicy::AbortOnFatalData`] (recovery), any fatal
    ///   read error on a healthy data disk — or loss of `Healthy` status
    ///   between Step 1 classification and Step 2 wave submission — drains the
    ///   active wave and concurrent parity branch and returns `Err(data_fatal)`
    ///   without conflating it with [`ReconstructOutcome::InsufficientParity`].
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn try_reconstruct_span_into<B: AsRef<MaybeFilled> + AsMut<MaybeFilled>>(
        &self,
        off: u64,
        span: usize,
        parity_mask: ParityMask,
        policy: SurvivorDataPolicy,
        skip_healthy_vdev: Option<usize>,
        overwrite_vdev: Option<usize>,
        member_bufs: &mut [B],
        reconstructed: &mut [bool],
    ) -> Result<ReconstructOutcome, ArrayError> {
        if span == 0 {
            return Err(ArrayError::InvalidRequest);
        }
        let n = self.data.len();
        let p = self.parity.len();
        let total = n + p;
        debug_assert_eq!(member_bufs.len(), total);
        debug_assert_eq!(reconstructed.len(), total);
        reconstructed.fill(false);

        let (data_bufs, parity_bufs) = member_bufs.split_at_mut(n);

        // Step 1: Classify data members (zero-extension past disk end vs
        // healthy vs already missing) and select only the minimal needed
        // healthy parities in `P -> Q -> R` order.
        let mut data_present = [false; MAX_DATA_DISKS];
        let mut expected_healthy = [false; MAX_DATA_DISKS];
        let mut initial_missing_data = 0usize;
        for (i, m) in self.data.iter().enumerate() {
            if overwrite_vdev == Some(i) {
                initial_missing_data += 1;
            } else if m.is_clearing_or_failed() || off >= m.len() {
                data_bufs[i].as_mut().fill_zero(span);
                data_present[i] = true;
            } else if skip_healthy_vdev == Some(i) || !m.healthy() {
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

        let mut parity_state = [ParityReadState::Unread; MAX_PARITY];
        let mut healthy_parities = 0usize;
        for (j, m) in self.parity.iter().enumerate() {
            if m.healthy() {
                healthy_parities += 1;
            } else {
                parity_state[j] = ParityReadState::Unavailable;
            }
        }
        if initial_needed_parity > healthy_parities {
            return Ok(ReconstructOutcome::InsufficientParity);
        }

        let Some(initial_parity_leases) =
            self.pick_unread_parities(initial_needed_parity, span, &mut parity_state, parity_bufs)
        else {
            return Ok(ReconstructOutcome::InsufficientParity);
        };

        // Step 2: Concurrently read all healthy data disks (excluding
        // `skip_healthy_vdev` / `overwrite_vdev`) and the selected
        // `initial_needed_parity` healthy parities (0 parities when all data
        // are healthy or on single-missing reconstruct-write!). Strictly
        // drain-all so no in-flight io_uring future drops early.
        let ((data_transient, data_fatal), parity_results) = {
            let parity_read_fut = join_parity_mut(&mut parity_bufs[..p], |j, buf| {
                initial_parity_leases[j].map(|lease| lease.read(off, buf.as_mut()))
            });
            let data_present_slice = &mut data_present[..n];
            let expected_healthy_slice = &expected_healthy[..n];
            let data_read_fut = async {
                let mut transient_err: Option<DevError> = None;
                let mut fatal_err: Option<DevError> = None;
                for (((data_chunk, bufs_chunk), present_chunk), expected_chunk) in self
                    .data
                    .chunks(DATA_IO_BATCH)
                    .zip(data_bufs.chunks_mut(DATA_IO_BATCH))
                    .zip(data_present_slice.chunks_mut(DATA_IO_BATCH))
                    .zip(expected_healthy_slice.chunks(DATA_IO_BATCH))
                {
                    let mut futs = [const { None }; DATA_IO_BATCH];
                    let mut missing_expected_healthy = false;
                    for (((dst, disk), buf), &was_healthy) in futs
                        .iter_mut()
                        .zip(data_chunk.iter())
                        .zip(bufs_chunk.iter_mut())
                        .zip(expected_chunk.iter())
                    {
                        if !was_healthy {
                            continue;
                        }
                        if let Some(lease) = disk.as_healthy() {
                            let b = buf.as_mut();
                            b.reset_unfilled(span);
                            *dst = Some(lease.read_zero_extended(off, b));
                        } else if policy == SurvivorDataPolicy::AbortOnFatalData {
                            missing_expected_healthy = true;
                            break;
                        }
                    }
                    let results = join_opt_array(futs).await;
                    for (k, res) in results.into_iter().enumerate() {
                        match res {
                            None => {}
                            Some(Ok(())) => present_chunk[k] = true,
                            // Fatal read error already self-marked the disk Failed:
                            // under `AbortOnFatalData`, latch the fatal error and
                            // abort after draining; under `FallbackToParity`, leave
                            // `present_chunk[k] == false` for Step 3 fallback.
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

        let mut parity_transient: Option<DevError> = None;
        for (j, res) in parity_results.into_iter().enumerate() {
            match res {
                None => {}
                Some(Ok(())) => parity_state[j] = ParityReadState::Present,
                Some(Err(e)) if e.is_fatal() => parity_state[j] = ParityReadState::Unavailable,
                Some(Err(e)) => {
                    parity_transient.get_or_insert(e);
                }
            }
        }
        if let Some(e) = data_fatal {
            return Err(e.into());
        }
        if let Some(e) = data_transient.or(parity_transient) {
            return Err(e.into());
        }

        // Step 3: Fallback loop — if any survivor read failed fatally (either a
        // data disk under `FallbackToParity` or one of the initially-selected
        // parities), preserve all already-read shards and read only the minimum
        // additional unread healthy parities (`P -> Q -> R`) needed to cover
        // `needed_parity`.
        let missing_data = data_present[..n].iter().filter(|&&ok| !ok).count();
        let needed_parity = needed_parity_for(missing_data);
        loop {
            let present_parity = parity_state[..p]
                .iter()
                .filter(|&&s| s == ParityReadState::Present)
                .count();
            if present_parity >= needed_parity {
                break;
            }
            let need_more = needed_parity - present_parity;
            let Some(next_leases) =
                self.pick_unread_parities(need_more, span, &mut parity_state, parity_bufs)
            else {
                return Ok(ReconstructOutcome::InsufficientParity);
            };

            let results = join_parity_mut(&mut parity_bufs[..p], |j, buf| {
                next_leases[j].map(|lease| lease.read(off, buf.as_mut()))
            })
            .await;
            let mut transient_err: Option<DevError> = None;
            for (j, res) in results.into_iter().enumerate() {
                match res {
                    None => {}
                    Some(Ok(())) => parity_state[j] = ParityReadState::Present,
                    Some(Err(e)) if e.is_fatal() => parity_state[j] = ParityReadState::Unavailable,
                    Some(Err(e)) => {
                        transient_err.get_or_insert(e);
                    }
                }
            }
            if let Some(e) = transient_err {
                return Err(e.into());
            }
        }

        // Single-missing reconstruct-write has all `N - 1` other data shards in
        // `data_bufs` and needs no RS inversion.
        if overwrite_vdev.is_some() && missing_data <= 1 {
            return Ok(ReconstructOutcome::Ready(0));
        }

        // Step 4: Mark ONLY the exact shards that must be reconstructed
        // (all missing data shards + every requested non-healthy parity bit in
        // `parity_mask`). Deliberately-skipped healthy parities stay false!
        let mut reconstructed_count = 0usize;
        for i in 0..n {
            if !data_present[i] {
                data_bufs[i].as_mut().reset_unfilled(span);
                reconstructed[i] = true;
                reconstructed_count += 1;
            }
        }
        for j in 0..p {
            if (parity_mask.0 & (1u8 << j)) != 0 && parity_state[j] == ParityReadState::Unavailable
            {
                parity_bufs[j].as_mut().reset_unfilled(span);
                reconstructed[n + j] = true;
                reconstructed_count += 1;
            }
        }
        if reconstructed_count == 0 {
            return Ok(ReconstructOutcome::Ready(0));
        }

        self.reconstruct_codeword_sync(
            member_bufs,
            &data_present[..n],
            &parity_state[..p],
            reconstructed,
        )?;

        if overwrite_vdev.is_none() {
            for (i, &was_rebuilt) in reconstructed[..n].iter().enumerate() {
                if was_rebuilt {
                    self.data[i].note_reconstructed(span as u64);
                }
            }
            for (j, &was_rebuilt) in reconstructed[n..total].iter().enumerate() {
                if was_rebuilt {
                    self.parity[j].note_reconstructed(span as u64);
                }
            }
        }
        Ok(ReconstructOutcome::Ready(reconstructed_count))
    }

    /// Thin `FallbackToParity` wrapper over [`Self::try_reconstruct_span_into`]
    /// mapping [`ReconstructOutcome::InsufficientParity`] to
    /// `Err(ArrayError::Dev(DevError::Dead))`.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn reconstruct_span_into<B: AsRef<MaybeFilled> + AsMut<MaybeFilled>>(
        &self,
        off: u64,
        span: usize,
        parity_mask: ParityMask,
        skip_healthy_vdev: Option<usize>,
        overwrite_vdev: Option<usize>,
        member_bufs: &mut [B],
        reconstructed: &mut [bool],
    ) -> Result<usize, ArrayError> {
        match self
            .try_reconstruct_span_into(
                off,
                span,
                parity_mask,
                SurvivorDataPolicy::FallbackToParity,
                skip_healthy_vdev,
                overwrite_vdev,
                member_bufs,
                reconstructed,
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
    ///
    /// On any error mid-loop (including chunk `k > 0`), the cursor drops
    /// without calling `finish()`, leaving `buf` in `Unfilled`.
    pub(super) async fn reconstruct_vdev_range_into<'b>(
        &self,
        vdev: usize,
        off: u64,
        buf: &'b mut MaybeFilled,
        skip_healthy_vdev: Option<usize>,
    ) -> Result<&'b AlignedBuf, ArrayError> {
        let total_len = buf.len();
        let end = off + total_len as u64;
        let n = self.data.len();
        let total = n + self.parity.len();
        let mut cur = off;
        let mut cursor = buf.start_fill();

        while cur < end {
            let raw_span = (end - cur).min(SWEEP_CHUNK_BYTES) as usize;
            let span = self.clamp_to_unhealthy_data_boundary(cur, raw_span);
            let mut member_bufs: Vec<PooledBuf<'_>> = (0..total)
                .map(|_| ScratchPool::take_pooled(&self.scratch, span))
                .collect();
            let mut reconstructed = [false; MAX_DATA_DISKS + MAX_PARITY];
            self.reconstruct_span_into(
                cur,
                span,
                ParityMask::NONE,
                skip_healthy_vdev,
                None,
                &mut member_bufs,
                &mut reconstructed[..total],
            )
            .await?;
            let filled = member_bufs[vdev]
                .as_filled()
                .expect("reconstructed vdev shard must be filled");
            cursor.write_next(&filled.as_slice()[..span]);
            cur += span as u64;
        }
        cursor.finish();
        Ok(buf.as_filled().expect("FillCursor finished"))
    }
}
