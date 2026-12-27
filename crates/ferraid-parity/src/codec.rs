//! Order-independent, topology-checked [`ParityCode`] encoder, delta updater,
//! verifier, and erasure decoder.

use std::fmt;

use crate::gf256::{gf_coeff, gf_inv, invert_gf_matrix};
use crate::simd::{Dispatch, KernelOps, dispatch_run};
use crate::{
    DataShard, DataSlot, MAX_DATA_DISKS, MAX_PARITY, ParityError, ParityKind, ParityShard,
    ParityShardMut, Shard, ShardId, ShardMut,
};

/// Unified `GF(2^8)` `P`/`Q`/`R` parity coder for `N` data + `P <= 3` parity
/// shards.
///
/// Construct with [`ParityCode::new`] (dense slots `0..N`, `[P, Q, R][..P]`) or
/// [`ParityCode::with_slots`] (explicit non-empty subsets of [`DataSlot`]s and
/// [`ParityKind`]s). Construction performs zero heap allocations. All
/// operations accept shards in any slice order and validate exact topology
/// membership with zero steady-state heap allocations.
pub struct ParityCode {
    data_mask: [u64; 4],
    parity_mask: u8,
    parity_kinds: [ParityKind; MAX_PARITY],
    num_parity: usize,
    dispatch: Dispatch,
    /// Reusable scratch buffers for [`ParityCode::verify`] and syndrome
    /// accumulation in [`ParityCode::reconstruct`].
    scratch: [Vec<u8>; MAX_PARITY],
}

struct DebugDataSlots([u64; 4]);

impl fmt::Debug for DebugDataSlots {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = f.debug_list();
        for (word_idx, &word) in self.0.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                let slot = (word_idx * 64 + bit) as u8;
                if let Ok(ds) = DataSlot::new(slot) {
                    list.entry(&ds);
                }
                w &= w - 1;
            }
        }
        list.finish()
    }
}

impl fmt::Debug for ParityCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParityCode")
            .field("data_slots", &DebugDataSlots(self.data_mask))
            .field("parity_kinds", &self.parity_kinds())
            .field("is_xor", &self.is_xor())
            .finish()
    }
}

impl ParityCode {
    /// Build a coder for `num_data` data shards (dense slots `0..num_data`)
    /// and `num_parity` parity shards (`ParityKind::ALL[..num_parity]`).
    ///
    /// Supports `1..=255` data shards and `1..=3` parity shards. Performs zero
    /// heap allocations.
    pub fn new(num_data: usize, num_parity: usize) -> Result<Self, ParityError> {
        if num_data == 0 {
            return Err(ParityError::NoDataDisks);
        }
        if num_parity == 0 {
            return Err(ParityError::NoParityDisks);
        }
        if num_data > MAX_DATA_DISKS || num_parity > MAX_PARITY {
            return Err(ParityError::UnsupportedShardCount {
                num_data,
                num_parity,
            });
        }

        let mut data_mask = [0u64; 4];
        for i in 0..num_data {
            data_mask[i / 64] |= 1u64 << (i % 64);
        }

        let parity_kinds = ParityKind::ALL;
        let mut parity_mask = 0u8;
        for kind in parity_kinds.iter().take(num_parity) {
            parity_mask |= 1u8 << kind.as_u8();
        }

        Ok(Self {
            data_mask,
            parity_mask,
            parity_kinds,
            num_parity,
            dispatch: Dispatch::new(),
            scratch: [Vec::new(), Vec::new(), Vec::new()],
        })
    }

    /// Build a coder with explicit `GF(2^8)` [`DataSlot`]s (unique values in
    /// `0..=254`) and [`ParityKind`]s (unique non-empty subset of `{P, Q, R}`).
    ///
    /// Input order does not matter: configured data slots and parity kinds are
    /// stored canonically in ascending order. Performs zero heap allocations.
    pub fn with_slots(
        data_slots: &[DataSlot],
        parity_kinds: &[ParityKind],
    ) -> Result<Self, ParityError> {
        if data_slots.is_empty() {
            return Err(ParityError::NoDataDisks);
        }
        if parity_kinds.is_empty() {
            return Err(ParityError::NoParityDisks);
        }
        if data_slots.len() > MAX_DATA_DISKS || parity_kinds.len() > MAX_PARITY {
            return Err(ParityError::UnsupportedShardCount {
                num_data: data_slots.len(),
                num_parity: parity_kinds.len(),
            });
        }

        let mut data_mask = [0u64; 4];
        for &slot in data_slots {
            if !mark_data_slot(&mut data_mask, slot) {
                return Err(ParityError::DuplicateDataSlot { slot });
            }
        }

        let mut parity_mask = 0u8;
        for &kind in parity_kinds {
            if !mark_parity_kind(&mut parity_mask, kind) {
                return Err(ParityError::DuplicateParityKind { kind });
            }
        }

        let mut canonical_parity = [ParityKind::P; MAX_PARITY];
        let mut num_parity = 0usize;
        for kind in ParityKind::ALL {
            if (parity_mask & (1u8 << kind.as_u8())) != 0 {
                canonical_parity[num_parity] = kind;
                num_parity += 1;
            }
        }

        Ok(Self {
            data_mask,
            parity_mask,
            parity_kinds: canonical_parity,
            num_parity,
            dispatch: Dispatch::new(),
            scratch: [Vec::new(), Vec::new(), Vec::new()],
        })
    }

    /// Canonical ascending slice of configured parity kinds.
    fn parity_kinds(&self) -> &[ParityKind] {
        &self.parity_kinds[..self.num_parity]
    }

    /// Whether `id` belongs to this coder's configured topology.
    fn contains(&self, id: ShardId) -> bool {
        match id {
            ShardId::Data(slot) => {
                let s = slot.get();
                (self.data_mask[(s / 64) as usize] & (1u64 << (s % 64))) != 0
            }
            ShardId::Parity(kind) => (self.parity_mask & (1u8 << kind.as_u8())) != 0,
        }
    }

    /// Whether this coder is strictly single-parity XOR (`[ParityKind::P]`).
    ///
    /// Returns `false` for `Q`-only, `R`-only, and multi-parity configurations.
    fn is_xor(&self) -> bool {
        self.parity_mask == (1u8 << ParityKind::P.as_u8())
    }

    /// Compute all configured parity shards from the configured data shards.
    ///
    /// `data` and `parity_out` may appear in any order, must cover the exact
    /// configured topology with no unknowns or duplicates, and must share one
    /// non-zero byte length. Performs zero heap allocations.
    pub fn encode(
        &self,
        data: &[DataShard<'_>],
        parity_out: &mut [ParityShardMut<'_>],
    ) -> Result<(), ParityError> {
        self.validate_data_shards(data)?;
        self.validate_parity_kinds(parity_out.iter().map(|p| p.kind))?;
        validate_shard_lengths(
            data[0].bytes.len(),
            data.iter()
                .map(|d| d.bytes.len())
                .chain(parity_out.iter().map(|p| p.bytes.len())),
        )?;

        dispatch_run!(self.dispatch, <'a, 'd, 'p>, {
            data: &'a [DataShard<'d>],
            parity_out: &'a mut [ParityShardMut<'p>],
        }, |ops| {
            encode_fused(ops, data, parity_out);
        });
        Ok(())
    }

    /// Compute the per-parity deltas for a single-data-shard change.
    ///
    /// `delta = old_data XOR new_data` for data shard `slot`. On return,
    /// `new_parity == old_parity XOR parity_delta_out`. No reads of the other
    /// data shards are required. `parity_delta_out` may appear in any order,
    /// must cover the full configured parity set with no unknowns or
    /// duplicates, and every output buffer must share `delta`'s non-zero byte
    /// length. Performs zero heap allocations.
    pub fn encode_delta(
        &self,
        slot: DataSlot,
        delta: &[u8],
        parity_delta_out: &mut [ParityShardMut<'_>],
    ) -> Result<(), ParityError> {
        if !self.contains(ShardId::Data(slot)) {
            return Err(ParityError::UnknownShard {
                id: ShardId::Data(slot),
            });
        }
        self.validate_parity_kinds(parity_delta_out.iter().map(|p| p.kind))?;
        validate_shard_lengths(delta.len(), parity_delta_out.iter().map(|p| p.bytes.len()))?;

        dispatch_run!(self.dispatch, <'a, 'b>, {
            slot: DataSlot,
            delta: &'a [u8],
            parity_delta_out: &'a mut [ParityShardMut<'b>],
        }, |ops| {
            for out in parity_delta_out.iter_mut() {
                let coeff = gf_coeff(out.kind, slot);
                ops.gf_mul_into(coeff, out.bytes, delta);
            }
        });
        Ok(())
    }

    /// Fold a single-data-shard `delta = old_data XOR new_data` directly into
    /// `parity_in_out` for `(slot, kind)` in place (`O(1)` in `N` and `P`).
    ///
    /// Performs `parity_in_out ^= gf_coeff(kind, slot) * delta` with zero
    /// scratch buffers and zero heap allocations.
    pub fn apply_delta(
        &self,
        slot: DataSlot,
        kind: ParityKind,
        delta: &[u8],
        parity_in_out: &mut [u8],
    ) -> Result<(), ParityError> {
        if !self.contains(ShardId::Data(slot)) {
            return Err(ParityError::UnknownShard {
                id: ShardId::Data(slot),
            });
        }
        if !self.contains(ShardId::Parity(kind)) {
            return Err(ParityError::UnknownShard {
                id: ShardId::Parity(kind),
            });
        }
        validate_shard_lengths(delta.len(), std::iter::once(parity_in_out.len()))?;

        dispatch_run!(self.dispatch, <'a>, {
            coeff: u8 = gf_coeff(kind, slot),
            delta: &'a [u8],
            parity_in_out: &'a mut [u8],
        }, |ops| {
            ops.gf_mul_xor_into(coeff, parity_in_out, delta);
        });
        Ok(())
    }

    /// Re-encode `data` and compare against `parity`, returning `true` when they
    /// are consistent. Used by scrub.
    ///
    /// Both `data` and `parity` may appear in any order. Accumulates all byte
    /// differences without short-circuiting. Performs zero heap allocations in
    /// steady state (reuses `self.scratch[..parity.len()]`).
    pub fn verify(
        &mut self,
        data: &[DataShard<'_>],
        parity: &[ParityShard<'_>],
    ) -> Result<bool, ParityError> {
        self.verify_impl(data, parity, true)
    }

    /// Re-encode `data` and compare against a non-empty subset of configured
    /// `parity` shards, returning `true` when every supplied parity shard is
    /// consistent. Used by degraded read-only `verify` sweeps (`healthy_parity >=
    /// missing_data + 1`).
    ///
    /// Both `data` and `parity` may appear in any order. Every configured data
    /// shard must be present; `parity` must be non-empty with no duplicates or
    /// unconfigured kinds. Performs zero heap allocations in steady state
    /// (reuses `self.scratch[..parity.len()]`).
    pub fn verify_subset(
        &mut self,
        data: &[DataShard<'_>],
        parity: &[ParityShard<'_>],
    ) -> Result<bool, ParityError> {
        self.verify_impl(data, parity, false)
    }

    fn verify_impl(
        &mut self,
        data: &[DataShard<'_>],
        parity: &[ParityShard<'_>],
        require_full_parity: bool,
    ) -> Result<bool, ParityError> {
        self.validate_data_shards(data)?;
        self.validate_parity_kinds_impl(parity.iter().map(|p| p.kind), require_full_parity)?;
        let shard_bytes = validate_shard_lengths(
            data[0].bytes.len(),
            data.iter()
                .map(|d| d.bytes.len())
                .chain(parity.iter().map(|p| p.bytes.len())),
        )?;

        let chunk_cap = shard_bytes.min(FUSE_CHUNK_BYTES);
        let scratch_guard = ScratchTrimGuard(&mut self.scratch);
        let mut recomp_shards: [ParityShardMut<'_>; MAX_PARITY] =
            std::array::from_fn(|_| ParityShardMut::new(ParityKind::P, &mut []));
        for ((dst, buf), given) in recomp_shards
            .iter_mut()
            .zip(scratch_guard.0.iter_mut())
            .zip(parity.iter())
        {
            *dst = ParityShardMut::new(given.kind, ensure_scratch(buf, chunk_cap));
        }
        let recomp = &mut recomp_shards[..parity.len()];

        let ok = dispatch_run!(self.dispatch, <'a, 'd, 'p, 'r>, {
            data: &'a [DataShard<'d>],
            parity: &'a [ParityShard<'p>],
            recomp: &'a mut [ParityShardMut<'r>],
        } -> bool, |ops| {
            verify_fused(ops, data, parity, recomp)
        });
        drop(scratch_guard);
        Ok(ok)
    }

    /// Erasure-recover the shards named in `missing_out` from the surviving
    /// shards in `present`.
    ///
    /// `present` and `missing_out` may appear in any order and must partition
    /// the exact configured topology with no unknowns or duplicates. Shard
    /// length is inferred from the first shard in `present`/`missing_out` and
    /// checked non-zero and uniform across all shards. At most the number of
    /// configured parity shards may be missing. Zero heap allocations in steady
    /// state (reuses `self.scratch`).
    pub fn reconstruct(
        &mut self,
        present: &[Shard<'_>],
        missing_out: &mut [ShardMut<'_>],
    ) -> Result<(), ParityError> {
        self.reconstruct_impl(present, missing_out, true)
    }

    /// Minimal-parity erasure recovery: recover only the shards named in
    /// `missing_out` using `present`, allowing unneeded configured parity
    /// shards to be omitted from both slices (neither read nor re-encoded).
    ///
    /// Every configured data shard must appear exactly once across `present`
    /// and `missing_out` with no unknowns or duplicates. Configured parity
    /// shards may appear in `present` (used for syndrome solving), in
    /// `missing_out` (re-encoded from all data shards), or in neither. At least
    /// as many parity shards must be supplied in `present` as data shards
    /// requested in `missing_out`. Zero heap allocations in steady state
    /// (reuses `self.scratch`).
    pub fn reconstruct_subset(
        &mut self,
        present: &[Shard<'_>],
        missing_out: &mut [ShardMut<'_>],
    ) -> Result<(), ParityError> {
        self.reconstruct_impl(present, missing_out, false)
    }

    fn reconstruct_impl(
        &mut self,
        present: &[Shard<'_>],
        missing_out: &mut [ShardMut<'_>],
        require_full_parity: bool,
    ) -> Result<(), ParityError> {
        let (present_parity_count, missing_data_count) =
            self.validate_reconstruct_shards(present, missing_out, require_full_parity)?;
        let first_len = present
            .first()
            .map(|s| s.bytes.len())
            .or_else(|| missing_out.first().map(|m| m.bytes.len()))
            .ok_or(ParityError::IncompleteShardSet)?;
        let shard_len = validate_shard_lengths(
            first_len,
            present
                .iter()
                .map(|s| s.bytes.len())
                .chain(missing_out.iter().map(|m| m.bytes.len())),
        )?;
        if require_full_parity {
            if missing_out.len() > self.num_parity {
                return Err(ParityError::TooManyErasures {
                    num_parity: self.num_parity,
                    missing: missing_out.len(),
                });
            }
        } else if missing_data_count > present_parity_count {
            return Err(ParityError::TooManyErasures {
                num_parity: self.num_parity,
                missing: missing_data_count + (self.num_parity - present_parity_count),
            });
        }
        if missing_out.is_empty() {
            return Ok(());
        }

        let mut present_parity: [Option<&[u8]>; MAX_PARITY] = [None; MAX_PARITY];
        for s in present {
            if let ShardId::Parity(kind) = s.id {
                present_parity[kind.as_u8() as usize] = Some(s.bytes);
            }
        }

        let slot0 = DataSlot::new(0).expect("slot 0 is valid");
        let mut guard = RestoreMissing {
            missing_out,
            bufs: MissingBufs {
                data_slots: [slot0; MAX_PARITY],
                data_idx: [0; MAX_PARITY],
                data_bufs: [None, None, None],
                m_d: 0,
                parity_kinds: [ParityKind::P; MAX_PARITY],
                parity_idx: [0; MAX_PARITY],
                parity_bufs: [None, None, None],
                m_p: 0,
            },
        };

        for (k, shard) in guard.missing_out.iter_mut().enumerate() {
            let slice = std::mem::take(&mut shard.bytes);
            match shard.id {
                ShardId::Data(slot) => {
                    let idx = guard.bufs.m_d;
                    guard.bufs.data_slots[idx] = slot;
                    guard.bufs.data_idx[idx] = k;
                    guard.bufs.data_bufs[idx] = Some(slice);
                    guard.bufs.m_d += 1;
                }
                ShardId::Parity(kind) => {
                    let idx = guard.bufs.m_p;
                    guard.bufs.parity_kinds[idx] = kind;
                    guard.bufs.parity_idx[idx] = k;
                    guard.bufs.parity_bufs[idx] = Some(slice);
                    guard.bufs.m_p += 1;
                }
            }
        }

        let parity_kinds = &self.parity_kinds[..self.num_parity];
        let scratch_guard = ScratchTrimGuard(&mut self.scratch);

        let res = dispatch_run!(self.dispatch, <'a, 'b, 'c>, {
            shard_len: usize,
            parity_kinds: &'a [ParityKind],
            present: &'a [Shard<'b>],
            present_parity: &'a [Option<&'b [u8]>; MAX_PARITY] = &present_parity,
            missing: &'a mut MissingBufs<'c> = &mut guard.bufs,
            scratch: &'a mut [Vec<u8>; MAX_PARITY] = &mut *scratch_guard.0,
        } -> Result<(), ParityError>, |ops| {
            reconstruct_with_ops(
                ops,
                shard_len,
                parity_kinds,
                present,
                present_parity,
                missing,
                scratch,
            )
        });
        drop(guard);
        drop(scratch_guard);
        res
    }

    fn validate_data_shards(&self, data: &[DataShard<'_>]) -> Result<(), ParityError> {
        let mut seen = [0u64; 4];
        for d in data {
            let id = ShardId::Data(d.slot);
            if !self.contains(id) {
                return Err(ParityError::UnknownShard { id });
            }
            if !mark_data_slot(&mut seen, d.slot) {
                return Err(ParityError::DuplicateShard { id });
            }
        }
        if seen != self.data_mask {
            return Err(ParityError::IncompleteShardSet);
        }
        Ok(())
    }

    fn validate_parity_kinds(
        &self,
        kinds: impl Iterator<Item = ParityKind>,
    ) -> Result<(), ParityError> {
        self.validate_parity_kinds_impl(kinds, true)
    }

    fn validate_parity_kinds_impl(
        &self,
        kinds: impl Iterator<Item = ParityKind>,
        require_full_parity: bool,
    ) -> Result<(), ParityError> {
        let mut seen = 0u8;
        for kind in kinds {
            let id = ShardId::Parity(kind);
            if !self.contains(id) {
                return Err(ParityError::UnknownShard { id });
            }
            if !mark_parity_kind(&mut seen, kind) {
                return Err(ParityError::DuplicateShard { id });
            }
        }
        let valid = if require_full_parity {
            seen == self.parity_mask
        } else {
            seen != 0
        };
        if !valid {
            return Err(ParityError::IncompleteShardSet);
        }
        Ok(())
    }

    fn validate_reconstruct_shards(
        &self,
        present: &[Shard<'_>],
        missing_out: &[ShardMut<'_>],
        require_full_parity: bool,
    ) -> Result<(usize, usize), ParityError> {
        let mut seen_data = [0u64; 4];
        let mut seen_parity = 0u8;
        let mut present_parity_count = 0usize;
        let mut missing_data_count = 0usize;

        let mut mark = |id: ShardId| -> Result<(), ParityError> {
            if !self.contains(id) {
                return Err(ParityError::UnknownShard { id });
            }
            let newly_marked = match id {
                ShardId::Data(slot) => mark_data_slot(&mut seen_data, slot),
                ShardId::Parity(kind) => mark_parity_kind(&mut seen_parity, kind),
            };
            if !newly_marked {
                return Err(ParityError::DuplicateShard { id });
            }
            Ok(())
        };

        for s in present {
            mark(s.id)?;
            if matches!(s.id, ShardId::Parity(_)) {
                present_parity_count += 1;
            }
        }
        for m in missing_out {
            mark(m.id)?;
            if matches!(m.id, ShardId::Data(_)) {
                missing_data_count += 1;
            }
        }

        if seen_data == self.data_mask && (!require_full_parity || seen_parity == self.parity_mask)
        {
            Ok((present_parity_count, missing_data_count))
        } else {
            Err(ParityError::IncompleteShardSet)
        }
    }
}

/// Mark `slot`'s bit in `mask`; returns `false` if already set.
#[inline]
fn mark_data_slot(mask: &mut [u64; 4], slot: DataSlot) -> bool {
    let s = slot.get();
    let word = (s / 64) as usize;
    let bit = 1u64 << (s % 64);
    if (mask[word] & bit) != 0 {
        return false;
    }
    mask[word] |= bit;
    true
}

/// Mark `kind`'s bit in `mask`; returns `false` if already set.
#[inline]
fn mark_parity_kind(mask: &mut u8, kind: ParityKind) -> bool {
    let bit = 1u8 << kind.as_u8();
    if (*mask & bit) != 0 {
        return false;
    }
    *mask |= bit;
    true
}

struct MissingBufs<'b> {
    data_slots: [DataSlot; MAX_PARITY],
    data_idx: [usize; MAX_PARITY],
    data_bufs: [Option<&'b mut [u8]>; MAX_PARITY],
    m_d: usize,
    parity_kinds: [ParityKind; MAX_PARITY],
    parity_idx: [usize; MAX_PARITY],
    parity_bufs: [Option<&'b mut [u8]>; MAX_PARITY],
    m_p: usize,
}

/// Restores caller `&mut [u8]` slices into `missing_out` even on unwind.
struct RestoreMissing<'a, 'b> {
    missing_out: &'a mut [ShardMut<'b>],
    bufs: MissingBufs<'b>,
}

impl Drop for RestoreMissing<'_, '_> {
    fn drop(&mut self) {
        for d in 0..self.bufs.m_d {
            if let Some(buf) = self.bufs.data_bufs[d].take() {
                self.missing_out[self.bufs.data_idx[d]].bytes = buf;
            }
        }
        for p in 0..self.bufs.m_p {
            if let Some(buf) = self.bufs.parity_bufs[p].take() {
                self.missing_out[self.bufs.parity_idx[p]].bytes = buf;
            }
        }
    }
}

#[inline(always)]
fn reconstruct_with_ops<O: KernelOps>(
    ops: O,
    shard_len: usize,
    parity_kinds: &[ParityKind],
    present: &[Shard<'_>],
    present_parity: &[Option<&[u8]>; MAX_PARITY],
    missing: &mut MissingBufs<'_>,
    scratch: &mut [Vec<u8>; MAX_PARITY],
) -> Result<(), ParityError> {
    let m_d = missing.m_d;
    if m_d > 0 {
        let mut chosen_parities = [ParityKind::P; MAX_PARITY];
        let mut found = 0usize;
        for &kind in parity_kinds {
            if present_parity[kind.as_u8() as usize].is_some() {
                chosen_parities[found] = kind;
                found += 1;
                if found == m_d {
                    break;
                }
            }
        }
        if found < m_d {
            return Err(ParityError::Internal(
                "fewer present parity shards than missing data shards",
            ));
        }

        if m_d == 1 {
            let p_kind = chosen_parities[0];
            let p_slice = present_parity[p_kind.as_u8() as usize]
                .ok_or(ParityError::Internal("missing chosen present parity shard"))?;
            let d_slot = missing.data_slots[0];
            let c_missing = gf_coeff(p_kind, d_slot);
            let dst = missing.data_bufs[0]
                .as_deref_mut()
                .ok_or(ParityError::Internal("missing data buffer"))?;

            if c_missing == 1 {
                accumulate_syndrome(ops, p_kind, present, p_slice, dst);
            } else {
                let syn = ensure_scratch(&mut scratch[0], shard_len);
                accumulate_syndrome(ops, p_kind, present, p_slice, syn);
                ops.gf_mul_into(gf_inv(c_missing), dst, syn);
            }
        } else {
            let mut mat = [[0u8; MAX_PARITY]; MAX_PARITY];
            for (r, &p_kind) in chosen_parities.iter().enumerate().take(m_d) {
                let p_slice = present_parity[p_kind.as_u8() as usize]
                    .ok_or(ParityError::Internal("missing chosen present parity shard"))?;

                let syn = ensure_scratch(&mut scratch[r], shard_len);
                accumulate_syndrome(ops, p_kind, present, p_slice, syn);

                for (c, &d_slot) in missing.data_slots[..m_d].iter().enumerate() {
                    mat[r][c] = gf_coeff(p_kind, d_slot);
                }
            }

            let inv = invert_gf_matrix(&mut mat, m_d)?;
            for c in 0..m_d {
                let out = missing.data_bufs[c]
                    .as_deref_mut()
                    .ok_or(ParityError::Internal("missing data buffer"))?;
                ops.gf_mul_into(inv[c][0], out, &scratch[0][..shard_len]);
                for r in 1..m_d {
                    ops.gf_mul_xor_into(inv[c][r], out, &scratch[r][..shard_len]);
                }
            }
        }
    }

    let m_p = missing.m_p;
    for p in 0..m_p {
        let p_kind = missing.parity_kinds[p];
        let out = missing.parity_bufs[p]
            .as_deref_mut()
            .ok_or(ParityError::Internal("missing parity buffer"))?;
        let mut first = true;
        for s in present {
            if let ShardId::Data(d_slot) = s.id {
                accumulate_shard(ops, p_kind, d_slot, s.bytes, out, &mut first);
            }
        }
        for d in 0..m_d {
            let d_slot = missing.data_slots[d];
            let buf = missing.data_bufs[d]
                .as_deref()
                .ok_or(ParityError::Internal("missing reconstructed data buffer"))?;
            accumulate_shard(ops, p_kind, d_slot, buf, out, &mut first);
        }
        if first {
            return Err(ParityError::Internal("no data shards to re-encode parity"));
        }
    }

    Ok(())
}

/// Maximum per-lane scratch capacity retained across calls so a one-off huge
/// `verify` or `reconstruct` does not pin memory indefinitely.
const MAX_RETAINED_SCRATCH_BYTES: usize = 1024 * 1024;

#[inline]
fn ensure_scratch(buf: &mut Vec<u8>, len: usize) -> &mut [u8] {
    if len <= MAX_RETAINED_SCRATCH_BYTES && buf.capacity() > MAX_RETAINED_SCRATCH_BYTES {
        *buf = Vec::new();
    }
    if buf.len() < len {
        buf.resize(len, 0);
    }
    &mut buf[..len]
}

#[inline]
fn trim_scratch(buf: &mut Vec<u8>) {
    if buf.capacity() > MAX_RETAINED_SCRATCH_BYTES {
        *buf = Vec::new();
    }
}

struct ScratchTrimGuard<'a>(&'a mut [Vec<u8>; MAX_PARITY]);

impl Drop for ScratchTrimGuard<'_> {
    fn drop(&mut self) {
        for buf in self.0.iter_mut() {
            trim_scratch(buf);
        }
    }
}

#[inline(always)]
fn accumulate_shard<O: KernelOps>(
    ops: O,
    kind: ParityKind,
    slot: DataSlot,
    bytes: &[u8],
    out: &mut [u8],
    first: &mut bool,
) {
    let coeff = gf_coeff(kind, slot);
    if *first {
        ops.gf_mul_into(coeff, out, bytes);
        *first = false;
    } else {
        ops.gf_mul_xor_into(coeff, out, bytes);
    }
}

/// L1-resident chunk size for fused multi-parity [`ParityCode::encode`] and
/// [`ParityCode::verify`] loops.
///
/// At 4 KiB, up to `MAX_PARITY` (3) parity accumulator slices (`12 KiB`) plus
/// one active data shard chunk (`4 KiB`) occupy `16 KiB` — comfortably inside
/// a 32 KiB 8-way L1d cache without page-aligned set-conflict thrashing — so
/// each data shard chunk is read once and folded into all requested parities
/// (`P`/`Q`/`R`) while hot in L1.
const FUSE_CHUNK_BYTES: usize = 4096;

#[inline(always)]
fn encode_chunk<O: KernelOps>(
    ops: O,
    data: &[DataShard<'_>],
    off: usize,
    end: usize,
    parity_out: &mut [ParityShardMut<'_>],
    out_off: usize,
) {
    let chunk_len = end - off;
    let mut first = true;
    for d in data {
        let src = &d.bytes[off..end];
        for out in parity_out.iter_mut() {
            let coeff = gf_coeff(out.kind, d.slot);
            let dst = &mut out.bytes[out_off..out_off + chunk_len];
            if first {
                ops.gf_mul_into(coeff, dst, src);
            } else {
                ops.gf_mul_xor_into(coeff, dst, src);
            }
        }
        first = false;
    }
}

#[inline(always)]
fn encode_fused<O: KernelOps>(
    ops: O,
    data: &[DataShard<'_>],
    parity_out: &mut [ParityShardMut<'_>],
) {
    let shard_len = data[0].bytes.len();
    let mut off = 0;
    while off < shard_len {
        let end = (off + FUSE_CHUNK_BYTES).min(shard_len);
        encode_chunk(ops, data, off, end, parity_out, off);
        off = end;
    }
}

#[inline(always)]
fn verify_fused<O: KernelOps>(
    ops: O,
    data: &[DataShard<'_>],
    parity: &[ParityShard<'_>],
    recomp: &mut [ParityShardMut<'_>],
) -> bool {
    let shard_len = data[0].bytes.len();
    let mut acc = 0u8;
    let mut off = 0;
    while off < shard_len {
        let end = (off + FUSE_CHUNK_BYTES).min(shard_len);
        let chunk_len = end - off;
        encode_chunk(ops, data, off, end, recomp, 0);
        for (out, given) in recomp.iter().zip(parity.iter()) {
            acc |= ops.xor_or_reduce(&out.bytes[..chunk_len], &given.bytes[off..end]);
        }
        off = end;
    }
    acc == 0
}

#[inline(always)]
fn accumulate_syndrome<O: KernelOps>(
    ops: O,
    kind: ParityKind,
    present: &[Shard<'_>],
    p_slice: &[u8],
    syn_out: &mut [u8],
) {
    syn_out.copy_from_slice(p_slice);
    for s in present {
        if let ShardId::Data(slot) = s.id {
            let coeff = gf_coeff(kind, slot);
            ops.gf_mul_xor_into(coeff, syn_out, s.bytes);
        }
    }
}

fn validate_shard_lengths(
    first_len: usize,
    lens: impl Iterator<Item = usize>,
) -> Result<usize, ParityError> {
    if first_len == 0 {
        return Err(ParityError::InvalidShardLen { len: 0 });
    }
    for got in lens {
        if got != first_len {
            return Err(ParityError::MismatchedShardLen {
                expected: first_len,
                got,
            });
        }
    }
    Ok(first_len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MAX_DATA_SLOT, PARITY_SLOT_P, PARITY_SLOT_Q, PARITY_SLOT_R};

    fn ds(slot: u8) -> DataSlot {
        DataSlot::new(slot).unwrap()
    }

    #[test]
    fn internal_topology_canonicalization_and_debug() {
        let pc = ParityCode::with_slots(
            &[ds(254), ds(64), ds(63), ds(42), ds(0), ds(128)],
            &[ParityKind::R, ParityKind::P],
        )
        .unwrap();
        assert_eq!(pc.parity_kinds(), &[ParityKind::P, ParityKind::R]);
        assert_eq!(pc.data_mask.iter().map(|w| w.count_ones()).sum::<u32>(), 6);
        assert!(pc.contains(ShardId::Data(ds(0))));
        assert!(pc.contains(ShardId::Data(ds(63))));
        assert!(pc.contains(ShardId::Data(ds(64))));
        assert!(pc.contains(ShardId::Data(ds(128))));
        assert!(pc.contains(ShardId::Data(ds(254))));
        assert!(!pc.contains(ShardId::Data(ds(1))));
        assert!(pc.contains(ShardId::Parity(ParityKind::R)));
        assert!(!pc.contains(ShardId::Parity(ParityKind::Q)));
        assert!(!pc.is_xor());

        let dbg = format!("{pc:?}");
        assert_eq!(
            dbg,
            "ParityCode { data_slots: [DataSlot(0), DataSlot(42), DataSlot(63), DataSlot(64), DataSlot(128), DataSlot(254)], parity_kinds: [P, R], is_xor: false }"
        );

        let xor_pc = ParityCode::new(3, 1).unwrap();
        assert!(xor_pc.is_xor());
        assert_eq!(PARITY_SLOT_P, 0);
        assert_eq!(PARITY_SLOT_Q, 1);
        assert_eq!(PARITY_SLOT_R, 2);
        assert_eq!(MAX_DATA_SLOT, 254);
    }

    #[test]
    fn scratch_retention_is_bounded_after_oversized_calls() {
        let mut buf = Vec::new();
        let huge = MAX_RETAINED_SCRATCH_BYTES + 4096;
        assert_eq!(ensure_scratch(&mut buf, huge).len(), huge);
        assert!(buf.capacity() >= huge);
        // Shrinking back to a normal size releases the oversized allocation.
        assert_eq!(ensure_scratch(&mut buf, 4096).len(), 4096);
        assert!(buf.capacity() <= MAX_RETAINED_SCRATCH_BYTES);

        // Full ParityCode verify/reconstruct trim oversized scratch immediately on return.
        let mut pc = ParityCode::new(2, 2).unwrap();
        let d0 = vec![0x33u8; huge];
        let d1 = vec![0x77u8; huge];
        let mut p = vec![0u8; huge];
        let mut q = vec![0u8; huge];
        pc.encode(
            &[DataShard::new(ds(0), &d0), DataShard::new(ds(1), &d1)],
            &mut [
                ParityShardMut::new(ParityKind::P, &mut p),
                ParityShardMut::new(ParityKind::Q, &mut q),
            ],
        )
        .unwrap();

        assert!(
            pc.verify(
                &[DataShard::new(ds(0), &d0), DataShard::new(ds(1), &d1)],
                &[
                    ParityShard::new(ParityKind::P, &p),
                    ParityShard::new(ParityKind::Q, &q),
                ],
            )
            .unwrap()
        );
        for s in &pc.scratch {
            assert!(
                s.capacity() <= MAX_RETAINED_SCRATCH_BYTES,
                "verify retained oversized scratch capacity {}",
                s.capacity()
            );
        }

        let mut rec0 = vec![0u8; huge];
        let mut rec1 = vec![0u8; huge];
        pc.reconstruct(
            &[
                Shard::new(ShardId::Parity(ParityKind::P), &p),
                Shard::new(ShardId::Parity(ParityKind::Q), &q),
            ],
            &mut [
                ShardMut::new(ShardId::Data(ds(0)), &mut rec0),
                ShardMut::new(ShardId::Data(ds(1)), &mut rec1),
            ],
        )
        .unwrap();
        assert_eq!(rec0, d0);
        assert_eq!(rec1, d1);
        for s in &pc.scratch {
            assert!(
                s.capacity() <= MAX_RETAINED_SCRATCH_BYTES,
                "reconstruct retained oversized scratch capacity {}",
                s.capacity()
            );
        }

        // Subsequent normal call works and retains bounded capacity.
        assert!(
            pc.verify(
                &[
                    DataShard::new(ds(0), &d0[..4096]),
                    DataShard::new(ds(1), &d1[..4096]),
                ],
                &[
                    ParityShard::new(ParityKind::P, &p[..4096]),
                    ParityShard::new(ParityKind::Q, &q[..4096]),
                ],
            )
            .unwrap()
        );
        assert!(pc.scratch[0].capacity() >= 4096);
        assert!(pc.scratch[0].capacity() <= MAX_RETAINED_SCRATCH_BYTES);
    }

    #[test]
    fn reconstruct_subset_minimal_parity_and_error_cases() {
        let len = 512;
        let d_slots = [ds(0), ds(2), ds(5), ds(9)];
        let p_kinds = [ParityKind::P, ParityKind::Q, ParityKind::R];
        let mut pc = ParityCode::with_slots(&d_slots, &p_kinds).unwrap();

        let data: Vec<Vec<u8>> = (0..4)
            .map(|i| {
                (0..len)
                    .map(|b| ((b * 37 + i * 71 + 13) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let mut par = vec![vec![0u8; len]; 3];
        {
            let ds_in: Vec<_> = d_slots
                .iter()
                .zip(&data)
                .map(|(&s, b)| DataShard::new(s, b))
                .collect();
            let mut ps_out: Vec<_> = p_kinds
                .iter()
                .zip(&mut par)
                .map(|(&k, b)| ParityShardMut::new(k, b))
                .collect();
            pc.encode(&ds_in, &mut ps_out).unwrap();
        }

        // 1. Rebuilding a single parity (Q) with all data healthy: 0 parity reads!
        let mut out_q = vec![0xEEu8; len];
        pc.reconstruct_subset(
            &[
                Shard::data(ds(0), &data[0]),
                Shard::data(ds(2), &data[1]),
                Shard::data(ds(5), &data[2]),
                Shard::data(ds(9), &data[3]),
            ],
            &mut [ShardMut::parity(ParityKind::Q, &mut out_q)],
        )
        .unwrap();
        assert_eq!(out_q, par[1]);

        // 2. Single missing data recovered using ONLY P, ONLY Q, or ONLY R (others omitted).
        for (p_idx, &kind) in p_kinds.iter().enumerate() {
            let mut out_d = vec![0xAAu8; len];
            pc.reconstruct_subset(
                &[
                    Shard::data(ds(0), &data[0]),
                    Shard::data(ds(5), &data[2]),
                    Shard::data(ds(9), &data[3]),
                    Shard::parity(kind, &par[p_idx]),
                ],
                &mut [ShardMut::data(ds(2), &mut out_d)],
            )
            .unwrap();
            assert_eq!(out_d, data[1], "failed single-data decode via {kind}");
        }

        // 3. Two missing data recovered using ONLY Q+R (P omitted).
        let mut out_d0 = vec![0u8; len];
        let mut out_d3 = vec![0u8; len];
        pc.reconstruct_subset(
            &[
                Shard::data(ds(2), &data[1]),
                Shard::data(ds(5), &data[2]),
                Shard::parity(ParityKind::Q, &par[1]),
                Shard::parity(ParityKind::R, &par[2]),
            ],
            &mut [
                ShardMut::data(ds(0), &mut out_d0),
                ShardMut::data(ds(9), &mut out_d3),
            ],
        )
        .unwrap();
        assert_eq!(out_d0, data[0]);
        assert_eq!(out_d3, data[3]);

        // 4. Rebuilding parity Q while Data(0) is also missing using ONLY P (R omitted).
        let mut out_d0 = vec![0u8; len];
        let mut out_q = vec![0u8; len];
        pc.reconstruct_subset(
            &[
                Shard::data(ds(2), &data[1]),
                Shard::data(ds(5), &data[2]),
                Shard::data(ds(9), &data[3]),
                Shard::parity(ParityKind::P, &par[0]),
            ],
            &mut [
                ShardMut::data(ds(0), &mut out_d0),
                ShardMut::parity(ParityKind::Q, &mut out_q),
            ],
        )
        .unwrap();
        assert_eq!(out_d0, data[0]);
        assert_eq!(out_q, par[1]);

        // 5. Missing a configured data shard from both slices -> IncompleteShardSet.
        assert_eq!(
            pc.reconstruct_subset(
                &[
                    Shard::data(ds(0), &data[0]),
                    Shard::data(ds(2), &data[1]),
                    Shard::parity(ParityKind::P, &par[0]),
                ],
                &mut [ShardMut::data(ds(5), &mut out_d0)],
            ),
            Err(ParityError::IncompleteShardSet)
        );

        // 6. Fewer present parities than missing data -> TooManyErasures.
        assert_eq!(
            pc.reconstruct_subset(
                &[
                    Shard::data(ds(2), &data[1]),
                    Shard::data(ds(5), &data[2]),
                    Shard::parity(ParityKind::P, &par[0]),
                ],
                &mut [
                    ShardMut::data(ds(0), &mut out_d0),
                    ShardMut::data(ds(9), &mut out_d3),
                ],
            ),
            Err(ParityError::TooManyErasures {
                num_parity: 3,
                missing: 4,
            })
        );

        // 7. Full `reconstruct` still rejects omitted parity shards as IncompleteShardSet.
        assert_eq!(
            pc.reconstruct(
                &[
                    Shard::data(ds(0), &data[0]),
                    Shard::data(ds(5), &data[2]),
                    Shard::data(ds(9), &data[3]),
                    Shard::parity(ParityKind::P, &par[0]),
                ],
                &mut [ShardMut::data(ds(2), &mut out_d0)],
            ),
            Err(ParityError::IncompleteShardSet)
        );
    }

    #[test]
    fn fused_encode_and_verify_match_single_parity_across_chunk_boundaries() {
        let d_slots = [ds(0), ds(3), ds(17), ds(64), ds(254)];
        let subsets: &[&[ParityKind]] = &[
            &[ParityKind::P],
            &[ParityKind::Q],
            &[ParityKind::R],
            &[ParityKind::Q, ParityKind::P],
            &[ParityKind::R, ParityKind::P],
            &[ParityKind::R, ParityKind::Q],
            &[ParityKind::R, ParityKind::P, ParityKind::Q],
        ];
        let lens = [
            1usize,
            17,
            FUSE_CHUNK_BYTES - 1,
            FUSE_CHUNK_BYTES,
            FUSE_CHUNK_BYTES + 1,
            FUSE_CHUNK_BYTES * 2,
            FUSE_CHUNK_BYTES * 3 + 13,
            65_536,
        ];

        for &len in &lens {
            let data: Vec<Vec<u8>> = (0..d_slots.len())
                .map(|i| {
                    (0..len)
                        .map(|b| ((b.wrapping_mul(41) ^ (i * 97 + 19)) & 0xFF) as u8)
                        .collect()
                })
                .collect();
            let ds_in: Vec<_> = d_slots
                .iter()
                .zip(&data)
                .map(|(&s, b)| DataShard::new(s, b))
                .collect();

            // Reference single-parity outputs computed independently via single-kind ParityCodes.
            let mut expected = [vec![0u8; len], vec![0u8; len], vec![0u8; len]];
            for kind in ParityKind::ALL {
                let single = ParityCode::with_slots(&d_slots, &[kind]).unwrap();
                single
                    .encode(
                        &ds_in,
                        &mut [ParityShardMut::new(
                            kind,
                            &mut expected[kind.as_u8() as usize],
                        )],
                    )
                    .unwrap();
            }

            for &kinds in subsets {
                let mut pc = ParityCode::with_slots(&d_slots, kinds).unwrap();
                let mut par_bufs: Vec<Vec<u8>> =
                    (0..kinds.len()).map(|_| vec![0xAA; len]).collect();
                {
                    let mut ps_out: Vec<_> = kinds
                        .iter()
                        .zip(&mut par_bufs)
                        .map(|(&k, b)| ParityShardMut::new(k, b))
                        .collect();
                    pc.encode(&ds_in, &mut ps_out).unwrap();
                }

                for (&k, got) in kinds.iter().zip(&par_bufs) {
                    assert_eq!(
                        got.as_slice(),
                        expected[k.as_u8() as usize].as_slice(),
                        "fused encode mismatch for {kinds:?} kind={k} len={len}"
                    );
                }

                // Verify matches on valid parity and bounds verify scratch to FUSE_CHUNK_BYTES.
                {
                    let ps_in: Vec<_> = kinds
                        .iter()
                        .zip(&par_bufs)
                        .map(|(&k, b)| ParityShard::new(k, b))
                        .collect();
                    assert!(pc.verify(&ds_in, &ps_in).unwrap());
                }
                for s in &pc.scratch[..kinds.len()] {
                    assert!(s.capacity() <= FUSE_CHUNK_BYTES.max(64));
                }

                // Flip a single bit at key chunk boundary offsets on the last parity
                // shard and verify non-short-circuiting detection catches every offset.
                let last_idx = kinds.len() - 1;
                let probe_offsets = [
                    0,
                    len.saturating_sub(1),
                    (FUSE_CHUNK_BYTES - 1).min(len - 1),
                    FUSE_CHUNK_BYTES.min(len - 1),
                    (FUSE_CHUNK_BYTES + 1).min(len - 1),
                ];
                for off in probe_offsets {
                    par_bufs[last_idx][off] ^= 0x01;
                    let ps_in: Vec<_> = kinds
                        .iter()
                        .zip(&par_bufs)
                        .map(|(&k, b)| ParityShard::new(k, b))
                        .collect();
                    assert!(
                        !pc.verify(&ds_in, &ps_in).unwrap(),
                        "fused verify missed bit flip at off={off} len={len} kinds={kinds:?}"
                    );
                    par_bufs[last_idx][off] ^= 0x01;
                }
            }
        }
    }

    #[test]
    fn verify_subset_checks_non_empty_parity_subsets_and_rejects_invalid() {
        let d_slots = [DataSlot::new(0).unwrap(), DataSlot::new(3).unwrap()];
        let mut pc = ParityCode::with_slots(&d_slots, &[ParityKind::P, ParityKind::Q]).unwrap();
        let len = FUSE_CHUNK_BYTES + 128;
        let d0: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(17) ^ 0x5A) as u8)
            .collect();
        let d1: Vec<u8> = (0..len)
            .map(|i| (i.wrapping_mul(29) ^ 0xA3) as u8)
            .collect();
        let ds = [
            DataShard::new(d_slots[0], &d0),
            DataShard::new(d_slots[1], &d1),
        ];
        let mut p_buf = vec![0u8; len];
        let mut q_buf = vec![0u8; len];
        pc.encode(
            &ds,
            &mut [
                ParityShardMut::new(ParityKind::P, &mut p_buf),
                ParityShardMut::new(ParityKind::Q, &mut q_buf),
            ],
        )
        .unwrap();

        // Single-parity subsets match cleanly even if the other parity is omitted.
        assert!(
            pc.verify_subset(&ds, &[ParityShard::new(ParityKind::P, &p_buf)])
                .unwrap()
        );
        assert!(
            pc.verify_subset(&ds, &[ParityShard::new(ParityKind::Q, &q_buf)])
                .unwrap()
        );

        // Flip a bit in Q: subset [Q] catches it while subset [P] still passes.
        q_buf[len - 1] ^= 0x04;
        assert!(
            pc.verify_subset(&ds, &[ParityShard::new(ParityKind::P, &p_buf)])
                .unwrap()
        );
        assert!(
            !pc.verify_subset(&ds, &[ParityShard::new(ParityKind::Q, &q_buf)])
                .unwrap()
        );

        // Empty, duplicate, and unconfigured parity subsets are rejected cleanly.
        assert_eq!(
            pc.verify_subset(&ds, &[]),
            Err(ParityError::IncompleteShardSet)
        );
        assert_eq!(
            pc.verify_subset(
                &ds,
                &[
                    ParityShard::new(ParityKind::P, &p_buf),
                    ParityShard::new(ParityKind::P, &p_buf),
                ]
            ),
            Err(ParityError::DuplicateShard {
                id: ShardId::Parity(ParityKind::P)
            })
        );
        assert_eq!(
            pc.verify_subset(&ds, &[ParityShard::new(ParityKind::R, &q_buf)]),
            Err(ParityError::UnknownShard {
                id: ShardId::Parity(ParityKind::R)
            })
        );
    }
}
