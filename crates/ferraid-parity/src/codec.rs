//! Topology-checked, zero-allocation [`ParityCode`] solver, verifier, and
//! in-place RMW delta updater.

use std::fmt;

use crate::gf256::{gf_coeff, gf_mul, invert_gf_matrix};
use crate::simd::Dispatch;
use crate::{
    DataSlot, FAST_INPUTS, MAX_DATA_DISKS, MAX_INPUTS, MAX_PARITY, ParityError, ParityKind,
    ShardRole, SolveRequest, UpdateRequest, VerifyRequest,
};

/// Unified `GF(2^8)` `P`/`Q`/`R` parity coder descriptor for `N` data +
/// `P <= 3` parity shards.
///
/// Construct with [`ParityCode::new`] (dense slots `0..N`, `[P, Q, R][..P]`) or
/// [`ParityCode::with_slots`] (explicit non-empty subsets of [`DataSlot`]s and
/// [`ParityKind`]s). `ParityCode` is `Copy`, holds zero heap buffers, and
/// performs zero heap allocations on every operation.
#[derive(Clone, Copy)]
pub struct ParityCode {
    data_mask: [u64; 4],
    parity_mask: u8,
    parity_kinds: [ParityKind; MAX_PARITY],
    num_parity: usize,
    dispatch: Dispatch,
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
        })
    }

    /// Canonical ascending slice of configured parity kinds.
    fn parity_kinds(&self) -> &[ParityKind] {
        &self.parity_kinds[..self.num_parity]
    }

    /// Whether `slot` belongs to this coder's configured data topology.
    #[inline]
    fn contains_data(&self, slot: DataSlot) -> bool {
        let s = slot.get();
        (self.data_mask[(s / 64) as usize] & (1u64 << (s % 64))) != 0
    }

    /// Whether `kind` belongs to this coder's configured parity topology.
    #[inline]
    fn contains_parity(&self, kind: ParityKind) -> bool {
        (self.parity_mask & (1u8 << kind.as_u8())) != 0
    }

    /// Record and validate `slot` in `seen` for `solve`/`verify`.
    #[inline]
    fn record_data_slot(&self, seen: &mut [u64; 4], slot: DataSlot) -> Result<(), ParityError> {
        if !self.contains_data(slot) {
            return Err(ParityError::UnknownDataSlot { slot });
        }
        if !mark_data_slot(seen, slot) {
            return Err(ParityError::DuplicateDataSlot { slot });
        }
        Ok(())
    }

    /// Ensure every configured data slot was seen in `solve`/`verify`.
    #[inline]
    fn ensure_complete_data(&self, seen: [u64; 4]) -> Result<(), ParityError> {
        if seen != self.data_mask {
            Err(ParityError::IncompleteDataSet)
        } else {
            Ok(())
        }
    }

    /// Whether this coder is strictly single-parity XOR (`[ParityKind::P]`).
    fn is_xor(&self) -> bool {
        self.parity_mask == (1u8 << ParityKind::P.as_u8())
    }

    /// Solve all [`ShardRole::Output`] shards (data and/or parity) directly
    /// from the [`ShardRole::Input`] shards in one register-fused pass with
    /// zero scratch buffers and zero heap allocations.
    ///
    /// Returns [`ParityError::NoOutputShards`] when zero outputs are requested.
    /// When more `Input` parities are supplied than missing data shards,
    /// selects strictly the first `missing_data` in canonical `P -> Q -> R`
    /// order and ignores surplus parities. Missing data marked
    /// [`ShardRole::Absent`] are solved implicitly without emitting an output
    /// row.
    pub fn solve(&self, req: SolveRequest<'_, '_, '_>) -> Result<(), ParityError> {
        if req.data.len() <= FAST_INPUTS {
            self.solve_with_cap::<FAST_INPUTS>(req)
        } else {
            self.solve_wide(req)
        }
    }

    #[inline(never)]
    fn solve_wide(&self, req: SolveRequest<'_, '_, '_>) -> Result<(), ParityError> {
        self.solve_with_cap::<MAX_INPUTS>(req)
    }

    #[inline(always)]
    fn solve_with_cap<const CAP: usize>(
        &self,
        mut req: SolveRequest<'_, '_, '_>,
    ) -> Result<(), ParityError> {
        let mut seen_data = [0u64; 4];
        let mut expected_len: Option<usize> = None;

        let mut inputs: [&[u8]; CAP] = [&[]; CAP];
        let mut in_slots: [DataSlot; CAP] = [DataSlot::ZERO; CAP];
        let mut in_d = 0usize;

        let mut missing_slots: [DataSlot; MAX_PARITY] = [DataSlot::ZERO; MAX_PARITY];
        let mut missing_out_idx: [Option<usize>; MAX_PARITY] = [None; MAX_PARITY];
        let mut m_d = 0usize;

        let mut out_bufs: [&mut [u8]; MAX_PARITY] = [&mut [], &mut [], &mut []];
        let mut out_cnt = 0usize;

        for d in req.data.iter_mut() {
            self.record_data_slot(&mut seen_data, d.slot)?;
            match &mut d.role {
                ShardRole::Input(bytes) => {
                    check_shard_len(&mut expected_len, bytes.len())?;
                    inputs[in_d] = bytes;
                    in_slots[in_d] = d.slot;
                    in_d += 1;
                }
                ShardRole::Output(bytes) => {
                    check_shard_len(&mut expected_len, bytes.len())?;
                    if m_d < MAX_PARITY {
                        missing_slots[m_d] = d.slot;
                        missing_out_idx[m_d] = Some(out_cnt);
                        out_bufs[out_cnt] = &mut **bytes;
                    }
                    out_cnt += 1;
                    m_d += 1;
                }
                ShardRole::Absent => {
                    if m_d < MAX_PARITY {
                        missing_slots[m_d] = d.slot;
                        missing_out_idx[m_d] = None;
                    }
                    m_d += 1;
                }
            }
        }
        self.ensure_complete_data(seen_data)?;

        let mut solve_parities: [ParityKind; MAX_PARITY] = [ParityKind::P; MAX_PARITY];
        let mut in_p = 0usize;
        let mut out_parity_kinds: [ParityKind; MAX_PARITY] = [ParityKind::P; MAX_PARITY];
        let mut out_parity_idx: [usize; MAX_PARITY] = [0; MAX_PARITY];
        let mut out_p = 0usize;

        for (kind, role) in req.parity.iter_mut() {
            if !matches!(role, ShardRole::Absent) && !self.contains_parity(kind) {
                return Err(ParityError::UnknownParityKind { kind });
            }
            match role {
                ShardRole::Input(bytes) => {
                    check_shard_len(&mut expected_len, bytes.len())?;
                    if in_p < m_d && in_p < MAX_PARITY {
                        solve_parities[in_p] = kind;
                        inputs[in_d + in_p] = bytes;
                    }
                    in_p += 1;
                }
                ShardRole::Output(bytes) => {
                    check_shard_len(&mut expected_len, bytes.len())?;
                    if out_cnt < MAX_PARITY {
                        out_parity_kinds[out_p] = kind;
                        out_parity_idx[out_p] = out_cnt;
                        out_bufs[out_cnt] = &mut **bytes;
                        out_p += 1;
                    }
                    out_cnt += 1;
                }
                ShardRole::Absent => {}
            }
        }

        if out_cnt == 0 {
            return Err(ParityError::NoOutputShards);
        }
        if in_p < m_d {
            return Err(ParityError::InsufficientParity {
                needed: m_d,
                present: in_p,
            });
        }
        debug_assert!(m_d <= self.num_parity);
        debug_assert!(out_cnt <= MAX_PARITY);

        let n_inputs = in_d + m_d;
        let mut coeffs = [[0u8; CAP]; MAX_PARITY];
        let mut is_all_ones = [false; MAX_PARITY];

        build_recovery_rows(
            &in_slots[..in_d],
            &missing_slots[..m_d],
            &solve_parities[..m_d],
            &missing_out_idx[..m_d],
            &out_parity_kinds[..out_p],
            &out_parity_idx[..out_p],
            &mut coeffs,
            &mut is_all_ones,
        )?;

        let row0_xor = hoist_xor_row(&mut coeffs, &is_all_ones, &mut out_bufs[..out_cnt]);

        let coeff_slices: [&[u8]; MAX_PARITY] = [
            &coeffs[0][..n_inputs],
            &coeffs[1][..n_inputs],
            &coeffs[2][..n_inputs],
        ];
        self.dispatch.mul_acc_or_verify(
            &inputs[..n_inputs],
            &coeff_slices[..out_cnt],
            row0_xor,
            &mut out_bufs[..out_cnt],
            None,
        );
        Ok(())
    }

    /// Verify parity consistency in read-only mode (supports both healthy and
    /// degraded verification with `missing_data + 1` or more present parity
    /// shards).
    ///
    /// Returns `Ok(true)` iff every check parity matches the surviving data
    /// (and implicitly reconstructed missing data, if any). Accumulates all
    /// byte differences without short-circuiting, using zero scratch bytes and
    /// zero heap allocations.
    pub fn verify(&self, req: VerifyRequest<'_, '_>) -> Result<bool, ParityError> {
        if req.data.len() <= FAST_INPUTS {
            self.verify_with_cap::<FAST_INPUTS>(req)
        } else {
            self.verify_wide(req)
        }
    }

    #[inline(never)]
    fn verify_wide(&self, req: VerifyRequest<'_, '_>) -> Result<bool, ParityError> {
        self.verify_with_cap::<MAX_INPUTS>(req)
    }

    #[inline(always)]
    fn verify_with_cap<const CAP: usize>(
        &self,
        req: VerifyRequest<'_, '_>,
    ) -> Result<bool, ParityError> {
        let mut seen_data = [0u64; 4];
        let mut expected_len: Option<usize> = None;

        let mut inputs: [&[u8]; CAP] = [&[]; CAP];
        let mut in_slots: [DataSlot; CAP] = [DataSlot::ZERO; CAP];
        let mut in_d = 0usize;

        let mut missing_slots: [DataSlot; MAX_PARITY] = [DataSlot::ZERO; MAX_PARITY];
        let mut m_d = 0usize;

        for d in req.data {
            self.record_data_slot(&mut seen_data, d.slot)?;
            match d.role {
                Some(bytes) => {
                    check_shard_len(&mut expected_len, bytes.len())?;
                    inputs[in_d] = bytes;
                    in_slots[in_d] = d.slot;
                    in_d += 1;
                }
                None => {
                    if m_d < MAX_PARITY {
                        missing_slots[m_d] = d.slot;
                    }
                    m_d += 1;
                }
            }
        }
        self.ensure_complete_data(seen_data)?;

        let mut solve_parities: [ParityKind; MAX_PARITY] = [ParityKind::P; MAX_PARITY];
        let mut check_kinds: [ParityKind; MAX_PARITY] = [ParityKind::P; MAX_PARITY];
        let mut check_idx: [usize; MAX_PARITY] = [0; MAX_PARITY];
        let mut check_slices: [&[u8]; MAX_PARITY] = [&[]; MAX_PARITY];
        let mut in_p = 0usize;
        let mut check_cnt = 0usize;

        for (kind, opt) in req.parity.iter() {
            if let Some(bytes) = *opt {
                if !self.contains_parity(kind) {
                    return Err(ParityError::UnknownParityKind { kind });
                }
                check_shard_len(&mut expected_len, bytes.len())?;
                if in_p < m_d && in_p < MAX_PARITY {
                    solve_parities[in_p] = kind;
                    inputs[in_d + in_p] = bytes;
                } else if check_cnt < MAX_PARITY {
                    check_kinds[check_cnt] = kind;
                    check_idx[check_cnt] = check_cnt;
                    check_slices[check_cnt] = bytes;
                    check_cnt += 1;
                }
                in_p += 1;
            }
        }

        if in_p <= m_d {
            return Err(ParityError::InsufficientParity {
                needed: m_d + 1,
                present: in_p,
            });
        }
        debug_assert!(m_d < self.num_parity);
        debug_assert!((1..=MAX_PARITY).contains(&check_cnt));

        let n_inputs = in_d + m_d;
        let mut coeffs = [[0u8; CAP]; MAX_PARITY];
        let mut is_all_ones = [false; MAX_PARITY];

        build_recovery_rows(
            &in_slots[..in_d],
            &missing_slots[..m_d],
            &solve_parities[..m_d],
            &[None; MAX_PARITY][..m_d],
            &check_kinds[..check_cnt],
            &check_idx[..check_cnt],
            &mut coeffs,
            &mut is_all_ones,
        )?;

        let row0_xor = hoist_xor_row(&mut coeffs, &is_all_ones, &mut check_slices[..check_cnt]);

        let coeff_slices: [&[u8]; MAX_PARITY] = [
            &coeffs[0][..n_inputs],
            &coeffs[1][..n_inputs],
            &coeffs[2][..n_inputs],
        ];
        let diff = self.dispatch.mul_acc_or_verify(
            &inputs[..n_inputs],
            &coeff_slices[..check_cnt],
            row0_xor,
            &mut [],
            Some(&check_slices[..check_cnt]),
        );
        Ok(diff == 0)
    }

    /// Fold a single-data-disk overwrite (`old` -> `new` at `req.slot`)
    /// directly into every `Some` parity buffer in `req.parity` in one fused
    /// pass without mutating `req.old`.
    ///
    /// Supplying zero `Some` parities is a validated no-op (`Ok(())`).
    pub fn update(&self, mut req: UpdateRequest<'_>) -> Result<(), ParityError> {
        if !self.contains_data(req.slot) {
            return Err(ParityError::UnknownDataSlot { slot: req.slot });
        }
        let mut expected_len: Option<usize> = None;
        check_shard_len(&mut expected_len, req.old.len())?;
        check_shard_len(&mut expected_len, req.new.len())?;

        let mut coeffs = [0u8; MAX_PARITY];
        let mut targets: [&mut [u8]; MAX_PARITY] = [&mut [], &mut [], &mut []];
        let mut count = 0usize;

        for (kind, opt) in req.parity.iter_mut() {
            if let Some(bytes) = opt {
                if !self.contains_parity(kind) {
                    return Err(ParityError::UnknownParityKind { kind });
                }
                check_shard_len(&mut expected_len, bytes.len())?;
                coeffs[count] = gf_coeff(kind, req.slot);
                targets[count] = bytes;
                count += 1;
            }
        }

        if count == 0 {
            return Ok(());
        }
        self.dispatch
            .rmw_delta(req.old, req.new, &coeffs[..count], &mut targets[..count]);
        Ok(())
    }
}

/// Build the combined `(out_d + out_p) x (in_d + m_d)` GF(2^8) linear map from
/// surviving data (`in_slots`) and the first `m_d` solve parities
/// (`solve_parities`) directly to each requested data output row and each
/// requested parity output/check row.
#[allow(clippy::too_many_arguments)]
fn build_recovery_rows<const CAP: usize>(
    in_slots: &[DataSlot],
    missing_slots: &[DataSlot],
    solve_parities: &[ParityKind],
    missing_out_idx: &[Option<usize>],
    parity_kinds: &[ParityKind],
    parity_out_idx: &[usize],
    coeffs: &mut [[u8; CAP]; MAX_PARITY],
    is_all_ones: &mut [bool; MAX_PARITY],
) -> Result<(), ParityError> {
    let in_d = in_slots.len();
    let m_d = missing_slots.len();
    let n_inputs = in_d + m_d;

    if m_d == 0 {
        for (&kind, &row) in parity_kinds.iter().zip(parity_out_idx.iter()) {
            let mut all_ones = true;
            for (j, &slot) in in_slots.iter().enumerate() {
                let c = gf_coeff(kind, slot);
                coeffs[row][j] = c;
                all_ones &= c == 1;
            }
            is_all_ones[row] = all_ones;
        }
        return Ok(());
    }

    let mut mat = [[0u8; MAX_PARITY]; MAX_PARITY];
    for (r, &p_kind) in solve_parities.iter().enumerate() {
        for (c, &d_slot) in missing_slots.iter().enumerate() {
            mat[r][c] = gf_coeff(p_kind, d_slot);
        }
    }
    let inv = invert_gf_matrix(&mut mat, m_d)?;

    // Precompute full `u_c` recovery rows when any output/check parity needs them.
    let need_all_missing = !parity_kinds.is_empty();
    let mut missing_rows = [[0u8; CAP]; MAX_PARITY];

    for c in 0..m_d {
        let emit_row = missing_out_idx[c];
        if emit_row.is_none() && !need_all_missing {
            continue;
        }
        let target_row = if let Some(r) = emit_row {
            &mut coeffs[r]
        } else {
            &mut missing_rows[c]
        };

        let mut all_ones = true;
        for (j, &d_slot) in in_slots.iter().enumerate() {
            let mut w = 0u8;
            for (r, &p_kind) in solve_parities.iter().enumerate() {
                w ^= gf_mul(inv[c][r], gf_coeff(p_kind, d_slot));
            }
            target_row[j] = w;
            all_ones &= w == 1;
        }
        for r in 0..m_d {
            let w = inv[c][r];
            target_row[in_d + r] = w;
            all_ones &= w == 1;
        }

        if let Some(r) = emit_row {
            is_all_ones[r] = all_ones;
            if need_all_missing {
                missing_rows[c][..n_inputs].copy_from_slice(&coeffs[r][..n_inputs]);
            }
        }
    }

    for (&p_kind, &row) in parity_kinds.iter().zip(parity_out_idx.iter()) {
        let mut p_miss = [0u8; MAX_PARITY];
        for (c, &d_slot) in missing_slots.iter().enumerate() {
            p_miss[c] = gf_coeff(p_kind, d_slot);
        }
        let mut all_ones = true;
        for (j, &d_slot) in in_slots.iter().enumerate() {
            let mut w = gf_coeff(p_kind, d_slot);
            for c in 0..m_d {
                w ^= gf_mul(p_miss[c], missing_rows[c][j]);
            }
            coeffs[row][j] = w;
            all_ones &= w == 1;
        }
        for r in 0..m_d {
            let mut w = 0u8;
            for c in 0..m_d {
                w ^= gf_mul(p_miss[c], inv[c][r]);
            }
            coeffs[row][in_d + r] = w;
            all_ones &= w == 1;
        }
        is_all_ones[row] = all_ones;
    }

    Ok(())
}

/// If any row in `0..rows.len()` has all `1` coefficients, swap it into row `0`
/// along with its matching output/expected buffer and return `true`.
#[inline]
fn hoist_xor_row<T, const CAP: usize>(
    coeffs: &mut [[u8; CAP]; MAX_PARITY],
    is_all_ones: &[bool; MAX_PARITY],
    rows: &mut [T],
) -> bool {
    if is_all_ones[0] {
        return true;
    }
    if let Some(xor_row) = (1..rows.len()).find(|&r| is_all_ones[r]) {
        coeffs.swap(0, xor_row);
        rows.swap(0, xor_row);
        return true;
    }
    false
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

#[inline]
fn check_shard_len(expected: &mut Option<usize>, got: usize) -> Result<(), ParityError> {
    if got == 0 {
        return Err(ParityError::EmptyShard);
    }
    if let Some(exp) = *expected {
        if got != exp {
            return Err(ParityError::MismatchedShardLen { expected: exp, got });
        }
    } else {
        *expected = Some(got);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DataShard, MAX_DATA_SLOT, PARITY_SLOT_P, PARITY_SLOT_Q, PARITY_SLOT_R, Parities};

    fn ds(slot: u8) -> DataSlot {
        DataSlot::new(slot).unwrap()
    }

    #[test]
    fn internal_topology_canonicalization_copy_and_debug() {
        fn assert_traits<T: Copy + Clone + Send + Sync>() {}
        assert_traits::<ParityCode>();
        assert!(std::mem::size_of::<ParityCode>() <= 64);

        let pc = ParityCode::with_slots(
            &[ds(254), ds(64), ds(63), ds(42), ds(0), ds(128)],
            &[ParityKind::R, ParityKind::P],
        )
        .unwrap();
        let pc_copy = pc;
        assert_eq!(pc_copy.parity_kinds(), &[ParityKind::P, ParityKind::R]);
        assert_eq!(pc.data_mask.iter().map(|w| w.count_ones()).sum::<u32>(), 6);
        assert!(pc.contains_data(ds(0)));
        assert!(pc.contains_data(ds(63)));
        assert!(pc.contains_data(ds(64)));
        assert!(pc.contains_data(ds(128)));
        assert!(pc.contains_data(ds(254)));
        assert!(!pc.contains_data(ds(1)));
        assert!(pc.contains_parity(ParityKind::R));
        assert!(!pc.contains_parity(ParityKind::Q));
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
    fn solve_absent_data_and_surplus_parity_semantics() {
        let len = 513;
        let slots = [ds(0), ds(2), ds(5), ds(9)];
        let pc = ParityCode::with_slots(&slots, &ParityKind::ALL).unwrap();
        let data: Vec<Vec<u8>> = (0..4)
            .map(|i| {
                (0..len)
                    .map(|b| ((b * 37 + i * 71 + 13) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let mut p = vec![0xAA; len];
        let mut q = vec![0xAA; len];
        let mut r = vec![0xAA; len];
        let mut d_in = [
            DataShard::new(slots[0], ShardRole::Input(&data[0])),
            DataShard::new(slots[1], ShardRole::Input(&data[1])),
            DataShard::new(slots[2], ShardRole::Input(&data[2])),
            DataShard::new(slots[3], ShardRole::Input(&data[3])),
        ];
        pc.solve(SolveRequest {
            data: &mut d_in,
            parity: Parities {
                p: ShardRole::Output(&mut p),
                q: ShardRole::Output(&mut q),
                r: ShardRole::Output(&mut r),
            },
        })
        .unwrap();

        // Two missing data (slots[0] Output, slots[3] Absent), P+Q Input, R Input (surplus):
        // corrupting R must NOT affect reconstruction because only the first 2 (P, Q) are used!
        let mut r_bad = r.clone();
        r_bad[0] ^= 0xFF;
        let mut out0 = vec![0xCC; len];
        let mut d_req = [
            DataShard::new(slots[0], ShardRole::Output(&mut out0)),
            DataShard::new(slots[1], ShardRole::Input(&data[1])),
            DataShard::new(slots[2], ShardRole::Input(&data[2])),
            DataShard::new(slots[3], ShardRole::Absent),
        ];
        pc.solve(SolveRequest {
            data: &mut d_req,
            parity: Parities {
                p: ShardRole::Input(&p),
                q: ShardRole::Input(&q),
                r: ShardRole::Input(&r_bad),
            },
        })
        .unwrap();
        assert_eq!(out0, data[0]);

        // Zero outputs -> NoOutputShards.
        let mut d_all_in = [
            DataShard::new(slots[0], ShardRole::Input(&data[0])),
            DataShard::new(slots[1], ShardRole::Input(&data[1])),
            DataShard::new(slots[2], ShardRole::Input(&data[2])),
            DataShard::new(slots[3], ShardRole::Input(&data[3])),
        ];
        assert_eq!(
            pc.solve(SolveRequest {
                data: &mut d_all_in,
                parity: Parities {
                    p: ShardRole::Input(&p),
                    q: ShardRole::Absent,
                    r: ShardRole::Absent,
                },
            }),
            Err(ParityError::NoOutputShards)
        );
    }

    #[test]
    fn separate_data_and_parity_lifetimes_compile_for_solve() {
        let len = 64;
        let pc = ParityCode::new(2, 1).unwrap();
        let d0 = vec![0x11u8; len];
        let d1 = vec![0x22u8; len];
        let mut d_req = [
            DataShard::new(ds(0), ShardRole::Input(&d0)),
            DataShard::new(ds(1), ShardRole::Input(&d1)),
        ];
        {
            // Parity buffer has a strictly shorter lifetime than data buffers.
            let mut p = vec![0u8; len];
            pc.solve(SolveRequest {
                data: &mut d_req,
                parity: Parities::default().with(ParityKind::P, ShardRole::Output(&mut p)),
            })
            .unwrap();
            assert!(p.iter().all(|&b| b == 0x33));
        }
    }
}
