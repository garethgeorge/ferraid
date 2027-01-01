//! Unified register-fused `GF(2^8)` multiply-accumulate, verify, and RMW
//! delta kernels backed by `fearless_simd` with split-nibble lookup tables and
//! zero `unsafe`.

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16};

use crate::gf256::{MUL_HI, MUL_LO};
use crate::{FAST_INPUTS, MAX_INPUTS, MAX_PARITY};

/// L1d-resident outer chunk size for fused multi-row operations.
///
/// At `4 KiB`, up to `MAX_PARITY` (3) output/check slices (`12 KiB`) plus an
/// active input chunk (`4 KiB`) sit comfortably inside a 32 KiB 8-way L1d cache
/// while avoiding page-aligned set-conflict thrashing.
pub(crate) const FUSE_CHUNK_BYTES: usize = 4096;

/// Zero-initialized `.bss` sentinel slice used only to pad unused slots of the
/// stack `[&[u8; FUSE_CHUNK_BYTES]; N]` table.
static ZERO_CHUNK: [u8; FUSE_CHUNK_BYTES] = [0u8; FUSE_CHUNK_BYTES];

/// Runtime SIMD backend selector wrapping `fearless_simd::Level`.
#[derive(Clone, Copy)]
pub(crate) struct Dispatch(Level);

impl Dispatch {
    #[inline]
    pub(crate) fn new() -> Self {
        Self(Level::new())
    }

    /// Execute one fused multiply-accumulate pass over `inputs` using per-row
    /// coefficient slices in `coeffs`.
    ///
    /// - When `expected` is `None`, writes computed rows directly into `outputs`.
    /// - When `expected` is `Some(exp)`, XOR-OR reduces computed rows directly
    ///   against `exp` in registers (zero scratch bytes) and returns `0` iff
    ///   every byte of every row matched (non-short-circuiting).
    ///
    /// Callers guarantee `coeffs.len() == out_count`, `1 <= out_count <= 3`,
    /// every input/output/expected slice has the same non-zero `len`, every
    /// `coeffs[r].len() == inputs.len()`, and if `row0_xor` is true then every
    /// byte in `coeffs[0]` equals `1`.
    #[inline]
    pub(crate) fn mul_acc_or_verify(
        self,
        inputs: &[&[u8]],
        coeffs: &[&[u8]],
        row0_xor: bool,
        outputs: &mut [&mut [u8]],
        expected: Option<&[&[u8]]>,
    ) -> u8 {
        dispatch!(self.0, simd => {
            mul_acc_or_verify_simd(simd, inputs, coeffs, row0_xor, outputs, expected)
        })
    }

    /// Execute one fused RMW delta pass (`delta = old ^ new` purely in
    /// registers, folding `coeff * delta` into each target parity buffer in
    /// place without mutating `old`).
    ///
    /// Callers guarantee `1 <= coeffs.len() == targets.len() <= 3`, and `old`,
    /// `new`, and every target share the same non-zero length.
    #[inline]
    pub(crate) fn rmw_delta(
        self,
        old: &[u8],
        new: &[u8],
        coeffs: &[u8],
        targets: &mut [&mut [u8]],
    ) {
        dispatch!(self.0, simd => {
            rmw_delta_simd(simd, old, new, coeffs, targets);
        });
    }
}

#[inline(always)]
fn load_luts<S: Simd>(simd: S, coeff: u8) -> (S::u8s, S::u8s) {
    let lo_tbl = S::u8s::block_splat(u8x16::from_slice(simd, &MUL_LO[coeff as usize]));
    let hi_tbl = S::u8s::block_splat(u8x16::from_slice(simd, &MUL_HI[coeff as usize]));
    (lo_tbl, hi_tbl)
}

#[inline(always)]
fn gf_mul_vec<S: Simd>(simd: S, v: S::u8s, lo_tbl: S::u8s, hi_tbl: S::u8s, mask: S::u8s) -> S::u8s {
    let _ = simd;
    // `fearless_simd`'s `shr` on `u8x*` already zero-fills the upper nibble.
    lo_tbl.swizzle_dyn_within_blocks(v & mask) ^ hi_tbl.swizzle_dyn_within_blocks(v >> 4_u32)
}

#[inline(always)]
fn gf_mul_byte(coeff: u8, byte: u8) -> u8 {
    MUL_LO[coeff as usize][(byte & 0x0f) as usize] ^ MUL_HI[coeff as usize][(byte >> 4) as usize]
}

#[inline(always)]
fn fill_full_chunks<'a>(
    inputs: &[&'a [u8]],
    off: usize,
    end: usize,
    dst: &mut [&'a [u8; FUSE_CHUNK_BYTES]],
) {
    for (slot, &inp) in dst.iter_mut().zip(inputs.iter()) {
        *slot = <&[u8; FUSE_CHUNK_BYTES]>::try_from(&inp[off..end])
            .expect("full chunk length equals FUSE_CHUNK_BYTES");
    }
}

#[inline(always)]
fn as_4k_mut(buf: &mut [u8], off: usize, end: usize) -> &mut [u8; FUSE_CHUNK_BYTES] {
    <&mut [u8; FUSE_CHUNK_BYTES]>::try_from(&mut buf[off..end])
        .expect("full output chunk length equals FUSE_CHUNK_BYTES")
}

#[inline(always)]
fn as_4k(buf: &[u8], off: usize, end: usize) -> &[u8; FUSE_CHUNK_BYTES] {
    <&[u8; FUSE_CHUNK_BYTES]>::try_from(&buf[off..end])
        .expect("full expected chunk length equals FUSE_CHUNK_BYTES")
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn mul_acc_4k_step<S: Simd>(
    simd: S,
    fin: &[&[u8; FUSE_CHUNK_BYTES]],
    coeffs: &[&[u8]],
    row0_xor: bool,
    outputs: &mut [&mut [u8]],
    expected: Option<&[&[u8]]>,
    off: usize,
    end: usize,
    diff_vec: &mut S::u8s,
) {
    let n_in = fin.len();
    let m = coeffs.len();
    let mut dummy0 = [0u8; 0];
    let mut dummy1 = [0u8; 0];
    let mut dummy2 = [0u8; 0];

    macro_rules! dispatch_rows {
        ($verify:expr, $o0:expr, $o1:expr, $o2:expr, $e0:expr, $e1:expr, $e2:expr) => {
            match (m, row0_xor) {
                (1, true) => mul_acc_m1_xor_4k::<S, $verify>(simd, fin, $o0, $e0, diff_vec),
                (1, false) => mul_acc_m1_gf_4k::<S, $verify>(
                    simd,
                    fin,
                    &coeffs[0][..n_in],
                    $o0,
                    $e0,
                    diff_vec,
                ),
                (2, true) => mul_acc_m2_xor_4k::<S, $verify>(
                    simd,
                    fin,
                    &coeffs[1][..n_in],
                    $o0,
                    $o1,
                    $e0,
                    $e1,
                    diff_vec,
                ),
                (2, false) => mul_acc_m2_gf_4k::<S, $verify>(
                    simd,
                    fin,
                    &coeffs[0][..n_in],
                    &coeffs[1][..n_in],
                    $o0,
                    $o1,
                    $e0,
                    $e1,
                    diff_vec,
                ),
                (3, true) => mul_acc_m3_xor_4k::<S, $verify>(
                    simd,
                    fin,
                    &coeffs[1][..n_in],
                    &coeffs[2][..n_in],
                    $o0,
                    $o1,
                    $o2,
                    $e0,
                    $e1,
                    $e2,
                    diff_vec,
                ),
                (3, false) => mul_acc_m3_gf_4k::<S, $verify>(
                    simd,
                    fin,
                    &coeffs[0][..n_in],
                    &coeffs[1][..n_in],
                    &coeffs[2][..n_in],
                    $o0,
                    $o1,
                    $o2,
                    $e0,
                    $e1,
                    $e2,
                    diff_vec,
                ),
                _ => unreachable!("mul_acc_or_verify expects 1..=3 rows"),
            }
        };
    }

    match expected {
        None => {
            let (o0, o1, o2): (&mut [u8], &mut [u8], &mut [u8]) = match outputs {
                [s0] => (as_4k_mut(s0, off, end), &mut dummy1, &mut dummy2),
                [s0, s1] => (
                    as_4k_mut(s0, off, end),
                    as_4k_mut(s1, off, end),
                    &mut dummy2,
                ),
                [s0, s1, s2] => (
                    as_4k_mut(s0, off, end),
                    as_4k_mut(s1, off, end),
                    as_4k_mut(s2, off, end),
                ),
                _ => unreachable!("mul_acc_or_verify expects 1..=3 outputs"),
            };
            dispatch_rows!(false, o0, o1, o2, &ZERO_CHUNK, &ZERO_CHUNK, &ZERO_CHUNK);
        }
        Some(exp) => {
            let (e0, e1, e2) = match exp {
                [x0] => (as_4k(x0, off, end), &ZERO_CHUNK, &ZERO_CHUNK),
                [x0, x1] => (as_4k(x0, off, end), as_4k(x1, off, end), &ZERO_CHUNK),
                [x0, x1, x2] => (
                    as_4k(x0, off, end),
                    as_4k(x1, off, end),
                    as_4k(x2, off, end),
                ),
                _ => unreachable!("mul_acc_or_verify expects 1..=3 expected rows"),
            };
            dispatch_rows!(true, &mut dummy0, &mut dummy1, &mut dummy2, e0, e1, e2);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn run_partial_tail<S: Simd>(
    simd: S,
    inputs: &[&[u8]],
    coeffs: &[&[u8]],
    row0_xor: bool,
    outputs: &mut [&mut [u8]],
    expected: Option<&[&[u8]]>,
    off: usize,
    end: usize,
    diff_vec: &mut S::u8s,
) -> u8 {
    let chunk_len = end - off;
    let w = S::u8s::LEN;
    let vec_len = (chunk_len / w) * w;
    if vec_len > 0 {
        match expected {
            None => mul_acc_partial::<S, false>(
                simd,
                inputs,
                coeffs,
                row0_xor,
                outputs,
                &[],
                off,
                vec_len,
                diff_vec,
            ),
            Some(exp) => mul_acc_partial::<S, true>(
                simd,
                inputs,
                coeffs,
                row0_xor,
                &mut [],
                exp,
                off,
                vec_len,
                diff_vec,
            ),
        }
    }
    if vec_len < chunk_len {
        scalar_tail(
            inputs,
            coeffs,
            row0_xor,
            off + vec_len,
            end,
            outputs,
            expected,
        )
    } else {
        0
    }
}

#[inline(always)]
fn mul_acc_loop<'a, S: Simd>(
    simd: S,
    inputs: &[&'a [u8]],
    coeffs: &[&[u8]],
    row0_xor: bool,
    outputs: &mut [&mut [u8]],
    expected: Option<&[&[u8]]>,
    full_buf: &mut [&'a [u8; FUSE_CHUNK_BYTES]],
) -> u8 {
    let len = inputs[0].len();
    let n_in = inputs.len();
    let mut diff_vec = S::u8s::splat(simd, 0);
    let mut tail_diff = 0u8;
    let mut off = 0usize;

    while len - off >= FUSE_CHUNK_BYTES {
        let end = off + FUSE_CHUNK_BYTES;
        fill_full_chunks(inputs, off, end, &mut full_buf[..n_in]);
        mul_acc_4k_step(
            simd,
            &full_buf[..n_in],
            coeffs,
            row0_xor,
            outputs,
            expected,
            off,
            end,
            &mut diff_vec,
        );
        off = end;
    }

    if off < len {
        tail_diff |= run_partial_tail(
            simd,
            inputs,
            coeffs,
            row0_xor,
            outputs,
            expected,
            off,
            len,
            &mut diff_vec,
        );
    }

    if expected.is_some() {
        diff_vec.as_slice().iter().fold(tail_diff, |r, &b| r | b)
    } else {
        0
    }
}

#[inline(never)]
fn mul_acc_or_verify_wide<S: Simd>(
    simd: S,
    inputs: &[&[u8]],
    coeffs: &[&[u8]],
    row0_xor: bool,
    outputs: &mut [&mut [u8]],
    expected: Option<&[&[u8]]>,
) -> u8 {
    // Re-enter `simd.vectorize` so `#[inline(never)]` preserves target features
    // (e.g. AVX2 / SSE4.2) instead of falling back to baseline SSE2.
    simd.vectorize(
        #[inline(always)]
        || {
            let mut full_in: [&[u8; FUSE_CHUNK_BYTES]; MAX_INPUTS] = [&ZERO_CHUNK; MAX_INPUTS];
            mul_acc_loop(
                simd,
                inputs,
                coeffs,
                row0_xor,
                outputs,
                expected,
                &mut full_in,
            )
        },
    )
}

#[inline(always)]
fn mul_acc_or_verify_simd<S: Simd>(
    simd: S,
    inputs: &[&[u8]],
    coeffs: &[&[u8]],
    row0_xor: bool,
    outputs: &mut [&mut [u8]],
    expected: Option<&[&[u8]]>,
) -> u8 {
    let len = inputs[0].len();
    if len < FUSE_CHUNK_BYTES {
        let mut diff_vec = S::u8s::splat(simd, 0);
        let tail_diff = run_partial_tail(
            simd,
            inputs,
            coeffs,
            row0_xor,
            outputs,
            expected,
            0,
            len,
            &mut diff_vec,
        );
        return if expected.is_some() {
            diff_vec.as_slice().iter().fold(tail_diff, |r, &b| r | b)
        } else {
            0
        };
    }

    if inputs.len() <= FAST_INPUTS {
        let mut full_in: [&[u8; FUSE_CHUNK_BYTES]; FAST_INPUTS] = [&ZERO_CHUNK; FAST_INPUTS];
        mul_acc_loop(
            simd,
            inputs,
            coeffs,
            row0_xor,
            outputs,
            expected,
            &mut full_in,
        )
    } else {
        mul_acc_or_verify_wide(simd, inputs, coeffs, row0_xor, outputs, expected)
    }
}

#[inline(always)]
fn finish_lane_4k<S: Simd, const VERIFY: bool>(
    simd: S,
    acc: S::u8s,
    out: &mut [u8],
    exp: &[u8; FUSE_CHUNK_BYTES],
    off: usize,
    w: usize,
    diff_vec: &mut S::u8s,
) {
    if VERIFY {
        *diff_vec |= acc ^ S::u8s::from_slice(simd, &exp[off..off + w]);
    } else {
        acc.store_slice(&mut out[off..off + w]);
    }
}

/// `M = 1, ROW0_XOR = true, K = 4`: pure XOR fast path, zero LUTs.
#[inline(always)]
fn mul_acc_m1_xor_4k<S: Simd, const VERIFY: bool>(
    simd: S,
    inputs: &[&[u8; FUSE_CHUNK_BYTES]],
    out0: &mut [u8],
    exp0: &[u8; FUSE_CHUNK_BYTES],
    diff_vec: &mut S::u8s,
) {
    let w = S::u8s::LEN;
    let stride = 4 * w;
    let batches = FUSE_CHUNK_BYTES / stride;
    for batch in 0..batches {
        let pos = batch * stride;
        let mut a0 = S::u8s::splat(simd, 0);
        let mut a1 = S::u8s::splat(simd, 0);
        let mut a2 = S::u8s::splat(simd, 0);
        let mut a3 = S::u8s::splat(simd, 0);
        for &inp in inputs {
            let s = &inp[pos..pos + stride];
            a0 ^= S::u8s::from_slice(simd, &s[..w]);
            a1 ^= S::u8s::from_slice(simd, &s[w..2 * w]);
            a2 ^= S::u8s::from_slice(simd, &s[2 * w..3 * w]);
            a3 ^= S::u8s::from_slice(simd, &s[3 * w..stride]);
        }
        finish_lane_4k::<S, VERIFY>(simd, a0, out0, exp0, pos, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, a1, out0, exp0, pos + w, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, a2, out0, exp0, pos + 2 * w, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, a3, out0, exp0, pos + 3 * w, w, diff_vec);
    }
}

/// `M = 1, ROW0_XOR = false, K = 4`: streams one lane at a time inside the
/// input loop so register pressure stays far below 16 vector registers.
#[inline(always)]
fn mul_acc_m1_gf_4k<S: Simd, const VERIFY: bool>(
    simd: S,
    inputs: &[&[u8; FUSE_CHUNK_BYTES]],
    coeffs0: &[u8],
    out0: &mut [u8],
    exp0: &[u8; FUSE_CHUNK_BYTES],
    diff_vec: &mut S::u8s,
) {
    let w = S::u8s::LEN;
    let stride = 4 * w;
    let batches = FUSE_CHUNK_BYTES / stride;
    let mask = S::u8s::splat(simd, 0x0f);
    for batch in 0..batches {
        let pos = batch * stride;
        let mut a0 = S::u8s::splat(simd, 0);
        let mut a1 = S::u8s::splat(simd, 0);
        let mut a2 = S::u8s::splat(simd, 0);
        let mut a3 = S::u8s::splat(simd, 0);
        for (&inp, &c0) in inputs.iter().zip(coeffs0.iter()) {
            let s = &inp[pos..pos + stride];
            let (lo, hi) = load_luts(simd, c0);
            a0 ^= gf_mul_vec(simd, S::u8s::from_slice(simd, &s[..w]), lo, hi, mask);
            a1 ^= gf_mul_vec(simd, S::u8s::from_slice(simd, &s[w..2 * w]), lo, hi, mask);
            a2 ^= gf_mul_vec(
                simd,
                S::u8s::from_slice(simd, &s[2 * w..3 * w]),
                lo,
                hi,
                mask,
            );
            a3 ^= gf_mul_vec(
                simd,
                S::u8s::from_slice(simd, &s[3 * w..stride]),
                lo,
                hi,
                mask,
            );
        }
        finish_lane_4k::<S, VERIFY>(simd, a0, out0, exp0, pos, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, a1, out0, exp0, pos + w, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, a2, out0, exp0, pos + 2 * w, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, a3, out0, exp0, pos + 3 * w, w, diff_vec);
    }
}

/// `M = 2, ROW0_XOR = true, K = 4`: fuses e.g. `4d2p` (`P` + `Q`) in a single
/// pass. No inner branch diamond so LLVM never keeps all 4 lanes live at once.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn mul_acc_m2_xor_4k<S: Simd, const VERIFY: bool>(
    simd: S,
    inputs: &[&[u8; FUSE_CHUNK_BYTES]],
    coeffs1: &[u8],
    out0: &mut [u8],
    out1: &mut [u8],
    exp0: &[u8; FUSE_CHUNK_BYTES],
    exp1: &[u8; FUSE_CHUNK_BYTES],
    diff_vec: &mut S::u8s,
) {
    let w = S::u8s::LEN;
    let stride = 4 * w;
    let batches = FUSE_CHUNK_BYTES / stride;
    let mask = S::u8s::splat(simd, 0x0f);
    for batch in 0..batches {
        let pos = batch * stride;
        let mut a0 = S::u8s::splat(simd, 0);
        let mut a1 = S::u8s::splat(simd, 0);
        let mut a2 = S::u8s::splat(simd, 0);
        let mut a3 = S::u8s::splat(simd, 0);
        let mut b0 = S::u8s::splat(simd, 0);
        let mut b1 = S::u8s::splat(simd, 0);
        let mut b2 = S::u8s::splat(simd, 0);
        let mut b3 = S::u8s::splat(simd, 0);
        for (&inp, &c1) in inputs.iter().zip(coeffs1.iter()) {
            let s = &inp[pos..pos + stride];
            let (lo1, hi1) = load_luts(simd, c1);
            let v0 = S::u8s::from_slice(simd, &s[..w]);
            a0 ^= v0;
            b0 ^= gf_mul_vec(simd, v0, lo1, hi1, mask);
            let v1 = S::u8s::from_slice(simd, &s[w..2 * w]);
            a1 ^= v1;
            b1 ^= gf_mul_vec(simd, v1, lo1, hi1, mask);
            let v2 = S::u8s::from_slice(simd, &s[2 * w..3 * w]);
            a2 ^= v2;
            b2 ^= gf_mul_vec(simd, v2, lo1, hi1, mask);
            let v3 = S::u8s::from_slice(simd, &s[3 * w..stride]);
            a3 ^= v3;
            b3 ^= gf_mul_vec(simd, v3, lo1, hi1, mask);
        }
        finish_lane_4k::<S, VERIFY>(simd, a0, out0, exp0, pos, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, a1, out0, exp0, pos + w, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, a2, out0, exp0, pos + 2 * w, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, a3, out0, exp0, pos + 3 * w, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, b0, out1, exp1, pos, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, b1, out1, exp1, pos + w, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, b2, out1, exp1, pos + 2 * w, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, b3, out1, exp1, pos + 3 * w, w, diff_vec);
    }
}

/// `M = 2, ROW0_XOR = false, K = 2`: two arbitrary rows (e.g. `Q+R` or 2-data
/// erasure solve).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn mul_acc_m2_gf_4k<S: Simd, const VERIFY: bool>(
    simd: S,
    inputs: &[&[u8; FUSE_CHUNK_BYTES]],
    coeffs0: &[u8],
    coeffs1: &[u8],
    out0: &mut [u8],
    out1: &mut [u8],
    exp0: &[u8; FUSE_CHUNK_BYTES],
    exp1: &[u8; FUSE_CHUNK_BYTES],
    diff_vec: &mut S::u8s,
) {
    let w = S::u8s::LEN;
    let stride = 2 * w;
    let batches = FUSE_CHUNK_BYTES / stride;
    let mask = S::u8s::splat(simd, 0x0f);
    for batch in 0..batches {
        let pos = batch * stride;
        let mut a0 = S::u8s::splat(simd, 0);
        let mut a1 = S::u8s::splat(simd, 0);
        let mut b0 = S::u8s::splat(simd, 0);
        let mut b1 = S::u8s::splat(simd, 0);
        for ((&inp, &c0), &c1) in inputs.iter().zip(coeffs0.iter()).zip(coeffs1.iter()) {
            let s = &inp[pos..pos + stride];
            let v0 = S::u8s::from_slice(simd, &s[..w]);
            let v1 = S::u8s::from_slice(simd, &s[w..stride]);
            let (lo0, hi0) = load_luts(simd, c0);
            a0 ^= gf_mul_vec(simd, v0, lo0, hi0, mask);
            a1 ^= gf_mul_vec(simd, v1, lo0, hi0, mask);
            let (lo1, hi1) = load_luts(simd, c1);
            b0 ^= gf_mul_vec(simd, v0, lo1, hi1, mask);
            b1 ^= gf_mul_vec(simd, v1, lo1, hi1, mask);
        }
        finish_lane_4k::<S, VERIFY>(simd, a0, out0, exp0, pos, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, a1, out0, exp0, pos + w, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, b0, out1, exp1, pos, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, b1, out1, exp1, pos + w, w, diff_vec);
    }
}

/// `M = 3, ROW0_XOR = true, K = 2`: fuses `P + Q + R` in a single pass.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn mul_acc_m3_xor_4k<S: Simd, const VERIFY: bool>(
    simd: S,
    inputs: &[&[u8; FUSE_CHUNK_BYTES]],
    coeffs1: &[u8],
    coeffs2: &[u8],
    out0: &mut [u8],
    out1: &mut [u8],
    out2: &mut [u8],
    exp0: &[u8; FUSE_CHUNK_BYTES],
    exp1: &[u8; FUSE_CHUNK_BYTES],
    exp2: &[u8; FUSE_CHUNK_BYTES],
    diff_vec: &mut S::u8s,
) {
    let w = S::u8s::LEN;
    let stride = 2 * w;
    let batches = FUSE_CHUNK_BYTES / stride;
    let mask = S::u8s::splat(simd, 0x0f);
    for batch in 0..batches {
        let pos = batch * stride;
        let mut a0 = S::u8s::splat(simd, 0);
        let mut a1 = S::u8s::splat(simd, 0);
        let mut b0 = S::u8s::splat(simd, 0);
        let mut b1 = S::u8s::splat(simd, 0);
        let mut c0_acc = S::u8s::splat(simd, 0);
        let mut c1_acc = S::u8s::splat(simd, 0);
        for ((&inp, &c1), &c2) in inputs.iter().zip(coeffs1.iter()).zip(coeffs2.iter()) {
            let s = &inp[pos..pos + stride];
            let v0 = S::u8s::from_slice(simd, &s[..w]);
            let v1 = S::u8s::from_slice(simd, &s[w..stride]);
            a0 ^= v0;
            a1 ^= v1;
            let (lo1, hi1) = load_luts(simd, c1);
            b0 ^= gf_mul_vec(simd, v0, lo1, hi1, mask);
            b1 ^= gf_mul_vec(simd, v1, lo1, hi1, mask);
            let (lo2, hi2) = load_luts(simd, c2);
            c0_acc ^= gf_mul_vec(simd, v0, lo2, hi2, mask);
            c1_acc ^= gf_mul_vec(simd, v1, lo2, hi2, mask);
        }
        finish_lane_4k::<S, VERIFY>(simd, a0, out0, exp0, pos, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, a1, out0, exp0, pos + w, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, b0, out1, exp1, pos, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, b1, out1, exp1, pos + w, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, c0_acc, out2, exp2, pos, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, c1_acc, out2, exp2, pos + w, w, diff_vec);
    }
}

/// `M = 3, ROW0_XOR = false, K = 1`: three arbitrary rows (e.g. 3-data erasure
/// solve).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn mul_acc_m3_gf_4k<S: Simd, const VERIFY: bool>(
    simd: S,
    inputs: &[&[u8; FUSE_CHUNK_BYTES]],
    coeffs0: &[u8],
    coeffs1: &[u8],
    coeffs2: &[u8],
    out0: &mut [u8],
    out1: &mut [u8],
    out2: &mut [u8],
    exp0: &[u8; FUSE_CHUNK_BYTES],
    exp1: &[u8; FUSE_CHUNK_BYTES],
    exp2: &[u8; FUSE_CHUNK_BYTES],
    diff_vec: &mut S::u8s,
) {
    let w = S::u8s::LEN;
    let batches = FUSE_CHUNK_BYTES / w;
    let mask = S::u8s::splat(simd, 0x0f);
    for batch in 0..batches {
        let pos = batch * w;
        let mut a0 = S::u8s::splat(simd, 0);
        let mut b0 = S::u8s::splat(simd, 0);
        let mut c0_acc = S::u8s::splat(simd, 0);
        for (((&inp, &c0), &c1), &c2) in inputs
            .iter()
            .zip(coeffs0.iter())
            .zip(coeffs1.iter())
            .zip(coeffs2.iter())
        {
            let v = S::u8s::from_slice(simd, &inp[pos..pos + w]);
            let (lo0, hi0) = load_luts(simd, c0);
            a0 ^= gf_mul_vec(simd, v, lo0, hi0, mask);
            let (lo1, hi1) = load_luts(simd, c1);
            b0 ^= gf_mul_vec(simd, v, lo1, hi1, mask);
            let (lo2, hi2) = load_luts(simd, c2);
            c0_acc ^= gf_mul_vec(simd, v, lo2, hi2, mask);
        }
        finish_lane_4k::<S, VERIFY>(simd, a0, out0, exp0, pos, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, b0, out1, exp1, pos, w, diff_vec);
        finish_lane_4k::<S, VERIFY>(simd, c0_acc, out2, exp2, pos, w, diff_vec);
    }
}

/// Unified partial-chunk SIMD pass (`vec_len < 4 KiB`, exact multiple of
/// `S::u8s::LEN`) for both `solve` (`VERIFY = false`) and `verify`
/// (`VERIFY = true`). Slices inputs directly with `get` — zero stack table fill
/// and zero panic paths in the loop.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn mul_acc_partial<S: Simd, const VERIFY: bool>(
    simd: S,
    inputs: &[&[u8]],
    coeffs: &[&[u8]],
    row0_xor: bool,
    outputs: &mut [&mut [u8]],
    expected: &[&[u8]],
    off: usize,
    vec_len: usize,
    diff_vec: &mut S::u8s,
) {
    let w = S::u8s::LEN;
    let m = coeffs.len();
    let mask = S::u8s::splat(simd, 0x0f);
    let mut pos = 0usize;
    while pos < vec_len {
        let mut a0 = S::u8s::splat(simd, 0);
        let mut a1 = S::u8s::splat(simd, 0);
        let mut a2 = S::u8s::splat(simd, 0);
        for (j, &inp) in inputs.iter().enumerate() {
            let Some(lane) = inp.get(off + pos..off + pos + w) else {
                return;
            };
            let v = S::u8s::from_slice(simd, lane);
            if row0_xor {
                a0 ^= v;
            } else if let Some(&c0) = coeffs[0].get(j) {
                let (lo, hi) = load_luts(simd, c0);
                a0 ^= gf_mul_vec(simd, v, lo, hi, mask);
            }
            if m >= 2
                && let Some(&c1) = coeffs[1].get(j)
            {
                let (lo, hi) = load_luts(simd, c1);
                a1 ^= gf_mul_vec(simd, v, lo, hi, mask);
            }
            if m >= 3
                && let Some(&c2) = coeffs[2].get(j)
            {
                let (lo, hi) = load_luts(simd, c2);
                a2 ^= gf_mul_vec(simd, v, lo, hi, mask);
            }
        }
        let abs = off + pos;
        if VERIFY {
            if let Some(exp) = expected[0].get(abs..abs + w) {
                *diff_vec |= a0 ^ S::u8s::from_slice(simd, exp);
            }
            if m >= 2
                && let Some(exp) = expected[1].get(abs..abs + w)
            {
                *diff_vec |= a1 ^ S::u8s::from_slice(simd, exp);
            }
            if m >= 3
                && let Some(exp) = expected[2].get(abs..abs + w)
            {
                *diff_vec |= a2 ^ S::u8s::from_slice(simd, exp);
            }
        } else {
            if let Some(dst) = outputs[0].get_mut(abs..abs + w) {
                a0.store_slice(dst);
            }
            if m >= 2
                && let Some(dst) = outputs[1].get_mut(abs..abs + w)
            {
                a1.store_slice(dst);
            }
            if m >= 3
                && let Some(dst) = outputs[2].get_mut(abs..abs + w)
            {
                a2.store_slice(dst);
            }
        }
        pos += w;
    }
}

#[inline(always)]
fn scalar_tail(
    inputs: &[&[u8]],
    coeffs: &[&[u8]],
    row0_xor: bool,
    start: usize,
    end: usize,
    outputs: &mut [&mut [u8]],
    expected: Option<&[&[u8]]>,
) -> u8 {
    let m = coeffs.len();
    let mut diff = 0u8;
    for pos in start..end {
        for r in 0..m {
            let mut acc = 0u8;
            if r == 0 && row0_xor {
                for &inp in inputs {
                    acc ^= inp[pos];
                }
            } else {
                for (&inp, &k) in inputs.iter().zip(coeffs[r].iter()) {
                    acc ^= gf_mul_byte(k, inp[pos]);
                }
            }
            match expected {
                Some(exp) => diff |= acc ^ exp[r][pos],
                None => outputs[r][pos] = acc,
            }
        }
    }
    diff
}

/// Apply `rmw_delta` across `m = 1` target with `c0 == 1` hoisted to a const
/// generic so the hot loop has zero LUT loads and zero branches.
#[inline(always)]
fn rmw_delta_m1<S: Simd, const C0_ONE: bool>(
    simd: S,
    old_v: &[u8],
    new_v: &[u8],
    t0: &mut [u8],
    c0: u8,
    mask: S::u8s,
) {
    let w = S::u8s::LEN;
    let (lo0, hi0) = if C0_ONE {
        (S::u8s::splat(simd, 0), S::u8s::splat(simd, 0))
    } else {
        load_luts(simd, c0)
    };
    let mut pos = 0usize;
    while pos < old_v.len() {
        let d = S::u8s::from_slice(simd, &old_v[pos..pos + w])
            ^ S::u8s::from_slice(simd, &new_v[pos..pos + w]);
        let p0 = if C0_ONE {
            d
        } else {
            gf_mul_vec(simd, d, lo0, hi0, mask)
        };
        (S::u8s::from_slice(simd, &t0[pos..pos + w]) ^ p0).store_slice(&mut t0[pos..pos + w]);
        pos += w;
    }
}

/// Apply `rmw_delta` across `m = 2` targets with `c0 == 1` hoisted to a const
/// generic (zero branch inside the loop; `MUL_LO[1]/MUL_HI[1]` handles `c1 == 1`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn rmw_delta_m2<S: Simd, const C0_ONE: bool>(
    simd: S,
    old_v: &[u8],
    new_v: &[u8],
    t0: &mut [u8],
    t1: &mut [u8],
    c0: u8,
    c1: u8,
    mask: S::u8s,
) {
    let w = S::u8s::LEN;
    let (lo0, hi0) = if C0_ONE {
        (S::u8s::splat(simd, 0), S::u8s::splat(simd, 0))
    } else {
        load_luts(simd, c0)
    };
    let (lo1, hi1) = load_luts(simd, c1);
    let mut pos = 0usize;
    while pos < old_v.len() {
        let d = S::u8s::from_slice(simd, &old_v[pos..pos + w])
            ^ S::u8s::from_slice(simd, &new_v[pos..pos + w]);
        let p0 = if C0_ONE {
            d
        } else {
            gf_mul_vec(simd, d, lo0, hi0, mask)
        };
        let p1 = gf_mul_vec(simd, d, lo1, hi1, mask);
        (S::u8s::from_slice(simd, &t0[pos..pos + w]) ^ p0).store_slice(&mut t0[pos..pos + w]);
        (S::u8s::from_slice(simd, &t1[pos..pos + w]) ^ p1).store_slice(&mut t1[pos..pos + w]);
        pos += w;
    }
}

/// Apply `rmw_delta` across `m = 3` targets with `c0 == 1` hoisted to a const
/// generic (zero branch inside the loop; `MUL_LO[1]/MUL_HI[1]` handles `c1/c2 == 1`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn rmw_delta_m3<S: Simd, const C0_ONE: bool>(
    simd: S,
    old_v: &[u8],
    new_v: &[u8],
    t0: &mut [u8],
    t1: &mut [u8],
    t2: &mut [u8],
    c0: u8,
    c1: u8,
    c2: u8,
    mask: S::u8s,
) {
    let w = S::u8s::LEN;
    let (lo0, hi0) = if C0_ONE {
        (S::u8s::splat(simd, 0), S::u8s::splat(simd, 0))
    } else {
        load_luts(simd, c0)
    };
    let (lo1, hi1) = load_luts(simd, c1);
    let (lo2, hi2) = load_luts(simd, c2);
    let mut pos = 0usize;
    while pos < old_v.len() {
        let d = S::u8s::from_slice(simd, &old_v[pos..pos + w])
            ^ S::u8s::from_slice(simd, &new_v[pos..pos + w]);
        let p0 = if C0_ONE {
            d
        } else {
            gf_mul_vec(simd, d, lo0, hi0, mask)
        };
        let p1 = gf_mul_vec(simd, d, lo1, hi1, mask);
        let p2 = gf_mul_vec(simd, d, lo2, hi2, mask);
        (S::u8s::from_slice(simd, &t0[pos..pos + w]) ^ p0).store_slice(&mut t0[pos..pos + w]);
        (S::u8s::from_slice(simd, &t1[pos..pos + w]) ^ p1).store_slice(&mut t1[pos..pos + w]);
        (S::u8s::from_slice(simd, &t2[pos..pos + w]) ^ p2).store_slice(&mut t2[pos..pos + w]);
        pos += w;
    }
}

#[inline(always)]
fn rmw_delta_simd<S: Simd>(
    simd: S,
    old: &[u8],
    new: &[u8],
    coeffs: &[u8],
    targets: &mut [&mut [u8]],
) {
    let len = old.len();
    let w = S::u8s::LEN;
    let vec_len = (len / w) * w;
    let m = coeffs.len();
    debug_assert!((1..=MAX_PARITY).contains(&m));
    debug_assert_eq!(m, targets.len());

    let mask = S::u8s::splat(simd, 0x0f);
    let old_v = &old[..vec_len];
    let new_v = &new[..vec_len];

    match (m, coeffs[0] == 1) {
        (1, true) => {
            rmw_delta_m1::<S, true>(simd, old_v, new_v, &mut targets[0][..vec_len], 1, mask)
        }
        (1, false) => rmw_delta_m1::<S, false>(
            simd,
            old_v,
            new_v,
            &mut targets[0][..vec_len],
            coeffs[0],
            mask,
        ),
        (2, true) => {
            let (s0, rest) = targets.split_at_mut(1);
            rmw_delta_m2::<S, true>(
                simd,
                old_v,
                new_v,
                &mut s0[0][..vec_len],
                &mut rest[0][..vec_len],
                1,
                coeffs[1],
                mask,
            );
        }
        (2, false) => {
            let (s0, rest) = targets.split_at_mut(1);
            rmw_delta_m2::<S, false>(
                simd,
                old_v,
                new_v,
                &mut s0[0][..vec_len],
                &mut rest[0][..vec_len],
                coeffs[0],
                coeffs[1],
                mask,
            );
        }
        (3, true) => {
            let (s0, rest) = targets.split_at_mut(1);
            let (s1, s2) = rest.split_at_mut(1);
            rmw_delta_m3::<S, true>(
                simd,
                old_v,
                new_v,
                &mut s0[0][..vec_len],
                &mut s1[0][..vec_len],
                &mut s2[0][..vec_len],
                1,
                coeffs[1],
                coeffs[2],
                mask,
            );
        }
        (3, false) => {
            let (s0, rest) = targets.split_at_mut(1);
            let (s1, s2) = rest.split_at_mut(1);
            rmw_delta_m3::<S, false>(
                simd,
                old_v,
                new_v,
                &mut s0[0][..vec_len],
                &mut s1[0][..vec_len],
                &mut s2[0][..vec_len],
                coeffs[0],
                coeffs[1],
                coeffs[2],
                mask,
            );
        }
        _ => unreachable!("rmw_delta expects 1..=3 targets"),
    }

    for pos in vec_len..len {
        let d = old[pos] ^ new[pos];
        for (target, &coeff) in targets.iter_mut().zip(coeffs.iter()) {
            target[pos] ^= if coeff == 1 { d } else { gf_mul_byte(coeff, d) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{RngCore, SeedableRng};

    const LENGTHS: &[usize] = &[
        1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 129, 255, 511, 512, 513,
        4095, 4096, 4097, 8193,
    ];
    const GUARD: u8 = 0xE7;

    /// Naive shift-and-add `GF(2^8)` multiplication modulo `0x11d`.
    fn shift_add_gf_mul(mut a: u8, mut b: u8) -> u8 {
        let mut acc = 0u8;
        for _ in 0..8 {
            if (b & 1) != 0 {
                acc ^= a;
            }
            let hi = a & 0x80;
            a <<= 1;
            if hi != 0 {
                a ^= 0x1d;
            }
            b >>= 1;
        }
        acc
    }

    fn dispatches() -> Vec<(&'static str, Dispatch)> {
        let detected = Level::new();
        let mut out = vec![("fallback", Dispatch(Level::fallback()))];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if let Some(sse2) = detected.as_sse2() {
                out.push(("sse2", Dispatch(sse2.level())));
            }
            if let Some(sse4_2) = detected.as_sse4_2() {
                out.push(("sse4.2", Dispatch(sse4_2.level())));
            }
            if let Some(avx2) = detected.as_avx2() {
                out.push(("avx2", Dispatch(avx2.level())));
            }
            if let Some(avx512) = detected.as_avx512() {
                out.push(("avx512", Dispatch(avx512.level())));
            }
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            out.push(("default", Dispatch(detected)));
        }
        out
    }

    #[test]
    fn fused_mul_acc_and_verify_match_scalar_across_backends_and_shapes() {
        let mut rng = StdRng::seed_from_u64(0x510D_CAFE);
        let backends = dispatches();
        let num_inputs = 5usize;

        for &len in LENGTHS {
            let mut inputs_owned = Vec::with_capacity(num_inputs);
            for _ in 0..num_inputs {
                let mut v = vec![0u8; len];
                rng.fill_bytes(&mut v);
                inputs_owned.push(v);
            }
            let inputs: Vec<&[u8]> = inputs_owned.iter().map(Vec::as_slice).collect();

            for m in 1..=3usize {
                for row0_xor in [false, true] {
                    let mut coeffs_owned = vec![vec![0u8; num_inputs]; m];
                    for (r, row) in coeffs_owned.iter_mut().enumerate() {
                        for (j, c) in row.iter_mut().enumerate() {
                            *c = if r == 0 && row0_xor {
                                1
                            } else if r == 0 && j == 0 && len % 2 == 0 {
                                0
                            } else if r == 1 && j == 0 {
                                1
                            } else {
                                ((r * 53 + j * 37 + len * 7 + 3) & 0xff) as u8
                            };
                        }
                    }
                    let coeffs: Vec<&[u8]> = coeffs_owned.iter().map(Vec::as_slice).collect();

                    let mut expected = vec![vec![0u8; len]; m];
                    for r in 0..m {
                        for i in 0..len {
                            let mut acc = 0u8;
                            for j in 0..num_inputs {
                                acc ^= shift_add_gf_mul(coeffs[r][j], inputs[j][i]);
                            }
                            expected[r][i] = acc;
                        }
                    }
                    let exp_slices: Vec<&[u8]> = expected.iter().map(Vec::as_slice).collect();

                    for &(name, d) in &backends {
                        let mut outs_owned = vec![vec![GUARD; len]; m];
                        let mut outs: Vec<&mut [u8]> =
                            outs_owned.iter_mut().map(Vec::as_mut_slice).collect();
                        let rc = d.mul_acc_or_verify(&inputs, &coeffs, row0_xor, &mut outs, None);
                        assert_eq!(rc, 0);
                        assert_eq!(
                            outs_owned, expected,
                            "{name} mul_acc mismatch m={m} xor={row0_xor} len={len}"
                        );

                        let diff = d.mul_acc_or_verify(
                            &inputs,
                            &coeffs,
                            row0_xor,
                            &mut [],
                            Some(&exp_slices),
                        );
                        assert_eq!(
                            diff, 0,
                            "{name} verify false mismatch m={m} xor={row0_xor} len={len}"
                        );

                        // Flip the last byte of the last row to catch tail bugs.
                        let mut bad = expected.clone();
                        bad[m - 1][len - 1] ^= 0x01;
                        let bad_slices: Vec<&[u8]> = bad.iter().map(Vec::as_slice).collect();
                        let diff_bad = d.mul_acc_or_verify(
                            &inputs,
                            &coeffs,
                            row0_xor,
                            &mut [],
                            Some(&bad_slices),
                        );
                        assert_ne!(
                            diff_bad, 0,
                            "{name} verify missed flip m={m} xor={row0_xor} len={len}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fused_rmw_delta_matches_scalar_and_preserves_old() {
        let mut rng = StdRng::seed_from_u64(0xD317_A001);
        let backends = dispatches();
        let coeff_sets: &[&[u8]] = &[
            &[1],
            &[0x02],
            &[0x80],
            &[1, 0x02],
            &[0x02, 1],
            &[0x1d, 0xfe],
            &[1, 0x02, 0x04],
            &[0x11, 1, 0x77],
            &[0x03, 0x55, 0xff],
        ];

        for &len in LENGTHS {
            let mut old = vec![0u8; len];
            let mut new = vec![0u8; len];
            let mut init = vec![vec![0u8; len]; 3];
            rng.fill_bytes(&mut old);
            rng.fill_bytes(&mut new);
            for b in &mut init {
                rng.fill_bytes(b);
            }
            let old_copy = old.clone();

            for &coeffs in coeff_sets {
                let m = coeffs.len();
                let mut expected: Vec<Vec<u8>> = init[..m].to_vec();
                for r in 0..m {
                    for i in 0..len {
                        expected[r][i] ^= shift_add_gf_mul(coeffs[r], old[i] ^ new[i]);
                    }
                }
                for &(name, d) in &backends {
                    let mut got: Vec<Vec<u8>> = init[..m].to_vec();
                    let mut targets: Vec<&mut [u8]> =
                        got.iter_mut().map(Vec::as_mut_slice).collect();
                    d.rmw_delta(&old, &new, coeffs, &mut targets);
                    assert_eq!(old, old_copy, "{name} mutated old");
                    assert_eq!(got, expected, "{name} rmw_delta c={coeffs:?} len={len}");
                }
            }
        }
    }

    #[test]
    fn verify_does_not_cancel_matching_diffs_across_lanes() {
        let a = vec![0u8; 129];
        let mut b = vec![0u8; 129];
        b[17] = 0x01;
        b[17 + 32] = 0x01;
        b[17 + 64] = 0x01;
        b[17 + 96] = 0x01;
        for (_, d) in dispatches() {
            let diff = d.mul_acc_or_verify(&[&a], &[&[1]], true, &mut [], Some(&[&b]));
            assert_eq!(diff, 0x01);
        }
    }

    #[test]
    fn wide_input_path_matches_scalar_above_fast_limit() {
        let mut rng = StdRng::seed_from_u64(0xB16_10AD);
        let num_inputs = FAST_INPUTS + 5;
        let len = FUSE_CHUNK_BYTES + 17;
        let inputs_owned: Vec<Vec<u8>> = (0..num_inputs)
            .map(|_| {
                let mut v = vec![0u8; len];
                rng.fill_bytes(&mut v);
                v
            })
            .collect();
        let inputs: Vec<&[u8]> = inputs_owned.iter().map(Vec::as_slice).collect();
        let c0: Vec<u8> = vec![1; num_inputs];
        let c1: Vec<u8> = (0..num_inputs).map(|i| (i * 11 + 2) as u8).collect();
        let coeffs: [&[u8]; 2] = [&c0, &c1];
        let mut expected = vec![vec![0u8; len]; 2];
        for i in 0..len {
            for j in 0..num_inputs {
                expected[0][i] ^= inputs[j][i];
                expected[1][i] ^= shift_add_gf_mul(c1[j], inputs[j][i]);
            }
        }
        let exp_slices: Vec<&[u8]> = expected.iter().map(Vec::as_slice).collect();
        for &(name, d) in &dispatches() {
            let mut got = vec![vec![GUARD; len]; 2];
            let mut outs: Vec<&mut [u8]> = got.iter_mut().map(Vec::as_mut_slice).collect();
            d.mul_acc_or_verify(&inputs, &coeffs, true, &mut outs, None);
            assert_eq!(got, expected, "{name} wide mul_acc mismatch");
            assert_eq!(
                d.mul_acc_or_verify(&inputs, &coeffs, true, &mut [], Some(&exp_slices)),
                0,
                "{name} wide verify mismatch"
            );
        }
    }
}
