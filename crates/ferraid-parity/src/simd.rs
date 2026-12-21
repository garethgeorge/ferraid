//! Byte-vector XOR, `GF(2^8)` multiply, and non-short-circuiting comparison
//! kernels backed by `fearless_simd` with split-nibble lookup tables and zero
//! `unsafe`.

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16};

use crate::gf256::{MUL_HI, MUL_LO};

/// Runtime SIMD backend selector wrapping `fearless_simd::Level`.
#[derive(Clone, Copy)]
pub(crate) struct Dispatch(Level);

impl Dispatch {
    #[inline]
    pub(crate) fn new() -> Self {
        Self(Level::new())
    }

    /// Execute `runner` once with the dispatched backend, hoisting runtime CPU
    /// feature detection out of inner per-shard loops.
    #[inline]
    pub(crate) fn run<R: DispatchRunner>(self, runner: R) -> R::Output {
        dispatch!(self.0, simd => runner.run(SimdOps(simd)))
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn xor_into(self, dst: &mut [u8], src: &[u8]) {
        struct Runner<'a> {
            dst: &'a mut [u8],
            src: &'a [u8],
        }
        impl DispatchRunner for Runner<'_> {
            type Output = ();
            #[inline(always)]
            fn run<O: KernelOps>(self, ops: O) {
                ops.xor_into(self.dst, self.src);
            }
        }
        self.run(Runner { dst, src });
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn gf_mul_into(self, coeff: u8, dst: &mut [u8], src: &[u8]) {
        struct Runner<'a> {
            coeff: u8,
            dst: &'a mut [u8],
            src: &'a [u8],
        }
        impl DispatchRunner for Runner<'_> {
            type Output = ();
            #[inline(always)]
            fn run<O: KernelOps>(self, ops: O) {
                ops.gf_mul_into(self.coeff, self.dst, self.src);
            }
        }
        self.run(Runner { coeff, dst, src });
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn gf_mul_xor_into(self, coeff: u8, dst: &mut [u8], src: &[u8]) {
        struct Runner<'a> {
            coeff: u8,
            dst: &'a mut [u8],
            src: &'a [u8],
        }
        impl DispatchRunner for Runner<'_> {
            type Output = ();
            #[inline(always)]
            fn run<O: KernelOps>(self, ops: O) {
                ops.gf_mul_xor_into(self.coeff, self.dst, self.src);
            }
        }
        self.run(Runner { coeff, dst, src });
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn xor_or_reduce(self, a: &[u8], b: &[u8]) -> u8 {
        struct Runner<'a> {
            a: &'a [u8],
            b: &'a [u8],
        }
        impl DispatchRunner for Runner<'_> {
            type Output = u8;
            #[inline(always)]
            fn run<O: KernelOps>(self, ops: O) -> u8 {
                ops.xor_or_reduce(self.a, self.b)
            }
        }
        self.run(Runner { a, b })
    }
}

/// Callback executed inside a single monomorphized [`Dispatch::run`] call.
pub(crate) trait DispatchRunner {
    type Output;
    fn run<O: KernelOps>(self, ops: O) -> Self::Output;
}

/// Monomorphized primitive kernel operations supplied to a [`DispatchRunner`].
pub(crate) trait KernelOps: Copy {
    fn xor_into(self, dst: &mut [u8], src: &[u8]);
    fn gf_mul_into(self, coeff: u8, dst: &mut [u8], src: &[u8]);
    fn gf_mul_xor_into(self, coeff: u8, dst: &mut [u8], src: &[u8]);
    fn xor_or_reduce(self, a: &[u8], b: &[u8]) -> u8;
}

// ---- portable SIMD kernels -------------------------------------------------

#[derive(Clone, Copy)]
struct SimdOps<S: Simd>(S);

impl<S: Simd> KernelOps for SimdOps<S> {
    #[inline(always)]
    fn xor_into(self, dst: &mut [u8], src: &[u8]) {
        assert_eq!(dst.len(), src.len(), "xor_into length mismatch");
        xor_into_kernel(self.0, dst, src);
    }

    #[inline(always)]
    fn gf_mul_into(self, coeff: u8, dst: &mut [u8], src: &[u8]) {
        assert_eq!(dst.len(), src.len(), "gf_mul_into length mismatch");
        if coeff == 0 {
            dst.fill(0);
            return;
        }
        if coeff == 1 {
            dst.copy_from_slice(src);
            return;
        }
        gf_mul_kernel::<_, false>(self.0, coeff, dst, src);
    }

    #[inline(always)]
    fn gf_mul_xor_into(self, coeff: u8, dst: &mut [u8], src: &[u8]) {
        assert_eq!(dst.len(), src.len(), "gf_mul_xor_into length mismatch");
        if coeff == 0 {
            return;
        }
        if coeff == 1 {
            xor_into_kernel(self.0, dst, src);
            return;
        }
        gf_mul_kernel::<_, true>(self.0, coeff, dst, src);
    }

    #[inline(always)]
    fn xor_or_reduce(self, a: &[u8], b: &[u8]) -> u8 {
        assert_eq!(a.len(), b.len(), "xor_or_reduce length mismatch");
        xor_or_reduce_kernel(self.0, a, b)
    }
}

#[inline(always)]
fn xor_into_kernel<S: Simd>(simd: S, dst: &mut [u8], src: &[u8]) {
    let mut d_chunks = dst.chunks_exact_mut(S::u8s::LEN);
    let mut s_chunks = src.chunks_exact(S::u8s::LEN);
    for (d, s) in (&mut d_chunks).zip(&mut s_chunks) {
        let x = S::u8s::from_slice(simd, d) ^ S::u8s::from_slice(simd, s);
        x.store_slice(d);
    }
    for (d, &s) in d_chunks
        .into_remainder()
        .iter_mut()
        .zip(s_chunks.remainder())
    {
        *d ^= s;
    }
}

#[inline(always)]
fn gf_mul_kernel<S: Simd, const XOR_INTO: bool>(simd: S, coeff: u8, dst: &mut [u8], src: &[u8]) {
    let lo_table = &MUL_LO[coeff as usize];
    let hi_table = &MUL_HI[coeff as usize];
    let lo_tbl = S::u8s::block_splat(u8x16::from_slice(simd, lo_table));
    let hi_tbl = S::u8s::block_splat(u8x16::from_slice(simd, hi_table));
    let mask = S::u8s::splat(simd, 0x0f);

    let mut d_chunks = dst.chunks_exact_mut(S::u8s::LEN);
    let mut s_chunks = src.chunks_exact(S::u8s::LEN);
    for (d, s) in (&mut d_chunks).zip(&mut s_chunks) {
        let v = S::u8s::from_slice(simd, s);
        // `fearless_simd`'s `shr` on `u8x*` already zero-fills the upper nibble.
        let prod = lo_tbl.swizzle_dyn_within_blocks(v & mask)
            ^ hi_tbl.swizzle_dyn_within_blocks(v >> 4_u32);
        let out = if XOR_INTO {
            S::u8s::from_slice(simd, d) ^ prod
        } else {
            prod
        };
        out.store_slice(d);
    }
    for (d, &s) in d_chunks
        .into_remainder()
        .iter_mut()
        .zip(s_chunks.remainder())
    {
        let prod = lo_table[(s & 0x0f) as usize] ^ hi_table[(s >> 4) as usize];
        if XOR_INTO {
            *d ^= prod;
        } else {
            *d = prod;
        }
    }
}

#[inline(always)]
fn xor_or_reduce_kernel<S: Simd>(simd: S, a: &[u8], b: &[u8]) -> u8 {
    let mut acc = S::u8s::splat(simd, 0);
    let mut a_chunks = a.chunks_exact(S::u8s::LEN);
    let mut b_chunks = b.chunks_exact(S::u8s::LEN);
    for (xa, xb) in (&mut a_chunks).zip(&mut b_chunks) {
        acc |= S::u8s::from_slice(simd, xa) ^ S::u8s::from_slice(simd, xb);
    }
    let mut tail = 0u8;
    for (&xa, &xb) in a_chunks.remainder().iter().zip(b_chunks.remainder()) {
        tail |= xa ^ xb;
    }
    acc.as_slice().iter().fold(tail, |r, &byte| r | byte)
}

/// XOR `src` into `dst` in place: `dst[k] ^= src[k]`.
///
/// # Panics
///
/// Panics if `dst` and `src` differ in length.
pub fn xor_into(dst: &mut [u8], src: &[u8]) {
    struct Runner<'a> {
        dst: &'a mut [u8],
        src: &'a [u8],
    }
    impl DispatchRunner for Runner<'_> {
        type Output = ();
        #[inline(always)]
        fn run<O: KernelOps>(self, ops: O) {
            ops.xor_into(self.dst, self.src);
        }
    }
    Dispatch::new().run(Runner { dst, src });
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{RngCore, SeedableRng};

    const LENGTHS: &[usize] = &[
        0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 129, 255, 512, 4095,
        4096, 65536,
    ];
    const OFFSETS: &[usize] = &[0, 1, 3, 7, 15, 17];
    const MAX_OFF: usize = 17;
    const GUARD: u8 = 0xE7;

    /// Naive shift-and-add `GF(2^8)` multiplication modulo `0x11d` (reference oracle).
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
        let mut out = vec![
            ("default", Dispatch(detected)),
            ("baseline", Dispatch(Level::baseline())),
        ];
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
        out
    }

    #[test]
    fn dispatch_levels_cover_supported_hierarchy() {
        let detected = Level::new();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let names: Vec<&'static str> = dispatches().into_iter().map(|(n, _)| n).collect();
            if detected.as_avx512().is_some() {
                assert!(names.contains(&"avx512"));
                assert!(names.contains(&"avx2"));
                assert!(names.contains(&"sse4.2"));
                assert!(names.contains(&"sse2"));
            } else if detected.as_avx2().is_some() {
                assert!(!names.contains(&"avx512"));
                assert!(names.contains(&"avx2"));
                assert!(names.contains(&"sse4.2"));
                assert!(names.contains(&"sse2"));
            } else if detected.as_sse4_2().is_some() {
                assert!(!names.contains(&"avx512"));
                assert!(!names.contains(&"avx2"));
                assert!(names.contains(&"sse4.2"));
                assert!(names.contains(&"sse2"));
            } else if detected.as_sse2().is_some() {
                assert!(!names.contains(&"avx512"));
                assert!(!names.contains(&"avx2"));
                assert!(!names.contains(&"sse4.2"));
                assert!(names.contains(&"sse2"));
            }
        }
        // Ensure default dispatch matches baseline on every supported architecture.
        let mut a = vec![0x3Cu8; 131];
        let b: Vec<u8> = (0u8..131).map(|i| i.wrapping_mul(17) ^ 0xA5).collect();
        let mut base = a.clone();
        Dispatch(detected).xor_into(&mut a, &b);
        Dispatch(Level::baseline()).xor_into(&mut base, &b);
        assert_eq!(a, base);
    }

    fn assert_guards(buf: &[u8], off: usize, len: usize, label: &str) {
        assert!(
            buf[..off].iter().all(|&b| b == GUARD),
            "{label}: leading guard corrupted at off={off} len={len}"
        );
        assert!(
            buf[off + len..].iter().all(|&b| b == GUARD),
            "{label}: trailing guard corrupted at off={off} len={len}"
        );
    }

    #[test]
    fn kernels_match_true_scalar_all_coeffs_and_lengths() {
        let mut rng = StdRng::seed_from_u64(0x510D_CAFE);
        let backends = dispatches();

        for &len in LENGTHS {
            let mut src = vec![0u8; len];
            let mut init = vec![0u8; len];
            rng.fill_bytes(&mut src);
            rng.fill_bytes(&mut init);

            let expected_xor: Vec<u8> = init.iter().zip(&src).map(|(d, s)| d ^ s).collect();
            let expected_reduce: u8 = init.iter().zip(&src).fold(0u8, |acc, (a, b)| acc | (a ^ b));

            // Check public xor_into.
            let mut dst_pub = init.clone();
            xor_into(&mut dst_pub, &src);
            assert_eq!(dst_pub, expected_xor, "pub xor_into len={len}");

            for &(name, d) in &backends {
                let mut dst = init.clone();
                d.xor_into(&mut dst, &src);
                assert_eq!(dst, expected_xor, "{name} xor_into len={len}");

                let red = d.xor_or_reduce(&init, &src);
                assert_eq!(red, expected_reduce, "{name} xor_or_reduce len={len}");
                assert_eq!(
                    d.xor_or_reduce(&src, &src),
                    0,
                    "{name} xor_or_reduce eq len={len}"
                );
            }

            // Test all 256 coefficients on representative lengths covering every
            // SIMD lane width & tail, and a rich subset on 65536 to stay fast.
            let all_coeffs: Vec<u8> = (0..=255).collect();
            let subset = [0u8, 1, 2, 4, 0x1d, 0x55, 0x7f, 0x80, 0xaa, 0xfe, 0xff];
            let coeff_iter: &[u8] = if len <= 129 || len == 512 {
                &all_coeffs
            } else {
                &subset
            };

            for &coeff in coeff_iter {
                let expected_mul: Vec<u8> =
                    src.iter().map(|&x| shift_add_gf_mul(coeff, x)).collect();
                let expected_mul_xor: Vec<u8> =
                    init.iter().zip(&expected_mul).map(|(a, m)| a ^ m).collect();

                for &(name, d) in &backends {
                    let mut dst = vec![0xCCu8; len];
                    d.gf_mul_into(coeff, &mut dst, &src);
                    assert_eq!(dst, expected_mul, "{name} mul c={coeff:#x} len={len}");

                    let mut dst2 = init.clone();
                    d.gf_mul_xor_into(coeff, &mut dst2, &src);
                    assert_eq!(dst2, expected_mul_xor, "{name} mx c={coeff:#x} len={len}");
                }
            }
        }
    }

    #[test]
    fn kernels_unaligned_subslices_preserve_guards() {
        let mut rng = StdRng::seed_from_u64(0xA11_64E);
        let backends = dispatches();
        let test_lens = [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129];
        let test_coeffs = [0u8, 1, 2, 4, 0x1d, 0x80, 0xff];

        for &len in &test_lens {
            let mut src_raw = vec![0u8; len];
            let mut init_raw = vec![0u8; len];
            rng.fill_bytes(&mut src_raw);
            rng.fill_bytes(&mut init_raw);

            for &d_off in OFFSETS {
                for &s_off in OFFSETS {
                    let mut src_buf = vec![GUARD; len + MAX_OFF + 8];
                    src_buf[s_off..s_off + len].copy_from_slice(&src_raw);

                    let expected_xor: Vec<u8> =
                        init_raw.iter().zip(&src_raw).map(|(d, s)| d ^ s).collect();
                    let expected_reduce: u8 = init_raw
                        .iter()
                        .zip(&src_raw)
                        .fold(0u8, |acc, (a, b)| acc | (a ^ b));

                    for &(name, d) in &backends {
                        let mut dst_buf = vec![GUARD; len + MAX_OFF + 8];
                        dst_buf[d_off..d_off + len].copy_from_slice(&init_raw);
                        d.xor_into(
                            &mut dst_buf[d_off..d_off + len],
                            &src_buf[s_off..s_off + len],
                        );
                        assert_eq!(&dst_buf[d_off..d_off + len], expected_xor.as_slice());
                        assert_guards(&dst_buf, d_off, len, name);

                        let red = d.xor_or_reduce(&dst_buf[d_off..d_off + len], &init_raw);
                        let expected_red_after: u8 = expected_xor
                            .iter()
                            .zip(&init_raw)
                            .fold(0u8, |acc, (a, b)| acc | (a ^ b));
                        assert_eq!(red, expected_red_after);

                        let mut init_buf = vec![GUARD; len + MAX_OFF + 8];
                        init_buf[d_off..d_off + len].copy_from_slice(&init_raw);
                        assert_eq!(
                            d.xor_or_reduce(
                                &init_buf[d_off..d_off + len],
                                &src_buf[s_off..s_off + len]
                            ),
                            expected_reduce
                        );
                        assert_guards(&init_buf, d_off, len, name);

                        for &coeff in &test_coeffs {
                            let expected_mul: Vec<u8> = src_raw
                                .iter()
                                .map(|&x| shift_add_gf_mul(coeff, x))
                                .collect();
                            let expected_mx: Vec<u8> = init_raw
                                .iter()
                                .zip(&expected_mul)
                                .map(|(a, m)| a ^ m)
                                .collect();

                            let mut m_buf = vec![GUARD; len + MAX_OFF + 8];
                            m_buf[d_off..d_off + len].fill(0xCC);
                            d.gf_mul_into(
                                coeff,
                                &mut m_buf[d_off..d_off + len],
                                &src_buf[s_off..s_off + len],
                            );
                            assert_eq!(&m_buf[d_off..d_off + len], expected_mul.as_slice());
                            assert_guards(&m_buf, d_off, len, name);

                            let mut mx_buf = vec![GUARD; len + MAX_OFF + 8];
                            mx_buf[d_off..d_off + len].copy_from_slice(&init_raw);
                            d.gf_mul_xor_into(
                                coeff,
                                &mut mx_buf[d_off..d_off + len],
                                &src_buf[s_off..s_off + len],
                            );
                            assert_eq!(&mx_buf[d_off..d_off + len], expected_mx.as_slice());
                            assert_guards(&mx_buf, d_off, len, name);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn xor_or_reduce_does_not_cancel_matching_diffs() {
        let a = vec![0u8; 128];
        let mut b = vec![0u8; 128];
        b[17] = 0x01;
        b[17 + 32] = 0x01;
        b[17 + 64] = 0x01;
        b[17 + 96] = 0x01;
        for (_, d) in dispatches() {
            assert_ne!(d.xor_or_reduce(&a, &b), 0);
            assert_eq!(d.xor_or_reduce(&a, &b), 0x01);
        }
    }

    #[test]
    #[should_panic(expected = "xor_into length mismatch")]
    fn xor_into_len_mismatch_panics() {
        let mut a = [0u8; 4];
        let b = [0u8; 5];
        xor_into(&mut a, &b);
    }

    #[test]
    #[should_panic(expected = "gf_mul_into length mismatch")]
    fn gf_mul_into_len_mismatch_panics() {
        let mut a = [0u8; 4];
        let b = [0u8; 5];
        Dispatch::new().gf_mul_into(0, &mut a, &b);
    }

    #[test]
    #[should_panic(expected = "gf_mul_xor_into length mismatch")]
    fn gf_mul_xor_into_len_mismatch_panics() {
        let mut a = [0u8; 4];
        let b = [0u8; 5];
        Dispatch::new().gf_mul_xor_into(0, &mut a, &b);
    }

    #[test]
    #[should_panic(expected = "xor_or_reduce length mismatch")]
    fn xor_or_reduce_len_mismatch_panics() {
        let a = [0u8; 4];
        let b = [0u8; 5];
        let _ = Dispatch::new().xor_or_reduce(&a, &b);
    }
}
