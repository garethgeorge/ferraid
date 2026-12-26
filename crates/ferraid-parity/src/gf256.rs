//! `GF(2^8)` field arithmetic (`0x11d`, generator `g = 0x02`), split-nibble
//! multiplication lookup tables, and bounded `<= 3 x 3` matrix inversion.

use crate::{DataSlot, MAX_PARITY, ParityError, ParityKind};

/// Multiply by `x` (`0x02`) in `GF(2^8)` modulo `0x11d`.
const fn gf_xtime(x: u8) -> u8 {
    let shifted = x << 1;
    if (x & 0x80) != 0 {
        shifted ^ 0x1d
    } else {
        shifted
    }
}

/// Doubled antilog table (`g^i` for `i in 0..512`, `g = 2` in `GF(2^8)/0x11d`).
/// Doubled to length 512 so `GF_EXP[GF_LOG[a] + GF_LOG[b]]` requires no modulo.
pub(crate) const GF_EXP: [u8; 512] = {
    let mut table = [0u8; 512];
    let mut cur = 1u8;
    let mut i = 0usize;
    while i < 512 {
        table[i] = cur;
        cur = gf_xtime(cur);
        i += 1;
    }
    table
};

const _: () = assert!(GF_EXP[255] == 1);

/// Discrete logarithm table (`GF_LOG[g^i] = i` for `i in 0..255`).
/// Entry `0` is never read without a zero check.
pub(crate) const GF_LOG: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 255 {
        table[GF_EXP[i] as usize] = i as u8;
        i += 1;
    }
    table
};

/// Multiply `a` and `b` in `GF(2^8)` (`poly = 0x11d`).
pub(crate) const fn gf_mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        0
    } else {
        GF_EXP[GF_LOG[a as usize] as usize + GF_LOG[b as usize] as usize]
    }
}

/// Multiplicative inverse of non-zero `a` in `GF(2^8)` (`poly = 0x11d`).
///
/// # Panics
///
/// Panics if `a == 0`.
pub(crate) const fn gf_inv(a: u8) -> u8 {
    assert!(a != 0, "gf_inv(0) is undefined");
    GF_EXP[255 - GF_LOG[a as usize] as usize]
}

/// Encoding coefficient for `(kind, slot)`:
///
/// - [`ParityKind::P`] => `1`
/// - [`ParityKind::Q`] => `2^{slot}`
/// - [`ParityKind::R`] => `4^{slot}`
pub(crate) const fn gf_coeff(kind: ParityKind, slot: DataSlot) -> u8 {
    let s = slot.get() as usize;
    match kind {
        ParityKind::P => 1,
        ParityKind::Q => GF_EXP[s],
        ParityKind::R => GF_EXP[(2 * s) % 255],
    }
}

/// Low-nibble multiplication LUT: `MUL_LO[c][x] = gf_mul(c, x)` for `x in 0..16`.
pub(crate) const MUL_LO: [[u8; 16]; 256] = {
    let mut tables = [[0u8; 16]; 256];
    let mut c = 0usize;
    while c < 256 {
        let mut x = 0usize;
        while x < 16 {
            tables[c][x] = gf_mul(c as u8, x as u8);
            x += 1;
        }
        c += 1;
    }
    tables
};

/// High-nibble multiplication LUT: `MUL_HI[c][x] = gf_mul(c, x << 4)` for `x in 0..16`.
pub(crate) const MUL_HI: [[u8; 16]; 256] = {
    let mut tables = [[0u8; 16]; 256];
    let mut c = 0usize;
    while c < 256 {
        let mut x = 0usize;
        while x < 16 {
            tables[c][x] = gf_mul(c as u8, (x as u8) << 4);
            x += 1;
        }
        c += 1;
    }
    tables
};

/// Invert an in-place `dim x dim` (`dim <= 3`) matrix over `GF(2^8)` via
/// Gauss-Jordan elimination.
pub(crate) fn invert_gf_matrix(
    mat: &mut [[u8; MAX_PARITY]; MAX_PARITY],
    dim: usize,
) -> Result<[[u8; MAX_PARITY]; MAX_PARITY], ParityError> {
    debug_assert!(
        dim <= MAX_PARITY,
        "matrix dimension {dim} exceeds MAX_PARITY ({MAX_PARITY})"
    );
    let mut inv = [[0u8; MAX_PARITY]; MAX_PARITY];
    for (i, row) in inv.iter_mut().enumerate().take(dim) {
        row[i] = 1;
    }

    for col in 0..dim {
        let piv = (col..dim)
            .find(|&r| mat[r][col] != 0)
            .ok_or(ParityError::Internal("singular GF(2^8) erasure matrix"))?;
        if piv != col {
            mat.swap(col, piv);
            inv.swap(col, piv);
        }

        let inv_diag = gf_inv(mat[col][col]);
        for v in &mut mat[col][col..dim] {
            *v = gf_mul(*v, inv_diag);
        }
        for v in &mut inv[col][..dim] {
            *v = gf_mul(*v, inv_diag);
        }

        for r in 0..dim {
            if r == col {
                continue;
            }
            let factor = mat[r][col];
            if factor == 0 {
                continue;
            }
            mat[r][col] = 0;
            for k in (col + 1)..dim {
                mat[r][k] ^= gf_mul(factor, mat[col][k]);
            }
            for k in 0..dim {
                inv[r][k] ^= gf_mul(factor, inv[col][k]);
            }
        }
    }

    Ok(inv)
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn gf256_field_axioms_and_tables() {
        assert_eq!(GF_EXP[255], 1);
        let mut seen = [false; 256];
        for &v in &GF_EXP[..255] {
            assert_ne!(v, 0);
            assert!(!seen[v as usize], "duplicate GF_EXP value {v}");
            seen[v as usize] = true;
        }
        for a in 1u8..=255 {
            assert_eq!(gf_mul(a, gf_inv(a)), 1);
            assert_eq!(gf_mul(gf_inv(a), a), 1);
            assert_eq!(gf_mul(a, 0), 0);
            assert_eq!(gf_mul(0, a), 0);
            assert_eq!(gf_mul(a, 1), a);
        }
        for c in 0u8..=255 {
            for b in 0u8..=255 {
                let expected = shift_add_gf_mul(c, b);
                assert_eq!(gf_mul(c, b), expected);
                let lut =
                    MUL_LO[c as usize][(b & 0x0f) as usize] ^ MUL_HI[c as usize][(b >> 4) as usize];
                assert_eq!(lut, expected);
            }
        }
    }

    #[test]
    fn gf_coeffs_match_reference_powers() {
        let ds = |s| DataSlot::new(s).unwrap();
        assert_eq!(gf_coeff(ParityKind::P, ds(0)), 1);
        assert_eq!(gf_coeff(ParityKind::Q, ds(0)), 1);
        assert_eq!(gf_coeff(ParityKind::Q, ds(1)), 2);
        assert_eq!(gf_coeff(ParityKind::R, ds(0)), 1);
        assert_eq!(gf_coeff(ParityKind::R, ds(1)), 4);
        assert_eq!(gf_coeff(ParityKind::R, ds(2)), 16);
        assert_eq!(gf_coeff(ParityKind::R, ds(4)), 0x1d); // 4^4 = 2^8 = 0x1d
        assert_eq!(gf_coeff(ParityKind::R, ds(7)), 0x13); // 4^7 = 2^14 = 0x13

        for s in 0u8..=254 {
            let slot = ds(s);
            let q = gf_coeff(ParityKind::Q, slot);
            let r = gf_coeff(ParityKind::R, slot);
            assert_eq!(gf_coeff(ParityKind::P, slot), 1);
            assert_eq!(r, gf_mul(q, q), "R must equal Q^2 at slot {s}");
        }
    }

    #[test]
    #[should_panic(expected = "gf_inv(0) is undefined")]
    fn gf_inv_zero_panics() {
        let _ = gf_inv(0);
    }

    #[test]
    fn invert_gf_matrix_roundtrip_and_singular() {
        let mut singular = [[1, 1, 0], [2, 2, 0], [0, 0, 0]];
        assert_eq!(
            invert_gf_matrix(&mut singular, 2).unwrap_err(),
            ParityError::Internal("singular GF(2^8) erasure matrix")
        );

        let orig = [[1, 1, 1], [1, 2, 4], [1, 4, 16]];
        let mut mat = orig;
        let inv = invert_gf_matrix(&mut mat, 3).unwrap();
        for (r, orig_row) in orig.iter().enumerate() {
            for c in 0..3 {
                let sum = orig_row
                    .iter()
                    .zip(&inv)
                    .fold(0u8, |acc, (&a, inv_row)| acc ^ gf_mul(a, inv_row[c]));
                assert_eq!(sum, u8::from(r == c));
            }
        }

        // Exercises row pivoting (`piv != col`) and `factor == 0` elimination skip.
        let perm = [[0, 1, 0], [0, 0, 2], [4, 0, 0]];
        let mut mat = perm;
        let inv = invert_gf_matrix(&mut mat, 3).unwrap();
        for (r, orig_row) in perm.iter().enumerate() {
            for c in 0..3 {
                let sum = orig_row
                    .iter()
                    .zip(&inv)
                    .fold(0u8, |acc, (&a, inv_row)| acc ^ gf_mul(a, inv_row[c]));
                assert_eq!(sum, u8::from(r == c));
            }
        }
    }
}
