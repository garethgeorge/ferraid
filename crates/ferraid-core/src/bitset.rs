//! A dense bitset with an explicit, stable byte layout.
//!
//! One struct backs every dirty-region bitmap in the core: the intent log's
//! in-RAM dirty state (`intent.rs`) and the recovery work-list union
//! (`array.rs::dirty_region_union`). Having a single representation means
//! union, range-set, set-all, popcount, and set-bit iteration are written and
//! tested once.
//!
//! ## Byte layout (stable — this IS the on-disk format)
//!
//! Bit `r` occupies bit `r % 8` of byte `r / 8` (LSB-first within a byte).
//! The intent log serializes [`Bitset::as_bytes`] (and page-sized sub-slices
//! via [`Bitset::byte_slice`]) directly into `IntentBitmap` pages, and
//! reconstructs a `Bitset` from those bytes on open via [`Bitset::from_bytes`].
//! Do NOT change this mapping without a format migration — existing on-disk
//! `IntentBitmap` pages depend on this exact bit layout.
//!
//! ## Invariants
//!
//! - Bits at indices `>= len` (the unused tail of the last byte) are always
//!   zero. Every mutator restores this, so [`Bitset::count_ones`] and
//!   [`Bitset::union_with`] never observe phantom bits.
//! - `ones` is a running popcount of the whole buffer, kept exact by every
//!   mutator, so [`Bitset::count_ones`] is O(1).

use std::ops::Range;

/// Number of bytes needed to hold `len` bits.
const fn bytes_for(len: u64) -> usize {
    len.div_ceil(8) as usize
}

/// `(byte, bit-mask)` of bit `r` in the LSB-first layout.
const fn bit_index(r: u64) -> (usize, u8) {
    ((r / 8) as usize, 1u8 << (r % 8))
}

/// A dense bit array of a fixed length, LSB-first, with an O(1) popcount.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bitset {
    bits: Vec<u8>,
    /// Number of valid bits; bits `>= len` are held at zero.
    len: u64,
    /// Running popcount of `bits`.
    ones: u64,
}

impl Bitset {
    /// A bitset of `len` bits, all clear.
    pub fn new(len: u64) -> Self {
        Self {
            bits: vec![0u8; bytes_for(len)],
            len,
            ones: 0,
        }
    }

    /// A bitset of `len` bits, all set (tail bits past `len` stay zero).
    #[cfg(test)]
    pub fn all_set(len: u64) -> Self {
        let mut s = Self {
            bits: vec![0xFFu8; bytes_for(len)],
            len,
            ones: len,
        };
        s.mask_tail();
        s
    }

    /// Wrap raw bytes as a `len`-bit set. Extra bytes are ignored; missing
    /// bytes read as zero. Tail bits past `len` are masked off. Used to
    /// reconstruct RAM state from an on-disk image.
    pub fn from_bytes(len: u64, bytes: &[u8]) -> Self {
        let n = bytes_for(len);
        let mut bits = vec![0u8; n];
        let take = bytes.len().min(n);
        bits[..take].copy_from_slice(&bytes[..take]);
        let mut s = Self { bits, len, ones: 0 };
        s.mask_tail();
        s.ones = s.bits.iter().map(|b| b.count_ones() as u64).sum();
        s
    }

    /// Force the unused high bits of the final byte to zero.
    fn mask_tail(&mut self) {
        let rem = (self.len % 8) as u32;
        if rem != 0 {
            let last = self.bits.len() - 1;
            self.bits[last] &= (1u8 << rem) - 1;
        }
    }

    /// The number of valid bits.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// True when no bits are set.
    pub fn is_empty(&self) -> bool {
        self.ones == 0
    }

    /// The number of set bits (O(1)).
    pub fn count_ones(&self) -> u64 {
        self.ones
    }

    /// Raw backing bytes (`ceil(len/8)` of them), LSB-first. This is the
    /// on-disk representation.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bits
    }

    /// A sub-slice of the backing bytes, `start..end` (byte indices). Used to
    /// serialize one bitmap page's worth of bits.
    pub fn byte_slice(&self, start: usize, end: usize) -> &[u8] {
        &self.bits[start..end]
    }

    /// Whether bit `r` is set. Out-of-range reads as clear.
    pub fn get(&self, r: u64) -> bool {
        if r >= self.len {
            return false;
        }
        let (byte, mask) = bit_index(r);
        self.bits[byte] & mask != 0
    }

    /// Set bit `r`. Returns true if it flipped 0 -> 1. Panics if out of range.
    pub fn set(&mut self, r: u64) -> bool {
        assert!(r < self.len, "bit {r} out of range (len {})", self.len);
        let (byte, mask) = bit_index(r);
        if self.bits[byte] & mask == 0 {
            self.bits[byte] |= mask;
            self.ones += 1;
            true
        } else {
            false
        }
    }

    /// Clear bit `r`. Returns true if it flipped 1 -> 0. Panics if out of range.
    pub fn clear(&mut self, r: u64) -> bool {
        assert!(r < self.len, "bit {r} out of range (len {})", self.len);
        let (byte, mask) = bit_index(r);
        if self.bits[byte] & mask != 0 {
            self.bits[byte] &= !mask;
            self.ones -= 1;
            true
        } else {
            false
        }
    }

    /// Set every bit in `range` (clamped to `len`).
    pub fn set_range(&mut self, range: Range<u64>) {
        self.apply_range(range, true);
    }

    /// Clear every bit in `range` (clamped to `len`).
    #[cfg(test)]
    pub fn clear_range(&mut self, range: Range<u64>) {
        self.apply_range(range, false);
    }

    /// Set every bit.
    #[cfg(test)]
    pub fn set_all(&mut self) {
        self.bits.fill(0xFF);
        self.mask_tail();
        self.ones = self.len;
    }

    /// Clear every bit.
    #[cfg(test)]
    pub fn clear_all(&mut self) {
        self.bits.fill(0);
        self.ones = 0;
    }

    /// Set/clear `range`, updating the running popcount by the exact delta.
    fn apply_range(&mut self, range: Range<u64>, set: bool) {
        let start = range.start.min(self.len);
        let end = range.end.min(self.len);
        if start >= end {
            return;
        }
        // Byte span touched by the range.
        let b0 = (start / 8) as usize;
        let b1 = ((end - 1) / 8) as usize;
        let before: u64 = self.bits[b0..=b1]
            .iter()
            .map(|b| b.count_ones() as u64)
            .sum();
        for r in start..end {
            let (byte, mask) = bit_index(r);
            if set {
                self.bits[byte] |= mask;
            } else {
                self.bits[byte] &= !mask;
            }
        }
        let after: u64 = self.bits[b0..=b1]
            .iter()
            .map(|b| b.count_ones() as u64)
            .sum();
        self.ones = self.ones + after - before;
    }

    /// OR `other` into `self` (bitwise union). Lengths may differ; only the
    /// overlapping prefix contributes (both are LSB-first over the same index
    /// space, so byte `k` means the same regions in each).
    pub fn union_with(&mut self, other: &Bitset) {
        let n = self.bits.len().min(other.bits.len());
        let mut delta = 0i64;
        for k in 0..n {
            let old = self.bits[k];
            let new = old | other.bits[k];
            delta += (new.count_ones() as i64) - (old.count_ones() as i64);
            self.bits[k] = new;
        }
        self.ones = (self.ones as i64 + delta) as u64;
        // `other` never has tail bits set past its own len, and self.len is
        // unchanged, so no re-mask is needed.
    }

    /// Iterate the indices of set bits, ascending. Streams — never allocates a
    /// collected list, so a fully-dirty large bitset costs O(1) memory to scan.
    pub fn ones(&self) -> Ones<'_> {
        Ones {
            bits: &self.bits,
            len: self.len,
            next: 0,
        }
    }
}

/// Ascending iterator over the set-bit indices of a [`Bitset`].
pub struct Ones<'a> {
    bits: &'a [u8],
    len: u64,
    next: u64,
}

impl Iterator for Ones<'_> {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        while self.next < self.len {
            let byte = (self.next / 8) as usize;
            let b = self.bits[byte];
            if b == 0 {
                // Skip the whole empty byte.
                self.next = (byte as u64 + 1) * 8;
                continue;
            }
            // Scan remaining bits of this byte.
            let end = ((byte as u64 + 1) * 8).min(self.len);
            while self.next < end {
                let bit = (self.next % 8) as u8;
                if b & (1u8 << bit) != 0 {
                    let r = self.next;
                    self.next += 1;
                    return Some(r);
                }
                self.next += 1;
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_get_clear_and_popcount() {
        let mut s = Bitset::new(20);
        assert!(s.is_empty());
        assert!(s.set(3));
        assert!(!s.set(3)); // idempotent
        assert!(s.set(19));
        assert_eq!(s.count_ones(), 2);
        assert!(s.get(3) && s.get(19) && !s.get(4));
        assert!(s.clear(3));
        assert!(!s.clear(3));
        assert_eq!(s.count_ones(), 1);
    }

    #[test]
    fn all_set_masks_tail() {
        // 10 bits -> 2 bytes; bits 10..16 must stay zero.
        let s = Bitset::all_set(10);
        assert_eq!(s.count_ones(), 10);
        assert_eq!(s.as_bytes(), &[0xFF, 0b0000_0011]);
        assert_eq!(s.ones().count(), 10);
        assert_eq!(s.ones().max(), Some(9));
    }

    #[test]
    fn ranges_update_popcount_exactly() {
        let mut s = Bitset::new(64);
        s.set_range(5..20);
        assert_eq!(s.count_ones(), 15);
        assert_eq!(s.ones().collect::<Vec<_>>(), (5..20).collect::<Vec<_>>());
        s.clear_range(10..15);
        assert_eq!(s.count_ones(), 10);
        s.set_all();
        assert_eq!(s.count_ones(), 64);
        s.clear_all();
        assert!(s.is_empty());
    }

    #[test]
    fn range_clamps_to_len() {
        let mut s = Bitset::new(12);
        s.set_range(8..100); // clamps at 12
        assert_eq!(s.count_ones(), 4);
        assert_eq!(s.ones().collect::<Vec<_>>(), vec![8, 9, 10, 11]);
    }

    #[test]
    fn union_is_bitwise_or_with_exact_count() {
        let mut a = Bitset::new(24);
        a.set_range(0..5);
        let mut b = Bitset::new(24);
        b.set_range(3..8);
        a.union_with(&b);
        assert_eq!(a.ones().collect::<Vec<_>>(), (0..8).collect::<Vec<_>>());
        assert_eq!(a.count_ones(), 8);
    }

    #[test]
    fn union_handles_differing_lengths() {
        let mut a = Bitset::new(8);
        a.set(1);
        let mut b = Bitset::new(40);
        b.set(2);
        b.set(30); // beyond a's length; ignored by the union
        a.union_with(&b);
        assert_eq!(a.ones().collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(a.count_ones(), 2);
    }

    #[test]
    fn from_bytes_roundtrips_and_masks_tail() {
        // Byte with high bits set but len cuts them off.
        let s = Bitset::from_bytes(3, &[0b1111_1111]);
        assert_eq!(s.count_ones(), 3);
        assert_eq!(s.as_bytes(), &[0b0000_0111]);
        // Round-trip a real pattern.
        let mut orig = Bitset::new(50);
        orig.set_range(7..7);
        orig.set(0);
        orig.set(49);
        orig.set(8);
        let copy = Bitset::from_bytes(50, orig.as_bytes());
        assert_eq!(orig, copy);
    }

    #[test]
    fn ones_skips_empty_bytes() {
        let mut s = Bitset::new(1000);
        s.set(0);
        s.set(999);
        assert_eq!(s.ones().collect::<Vec<_>>(), vec![0, 999]);
    }

    #[test]
    fn byte_slice_matches_layout() {
        let mut s = Bitset::new(40);
        s.set(8); // byte 1, bit 0
        s.set(17); // byte 2, bit 1
        assert_eq!(s.byte_slice(1, 3), &[0b0000_0001, 0b0000_0010]);
    }
}
