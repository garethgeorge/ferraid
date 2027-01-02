//! Positional array layout math.
//!
//! In the positional scheme byte X of the virtual device *is* byte X of the
//! backing data disk, and parity byte X is a codeword over byte X of every
//! data disk. There is no striping to compute. What remains is bookkeeping
//! for the write-intent dirty-region unit:
//!
//! - **region** — the write-intent dirty-region unit (default 1 GiB). A
//!   region is marked dirty before a write into it lands and cleared once
//!   the write's data and parity are durable.
//!
//! Background sweeps (recovery, rebuild, scrub, verify) and large degraded
//! reads stream internally in [`SWEEP_CHUNK_BYTES`] (256 KiB) chunks;
//! stripe locks operate in `io_align` units, completely decoupled from sweep
//! chunk sizing.
//!
//! Every method here is pure integer arithmetic with zero allocation.

use std::ops::Range;

use crate::blockdev::BLOCK_ALIGN;
use crate::meta::MAX_IO_ALIGN;

/// Strongly typed write-intent dirty-region index (distinct from raw byte
/// offsets, [`crate::sync::range_lock::LockUnit`], and sector indices).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegionIdx(pub u64);

/// Half-open range of write-intent dirty regions `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionRange {
    pub start: RegionIdx,
    pub end: RegionIdx,
}

impl RegionRange {
    #[inline]
    pub const fn new(start: RegionIdx, end: RegionIdx) -> Self {
        Self { start, end }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start.0 >= self.end.0
    }

    #[inline]
    pub const fn as_u64_range(self) -> Range<u64> {
        self.start.0..self.end.0
    }

    #[inline]
    pub fn iter(self) -> impl Iterator<Item = RegionIdx> {
        (self.start.0..self.end.0).map(RegionIdx)
    }
}

/// Internal streaming sweep chunk size (256 KiB) used by background sweeps
/// (recovery, rebuild, scrub, verify) and large degraded reads.
///
/// Not persisted in config or checkpoints, so tuning this constant never
/// breaks wire or `rebuild.state` compatibility.
pub const SWEEP_CHUNK_BYTES: u64 = 256 * 1024;

const _: () =
    assert!(SWEEP_CHUNK_BYTES >= MAX_IO_ALIGN as u64 && SWEEP_CHUNK_BYTES.is_power_of_two());

/// Default region size (1 GiB): the write-intent dirty-region unit.
///
/// Sized for spinning rust: each clean→dirty transition costs a seek to the
/// parity disk's tail metadata region + a page write + fsync, so bigger
/// regions (plus the dwell before lazy clearing) directly bound how often
/// the head is pulled away from the parity write stream. Recovery reads
/// `region_size × data disks` per dirty region — seconds per region, still
/// nowhere near a full-disk scan.
pub const DEFAULT_REGION_SIZE: u64 = 1 << 30;

/// Why an [`ArrayLayout`] failed validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutError {
    /// `region_size` is not a power of two.
    RegionNotPowerOfTwo,
    /// `region_size` is smaller than [`BLOCK_ALIGN`].
    RegionTooSmall,
    /// The array declares zero data disks.
    NoDataDisks,
    /// The array declares zero parity disks.
    NoParityDisks,
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = match self {
            LayoutError::RegionNotPowerOfTwo => "region size must be a power of two",
            LayoutError::RegionTooSmall => "region size must be at least BLOCK_ALIGN",
            LayoutError::NoDataDisks => "array must have at least one data disk",
            LayoutError::NoParityDisks => "array must have at least one parity disk",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for LayoutError {}

/// Round `value` down to the nearest multiple of `align`.
///
/// `align` must be a power of two.
pub const fn align_down(value: u64, align: u64) -> u64 {
    value & !(align - 1)
}

/// Round `value` up to the nearest multiple of `align`.
///
/// `align` must be a power of two. Saturates rather than wrapping if the
/// rounded value would overflow `u64` (only reachable near `u64::MAX`, which
/// is not a physical device size).
pub const fn align_up(value: u64, align: u64) -> u64 {
    match value.checked_add(align - 1) {
        Some(v) => v & !(align - 1),
        // u64::MAX & !(align - 1) == !(align - 1): the largest multiple of
        // `align` that fits in u64.
        None => !(align - 1),
    }
}

/// The region geometry of a positional array.
///
/// Fields are private; construct via [`ArrayLayout::new`] so an instance is
/// always valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArrayLayout {
    region_size: u64,
    num_data: u32,
    num_parity: u32,
}

impl ArrayLayout {
    /// Build a layout, validating the size invariants.
    ///
    /// `region_size` must be a power of two ≥ [`BLOCK_ALIGN`]. The array needs
    /// at least one data disk and one parity disk.
    pub fn new(region_size: u64, num_data: u32, num_parity: u32) -> Result<Self, LayoutError> {
        if !region_size.is_power_of_two() {
            return Err(LayoutError::RegionNotPowerOfTwo);
        }
        if region_size < BLOCK_ALIGN as u64 {
            return Err(LayoutError::RegionTooSmall);
        }
        if num_data == 0 {
            return Err(LayoutError::NoDataDisks);
        }
        if num_parity == 0 {
            return Err(LayoutError::NoParityDisks);
        }
        Ok(Self {
            region_size,
            num_data,
            num_parity,
        })
    }

    /// Region size in bytes.
    pub fn region_size(&self) -> u64 {
        self.region_size
    }

    /// Number of data disks.
    pub fn num_data(&self) -> u32 {
        self.num_data
    }

    /// Number of parity disks.
    pub fn num_parity(&self) -> u32 {
        self.num_parity
    }

    // ---- offset -> index ------------------------------------------------

    /// Index of the region containing byte `offset`.
    pub(crate) fn region_index(&self, offset: u64) -> RegionIdx {
        RegionIdx(offset / self.region_size)
    }

    /// Half-open range of regions covering the non-empty byte range `[off, end)`.
    pub(crate) fn region_range(&self, off: u64, end: u64) -> RegionRange {
        debug_assert!(off < end, "empty byte range for region_range");
        RegionRange::new(
            self.region_index(off),
            RegionIdx(self.region_index(end - 1).0 + 1),
        )
    }

    // ---- zero-extension rules -------------------------------------------

    /// Minimum parity-disk length required to protect data disks of the given
    /// lengths: the largest data length rounded up to `io_align.max(1)`
    /// (`ParityCode` operates bytewise and accepts any non-zero shard length).
    /// `io_align` must be a power of two (or 0, which clamps to 1). Returns 0
    /// for an empty set.
    pub fn required_parity_len_aligned(
        &self,
        data_lens: impl IntoIterator<Item = u64>,
        io_align: u64,
    ) -> u64 {
        let align = io_align.max(1);
        debug_assert!(
            align.is_power_of_two(),
            "io_align must be a power of two (got {io_align})"
        );
        let max = data_lens.into_iter().max().unwrap_or(0);
        align_up(max, align)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> ArrayLayout {
        // 16 KiB region — small so span math is easy to reason about.
        ArrayLayout::new(16384, 3, 2).unwrap()
    }

    #[test]
    fn defaults_are_valid() {
        let l = ArrayLayout::new(DEFAULT_REGION_SIZE, 8, 2).unwrap();
        assert_eq!(SWEEP_CHUNK_BYTES, 256 * 1024);
        assert_eq!(l.region_size(), 1 << 30);
        assert_eq!(l.num_data(), 8);
        assert_eq!(l.num_parity(), 2);
    }

    #[test]
    fn validation_failures() {
        // region not a power of two
        assert_eq!(
            ArrayLayout::new(4096 * 3, 1, 1),
            Err(LayoutError::RegionNotPowerOfTwo)
        );
        // region below BLOCK_ALIGN
        assert_eq!(
            ArrayLayout::new(2048, 1, 1),
            Err(LayoutError::RegionTooSmall)
        );
        // zero is not a power of two
        assert_eq!(
            ArrayLayout::new(0, 1, 1),
            Err(LayoutError::RegionNotPowerOfTwo)
        );
        // no data disks
        assert_eq!(ArrayLayout::new(4096, 0, 1), Err(LayoutError::NoDataDisks));
        // no parity disks
        assert_eq!(
            ArrayLayout::new(4096, 1, 0),
            Err(LayoutError::NoParityDisks)
        );
        // region == BLOCK_ALIGN is allowed
        assert!(ArrayLayout::new(4096, 1, 1).is_ok());
    }

    #[test]
    fn region_index_of_offset() {
        let l = layout();
        assert_eq!(l.region_index(0), RegionIdx(0));
        assert_eq!(l.region_index(16383), RegionIdx(0));
        // boundary: first byte of region 1
        assert_eq!(l.region_index(16384), RegionIdx(1));
        assert_eq!(l.region_index(32768), RegionIdx(2));
        let span = l.region_range(16383, 16385);
        assert_eq!(span, RegionRange::new(RegionIdx(0), RegionIdx(2)));
        assert!(!span.is_empty());
        assert_eq!(span.as_u64_range(), 0..2);
        assert_eq!(
            span.iter().collect::<Vec<_>>(),
            vec![RegionIdx(0), RegionIdx(1)]
        );
        assert!(RegionRange::new(RegionIdx(2), RegionIdx(2)).is_empty());
    }

    #[test]
    fn generic_alignment_helpers() {
        assert_eq!(align_down(1000, 256), 768);
        assert_eq!(align_up(1000, 256), 1024);
        // align_up saturates near u64::MAX instead of wrapping to 0
        assert_eq!(align_up(u64::MAX, 4096), !4095u64);
    }

    #[test]
    fn required_parity_len_aligned_uses_io_align() {
        let l = ArrayLayout::new(64 * 1024, 2, 1).unwrap();
        // 132 KiB is 4 KiB-aligned: stays 132 KiB under io_align = 4 KiB.
        assert_eq!(
            l.required_parity_len_aligned([132 * 1024, 68 * 1024], 4096),
            132 * 1024
        );
        // Non-4 KiB, 512 B-aligned tail (e.g. 64 KiB + 512 B).
        assert_eq!(
            l.required_parity_len_aligned([65_536 + 512], 512),
            65_536 + 512
        );
        // Same disk with 4 KiB io_align rounds up to 64 KiB + 4 KiB.
        assert_eq!(
            l.required_parity_len_aligned([65_536 + 512], 4096),
            65_536 + 4096
        );
        // Zero io_align clamps to 1 byte (bytewise GF(2^8) parity).
        assert_eq!(l.required_parity_len_aligned([1], 0), 1);
        assert_eq!(l.required_parity_len_aligned([1], 1), 1);
        assert_eq!(l.required_parity_len_aligned([3], 2), 4);
        // Empty set -> zero.
        assert_eq!(l.required_parity_len_aligned([], 4096), 0);
    }

    #[test]
    fn layout_error_display_messages_are_non_empty_and_distinct() {
        let cases = [
            (
                LayoutError::RegionNotPowerOfTwo,
                "region size must be a power of two",
            ),
            (
                LayoutError::RegionTooSmall,
                "region size must be at least BLOCK_ALIGN",
            ),
            (
                LayoutError::NoDataDisks,
                "array must have at least one data disk",
            ),
            (
                LayoutError::NoParityDisks,
                "array must have at least one parity disk",
            ),
        ];
        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
        }
    }
}
