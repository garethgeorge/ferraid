//! Positional array layout math.
//!
//! In the positional scheme byte X of the virtual device *is* byte X of the
//! backing data disk, and parity byte X is a codeword over byte X of every
//! data disk. There is no striping to compute. What remains is bookkeeping
//! for the two fixed-size units the array is quantized into:
//!
//! - **granule** — the stripe-lock granularity and the step unit for
//!   background sweeps (recovery, rebuild, scrub). Default 64 KiB. Parity is
//!   bytewise, so granules never affect parity math — they bound how much
//!   work one lock acquisition / one resumable step covers.
//! - **region** — the write-intent dirty-region unit (default 64 MiB). A
//!   region is marked dirty before a write into it lands and cleared once
//!   the write's data and parity are durable.
//!
//! Every method here is pure integer arithmetic; ranges are returned as
//! [`Range<u64>`] so callers iterate them without allocating.

use std::ops::Range;

use crate::blockdev::BLOCK_ALIGN;

/// Default granule size (64 KiB): the stripe-lock / background-step unit.
pub const DEFAULT_GRANULE_SIZE: u64 = 64 * 1024;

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
    /// `granule_size` is not a power of two.
    GranuleNotPowerOfTwo,
    /// `granule_size` is smaller than [`BLOCK_ALIGN`].
    GranuleTooSmall,
    /// `region_size` is not a power of two.
    RegionNotPowerOfTwo,
    /// `region_size` is not a multiple of `granule_size` (or is smaller).
    RegionNotMultipleOfGranule,
    /// The array declares zero data disks.
    NoDataDisks,
    /// The array declares zero parity disks.
    NoParityDisks,
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = match self {
            LayoutError::GranuleNotPowerOfTwo => "granule size must be a power of two",
            LayoutError::GranuleTooSmall => "granule size must be at least BLOCK_ALIGN",
            LayoutError::RegionNotPowerOfTwo => "region size must be a power of two",
            LayoutError::RegionNotMultipleOfGranule => {
                "region size must be a multiple of the granule size"
            }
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

/// Whether `value` is a multiple of `align` (a power of two).
pub const fn is_aligned(value: u64, align: u64) -> bool {
    value & (align - 1) == 0
}

/// Round `offset` down to a [`BLOCK_ALIGN`] boundary.
pub const fn align_down_block(offset: u64) -> u64 {
    align_down(offset, BLOCK_ALIGN as u64)
}

/// Round `offset` up to a [`BLOCK_ALIGN`] boundary.
pub const fn align_up_block(offset: u64) -> u64 {
    align_up(offset, BLOCK_ALIGN as u64)
}

/// Whether `offset` sits on a [`BLOCK_ALIGN`] boundary.
pub const fn is_block_aligned(offset: u64) -> bool {
    is_aligned(offset, BLOCK_ALIGN as u64)
}

/// The granule/region geometry of a positional array.
///
/// Fields are private; construct via [`ArrayLayout::new`] (or
/// [`ArrayLayout::with_defaults`]) so an instance is always valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArrayLayout {
    granule_size: u64,
    region_size: u64,
    num_data: u32,
    num_parity: u32,
}

impl ArrayLayout {
    /// Build a layout, validating the size invariants.
    ///
    /// `granule_size` must be a power of two ≥ [`BLOCK_ALIGN`]. `region_size`
    /// must be a power of two that is a whole multiple of `granule_size`. The
    /// array needs at least one data disk and one parity disk.
    pub fn new(
        granule_size: u64,
        region_size: u64,
        num_data: u32,
        num_parity: u32,
    ) -> Result<Self, LayoutError> {
        if !granule_size.is_power_of_two() {
            return Err(LayoutError::GranuleNotPowerOfTwo);
        }
        if granule_size < BLOCK_ALIGN as u64 {
            return Err(LayoutError::GranuleTooSmall);
        }
        if !region_size.is_power_of_two() {
            return Err(LayoutError::RegionNotPowerOfTwo);
        }
        // Both sizes are powers of two, so "multiple" reduces to "≥".
        if region_size < granule_size {
            return Err(LayoutError::RegionNotMultipleOfGranule);
        }
        if num_data == 0 {
            return Err(LayoutError::NoDataDisks);
        }
        if num_parity == 0 {
            return Err(LayoutError::NoParityDisks);
        }
        Ok(Self {
            granule_size,
            region_size,
            num_data,
            num_parity,
        })
    }

    /// Build a layout with the default granule (64 KiB) and region (1 GiB).
    pub fn with_defaults(num_data: u32, num_parity: u32) -> Result<Self, LayoutError> {
        Self::new(
            DEFAULT_GRANULE_SIZE,
            DEFAULT_REGION_SIZE,
            num_data,
            num_parity,
        )
    }

    /// Granule size in bytes.
    pub fn granule_size(&self) -> u64 {
        self.granule_size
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

    /// Total member disks (data + parity).
    pub fn total_disks(&self) -> u32 {
        self.num_data + self.num_parity
    }

    /// Number of granules that make up one region.
    pub fn granules_per_region(&self) -> u64 {
        self.region_size / self.granule_size
    }

    // ---- offset -> index ------------------------------------------------

    /// Index of the granule containing byte `offset`.
    pub fn granule_index(&self, offset: u64) -> u64 {
        offset / self.granule_size
    }

    /// Index of the region containing byte `offset`.
    pub fn region_index(&self, offset: u64) -> u64 {
        offset / self.region_size
    }

    // ---- index -> byte position -----------------------------------------

    /// Start byte offset of granule `index`.
    pub fn granule_start(&self, index: u64) -> u64 {
        index * self.granule_size
    }

    /// Half-open byte range `[start, end)` covered by granule `index`.
    pub fn granule_byte_range(&self, index: u64) -> Range<u64> {
        let start = self.granule_start(index);
        start..start + self.granule_size
    }

    /// Start byte offset of region `index`.
    pub fn region_start(&self, index: u64) -> u64 {
        index * self.region_size
    }

    /// Half-open byte range `[start, end)` covered by region `index`.
    pub fn region_byte_range(&self, index: u64) -> Range<u64> {
        let start = self.region_start(index);
        start..start + self.region_size
    }

    // ---- span -> index range --------------------------------------------

    /// Half-open range of granule indices touched by the byte span
    /// `[offset, offset + len)`. Empty when `len == 0`.
    pub fn granule_indices(&self, offset: u64, len: u64) -> Range<u64> {
        span_indices(offset, len, self.granule_size)
    }

    /// Half-open range of region indices touched by the byte span
    /// `[offset, offset + len)`. Empty when `len == 0`.
    pub fn region_indices(&self, offset: u64, len: u64) -> Range<u64> {
        span_indices(offset, len, self.region_size)
    }

    // ---- alignment against the granule ----------------------------------

    /// Round `offset` down to a granule boundary.
    pub fn align_down_granule(&self, offset: u64) -> u64 {
        align_down(offset, self.granule_size)
    }

    /// Round `offset` up to a granule boundary.
    pub fn align_up_granule(&self, offset: u64) -> u64 {
        align_up(offset, self.granule_size)
    }

    /// Whether `offset` sits on a granule boundary.
    pub fn is_granule_aligned(&self, offset: u64) -> bool {
        is_aligned(offset, self.granule_size)
    }

    // ---- zero-extension rules -------------------------------------------

    /// Number of granules needed to cover a disk of `disk_len` bytes
    /// (ceiling — the final granule may be partial and is zero-extended).
    pub fn granule_count(&self, disk_len: u64) -> u64 {
        disk_len.div_ceil(self.granule_size)
    }

    /// Minimum parity-disk length required to protect data disks of the given
    /// lengths: the largest data length rounded up to a granule boundary
    /// (shorter disks are treated as zero-extended to this length). Returns 0
    /// for an empty set.
    pub fn required_parity_len(&self, data_lens: impl IntoIterator<Item = u64>) -> u64 {
        let max = data_lens.into_iter().max().unwrap_or(0);
        self.align_up_granule(max)
    }

    /// Minimum parity-disk length required to protect data disks of the given
    /// lengths when clamping the final partial granule to `io_align`: the
    /// largest data length rounded up to `io_align.max(2)` (since `ParityCode`
    /// only requires non-zero even shard lengths). `io_align` must be a power
    /// of two (or 0/1, which clamps to 2). Returns 0 for an empty set.
    pub fn required_parity_len_aligned(
        &self,
        data_lens: impl IntoIterator<Item = u64>,
        io_align: u64,
    ) -> u64 {
        let align = io_align.max(2);
        debug_assert!(
            align.is_power_of_two(),
            "io_align must be a power of two (got {io_align})"
        );
        let max = data_lens.into_iter().max().unwrap_or(0);
        align_up(max, align)
    }
}

/// Half-open range of `unit`-sized cells touched by `[offset, offset + len)`.
fn span_indices(offset: u64, len: u64, unit: u64) -> Range<u64> {
    if len == 0 {
        let i = offset / unit;
        return i..i;
    }
    let first = offset / unit;
    // offset + len - 1 is the last byte touched; guard against overflow.
    let last = offset.saturating_add(len - 1) / unit;
    first..last + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> ArrayLayout {
        // 4 KiB granule, 16 KiB region — small so span math is easy to reason
        // about while still exercising the multi-granule-per-region path.
        ArrayLayout::new(4096, 16384, 3, 2).unwrap()
    }

    #[test]
    fn defaults_are_valid() {
        let l = ArrayLayout::with_defaults(8, 2).unwrap();
        assert_eq!(l.granule_size(), 65536);
        assert_eq!(l.region_size(), 1 << 30);
        assert_eq!(l.num_data(), 8);
        assert_eq!(l.num_parity(), 2);
        assert_eq!(l.total_disks(), 10);
        assert_eq!(l.granules_per_region(), 16384);
    }

    #[test]
    fn validation_failures() {
        // granule not a power of two
        assert_eq!(
            ArrayLayout::new(4096 * 3, 65536, 1, 1),
            Err(LayoutError::GranuleNotPowerOfTwo)
        );
        // granule below BLOCK_ALIGN
        assert_eq!(
            ArrayLayout::new(2048, 65536, 1, 1),
            Err(LayoutError::GranuleTooSmall)
        );
        // region not a power of two
        assert_eq!(
            ArrayLayout::new(4096, 4096 * 3, 1, 1),
            Err(LayoutError::RegionNotPowerOfTwo)
        );
        // region smaller than granule
        assert_eq!(
            ArrayLayout::new(8192, 4096, 1, 1),
            Err(LayoutError::RegionNotMultipleOfGranule)
        );
        // no data disks
        assert_eq!(
            ArrayLayout::new(4096, 4096, 0, 1),
            Err(LayoutError::NoDataDisks)
        );
        // no parity disks
        assert_eq!(
            ArrayLayout::new(4096, 4096, 1, 0),
            Err(LayoutError::NoParityDisks)
        );
        // region == granule is allowed (1x multiple)
        assert!(ArrayLayout::new(4096, 4096, 1, 1).is_ok());
        // zero is not a power of two
        assert_eq!(
            ArrayLayout::new(0, 4096, 1, 1),
            Err(LayoutError::GranuleNotPowerOfTwo)
        );
    }

    #[test]
    fn granule_index_of_offset() {
        let l = layout();
        assert_eq!(l.granule_index(0), 0);
        assert_eq!(l.granule_index(1), 0);
        assert_eq!(l.granule_index(4095), 0);
        // boundary: first byte of granule 1
        assert_eq!(l.granule_index(4096), 1);
        assert_eq!(l.granule_index(4097), 1);
        assert_eq!(l.granule_index(8192), 2);
    }

    #[test]
    fn region_index_of_offset() {
        let l = layout();
        assert_eq!(l.region_index(0), 0);
        assert_eq!(l.region_index(16383), 0);
        // boundary: first byte of region 1
        assert_eq!(l.region_index(16384), 1);
        assert_eq!(l.region_index(32768), 2);
    }

    #[test]
    fn index_to_byte_position() {
        let l = layout();
        assert_eq!(l.granule_start(0), 0);
        assert_eq!(l.granule_start(3), 12288);
        assert_eq!(l.granule_byte_range(0), 0..4096);
        assert_eq!(l.granule_byte_range(2), 8192..12288);

        assert_eq!(l.region_start(0), 0);
        assert_eq!(l.region_start(2), 32768);
        assert_eq!(l.region_byte_range(0), 0..16384);
        assert_eq!(l.region_byte_range(1), 16384..32768);
    }

    #[test]
    fn granule_indices_single_byte_spans() {
        let l = layout();
        // single byte at offset 0
        assert_eq!(l.granule_indices(0, 1), 0..1);
        // single byte at the last byte of granule 0
        assert_eq!(l.granule_indices(4095, 1), 0..1);
        // single byte at the first byte of granule 1
        assert_eq!(l.granule_indices(4096, 1), 1..2);
    }

    #[test]
    fn granule_indices_crossing_boundaries() {
        let l = layout();
        // fully within granule 0
        assert_eq!(l.granule_indices(0, 4096), 0..1);
        // spans granules 0 and 1 (last byte lands in granule 1)
        assert_eq!(l.granule_indices(4095, 2), 0..2);
        // spans granules 1..=3
        assert_eq!(l.granule_indices(4096, 8193), 1..4);
        // exactly granule 1
        assert_eq!(l.granule_indices(4096, 4096), 1..2);
        // ends exactly on a boundary -> does not touch the next granule
        assert_eq!(l.granule_indices(0, 8192), 0..2);
    }

    #[test]
    fn granule_indices_empty_span() {
        let l = layout();
        let r = l.granule_indices(5000, 0);
        assert!(r.is_empty());
        assert_eq!(r, 1..1);
        // iterating yields nothing
        assert_eq!(r.count(), 0);
    }

    #[test]
    fn region_indices_crossing_boundaries() {
        let l = layout();
        // within region 0
        assert_eq!(l.region_indices(0, 16384), 0..1);
        // spans regions 0 and 1
        assert_eq!(l.region_indices(16383, 2), 0..2);
        // spans regions 1..=2
        assert_eq!(l.region_indices(16384, 16385), 1..3);
        // empty
        assert!(l.region_indices(40000, 0).is_empty());
    }

    #[test]
    fn granule_indices_are_iterable() {
        let l = layout();
        let touched: Vec<u64> = l.granule_indices(4096, 8193).collect();
        assert_eq!(touched, vec![1, 2, 3]);
    }

    #[test]
    fn alignment_helpers_granule() {
        let l = layout();
        assert_eq!(l.align_down_granule(0), 0);
        assert_eq!(l.align_down_granule(4095), 0);
        assert_eq!(l.align_down_granule(4096), 4096);
        assert_eq!(l.align_up_granule(0), 0);
        assert_eq!(l.align_up_granule(1), 4096);
        assert_eq!(l.align_up_granule(4096), 4096);
        assert_eq!(l.align_up_granule(4097), 8192);
        assert!(l.is_granule_aligned(0));
        assert!(l.is_granule_aligned(8192));
        assert!(!l.is_granule_aligned(1));
        assert!(!l.is_granule_aligned(4095));
    }

    #[test]
    fn alignment_helpers_block() {
        assert_eq!(align_down_block(0), 0);
        assert_eq!(align_down_block(4095), 0);
        assert_eq!(align_down_block(4096), 4096);
        assert_eq!(align_down_block(5000), 4096);
        assert_eq!(align_up_block(1), 4096);
        assert_eq!(align_up_block(4096), 4096);
        assert_eq!(align_up_block(4097), 8192);
        assert!(is_block_aligned(0));
        assert!(is_block_aligned(4096));
        assert!(!is_block_aligned(4095));
    }

    #[test]
    fn generic_alignment_helpers() {
        assert_eq!(align_down(1000, 256), 768);
        assert_eq!(align_up(1000, 256), 1024);
        assert!(is_aligned(1024, 256));
        assert!(!is_aligned(1000, 256));
        // align_up saturates near u64::MAX instead of wrapping to 0
        assert_eq!(align_up(u64::MAX, 4096), !4095u64);
    }

    #[test]
    fn granule_count_ceil() {
        let l = layout();
        assert_eq!(l.granule_count(0), 0);
        assert_eq!(l.granule_count(1), 1);
        assert_eq!(l.granule_count(4096), 1);
        // partial tail granule counts as a whole granule
        assert_eq!(l.granule_count(4097), 2);
        assert_eq!(l.granule_count(8192), 2);
    }

    #[test]
    fn required_parity_len_rounds_up_max() {
        let l = layout();
        // max is 4097 -> rounds up to 8192
        assert_eq!(l.required_parity_len([4096, 4097, 100]), 8192);
        // already aligned max stays put
        assert_eq!(l.required_parity_len([8192, 4096]), 8192);
        // empty set -> zero
        assert_eq!(l.required_parity_len([]), 0);
        // single disk
        assert_eq!(l.required_parity_len([1]), 4096);
    }

    #[test]
    fn required_parity_len_aligned_uses_io_align() {
        let l = ArrayLayout::new(64 * 1024, 64 * 1024, 2, 1).unwrap();
        // 132 KiB is 4 KiB-aligned but NOT 64 KiB-aligned: stays 132 KiB
        // under io_align = 4 KiB (legacy required_parity_len rounds to 192 KiB).
        assert_eq!(l.required_parity_len([132 * 1024, 68 * 1024]), 192 * 1024);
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
        // Small io_align (0 or 1) clamps to even minimum of 2 bytes.
        assert_eq!(l.required_parity_len_aligned([1], 0), 2);
        assert_eq!(l.required_parity_len_aligned([1], 1), 2);
        assert_eq!(l.required_parity_len_aligned([3], 2), 4);
        // Empty set -> zero.
        assert_eq!(l.required_parity_len_aligned([], 4096), 0);
    }
}
