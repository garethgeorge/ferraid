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
//! Every method here is pure integer arithmetic with zero allocation.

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

/// The granule/region geometry of a positional array.
///
/// Fields are private; construct via [`ArrayLayout::new`] so an instance is
/// always valid.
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
    pub(crate) fn region_index(&self, offset: u64) -> u64 {
        offset / self.region_size
    }

    // ---- index -> byte position -----------------------------------------

    /// Start byte offset of granule `index`.
    pub(crate) fn granule_start(&self, index: u64) -> u64 {
        index * self.granule_size
    }

    // ---- zero-extension rules -------------------------------------------

    /// Minimum parity-disk length required to protect data disks of the given
    /// lengths when clamping the final partial granule to `io_align`: the
    /// largest data length rounded up to `io_align.max(1)` (`ParityCode`
    /// operates bytewise and accepts any non-zero shard length). `io_align`
    /// must be a power of two (or 0, which clamps to 1). Returns 0 for an empty
    /// set.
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
        // 4 KiB granule, 16 KiB region — small so span math is easy to reason
        // about while still exercising the multi-granule-per-region path.
        ArrayLayout::new(4096, 16384, 3, 2).unwrap()
    }

    #[test]
    fn defaults_are_valid() {
        let l = ArrayLayout::new(DEFAULT_GRANULE_SIZE, DEFAULT_REGION_SIZE, 8, 2).unwrap();
        assert_eq!(l.granule_size(), 65536);
        assert_eq!(l.region_size(), 1 << 30);
        assert_eq!(l.num_data(), 8);
        assert_eq!(l.num_parity(), 2);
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
        let l = ArrayLayout::new(64 * 1024, 64 * 1024, 2, 1).unwrap();
        // 132 KiB is 4 KiB-aligned but NOT 64 KiB-aligned: stays 132 KiB
        // under io_align = 4 KiB.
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
}
