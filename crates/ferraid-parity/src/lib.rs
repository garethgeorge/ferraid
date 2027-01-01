#![forbid(unsafe_code)]
//! Unified `GF(2^8)` positional parity engine supporting `P <= 3` parity shards
//! (`P`, `Q`, `R`) over equal-length byte buffers.
//!
//! Arithmetic uses `GF(2^8)` with irreducible polynomial `0x11d`
//! (`x^8 + x^4 + x^3 + x^2 + 1`) and primitive generator `g = 0x02`:
//!
//! - [`ParityKind::P`] (slot `0`): `xor(D_i)` (coefficient `1`)
//! - [`ParityKind::Q`] (slot `1`): `xor(2^{s_i} * D_i)` (bit-exact with Linux
//!   `lib/raid6` and Unraid `nonraid6_pq`, where `disk1` has `DataSlot(0)` => `2^0 = 1`)
//! - [`ParityKind::R`] (slot `2`): `xor(4^{s_i} * D_i)` (coefficient generator
//!   matching OpenZFS `raidz3`)
//!
//! [`ParityCode`] is a small `Copy` descriptor with three unified operations —
//! [`ParityCode::solve`], [`ParityCode::verify`], and [`ParityCode::update`] —
//! accepting data shards in any slice order and validating exact topology
//! membership with zero heap allocations.
//!
//! Vector inner loops use `fearless_simd` for portable runtime SIMD dispatch
//! (AVX-512 / AVX2 / SSE4.2 / NEON / WASM / scalar fallback) with zero
//! `unsafe`. Note that on x86 targets with only baseline SSE2 (without
//! SSSE3/AVX2), `fearless_simd` implements `swizzle_dyn_within_blocks` via a
//! scalar byte-lookup fallback.

use std::fmt;
use std::ops::{Index, IndexMut};

mod codec;
mod gf256;
mod simd;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}

pub use codec::ParityCode;

/// Maximum number of parity shards supported (`P`, `Q`, `R`).
pub const MAX_PARITY: usize = 3;

/// Maximum 0-based data slot index (`0..=254`). Slot `255` is rejected because
/// `2^255 == 2^0 == 1` in `GF(2^8)`.
pub const MAX_DATA_SLOT: u8 = 254;

/// Maximum number of data disks supported (`255`, corresponding to slots
/// `0..=254`).
pub const MAX_DATA_DISKS: usize = 255;

/// Maximum number of surviving input shards (`MAX_DATA_DISKS + MAX_PARITY`).
pub(crate) const MAX_INPUTS: usize = MAX_DATA_DISKS + MAX_PARITY;

/// Fast-path stack table capacity for common (`<= 16`-disk) arrays.
pub(crate) const FAST_INPUTS: usize = 16;

/// Parity slot for `P` (XOR parity, coefficient `1`).
const PARITY_SLOT_P: u8 = 0;

/// Parity slot for `Q` (Vandermonde exponent `1`, coefficient `2^{s_i}`).
const PARITY_SLOT_Q: u8 = 1;

/// Parity slot for `R` (Vandermonde exponent `2`, coefficient `4^{s_i}`).
const PARITY_SLOT_R: u8 = 2;

/// Validated 0-based `GF(2^8)` data slot in `0..=254`.
///
/// Slot `255` is forbidden because the generator `g = 0x02` has multiplicative
/// order `255` in `GF(2^8)`, so `2^255 == 2^0 == 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DataSlot(u8);

impl DataSlot {
    /// Slot index `0`.
    pub const ZERO: Self = Self(0);

    /// Maximum valid data slot (`254`).
    pub const MAX: u8 = MAX_DATA_SLOT;

    /// Construct a validated [`DataSlot`] from a 0-based slot index in `0..=254`.
    pub const fn new(slot: u8) -> Result<Self, ParityError> {
        if slot > Self::MAX {
            Err(ParityError::InvalidDataSlot { slot })
        } else {
            Ok(Self(slot))
        }
    }

    /// Return the raw 0-based slot number in `0..=254`.
    pub const fn get(self) -> u8 {
        self.0
    }
}

impl TryFrom<u8> for DataSlot {
    type Error = ParityError;

    fn try_from(slot: u8) -> Result<Self, Self::Error> {
        Self::new(slot)
    }
}

impl From<DataSlot> for u8 {
    fn from(slot: DataSlot) -> Self {
        slot.0
    }
}

impl fmt::Display for DataSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "data[{}]", self.0)
    }
}

/// Parity syndrome role (`P`, `Q`, or `R`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ParityKind {
    /// XOR parity (slot `0`, coefficient `1`).
    P = PARITY_SLOT_P,
    /// Reed-Solomon syndrome `Q` (slot `1`, coefficient `2^{s_i}`).
    Q = PARITY_SLOT_Q,
    /// Reed-Solomon syndrome `R` (slot `2`, coefficient `4^{s_i}`).
    R = PARITY_SLOT_R,
}

impl ParityKind {
    /// All parity kinds in canonical ascending order (`P`, `Q`, `R`).
    pub const ALL: [Self; 3] = [Self::P, Self::Q, Self::R];

    /// Convert a raw slot number (`0`, `1`, `2`) into a [`ParityKind`].
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            PARITY_SLOT_P => Some(Self::P),
            PARITY_SLOT_Q => Some(Self::Q),
            PARITY_SLOT_R => Some(Self::R),
            _ => None,
        }
    }

    /// Return the raw parity slot index (`0 = P`, `1 = Q`, `2 = R`).
    pub(crate) const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Short uppercase role label (`"P"`, `"Q"`, or `"R"`).
    pub const fn name(self) -> &'static str {
        match self {
            Self::P => "P",
            Self::Q => "Q",
            Self::R => "R",
        }
    }
}

impl TryFrom<u8> for ParityKind {
    type Error = ParityError;

    fn try_from(slot: u8) -> Result<Self, Self::Error> {
        Self::from_u8(slot).ok_or(ParityError::InvalidParitySlot { slot })
    }
}

impl From<ParityKind> for u8 {
    fn from(kind: ParityKind) -> Self {
        kind.as_u8()
    }
}

impl fmt::Display for ParityKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Fixed three-slot container indexed by [`ParityKind`] (`P`, `Q`, `R`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Parities<T> {
    /// `P` parity entry (slot `0`).
    pub p: T,
    /// `Q` parity entry (slot `1`).
    pub q: T,
    /// `R` parity entry (slot `2`).
    pub r: T,
}

impl<T> Parities<T> {
    /// Construct a [`Parities`] container by invoking `f` for `P`, `Q`, and `R`.
    #[inline]
    pub fn from_fn(mut f: impl FnMut(ParityKind) -> T) -> Self {
        Self {
            p: f(ParityKind::P),
            q: f(ParityKind::Q),
            r: f(ParityKind::R),
        }
    }

    /// Return `self` with `kind`'s entry replaced by `val`.
    #[inline]
    pub fn with(mut self, kind: ParityKind, val: T) -> Self {
        *self.get_mut(kind) = val;
        self
    }

    /// Return a shared reference to `kind`'s entry.
    #[inline]
    pub const fn get(&self, kind: ParityKind) -> &T {
        match kind {
            ParityKind::P => &self.p,
            ParityKind::Q => &self.q,
            ParityKind::R => &self.r,
        }
    }

    /// Return a mutable reference to `kind`'s entry.
    #[inline]
    pub const fn get_mut(&mut self, kind: ParityKind) -> &mut T {
        match kind {
            ParityKind::P => &mut self.p,
            ParityKind::Q => &mut self.q,
            ParityKind::R => &mut self.r,
        }
    }

    /// Iterate over `(kind, &entry)` in canonical `P`, `Q`, `R` order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (ParityKind, &T)> {
        [
            (ParityKind::P, &self.p),
            (ParityKind::Q, &self.q),
            (ParityKind::R, &self.r),
        ]
        .into_iter()
    }

    /// Iterate over `(kind, &mut entry)` in canonical `P`, `Q`, `R` order.
    #[inline]
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (ParityKind, &mut T)> {
        [
            (ParityKind::P, &mut self.p),
            (ParityKind::Q, &mut self.q),
            (ParityKind::R, &mut self.r),
        ]
        .into_iter()
    }
}

impl<T> Index<ParityKind> for Parities<T> {
    type Output = T;

    #[inline]
    fn index(&self, kind: ParityKind) -> &Self::Output {
        self.get(kind)
    }
}

impl<T> IndexMut<ParityKind> for Parities<T> {
    #[inline]
    fn index_mut(&mut self, kind: ParityKind) -> &mut Self::Output {
        self.get_mut(kind)
    }
}

impl<T: Default> FromIterator<(ParityKind, T)> for Parities<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = (ParityKind, T)>>(iter: I) -> Self {
        let mut out = Self::default();
        for (kind, val) in iter {
            *out.get_mut(kind) = val;
        }
        out
    }
}

/// Data shard descriptor pairing a [`DataSlot`] with its role or buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataShard<T> {
    /// Configured `GF(2^8)` data slot.
    pub slot: DataSlot,
    /// Shard role or buffer reference.
    pub role: T,
}

impl<T> DataShard<T> {
    /// Pair `slot` with `role`.
    #[inline]
    pub const fn new(slot: DataSlot, role: T) -> Self {
        Self { slot, role }
    }
}

/// Participation role of a shard in [`ParityCode::solve`].
#[derive(Debug, Default)]
pub enum ShardRole<'a> {
    /// Surviving shard read as input.
    Input(&'a [u8]),
    /// Missing shard reconstructed/encoded directly into this output buffer.
    Output(&'a mut [u8]),
    /// Shard omitted from this solve (unconfigured parity, missing data not
    /// needed as output, or unneeded healthy parity).
    #[default]
    Absent,
}

/// Request descriptor for [`ParityCode::solve`].
///
/// Separate `'d` and `'p` lifetimes prevent `&mut` invariance from requiring
/// data and parity buffer borrows to have identical lifetimes.
#[derive(Debug)]
pub struct SolveRequest<'a, 'd, 'p> {
    /// Exact configured data slots (in any order) with their roles.
    pub data: &'a mut [DataShard<ShardRole<'d>>],
    /// Parity roles indexed by [`ParityKind`] (`Absent` for unconfigured or
    /// omitted parity disks).
    pub parity: Parities<ShardRole<'p>>,
}

/// Request descriptor for [`ParityCode::verify`].
#[derive(Debug, Clone, Copy)]
pub struct VerifyRequest<'a, 'b> {
    /// Exact configured data slots (in any order); `None` marks a missing
    /// data shard recovered implicitly during degraded verification.
    pub data: &'a [DataShard<Option<&'b [u8]>>],
    /// Available healthy parity buffers (`None` for missing or unconfigured
    /// parity disks). At least `missing_data + 1` parity shards must be `Some`.
    pub parity: Parities<Option<&'b [u8]>>,
}

/// Request descriptor for [`ParityCode::update`].
#[derive(Debug)]
pub struct UpdateRequest<'a> {
    /// Data slot being overwritten.
    pub slot: DataSlot,
    /// Previous data bytes (never mutated).
    pub old: &'a [u8],
    /// New data bytes.
    pub new: &'a [u8],
    /// Parity buffers updated in place with `gf_coeff(kind, slot) * (old ^ new)`.
    pub parity: Parities<Option<&'a mut [u8]>>,
}

/// Why a [`ParityCode`] construction or operation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParityError {
    /// `data_slots` was empty / `num_data` was zero.
    NoDataDisks,
    /// `parity_kinds` was empty / `num_parity` was zero.
    NoParityDisks,
    /// The `(num_data, num_parity)` combination exceeds engine bounds
    /// (`1..=255` data, `1..=3` parity).
    UnsupportedShardCount {
        /// Requested number of data shards.
        num_data: usize,
        /// Requested number of parity shards.
        num_parity: usize,
    },
    /// A data slot index exceeded [`MAX_DATA_SLOT`] (`254`).
    InvalidDataSlot {
        /// The offending slot.
        slot: u8,
    },
    /// A parity slot index exceeded `2`.
    InvalidParitySlot {
        /// The offending slot.
        slot: u8,
    },
    /// Two data disks were assigned the same [`DataSlot`].
    DuplicateDataSlot {
        /// The duplicated slot.
        slot: DataSlot,
    },
    /// Two parity disks were assigned the same [`ParityKind`].
    DuplicateParityKind {
        /// The duplicated parity kind.
        kind: ParityKind,
    },
    /// A data slot was supplied that is not part of this [`ParityCode`] topology.
    UnknownDataSlot {
        /// The unexpected data slot.
        slot: DataSlot,
    },
    /// A parity kind was supplied that is not part of this [`ParityCode`] topology.
    UnknownParityKind {
        /// The unexpected parity kind.
        kind: ParityKind,
    },
    /// The supplied data shards do not cover the exact configured data topology.
    IncompleteDataSet,
    /// A shard buffer had length zero.
    EmptyShard,
    /// Shards of differing lengths were supplied to one call.
    MismatchedShardLen {
        /// The length inferred for the call.
        expected: usize,
        /// The length that did not match.
        got: usize,
    },
    /// [`ParityCode::solve`] was called with zero [`ShardRole::Output`] shards.
    NoOutputShards,
    /// Fewer healthy input parity shards were supplied than required.
    InsufficientParity {
        /// Minimum input parity shards required.
        needed: usize,
        /// Input parity shards actually supplied.
        present: usize,
    },
    /// An internal invariant was violated (should be unreachable). The string
    /// pinpoints the site.
    Internal(&'static str),
}

impl fmt::Display for ParityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDataDisks => write!(f, "parity code needs at least one data shard"),
            Self::NoParityDisks => write!(f, "parity code needs at least one parity shard"),
            Self::UnsupportedShardCount {
                num_data,
                num_parity,
            } => write!(
                f,
                "unsupported shard count: {num_data} data + {num_parity} parity"
            ),
            Self::InvalidDataSlot { slot } => {
                write!(f, "invalid data slot {slot} (must be <= {MAX_DATA_SLOT})")
            }
            Self::InvalidParitySlot { slot } => {
                write!(f, "invalid parity slot {slot} (must be <= {PARITY_SLOT_R})")
            }
            Self::DuplicateDataSlot { slot } => write!(f, "duplicate data slot {slot}"),
            Self::DuplicateParityKind { kind } => write!(f, "duplicate parity kind {kind}"),
            Self::UnknownDataSlot { slot } => write!(f, "unknown data slot {slot}"),
            Self::UnknownParityKind { kind } => write!(f, "unknown parity kind {kind}"),
            Self::IncompleteDataSet => {
                write!(f, "supplied data shards do not cover configured topology")
            }
            Self::EmptyShard => write!(f, "shard length must be non-zero"),
            Self::MismatchedShardLen { expected, got } => {
                write!(f, "mismatched shard length: expected {expected}, got {got}")
            }
            Self::NoOutputShards => write!(f, "solve requires at least one output shard"),
            Self::InsufficientParity { needed, present } => {
                write!(
                    f,
                    "insufficient parity shards: need {needed}, have {present}"
                )
            }
            Self::Internal(s) => write!(f, "internal parity error: {s}"),
        }
    }
}

impl std::error::Error for ParityError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_identifier_helpers_and_conversions() {
        assert_eq!(DataSlot::ZERO.get(), 0);
        let slot = DataSlot::new(7).unwrap();
        assert_eq!(slot.get(), 7);
        assert_eq!(DataSlot::try_from(7), Ok(slot));
        assert_eq!(u8::from(slot), 7);
        assert_eq!(slot.to_string(), "data[7]");
        assert_eq!(
            DataSlot::try_from(255),
            Err(ParityError::InvalidDataSlot { slot: 255 })
        );

        assert_eq!(
            ParityKind::ALL,
            [ParityKind::P, ParityKind::Q, ParityKind::R]
        );
        for (raw, kind, name) in [
            (0u8, ParityKind::P, "P"),
            (1u8, ParityKind::Q, "Q"),
            (2u8, ParityKind::R, "R"),
        ] {
            assert_eq!(ParityKind::from_u8(raw), Some(kind));
            assert_eq!(ParityKind::try_from(raw), Ok(kind));
            assert_eq!(u8::from(kind), raw);
            assert_eq!(kind.name(), name);
            assert_eq!(kind.to_string(), name);
        }
        assert_eq!(ParityKind::from_u8(3), None);
        assert_eq!(
            ParityKind::try_from(3),
            Err(ParityError::InvalidParitySlot { slot: 3 })
        );

        let mut p = Parities::from_fn(|k| k.name()).with(ParityKind::Q, "q2");
        assert_eq!(p[ParityKind::P], "P");
        assert_eq!(p[ParityKind::Q], "q2");
        assert_eq!(p[ParityKind::R], "R");
        p[ParityKind::R] = "r2";
        assert_eq!(*p.get(ParityKind::R), "r2");
        let collected: Vec<_> = p.iter().map(|(k, &v)| (k, v)).collect();
        assert_eq!(
            collected,
            vec![
                (ParityKind::P, "P"),
                (ParityKind::Q, "q2"),
                (ParityKind::R, "r2")
            ]
        );
        for (k, v) in p.iter_mut() {
            if k == ParityKind::P {
                *v = "p2";
            }
        }
        assert_eq!(p.p, "p2");

        let collected_par: Parities<&str> = [(ParityKind::Q, "q_only"), (ParityKind::R, "r_only")]
            .into_iter()
            .collect();
        assert_eq!(collected_par.p, "");
        assert_eq!(collected_par.q, "q_only");
        assert_eq!(collected_par.r, "r_only");

        let ds = DataShard::new(slot, ShardRole::Absent);
        assert_eq!(ds.slot, slot);
        assert!(matches!(ds.role, ShardRole::Absent));
        assert!(matches!(ShardRole::default(), ShardRole::Absent));
    }

    #[test]
    fn parity_error_display_covers_all_variants() {
        let slot = DataSlot::new(2).unwrap();
        let cases = [
            (
                ParityError::NoDataDisks,
                "parity code needs at least one data shard",
            ),
            (
                ParityError::NoParityDisks,
                "parity code needs at least one parity shard",
            ),
            (
                ParityError::UnsupportedShardCount {
                    num_data: 300,
                    num_parity: 4,
                },
                "unsupported shard count: 300 data + 4 parity",
            ),
            (
                ParityError::InvalidDataSlot { slot: 255 },
                "invalid data slot 255 (must be <= 254)",
            ),
            (
                ParityError::InvalidParitySlot { slot: 9 },
                "invalid parity slot 9 (must be <= 2)",
            ),
            (
                ParityError::DuplicateDataSlot { slot },
                "duplicate data slot data[2]",
            ),
            (
                ParityError::DuplicateParityKind {
                    kind: ParityKind::Q,
                },
                "duplicate parity kind Q",
            ),
            (
                ParityError::UnknownDataSlot { slot },
                "unknown data slot data[2]",
            ),
            (
                ParityError::UnknownParityKind {
                    kind: ParityKind::R,
                },
                "unknown parity kind R",
            ),
            (
                ParityError::IncompleteDataSet,
                "supplied data shards do not cover configured topology",
            ),
            (ParityError::EmptyShard, "shard length must be non-zero"),
            (
                ParityError::MismatchedShardLen {
                    expected: 16,
                    got: 8,
                },
                "mismatched shard length: expected 16, got 8",
            ),
            (
                ParityError::NoOutputShards,
                "solve requires at least one output shard",
            ),
            (
                ParityError::InsufficientParity {
                    needed: 2,
                    present: 1,
                },
                "insufficient parity shards: need 2, have 1",
            ),
            (ParityError::Internal("boom"), "internal parity error: boom"),
        ];
        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
        }
    }
}
