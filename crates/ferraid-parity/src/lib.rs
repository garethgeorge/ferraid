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
//! Every [`ParityCode`] method associates buffers explicitly with typed
//! [`DataSlot`], [`ParityKind`], or [`ShardId`] tags ([`DataShard`],
//! [`ParityShard`], [`ParityShardMut`], [`Shard`], [`ShardMut`]), accepting
//! slices in any order and validating exact membership against the configured
//! topology with zero steady-state heap allocations.
//!
//! Vector inner loops use `fearless_simd` for portable runtime SIMD dispatch
//! (AVX-512 / AVX2 / SSE4.2 / NEON / WASM / scalar fallback) with zero
//! `unsafe`. Note that on x86 targets with only baseline SSE2 (without
//! SSSE3/AVX2), `fearless_simd` implements `swizzle_dyn_within_blocks` via a
//! scalar byte-lookup fallback.

use std::fmt;

mod codec;
mod gf256;
mod simd;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
mod readme_doctests {}

pub use codec::ParityCode;
pub use simd::xor_into;

/// Maximum number of parity shards supported (`P`, `Q`, `R`).
pub const MAX_PARITY: usize = 3;

/// Maximum 0-based data slot index (`0..=254`). Slot `255` is rejected because
/// `2^255 == 2^0 == 1` in `GF(2^8)`.
pub const MAX_DATA_SLOT: u8 = 254;

/// Maximum number of data disks supported (`255`, corresponding to slots
/// `0..=254`).
pub const MAX_DATA_DISKS: usize = 255;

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

/// Identifies a shard within the array by its typed data slot or parity kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShardId {
    /// Data shard at [`DataSlot`].
    Data(DataSlot),
    /// Parity shard of [`ParityKind`].
    Parity(ParityKind),
}

impl From<DataSlot> for ShardId {
    fn from(slot: DataSlot) -> Self {
        Self::Data(slot)
    }
}

impl From<ParityKind> for ShardId {
    fn from(kind: ParityKind) -> Self {
        Self::Parity(kind)
    }
}

impl fmt::Display for ShardId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Data(slot) => write!(f, "{slot}"),
            Self::Parity(kind) => write!(f, "parity[{kind}]"),
        }
    }
}

/// Immutable data shard buffer paired with its [`DataSlot`].
#[derive(Debug, Clone, Copy)]
pub struct DataShard<'a> {
    /// Configured `GF(2^8)` data slot.
    pub slot: DataSlot,
    /// Shard byte slice.
    pub bytes: &'a [u8],
}

impl<'a> DataShard<'a> {
    /// Pair `slot` with `bytes`.
    pub const fn new(slot: DataSlot, bytes: &'a [u8]) -> Self {
        Self { slot, bytes }
    }
}

/// Immutable parity shard buffer paired with its [`ParityKind`].
#[derive(Debug, Clone, Copy)]
pub struct ParityShard<'a> {
    /// Parity syndrome role (`P`, `Q`, or `R`).
    pub kind: ParityKind,
    /// Shard byte slice.
    pub bytes: &'a [u8],
}

impl<'a> ParityShard<'a> {
    /// Pair `kind` with `bytes`.
    pub const fn new(kind: ParityKind, bytes: &'a [u8]) -> Self {
        Self { kind, bytes }
    }
}

/// Mutable parity shard buffer paired with its [`ParityKind`].
#[derive(Debug)]
pub struct ParityShardMut<'a> {
    /// Parity syndrome role (`P`, `Q`, or `R`).
    pub kind: ParityKind,
    /// Mutable shard byte slice.
    pub bytes: &'a mut [u8],
}

impl<'a> ParityShardMut<'a> {
    /// Pair `kind` with mutable buffer `bytes`.
    pub fn new(kind: ParityKind, bytes: &'a mut [u8]) -> Self {
        Self { kind, bytes }
    }
}

/// Immutable shard buffer (data or parity) paired with its [`ShardId`].
#[derive(Debug, Clone, Copy)]
pub struct Shard<'a> {
    /// Shard identifier (`Data` or `Parity`).
    pub id: ShardId,
    /// Shard byte slice.
    pub bytes: &'a [u8],
}

impl<'a> Shard<'a> {
    /// Pair `id` with `bytes`.
    pub const fn new(id: ShardId, bytes: &'a [u8]) -> Self {
        Self { id, bytes }
    }

    /// Construct a data shard from `slot` and `bytes`.
    pub const fn data(slot: DataSlot, bytes: &'a [u8]) -> Self {
        Self {
            id: ShardId::Data(slot),
            bytes,
        }
    }

    /// Construct a parity shard from `kind` and `bytes`.
    pub const fn parity(kind: ParityKind, bytes: &'a [u8]) -> Self {
        Self {
            id: ShardId::Parity(kind),
            bytes,
        }
    }
}

/// Mutable shard buffer (data or parity) paired with its [`ShardId`].
#[derive(Debug)]
pub struct ShardMut<'a> {
    /// Shard identifier (`Data` or `Parity`).
    pub id: ShardId,
    /// Mutable shard byte slice.
    pub bytes: &'a mut [u8],
}

impl<'a> ShardMut<'a> {
    /// Pair `id` with mutable buffer `bytes`.
    pub fn new(id: ShardId, bytes: &'a mut [u8]) -> Self {
        Self { id, bytes }
    }

    /// Construct a mutable data shard from `slot` and `bytes`.
    pub fn data(slot: DataSlot, bytes: &'a mut [u8]) -> Self {
        Self {
            id: ShardId::Data(slot),
            bytes,
        }
    }

    /// Construct a mutable parity shard from `kind` and `bytes`.
    pub fn parity(kind: ParityKind, bytes: &'a mut [u8]) -> Self {
        Self {
            id: ShardId::Parity(kind),
            bytes,
        }
    }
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
    /// A shard id was supplied that is not part of this [`ParityCode`] topology.
    UnknownShard {
        /// The unexpected shard id.
        id: ShardId,
    },
    /// The same shard appeared more than once in the call arguments.
    DuplicateShard {
        /// The duplicated shard id.
        id: ShardId,
    },
    /// The supplied shards do not cover the exact configured topology.
    IncompleteShardSet,
    /// A shard length was zero.
    InvalidShardLen {
        /// The offending length.
        len: usize,
    },
    /// Shards of differing lengths were supplied to one call.
    MismatchedShardLen {
        /// The length inferred for the call.
        expected: usize,
        /// The length that did not match.
        got: usize,
    },
    /// More than `num_parity` shards are missing — beyond erasure tolerance.
    /// Reconstruction is refused; no data is fabricated.
    TooManyErasures {
        /// Configured `num_parity`.
        num_parity: usize,
        /// Number of shards requested for reconstruction.
        missing: usize,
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
            Self::UnknownShard { id } => write!(f, "unknown shard {id}"),
            Self::DuplicateShard { id } => write!(f, "duplicate shard {id}"),
            Self::IncompleteShardSet => {
                write!(f, "supplied shards do not cover configured topology")
            }
            Self::InvalidShardLen { len } => {
                write!(f, "invalid shard length {len} (must be non-zero)")
            }
            Self::MismatchedShardLen { expected, got } => {
                write!(f, "mismatched shard length: expected {expected}, got {got}")
            }
            Self::TooManyErasures {
                num_parity,
                missing,
            } => write!(
                f,
                "too many erasures: {missing} missing exceeds tolerance {num_parity}"
            ),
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

        let d_id = ShardId::from(slot);
        let p_id = ShardId::from(ParityKind::Q);
        assert_eq!(d_id, ShardId::Data(slot));
        assert_eq!(p_id, ShardId::Parity(ParityKind::Q));
        assert_eq!(d_id.to_string(), "data[7]");
        assert_eq!(p_id.to_string(), "parity[Q]");

        let mut buf = [0u8; 4];
        let ds = DataShard::new(slot, &buf);
        let ps = ParityShard::new(ParityKind::P, &buf);
        let sd = Shard::data(slot, &buf);
        let sp = Shard::parity(ParityKind::R, &buf);
        let sn = Shard::new(d_id, &buf);
        assert_eq!(
            (ds.slot, ps.kind, sd.id, sp.id, sn.id),
            (
                slot,
                ParityKind::P,
                d_id,
                ShardId::Parity(ParityKind::R),
                d_id
            )
        );
        let psm = ParityShardMut::new(ParityKind::Q, &mut buf);
        assert_eq!(psm.kind, ParityKind::Q);
        let sm_d = ShardMut::data(slot, &mut buf);
        assert_eq!(sm_d.id, d_id);
        let sm_p = ShardMut::parity(ParityKind::R, &mut buf);
        assert_eq!(sm_p.id, ShardId::Parity(ParityKind::R));
        let sm_n = ShardMut::new(p_id, &mut buf);
        assert_eq!(sm_n.id, p_id);
    }

    #[test]
    fn parity_error_display_covers_all_variants() {
        let slot = DataSlot::new(2).unwrap();
        let id = ShardId::Data(slot);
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
            (ParityError::UnknownShard { id }, "unknown shard data[2]"),
            (
                ParityError::DuplicateShard { id },
                "duplicate shard data[2]",
            ),
            (
                ParityError::IncompleteShardSet,
                "supplied shards do not cover configured topology",
            ),
            (
                ParityError::InvalidShardLen { len: 0 },
                "invalid shard length 0 (must be non-zero)",
            ),
            (
                ParityError::MismatchedShardLen {
                    expected: 16,
                    got: 8,
                },
                "mismatched shard length: expected 16, got 8",
            ),
            (
                ParityError::TooManyErasures {
                    num_parity: 2,
                    missing: 3,
                },
                "too many erasures: 3 missing exceeds tolerance 2",
            ),
            (ParityError::Internal("boom"), "internal parity error: boom"),
        ];
        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
        }
    }
}
