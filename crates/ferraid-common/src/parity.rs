//! The positional parity engine: XOR (P=1) and Reed-Solomon (P≥2) coding over
//! equal-length byte buffers.
//!
//! In the positional scheme parity byte X is a codeword over byte X of every
//! data disk, so the array is coded shard-wise: one "shard" is a same-length
//! byte buffer (in practice 4 KiB–64 KiB, always a multiple of 512) drawn from
//! the same byte range of each disk. [`ParityCode`] turns `N` data shards into
//! `P` parity shards and back.
//!
//! Three primitives matter for the write path:
//!
//! - [`ParityCode::encode`] — compute all `P` parity shards from `N` data
//!   shards (initial build, rebuild, scrub-repair).
//! - [`ParityCode::encode_delta`] — the read-modify-write primitive. Given
//!   `delta = old_data XOR new_data` for a single data shard, it produces the
//!   per-parity deltas, so `new_parity_j = old_parity_j XOR parity_delta_j`. A
//!   write to one disk therefore needs *no reads of the other data disks*. This
//!   is exact because Reed-Solomon encoding is linear with coefficients fixed
//!   by `(N, P)`: encoding the sparse input "zeros everywhere except `delta` at
//!   position i" yields exactly the parity deltas (see the `encode_is_linear`
//!   and `delta_equals_reencode` tests, which are the proof).
//! - [`ParityCode::reconstruct`] — erasure-recover up to `P` missing shards
//!   (data and/or parity, positions known — checksums are the erasure locators
//!   upstream) from the surviving shards.
//!
//! Dispatch between the XOR and Reed-Solomon implementations is static (an
//! internal `enum`, no `dyn`). The `reed-solomon-simd` encoder/decoder hold
//! working memory and are cached inside [`ParityCode`], reset only when the
//! shard size changes; the happy paths ([`ParityCode::encode`],
//! [`ParityCode::encode_delta`]) allocate no shard-sized buffers.

use std::fmt;

use reed_solomon_simd::{Error as RsError, ReedSolomonDecoder, ReedSolomonEncoder};

/// Placeholder shard size used to construct the cached Reed-Solomon
/// encoder/decoder before the real shard size is known. Must be even and
/// non-zero; reset to the actual size on first use.
const PLACEHOLDER_SHARD_BYTES: usize = 2;

/// Identifies a shard within the array: a data disk or a parity disk, by index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShardId {
    /// Data shard `index` in `0..num_data`.
    Data(usize),
    /// Parity shard `index` in `0..num_parity`.
    Parity(usize),
}

impl fmt::Display for ShardId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShardId::Data(i) => write!(f, "data[{i}]"),
            ShardId::Parity(j) => write!(f, "parity[{j}]"),
        }
    }
}

/// Why a [`ParityCode`] operation failed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParityError {
    /// `num_data` was zero.
    NoDataDisks,
    /// `num_parity` was zero.
    NoParityDisks,
    /// The `(num_data, num_parity)` combination is not supported by the
    /// Reed-Solomon backend.
    UnsupportedShardCount {
        /// Requested number of data shards.
        num_data: usize,
        /// Requested number of parity shards.
        num_parity: usize,
    },
    /// A shard length was zero or odd. Reed-Solomon (GF(2^16)) shards must be
    /// non-zero and even; ferraid enforces this on the XOR path too since all
    /// real shard sizes are multiples of 512.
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
    /// Wrong number of data shards supplied.
    WrongDataCount {
        /// Expected `num_data`.
        expected: usize,
        /// Number supplied.
        got: usize,
    },
    /// Wrong number of parity shards supplied.
    WrongParityCount {
        /// Expected `num_parity`.
        expected: usize,
        /// Number supplied.
        got: usize,
    },
    /// A data-shard index was `>= num_data`.
    DataIndexOutOfRange {
        /// The offending index.
        index: usize,
        /// Configured `num_data`.
        num_data: usize,
    },
    /// A [`ShardId`] index was out of range for its kind.
    ShardIndexOutOfRange {
        /// The offending id.
        id: ShardId,
    },
    /// The same shard appeared twice across the present/missing sets.
    DuplicateShard {
        /// The duplicated id.
        id: ShardId,
    },
    /// The present and missing shards do not partition all `N + P` shards
    /// exactly once each (every shard must be classified as surviving or
    /// missing).
    IncompleteShardSet,
    /// More than `num_parity` shards are missing — beyond erasure tolerance.
    /// Reconstruction is refused; no data is fabricated.
    TooManyErasures {
        /// Configured `num_parity`.
        num_parity: usize,
        /// Number of shards requested for reconstruction.
        missing: usize,
    },
    /// The Reed-Solomon backend returned an error.
    Backend(RsError),
    /// An internal invariant was violated (should be unreachable). The string
    /// pinpoints the site.
    Internal(&'static str),
}

impl fmt::Display for ParityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParityError::NoDataDisks => write!(f, "parity code needs at least one data shard"),
            ParityError::NoParityDisks => write!(f, "parity code needs at least one parity shard"),
            ParityError::UnsupportedShardCount {
                num_data,
                num_parity,
            } => write!(
                f,
                "unsupported shard count: {num_data} data + {num_parity} parity"
            ),
            ParityError::InvalidShardLen { len } => {
                write!(f, "invalid shard length {len} (must be non-zero and even)")
            }
            ParityError::MismatchedShardLen { expected, got } => {
                write!(f, "mismatched shard length: expected {expected}, got {got}")
            }
            ParityError::WrongDataCount { expected, got } => {
                write!(f, "wrong data shard count: expected {expected}, got {got}")
            }
            ParityError::WrongParityCount { expected, got } => {
                write!(
                    f,
                    "wrong parity shard count: expected {expected}, got {got}"
                )
            }
            ParityError::DataIndexOutOfRange { index, num_data } => {
                write!(f, "data index {index} out of range (num_data {num_data})")
            }
            ParityError::ShardIndexOutOfRange { id } => {
                write!(f, "shard {id} index out of range")
            }
            ParityError::DuplicateShard { id } => write!(f, "duplicate shard {id}"),
            ParityError::IncompleteShardSet => {
                write!(f, "present and missing shards do not cover all shards")
            }
            ParityError::TooManyErasures {
                num_parity,
                missing,
            } => write!(
                f,
                "too many erasures: {missing} missing exceeds tolerance {num_parity}"
            ),
            ParityError::Backend(e) => write!(f, "reed-solomon backend: {e}"),
            ParityError::Internal(s) => write!(f, "internal parity error: {s}"),
        }
    }
}

impl std::error::Error for ParityError {}

/// XOR `src` into `dst` in place: `dst[k] ^= src[k]`.
///
/// Also the primitive callers use to apply a parity delta onto old parity.
/// Panics if the slices differ in length.
pub fn xor_into(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len(), "xor_into length mismatch");
    // Word-at-a-time over the aligned body, byte-wise over the tail.
    let mut dchunks = dst.chunks_exact_mut(8);
    let mut schunks = src.chunks_exact(8);
    for (d, s) in dchunks.by_ref().zip(schunks.by_ref()) {
        let x =
            u64::from_ne_bytes(d.try_into().unwrap()) ^ u64::from_ne_bytes(s.try_into().unwrap());
        d.copy_from_slice(&x.to_ne_bytes());
    }
    for (d, s) in dchunks.into_remainder().iter_mut().zip(schunks.remainder()) {
        *d ^= *s;
    }
}

/// Internal static dispatch between the two coding implementations.
enum Coder {
    /// Single-parity XOR fast path (bypasses the Reed-Solomon backend).
    Xor,
    /// Reed-Solomon (P≥2) with cached backend working memory. Boxed because the
    /// backend working state is large relative to the XOR variant.
    Rs(Box<RsCoder>),
}

/// Reed-Solomon coder holding reusable backend state.
struct RsCoder {
    num_data: usize,
    num_parity: usize,
    /// Shard size the cached `encoder` is currently configured for.
    enc_bytes: usize,
    /// Shard size the cached `decoder` is currently configured for.
    dec_bytes: usize,
    encoder: ReedSolomonEncoder,
    decoder: ReedSolomonDecoder,
    /// All-zero scratch reused as the sparse-input padding for `encode_delta`.
    /// Only ever grown; contents stay zero.
    zero: Vec<u8>,
}

/// Reed-Solomon / XOR parity coder for `N` data + `P` parity shards.
///
/// Construct with [`ParityCode::new`]. `&mut self` methods are used because the
/// single-threaded coordinator owns the instance and the cached backend state
/// is mutated in place.
pub struct ParityCode {
    num_data: usize,
    num_parity: usize,
    coder: Coder,
    /// Reusable buffers for [`ParityCode::verify`] (recomputed parity).
    scratch: Vec<Vec<u8>>,
}

impl fmt::Debug for ParityCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mode = match self.coder {
            Coder::Xor => "xor",
            Coder::Rs(_) => "reed-solomon",
        };
        f.debug_struct("ParityCode")
            .field("num_data", &self.num_data)
            .field("num_parity", &self.num_parity)
            .field("mode", &mode)
            .finish()
    }
}

impl ParityCode {
    /// Build a coder for `num_data` data shards and `num_parity` parity shards.
    ///
    /// `num_parity == 1` selects the XOR fast path; `num_parity >= 2` selects
    /// the Reed-Solomon backend (and validates that `(num_data, num_parity)` is
    /// supported).
    pub fn new(num_data: usize, num_parity: usize) -> Result<Self, ParityError> {
        if num_data == 0 {
            return Err(ParityError::NoDataDisks);
        }
        if num_parity == 0 {
            return Err(ParityError::NoParityDisks);
        }

        let coder = if num_parity == 1 {
            Coder::Xor
        } else {
            if !ReedSolomonEncoder::supports(num_data, num_parity)
                || !ReedSolomonDecoder::supports(num_data, num_parity)
            {
                return Err(ParityError::UnsupportedShardCount {
                    num_data,
                    num_parity,
                });
            }
            // Build with a placeholder shard size; reset to the real size lazily.
            let encoder = ReedSolomonEncoder::new(num_data, num_parity, PLACEHOLDER_SHARD_BYTES)
                .map_err(ParityError::Backend)?;
            let decoder = ReedSolomonDecoder::new(num_data, num_parity, PLACEHOLDER_SHARD_BYTES)
                .map_err(ParityError::Backend)?;
            Coder::Rs(Box::new(RsCoder {
                num_data,
                num_parity,
                enc_bytes: PLACEHOLDER_SHARD_BYTES,
                dec_bytes: PLACEHOLDER_SHARD_BYTES,
                encoder,
                decoder,
                zero: Vec::new(),
            }))
        };

        Ok(Self {
            num_data,
            num_parity,
            coder,
            scratch: Vec::new(),
        })
    }

    /// Number of data shards.
    pub fn num_data(&self) -> usize {
        self.num_data
    }

    /// Number of parity shards.
    pub fn num_parity(&self) -> usize {
        self.num_parity
    }

    /// Whether this coder uses the XOR fast path (`num_parity == 1`).
    pub fn is_xor(&self) -> bool {
        matches!(self.coder, Coder::Xor)
    }

    /// Compute all `P` parity shards from the `N` data shards.
    ///
    /// `data` must hold exactly `num_data` shards and `parity_out` exactly
    /// `num_parity`; all shards must share one non-zero even length.
    pub fn encode(
        &mut self,
        data: &[&[u8]],
        parity_out: &mut [&mut [u8]],
    ) -> Result<(), ParityError> {
        if data.len() != self.num_data {
            return Err(ParityError::WrongDataCount {
                expected: self.num_data,
                got: data.len(),
            });
        }
        if parity_out.len() != self.num_parity {
            return Err(ParityError::WrongParityCount {
                expected: self.num_parity,
                got: parity_out.len(),
            });
        }
        let shard_bytes = data[0].len();
        validate_shard_len(shard_bytes)?;
        for d in data {
            check_len(d.len(), shard_bytes)?;
        }
        for p in parity_out.iter() {
            check_len(p.len(), shard_bytes)?;
        }

        match &mut self.coder {
            Coder::Xor => {
                let out = &mut *parity_out[0];
                out.copy_from_slice(data[0]);
                for d in &data[1..] {
                    xor_into(out, d);
                }
                Ok(())
            }
            Coder::Rs(rs) => rs.encode(data, parity_out, shard_bytes),
        }
    }

    /// Compute the per-parity deltas for a single-data-shard change.
    ///
    /// `delta = old_data XOR new_data` for data shard `data_index`. On return
    /// `new_parity_j == old_parity_j XOR parity_delta_out[j]`. No reads of the
    /// other data shards are required.
    pub fn encode_delta(
        &mut self,
        data_index: usize,
        delta: &[u8],
        parity_delta_out: &mut [&mut [u8]],
    ) -> Result<(), ParityError> {
        if data_index >= self.num_data {
            return Err(ParityError::DataIndexOutOfRange {
                index: data_index,
                num_data: self.num_data,
            });
        }
        if parity_delta_out.len() != self.num_parity {
            return Err(ParityError::WrongParityCount {
                expected: self.num_parity,
                got: parity_delta_out.len(),
            });
        }
        let shard_bytes = delta.len();
        validate_shard_len(shard_bytes)?;
        for p in parity_delta_out.iter() {
            check_len(p.len(), shard_bytes)?;
        }

        match &mut self.coder {
            Coder::Xor => {
                // Single parity is the XOR of all data, so its delta is exactly
                // the data delta.
                parity_delta_out[0].copy_from_slice(delta);
                Ok(())
            }
            Coder::Rs(rs) => rs.encode_delta(data_index, delta, parity_delta_out),
        }
    }

    /// Erasure-recover the shards named in `missing_out` from the surviving
    /// shards in `present`.
    ///
    /// `present` and `missing_out` must together partition all `N + P` shards
    /// exactly once each (present = survivors, missing = to reconstruct). At
    /// most `num_parity` shards may be missing. Missing data shards are decoded
    /// directly; missing parity shards are rebuilt by re-encoding the completed
    /// data set (the Reed-Solomon decoder restores originals only).
    pub fn reconstruct(
        &mut self,
        shard_len: usize,
        present: &[(ShardId, &[u8])],
        missing_out: &mut [(ShardId, &mut [u8])],
    ) -> Result<(), ParityError> {
        validate_shard_len(shard_len)?;
        for (_, s) in present {
            check_len(s.len(), shard_len)?;
        }
        for (_, b) in missing_out.iter() {
            check_len(b.len(), shard_len)?;
        }
        validate_partition(self.num_data, self.num_parity, present, missing_out)?;
        if missing_out.len() > self.num_parity {
            return Err(ParityError::TooManyErasures {
                num_parity: self.num_parity,
                missing: missing_out.len(),
            });
        }

        match &mut self.coder {
            Coder::Xor => {
                // With a complete partition and P=1 there is at most one missing
                // shard, and it equals the XOR of every present shard (whether
                // the missing shard is data or the parity).
                match missing_out {
                    [] => Ok(()),
                    [(_, out)] => {
                        let (first, rest) = present.split_first().ok_or(ParityError::Internal(
                            "xor reconstruct with no surviving shards",
                        ))?;
                        out.copy_from_slice(first.1);
                        for (_, s) in rest {
                            xor_into(out, s);
                        }
                        Ok(())
                    }
                    _ => Err(ParityError::TooManyErasures {
                        num_parity: 1,
                        missing: missing_out.len(),
                    }),
                }
            }
            Coder::Rs(rs) => rs.reconstruct(shard_len, present, missing_out),
        }
    }

    /// Re-encode `data` and compare against `parity`, returning `true` when they
    /// are consistent. Used by scrub. The comparison accumulates all byte
    /// differences before deciding, so it does not short-circuit on the first
    /// mismatch.
    pub fn verify(&mut self, data: &[&[u8]], parity: &[&[u8]]) -> Result<bool, ParityError> {
        if data.len() != self.num_data {
            return Err(ParityError::WrongDataCount {
                expected: self.num_data,
                got: data.len(),
            });
        }
        if parity.len() != self.num_parity {
            return Err(ParityError::WrongParityCount {
                expected: self.num_parity,
                got: parity.len(),
            });
        }
        let shard_bytes = data[0].len();
        validate_shard_len(shard_bytes)?;
        for d in data {
            check_len(d.len(), shard_bytes)?;
        }
        for p in parity {
            check_len(p.len(), shard_bytes)?;
        }

        // Recompute parity into owned scratch (taken out of self so `encode`
        // can borrow self mutably), compare, then put the scratch back.
        let mut scratch = std::mem::take(&mut self.scratch);
        if scratch.len() < self.num_parity {
            scratch.resize_with(self.num_parity, Vec::new);
        }
        for b in scratch.iter_mut().take(self.num_parity) {
            b.clear();
            b.resize(shard_bytes, 0);
        }

        let enc_res = {
            let mut outs: Vec<&mut [u8]> = scratch
                .iter_mut()
                .take(self.num_parity)
                .map(|b| b.as_mut_slice())
                .collect();
            self.encode(data, &mut outs)
        };

        let result = match enc_res {
            Ok(()) => {
                let mut acc = 0u8;
                for (recomp, given) in scratch.iter().take(self.num_parity).zip(parity.iter()) {
                    for (a, b) in recomp.iter().zip(given.iter()) {
                        acc |= a ^ b;
                    }
                }
                Ok(acc == 0)
            }
            Err(e) => Err(e),
        };

        self.scratch = scratch;
        result
    }
}

impl RsCoder {
    /// Configure the cached encoder for `shard_bytes`, resetting only on change.
    fn ensure_encoder(&mut self, shard_bytes: usize) -> Result<(), ParityError> {
        if self.enc_bytes != shard_bytes {
            self.encoder
                .reset(self.num_data, self.num_parity, shard_bytes)
                .map_err(ParityError::Backend)?;
            self.enc_bytes = shard_bytes;
        }
        Ok(())
    }

    /// Configure the cached decoder for `shard_bytes`, resetting only on change.
    fn ensure_decoder(&mut self, shard_bytes: usize) -> Result<(), ParityError> {
        if self.dec_bytes != shard_bytes {
            self.decoder
                .reset(self.num_data, self.num_parity, shard_bytes)
                .map_err(ParityError::Backend)?;
            self.dec_bytes = shard_bytes;
        }
        Ok(())
    }

    fn encode(
        &mut self,
        data: &[&[u8]],
        parity_out: &mut [&mut [u8]],
        shard_bytes: usize,
    ) -> Result<(), ParityError> {
        self.ensure_encoder(shard_bytes)?;
        for d in data {
            self.encoder
                .add_original_shard(d)
                .map_err(ParityError::Backend)?;
        }
        let result = self.encoder.encode().map_err(ParityError::Backend)?;
        for (j, out) in parity_out.iter_mut().enumerate() {
            let rec = result
                .recovery(j)
                .ok_or(ParityError::Internal("missing recovery shard from encode"))?;
            out.copy_from_slice(rec);
        }
        Ok(())
    }

    fn encode_delta(
        &mut self,
        data_index: usize,
        delta: &[u8],
        parity_delta_out: &mut [&mut [u8]],
    ) -> Result<(), ParityError> {
        let shard_bytes = delta.len();
        self.ensure_encoder(shard_bytes)?;
        if self.zero.len() < shard_bytes {
            self.zero.resize(shard_bytes, 0);
        }
        // Encode the sparse input (zeros everywhere except `delta` at
        // `data_index`); by RS linearity the recovery shards are the parity
        // deltas. `add_original_shard` copies immediately, so one shared zero
        // buffer serves all padding positions. `encoder` and `zero` are
        // disjoint fields, so both borrows coexist.
        for i in 0..self.num_data {
            if i == data_index {
                self.encoder
                    .add_original_shard(delta)
                    .map_err(ParityError::Backend)?;
            } else {
                self.encoder
                    .add_original_shard(&self.zero[..shard_bytes])
                    .map_err(ParityError::Backend)?;
            }
        }
        let result = self.encoder.encode().map_err(ParityError::Backend)?;
        for (j, out) in parity_delta_out.iter_mut().enumerate() {
            let rec = result
                .recovery(j)
                .ok_or(ParityError::Internal("missing recovery shard from delta"))?;
            out.copy_from_slice(rec);
        }
        Ok(())
    }

    fn reconstruct(
        &mut self,
        shard_len: usize,
        present: &[(ShardId, &[u8])],
        missing_out: &mut [(ShardId, &mut [u8])],
    ) -> Result<(), ParityError> {
        let num_data = self.num_data;

        let has_missing_data = missing_out
            .iter()
            .any(|(id, _)| matches!(id, ShardId::Data(_)));
        let has_missing_parity = missing_out
            .iter()
            .any(|(id, _)| matches!(id, ShardId::Parity(_)));

        // Map each data index to its surviving slice (if present).
        let mut present_data: Vec<Option<&[u8]>> = vec![None; num_data];
        for (id, s) in present {
            if let ShardId::Data(i) = id {
                present_data[*i] = Some(*s);
            }
        }

        // Step 1: restore missing *data* shards via the decoder (it only
        // restores originals). Fill them straight into the caller's buffers.
        if has_missing_data {
            self.ensure_decoder(shard_len)?;
            for (id, s) in present {
                match id {
                    ShardId::Data(i) => self
                        .decoder
                        .add_original_shard(*i, *s)
                        .map_err(ParityError::Backend)?,
                    ShardId::Parity(j) => self
                        .decoder
                        .add_recovery_shard(*j, *s)
                        .map_err(ParityError::Backend)?,
                }
            }
            let result = self.decoder.decode().map_err(ParityError::Backend)?;
            for (id, buf) in missing_out.iter_mut() {
                if let ShardId::Data(i) = id {
                    let restored = result.restored_original(*i).ok_or(ParityError::Internal(
                        "decoder did not restore requested data shard",
                    ))?;
                    buf.copy_from_slice(restored);
                }
            }
            // `result` (borrowing the decoder) is dropped here, freeing the
            // decoder for later reuse and releasing the borrow.
        }

        // Step 2: rebuild missing *parity* shards by re-encoding the now-complete
        // data set (present survivors + shards just reconstructed in step 1).
        if has_missing_parity {
            // Map data index -> its slot in `missing_out` (for reconstructed data).
            let mut missing_slot: Vec<Option<usize>> = vec![None; num_data];
            for (k, (id, _)) in missing_out.iter().enumerate() {
                if let ShardId::Data(i) = id {
                    missing_slot[*i] = Some(k);
                }
            }

            self.ensure_encoder(shard_len)?;
            // Add all N data shards in index order. Each `add_original_shard`
            // copies immediately, so the transient immutable borrow of
            // `missing_out` ends before the next iteration.
            for i in 0..num_data {
                let slice: &[u8] = match present_data[i] {
                    Some(s) => s,
                    None => {
                        let k = missing_slot[i].ok_or(ParityError::Internal(
                            "data shard neither present nor reconstructed",
                        ))?;
                        &missing_out[k].1[..]
                    }
                };
                self.encoder
                    .add_original_shard(slice)
                    .map_err(ParityError::Backend)?;
            }
            let result = self.encoder.encode().map_err(ParityError::Backend)?;
            for (id, buf) in missing_out.iter_mut() {
                if let ShardId::Parity(j) = id {
                    let rec = result.recovery(*j).ok_or(ParityError::Internal(
                        "missing recovery shard during parity rebuild",
                    ))?;
                    buf.copy_from_slice(rec);
                }
            }
        }

        Ok(())
    }
}

/// A shard length is valid iff it is non-zero and even (GF(2^16) requirement,
/// enforced uniformly).
fn validate_shard_len(len: usize) -> Result<(), ParityError> {
    if len == 0 || !len.is_multiple_of(2) {
        Err(ParityError::InvalidShardLen { len })
    } else {
        Ok(())
    }
}

/// Check `got` matches the call's inferred `expected` length.
fn check_len(got: usize, expected: usize) -> Result<(), ParityError> {
    if got != expected {
        Err(ParityError::MismatchedShardLen { expected, got })
    } else {
        Ok(())
    }
}

/// Mark `id` seen in the appropriate bitmap, erroring on out-of-range or
/// duplicate ids.
fn mark_seen(
    id: &ShardId,
    seen_data: &mut [bool],
    seen_parity: &mut [bool],
) -> Result<(), ParityError> {
    match *id {
        ShardId::Data(i) => {
            if i >= seen_data.len() {
                return Err(ParityError::ShardIndexOutOfRange { id: *id });
            }
            if seen_data[i] {
                return Err(ParityError::DuplicateShard { id: *id });
            }
            seen_data[i] = true;
        }
        ShardId::Parity(j) => {
            if j >= seen_parity.len() {
                return Err(ParityError::ShardIndexOutOfRange { id: *id });
            }
            if seen_parity[j] {
                return Err(ParityError::DuplicateShard { id: *id });
            }
            seen_parity[j] = true;
        }
    }
    Ok(())
}

/// Verify that `present` and `missing_out` together cover every one of the
/// `num_data + num_parity` shards exactly once.
fn validate_partition(
    num_data: usize,
    num_parity: usize,
    present: &[(ShardId, &[u8])],
    missing_out: &[(ShardId, &mut [u8])],
) -> Result<(), ParityError> {
    let mut seen_data = vec![false; num_data];
    let mut seen_parity = vec![false; num_parity];
    for (id, _) in present {
        mark_seen(id, &mut seen_data, &mut seen_parity)?;
    }
    for (id, _) in missing_out.iter() {
        mark_seen(id, &mut seen_data, &mut seen_parity)?;
    }
    if seen_data.iter().all(|&x| x) && seen_parity.iter().all(|&x| x) {
        Ok(())
    } else {
        Err(ParityError::IncompleteShardSet)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use rand::rngs::StdRng;
    use rand::seq::SliceRandom;
    use rand::{RngCore, SeedableRng};

    // Even shard lengths: the three canonical sizes plus a few odd-ish even
    // values that are not powers of two.
    const LENS: &[usize] = &[512, 4096, 65536, 1022, 2050, 4094];

    fn gen_data(num: usize, len: usize, seed: u64) -> Vec<Vec<u8>> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..num)
            .map(|_| {
                let mut v = vec![0u8; len];
                rng.fill_bytes(&mut v);
                v
            })
            .collect()
    }

    fn xor_vec(a: &[u8], b: &[u8]) -> Vec<u8> {
        a.iter().zip(b).map(|(x, y)| x ^ y).collect()
    }

    fn encode_all(pc: &mut ParityCode, data: &[Vec<u8>], len: usize) -> Vec<Vec<u8>> {
        let mut parity: Vec<Vec<u8>> = (0..pc.num_parity()).map(|_| vec![0u8; len]).collect();
        {
            let data_refs: Vec<&[u8]> = data.iter().map(|v| v.as_slice()).collect();
            let mut par_refs: Vec<&mut [u8]> =
                parity.iter_mut().map(|v| v.as_mut_slice()).collect();
            pc.encode(&data_refs, &mut par_refs).unwrap();
        }
        parity
    }

    fn delta_encode(pc: &mut ParityCode, idx: usize, delta: &[u8], len: usize) -> Vec<Vec<u8>> {
        let mut pd: Vec<Vec<u8>> = (0..pc.num_parity()).map(|_| vec![0u8; len]).collect();
        {
            let mut refs: Vec<&mut [u8]> = pd.iter_mut().map(|v| v.as_mut_slice()).collect();
            pc.encode_delta(idx, delta, &mut refs).unwrap();
        }
        pd
    }

    fn id_of(k: usize, num_data: usize) -> ShardId {
        if k < num_data {
            ShardId::Data(k)
        } else {
            ShardId::Parity(k - num_data)
        }
    }

    // ---- unit tests ------------------------------------------------------

    #[test]
    fn xor_into_matches_naive() {
        let mut rng = StdRng::seed_from_u64(7);
        for &len in &[1usize, 2, 7, 8, 9, 15, 16, 4096] {
            let mut a = vec![0u8; len];
            let mut b = vec![0u8; len];
            rng.fill_bytes(&mut a);
            rng.fill_bytes(&mut b);
            let naive: Vec<u8> = a.iter().zip(&b).map(|(x, y)| x ^ y).collect();
            xor_into(&mut a, &b);
            assert_eq!(a, naive);
        }
    }

    #[test]
    fn xor_encode_is_fold_xor() {
        let mut pc = ParityCode::new(4, 1).unwrap();
        assert!(pc.is_xor());
        let data = gen_data(4, 4096, 1);
        let parity = encode_all(&mut pc, &data, 4096);
        let mut expected = data[0].clone();
        for d in &data[1..] {
            xor_into(&mut expected, d);
        }
        assert_eq!(parity[0], expected);
    }

    #[test]
    fn new_rejects_degenerate_counts() {
        assert_eq!(ParityCode::new(0, 1).unwrap_err(), ParityError::NoDataDisks);
        assert_eq!(
            ParityCode::new(3, 0).unwrap_err(),
            ParityError::NoParityDisks
        );
    }

    #[test]
    fn invalid_shard_len_errors() {
        // odd length, both paths
        for np in [1usize, 2] {
            let mut pc = ParityCode::new(2, np).unwrap();
            let a = vec![0u8; 4095];
            let b = vec![0u8; 4095];
            let data: Vec<&[u8]> = vec![&a, &b];
            let mut pout: Vec<Vec<u8>> = (0..np).map(|_| vec![0u8; 4095]).collect();
            let mut prefs: Vec<&mut [u8]> = pout.iter_mut().map(|v| v.as_mut_slice()).collect();
            assert_eq!(
                pc.encode(&data, &mut prefs).unwrap_err(),
                ParityError::InvalidShardLen { len: 4095 }
            );
        }
    }

    #[test]
    fn zero_shard_len_errors() {
        let mut pc = ParityCode::new(2, 2).unwrap();
        let a: Vec<u8> = Vec::new();
        let b: Vec<u8> = Vec::new();
        let data: Vec<&[u8]> = vec![&a, &b];
        let mut p0: Vec<u8> = Vec::new();
        let mut p1: Vec<u8> = Vec::new();
        let mut prefs: Vec<&mut [u8]> = vec![&mut p0, &mut p1];
        assert_eq!(
            pc.encode(&data, &mut prefs).unwrap_err(),
            ParityError::InvalidShardLen { len: 0 }
        );
    }

    #[test]
    fn mismatched_shard_len_errors() {
        let mut pc = ParityCode::new(2, 1).unwrap();
        let a = vec![0u8; 512];
        let b = vec![0u8; 510];
        let data: Vec<&[u8]> = vec![&a, &b];
        let mut p = vec![0u8; 512];
        let mut prefs: Vec<&mut [u8]> = vec![&mut p];
        assert_eq!(
            pc.encode(&data, &mut prefs).unwrap_err(),
            ParityError::MismatchedShardLen {
                expected: 512,
                got: 510
            }
        );
    }

    #[test]
    fn wrong_shard_counts_error() {
        let mut pc = ParityCode::new(3, 2).unwrap();
        let a = vec![0u8; 512];
        let data: Vec<&[u8]> = vec![&a, &a]; // only 2, need 3
        let mut pout: Vec<Vec<u8>> = (0..2).map(|_| vec![0u8; 512]).collect();
        let mut prefs: Vec<&mut [u8]> = pout.iter_mut().map(|v| v.as_mut_slice()).collect();
        assert_eq!(
            pc.encode(&data, &mut prefs).unwrap_err(),
            ParityError::WrongDataCount {
                expected: 3,
                got: 2
            }
        );
    }

    #[test]
    fn verify_detects_consistency() {
        let mut pc = ParityCode::new(3, 2).unwrap();
        let data = gen_data(3, 4096, 11);
        let parity = encode_all(&mut pc, &data, 4096);
        {
            let dr: Vec<&[u8]> = data.iter().map(|v| v.as_slice()).collect();
            let pr: Vec<&[u8]> = parity.iter().map(|v| v.as_slice()).collect();
            assert!(pc.verify(&dr, &pr).unwrap());
        }
        // corrupt one parity byte
        let mut bad = parity.clone();
        bad[1][17] ^= 0xFF;
        {
            let dr: Vec<&[u8]> = data.iter().map(|v| v.as_slice()).collect();
            let pr: Vec<&[u8]> = bad.iter().map(|v| v.as_slice()).collect();
            assert!(!pc.verify(&dr, &pr).unwrap());
        }
    }

    /// Empirically pin the Reed-Solomon backend's shard-size and count
    /// constraints that `ParityCode` surfaces.
    #[test]
    fn rs_backend_constraints_pinned() {
        // Shard bytes must be non-zero and even.
        assert!(matches!(
            ReedSolomonEncoder::new(2, 2, 3),
            Err(RsError::InvalidShardSize { shard_bytes: 3 })
        ));
        assert!(matches!(
            ReedSolomonEncoder::new(2, 2, 0),
            Err(RsError::InvalidShardSize { shard_bytes: 0 })
        ));
        assert!(ReedSolomonEncoder::new(2, 2, 2).is_ok());
        // Our whole (N, P) working range is supported.
        for nd in 1..=6 {
            for np in 2..=3 {
                assert!(ReedSolomonEncoder::supports(nd, np));
                assert!(ReedSolomonDecoder::supports(nd, np));
            }
        }
    }

    // ---- property tests --------------------------------------------------

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        /// Full roundtrip across both paths: encode, erase any ≤P subset of
        /// shards (mixing data + parity), reconstruct, compare byte-identical.
        #[test]
        fn roundtrip(
            num_data in 1usize..=6,
            num_parity in 1usize..=3,
            len_idx in 0usize..LENS.len(),
            data_seed in any::<u64>(),
            erase_seed in any::<u64>(),
            erase_req in 0usize..=3,
        ) {
            let len = LENS[len_idx];
            let erase_count = erase_req.min(num_parity);
            let total = num_data + num_parity;

            let mut pc = ParityCode::new(num_data, num_parity).unwrap();
            let data = gen_data(num_data, len, data_seed);
            let parity = encode_all(&mut pc, &data, len);

            // Owned copy of every shard, indexed 0..total.
            let mut shards: Vec<Vec<u8>> = Vec::with_capacity(total);
            shards.extend(data.iter().cloned());
            shards.extend(parity.iter().cloned());

            // Pick which positions to erase.
            let mut positions: Vec<usize> = (0..total).collect();
            let mut rng = StdRng::seed_from_u64(erase_seed);
            positions.shuffle(&mut rng);
            let erased: std::collections::HashSet<usize> =
                positions.into_iter().take(erase_count).collect();

            let present: Vec<(ShardId, &[u8])> = (0..total)
                .filter(|k| !erased.contains(k))
                .map(|k| (id_of(k, num_data), shards[k].as_slice()))
                .collect();

            let mut out_bufs: Vec<(ShardId, Vec<u8>)> = erased
                .iter()
                .map(|&k| (id_of(k, num_data), vec![0u8; len]))
                .collect();

            {
                let mut missing: Vec<(ShardId, &mut [u8])> = out_bufs
                    .iter_mut()
                    .map(|(id, b)| (*id, b.as_mut_slice()))
                    .collect();
                pc.reconstruct(len, &present, &mut missing).unwrap();
            }

            for (id, buf) in &out_bufs {
                let k = match id {
                    ShardId::Data(i) => *i,
                    ShardId::Parity(j) => num_data + *j,
                };
                prop_assert_eq!(buf, &shards[k]);
            }
        }

        /// The RS encode is linear over XOR: `E(a) ^ E(b) == E(a ^ b)`. This is
        /// the correctness foundation of the sparse-delta trick.
        #[test]
        fn encode_is_linear(
            num_data in 1usize..=6,
            num_parity in 2usize..=3,
            len_idx in 0usize..LENS.len(),
            seed_a in any::<u64>(),
            seed_b in any::<u64>(),
        ) {
            let len = LENS[len_idx];
            let mut pc = ParityCode::new(num_data, num_parity).unwrap();
            let a = gen_data(num_data, len, seed_a);
            let b = gen_data(num_data, len, seed_b);
            let pa = encode_all(&mut pc, &a, len);
            let pb = encode_all(&mut pc, &b, len);
            let axorb: Vec<Vec<u8>> =
                a.iter().zip(&b).map(|(x, y)| xor_vec(x, y)).collect();
            let pab = encode_all(&mut pc, &axorb, len);
            for j in 0..num_parity {
                prop_assert_eq!(xor_vec(&pa[j], &pb[j]), pab[j].clone());
            }
        }

        /// `old_parity ^ encode_delta(delta)` equals a full re-encode of the
        /// new data, on both XOR and RS paths.
        #[test]
        fn delta_equals_reencode(
            num_data in 1usize..=6,
            num_parity in 1usize..=3,
            len_idx in 0usize..LENS.len(),
            data_seed in any::<u64>(),
            noise_seed in any::<u64>(),
            idx_pick in any::<u64>(),
        ) {
            let len = LENS[len_idx];
            let mut pc = ParityCode::new(num_data, num_parity).unwrap();
            let data = gen_data(num_data, len, data_seed);
            let old_parity = encode_all(&mut pc, &data, len);

            let i = (idx_pick as usize) % num_data;
            let noise = gen_data(1, len, noise_seed).remove(0);
            let new_shard = xor_vec(&data[i], &noise);
            let delta = xor_vec(&data[i], &new_shard);

            let pdelta = delta_encode(&mut pc, i, &delta, len);

            let mut new_data = data.clone();
            new_data[i] = new_shard;
            let full = encode_all(&mut pc, &new_data, len);

            for j in 0..num_parity {
                prop_assert_eq!(xor_vec(&old_parity[j], &pdelta[j]), full[j].clone());
            }
        }

        /// Two sequential single-shard updates applied via deltas equal a full
        /// re-encode of the final state.
        #[test]
        fn multi_delta_composition(
            num_data in 2usize..=6,
            num_parity in 1usize..=3,
            len_idx in 0usize..LENS.len(),
            data_seed in any::<u64>(),
            n1 in any::<u64>(),
            n2 in any::<u64>(),
            pick in any::<u64>(),
        ) {
            let len = LENS[len_idx];
            let mut pc = ParityCode::new(num_data, num_parity).unwrap();
            let data0 = gen_data(num_data, len, data_seed);
            let parity0 = encode_all(&mut pc, &data0, len);

            let a = (pick as usize) % num_data;
            let b = ((pick >> 8) as usize) % num_data;

            // update a
            let sa = xor_vec(&data0[a], &gen_data(1, len, n1).remove(0));
            let da = xor_vec(&data0[a], &sa);
            let pd_a = delta_encode(&mut pc, a, &da, len);
            let mut data1 = data0.clone();
            data1[a] = sa;
            let parity1: Vec<Vec<u8>> = (0..num_parity)
                .map(|j| xor_vec(&parity0[j], &pd_a[j]))
                .collect();

            // update b
            let sb = xor_vec(&data1[b], &gen_data(1, len, n2).remove(0));
            let db = xor_vec(&data1[b], &sb);
            let pd_b = delta_encode(&mut pc, b, &db, len);
            let mut data2 = data1.clone();
            data2[b] = sb;
            let parity2: Vec<Vec<u8>> = (0..num_parity)
                .map(|j| xor_vec(&parity1[j], &pd_b[j]))
                .collect();

            let full = encode_all(&mut pc, &data2, len);
            for j in 0..num_parity {
                prop_assert_eq!(parity2[j].clone(), full[j].clone());
            }
        }

        /// More than P erasures is refused cleanly; never fabricates data.
        #[test]
        fn beyond_tolerance_is_clean_error(
            num_data in 2usize..=6,
            num_parity in 1usize..=3,
            len_idx in 0usize..LENS.len(),
            data_seed in any::<u64>(),
            erase_seed in any::<u64>(),
        ) {
            let len = LENS[len_idx];
            let total = num_data + num_parity;
            let erase_count = num_parity + 1;
            prop_assume!(erase_count <= total);

            let mut pc = ParityCode::new(num_data, num_parity).unwrap();
            let data = gen_data(num_data, len, data_seed);
            let parity = encode_all(&mut pc, &data, len);

            let mut shards: Vec<Vec<u8>> = Vec::with_capacity(total);
            shards.extend(data.iter().cloned());
            shards.extend(parity.iter().cloned());

            let mut positions: Vec<usize> = (0..total).collect();
            let mut rng = StdRng::seed_from_u64(erase_seed);
            positions.shuffle(&mut rng);
            let erased: std::collections::HashSet<usize> =
                positions.into_iter().take(erase_count).collect();

            let present: Vec<(ShardId, &[u8])> = (0..total)
                .filter(|k| !erased.contains(k))
                .map(|k| (id_of(k, num_data), shards[k].as_slice()))
                .collect();
            let mut out_bufs: Vec<(ShardId, Vec<u8>)> = erased
                .iter()
                .map(|&k| (id_of(k, num_data), vec![0u8; len]))
                .collect();

            let mut missing: Vec<(ShardId, &mut [u8])> = out_bufs
                .iter_mut()
                .map(|(id, b)| (*id, b.as_mut_slice()))
                .collect();
            let err = pc.reconstruct(len, &present, &mut missing).unwrap_err();
            let too_many = matches!(err, ParityError::TooManyErasures { .. });
            prop_assert!(too_many, "expected TooManyErasures, got {:?}", err);
        }
    }

    // ---- throughput smoke (run with --ignored --nocapture) ---------------

    #[test]
    #[ignore = "throughput smoke; run with --release -- --ignored parity_throughput --nocapture"]
    fn parity_throughput() {
        run_throughput(4, 2);
        run_throughput(4, 1);
    }

    fn run_throughput(num_data: usize, num_parity: usize) {
        use std::time::Instant;
        let len = 65536usize;
        let target_total = 64 * 1024 * 1024usize;
        let iters = target_total / (num_data * len);

        let mut pc = ParityCode::new(num_data, num_parity).unwrap();
        let data = gen_data(num_data, len, 0xABCD);
        let mut parity: Vec<Vec<u8>> = (0..num_parity).map(|_| vec![0u8; len]).collect();
        let data_refs: Vec<&[u8]> = data.iter().map(|v| v.as_slice()).collect();

        let start = Instant::now();
        for _ in 0..iters {
            let mut par_refs: Vec<&mut [u8]> =
                parity.iter_mut().map(|v| v.as_mut_slice()).collect();
            pc.encode(&data_refs, &mut par_refs).unwrap();
        }
        let elapsed = start.elapsed();

        let total_bytes = (num_data * len * iters) as f64;
        let gibs = total_bytes / (1024.0 * 1024.0 * 1024.0) / elapsed.as_secs_f64();
        println!(
            "encode N={num_data} P={num_parity} len={len}: {gibs:.2} GiB/s over {} MiB ({iters} iters, {:.4}s)",
            (num_data * len * iters) / (1024 * 1024),
            elapsed.as_secs_f64()
        );
    }
}
