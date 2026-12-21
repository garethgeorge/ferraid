//! Pure, panic-free `&[u8]` property/invariant parity fuzz entrypoint and
//! deterministic `ChaCha8Rng` parity fuzz driver.
//!
//! Exercises `ParityCode` and `xor_into` across arbitrary topologies, lengths,
//! unaligned sub-slice offsets, dirty outputs flanked by sentinel guard bytes,
//! shuffled argument orders, multi-step deltas, bit-flip sensitivity, erasure
//! reconstructions, and adversarial error paths.
//!
//! Designed for BOTH:
//! - Coverage-guided libFuzzer (`cargo-fuzz` target `fuzz_parity` in `/fuzz/`), and
//! - Host-native deterministic fuzzing via [`fuzz_parity_one`].
//!
//! Determinism: `fuzz_parity_one` uses strictly `ChaCha8Rng` via
//! [`crate::substream`]; zero wall clock, zero OS entropy, zero `SmallRng`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use arbitrary::Unstructured;
use ferraid_core::parity::{
    DataShard, DataSlot, MAX_DATA_SLOT, ParityCode, ParityError, ParityKind, ParityShard,
    ParityShardMut, Shard, ShardId, ShardMut, xor_into,
};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::fuzz::Failure;
use crate::substream;

const GUARD_LEN: usize = 16;
const DIRTY_A: u8 = 0xA5;
const DIRTY_B: u8 = 0x5A;

const INTERESTING_LENS: &[usize] = &[
    0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 129, 255, 512, 4096,
];

const UNALIGNED_OFFSETS: &[usize] = &[0, 1, 3, 7, 15];

const WORD_BOUNDARY_SLOTS: &[u8] = &[0, 63, 64, 127, 128, 191, 192, 254];

const PARITY_SUBSETS: &[&[ParityKind]] = &[
    &[ParityKind::P],
    &[ParityKind::Q],
    &[ParityKind::R],
    &[ParityKind::P, ParityKind::Q],
    &[ParityKind::P, ParityKind::R],
    &[ParityKind::Q, ParityKind::R],
    &[ParityKind::P, ParityKind::Q, ParityKind::R],
];

/// Aggregate counters produced by [`fuzz_parity_one`].
#[derive(Debug, Default, Clone, Copy)]
pub struct ParityFuzzSummary {
    pub inputs: u64,
    pub topologies: u64,
    pub encode_ops: u64,
    pub verify_ops: u64,
    pub verify_flip_ops: u64,
    pub encode_delta_ops: u64,
    pub apply_delta_ops: u64,
    pub reconstruct_ops: u64,
    pub over_tolerance_ops: u64,
    pub adversarial_ops: u64,
    pub zero_len_inputs: u64,
    pub high_slot_topologies: u64,
    pub max_data_disks: usize,
}

impl std::ops::AddAssign for ParityFuzzSummary {
    fn add_assign(&mut self, rhs: Self) {
        self.inputs += rhs.inputs;
        self.topologies += rhs.topologies;
        self.encode_ops += rhs.encode_ops;
        self.verify_ops += rhs.verify_ops;
        self.verify_flip_ops += rhs.verify_flip_ops;
        self.encode_delta_ops += rhs.encode_delta_ops;
        self.apply_delta_ops += rhs.apply_delta_ops;
        self.reconstruct_ops += rhs.reconstruct_ops;
        self.over_tolerance_ops += rhs.over_tolerance_ops;
        self.adversarial_ops += rhs.adversarial_ops;
        self.zero_len_inputs += rhs.zero_len_inputs;
        self.high_slot_topologies += rhs.high_slot_topologies;
        self.max_data_disks = self.max_data_disks.max(rhs.max_data_disks);
    }
}

/// Zero-dependency deterministic byte cursor over fuzz input `data`.
/// Once input bytes are exhausted, deterministically synthesizes further bytes
/// from a SplitMix64 stream seeded by the input digest so short slices still
/// produce rich, reproducible payloads with zero panics.
struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
    fallback: u64,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ (data.len() as u64);
        for &b in data.iter().take(64) {
            h = splitmix64(h ^ (b as u64));
        }
        Self {
            data,
            pos: 0,
            fallback: h,
        }
    }

    fn next_u8(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            self.fallback = splitmix64(self.fallback.wrapping_add(1));
            self.fallback as u8
        }
    }

    fn next_u16(&mut self) -> u16 {
        let lo = self.next_u8() as u16;
        let hi = self.next_u8() as u16;
        lo | (hi << 8)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = 0u64;
        for i in 0..8 {
            x |= (self.next_u8() as u64) << (i * 8);
        }
        x
    }

    fn fill_bytes(&mut self, out: &mut [u8]) {
        for b in out.iter_mut() {
            *b = self.next_u8();
        }
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn shuffle_with_seed<T>(items: &mut [T], mut state: u64) {
    let n = items.len();
    if n <= 1 {
        return;
    }
    for i in (1..n).rev() {
        state = splitmix64(state);
        let j = (state as usize) % (i + 1);
        items.swap(i, j);
    }
}

#[inline]
fn guard_byte(idx: usize) -> u8 {
    0xC3u8.wrapping_add((idx as u8).wrapping_mul(37))
}

/// Byte buffer carrying an active window `[offset .. offset + len]` flanked by
/// position-dependent sentinel guard bytes before and after the active slice.
struct GuardedBuf {
    raw: Vec<u8>,
    offset: usize,
    len: usize,
}

impl GuardedBuf {
    fn new(offset: usize, len: usize, fill: u8) -> Self {
        let start = GUARD_LEN + offset;
        let total = start + len + GUARD_LEN;
        let mut raw = vec![0u8; total];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = if i >= start && i < start + len {
                fill
            } else {
                guard_byte(i)
            };
        }
        Self { raw, offset, len }
    }

    fn slice(&self) -> &[u8] {
        let start = GUARD_LEN + self.offset;
        &self.raw[start..start + self.len]
    }

    fn slice_mut(&mut self) -> &mut [u8] {
        let start = GUARD_LEN + self.offset;
        &mut self.raw[start..start + self.len]
    }

    fn fill_dirty(&mut self, fill: u8) {
        self.slice_mut().fill(fill);
        self.assert_guards("fill_dirty");
    }

    fn assert_guards(&self, ctx: &str) {
        let start = GUARD_LEN + self.offset;
        let end = start + self.len;
        for i in 0..start {
            assert_eq!(
                self.raw[i],
                guard_byte(i),
                "{ctx}: leading guard corrupted at index {i} (offset={}, len={})",
                self.offset,
                self.len
            );
        }
        for i in end..self.raw.len() {
            assert_eq!(
                self.raw[i],
                guard_byte(i),
                "{ctx}: trailing guard corrupted at index {i} (offset={}, len={})",
                self.offset,
                self.len
            );
        }
    }
}

fn pick_offset(cur: &mut ByteCursor<'_>) -> usize {
    UNALIGNED_OFFSETS[(cur.next_u8() as usize) % UNALIGNED_OFFSETS.len()]
}

fn check_constructor_adversarial(
    cur: &mut ByteCursor<'_>,
    stats: &mut Option<&mut ParityFuzzSummary>,
) {
    let raw_slot = cur.next_u8();
    if raw_slot > MAX_DATA_SLOT {
        assert_eq!(
            DataSlot::new(raw_slot),
            Err(ParityError::InvalidDataSlot { slot: raw_slot })
        );
    } else {
        assert_eq!(DataSlot::new(raw_slot).unwrap().get(), raw_slot);
    }
    assert_eq!(
        DataSlot::new(255),
        Err(ParityError::InvalidDataSlot { slot: 255 })
    );

    let raw_pk = cur.next_u8();
    match raw_pk {
        0 => assert_eq!(ParityKind::try_from(raw_pk), Ok(ParityKind::P)),
        1 => assert_eq!(ParityKind::try_from(raw_pk), Ok(ParityKind::Q)),
        2 => assert_eq!(ParityKind::try_from(raw_pk), Ok(ParityKind::R)),
        other => assert_eq!(
            ParityKind::try_from(other),
            Err(ParityError::InvalidParitySlot { slot: other })
        ),
    }

    let mode = cur.next_u8() % 6;
    let s0 = DataSlot::new(0).unwrap();
    let s1 = DataSlot::new(cur.next_u8() % 255).unwrap();
    let pk0 = ParityKind::ALL[(cur.next_u8() as usize) % 3];
    let (slots, kinds): (Vec<DataSlot>, Vec<ParityKind>) = match mode {
        0 => (vec![], vec![pk0]),
        1 => (vec![s0], vec![]),
        2 => (vec![s1, s1], vec![pk0]),
        3 => (vec![s0], vec![pk0, pk0]),
        4 => (
            vec![s0],
            vec![ParityKind::P, ParityKind::Q, ParityKind::R, ParityKind::P],
        ),
        _ => (
            (0..=254u8)
                .map(|s| DataSlot::new(s).unwrap())
                .chain(std::iter::once(s0))
                .collect(),
            vec![pk0],
        ),
    };
    let r = ParityCode::with_slots(&slots, &kinds).map(|_| ());
    assert!(r.is_err(), "expected constructor error in mode {mode}");

    if let Some(s) = stats.as_deref_mut() {
        s.adversarial_ops += 1;
    }
}

fn check_xor(cur: &mut ByteCursor<'_>, len: usize) {
    let mut dst = GuardedBuf::new(pick_offset(cur), len, 0);
    let mut src = GuardedBuf::new(pick_offset(cur), len, 0);
    cur.fill_bytes(dst.slice_mut());
    cur.fill_bytes(src.slice_mut());
    let expected: Vec<u8> = dst
        .slice()
        .iter()
        .zip(src.slice())
        .map(|(d, s)| d ^ s)
        .collect();

    xor_into(dst.slice_mut(), src.slice());
    dst.assert_guards("xor_into");
    assert_eq!(
        dst.slice(),
        expected.as_slice(),
        "xor_into mismatch (len={len})"
    );
}

fn select_data_slots(cur: &mut ByteCursor<'_>) -> Vec<DataSlot> {
    let style = cur.next_u8() % 10;
    let mut mask = [0u64; 4];
    let mut add = |slot: u8| {
        if slot <= MAX_DATA_SLOT {
            mask[(slot / 64) as usize] |= 1u64 << (slot % 64);
        }
    };

    match style {
        0..=4 => {
            let n = (cur.next_u8() as usize % 16) + 1;
            let dense = cur.next_u8() & 1 == 0;
            if dense {
                for s in 0..n {
                    add(s as u8);
                }
            } else {
                let mut tries = 0usize;
                let mut count = 0usize;
                while count < n && tries < 64 {
                    let s = cur.next_u8() % 255;
                    let w = (s / 64) as usize;
                    let bit = 1u64 << (s % 64);
                    if mask[w] & bit == 0 {
                        mask[w] |= bit;
                        count += 1;
                    }
                    tries += 1;
                }
            }
        }
        5..=7 => {
            let pick = cur.next_u8();
            for (i, &slot) in WORD_BOUNDARY_SLOTS.iter().enumerate() {
                if (pick & (1u8 << i)) != 0 {
                    add(slot);
                }
            }
            let extra = cur.next_u8() % 5;
            for _ in 0..extra {
                add(cur.next_u8() % 255);
            }
        }
        8 => {
            let target = 17 + (cur.next_u8() as usize % 32);
            let start = cur.next_u8() % 255;
            for i in 0..target {
                add(((start as usize + i * 5) % 255) as u8);
            }
        }
        _ => {
            let n = match cur.next_u8() % 4 {
                0 => 255,
                1 => 192 + (cur.next_u8() as usize % 64),
                2 => 65 + (cur.next_u8() as usize % 64),
                _ => 128,
            };
            let start = cur.next_u8() % 255;
            for i in 0..n {
                add(((start as usize + i) % 255) as u8);
            }
        }
    }

    let mut slots = Vec::new();
    for (w, &word) in mask.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            slots.push(DataSlot::new((w * 64 + b) as u8).expect("valid slot"));
            bits &= bits - 1;
        }
    }
    if slots.is_empty() {
        slots.push(DataSlot::new(0).unwrap());
    }
    let shuf = cur.next_u64();
    shuffle_with_seed(&mut slots, shuf);
    slots
}

fn select_parity_kinds(cur: &mut ByteCursor<'_>) -> Vec<ParityKind> {
    let subset = PARITY_SUBSETS[(cur.next_u8() as usize) % PARITY_SUBSETS.len()];
    let mut kinds = subset.to_vec();
    let shuf = cur.next_u64();
    shuffle_with_seed(&mut kinds, shuf);
    kinds
}

fn select_shard_len(cur: &mut ByteCursor<'_>, num_data: usize) -> usize {
    let raw = if !cur.next_u8().is_multiple_of(4) {
        INTERESTING_LENS[(cur.next_u8() as usize) % INTERESTING_LENS.len()]
    } else {
        (cur.next_u16() as usize) % 4097
    };
    if num_data > 128 && raw > 65 {
        INTERESTING_LENS[raw % 14]
    } else if num_data > 32 && raw > 256 {
        raw % 256
    } else {
        raw
    }
}

struct ParityHarness {
    code: ParityCode,
    data_slots: Vec<DataSlot>,
    data_bufs: Vec<GuardedBuf>,
    parity_kinds: Vec<ParityKind>,
    parities: Vec<GuardedBuf>,
    len: usize,
}

impl ParityHarness {
    fn encode_into(&self, out: &mut [GuardedBuf], shuffle_seed: u64, dirty_fill: u8) {
        let mut d_order: Vec<usize> = (0..self.data_slots.len()).collect();
        shuffle_with_seed(&mut d_order, shuffle_seed);
        let shuffled_data: Vec<DataShard<'_>> = d_order
            .iter()
            .map(|&i| DataShard::new(self.data_slots[i], self.data_bufs[i].slice()))
            .collect();
        let canonical_data: Vec<DataShard<'_>> = self
            .data_slots
            .iter()
            .enumerate()
            .map(|(i, &slot)| DataShard::new(slot, self.data_bufs[i].slice()))
            .collect();

        let mut p_order: Vec<usize> = (0..self.parity_kinds.len()).collect();
        shuffle_with_seed(&mut p_order, splitmix64(shuffle_seed ^ 0xA55A));

        let mut canonical_out: Vec<GuardedBuf> = (0..self.parity_kinds.len())
            .map(|_| GuardedBuf::new(0, self.len, !dirty_fill))
            .collect();
        for buf in out.iter_mut() {
            buf.fill_dirty(dirty_fill);
        }

        {
            let mut opts: Vec<Option<&mut [u8]>> =
                out.iter_mut().map(|b| Some(b.slice_mut())).collect();
            let mut p_muts: Vec<ParityShardMut<'_>> = p_order
                .iter()
                .map(|&idx| ParityShardMut::new(self.parity_kinds[idx], opts[idx].take().unwrap()))
                .collect();
            self.code
                .encode(&shuffled_data, &mut p_muts)
                .expect("encode must succeed");
        }
        {
            let mut p_muts: Vec<ParityShardMut<'_>> = canonical_out
                .iter_mut()
                .enumerate()
                .map(|(idx, b)| ParityShardMut::new(self.parity_kinds[idx], b.slice_mut()))
                .collect();
            self.code
                .encode(&canonical_data, &mut p_muts)
                .expect("canonical encode must succeed");
        }

        for i in 0..self.parity_kinds.len() {
            out[i].assert_guards("encode");
            canonical_out[i].assert_guards("encode canonical");
            assert_eq!(
                out[i].slice(),
                canonical_out[i].slice(),
                "encode permutation / dirty-overwrite mismatch for {:?} (n={}, len={})",
                self.parity_kinds[i],
                self.data_slots.len(),
                self.len
            );
        }
    }

    fn check_encode(&mut self, shuffle_seed: u64, dirty_fill: u8) {
        let mut parities = std::mem::take(&mut self.parities);
        self.encode_into(&mut parities, shuffle_seed, dirty_fill);
        self.parities = parities;
    }

    fn check_verify(&mut self, shuffle_seed: u64, expected: bool) {
        let mut d_order: Vec<usize> = (0..self.data_slots.len()).collect();
        shuffle_with_seed(&mut d_order, shuffle_seed);
        let data_shards: Vec<DataShard<'_>> = d_order
            .iter()
            .map(|&i| DataShard::new(self.data_slots[i], self.data_bufs[i].slice()))
            .collect();

        let mut p_order: Vec<usize> = (0..self.parity_kinds.len()).collect();
        shuffle_with_seed(&mut p_order, splitmix64(shuffle_seed ^ 0x5AA5));
        let parity_shards: Vec<ParityShard<'_>> = p_order
            .iter()
            .map(|&i| ParityShard::new(self.parity_kinds[i], self.parities[i].slice()))
            .collect();

        let ok = self
            .code
            .verify(&data_shards, &parity_shards)
            .expect("verify must succeed");
        assert_eq!(ok, expected, "verify expected {expected}");
    }

    fn check_verify_flip_bit(&mut self, cur: &mut ByteCursor<'_>) {
        let flip_parity = cur.next_u8() & 1 == 0;
        let byte_idx = cur.next_u16() as usize % self.len;
        let bit = 1u8 << (cur.next_u8() % 8);
        if flip_parity {
            let pi = cur.next_u8() as usize % self.parity_kinds.len();
            self.parities[pi].slice_mut()[byte_idx] ^= bit;
            self.check_verify(cur.next_u64(), false);
            self.parities[pi].slice_mut()[byte_idx] ^= bit;
        } else {
            let di = cur.next_u8() as usize % self.data_slots.len();
            self.data_bufs[di].slice_mut()[byte_idx] ^= bit;
            self.check_verify(cur.next_u64(), false);
            self.data_bufs[di].slice_mut()[byte_idx] ^= bit;
        }
        self.check_verify(cur.next_u64(), true);
    }

    fn check_encode_delta(&mut self, cur: &mut ByteCursor<'_>) {
        let di = cur.next_u8() as usize % self.data_slots.len();
        let mut delta = GuardedBuf::new(pick_offset(cur), self.len, 0);
        cur.fill_bytes(delta.slice_mut());
        xor_into(self.data_bufs[di].slice_mut(), delta.slice());

        let mut pd: Vec<GuardedBuf> = self
            .parity_kinds
            .iter()
            .map(|_| GuardedBuf::new(pick_offset(cur), self.len, DIRTY_A))
            .collect();

        let mut p_order: Vec<usize> = (0..self.parity_kinds.len()).collect();
        shuffle_with_seed(&mut p_order, cur.next_u64());
        {
            let mut opts: Vec<Option<&mut [u8]>> =
                pd.iter_mut().map(|b| Some(b.slice_mut())).collect();
            let mut p_muts: Vec<ParityShardMut<'_>> = p_order
                .iter()
                .map(|&idx| ParityShardMut::new(self.parity_kinds[idx], opts[idx].take().unwrap()))
                .collect();
            self.code
                .encode_delta(self.data_slots[di], delta.slice(), &mut p_muts)
                .expect("encode_delta must succeed");
        }

        delta.assert_guards("encode_delta delta");
        for i in 0..self.parity_kinds.len() {
            pd[i].assert_guards("encode_delta");
            xor_into(self.parities[i].slice_mut(), pd[i].slice());
        }
        self.check_verify(cur.next_u64(), true);
    }

    fn check_apply_delta(&mut self, cur: &mut ByteCursor<'_>) {
        let steps = (cur.next_u8() as usize % 3) + 1;
        for _ in 0..steps {
            let di = cur.next_u8() as usize % self.data_slots.len();
            let mut delta = GuardedBuf::new(pick_offset(cur), self.len, 0);
            cur.fill_bytes(delta.slice_mut());
            xor_into(self.data_bufs[di].slice_mut(), delta.slice());

            for (pi, &pk) in self.parity_kinds.iter().enumerate() {
                self.code
                    .apply_delta(
                        self.data_slots[di],
                        pk,
                        delta.slice(),
                        self.parities[pi].slice_mut(),
                    )
                    .expect("apply_delta must succeed");
                self.parities[pi].assert_guards("apply_delta");
            }
            delta.assert_guards("apply_delta delta");
        }

        let mut reencoded: Vec<GuardedBuf> = (0..self.parity_kinds.len())
            .map(|_| GuardedBuf::new(0, self.len, DIRTY_A))
            .collect();
        self.encode_into(&mut reencoded, cur.next_u64(), DIRTY_A);
        for i in 0..self.parity_kinds.len() {
            assert_eq!(self.parities[i].slice(), reencoded[i].slice());
        }
        self.check_verify(cur.next_u64(), true);
    }

    fn check_reconstruct(&mut self, cur: &mut ByteCursor<'_>) {
        let all_ids = collect_all_shards(
            &self.data_slots,
            &self.data_bufs,
            &self.parity_kinds,
            &self.parities,
        );
        let total = all_ids.len();
        let k = self.parity_kinds.len();

        for m in 0..=k {
            let mut perm: Vec<usize> = (0..total).collect();
            shuffle_with_seed(&mut perm, cur.next_u64());
            let (erased_idxs, present_idxs) = perm.split_at(m);

            let mut present: Vec<Shard<'_>> = present_idxs
                .iter()
                .map(|&idx| Shard::new(all_ids[idx].0, all_ids[idx].1))
                .collect();
            shuffle_with_seed(&mut present, cur.next_u64());

            let mut out: Vec<GuardedBuf> = (0..m)
                .map(|j| {
                    let off =
                        UNALIGNED_OFFSETS[(cur.next_u8() as usize + j) % UNALIGNED_OFFSETS.len()];
                    GuardedBuf::new(off, self.len, DIRTY_A)
                })
                .collect();

            {
                let mut missing: Vec<ShardMut<'_>> = erased_idxs
                    .iter()
                    .zip(out.iter_mut())
                    .map(|(&idx, b)| ShardMut::new(all_ids[idx].0, b.slice_mut()))
                    .collect();
                self.code
                    .reconstruct(&present, &mut missing)
                    .expect("reconstruct must succeed");
            }

            for (j, &idx) in erased_idxs.iter().enumerate() {
                out[j].assert_guards("reconstruct");
                assert_eq!(
                    out[j].slice(),
                    all_ids[idx].1,
                    "reconstruct mismatch for {:?} (m={m}, k={k}, len={})",
                    all_ids[idx].0,
                    self.len
                );
            }
        }
    }

    fn check_reconstruct_over_tolerance(&mut self, cur: &mut ByteCursor<'_>) {
        let all_ids = collect_all_shards(
            &self.data_slots,
            &self.data_bufs,
            &self.parity_kinds,
            &self.parities,
        );
        let k = self.parity_kinds.len();
        let m = k + 1;
        if all_ids.len() < m {
            return;
        }

        let mut perm: Vec<usize> = (0..all_ids.len()).collect();
        shuffle_with_seed(&mut perm, cur.next_u64());
        let (erased_idxs, present_idxs) = perm.split_at(m);

        let present: Vec<Shard<'_>> = present_idxs
            .iter()
            .map(|&idx| Shard::new(all_ids[idx].0, all_ids[idx].1))
            .collect();
        let mut out: Vec<GuardedBuf> = (0..m)
            .map(|_| GuardedBuf::new(0, self.len, DIRTY_A))
            .collect();

        let res = {
            let mut missing: Vec<ShardMut<'_>> = erased_idxs
                .iter()
                .zip(out.iter_mut())
                .map(|(&idx, b)| ShardMut::new(all_ids[idx].0, b.slice_mut()))
                .collect();
            self.code.reconstruct(&present, &mut missing)
        };

        assert_eq!(
            res,
            Err(ParityError::TooManyErasures {
                num_parity: k,
                missing: m,
            })
        );
        for b in &out {
            b.assert_guards("reconstruct_over_tolerance");
        }
    }

    fn check_adversarial_calls(&mut self) {
        // 1. Mismatched length (len + 1) on one data shard.
        if self.len > 0 {
            let wrong = vec![0x77u8; self.len + 1];
            let mut d_shards: Vec<DataShard<'_>> = self
                .data_slots
                .iter()
                .enumerate()
                .map(|(i, &s)| DataShard::new(s, self.data_bufs[i].slice()))
                .collect();
            d_shards[0] = DataShard::new(self.data_slots[0], &wrong);
            let p_shards: Vec<ParityShard<'_>> = self
                .parity_kinds
                .iter()
                .enumerate()
                .map(|(i, &k)| ParityShard::new(k, self.parities[i].slice()))
                .collect();
            assert!(matches!(
                self.code.verify(&d_shards, &p_shards),
                Err(ParityError::MismatchedShardLen { .. })
            ));
            assert!(matches!(
                self.code.apply_delta(
                    self.data_slots[0],
                    self.parity_kinds[0],
                    &wrong,
                    &mut vec![0u8; self.len],
                ),
                Err(ParityError::MismatchedShardLen { .. })
            ));
        }

        // 2. Duplicate data shard.
        let mut d_shards: Vec<DataShard<'_>> = self
            .data_slots
            .iter()
            .enumerate()
            .map(|(i, &s)| DataShard::new(s, self.data_bufs[i].slice()))
            .collect();
        d_shards.push(DataShard::new(
            self.data_slots[0],
            self.data_bufs[0].slice(),
        ));
        let p_shards: Vec<ParityShard<'_>> = self
            .parity_kinds
            .iter()
            .enumerate()
            .map(|(i, &k)| ParityShard::new(k, self.parities[i].slice()))
            .collect();
        assert_eq!(
            self.code.verify(&d_shards, &p_shards),
            Err(ParityError::DuplicateShard {
                id: ShardId::Data(self.data_slots[0])
            })
        );

        // 3. Unknown data slot (if topology has < 255 data disks).
        if self.data_slots.len() < 255 {
            let mut used = [false; 255];
            for &s in &self.data_slots {
                used[s.get() as usize] = true;
            }
            let absent_slot = DataSlot::new(
                used.iter()
                    .position(|&u| !u)
                    .expect("at least one unused slot") as u8,
            )
            .unwrap();
            let mut p_out = vec![vec![0u8; self.len]; self.parity_kinds.len()];
            let mut p_muts: Vec<ParityShardMut<'_>> = self
                .parity_kinds
                .iter()
                .zip(p_out.iter_mut())
                .map(|(&k, v)| ParityShardMut::new(k, v.as_mut_slice()))
                .collect();
            assert_eq!(
                self.code
                    .encode_delta(absent_slot, self.data_bufs[0].slice(), &mut p_muts),
                Err(ParityError::UnknownShard {
                    id: ShardId::Data(absent_slot)
                })
            );
        }

        // 4. Unknown parity kind (if topology has < 3 parity disks).
        if self.parity_kinds.len() < 3 {
            let absent_pk = *ParityKind::ALL
                .iter()
                .find(|k| !self.parity_kinds.contains(k))
                .expect("at least one unused parity kind");
            let mut dst = vec![0u8; self.len];
            assert_eq!(
                self.code.apply_delta(
                    self.data_slots[0],
                    absent_pk,
                    self.data_bufs[0].slice(),
                    &mut dst,
                ),
                Err(ParityError::UnknownShard {
                    id: ShardId::Parity(absent_pk)
                })
            );
        }

        // 5. Incomplete shard set (drop one shard).
        if self.data_slots.len() > 1 {
            let d_shards: Vec<DataShard<'_>> = self.data_slots[1..]
                .iter()
                .enumerate()
                .map(|(i, &s)| DataShard::new(s, self.data_bufs[i + 1].slice()))
                .collect();
            let p_shards: Vec<ParityShard<'_>> = self
                .parity_kinds
                .iter()
                .enumerate()
                .map(|(i, &k)| ParityShard::new(k, self.parities[i].slice()))
                .collect();
            assert_eq!(
                self.code.verify(&d_shards, &p_shards),
                Err(ParityError::IncompleteShardSet)
            );
        }
    }
}

fn collect_all_shards<'a>(
    data_slots: &[DataSlot],
    data_bufs: &'a [GuardedBuf],
    parity_kinds: &[ParityKind],
    parity_bufs: &'a [GuardedBuf],
) -> Vec<(ShardId, &'a [u8])> {
    data_slots
        .iter()
        .enumerate()
        .map(|(i, &s)| (ShardId::Data(s), data_bufs[i].slice()))
        .chain(
            parity_kinds
                .iter()
                .enumerate()
                .map(|(i, &pk)| (ShardId::Parity(pk), parity_bufs[i].slice())),
        )
        .collect()
}

fn check_zero_len_errors(
    code: &mut ParityCode,
    data_slots: &[DataSlot],
    parity_kinds: &[ParityKind],
) {
    let empty: [u8; 0] = [];
    let d_shards: Vec<DataShard<'_>> = data_slots
        .iter()
        .map(|&s| DataShard::new(s, &empty))
        .collect();
    let p_shards: Vec<ParityShard<'_>> = parity_kinds
        .iter()
        .map(|&k| ParityShard::new(k, &empty))
        .collect();
    let mut p_mut_vecs: Vec<Vec<u8>> = vec![Vec::new(); parity_kinds.len()];
    let mut p_mut_s: Vec<ParityShardMut<'_>> = parity_kinds
        .iter()
        .zip(p_mut_vecs.iter_mut())
        .map(|(&k, v)| ParityShardMut::new(k, v.as_mut_slice()))
        .collect();
    assert_eq!(
        code.encode(&d_shards, &mut p_mut_s),
        Err(ParityError::InvalidShardLen { len: 0 })
    );
    assert_eq!(
        code.encode_delta(data_slots[0], &empty, &mut p_mut_s),
        Err(ParityError::InvalidShardLen { len: 0 })
    );
    let mut empty_mut: [u8; 0] = [];
    assert_eq!(
        code.apply_delta(data_slots[0], parity_kinds[0], &empty, &mut empty_mut),
        Err(ParityError::InvalidShardLen { len: 0 })
    );
    assert_eq!(
        code.verify(&d_shards, &p_shards),
        Err(ParityError::InvalidShardLen { len: 0 })
    );
    let present: Vec<Shard<'_>> = data_slots
        .iter()
        .map(|&s| Shard::data(s, &empty))
        .chain(parity_kinds.iter().map(|&k| Shard::parity(k, &empty)))
        .collect();
    let mut missing: [ShardMut<'_>; 0] = [];
    assert_eq!(
        code.reconstruct(&present, &mut missing),
        Err(ParityError::InvalidShardLen { len: 0 })
    );
}

/// Pure, panic-free `&[u8]` entrypoint for libFuzzer (`fuzz_parity`) and the
/// deterministic host-native driver ([`fuzz_parity_one`]).
pub fn fuzz_parity_bytes(data: &[u8]) {
    fuzz_parity_bytes_inner(data, None);
}

fn fuzz_parity_bytes_inner(data: &[u8], mut stats: Option<&mut ParityFuzzSummary>) {
    let mut cur = ByteCursor::new(data);
    if let Some(s) = stats.as_deref_mut() {
        s.inputs += 1;
    }

    check_constructor_adversarial(&mut cur, &mut stats);

    let data_slots = select_data_slots(&mut cur);
    let parity_kinds = select_parity_kinds(&mut cur);
    let len = select_shard_len(&mut cur, data_slots.len());

    let mut code = ParityCode::with_slots(&data_slots, &parity_kinds).expect("valid topology");

    if let Some(s) = stats.as_deref_mut() {
        s.topologies += 1;
        s.max_data_disks = s.max_data_disks.max(data_slots.len());
        if data_slots.iter().any(|ds| ds.get() >= 64) {
            s.high_slot_topologies += 1;
        }
    }

    check_xor(&mut cur, len);

    if len == 0 {
        check_zero_len_errors(&mut code, &data_slots, &parity_kinds);
        if let Some(s) = stats.as_deref_mut() {
            s.zero_len_inputs += 1;
        }
        return;
    }

    let data_bufs: Vec<GuardedBuf> = (0..data_slots.len())
        .map(|_| {
            let mut b = GuardedBuf::new(pick_offset(&mut cur), len, 0);
            cur.fill_bytes(b.slice_mut());
            b
        })
        .collect();
    let parities: Vec<GuardedBuf> = (0..parity_kinds.len())
        .map(|_| GuardedBuf::new(pick_offset(&mut cur), len, DIRTY_A))
        .collect();

    let mut h = ParityHarness {
        code,
        data_slots,
        data_bufs,
        parity_kinds,
        parities,
        len,
    };

    let s0 = cur.next_u64();
    h.check_encode(s0, DIRTY_A);
    h.check_verify(splitmix64(s0), true);
    if let Some(s) = stats.as_deref_mut() {
        s.encode_ops += 1;
        s.verify_ops += 1;
    }

    let num_ops = (cur.next_u8() as usize % 6) + 2;
    for _ in 0..num_ops {
        match cur.next_u8() % 8 {
            0 => {
                let shuf = cur.next_u64();
                let dirty = if cur.next_u8() & 1 == 0 {
                    DIRTY_A
                } else {
                    DIRTY_B
                };
                h.check_encode(shuf, dirty);
                if let Some(s) = stats.as_deref_mut() {
                    s.encode_ops += 1;
                }
            }
            1 => {
                h.check_verify(cur.next_u64(), true);
                if let Some(s) = stats.as_deref_mut() {
                    s.verify_ops += 1;
                }
            }
            2 => {
                h.check_verify_flip_bit(&mut cur);
                if let Some(s) = stats.as_deref_mut() {
                    s.verify_flip_ops += 1;
                }
            }
            3 => {
                h.check_encode_delta(&mut cur);
                if let Some(s) = stats.as_deref_mut() {
                    s.encode_delta_ops += 1;
                }
            }
            4 => {
                h.check_apply_delta(&mut cur);
                if let Some(s) = stats.as_deref_mut() {
                    s.apply_delta_ops += 1;
                }
            }
            5 => {
                h.check_reconstruct(&mut cur);
                if let Some(s) = stats.as_deref_mut() {
                    s.reconstruct_ops += 1;
                }
            }
            6 => {
                h.check_reconstruct_over_tolerance(&mut cur);
                if let Some(s) = stats.as_deref_mut() {
                    s.over_tolerance_ops += 1;
                }
            }
            _ => {
                h.check_adversarial_calls();
                if let Some(s) = stats.as_deref_mut() {
                    s.adversarial_ops += 1;
                }
            }
        }
    }
}

fn mutate_bytes(base: &[u8], rng: &mut ChaCha8Rng) -> Vec<u8> {
    let mut out = base.to_vec();
    let ops = rng.random_range(1..=4usize);
    for _ in 0..ops {
        if out.is_empty() {
            let n = rng.random_range(1..=32usize);
            out = vec![0u8; n];
            rng.fill(out.as_mut_slice());
            break;
        }
        match rng.random_range(0..3u8) {
            0 => {
                let idx = rng.random_range(0..out.len());
                let bit = rng.random_range(0..8u8);
                out[idx] ^= 1u8 << bit;
            }
            1 => {
                let start = rng.random_range(0..out.len());
                let max_len = (out.len() - start).min(32);
                let len = rng.random_range(1..=max_len);
                rng.fill(&mut out[start..start + len]);
            }
            _ => {
                let new_len = rng.random_range(0..=out.len());
                out.truncate(new_len);
            }
        }
    }
    out
}

/// Craft a deterministic byte stream biased to hit edge-case topologies
/// (word-boundary slots, N=255, empty/tiny slices, all 7 parity subsets).
fn craft_edge_case_input(rng: &mut ChaCha8Rng, round: usize) -> Vec<u8> {
    if round.is_multiple_of(12) {
        let len = rng.random_range(0..=8usize);
        let mut buf = vec![0u8; len];
        rng.fill(buf.as_mut_slice());
        return buf;
    }
    let mut buf = vec![0u8; rng.random_range(24..=256usize)];
    rng.fill(buf.as_mut_slice());
    match round % 6 {
        1 => {
            buf[5] = 5;
            buf[6] = 0xFF;
        }
        2 => {
            buf[5] = 9;
            buf[6] = 0;
        }
        _ => {}
    }
    buf
}

/// Run one seeded deterministic differential parity fuzz iteration feeding
/// structured edge-case, raw, and mutated byte streams into
/// [`fuzz_parity_bytes`].
pub fn fuzz_parity_one(seed: u64, rounds: usize) -> Result<ParityFuzzSummary, Failure> {
    let mut rng = substream(seed, "parity-fuzz");
    let mut summary = ParityFuzzSummary::default();

    for round in 0..rounds {
        let input = match round % 3 {
            0 => craft_edge_case_input(&mut rng, round),
            1 => {
                let len = rng.random_range(0..=512usize);
                let mut v = vec![0u8; len];
                rng.fill(v.as_mut_slice());
                v
            }
            _ => {
                let base = craft_edge_case_input(&mut rng, round);
                mutate_bytes(&base, &mut rng)
            }
        };

        let res = catch_unwind(AssertUnwindSafe(|| {
            fuzz_parity_bytes_inner(&input, Some(&mut summary));
        }));
        if res.is_err() {
            return Err(Failure::parity(
                seed,
                None,
                format!("parity fuzz panicked at round {round}"),
            ));
        }
    }

    Ok(summary)
}

// ============================================================================
// F4: Independent pure-Rust scalar GF(2^8) reference oracle + `Unstructured`
// structured parity fuzz specification (zero shared tables with ferraid-parity)
// ============================================================================

/// First-principles, table-free pure-Rust scalar `GF(2^8)` reference oracle
/// over primitive polynomial `x^8 + x^4 + x^3 + x^2 + 1` (`0x11d`) with
/// generator `g = 0x02` (`F4`).
///
/// Shares ZERO lookup tables, SIMD kernels, or arithmetic code with
/// `ferraid-parity`: multiplication uses Russian peasant shift-and-add,
/// inversion uses Fermat's Little Theorem (`a^254`), and erasure decoding uses
/// direct Gauss-Jordan elimination over `GF(2^8)`.
pub mod scalar_oracle {
    use ferraid_core::parity::{DataSlot, ParityKind, ShardId};

    /// Shift-and-add (Russian peasant) multiplication in `GF(2^8)` modulo `0x11d`.
    #[inline]
    pub fn gf_mul(mut a: u8, mut b: u8) -> u8 {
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

    /// Binary exponentiation `base^exp` in `GF(2^8)` modulo `0x11d`.
    #[inline]
    pub fn gf_pow(mut base: u8, mut exp: u32) -> u8 {
        let mut res = 1u8;
        while exp > 0 {
            if (exp & 1) != 0 {
                res = gf_mul(res, base);
            }
            base = gf_mul(base, base);
            exp >>= 1;
        }
        res
    }

    /// Multiplicative inverse in `GF(2^8)` via Fermat's Little Theorem
    /// (`a^{-1} = a^{254}` for `a != 0`).
    ///
    /// # Panics
    /// Panics if `a == 0`.
    #[inline]
    pub fn gf_inv(a: u8) -> u8 {
        assert!(a != 0, "scalar_oracle::gf_inv(0) is undefined");
        gf_pow(a, 254)
    }

    /// Positional Vandermonde encoding coefficient for `(kind, slot)`:
    /// - `P => 1`
    /// - `Q => 2^{slot}`
    /// - `R => 4^{slot}`
    #[inline]
    pub fn coeff(kind: ParityKind, slot: DataSlot) -> u8 {
        let s = u32::from(slot.get());
        match kind {
            ParityKind::P => 1,
            ParityKind::Q => gf_pow(2, s),
            ParityKind::R => gf_pow(4, s),
        }
    }

    /// Invert a square `dim x dim` matrix over `GF(2^8)` via direct Gauss-Jordan
    /// elimination. Returns `None` if singular or non-square.
    pub fn invert_matrix(mat: &[Vec<u8>]) -> Option<Vec<Vec<u8>>> {
        let dim = mat.len();
        if mat.iter().any(|row| row.len() != dim) {
            return None;
        }
        let mut a: Vec<Vec<u8>> = mat.to_vec();
        let mut inv: Vec<Vec<u8>> = (0..dim)
            .map(|i| {
                let mut row = vec![0u8; dim];
                row[i] = 1;
                row
            })
            .collect();

        for col in 0..dim {
            let piv = (col..dim).find(|&r| a[r][col] != 0)?;
            if piv != col {
                a.swap(col, piv);
                inv.swap(col, piv);
            }
            let scale = gf_inv(a[col][col]);
            for x in &mut a[col][col..dim] {
                *x = gf_mul(*x, scale);
            }
            for x in &mut inv[col][..dim] {
                *x = gf_mul(*x, scale);
            }
            for r in 0..dim {
                if r == col {
                    continue;
                }
                let factor = a[r][col];
                if factor == 0 {
                    continue;
                }
                a[r][col] = 0;
                for k in (col + 1)..dim {
                    a[r][k] ^= gf_mul(factor, a[col][k]);
                }
                for k in 0..dim {
                    inv[r][k] ^= gf_mul(factor, inv[col][k]);
                }
            }
        }
        Some(inv)
    }

    /// Reference scalar parity encode: returns one buffer per `parity_kinds` entry.
    pub fn encode(
        data: &[(DataSlot, &[u8])],
        parity_kinds: &[ParityKind],
        shard_len: usize,
    ) -> Vec<(ParityKind, Vec<u8>)> {
        parity_kinds
            .iter()
            .map(|&kind| {
                let mut out = vec![0u8; shard_len];
                for &(slot, src) in data {
                    assert_eq!(src.len(), shard_len, "data shard length mismatch");
                    let c = coeff(kind, slot);
                    for (dst_b, &src_b) in out.iter_mut().zip(src.iter()) {
                        *dst_b ^= gf_mul(c, src_b);
                    }
                }
                (kind, out)
            })
            .collect()
    }

    /// Reference scalar delta encode for a single data `slot`:
    /// `parity_delta[kind][i] = coeff(kind, slot) * delta[i]`.
    pub fn encode_delta(
        slot: DataSlot,
        delta: &[u8],
        parity_kinds: &[ParityKind],
    ) -> Vec<(ParityKind, Vec<u8>)> {
        parity_kinds
            .iter()
            .map(|&kind| {
                let c = coeff(kind, slot);
                let out: Vec<u8> = delta.iter().map(|&b| gf_mul(c, b)).collect();
                (kind, out)
            })
            .collect()
    }

    /// Reference scalar erasure reconstruction matching `ParityCode::reconstruct`.
    ///
    /// Returns reconstructed buffers in the exact order of `missing`.
    pub fn reconstruct_missing(
        present: &[(ShardId, &[u8])],
        missing: &[ShardId],
        shard_len: usize,
    ) -> Result<Vec<(ShardId, Vec<u8>)>, &'static str> {
        if missing.is_empty() {
            return Ok(Vec::new());
        }

        let mut present_data: Vec<(DataSlot, &[u8])> = Vec::new();
        let mut present_parity: Vec<(ParityKind, &[u8])> = Vec::new();
        for &(id, bytes) in present {
            if bytes.len() != shard_len {
                return Err("present shard length mismatch");
            }
            match id {
                ShardId::Data(s) => present_data.push((s, bytes)),
                ShardId::Parity(k) => present_parity.push((k, bytes)),
            }
        }
        present_parity.sort_by_key(|(k, _)| match k {
            ParityKind::P => 0u8,
            ParityKind::Q => 1u8,
            ParityKind::R => 2u8,
        });

        let mut missing_data: Vec<DataSlot> = Vec::new();
        let mut missing_parity: Vec<ParityKind> = Vec::new();
        for &id in missing {
            match id {
                ShardId::Data(s) => missing_data.push(s),
                ShardId::Parity(k) => missing_parity.push(k),
            }
        }

        let m_d = missing_data.len();
        let mut recovered_data: Vec<(DataSlot, Vec<u8>)> = Vec::with_capacity(m_d);
        if m_d > 0 {
            if present_parity.len() < m_d {
                return Err("fewer present parity shards than missing data shards");
            }
            let chosen = &present_parity[..m_d];
            let mut syndromes: Vec<Vec<u8>> = Vec::with_capacity(m_d);
            let mut mat: Vec<Vec<u8>> = Vec::with_capacity(m_d);
            for &(p_kind, p_bytes) in chosen {
                let mut syn = p_bytes.to_vec();
                for &(d_slot, d_bytes) in &present_data {
                    let c = coeff(p_kind, d_slot);
                    for (s_b, &d_b) in syn.iter_mut().zip(d_bytes.iter()) {
                        *s_b ^= gf_mul(c, d_b);
                    }
                }
                syndromes.push(syn);
                mat.push(
                    missing_data
                        .iter()
                        .map(|&d_slot| coeff(p_kind, d_slot))
                        .collect(),
                );
            }
            let inv = invert_matrix(&mat).ok_or("singular GF(2^8) erasure matrix")?;
            for (c, &d_slot) in missing_data.iter().enumerate() {
                let mut out = vec![0u8; shard_len];
                for (r, syn) in syndromes.iter().enumerate() {
                    let factor = inv[c][r];
                    for (dst_b, &syn_b) in out.iter_mut().zip(syn.iter()) {
                        *dst_b ^= gf_mul(factor, syn_b);
                    }
                }
                recovered_data.push((d_slot, out));
            }
        }

        let mut recovered_parity: Vec<(ParityKind, Vec<u8>)> =
            Vec::with_capacity(missing_parity.len());
        if !missing_parity.is_empty() {
            let mut all_data: Vec<(DataSlot, &[u8])> =
                Vec::with_capacity(present_data.len() + recovered_data.len());
            all_data.extend_from_slice(&present_data);
            for (slot, buf) in &recovered_data {
                all_data.push((*slot, buf.as_slice()));
            }
            recovered_parity = encode(&all_data, &missing_parity, shard_len);
        }

        let mut out = Vec::with_capacity(missing.len());
        for &id in missing {
            match id {
                ShardId::Data(slot) => {
                    let buf = recovered_data
                        .iter()
                        .find(|(s, _)| *s == slot)
                        .ok_or("missing recovered data shard")?
                        .1
                        .clone();
                    out.push((id, buf));
                }
                ShardId::Parity(kind) => {
                    let buf = recovered_parity
                        .iter()
                        .find(|(k, _)| *k == kind)
                        .ok_or("missing recovered parity shard")?
                        .1
                        .clone();
                    out.push((id, buf));
                }
            }
        }
        Ok(out)
    }
}

/// Maximum single-shard length generated by [`ParityFuzzSpec`] (64 KiB granule).
pub const MAX_PARITY_FUZZ_GRANULE: usize = 64 * 1024;

/// Maximum unaligned buffer offset (`0..64`, covering 16/32/64-byte SIMD lanes).
pub const MAX_ALIGNMENT_OFFSET: usize = 63;

/// Per-iteration total data-byte ceiling across all `N` data shards so both
/// `N = 255` and `shard_len = 64 KiB` remain fast under libFuzzer.
pub const MAX_TOTAL_DATA_BYTES: usize = 256 * 1024;

/// Boundary shard lengths spanning SIMD tail widths (16/32/64 B), sectors,
/// pages, and 64 KiB granules.
pub const BOUNDARY_SHARD_LENS: &[usize] = &[
    0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 129, 255, 256, 511, 512,
    513, 1024, 4096, 8192, 16384, 32768, 65536,
];

/// Structured payload fill pattern drawn from `arbitrary::Unstructured` (`F4`).
///
/// Covers all-zero, all-`0xFF`, constant, alternating, linear gradient,
/// salted repeating motifs, and raw fuzzer bytes without starving input entropy
/// on 64 KiB granules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PayloadMotif {
    Zero,
    AllOnes,
    Constant(u8),
    Alternating(u8, u8),
    Gradient { start: u8, step: u8 },
    Repeated { pattern: Vec<u8>, salt: u8 },
    Raw(Vec<u8>),
}

impl PayloadMotif {
    /// Parse a motif from `u`, capping raw/pattern draws to `max_raw_len` bytes
    /// and degrading cleanly on short/exhausted inputs.
    pub fn from_unstructured(
        u: &mut Unstructured<'_>,
        max_raw_len: usize,
    ) -> arbitrary::Result<Self> {
        let tag: u8 = u.int_in_range(0..=6).unwrap_or(0);
        match tag {
            0 => Ok(Self::Zero),
            1 => Ok(Self::AllOnes),
            2 => Ok(Self::Constant(u.arbitrary().unwrap_or(0xA5))),
            3 => Ok(Self::Alternating(
                u.arbitrary().unwrap_or(0x55),
                u.arbitrary().unwrap_or(0xAA),
            )),
            4 => Ok(Self::Gradient {
                start: u.arbitrary().unwrap_or(0),
                step: u.arbitrary().unwrap_or(1),
            }),
            5 => {
                let salt: u8 = u.arbitrary().unwrap_or(0x3C);
                let cap = max_raw_len.clamp(1, 32);
                let want = u.int_in_range(1..=cap).unwrap_or(1);
                let avail = want.min(u.len());
                let pattern = if avail > 0 {
                    u.bytes(avail)?.to_vec()
                } else {
                    vec![salt.wrapping_add(0x5A)]
                };
                Ok(Self::Repeated { pattern, salt })
            }
            _ => {
                let cap = max_raw_len.min(u.len());
                let want = if cap > 0 {
                    u.int_in_range(0..=cap).unwrap_or(0)
                } else {
                    0
                };
                let take = want.min(u.len());
                let raw = if take > 0 {
                    u.bytes(take)?.to_vec()
                } else {
                    Vec::new()
                };
                Ok(Self::Raw(raw))
            }
        }
    }

    /// Materialize this motif into `dst`.
    pub fn fill(&self, dst: &mut [u8]) {
        match self {
            Self::Zero => dst.fill(0x00),
            Self::AllOnes => dst.fill(0xFF),
            Self::Constant(b) => dst.fill(*b),
            Self::Alternating(a, b) => {
                for (i, byte) in dst.iter_mut().enumerate() {
                    *byte = if i & 1 == 0 { *a } else { *b };
                }
            }
            Self::Gradient { start, step } => {
                let mut cur = *start;
                for byte in dst.iter_mut() {
                    *byte = cur;
                    cur = cur.wrapping_add(*step);
                }
            }
            Self::Repeated { pattern, salt } => {
                if pattern.is_empty() {
                    dst.fill(*salt);
                    return;
                }
                let plen = pattern.len();
                for (i, byte) in dst.iter_mut().enumerate() {
                    let block = (i / plen) as u8;
                    *byte = pattern[i % plen] ^ block.wrapping_mul(*salt);
                }
            }
            Self::Raw(bytes) => {
                if bytes.is_empty() {
                    dst.fill(0);
                    return;
                }
                let take = bytes.len().min(dst.len());
                dst[..take].copy_from_slice(&bytes[..take]);
                if take < dst.len() {
                    // Tile the raw prefix with position-varying XOR so tails
                    // past `bytes.len()` remain non-trivial and deterministic.
                    for i in take..dst.len() {
                        dst[i] = bytes[i % bytes.len()] ^ ((i / bytes.len()) as u8);
                    }
                }
            }
        }
    }
}

/// Specification for one data shard in [`ParityFuzzSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataShardSpec {
    pub slot: DataSlot,
    /// Unaligned sub-slice offset in `0..=63`.
    pub offset: usize,
    pub motif: PayloadMotif,
}

/// Structured `arbitrary::Unstructured` specification for `F4` differential
/// parity fuzzing (consumed by `4E`'s upgraded `fuzz_parity_bytes` /
/// `fuzz_parity_one`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParityFuzzSpec {
    pub data_shards: Vec<DataShardSpec>,
    pub parity_kinds: Vec<ParityKind>,
    /// Per-parity unaligned buffer offsets in `0..=63`.
    pub parity_offsets: Vec<usize>,
    /// Uniform byte length of every shard (`0..=MAX_PARITY_FUZZ_GRANULE`,
    /// capped so `data_shards.len() * shard_len <= MAX_TOTAL_DATA_BYTES`).
    pub shard_len: usize,
    /// Index in `0..data_shards.len()` targeted by delta tests.
    pub delta_target_idx: usize,
    /// Unaligned buffer offset in `0..=63` for the delta buffer.
    pub delta_offset: usize,
    /// Replacement payload motif for delta tests.
    pub delta_motif: PayloadMotif,
    /// Distinct shard indices in `0..(data_shards.len() + parity_kinds.len())`
    /// erased for `reconstruct` testing (length `0..=parity_kinds.len()`).
    pub missing_indices: Vec<usize>,
    /// Index in `0..parity_kinds.len()` targeted for `verify()` flip sensitivity.
    pub flip_parity_idx: usize,
    /// Byte offset (modulo `shard_len`) targeted for `verify()` bit flip.
    pub flip_byte_idx: usize,
    /// Bit mask (`1 << (0..8)`) for `verify()` bit flip.
    pub flip_bit_mask: u8,
    /// Deterministic order-shuffle seed for order-independence verification.
    pub shuffle_seed: u64,
    /// Dirty pre-fill byte written to output buffers prior to encode/reconstruct.
    pub dirty_fill: u8,
}

impl ParityFuzzSpec {
    /// Parse a bounded, valid [`ParityFuzzSpec`] directly from
    /// `arbitrary::Unstructured` (no `#[derive(Arbitrary)]`, no PRNG starvation).
    pub fn from_unstructured(u: &mut Unstructured<'_>) -> arbitrary::Result<Self> {
        // 1. Select unique data slots (`1..=255`, sparse / dense / word-boundary / wide).
        let style: u8 = u.int_in_range(0..=9).unwrap_or(0);
        let mut mask = [0u64; 4];
        let mut add = |slot: u8| {
            if slot <= MAX_DATA_SLOT {
                mask[(slot / 64) as usize] |= 1u64 << (slot % 64);
            }
        };
        match style {
            0..=4 => {
                let n = u.int_in_range(1..=16usize).unwrap_or(1);
                let dense: bool = u.arbitrary().unwrap_or(true);
                if dense {
                    for s in 0..n {
                        add(s as u8);
                    }
                } else {
                    for _ in 0..n {
                        add(u.int_in_range(0..=MAX_DATA_SLOT).unwrap_or(0));
                    }
                }
            }
            5..=7 => {
                let pick: u8 = u.arbitrary().unwrap_or(0xFF);
                for (i, &slot) in WORD_BOUNDARY_SLOTS.iter().enumerate() {
                    if (pick & (1u8 << i)) != 0 {
                        add(slot);
                    }
                }
                let extra = u.int_in_range(0..=4usize).unwrap_or(0);
                for _ in 0..extra {
                    add(u.int_in_range(0..=MAX_DATA_SLOT).unwrap_or(0));
                }
            }
            8 => {
                let target = u.int_in_range(17..=64usize).unwrap_or(17);
                let start = u.int_in_range(0..=MAX_DATA_SLOT).unwrap_or(0) as usize;
                let stride = u.int_in_range(1..=7usize).unwrap_or(1);
                for i in 0..target {
                    add(((start + i * stride) % 255) as u8);
                }
            }
            _ => {
                let n = match u.int_in_range(0..=3u8).unwrap_or(0) {
                    0 => 255,
                    1 => u.int_in_range(192..=255usize).unwrap_or(192),
                    2 => u.int_in_range(65..=191usize).unwrap_or(65),
                    _ => 128,
                };
                let start = u.int_in_range(0..=MAX_DATA_SLOT).unwrap_or(0) as usize;
                for i in 0..n {
                    add(((start + i) % 255) as u8);
                }
            }
        }

        let mut slots: Vec<DataSlot> = Vec::new();
        for (w, &word) in mask.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                slots.push(DataSlot::new((w * 64 + b) as u8).expect("valid data slot"));
                bits &= bits - 1;
            }
        }
        if slots.is_empty() {
            slots.push(DataSlot::new(0).expect("slot 0 valid"));
        }

        // 2. Select non-empty subset of `{P, Q, R}`.
        let subset_idx = u.int_in_range(0..=(PARITY_SUBSETS.len() - 1)).unwrap_or(0);
        let parity_kinds = PARITY_SUBSETS[subset_idx].to_vec();

        // 3. Select shard length (`0..=64 KiB`, bounded by `MAX_TOTAL_DATA_BYTES / N`).
        let max_len = (MAX_TOTAL_DATA_BYTES / slots.len()).min(MAX_PARITY_FUZZ_GRANULE);
        let use_boundary: bool = u.int_in_range(0..=3u8).unwrap_or(1) != 0;
        let raw_len = if use_boundary {
            let idx = u
                .int_in_range(0..=(BOUNDARY_SHARD_LENS.len() - 1))
                .unwrap_or(0);
            BOUNDARY_SHARD_LENS[idx]
        } else {
            u.int_in_range(0..=max_len).unwrap_or(0)
        };
        let shard_len = if raw_len <= max_len {
            raw_len
        } else {
            // Preserve SIMD tail alignment residues when scaling down for wide N.
            let allowed_boundaries: Vec<usize> = BOUNDARY_SHARD_LENS
                .iter()
                .copied()
                .filter(|&l| l <= max_len)
                .collect();
            if allowed_boundaries.is_empty() {
                max_len
            } else {
                allowed_boundaries[raw_len % allowed_boundaries.len()]
            }
        };

        // 4. Per-shard alignment offsets (`0..=63`) and motifs.
        //    For `N <= 16`, give libFuzzer direct per-shard control. For wide
        //    topologies (`17..=255`), draw a compact 8-entry palette so wide
        //    `N = 255` inputs never starve `Unstructured` bytes.
        let per_shard_raw_cap = if slots.len() <= 8 {
            shard_len.min(128)
        } else {
            shard_len.min(16)
        };
        let mut data_shards = Vec::with_capacity(slots.len());
        if slots.len() <= 16 {
            for slot in slots {
                let offset = u.int_in_range(0..=MAX_ALIGNMENT_OFFSET).unwrap_or(0);
                let motif = PayloadMotif::from_unstructured(u, per_shard_raw_cap)?;
                data_shards.push(DataShardSpec {
                    slot,
                    offset,
                    motif,
                });
            }
        } else {
            const PALETTE: usize = 8;
            let mut palette = Vec::with_capacity(PALETTE);
            for _ in 0..PALETTE {
                let offset = u.int_in_range(0..=MAX_ALIGNMENT_OFFSET).unwrap_or(0);
                let motif = PayloadMotif::from_unstructured(u, per_shard_raw_cap)?;
                palette.push((offset, motif));
            }
            for (idx, slot) in slots.into_iter().enumerate() {
                let (base_off, base_motif) = &palette[idx % PALETTE];
                let offset = (*base_off + idx) % (MAX_ALIGNMENT_OFFSET + 1);
                let motif = match base_motif {
                    PayloadMotif::Gradient { start, step } => PayloadMotif::Gradient {
                        start: start.wrapping_add(slot.get()),
                        step: *step,
                    },
                    PayloadMotif::Repeated { pattern, salt } => PayloadMotif::Repeated {
                        pattern: pattern.clone(),
                        salt: salt.wrapping_add(slot.get()),
                    },
                    other => other.clone(),
                };
                data_shards.push(DataShardSpec {
                    slot,
                    offset,
                    motif,
                });
            }
        }
        let mut parity_offsets = Vec::with_capacity(parity_kinds.len());
        for _ in 0..parity_kinds.len() {
            parity_offsets.push(u.int_in_range(0..=MAX_ALIGNMENT_OFFSET).unwrap_or(0));
        }

        // 5. Delta, erasure, bit-flip, and shuffle descriptors.
        let delta_target_idx = u.int_in_range(0..=(data_shards.len() - 1)).unwrap_or(0);
        let delta_offset = u.int_in_range(0..=MAX_ALIGNMENT_OFFSET).unwrap_or(0);
        let delta_motif = PayloadMotif::from_unstructured(u, shard_len.min(128))?;

        let total_shards = data_shards.len() + parity_kinds.len();
        let max_missing = parity_kinds.len().min(total_shards);
        let n_missing = u.int_in_range(0..=max_missing).unwrap_or(0);
        let mut missing_indices = Vec::with_capacity(n_missing);
        for _ in 0..n_missing {
            let mut idx = u.int_in_range(0..=(total_shards - 1)).unwrap_or(0);
            while missing_indices.contains(&idx) {
                idx = (idx + 1) % total_shards;
            }
            missing_indices.push(idx);
        }

        let flip_parity_idx = u.int_in_range(0..=(parity_kinds.len() - 1)).unwrap_or(0);
        let flip_byte_idx = if shard_len == 0 {
            0
        } else {
            u.int_in_range(0..=(shard_len - 1)).unwrap_or(0)
        };
        let flip_bit_mask = 1u8 << u.int_in_range(0..=7u8).unwrap_or(0);
        let shuffle_seed: u64 = u.arbitrary().unwrap_or(0);
        let dirty_fill: u8 = u.arbitrary().unwrap_or(DIRTY_A);

        Ok(Self {
            data_shards,
            parity_kinds,
            parity_offsets,
            shard_len,
            delta_target_idx,
            delta_offset,
            delta_motif,
            missing_indices,
            flip_parity_idx,
            flip_byte_idx,
            flip_bit_mask,
            shuffle_seed,
            dirty_fill,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_oracle_gf256_field_axioms_and_matrix_inverse() {
        // Generator g = 2 has multiplicative order 255 in GF(2^8) / 0x11d.
        assert_eq!(scalar_oracle::gf_pow(2, 255), 1);
        let mut seen = [false; 256];
        for e in 0..255u32 {
            let v = scalar_oracle::gf_pow(2, e);
            assert_ne!(v, 0);
            assert!(!seen[v as usize]);
            seen[v as usize] = true;
        }
        // Fermat inverse and algebraic laws across every non-zero element.
        for a in 1u8..=255 {
            let inv = scalar_oracle::gf_inv(a);
            assert_eq!(scalar_oracle::gf_mul(a, inv), 1);
            assert_eq!(scalar_oracle::gf_mul(inv, a), 1);
            assert_eq!(scalar_oracle::gf_mul(a, 0), 0);
            assert_eq!(scalar_oracle::gf_mul(0, a), 0);
            assert_eq!(scalar_oracle::gf_mul(a, 1), a);
        }
        // R = Q^2 for every valid slot 0..=254.
        for s in 0..=MAX_DATA_SLOT {
            let ds = DataSlot::new(s).unwrap();
            let q = scalar_oracle::coeff(ParityKind::Q, ds);
            let r = scalar_oracle::coeff(ParityKind::R, ds);
            assert_eq!(scalar_oracle::coeff(ParityKind::P, ds), 1);
            assert_eq!(r, scalar_oracle::gf_mul(q, q));
        }
        // Vandermonde 3x3 matrix inversion over sparse slots: M * M^-1 == I.
        let sparse = [0u8, 63, 254].map(|s| DataSlot::new(s).unwrap());
        let mat: Vec<Vec<u8>> = ParityKind::ALL
            .iter()
            .map(|&k| sparse.iter().map(|&s| scalar_oracle::coeff(k, s)).collect())
            .collect();
        let inv = scalar_oracle::invert_matrix(&mat).expect("Vandermonde matrix invertible");
        for (r, mat_row) in mat.iter().enumerate() {
            for c in 0..3 {
                let acc = mat_row.iter().zip(&inv).fold(0u8, |acc, (&m_rk, inv_row)| {
                    acc ^ scalar_oracle::gf_mul(m_rk, inv_row[c])
                });
                assert_eq!(acc, u8::from(r == c));
            }
        }
        // Singular matrix returns None.
        assert!(scalar_oracle::invert_matrix(&[vec![1, 2], vec![2, 4]]).is_none());
    }

    #[test]
    fn scalar_oracle_matches_parity_code_encode_delta_and_reconstruct() {
        let slots: Vec<DataSlot> = [0u8, 1, 63, 64, 127, 128, 191, 254]
            .into_iter()
            .map(|s| DataSlot::new(s).unwrap())
            .collect();
        let mut rng = substream(0xF4_0001, "oracle-vs-codec");

        for &kinds in PARITY_SUBSETS {
            let mut code = ParityCode::with_slots(&slots, kinds).unwrap();
            for &len in &[
                1usize, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 513, 4096,
            ] {
                let data_vecs: Vec<Vec<u8>> = (0..slots.len())
                    .map(|_| (0..len).map(|_| rng.random()).collect())
                    .collect();
                let data_shards: Vec<DataShard<'_>> = slots
                    .iter()
                    .zip(&data_vecs)
                    .map(|(&s, v)| DataShard::new(s, v.as_slice()))
                    .collect();
                let oracle_data: Vec<(DataSlot, &[u8])> = slots
                    .iter()
                    .zip(&data_vecs)
                    .map(|(&s, v)| (s, v.as_slice()))
                    .collect();

                // 1. Encode matches scalar oracle byte-for-byte.
                let mut par_vecs: Vec<Vec<u8>> = kinds.iter().map(|_| vec![0xA5; len]).collect();
                {
                    let mut par_mut: Vec<ParityShardMut<'_>> = kinds
                        .iter()
                        .zip(&mut par_vecs)
                        .map(|(&k, v)| ParityShardMut::new(k, v.as_mut_slice()))
                        .collect();
                    code.encode(&data_shards, &mut par_mut).unwrap();
                }
                let oracle_par = scalar_oracle::encode(&oracle_data, kinds, len);
                for (i, &k) in kinds.iter().enumerate() {
                    assert_eq!(oracle_par[i].0, k);
                    assert_eq!(
                        par_vecs[i], oracle_par[i].1,
                        "encode mismatch for kinds={kinds:?} len={len} parity={k:?}"
                    );
                }

                // 2. encode_delta matches scalar oracle byte-for-byte.
                let delta_slot = slots[len % slots.len()];
                let delta_buf: Vec<u8> = (0..len).map(|_| rng.random()).collect();
                let mut codec_deltas: Vec<Vec<u8>> =
                    kinds.iter().map(|_| vec![0x5A; len]).collect();
                {
                    let mut out_mut: Vec<ParityShardMut<'_>> = kinds
                        .iter()
                        .zip(&mut codec_deltas)
                        .map(|(&k, v)| ParityShardMut::new(k, v.as_mut_slice()))
                        .collect();
                    code.encode_delta(delta_slot, &delta_buf, &mut out_mut)
                        .unwrap();
                }
                let oracle_deltas = scalar_oracle::encode_delta(delta_slot, &delta_buf, kinds);
                for (i, &k) in kinds.iter().enumerate() {
                    assert_eq!(
                        codec_deltas[i], oracle_deltas[i].1,
                        "encode_delta mismatch for slot={delta_slot:?} parity={k:?} len={len}"
                    );
                }

                // 3. Reconstruct 1..=P erasures (data-only, parity-only, mixed).
                let mut all_shards: Vec<(ShardId, &[u8])> = Vec::new();
                for (&s, v) in slots.iter().zip(&data_vecs) {
                    all_shards.push((ShardId::Data(s), v.as_slice()));
                }
                for (&k, v) in kinds.iter().zip(&par_vecs) {
                    all_shards.push((ShardId::Parity(k), v.as_slice()));
                }

                let erasure_sets: Vec<Vec<usize>> = match kinds.len() {
                    1 => vec![vec![0], vec![slots.len() - 1], vec![slots.len()]],
                    2 => vec![
                        vec![0, slots.len() - 1],
                        vec![2, slots.len()],
                        vec![slots.len(), slots.len() + 1],
                    ],
                    _ => vec![
                        vec![0, 3, slots.len() - 1],
                        vec![1, 5, slots.len() + 1],
                        vec![4, slots.len(), slots.len() + 2],
                    ],
                };
                for missing_idx in erasure_sets {
                    let present_codec: Vec<Shard<'_>> = all_shards
                        .iter()
                        .enumerate()
                        .filter(|(idx, _)| !missing_idx.contains(idx))
                        .map(|(_, &(id, bytes))| Shard::new(id, bytes))
                        .collect();
                    let present_oracle: Vec<(ShardId, &[u8])> = all_shards
                        .iter()
                        .enumerate()
                        .filter(|(idx, _)| !missing_idx.contains(idx))
                        .map(|(_, &pair)| pair)
                        .collect();
                    let missing_ids: Vec<ShardId> =
                        missing_idx.iter().map(|&idx| all_shards[idx].0).collect();

                    let mut codec_out: Vec<Vec<u8>> =
                        missing_ids.iter().map(|_| vec![0xEE; len]).collect();
                    {
                        let mut missing_mut: Vec<ShardMut<'_>> = missing_ids
                            .iter()
                            .zip(&mut codec_out)
                            .map(|(&id, v)| ShardMut::new(id, v.as_mut_slice()))
                            .collect();
                        code.reconstruct(&present_codec, &mut missing_mut).unwrap();
                    }
                    let oracle_out =
                        scalar_oracle::reconstruct_missing(&present_oracle, &missing_ids, len)
                            .expect("scalar oracle reconstruct");

                    for (m, &orig_idx) in missing_idx.iter().enumerate() {
                        assert_eq!(oracle_out[m].0, all_shards[orig_idx].0);
                        assert_eq!(
                            oracle_out[m].1.as_slice(),
                            all_shards[orig_idx].1,
                            "oracle reconstruct failed to match original shard"
                        );
                        assert_eq!(
                            codec_out[m], oracle_out[m].1,
                            "codec reconstruct diverged from scalar oracle"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn parity_fuzz_spec_unstructured_covers_full_space_and_matches_oracle() {
        // Empty and tiny inputs must never error or panic.
        for short in [&[][..], &[0u8][..], &[0xFF, 0x01][..]] {
            let mut u = Unstructured::new(short);
            let spec = ParityFuzzSpec::from_unstructured(&mut u).expect("short input valid");
            assert!(!spec.data_shards.is_empty() && spec.data_shards.len() <= 255);
            assert!(!spec.parity_kinds.is_empty() && spec.parity_kinds.len() <= 3);
            assert!(spec.shard_len <= MAX_PARITY_FUZZ_GRANULE);
        }

        let mut rng = substream(0xF4_0002, "unstructured-spec");
        let mut saw_high_offset = false;
        let mut saw_wide = false;
        let mut saw_large_granule = false;

        for round in 0..128usize {
            let input_len = rng.random_range(0..=512usize);
            let mut raw = vec![0u8; input_len];
            rng.fill(raw.as_mut_slice());
            let mut u = Unstructured::new(&raw);
            let spec = ParityFuzzSpec::from_unstructured(&mut u).expect("spec parses");

            assert!((1..=255).contains(&spec.data_shards.len()));
            assert!((1..=3).contains(&spec.parity_kinds.len()));
            assert!(spec.shard_len <= MAX_PARITY_FUZZ_GRANULE);
            assert!(spec.data_shards.len() * spec.shard_len <= MAX_TOTAL_DATA_BYTES);
            for ds in &spec.data_shards {
                assert!(ds.offset <= MAX_ALIGNMENT_OFFSET);
                if ds.offset >= 32 {
                    saw_high_offset = true;
                }
            }
            if spec.data_shards.len() > 64 {
                saw_wide = true;
            }
            if spec.shard_len >= 16 * 1024 {
                saw_large_granule = true;
            }

            // Spot-check ParityCode vs scalar_oracle on non-zero specs.
            if round < 24 && spec.shard_len > 0 && spec.data_shards.len() * spec.shard_len <= 16384
            {
                let slots: Vec<DataSlot> = spec.data_shards.iter().map(|d| d.slot).collect();
                let code = ParityCode::with_slots(&slots, &spec.parity_kinds).unwrap();
                let data_bufs: Vec<GuardedBuf> = spec
                    .data_shards
                    .iter()
                    .map(|ds| {
                        let mut gb = GuardedBuf::new(ds.offset, spec.shard_len, 0);
                        ds.motif.fill(gb.slice_mut());
                        gb
                    })
                    .collect();
                let d_shards: Vec<DataShard<'_>> = spec
                    .data_shards
                    .iter()
                    .zip(&data_bufs)
                    .map(|(ds, gb)| DataShard::new(ds.slot, gb.slice()))
                    .collect();
                let oracle_d: Vec<(DataSlot, &[u8])> = spec
                    .data_shards
                    .iter()
                    .zip(&data_bufs)
                    .map(|(ds, gb)| (ds.slot, gb.slice()))
                    .collect();
                let mut par_bufs: Vec<GuardedBuf> = spec
                    .parity_offsets
                    .iter()
                    .map(|&off| GuardedBuf::new(off, spec.shard_len, spec.dirty_fill))
                    .collect();
                {
                    let mut p_mut: Vec<ParityShardMut<'_>> = spec
                        .parity_kinds
                        .iter()
                        .zip(&mut par_bufs)
                        .map(|(&k, gb)| ParityShardMut::new(k, gb.slice_mut()))
                        .collect();
                    code.encode(&d_shards, &mut p_mut).unwrap();
                }
                let oracle_p = scalar_oracle::encode(&oracle_d, &spec.parity_kinds, spec.shard_len);
                for (i, gb) in par_bufs.iter().enumerate() {
                    gb.assert_guards("spec oracle check");
                    assert_eq!(gb.slice(), oracle_p[i].1.as_slice());
                }
            }
        }

        assert!(saw_high_offset, "expected alignment offsets >= 32 in 0..64");
        assert!(saw_wide, "expected wide N > 64 topologies");
        assert!(
            saw_large_granule,
            "expected large granules >= 16 KiB up to 64 KiB"
        );
    }
}
