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
