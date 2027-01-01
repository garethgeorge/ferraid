//! Pure, panic-free `&[u8]` property/invariant parity fuzz entrypoint and
//! deterministic `ChaCha8Rng` parity fuzz driver.
//!
//! Exercises `ParityCode` across arbitrary topologies, lengths,
//! unaligned sub-slice offsets, dirty outputs flanked by sentinel guard bytes,
//! shuffled argument orders, multi-step deltas, bit-flip sensitivity, erasure
//! reconstructions, and adversarial error paths.
//!
//! Designed for BOTH:
//! - Coverage-guided libFuzzer (Bolero target `fuzz_parity` in `crates/ferraid-fuzz`), and
//! - Host-native deterministic fuzzing via [`fuzz_parity_one`].
//!
//! Determinism: `fuzz_parity_one` uses strictly `ChaCha8Rng` via
//! [`crate::substream`]; zero wall clock, zero OS entropy, zero `SmallRng`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use arbitrary::Unstructured;
use ferraid_core::parity::{
    DataShard, DataSlot, MAX_DATA_SLOT, Parities, ParityCode, ParityError, ParityKind, ShardRole,
    SolveRequest, UpdateRequest, VerifyRequest,
};
use rand::Rng;

use crate::fuzz::Failure;
use crate::parser_fuzz::{panic_payload_message, rand_bytes};
use crate::seed::splitmix64;
use crate::substream;
use crate::testkit::mutate_bytes;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FuzzShardId {
    Data(DataSlot),
    Parity(ParityKind),
}

fn parities_for_kinds<T: Default>(
    parity_kinds: &[ParityKind],
    mut f: impl FnMut(usize, ParityKind) -> T,
) -> Parities<T> {
    Parities::from_fn(|pk| match parity_kinds.iter().position(|&k| k == pk) {
        Some(idx) => f(idx, pk),
        None => T::default(),
    })
}

const GUARD_LEN: usize = 16;
const DIRTY_A: u8 = 0xA5;
const DIRTY_B: u8 = 0x5A;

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

crate::define_fuzz_summary! {
    /// Aggregate counters produced by [`fuzz_parity_one`].
    pub struct ParityFuzzSummary {
        pub inputs: u64 => "inputs",
        pub topologies: u64 => "topologies",
        pub high_slot_topologies: u64 => "high_slot",
        pub max_data_disks: usize [max] => "max_n",
        pub zero_len_inputs: u64 => "zero_len",
        @section "ops" {
            pub encode_ops: u64 => "encode",
            pub verify_ops: u64 => "verify",
            pub verify_flip_ops: u64 => "flip",
            pub encode_delta_ops: u64 => "encode_delta",
            pub apply_delta_ops: u64 => "apply_delta",
            pub reconstruct_ops: u64 => "reconstruct",
            pub over_tolerance_ops: u64 => "over_tol",
            pub adversarial_ops: u64 => "adversarial",
        }
    }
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

fn check_constructor_adversarial(
    u: &mut Unstructured<'_>,
    stats: &mut Option<&mut ParityFuzzSummary>,
) {
    let raw_slot: u8 = u.arbitrary().unwrap_or(255);
    if raw_slot > MAX_DATA_SLOT {
        assert_eq!(
            DataSlot::new(raw_slot),
            Err(ParityError::InvalidDataSlot { slot: raw_slot })
        );
    } else {
        assert_eq!(DataSlot::new(raw_slot).unwrap().get(), raw_slot);
    }

    let raw_pk: u8 = u.arbitrary().unwrap_or(3);
    match raw_pk {
        0 => assert_eq!(ParityKind::try_from(raw_pk), Ok(ParityKind::P)),
        1 => assert_eq!(ParityKind::try_from(raw_pk), Ok(ParityKind::Q)),
        2 => assert_eq!(ParityKind::try_from(raw_pk), Ok(ParityKind::R)),
        other => assert_eq!(
            ParityKind::try_from(other),
            Err(ParityError::InvalidParitySlot { slot: other })
        ),
    }

    let mode = u.int_in_range(0..=5u8).unwrap_or(0);
    let s0 = DataSlot::new(0).unwrap();
    let s1 = DataSlot::new(u.int_in_range(0..=MAX_DATA_SLOT).unwrap_or(0)).unwrap();
    let pk0 = ParityKind::ALL[u.int_in_range(0..=2usize).unwrap_or(0)];
    let (slots, kinds, expected_err): (Vec<DataSlot>, Vec<ParityKind>, ParityError) = match mode {
        0 => (vec![], vec![pk0], ParityError::NoDataDisks),
        1 => (vec![s0], vec![], ParityError::NoParityDisks),
        2 => (
            vec![s1, s1],
            vec![pk0],
            ParityError::DuplicateDataSlot { slot: s1 },
        ),
        3 => (
            vec![s0],
            vec![pk0, pk0],
            ParityError::DuplicateParityKind { kind: pk0 },
        ),
        4 => (
            vec![s0],
            vec![ParityKind::P, ParityKind::Q, ParityKind::R, ParityKind::P],
            ParityError::UnsupportedShardCount {
                num_data: 1,
                num_parity: 4,
            },
        ),
        _ => (
            (0..=254u8)
                .map(|s| DataSlot::new(s).unwrap())
                .chain(std::iter::once(s0))
                .collect(),
            vec![pk0],
            ParityError::UnsupportedShardCount {
                num_data: 256,
                num_parity: 1,
            },
        ),
    };
    let r = ParityCode::with_slots(&slots, &kinds).map(|_| ());
    assert_eq!(
        r,
        Err(expected_err),
        "unexpected constructor result in mode {mode}"
    );

    if let Some(s) = stats.as_deref_mut() {
        s.adversarial_ops += 1;
    }
}

fn check_zero_len_errors(code: &ParityCode, data_slots: &[DataSlot], parity_kinds: &[ParityKind]) {
    let empty: [u8; 0] = [];
    let mut d_solve: Vec<DataShard<ShardRole<'_>>> = data_slots
        .iter()
        .map(|&s| DataShard::new(s, ShardRole::Input(&empty)))
        .collect();
    let mut p_mut_vecs: Vec<Vec<u8>> = vec![Vec::new(); parity_kinds.len()];
    let p_solve: Parities<ShardRole<'_>> = parity_kinds
        .iter()
        .zip(p_mut_vecs.iter_mut())
        .map(|(&k, v)| (k, ShardRole::Output(v.as_mut_slice())))
        .collect();
    assert_eq!(
        code.solve(SolveRequest {
            data: &mut d_solve,
            parity: p_solve,
        }),
        Err(ParityError::EmptyShard)
    );

    let p_upd: Parities<Option<&mut [u8]>> = parity_kinds
        .iter()
        .zip(p_mut_vecs.iter_mut())
        .map(|(&k, v)| (k, Some(v.as_mut_slice())))
        .collect();
    assert_eq!(
        code.update(UpdateRequest {
            slot: data_slots[0],
            old: &empty,
            new: &empty,
            parity: p_upd,
        }),
        Err(ParityError::EmptyShard)
    );

    let mut empty_mut: [u8; 0] = [];
    let p_single = Parities::default().with(parity_kinds[0], Some(empty_mut.as_mut_slice()));
    assert_eq!(
        code.update(UpdateRequest {
            slot: data_slots[0],
            old: &empty,
            new: &empty,
            parity: p_single,
        }),
        Err(ParityError::EmptyShard)
    );

    let d_verify: Vec<DataShard<Option<&'_ [u8]>>> = data_slots
        .iter()
        .map(|&s| DataShard::new(s, Some(&empty[..])))
        .collect();
    let p_verify = parities_for_kinds(parity_kinds, |_, _| Some(&empty[..]));
    assert_eq!(
        code.verify(VerifyRequest {
            data: &d_verify,
            parity: p_verify,
        }),
        Err(ParityError::EmptyShard)
    );

    let mut empty_data_out: [u8; 0] = [];
    let mut empty_data_out_opt = Some(&mut empty_data_out[..]);
    let mut d_recon: Vec<DataShard<ShardRole<'_>>> = data_slots
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            if i == 0 {
                DataShard::new(s, ShardRole::Output(empty_data_out_opt.take().unwrap()))
            } else {
                DataShard::new(s, ShardRole::Input(&empty[..]))
            }
        })
        .collect();
    let p_recon = parities_for_kinds(parity_kinds, |_, _| ShardRole::Input(&empty[..]));
    assert_eq!(
        code.solve(SolveRequest {
            data: &mut d_recon,
            parity: p_recon,
        }),
        Err(ParityError::EmptyShard)
    );
}

/// Pure, panic-free `&[u8]` entrypoint for libFuzzer (`fuzz_parity`) and the
/// deterministic host-native driver ([`fuzz_parity_one`]).
pub fn fuzz_parity_bytes(data: &[u8]) {
    fuzz_parity_bytes_inner(data, None);
}

fn fuzz_parity_bytes_inner(data: &[u8], mut stats: Option<&mut ParityFuzzSummary>) {
    let mut u = Unstructured::new(data);
    if let Some(s) = stats.as_deref_mut() {
        s.inputs += 1;
    }

    // Parse spec from byte 0 so compact seeds align directly with ParityFuzzSpec.
    let spec = ParityFuzzSpec::from_unstructured(&mut u).expect("ParityFuzzSpec always succeeds");
    check_constructor_adversarial(&mut u, &mut stats);
    let data_slots: Vec<DataSlot> = spec.data_shards.iter().map(|d| d.slot).collect();
    let parity_kinds = spec.parity_kinds.clone();
    let len = spec.shard_len;

    let code = ParityCode::with_slots(&data_slots, &parity_kinds).expect("valid topology");

    if let Some(s) = stats.as_deref_mut() {
        s.topologies += 1;
        s.max_data_disks = s.max_data_disks.max(data_slots.len());
        if data_slots.iter().any(|ds| ds.get() >= 64) {
            s.high_slot_topologies += 1;
        }
    }

    if len == 0 {
        check_zero_len_errors(&code, &data_slots, &parity_kinds);
        if let Some(s) = stats.as_deref_mut() {
            s.zero_len_inputs += 1;
        }
        return;
    }

    let data_bufs: Vec<GuardedBuf> = spec
        .data_shards
        .iter()
        .map(|ds| {
            let mut b = GuardedBuf::new(ds.offset, len, 0);
            ds.motif.fill(b.slice_mut());
            b
        })
        .collect();
    let mut parity_bufs: Vec<GuardedBuf> = spec
        .parity_offsets
        .iter()
        .map(|&off| GuardedBuf::new(off, len, spec.dirty_fill))
        .collect();

    // 1. Shuffled solve (encode) + guard check + independent scalar oracle verification.
    let mut d_order: Vec<usize> = (0..data_slots.len()).collect();
    shuffle_with_seed(&mut d_order, spec.shuffle_seed);
    {
        let mut shuffled_data: Vec<DataShard<ShardRole<'_>>> = d_order
            .iter()
            .map(|&i| DataShard::new(data_slots[i], ShardRole::Input(data_bufs[i].slice())))
            .collect();
        let mut opts: Vec<Option<&mut [u8]>> = parity_bufs
            .iter_mut()
            .map(|b| Some(b.slice_mut()))
            .collect();
        let p_roles = parities_for_kinds(&parity_kinds, |idx, _| {
            ShardRole::Output(opts[idx].take().unwrap())
        });
        code.solve(SolveRequest {
            data: &mut shuffled_data,
            parity: p_roles,
        })
        .expect("solve (encode) must succeed");
    }
    for buf in &parity_bufs {
        buf.assert_guards("encode");
    }

    // Order-independence against canonical solve (encode).
    let mut canonical_par: Vec<GuardedBuf> = (0..parity_kinds.len())
        .map(|_| GuardedBuf::new(0, len, !spec.dirty_fill))
        .collect();
    {
        let mut canonical_data: Vec<DataShard<ShardRole<'_>>> = data_slots
            .iter()
            .enumerate()
            .map(|(i, &s)| DataShard::new(s, ShardRole::Input(data_bufs[i].slice())))
            .collect();
        let mut opts: Vec<Option<&mut [u8]>> = canonical_par
            .iter_mut()
            .map(|b| Some(b.slice_mut()))
            .collect();
        let p_roles = parities_for_kinds(&parity_kinds, |idx, _| {
            ShardRole::Output(opts[idx].take().unwrap())
        });
        code.solve(SolveRequest {
            data: &mut canonical_data,
            parity: p_roles,
        })
        .expect("canonical solve (encode) must succeed");
    }
    for (j, (a, b)) in parity_bufs.iter().zip(&canonical_par).enumerate() {
        assert_eq!(
            a.slice(),
            b.slice(),
            "encode order-independence mismatch on parity {:?} (len={len})",
            parity_kinds[j]
        );
    }

    // Cross-check full-length encode against the independent scalar GF(2^8) oracle.
    let oracle_data: Vec<(DataSlot, &[u8])> = data_slots
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, data_bufs[i].slice()))
        .collect();
    let oracle_p = scalar_oracle::encode(&oracle_data, &parity_kinds, len);
    for (j, (_, op)) in oracle_p.iter().enumerate() {
        assert_eq!(
            parity_bufs[j].slice(),
            op.as_slice(),
            "encode mismatch vs scalar_oracle parity {:?} (len={len})",
            parity_kinds[j]
        );
    }
    if let Some(s) = stats.as_deref_mut() {
        s.encode_ops += 1;
    }

    // 2. Verify clean + 1-bit flip sensitivity (and degraded verify when P >= 2).
    {
        let d_shards: Vec<DataShard<Option<&'_ [u8]>>> = d_order
            .iter()
            .map(|&i| DataShard::new(data_slots[i], Some(data_bufs[i].slice())))
            .collect();
        let p_shards = parities_for_kinds(&parity_kinds, |j, _| Some(parity_bufs[j].slice()));
        assert_eq!(
            code.verify(VerifyRequest {
                data: &d_shards,
                parity: p_shards,
            }),
            Ok(true),
            "clean verify failed"
        );
    }
    if parity_kinds.len() >= 2 && !data_slots.is_empty() {
        let missing_data = (parity_kinds.len() - 1).min(data_slots.len());
        let d_shards: Vec<DataShard<Option<&'_ [u8]>>> = data_slots
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let opt = if i < missing_data {
                    None
                } else {
                    Some(data_bufs[i].slice())
                };
                DataShard::new(s, opt)
            })
            .collect();
        let p_shards = parities_for_kinds(&parity_kinds, |j, _| Some(parity_bufs[j].slice()));
        assert_eq!(
            code.verify(VerifyRequest {
                data: &d_shards,
                parity: p_shards,
            }),
            Ok(true),
            "degraded verify failed (missing_data={missing_data}, P={})",
            parity_kinds.len()
        );
    }
    if let Some(s) = stats.as_deref_mut() {
        s.verify_ops += 1;
    }
    {
        let flip_j = spec.flip_parity_idx;
        let flip_byte = spec.flip_byte_idx;
        let mut flipped = GuardedBuf::new(spec.parity_offsets[flip_j], len, 0);
        flipped
            .slice_mut()
            .copy_from_slice(parity_bufs[flip_j].slice());
        flipped.slice_mut()[flip_byte] ^= spec.flip_bit_mask;
        let d_shards: Vec<DataShard<Option<&'_ [u8]>>> = data_slots
            .iter()
            .enumerate()
            .map(|(i, &s)| DataShard::new(s, Some(data_bufs[i].slice())))
            .collect();
        let p_shards = parities_for_kinds(&parity_kinds, |j, _| {
            if j == flip_j {
                Some(flipped.slice())
            } else {
                Some(parity_bufs[j].slice())
            }
        });
        assert_eq!(
            code.verify(VerifyRequest {
                data: &d_shards,
                parity: p_shards,
            }),
            Ok(false),
            "verify missed 1-bit flip on parity {:?} byte {flip_byte}",
            parity_kinds[flip_j]
        );
        flipped.assert_guards("verify_flip");
    }
    if let Some(s) = stats.as_deref_mut() {
        s.verify_flip_ops += 1;
    }

    // 3. In-place parity update (`code.update`) cross-checked against both
    //    `scalar_oracle::encode_delta` and `verify` with updated data.
    let target_i = spec.delta_target_idx;
    let target_slot = data_slots[target_i];
    let mut new_buf = GuardedBuf::new(spec.delta_offset, len, 0);
    spec.delta_motif.fill(new_buf.slice_mut());
    let mut delta_buf = GuardedBuf::new(spec.delta_offset, len, 0);
    for (dst, (&o, &n)) in delta_buf
        .slice_mut()
        .iter_mut()
        .zip(data_bufs[target_i].slice().iter().zip(new_buf.slice()))
    {
        *dst = o ^ n;
    }
    let oracle_d = scalar_oracle::encode_delta(target_slot, delta_buf.slice(), &parity_kinds);

    // 3a. Multi-parity update (maps to `encode_delta_ops`).
    let mut updated_par: Vec<GuardedBuf> = (0..parity_kinds.len())
        .map(|j| {
            let mut b = GuardedBuf::new(spec.parity_offsets[j], len, 0);
            b.slice_mut().copy_from_slice(parity_bufs[j].slice());
            b
        })
        .collect();
    {
        let mut opts: Vec<Option<&mut [u8]>> = updated_par
            .iter_mut()
            .map(|b| Some(b.slice_mut()))
            .collect();
        let p_upd = parities_for_kinds(&parity_kinds, |idx, _| opts[idx].take());
        code.update(UpdateRequest {
            slot: target_slot,
            old: data_bufs[target_i].slice(),
            new: new_buf.slice(),
            parity: p_upd,
        })
        .expect("update (all configured parities) must succeed");
    }
    for (j, (_, od)) in oracle_d.iter().enumerate() {
        updated_par[j].assert_guards("update_all");
        for (k, (&got, (&old_p, &dp))) in updated_par[j]
            .slice()
            .iter()
            .zip(parity_bufs[j].slice().iter().zip(od.iter()))
            .enumerate()
        {
            assert_eq!(
                got,
                old_p ^ dp,
                "updated_par != parity ^ oracle_delta on parity {:?} byte {k}",
                parity_kinds[j]
            );
        }
    }
    data_bufs[target_i].assert_guards("update_old_immutable");
    // Zero-parity update is a validated no-op.
    assert_eq!(
        code.update(UpdateRequest {
            slot: target_slot,
            old: data_bufs[target_i].slice(),
            new: new_buf.slice(),
            parity: Parities::default(),
        }),
        Ok(())
    );
    if let Some(s) = stats.as_deref_mut() {
        s.encode_delta_ops += 1;
    }

    // 3b. Single-parity update per configured kind (maps to `apply_delta_ops`).
    let mut single_par: Vec<GuardedBuf> = (0..parity_kinds.len())
        .map(|j| {
            let mut b = GuardedBuf::new(spec.parity_offsets[j], len, 0);
            b.slice_mut().copy_from_slice(parity_bufs[j].slice());
            b
        })
        .collect();
    for (j, &pk) in parity_kinds.iter().enumerate() {
        let p_single = Parities::default().with(pk, Some(single_par[j].slice_mut()));
        code.update(UpdateRequest {
            slot: target_slot,
            old: data_bufs[target_i].slice(),
            new: new_buf.slice(),
            parity: p_single,
        })
        .expect("single-parity update must succeed");
        single_par[j].assert_guards("update_single");
        assert_eq!(
            single_par[j].slice(),
            updated_par[j].slice(),
            "single-parity update diverged from multi-parity update on {:?}",
            pk
        );
    }
    {
        let updated_data: Vec<DataShard<Option<&'_ [u8]>>> = data_slots
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let sl = if i == target_i {
                    new_buf.slice()
                } else {
                    data_bufs[i].slice()
                };
                DataShard::new(s, Some(sl))
            })
            .collect();
        let p_shards = parities_for_kinds(&parity_kinds, |j, _| Some(updated_par[j].slice()));
        assert_eq!(
            code.verify(VerifyRequest {
                data: &updated_data,
                parity: p_shards,
            }),
            Ok(true),
            "update diverged from updated data"
        );
    }
    if let Some(s) = stats.as_deref_mut() {
        s.apply_delta_ops += 1;
    }

    // 4. Erasure reconstruction (0..=P missing) verified against exact original bytes.
    if !spec.missing_indices.is_empty() {
        let all_ids: Vec<(FuzzShardId, &[u8])> = data_slots
            .iter()
            .enumerate()
            .map(|(i, &s)| (FuzzShardId::Data(s), data_bufs[i].slice()))
            .chain(
                parity_kinds
                    .iter()
                    .enumerate()
                    .map(|(j, &pk)| (FuzzShardId::Parity(pk), parity_bufs[j].slice())),
            )
            .collect();
        let mut missing_bufs: Vec<GuardedBuf> = spec
            .missing_indices
            .iter()
            .map(|_| GuardedBuf::new(spec.delta_offset, len, DIRTY_B))
            .collect();
        {
            let mut m_opts: Vec<Option<&mut [u8]>> = missing_bufs
                .iter_mut()
                .map(|b| Some(b.slice_mut()))
                .collect();
            let mut d_solve: Vec<DataShard<ShardRole<'_>>> = d_order
                .iter()
                .map(|&i| {
                    let s = data_slots[i];
                    let role = match spec.missing_indices.iter().position(|&idx| idx == i) {
                        Some(pos) => ShardRole::Output(m_opts[pos].take().unwrap()),
                        None => ShardRole::Input(data_bufs[i].slice()),
                    };
                    DataShard::new(s, role)
                })
                .collect();
            let p_base = data_slots.len();
            let p_solve = parities_for_kinds(&parity_kinds, |j, _| {
                let global_idx = p_base + j;
                match spec
                    .missing_indices
                    .iter()
                    .position(|&idx| idx == global_idx)
                {
                    Some(pos) => ShardRole::Output(m_opts[pos].take().unwrap()),
                    None => ShardRole::Input(parity_bufs[j].slice()),
                }
            });
            code.solve(SolveRequest {
                data: &mut d_solve,
                parity: p_solve,
            })
            .expect("within-tolerance solve (reconstruct) must succeed");
        }
        for (slot_pos, (&idx, buf)) in spec.missing_indices.iter().zip(&missing_bufs).enumerate() {
            buf.assert_guards("reconstruct");
            assert_eq!(
                buf.slice(),
                all_ids[idx].1,
                "reconstruct mismatch on shard {:?} (slot_pos={slot_pos}, len={len})",
                all_ids[idx].0
            );
        }
        if let Some(s) = stats.as_deref_mut() {
            s.reconstruct_ops += 1;
        }
    }

    // 5. Over-tolerance erasure (missing_indices + extra up to P + 1) must return
    //    Err(InsufficientParity { needed, present }).
    {
        let p_base = data_slots.len();
        let total = p_base + parity_kinds.len();
        let n_miss = parity_kinds.len() + 1;
        let mut over_missing = spec.missing_indices.clone();
        for idx in 0..total {
            if over_missing.len() == n_miss {
                break;
            }
            if !over_missing.contains(&idx) {
                over_missing.push(idx);
            }
        }
        let missing_data = over_missing.iter().filter(|&&idx| idx < p_base).count();
        let present_parity = (0..parity_kinds.len())
            .filter(|&j| !over_missing.contains(&(p_base + j)))
            .count();

        let mut out_vecs: Vec<Vec<u8>> = vec![vec![0u8; len]; n_miss];
        let mut m_opts: Vec<Option<&mut [u8]>> = out_vecs
            .iter_mut()
            .map(|v| Some(v.as_mut_slice()))
            .collect();
        let mut d_solve: Vec<DataShard<ShardRole<'_>>> = data_slots
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let role = match over_missing.iter().position(|&idx| idx == i) {
                    Some(pos) => ShardRole::Output(m_opts[pos].take().unwrap()),
                    None => ShardRole::Input(data_bufs[i].slice()),
                };
                DataShard::new(s, role)
            })
            .collect();
        let p_solve = parities_for_kinds(&parity_kinds, |j, _| {
            let global_idx = p_base + j;
            match over_missing.iter().position(|&idx| idx == global_idx) {
                Some(pos) => ShardRole::Output(m_opts[pos].take().unwrap()),
                None => ShardRole::Input(parity_bufs[j].slice()),
            }
        });
        assert_eq!(
            code.solve(SolveRequest {
                data: &mut d_solve,
                parity: p_solve,
            }),
            Err(ParityError::InsufficientParity {
                needed: missing_data,
                present: present_parity,
            })
        );
        if let Some(s) = stats.as_deref_mut() {
            s.over_tolerance_ops += 1;
        }
    }

    // 6. Adversarial error checks (NoOutputShards, IncompleteDataSet,
    //    UnknownDataSlot, verify InsufficientParity).
    {
        let mut d_all_in: Vec<DataShard<ShardRole<'_>>> = data_slots
            .iter()
            .enumerate()
            .map(|(i, &s)| DataShard::new(s, ShardRole::Input(data_bufs[i].slice())))
            .collect();
        let p_all_in = parities_for_kinds(&parity_kinds, |j, _| {
            ShardRole::Input(parity_bufs[j].slice())
        });
        assert_eq!(
            code.solve(SolveRequest {
                data: &mut d_all_in,
                parity: p_all_in,
            }),
            Err(ParityError::NoOutputShards)
        );
    }
    if data_slots.len() > 1 {
        let d_shards: Vec<DataShard<Option<&'_ [u8]>>> = data_slots[1..]
            .iter()
            .enumerate()
            .map(|(i, &s)| DataShard::new(s, Some(data_bufs[i + 1].slice())))
            .collect();
        let p_shards = parities_for_kinds(&parity_kinds, |j, _| Some(parity_bufs[j].slice()));
        assert_eq!(
            code.verify(VerifyRequest {
                data: &d_shards,
                parity: p_shards,
            }),
            Err(ParityError::IncompleteDataSet)
        );
    }
    {
        // verify requires present_parity >= missing_data + 1 when missing_data > 0.
        let d_shards: Vec<DataShard<Option<&'_ [u8]>>> = data_slots
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let opt = if i == 0 {
                    None
                } else {
                    Some(data_bufs[i].slice())
                };
                DataShard::new(s, opt)
            })
            .collect();
        assert_eq!(
            code.verify(VerifyRequest {
                data: &d_shards,
                parity: Parities::default(),
            }),
            Err(ParityError::InsufficientParity {
                needed: 2,
                present: 0,
            })
        );
    }
    if data_slots.len() < 255 {
        let mut used = [false; 255];
        for &s in &data_slots {
            used[s.get() as usize] = true;
        }
        let absent_slot =
            DataSlot::new(used.iter().position(|&b| !b).expect("unused slot") as u8).unwrap();
        let mut p_out = vec![vec![0u8; len]; parity_kinds.len()];
        let p_upd: Parities<Option<&mut [u8]>> = parity_kinds
            .iter()
            .zip(p_out.iter_mut())
            .map(|(&k, v)| (k, Some(v.as_mut_slice())))
            .collect();
        assert_eq!(
            code.update(UpdateRequest {
                slot: absent_slot,
                old: data_bufs[0].slice(),
                new: new_buf.slice(),
                parity: p_upd,
            }),
            Err(ParityError::UnknownDataSlot { slot: absent_slot })
        );
    }
    if let Some(s) = stats {
        s.adversarial_ops += 1;
    }
}

/// Run one seeded deterministic differential parity fuzz iteration feeding
/// arbitrary & mutated byte streams into [`fuzz_parity_bytes`] (via
/// `arbitrary::Unstructured` + [`scalar_oracle`]).
pub fn fuzz_parity_one(seed: u64, rounds: usize) -> Result<ParityFuzzSummary, Failure> {
    let mut rng = substream(seed, "parity-fuzz");
    let mut summary = ParityFuzzSummary::default();

    for round in 0..rounds {
        let input = match round % 3 {
            0 => {
                let len = rng.random_range(0..=256usize);
                rand_bytes(&mut rng, len)
            }
            1 => {
                let len = rng.random_range(0..=1024usize);
                rand_bytes(&mut rng, len)
            }
            _ => {
                let len = rng.random_range(16..=384usize);
                let base = rand_bytes(&mut rng, len);
                mutate_bytes(&base, &mut rng)
            }
        };

        let res = catch_unwind(AssertUnwindSafe(|| {
            fuzz_parity_bytes_inner(&input, Some(&mut summary));
        }));
        if let Err(payload) = res {
            return Err(Failure::parity(
                seed,
                None,
                format!(
                    "parity fuzz panicked at round {round}: {}",
                    panic_payload_message(payload)
                ),
            ));
        }
    }

    Ok(summary)
}

// ============================================================================
// F4: Independent pure-Rust scalar GF(2^8) reference oracle + `Unstructured`
// structured parity fuzz specification (zero shared tables with ferraid-parity)
// ============================================================================

/// First-principles pure-Rust scalar `GF(2^8)` reference oracle over primitive
/// polynomial `x^8 + x^4 + x^3 + x^2 + 1` (`0x11d`) with generator `g = 0x02`
/// (`F4`).
///
/// Shares ZERO lookup tables, SIMD kernels, or arithmetic code with
/// `ferraid-parity`: multiplication uses Russian peasant shift-and-add, and
/// per-`(kind, slot)` 256-entry tables are built directly from [`scalar_oracle::gf_mul`].
pub mod scalar_oracle {
    use ferraid_core::parity::{DataSlot, ParityKind};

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

    /// Build a 256-entry multiplication LUT for `(kind, slot)` strictly from
    /// the independent Russian peasant [`gf_mul`].
    #[inline]
    pub fn mul_lut(kind: ParityKind, slot: DataSlot) -> [u8; 256] {
        let c = coeff(kind, slot);
        let mut lut = [0u8; 256];
        for (x, dst) in lut.iter_mut().enumerate() {
            *dst = gf_mul(c, x as u8);
        }
        lut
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
                    let lut = mul_lut(kind, slot);
                    for (dst_b, &src_b) in out.iter_mut().zip(src.iter()) {
                        *dst_b ^= lut[src_b as usize];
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
                let lut = mul_lut(kind, slot);
                let out: Vec<u8> = delta.iter().map(|&b| lut[b as usize]).collect();
                (kind, out)
            })
            .collect()
    }
}

/// Maximum single-shard length generated by [`ParityFuzzSpec`] (64 KiB shard).
pub const MAX_PARITY_FUZZ_SHARD: usize = 64 * 1024;

/// Maximum unaligned buffer offset (`0..64`, covering 16/32/64-byte SIMD lanes).
pub const MAX_ALIGNMENT_OFFSET: usize = 63;

/// Per-iteration total data-byte ceiling across all `N` data shards so both
/// `N = 255` and `shard_len = 64 KiB` remain fast under libFuzzer.
pub const MAX_TOTAL_DATA_BYTES: usize = 256 * 1024;

/// Boundary shard lengths spanning SIMD tail widths (16/32/64 B), sectors,
/// pages, and 64 KiB chunks.
pub const BOUNDARY_SHARD_LENS: &[usize] = &[
    0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 129, 255, 256, 511, 512,
    513, 1024, 4096, 8192, 16384, 32768, 65536,
];

/// Structured payload fill pattern drawn from `arbitrary::Unstructured` (`F4`).
///
/// Covers all-zero, all-`0xFF`, constant, alternating, linear gradient,
/// salted repeating motifs, and raw fuzzer bytes without starving input entropy
/// on 64 KiB shards.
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
    /// Uniform byte length of every shard (`0..=MAX_PARITY_FUZZ_SHARD`,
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
        let max_len = (MAX_TOTAL_DATA_BYTES / slots.len()).min(MAX_PARITY_FUZZ_SHARD);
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
                let salt_byte = slot.get();
                // Salt duplicate palette copies so shards i and i+PALETTE never
                // receive identical bytes across any motif variant.
                let motif = if idx / PALETTE == 0 {
                    base_motif.clone()
                } else {
                    match base_motif {
                        PayloadMotif::Zero => PayloadMotif::Constant(salt_byte),
                        PayloadMotif::AllOnes => PayloadMotif::Constant(0xFF ^ salt_byte),
                        PayloadMotif::Constant(b) => PayloadMotif::Constant(b ^ salt_byte),
                        PayloadMotif::Alternating(a, b) => {
                            PayloadMotif::Alternating(a ^ salt_byte, b ^ salt_byte.rotate_left(3))
                        }
                        PayloadMotif::Gradient { start, step } => PayloadMotif::Gradient {
                            start: start.wrapping_add(salt_byte),
                            step: *step,
                        },
                        PayloadMotif::Repeated { pattern, salt } => PayloadMotif::Repeated {
                            pattern: pattern.iter().map(|&b| b ^ salt_byte).collect(),
                            salt: salt.wrapping_add(salt_byte),
                        },
                        PayloadMotif::Raw(bytes) => {
                            let salted = if bytes.is_empty() {
                                vec![salt_byte]
                            } else {
                                bytes.iter().map(|&b| b ^ salt_byte).collect()
                            };
                            PayloadMotif::Raw(salted)
                        }
                    }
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
        let max_missing = parity_kinds.len();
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
    fn scalar_oracle_gf256_field_axioms() {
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
            let inv = scalar_oracle::gf_pow(a, 254);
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
    }

    #[test]
    fn scalar_oracle_matches_parity_code_encode_delta_and_reconstruct() {
        let slots: Vec<DataSlot> = [0u8, 1, 63, 64, 127, 128, 191, 254]
            .into_iter()
            .map(|s| DataSlot::new(s).unwrap())
            .collect();
        let mut rng = substream(0xF4_0001, "oracle-vs-codec");

        for &kinds in PARITY_SUBSETS {
            let code = ParityCode::with_slots(&slots, kinds).unwrap();
            for &len in &[
                1usize, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 513, 4096,
            ] {
                let data_vecs: Vec<Vec<u8>> = (0..slots.len())
                    .map(|_| (0..len).map(|_| rng.random()).collect())
                    .collect();
                let oracle_data: Vec<(DataSlot, &[u8])> = slots
                    .iter()
                    .zip(&data_vecs)
                    .map(|(&s, v)| (s, v.as_slice()))
                    .collect();

                // 1. Solve (encode) matches scalar oracle byte-for-byte.
                let mut par_vecs: Vec<Vec<u8>> = kinds.iter().map(|_| vec![0xA5; len]).collect();
                {
                    let mut data_shards: Vec<DataShard<ShardRole<'_>>> = slots
                        .iter()
                        .zip(&data_vecs)
                        .map(|(&s, v)| DataShard::new(s, ShardRole::Input(v.as_slice())))
                        .collect();
                    let parity: Parities<ShardRole<'_>> = kinds
                        .iter()
                        .zip(par_vecs.iter_mut())
                        .map(|(&k, v)| (k, ShardRole::Output(v.as_mut_slice())))
                        .collect();
                    code.solve(SolveRequest {
                        data: &mut data_shards,
                        parity,
                    })
                    .unwrap();
                }
                let oracle_par = scalar_oracle::encode(&oracle_data, kinds, len);
                for (i, &k) in kinds.iter().enumerate() {
                    assert_eq!(oracle_par[i].0, k);
                    assert_eq!(
                        par_vecs[i], oracle_par[i].1,
                        "encode mismatch for kinds={kinds:?} len={len} parity={k:?}"
                    );
                }

                // 2. update matches scalar oracle delta byte-for-byte.
                let delta_idx = len % slots.len();
                let delta_slot = slots[delta_idx];
                let new_buf: Vec<u8> = (0..len).map(|_| rng.random()).collect();
                let delta_buf: Vec<u8> = data_vecs[delta_idx]
                    .iter()
                    .zip(&new_buf)
                    .map(|(&o, &n)| o ^ n)
                    .collect();
                let mut updated_par = par_vecs.clone();
                {
                    let parity: Parities<Option<&mut [u8]>> = kinds
                        .iter()
                        .zip(updated_par.iter_mut())
                        .map(|(&k, v)| (k, Some(v.as_mut_slice())))
                        .collect();
                    code.update(UpdateRequest {
                        slot: delta_slot,
                        old: &data_vecs[delta_idx],
                        new: &new_buf,
                        parity,
                    })
                    .unwrap();
                }
                let oracle_deltas = scalar_oracle::encode_delta(delta_slot, &delta_buf, kinds);
                for (i, &k) in kinds.iter().enumerate() {
                    let expected: Vec<u8> = par_vecs[i]
                        .iter()
                        .zip(&oracle_deltas[i].1)
                        .map(|(&p, &d)| p ^ d)
                        .collect();
                    assert_eq!(
                        updated_par[i], expected,
                        "update mismatch for slot={delta_slot:?} parity={k:?} len={len}"
                    );
                }

                // 3. Reconstruct 1..=P erasures (data-only, parity-only, mixed).
                let mut all_shards: Vec<(FuzzShardId, &[u8])> = Vec::new();
                for (&s, v) in slots.iter().zip(&data_vecs) {
                    all_shards.push((FuzzShardId::Data(s), v.as_slice()));
                }
                for (&k, v) in kinds.iter().zip(&par_vecs) {
                    all_shards.push((FuzzShardId::Parity(k), v.as_slice()));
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
                    let mut codec_out: Vec<Vec<u8>> =
                        missing_idx.iter().map(|_| vec![0xEE; len]).collect();
                    {
                        let mut m_opts: Vec<Option<&mut [u8]>> = codec_out
                            .iter_mut()
                            .map(|v| Some(v.as_mut_slice()))
                            .collect();
                        let mut data_shards: Vec<DataShard<ShardRole<'_>>> = slots
                            .iter()
                            .enumerate()
                            .map(|(i, &s)| {
                                let role = match missing_idx.iter().position(|&idx| idx == i) {
                                    Some(pos) => ShardRole::Output(m_opts[pos].take().unwrap()),
                                    None => ShardRole::Input(data_vecs[i].as_slice()),
                                };
                                DataShard::new(s, role)
                            })
                            .collect();
                        let p_base = slots.len();
                        let parity = parities_for_kinds(kinds, |j, _| {
                            let global_idx = p_base + j;
                            match missing_idx.iter().position(|&idx| idx == global_idx) {
                                Some(pos) => ShardRole::Output(m_opts[pos].take().unwrap()),
                                None => ShardRole::Input(par_vecs[j].as_slice()),
                            }
                        });
                        code.solve(SolveRequest {
                            data: &mut data_shards,
                            parity,
                        })
                        .unwrap();
                    }

                    for (m, &orig_idx) in missing_idx.iter().enumerate() {
                        assert_eq!(
                            codec_out[m].as_slice(),
                            all_shards[orig_idx].1,
                            "codec reconstruct failed to match original shard"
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
            assert!(spec.shard_len <= MAX_PARITY_FUZZ_SHARD);
        }

        let mut rng = substream(0xF4_0002, "unstructured-spec");
        let mut saw_high_offset = false;
        let mut saw_wide = false;
        let mut saw_large_shard = false;

        for round in 0..128usize {
            let input_len = rng.random_range(0..=512usize);
            let mut raw = vec![0u8; input_len];
            rng.fill(raw.as_mut_slice());
            let mut u = Unstructured::new(&raw);
            let spec = ParityFuzzSpec::from_unstructured(&mut u).expect("spec parses");

            assert!((1..=255).contains(&spec.data_shards.len()));
            assert!((1..=3).contains(&spec.parity_kinds.len()));
            assert!(spec.shard_len <= MAX_PARITY_FUZZ_SHARD);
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
                saw_large_shard = true;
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
                let mut d_shards: Vec<DataShard<ShardRole<'_>>> = spec
                    .data_shards
                    .iter()
                    .zip(&data_bufs)
                    .map(|(ds, gb)| DataShard::new(ds.slot, ShardRole::Input(gb.slice())))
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
                    let parity: Parities<ShardRole<'_>> = spec
                        .parity_kinds
                        .iter()
                        .zip(par_bufs.iter_mut())
                        .map(|(&k, gb)| (k, ShardRole::Output(gb.slice_mut())))
                        .collect();
                    code.solve(SolveRequest {
                        data: &mut d_shards,
                        parity,
                    })
                    .unwrap();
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
            saw_large_shard,
            "expected large shards >= 16 KiB up to 64 KiB"
        );
    }
}
