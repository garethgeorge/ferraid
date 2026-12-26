#![forbid(unsafe_code)]

use ferraid_parity::{
    DataShard, DataSlot, MAX_DATA_DISKS, MAX_DATA_SLOT, MAX_PARITY, ParityCode, ParityError,
    ParityKind, ParityShard, ParityShardMut, Shard, ShardId, ShardMut, xor_into,
};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngCore, SeedableRng};

// Include odd lengths as well as powers of two to exercise SIMD tail paths.
const LENS: &[usize] = &[1, 31, 512, 1023, 2050, 4095, 4096, 65536];

const ALL_SEVEN_PARITY_SUBSETS: &[(&[ParityKind], &[ParityKind])] = &[
    (&[ParityKind::P], &[ParityKind::P]),
    (&[ParityKind::Q], &[ParityKind::Q]),
    (&[ParityKind::R], &[ParityKind::R]),
    (
        &[ParityKind::P, ParityKind::Q],
        &[ParityKind::P, ParityKind::Q],
    ),
    (
        &[ParityKind::P, ParityKind::R],
        &[ParityKind::P, ParityKind::R],
    ),
    (
        &[ParityKind::Q, ParityKind::R],
        &[ParityKind::Q, ParityKind::R],
    ),
    (
        &[ParityKind::P, ParityKind::Q, ParityKind::R],
        &[ParityKind::P, ParityKind::Q, ParityKind::R],
    ),
];

fn ds(slot: u8) -> DataSlot {
    DataSlot::new(slot).unwrap()
}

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

fn encode_all_dirty(
    pc: &ParityCode,
    data_slots: &[DataSlot],
    parity_kinds: &[ParityKind],
    data: &[Vec<u8>],
    len: usize,
    fill: u8,
) -> Vec<Vec<u8>> {
    let mut parity: Vec<Vec<u8>> = (0..parity_kinds.len()).map(|_| vec![fill; len]).collect();
    let data_shards: Vec<DataShard<'_>> = data_slots
        .iter()
        .zip(data.iter())
        .map(|(&slot, b)| DataShard::new(slot, b.as_slice()))
        .collect();
    let mut par_shards: Vec<ParityShardMut<'_>> = parity_kinds
        .iter()
        .zip(parity.iter_mut())
        .map(|(&kind, b)| ParityShardMut::new(kind, b.as_mut_slice()))
        .collect();
    pc.encode(&data_shards, &mut par_shards).unwrap();
    parity
}

fn delta_encode_dirty(
    pc: &ParityCode,
    parity_kinds: &[ParityKind],
    slot: DataSlot,
    delta: &[u8],
    len: usize,
    fill: u8,
) -> Vec<Vec<u8>> {
    let mut pd: Vec<Vec<u8>> = (0..parity_kinds.len()).map(|_| vec![fill; len]).collect();
    let mut par_shards: Vec<ParityShardMut<'_>> = parity_kinds
        .iter()
        .zip(pd.iter_mut())
        .map(|(&kind, b)| ParityShardMut::new(kind, b.as_mut_slice()))
        .collect();
    pc.encode_delta(slot, delta, &mut par_shards).unwrap();
    pd
}

fn id_of(k: usize, data_slots: &[DataSlot], parity_kinds: &[ParityKind]) -> ShardId {
    let n = data_slots.len();
    if k < n {
        ShardId::Data(data_slots[k])
    } else {
        ShardId::Parity(parity_kinds[k - n])
    }
}

fn verify_all_erasure_subsets(
    pc: &mut ParityCode,
    data_slots: &[DataSlot],
    parity_kinds: &[ParityKind],
    data: &[Vec<u8>],
    len: usize,
) {
    let num_data = data_slots.len();
    let num_parity = parity_kinds.len();
    let total = num_data + num_parity;
    let parity = encode_all_dirty(pc, data_slots, parity_kinds, data, len, 0x5A);

    let mut shards: Vec<Vec<u8>> = Vec::with_capacity(total);
    shards.extend(data.iter().cloned());
    shards.extend(parity.iter().cloned());

    // Start at mask = 0 to cover the 0-erasure path explicitly.
    for mask in 0u32..(1u32 << total) {
        if (mask.count_ones() as usize) > num_parity {
            continue;
        }
        let present: Vec<Shard<'_>> = (0..total)
            .filter(|&k| (mask & (1u32 << k)) == 0)
            .map(|k| Shard::new(id_of(k, data_slots, parity_kinds), shards[k].as_slice()))
            .collect();
        let mut out_bufs: Vec<(usize, ShardId, Vec<u8>)> = (0..total)
            .filter(|&k| (mask & (1u32 << k)) != 0)
            .map(|k| (k, id_of(k, data_slots, parity_kinds), vec![0xAAu8; len]))
            .collect();
        {
            let mut missing: Vec<ShardMut<'_>> = out_bufs
                .iter_mut()
                .map(|(_, id, b)| ShardMut::new(*id, b.as_mut_slice()))
                .collect();
            pc.reconstruct(&present, &mut missing).unwrap();
        }
        for &(k, id, ref buf) in &out_bufs {
            assert_eq!(buf, &shards[k], "failed mask={mask:#b}, id={id}");
        }
    }
}

// ---- golden vector & strong type tests ------------------------------------

#[test]
fn unraid_and_zfs_raidz3_golden_vectors() {
    // Unraid disk1 is 0-based slot 0 => 2^0 = 1 => P == Q.
    let pc_d1 = ParityCode::with_slots(&[ds(0)], &[ParityKind::P, ParityKind::Q]).unwrap();
    let d1 = vec![vec![0x00, 0x01, 0x80, 0xff, 0x5a]];
    let p_d1 = encode_all_dirty(
        &pc_d1,
        &[ds(0)],
        &[ParityKind::P, ParityKind::Q],
        &d1,
        5,
        0xAA,
    );
    assert_eq!(p_d1[0], d1[0]);
    assert_eq!(p_d1[1], d1[0]);

    // Unraid disk2 is 0-based slot 1 => Q = xtime(D_1).
    let pc_d2 = ParityCode::with_slots(&[ds(1)], &[ParityKind::P, ParityKind::Q]).unwrap();
    let d2 = vec![vec![0x00, 0x01, 0x80, 0xff, 0x5a]];
    let p_d2 = encode_all_dirty(
        &pc_d2,
        &[ds(1)],
        &[ParityKind::P, ParityKind::Q],
        &d2,
        5,
        0x5A,
    );
    assert_eq!(p_d2[0], d2[0]);
    assert_eq!(p_d2[1], vec![0x00, 0x02, 0x1d, 0xe3, 0xb4]);

    // Hand-checked 3-data, 3-parity vector across 4 bytes:
    let pc = ParityCode::new(3, 3).unwrap();
    let data = vec![
        vec![0x01, 0x80, 0x55, 0xaa],
        vec![0x02, 0x80, 0x55, 0xff],
        vec![0x04, 0x80, 0x00, 0x01],
    ];
    let parity = encode_all_dirty(
        &pc,
        &[ds(0), ds(1), ds(2)],
        &ParityKind::ALL,
        &data,
        4,
        0xAA,
    );
    assert_eq!(parity[0], vec![0x07, 0x80, 0x00, 0x54]);
    assert_eq!(parity[1], vec![0x15, 0xa7, 0xff, 0x4d]);
    assert_eq!(parity[2], vec![0x49, 0x52, 0x1c, 0x61]);
}

#[test]
fn strong_types_and_display() {
    assert_eq!(DataSlot::try_from(0).unwrap().get(), 0);
    assert_eq!(DataSlot::try_from(254).unwrap().get(), 254);
    assert_eq!(
        DataSlot::try_from(255).unwrap_err(),
        ParityError::InvalidDataSlot { slot: 255 }
    );
    assert_eq!(u8::from(ds(42)), 42);
    assert_eq!(ds(42).to_string(), "data[42]");

    assert_eq!(ParityKind::try_from(0).unwrap(), ParityKind::P);
    assert_eq!(ParityKind::try_from(1).unwrap(), ParityKind::Q);
    assert_eq!(ParityKind::try_from(2).unwrap(), ParityKind::R);
    assert_eq!(
        ParityKind::try_from(3).unwrap_err(),
        ParityError::InvalidParitySlot { slot: 3 }
    );
    assert_eq!(u8::from(ParityKind::P), 0);
    assert_eq!(u8::from(ParityKind::Q), 1);
    assert_eq!(u8::from(ParityKind::R), 2);
    assert_eq!(ParityKind::P.name(), "P");
    assert_eq!(ParityKind::Q.name(), "Q");
    assert_eq!(ParityKind::R.name(), "R");
    assert_eq!(ParityKind::Q.to_string(), "Q");
    assert_eq!(ShardId::from(ds(7)).to_string(), "data[7]");
    assert_eq!(ShardId::from(ParityKind::R).to_string(), "parity[R]");
}

#[test]
fn permuted_shard_order_invariance() {
    let slots = [ds(1), ds(9), ds(42), ds(200)];
    let pkinds = [ParityKind::P, ParityKind::Q, ParityKind::R];
    let mut pc = ParityCode::with_slots(&slots, &pkinds).unwrap();
    let len = 513;
    let data = gen_data(4, len, 0x9E_4D);
    let canonical_parity = encode_all_dirty(&pc, &slots, &pkinds, &data, len, 0xAA);

    // Permuted encode order (both data and parity_out reversed/shuffled).
    let perm_data = [
        DataShard::new(ds(200), &data[3]),
        DataShard::new(ds(9), &data[1]),
        DataShard::new(ds(42), &data[2]),
        DataShard::new(ds(1), &data[0]),
    ];
    let mut p_r = vec![0x5Au8; len];
    let mut p_p = vec![0x5Au8; len];
    let mut p_q = vec![0x5Au8; len];
    {
        let mut perm_out = [
            ParityShardMut::new(ParityKind::R, &mut p_r),
            ParityShardMut::new(ParityKind::P, &mut p_p),
            ParityShardMut::new(ParityKind::Q, &mut p_q),
        ];
        pc.encode(&perm_data, &mut perm_out).unwrap();
    }
    assert_eq!(p_p, canonical_parity[0]);
    assert_eq!(p_q, canonical_parity[1]);
    assert_eq!(p_r, canonical_parity[2]);

    // Permuted verify order.
    let perm_par = [
        ParityShard::new(ParityKind::Q, &p_q),
        ParityShard::new(ParityKind::R, &p_r),
        ParityShard::new(ParityKind::P, &p_p),
    ];
    assert!(pc.verify(&perm_data, &perm_par).unwrap());

    // Permuted encode_delta order.
    let delta = gen_data(1, len, 0xDE17).remove(0);
    let canonical_delta = delta_encode_dirty(&pc, &pkinds, ds(42), &delta, len, 0xAA);
    let mut d_q = vec![0x5Au8; len];
    let mut d_r = vec![0x5Au8; len];
    let mut d_p = vec![0x5Au8; len];
    {
        let mut perm_delta = [
            ParityShardMut::new(ParityKind::Q, &mut d_q),
            ParityShardMut::new(ParityKind::R, &mut d_r),
            ParityShardMut::new(ParityKind::P, &mut d_p),
        ];
        pc.encode_delta(ds(42), &delta, &mut perm_delta).unwrap();
    }
    assert_eq!(d_p, canonical_delta[0]);
    assert_eq!(d_q, canonical_delta[1]);
    assert_eq!(d_r, canonical_delta[2]);

    // Permuted reconstruct (both present and missing_out shuffled; 2 data + 1 parity missing).
    let present = [
        Shard::parity(ParityKind::Q, &p_q),
        Shard::data(ds(42), &data[2]),
        Shard::parity(ParityKind::P, &p_p),
        Shard::data(ds(1), &data[0]),
    ];
    let mut out_d200 = vec![0xAAu8; len];
    let mut out_r = vec![0xAAu8; len];
    let mut out_d9 = vec![0xAAu8; len];
    {
        let mut missing = [
            ShardMut::data(ds(200), &mut out_d200),
            ShardMut::parity(ParityKind::R, &mut out_r),
            ShardMut::data(ds(9), &mut out_d9),
        ];
        pc.reconstruct(&present, &mut missing).unwrap();
        assert_eq!(missing[0].bytes.len(), len);
        assert_eq!(missing[1].bytes.len(), len);
        assert_eq!(missing[2].bytes.len(), len);
    }
    assert_eq!(out_d9, data[1]);
    assert_eq!(out_d200, data[3]);
    assert_eq!(out_r, p_r);
}

// ---- all-length roundtrip tests -------------------------------------------

#[test]
fn parity_code_roundtrip_across_all_lengths() {
    let lens = [
        1usize, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 129, 255, 512, 4095,
        4096, 65536,
    ];
    let slots = [ds(0), ds(7), ds(63), ds(64), ds(127), ds(128), ds(254)];
    let pkinds = [ParityKind::P, ParityKind::Q, ParityKind::R];
    let mut pc = ParityCode::with_slots(&slots, &pkinds).unwrap();

    for &len in &lens {
        let data = gen_data(slots.len(), len, 0xD1FF ^ len as u64);
        let parities = encode_all_dirty(&pc, &slots, &pkinds, &data, len, 0xAA);

        let delta = gen_data(1, len, 0x999 ^ len as u64).remove(0);
        let mut x_got = data[0].clone();
        xor_into(&mut x_got, &delta);
        let x_exp: Vec<u8> = data[0].iter().zip(&delta).map(|(a, b)| a ^ b).collect();
        assert_eq!(x_got, x_exp, "xor_into mismatch at len={len}");

        let pd = delta_encode_dirty(&pc, &pkinds, ds(64), &delta, len, 0xAA);
        let mut applied = parities.clone();
        for (j, &kind) in pkinds.iter().enumerate() {
            pc.apply_delta(ds(64), kind, &delta, &mut applied[j])
                .unwrap();
            let exp: Vec<u8> = parities[j].iter().zip(&pd[j]).map(|(a, b)| a ^ b).collect();
            assert_eq!(applied[j], exp, "apply_delta mismatch at len={len}");
        }

        let dshards: Vec<DataShard<'_>> = slots
            .iter()
            .zip(&data)
            .map(|(&s, b)| DataShard::new(s, b))
            .collect();
        let pshards: Vec<ParityShard<'_>> = pkinds
            .iter()
            .zip(&parities)
            .map(|(&k, b)| ParityShard::new(k, b))
            .collect();
        assert!(pc.verify(&dshards, &pshards).unwrap());

        let mut bad = parities.clone();
        bad[2][len - 1] ^= 0x01;
        let bad_shards: Vec<ParityShard<'_>> = pkinds
            .iter()
            .zip(&bad)
            .map(|(&k, b)| ParityShard::new(k, b))
            .collect();
        assert!(!pc.verify(&dshards, &bad_shards).unwrap());

        // Erase 3 data disks {0, 64, 254} and reconstruct into dirty buffers.
        let present: Vec<Shard<'_>> = [1usize, 2, 4, 5]
            .into_iter()
            .map(|i| Shard::data(slots[i], &data[i]))
            .chain(
                pkinds
                    .iter()
                    .zip(&parities)
                    .map(|(&k, b)| Shard::parity(k, b)),
            )
            .collect();
        let mut rec = vec![vec![0xAAu8; len]; 3];
        let erased = [ds(0), ds(64), ds(254)];
        {
            let mut m: Vec<ShardMut<'_>> = erased
                .iter()
                .zip(&mut rec)
                .map(|(&s, b)| ShardMut::data(s, b))
                .collect();
            pc.reconstruct(&present, &mut m).unwrap();
        }
        assert_eq!(rec[0], data[0], "reconstruct d0 len={len}");
        assert_eq!(rec[1], data[3], "reconstruct d64 len={len}");
        assert_eq!(rec[2], data[6], "reconstruct d254 len={len}");
    }
}

// ---- exhaustive & subset tests --------------------------------------------

#[test]
fn exhaustive_erasures_sparse_slots_n5_p3() {
    let slots = [ds(0), ds(7), ds(42), ds(128), ds(254)];
    let mut pc = ParityCode::with_slots(&slots, &ParityKind::ALL).unwrap();
    for &len in &[127usize, 4095] {
        let data = gen_data(slots.len(), len, 0xE5 + len as u64);
        verify_all_erasure_subsets(&mut pc, &slots, &ParityKind::ALL, &data, len);
    }
}

#[test]
fn exhaustive_erasures_n1_and_n2_all_seven_parity_subsets() {
    for &slots in &[
        &[ds(0)][..],
        &[ds(191)][..],
        &[ds(0), ds(254)][..],
        &[ds(63), ds(64)][..],
    ] {
        let len = 129usize;
        let data = gen_data(slots.len(), len, 0x1200 ^ slots[0].get() as u64);
        for &(pkinds, canonical_pkinds) in ALL_SEVEN_PARITY_SUBSETS {
            let mut pc = ParityCode::with_slots(slots, pkinds).unwrap();
            verify_all_erasure_subsets(&mut pc, slots, canonical_pkinds, &data, len);
        }
    }
}

#[test]
fn all_seven_non_empty_parity_subsets() {
    let subsets: &[(&[ParityKind], &[ParityKind])] = &[
        (&[ParityKind::P], &[ParityKind::P]),
        (&[ParityKind::Q], &[ParityKind::Q]),
        (&[ParityKind::R], &[ParityKind::R]),
        (
            &[ParityKind::P, ParityKind::Q],
            &[ParityKind::P, ParityKind::Q],
        ),
        (
            &[ParityKind::P, ParityKind::R],
            &[ParityKind::P, ParityKind::R],
        ),
        (
            &[ParityKind::Q, ParityKind::R],
            &[ParityKind::Q, ParityKind::R],
        ),
        (
            &[ParityKind::P, ParityKind::Q, ParityKind::R],
            &[ParityKind::P, ParityKind::Q, ParityKind::R],
        ),
        // Non-canonical orderings canonicalize identically.
        (
            &[ParityKind::R, ParityKind::P],
            &[ParityKind::P, ParityKind::R],
        ),
        (
            &[ParityKind::R, ParityKind::Q, ParityKind::P],
            &[ParityKind::P, ParityKind::Q, ParityKind::R],
        ),
    ];
    let data_slots = &[ds(0), ds(3), ds(19), ds(254)];
    let len = 513;
    let data = gen_data(data_slots.len(), len, 0xBEEF);

    for &(pkinds, canonical_pkinds) in subsets {
        let mut pc = ParityCode::with_slots(data_slots, pkinds).unwrap();
        verify_all_erasure_subsets(&mut pc, data_slots, canonical_pkinds, &data, len);

        let parity = encode_all_dirty(&pc, data_slots, canonical_pkinds, &data, len, 0xAA);
        let ds_vec: Vec<DataShard<'_>> = data_slots
            .iter()
            .zip(data.iter())
            .map(|(&s, v)| DataShard::new(s, v.as_slice()))
            .collect();
        let ps_vec: Vec<ParityShard<'_>> = canonical_pkinds
            .iter()
            .zip(parity.iter())
            .map(|(&k, v)| ParityShard::new(k, v.as_slice()))
            .collect();
        assert!(pc.verify(&ds_vec, &ps_vec).unwrap());

        let delta = gen_data(1, len, 0xCAFE).remove(0);
        let target_slot = data_slots[2];
        let pdeltas = delta_encode_dirty(&pc, canonical_pkinds, target_slot, &delta, len, 0x5A);
        for (j, &kind) in canonical_pkinds.iter().enumerate() {
            let mut patched = parity[j].clone();
            pc.apply_delta(target_slot, kind, &delta, &mut patched)
                .unwrap();
            assert_eq!(patched, xor_vec(&parity[j], &pdeltas[j]));
        }
    }
}

#[test]
fn max_data_disks_255_full_operations_and_boundaries() {
    let slots: Vec<DataSlot> = (0..=MAX_DATA_SLOT).map(ds).collect();
    let len = 67;
    let data = gen_data(MAX_DATA_DISKS, len, 0x255);

    // Full P+Q+R operations at N=255.
    let mut pc = ParityCode::new(MAX_DATA_DISKS, MAX_PARITY).unwrap();
    let parity = encode_all_dirty(&pc, &slots, &ParityKind::ALL, &data, len, 0xAA);

    let dshards: Vec<DataShard<'_>> = slots
        .iter()
        .zip(&data)
        .map(|(&s, b)| DataShard::new(s, b))
        .collect();
    let pshards: Vec<ParityShard<'_>> = ParityKind::ALL
        .iter()
        .zip(&parity)
        .map(|(&k, b)| ParityShard::new(k, b))
        .collect();
    assert!(pc.verify(&dshards, &pshards).unwrap());

    let mut bad_parity = parity.clone();
    bad_parity[1][33] ^= 0x04;
    let bad_pshards: Vec<ParityShard<'_>> = ParityKind::ALL
        .iter()
        .zip(&bad_parity)
        .map(|(&k, b)| ParityShard::new(k, b))
        .collect();
    assert!(!pc.verify(&dshards, &bad_pshards).unwrap());

    // encode_delta & apply_delta across word-boundary slots.
    let delta = gen_data(1, len, 0xBD12).remove(0);
    for &idx in &[0usize, 63, 64, 127, 128, 191, 192, 254] {
        let slot = ds(idx as u8);
        let pd = delta_encode_dirty(&pc, &ParityKind::ALL, slot, &delta, len, 0x5A);
        let mut updated_data = data.clone();
        xor_into(&mut updated_data[idx], &delta);
        let full = encode_all_dirty(&pc, &slots, &ParityKind::ALL, &updated_data, len, 0xAA);
        for (j, &kind) in ParityKind::ALL.iter().enumerate() {
            assert_eq!(xor_vec(&parity[j], &pd[j]), full[j]);
            let mut in_place = parity[j].clone();
            pc.apply_delta(slot, kind, &delta, &mut in_place).unwrap();
            assert_eq!(in_place, full[j]);
        }
    }

    // 3-data erasure {0, 127, 254} with dirty output buffers.
    let erased_3 = [0usize, 127, 254];
    let present_3: Vec<Shard<'_>> = (0..MAX_DATA_DISKS)
        .filter(|i| !erased_3.contains(i))
        .map(|i| Shard::data(slots[i], data[i].as_slice()))
        .chain(
            ParityKind::ALL
                .iter()
                .zip(&parity)
                .map(|(&k, b)| Shard::parity(k, b.as_slice())),
        )
        .collect();
    let mut r0 = vec![0xAAu8; len];
    let mut r127 = vec![0x5Au8; len];
    let mut r254 = vec![0xCCu8; len];
    {
        let mut missing = [
            ShardMut::data(ds(254), &mut r254),
            ShardMut::data(ds(0), &mut r0),
            ShardMut::data(ds(127), &mut r127),
        ];
        pc.reconstruct(&present_3, &mut missing).unwrap();
    }
    assert_eq!(r0, data[0]);
    assert_eq!(r127, data[127]);
    assert_eq!(r254, data[254]);

    // Erase word-boundary pairs {63, 64, 191} and {64, 128, 192}.
    for erased in [[63usize, 64, 191], [64, 128, 192]] {
        let present: Vec<Shard<'_>> = (0..MAX_DATA_DISKS)
            .filter(|i| !erased.contains(i))
            .map(|i| Shard::data(slots[i], data[i].as_slice()))
            .chain(
                ParityKind::ALL
                    .iter()
                    .zip(&parity)
                    .map(|(&k, b)| Shard::parity(k, b.as_slice())),
            )
            .collect();
        let mut bufs = vec![vec![0xAAu8; len]; 3];
        {
            let mut missing: Vec<ShardMut<'_>> = erased
                .iter()
                .zip(&mut bufs)
                .map(|(&i, b)| ShardMut::data(slots[i], b))
                .collect();
            pc.reconstruct(&present, &mut missing).unwrap();
        }
        for (j, &i) in erased.iter().enumerate() {
            assert_eq!(bufs[j], data[i], "word-boundary erasure failed at {i}");
        }
    }

    // Erase data[0], data[254], parity[Q] with dirty buffers.
    let present_mix: Vec<Shard<'_>> = (1..254)
        .map(|i| Shard::data(slots[i], data[i].as_slice()))
        .chain([
            Shard::parity(ParityKind::P, parity[0].as_slice()),
            Shard::parity(ParityKind::R, parity[2].as_slice()),
        ])
        .collect();
    let mut d0 = vec![0xAAu8; len];
    let mut d254 = vec![0x5Au8; len];
    let mut pq = vec![0xCCu8; len];
    {
        let mut missing = [
            ShardMut::parity(ParityKind::Q, pq.as_mut_slice()),
            ShardMut::data(ds(254), d254.as_mut_slice()),
            ShardMut::data(ds(0), d0.as_mut_slice()),
        ];
        pc.reconstruct(&present_mix, &mut missing).unwrap();
    }
    assert_eq!(d0, data[0]);
    assert_eq!(d254, data[254]);
    assert_eq!(pq, parity[1]);

    // All 7 non-empty parity subsets at N = 255.
    for &(pkinds, canonical_pkinds) in ALL_SEVEN_PARITY_SUBSETS {
        let mut pc_sub = ParityCode::with_slots(&slots, pkinds).unwrap();
        let par = encode_all_dirty(&pc_sub, &slots, canonical_pkinds, &data, len, 0x5A);
        let p_sub: Vec<ParityShard<'_>> = canonical_pkinds
            .iter()
            .zip(&par)
            .map(|(&k, b)| ParityShard::new(k, b))
            .collect();
        assert!(pc_sub.verify(&dshards, &p_sub).unwrap());

        // Erase `canonical_pkinds.len()` data shards including endpoints & boundaries.
        let k = canonical_pkinds.len();
        let erased_idx = [0usize, 127, 254];
        let erased = &erased_idx[..k];
        let present: Vec<Shard<'_>> = (0..MAX_DATA_DISKS)
            .filter(|i| !erased.contains(i))
            .map(|i| Shard::data(slots[i], data[i].as_slice()))
            .chain(
                canonical_pkinds
                    .iter()
                    .zip(&par)
                    .map(|(&pk, b)| Shard::parity(pk, b.as_slice())),
            )
            .collect();
        let mut bufs = vec![vec![0xAAu8; len]; k];
        {
            let mut missing: Vec<ShardMut<'_>> = erased
                .iter()
                .zip(&mut bufs)
                .map(|(&i, b)| ShardMut::data(slots[i], b))
                .collect();
            pc_sub.reconstruct(&present, &mut missing).unwrap();
        }
        for (j, &i) in erased.iter().enumerate() {
            assert_eq!(bufs[j], data[i], "N=255 subset {pkinds:?} failed at {i}");
        }
    }
}

// ---- verify mutation sensitivity ------------------------------------------

#[test]
fn verify_mutation_sensitivity_single_bit_and_dual_shard_flips() {
    let slots = [ds(0), ds(7), ds(63), ds(64), ds(254)];
    let pkinds = ParityKind::ALL;
    let mut pc = ParityCode::with_slots(&slots, &pkinds).unwrap();
    let len = 129usize;
    let data = gen_data(slots.len(), len, 0xB17F);
    let parity = encode_all_dirty(&pc, &slots, &pkinds, &data, len, 0xAA);

    let offsets = [0usize, 15, 16, 31, 32, 63, 64, len - 1];

    // Sanity: clean verify is true.
    {
        let ds_vec: Vec<DataShard<'_>> = slots
            .iter()
            .zip(&data)
            .map(|(&s, b)| DataShard::new(s, b))
            .collect();
        let ps_vec: Vec<ParityShard<'_>> = pkinds
            .iter()
            .zip(&parity)
            .map(|(&k, b)| ParityShard::new(k, b))
            .collect();
        assert!(pc.verify(&ds_vec, &ps_vec).unwrap());
    }

    // Flip every single bit in every data shard at key SIMD/tail offsets.
    for d_idx in 0..slots.len() {
        for &off in &offsets {
            for bit in 0..8 {
                let mut bad_data = data.clone();
                bad_data[d_idx][off] ^= 1u8 << bit;
                let ds_vec: Vec<DataShard<'_>> = slots
                    .iter()
                    .zip(&bad_data)
                    .map(|(&s, b)| DataShard::new(s, b))
                    .collect();
                let ps_vec: Vec<ParityShard<'_>> = pkinds
                    .iter()
                    .zip(&parity)
                    .map(|(&k, b)| ParityShard::new(k, b))
                    .collect();
                assert!(
                    !pc.verify(&ds_vec, &ps_vec).unwrap(),
                    "missed flip data[{d_idx}] off={off} bit={bit}"
                );
            }
        }
    }

    // Flip every single bit in every parity shard at key SIMD/tail offsets.
    for p_idx in 0..pkinds.len() {
        for &off in &offsets {
            for bit in 0..8 {
                let mut bad_parity = parity.clone();
                bad_parity[p_idx][off] ^= 1u8 << bit;
                let ds_vec: Vec<DataShard<'_>> = slots
                    .iter()
                    .zip(&data)
                    .map(|(&s, b)| DataShard::new(s, b))
                    .collect();
                let ps_vec: Vec<ParityShard<'_>> = pkinds
                    .iter()
                    .zip(&bad_parity)
                    .map(|(&k, b)| ParityShard::new(k, b))
                    .collect();
                assert!(
                    !pc.verify(&ds_vec, &ps_vec).unwrap(),
                    "missed flip parity[{p_idx}] off={off} bit={bit}"
                );
            }
        }
    }

    // Identical-offset dual-shard flip (regression guard: `|=` must not cancel like `^=`).
    let mut bad_parity = parity.clone();
    bad_parity[0][33] ^= 0x5A;
    bad_parity[1][33] ^= 0x5A;
    bad_parity[2][33] ^= 0x5A;
    let ds_vec: Vec<DataShard<'_>> = slots
        .iter()
        .zip(&data)
        .map(|(&s, b)| DataShard::new(s, b))
        .collect();
    let ps_vec: Vec<ParityShard<'_>> = pkinds
        .iter()
        .zip(&bad_parity)
        .map(|(&k, b)| ParityShard::new(k, b))
        .collect();
    assert!(!pc.verify(&ds_vec, &ps_vec).unwrap());

    let mut bad_two = parity.clone();
    bad_two[0][17] ^= 0xFF;
    bad_two[1][17] ^= 0xFF;
    let ps_two: Vec<ParityShard<'_>> = pkinds
        .iter()
        .zip(&bad_two)
        .map(|(&k, b)| ParityShard::new(k, b))
        .collect();
    assert!(!pc.verify(&ds_vec, &ps_two).unwrap());
}

// ---- multi-step delta sequence --------------------------------------------

#[test]
fn apply_delta_multi_step_sequence_including_zero_and_self_inverse() {
    let slots = [ds(0), ds(5), ds(63), ds(64), ds(128), ds(254)];
    let pkinds = ParityKind::ALL;
    let mut pc = ParityCode::with_slots(&slots, &pkinds).unwrap();
    let len = 513usize;

    let initial_data = gen_data(slots.len(), len, 0xD317A);
    let initial_parity = encode_all_dirty(&pc, &slots, &pkinds, &initial_data, len, 0xAA);

    let mut cur_data = initial_data.clone();
    let mut cur_parity = initial_parity.clone();
    let zero_delta = vec![0u8; len];
    let mut rng = StdRng::seed_from_u64(0x5E01_2026);
    let mut history: Vec<(usize, Vec<u8>)> = Vec::new();

    for step in 0..32usize {
        let idx = if step % 7 == 0 {
            // Force repeated same-slot updates.
            2
        } else {
            (rng.next_u64() as usize) % slots.len()
        };
        let slot = slots[idx];

        let delta = if step % 9 == 0 {
            zero_delta.clone()
        } else {
            let mut d = vec![0u8; len];
            rng.fill_bytes(&mut d);
            d
        };

        xor_into(&mut cur_data[idx], &delta);
        for (j, &kind) in pkinds.iter().enumerate() {
            pc.apply_delta(slot, kind, &delta, &mut cur_parity[j])
                .unwrap();
        }
        history.push((idx, delta));

        let full = encode_all_dirty(&pc, &slots, &pkinds, &cur_data, len, 0x5A);
        assert_eq!(cur_parity, full, "mismatch after step {step}");

        let ds_vec: Vec<DataShard<'_>> = slots
            .iter()
            .zip(&cur_data)
            .map(|(&s, b)| DataShard::new(s, b))
            .collect();
        let ps_vec: Vec<ParityShard<'_>> = pkinds
            .iter()
            .zip(&cur_parity)
            .map(|(&k, b)| ParityShard::new(k, b))
            .collect();
        assert!(pc.verify(&ds_vec, &ps_vec).unwrap());
    }

    // Apply all deltas in reverse order (self-inverse in characteristic 2).
    for (idx, delta) in history.into_iter().rev() {
        xor_into(&mut cur_data[idx], &delta);
        for (j, &kind) in pkinds.iter().enumerate() {
            pc.apply_delta(slots[idx], kind, &delta, &mut cur_parity[j])
                .unwrap();
        }
    }
    assert_eq!(cur_data, initial_data);
    assert_eq!(cur_parity, initial_parity);
}

// ---- unit tests & exhaustive error paths ----------------------------------

#[test]
fn xor_encode_is_fold_xor() {
    let pc = ParityCode::new(4, 1).unwrap();
    let data = gen_data(4, 4096, 1);
    let parity = encode_all_dirty(
        &pc,
        &[ds(0), ds(1), ds(2), ds(3)],
        &[ParityKind::P],
        &data,
        4096,
        0xAA,
    );
    let mut expected = data[0].clone();
    for d in &data[1..] {
        xor_into(&mut expected, d);
    }
    assert_eq!(parity[0], expected);
}

#[test]
fn odd_shard_lens_succeed_and_zero_errors() {
    for np in 1..=3 {
        let mut pc = ParityCode::new(3, np).unwrap();
        let dslots = [ds(0), ds(1), ds(2)];
        let pkinds = &ParityKind::ALL[..np];
        for &len in &[1usize, 7, 4095] {
            let data = gen_data(3, len, len as u64);
            verify_all_erasure_subsets(&mut pc, &dslots, pkinds, &data, len);
        }

        let data_shards = [
            DataShard::new(ds(0), &[]),
            DataShard::new(ds(1), &[]),
            DataShard::new(ds(2), &[]),
        ];
        let mut pbufs: Vec<Vec<u8>> = (0..np).map(|_| Vec::new()).collect();
        let mut pshards: Vec<ParityShardMut<'_>> = pkinds
            .iter()
            .zip(pbufs.iter_mut())
            .map(|(&k, b)| ParityShardMut::new(k, b.as_mut_slice()))
            .collect();
        assert_eq!(
            pc.encode(&data_shards, &mut pshards).unwrap_err(),
            ParityError::InvalidShardLen { len: 0 }
        );
    }
}

#[test]
fn constructor_validation_errors() {
    assert_eq!(ParityCode::new(0, 1).unwrap_err(), ParityError::NoDataDisks);
    assert_eq!(
        ParityCode::new(3, 0).unwrap_err(),
        ParityError::NoParityDisks
    );
    assert_eq!(
        ParityCode::new(3, 4).unwrap_err(),
        ParityError::UnsupportedShardCount {
            num_data: 3,
            num_parity: 4
        }
    );
    assert_eq!(
        ParityCode::new(256, 1).unwrap_err(),
        ParityError::UnsupportedShardCount {
            num_data: 256,
            num_parity: 1
        }
    );

    assert_eq!(
        ParityCode::with_slots(&[], &[ParityKind::P]).unwrap_err(),
        ParityError::NoDataDisks
    );
    assert_eq!(
        ParityCode::with_slots(&[ds(0)], &[]).unwrap_err(),
        ParityError::NoParityDisks
    );
    assert_eq!(
        DataSlot::new(255).unwrap_err(),
        ParityError::InvalidDataSlot { slot: 255 }
    );
    assert_eq!(
        ParityKind::try_from(3).unwrap_err(),
        ParityError::InvalidParitySlot { slot: 3 }
    );
    assert_eq!(
        ParityCode::with_slots(&[ds(0), ds(7), ds(7)], &[ParityKind::P]).unwrap_err(),
        ParityError::DuplicateDataSlot { slot: ds(7) }
    );
    assert_eq!(
        ParityCode::with_slots(&[ds(0), ds(1)], &[ParityKind::Q, ParityKind::Q]).unwrap_err(),
        ParityError::DuplicateParityKind {
            kind: ParityKind::Q
        }
    );
    let too_many_data: Vec<DataSlot> = (0..=MAX_DATA_SLOT).map(ds).chain([ds(0)]).collect();
    assert_eq!(
        ParityCode::with_slots(&too_many_data, &[ParityKind::P]).unwrap_err(),
        ParityError::UnsupportedShardCount {
            num_data: 256,
            num_parity: 1
        }
    );
    assert_eq!(
        ParityCode::with_slots(
            &[ds(0)],
            &[ParityKind::P, ParityKind::Q, ParityKind::R, ParityKind::P],
        )
        .unwrap_err(),
        ParityError::UnsupportedShardCount {
            num_data: 1,
            num_parity: 4
        }
    );
}

#[test]
fn runtime_error_paths_all_methods() {
    let mut pc =
        ParityCode::with_slots(&[ds(0), ds(2), ds(4)], &[ParityKind::P, ParityKind::Q]).unwrap();
    let a = vec![0u8; 512];
    let b = vec![0u8; 510];
    let mut p0 = vec![0u8; 512];
    let mut p1 = vec![0u8; 512];
    let mut p1_short = vec![0u8; 510];

    // ---- encode errors ----
    assert_eq!(
        pc.encode(
            &[
                DataShard::new(ds(0), &a),
                DataShard::new(ds(2), &b),
                DataShard::new(ds(4), &a),
            ],
            &mut [
                ParityShardMut::new(ParityKind::P, &mut p0),
                ParityShardMut::new(ParityKind::Q, &mut p1),
            ],
        )
        .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 512,
            got: 510
        }
    );
    assert_eq!(
        pc.encode(
            &[
                DataShard::new(ds(0), &a),
                DataShard::new(ds(2), &a),
                DataShard::new(ds(4), &a),
            ],
            &mut [
                ParityShardMut::new(ParityKind::P, &mut p0),
                ParityShardMut::new(ParityKind::Q, &mut p1_short),
            ],
        )
        .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 512,
            got: 510
        }
    );
    assert_eq!(
        pc.encode(
            &[DataShard::new(ds(0), &a), DataShard::new(ds(2), &a)],
            &mut [
                ParityShardMut::new(ParityKind::P, &mut p0),
                ParityShardMut::new(ParityKind::Q, &mut p1),
            ],
        )
        .unwrap_err(),
        ParityError::IncompleteShardSet
    );
    assert_eq!(
        pc.encode(
            &[
                DataShard::new(ds(0), &a),
                DataShard::new(ds(2), &a),
                DataShard::new(ds(4), &a),
            ],
            &mut [ParityShardMut::new(ParityKind::P, &mut p0)],
        )
        .unwrap_err(),
        ParityError::IncompleteShardSet
    );
    assert_eq!(
        pc.encode(
            &[
                DataShard::new(ds(0), &a),
                DataShard::new(ds(1), &a),
                DataShard::new(ds(4), &a),
            ],
            &mut [
                ParityShardMut::new(ParityKind::P, &mut p0),
                ParityShardMut::new(ParityKind::Q, &mut p1),
            ],
        )
        .unwrap_err(),
        ParityError::UnknownShard {
            id: ShardId::Data(ds(1))
        }
    );
    assert_eq!(
        pc.encode(
            &[
                DataShard::new(ds(0), &a),
                DataShard::new(ds(0), &a),
                DataShard::new(ds(4), &a),
            ],
            &mut [
                ParityShardMut::new(ParityKind::P, &mut p0),
                ParityShardMut::new(ParityKind::Q, &mut p1),
            ],
        )
        .unwrap_err(),
        ParityError::DuplicateShard {
            id: ShardId::Data(ds(0))
        }
    );
    assert_eq!(
        pc.encode(
            &[
                DataShard::new(ds(0), &a),
                DataShard::new(ds(2), &a),
                DataShard::new(ds(4), &a),
            ],
            &mut [
                ParityShardMut::new(ParityKind::P, &mut p0),
                ParityShardMut::new(ParityKind::R, &mut p1),
            ],
        )
        .unwrap_err(),
        ParityError::UnknownShard {
            id: ShardId::Parity(ParityKind::R)
        }
    );
    assert_eq!(
        pc.encode(
            &[
                DataShard::new(ds(0), &a),
                DataShard::new(ds(2), &a),
                DataShard::new(ds(4), &a),
            ],
            &mut [
                ParityShardMut::new(ParityKind::Q, &mut p0),
                ParityShardMut::new(ParityKind::Q, &mut p1),
            ],
        )
        .unwrap_err(),
        ParityError::DuplicateShard {
            id: ShardId::Parity(ParityKind::Q)
        }
    );

    // ---- verify errors ----
    let good_data = [
        DataShard::new(ds(0), &a),
        DataShard::new(ds(2), &a),
        DataShard::new(ds(4), &a),
    ];
    let good_par = [
        ParityShard::new(ParityKind::P, &a),
        ParityShard::new(ParityKind::Q, &a),
    ];
    assert_eq!(
        pc.verify(
            &[
                DataShard::new(ds(0), &a),
                DataShard::new(ds(1), &a),
                DataShard::new(ds(4), &a),
            ],
            &good_par,
        )
        .unwrap_err(),
        ParityError::UnknownShard {
            id: ShardId::Data(ds(1))
        }
    );
    assert_eq!(
        pc.verify(
            &good_data,
            &[
                ParityShard::new(ParityKind::P, &a),
                ParityShard::new(ParityKind::R, &a),
            ],
        )
        .unwrap_err(),
        ParityError::UnknownShard {
            id: ShardId::Parity(ParityKind::R)
        }
    );
    assert_eq!(
        pc.verify(
            &[
                DataShard::new(ds(0), &a),
                DataShard::new(ds(0), &a),
                DataShard::new(ds(4), &a),
            ],
            &good_par,
        )
        .unwrap_err(),
        ParityError::DuplicateShard {
            id: ShardId::Data(ds(0))
        }
    );
    assert_eq!(
        pc.verify(
            &good_data,
            &[
                ParityShard::new(ParityKind::P, &a),
                ParityShard::new(ParityKind::P, &a),
            ],
        )
        .unwrap_err(),
        ParityError::DuplicateShard {
            id: ShardId::Parity(ParityKind::P)
        }
    );
    assert_eq!(
        pc.verify(
            &[DataShard::new(ds(0), &a), DataShard::new(ds(2), &a)],
            &good_par,
        )
        .unwrap_err(),
        ParityError::IncompleteShardSet
    );
    assert_eq!(
        pc.verify(&good_data, &[ParityShard::new(ParityKind::P, &a)])
            .unwrap_err(),
        ParityError::IncompleteShardSet
    );
    assert_eq!(
        pc.verify(
            &[
                DataShard::new(ds(0), &[]),
                DataShard::new(ds(2), &[]),
                DataShard::new(ds(4), &[]),
            ],
            &[
                ParityShard::new(ParityKind::P, &[]),
                ParityShard::new(ParityKind::Q, &[]),
            ],
        )
        .unwrap_err(),
        ParityError::InvalidShardLen { len: 0 }
    );
    assert_eq!(
        pc.verify(
            &good_data,
            &[
                ParityShard::new(ParityKind::P, &a),
                ParityShard::new(ParityKind::Q, &b),
            ],
        )
        .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 512,
            got: 510
        }
    );

    // ---- encode_delta errors ----
    assert_eq!(
        pc.encode_delta(
            ds(1),
            &a,
            &mut [
                ParityShardMut::new(ParityKind::P, &mut p0),
                ParityShardMut::new(ParityKind::Q, &mut p1),
            ],
        )
        .unwrap_err(),
        ParityError::UnknownShard {
            id: ShardId::Data(ds(1))
        }
    );
    assert_eq!(
        pc.encode_delta(
            ds(0),
            &a,
            &mut [ParityShardMut::new(ParityKind::P, &mut p0)]
        )
        .unwrap_err(),
        ParityError::IncompleteShardSet
    );
    assert_eq!(
        pc.encode_delta(
            ds(0),
            &[],
            &mut [
                ParityShardMut::new(ParityKind::P, &mut p0),
                ParityShardMut::new(ParityKind::Q, &mut p1),
            ],
        )
        .unwrap_err(),
        ParityError::InvalidShardLen { len: 0 }
    );
    assert_eq!(
        pc.encode_delta(
            ds(0),
            &a,
            &mut [
                ParityShardMut::new(ParityKind::P, &mut p0),
                ParityShardMut::new(ParityKind::Q, &mut p1_short),
            ],
        )
        .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 512,
            got: 510
        }
    );
    assert_eq!(
        pc.encode_delta(
            ds(0),
            &a,
            &mut [
                ParityShardMut::new(ParityKind::Q, &mut p0),
                ParityShardMut::new(ParityKind::Q, &mut p1),
            ],
        )
        .unwrap_err(),
        ParityError::DuplicateShard {
            id: ShardId::Parity(ParityKind::Q)
        }
    );
    assert_eq!(
        pc.encode_delta(
            ds(0),
            &a,
            &mut [
                ParityShardMut::new(ParityKind::P, &mut p0),
                ParityShardMut::new(ParityKind::R, &mut p1),
            ],
        )
        .unwrap_err(),
        ParityError::UnknownShard {
            id: ShardId::Parity(ParityKind::R)
        }
    );

    // ---- apply_delta errors ----
    assert_eq!(
        pc.apply_delta(ds(1), ParityKind::P, &a, &mut p0)
            .unwrap_err(),
        ParityError::UnknownShard {
            id: ShardId::Data(ds(1))
        }
    );
    assert_eq!(
        pc.apply_delta(ds(0), ParityKind::R, &a, &mut p0)
            .unwrap_err(),
        ParityError::UnknownShard {
            id: ShardId::Parity(ParityKind::R)
        }
    );
    assert_eq!(
        pc.apply_delta(ds(0), ParityKind::P, &[], &mut [])
            .unwrap_err(),
        ParityError::InvalidShardLen { len: 0 }
    );
    assert_eq!(
        pc.apply_delta(ds(0), ParityKind::P, &b, &mut p0)
            .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 510,
            got: 512
        }
    );

    // ---- reconstruct errors ----
    let mut out = vec![0u8; 512];
    let mut out2 = vec![0u8; 512];
    let mut out3 = vec![0u8; 512];
    let mut out_short = vec![0u8; 510];

    // Empty present + empty missing_out.
    assert_eq!(
        pc.reconstruct(&[], &mut []).unwrap_err(),
        ParityError::IncompleteShardSet
    );
    // Duplicate data in present.
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(0), &a),
                Shard::data(ds(0), &a),
                Shard::data(ds(2), &a),
                Shard::data(ds(4), &a),
                Shard::parity(ParityKind::P, &a),
            ],
            &mut [ShardMut::parity(ParityKind::Q, &mut out)],
        )
        .unwrap_err(),
        ParityError::DuplicateShard {
            id: ShardId::Data(ds(0))
        }
    );
    // Duplicate data across present + missing.
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(0), &a),
                Shard::data(ds(2), &a),
                Shard::data(ds(4), &a),
                Shard::parity(ParityKind::P, &a),
            ],
            &mut [ShardMut::data(ds(0), &mut out)],
        )
        .unwrap_err(),
        ParityError::DuplicateShard {
            id: ShardId::Data(ds(0))
        }
    );
    // Duplicate data in missing + missing.
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(2), &a),
                Shard::data(ds(4), &a),
                Shard::parity(ParityKind::P, &a),
                Shard::parity(ParityKind::Q, &a),
            ],
            &mut [
                ShardMut::data(ds(0), &mut out),
                ShardMut::data(ds(0), &mut out2),
            ],
        )
        .unwrap_err(),
        ParityError::DuplicateShard {
            id: ShardId::Data(ds(0))
        }
    );
    // Duplicate parity in present.
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(0), &a),
                Shard::data(ds(2), &a),
                Shard::data(ds(4), &a),
                Shard::parity(ParityKind::P, &a),
                Shard::parity(ParityKind::P, &a),
            ],
            &mut [],
        )
        .unwrap_err(),
        ParityError::DuplicateShard {
            id: ShardId::Parity(ParityKind::P)
        }
    );
    // Duplicate parity across present + missing.
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(0), &a),
                Shard::data(ds(2), &a),
                Shard::data(ds(4), &a),
                Shard::parity(ParityKind::P, &a),
            ],
            &mut [ShardMut::parity(ParityKind::P, &mut out)],
        )
        .unwrap_err(),
        ParityError::DuplicateShard {
            id: ShardId::Parity(ParityKind::P)
        }
    );
    // Duplicate parity in missing + missing.
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(0), &a),
                Shard::data(ds(2), &a),
                Shard::data(ds(4), &a),
            ],
            &mut [
                ShardMut::parity(ParityKind::Q, &mut out),
                ShardMut::parity(ParityKind::Q, &mut out2),
            ],
        )
        .unwrap_err(),
        ParityError::DuplicateShard {
            id: ShardId::Parity(ParityKind::Q)
        }
    );
    // Unknown data in present / missing.
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(3), &a),
                Shard::data(ds(2), &a),
                Shard::data(ds(4), &a),
                Shard::parity(ParityKind::P, &a),
            ],
            &mut [ShardMut::parity(ParityKind::Q, &mut out)],
        )
        .unwrap_err(),
        ParityError::UnknownShard {
            id: ShardId::Data(ds(3))
        }
    );
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(0), &a),
                Shard::data(ds(2), &a),
                Shard::data(ds(4), &a),
                Shard::parity(ParityKind::P, &a),
            ],
            &mut [ShardMut::data(ds(3), &mut out)],
        )
        .unwrap_err(),
        ParityError::UnknownShard {
            id: ShardId::Data(ds(3))
        }
    );
    // Unknown parity in present / missing.
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(0), &a),
                Shard::data(ds(2), &a),
                Shard::parity(ParityKind::P, &a),
                Shard::parity(ParityKind::R, &a),
            ],
            &mut [ShardMut::data(ds(4), &mut out)],
        )
        .unwrap_err(),
        ParityError::UnknownShard {
            id: ShardId::Parity(ParityKind::R)
        }
    );
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(0), &a),
                Shard::data(ds(2), &a),
                Shard::data(ds(4), &a),
                Shard::parity(ParityKind::P, &a),
            ],
            &mut [ShardMut::parity(ParityKind::R, &mut out)],
        )
        .unwrap_err(),
        ParityError::UnknownShard {
            id: ShardId::Parity(ParityKind::R)
        }
    );
    // IncompleteShardSet.
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(0), &a),
                Shard::data(ds(2), &a),
                Shard::parity(ParityKind::P, &a),
            ],
            &mut [ShardMut::data(ds(4), &mut out)],
        )
        .unwrap_err(),
        ParityError::IncompleteShardSet
    );
    // TooManyErasures.
    assert_eq!(
        pc.reconstruct(
            &[Shard::data(ds(0), &a), Shard::parity(ParityKind::P, &a)],
            &mut [
                ShardMut::data(ds(2), &mut out),
                ShardMut::data(ds(4), &mut out2),
                ShardMut::parity(ParityKind::Q, &mut out3),
            ],
        )
        .unwrap_err(),
        ParityError::TooManyErasures {
            num_parity: 2,
            missing: 3
        }
    );
    // InvalidShardLen(0).
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(0), &[]),
                Shard::data(ds(2), &[]),
                Shard::data(ds(4), &[]),
                Shard::parity(ParityKind::P, &[]),
                Shard::parity(ParityKind::Q, &[]),
            ],
            &mut [],
        )
        .unwrap_err(),
        ParityError::InvalidShardLen { len: 0 }
    );
    // MismatchedShardLen combos on reconstruct.
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(0), &a),
                Shard::data(ds(2), &b),
                Shard::data(ds(4), &a),
                Shard::parity(ParityKind::P, &a),
            ],
            &mut [ShardMut::parity(ParityKind::Q, &mut out)],
        )
        .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 512,
            got: 510
        }
    );
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(0), &a),
                Shard::data(ds(2), &a),
                Shard::data(ds(4), &a),
                Shard::parity(ParityKind::P, &a),
            ],
            &mut [ShardMut::parity(ParityKind::Q, &mut out_short)],
        )
        .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 512,
            got: 510
        }
    );
    assert_eq!(
        pc.reconstruct(
            &[
                Shard::data(ds(0), &a),
                Shard::data(ds(2), &a),
                Shard::data(ds(4), &a),
            ],
            &mut [
                ShardMut::parity(ParityKind::P, &mut out),
                ShardMut::parity(ParityKind::Q, &mut out_short),
            ],
        )
        .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 512,
            got: 510
        }
    );
    // Infer first_len from missing_out when present is empty (1-data, 2-parity).
    let mut pc1 = ParityCode::new(1, 2).unwrap();
    assert_eq!(
        pc1.reconstruct(
            &[],
            &mut [
                ShardMut::data(ds(0), &mut out),
                ShardMut::parity(ParityKind::P, &mut out2),
                ShardMut::parity(ParityKind::Q, &mut out3),
            ],
        )
        .unwrap_err(),
        ParityError::TooManyErasures {
            num_parity: 2,
            missing: 3
        }
    );
    assert_eq!(
        pc1.reconstruct(
            &[],
            &mut [
                ShardMut::data(ds(0), &mut out),
                ShardMut::parity(ParityKind::P, &mut out_short),
                ShardMut::parity(ParityKind::Q, &mut out3),
            ],
        )
        .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 512,
            got: 510
        }
    );
}

// ---- property tests -------------------------------------------------------

fn pick_sparse_slots(
    num_data: usize,
    num_parity: usize,
    seed: u64,
) -> (Vec<DataSlot>, Vec<ParityKind>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut all_data: Vec<DataSlot> = (0..=MAX_DATA_SLOT).map(ds).collect();
    all_data.shuffle(&mut rng);
    let mut all_par = ParityKind::ALL.to_vec();
    all_par.shuffle(&mut rng);
    let mut dslots: Vec<DataSlot> = all_data.into_iter().take(num_data).collect();
    dslots.sort();
    let mut pkinds: Vec<ParityKind> = all_par.into_iter().take(num_parity).collect();
    pkinds.sort();
    (dslots, pkinds)
}

/// Full roundtrip with arbitrary sparse slots and 1..=3 parity: encode into
/// dirty buffers, erase any <= P subset of shards (mixing data + parity),
/// reconstruct into dirty buffers, compare byte-identical.
#[test]
fn prop_roundtrip() {
    let generator = (
        (1usize..=8, 1usize..=3, 0usize..LENS.len(), 0usize..=3),
        (
            bolero::produce::<u64>(),
            bolero::produce::<u64>(),
            bolero::produce::<u64>(),
            bolero::produce::<bool>(),
        ),
    );
    bolero::check!(name = "prop_roundtrip")
        .with_generator(generator)
        .with_iterations(256)
        .for_each(
            |&(
                (num_data, num_parity, len_idx, erase_req),
                (data_seed, slot_seed, erase_seed, sparse),
            )| {
                let len = LENS[len_idx];
                let erase_count = erase_req.min(num_parity);
                let total = num_data + num_parity;

                let (dslots, pkinds) = if sparse {
                    pick_sparse_slots(num_data, num_parity, slot_seed)
                } else {
                    (
                        (0..num_data).map(|i| ds(i as u8)).collect(),
                        ParityKind::ALL[..num_parity].to_vec(),
                    )
                };
                let mut pc = if sparse {
                    ParityCode::with_slots(&dslots, &pkinds).unwrap()
                } else {
                    ParityCode::new(num_data, num_parity).unwrap()
                };
                let data = gen_data(num_data, len, data_seed);
                let parity = encode_all_dirty(&pc, &dslots, &pkinds, &data, len, 0x5A);

                let mut shards: Vec<Vec<u8>> = Vec::with_capacity(total);
                shards.extend(data.iter().cloned());
                shards.extend(parity.iter().cloned());

                let mut positions: Vec<usize> = (0..total).collect();
                let mut rng = StdRng::seed_from_u64(erase_seed);
                positions.shuffle(&mut rng);
                let erased: std::collections::HashSet<usize> =
                    positions.into_iter().take(erase_count).collect();

                let mut present: Vec<Shard<'_>> = (0..total)
                    .filter(|k| !erased.contains(k))
                    .map(|k| Shard::new(id_of(k, &dslots, &pkinds), shards[k].as_slice()))
                    .collect();
                present.shuffle(&mut rng);

                let mut out_bufs: Vec<(usize, ShardId, Vec<u8>)> = erased
                    .iter()
                    .map(|&k| (k, id_of(k, &dslots, &pkinds), vec![0xAAu8; len]))
                    .collect();
                out_bufs.shuffle(&mut rng);

                {
                    let mut missing: Vec<ShardMut<'_>> = out_bufs
                        .iter_mut()
                        .map(|(_, id, b)| ShardMut::new(*id, b.as_mut_slice()))
                        .collect();
                    pc.reconstruct(&present, &mut missing).unwrap();
                }

                for (k, _, buf) in &out_bufs {
                    assert_eq!(buf, &shards[*k]);
                }
            },
        );
}

/// Encoding is linear over XOR: `E(a) ^ E(b) == E(a ^ b)`.
#[test]
fn prop_encode_is_linear() {
    let generator = (
        (1usize..=8, 1usize..=3, 0usize..LENS.len()),
        (
            bolero::produce::<u64>(),
            bolero::produce::<u64>(),
            bolero::produce::<u64>(),
        ),
    );
    bolero::check!(name = "prop_encode_is_linear")
        .with_generator(generator)
        .with_iterations(256)
        .for_each(
            |&((num_data, num_parity, len_idx), (seed_a, seed_b, slot_seed))| {
                let len = LENS[len_idx];
                let (dslots, pkinds) = pick_sparse_slots(num_data, num_parity, slot_seed);
                let pc = ParityCode::with_slots(&dslots, &pkinds).unwrap();
                let a = gen_data(num_data, len, seed_a);
                let b = gen_data(num_data, len, seed_b);
                let pa = encode_all_dirty(&pc, &dslots, &pkinds, &a, len, 0xAA);
                let pb = encode_all_dirty(&pc, &dslots, &pkinds, &b, len, 0x5A);
                let axorb: Vec<Vec<u8>> = a.iter().zip(&b).map(|(x, y)| xor_vec(x, y)).collect();
                let pab = encode_all_dirty(&pc, &dslots, &pkinds, &axorb, len, 0xCC);
                for j in 0..num_parity {
                    assert_eq!(xor_vec(&pa[j], &pb[j]), pab[j].clone());
                }
            },
        );
}

/// `old_parity ^ encode_delta(delta)` and `apply_delta`
/// equal a full re-encode of the new data.
#[test]
fn prop_delta_equals_reencode() {
    let generator = (
        (1usize..=8, 1usize..=3, 0usize..LENS.len()),
        (
            bolero::produce::<u64>(),
            bolero::produce::<u64>(),
            bolero::produce::<u64>(),
            bolero::produce::<u64>(),
        ),
    );
    bolero::check!(name = "prop_delta_equals_reencode")
        .with_generator(generator)
        .with_iterations(256)
        .for_each(
            |&((num_data, num_parity, len_idx), (data_seed, noise_seed, slot_seed, idx_pick))| {
                let len = LENS[len_idx];
                let (dslots, pkinds) = pick_sparse_slots(num_data, num_parity, slot_seed);
                let pc = ParityCode::with_slots(&dslots, &pkinds).unwrap();
                let data = gen_data(num_data, len, data_seed);
                let old_parity = encode_all_dirty(&pc, &dslots, &pkinds, &data, len, 0xAA);

                let i = (idx_pick as usize) % num_data;
                let slot = dslots[i];
                let noise = gen_data(1, len, noise_seed).remove(0);
                let new_shard = xor_vec(&data[i], &noise);
                let delta = xor_vec(&data[i], &new_shard);

                let pdelta = delta_encode_dirty(&pc, &pkinds, slot, &delta, len, 0x5A);

                let mut new_data = data.clone();
                new_data[i] = new_shard;
                let full = encode_all_dirty(&pc, &dslots, &pkinds, &new_data, len, 0xCC);

                for (j, &kind) in pkinds.iter().enumerate() {
                    assert_eq!(xor_vec(&old_parity[j], &pdelta[j]), full[j].clone());
                    let mut in_place = old_parity[j].clone();
                    pc.apply_delta(slot, kind, &delta, &mut in_place).unwrap();
                    assert_eq!(in_place, full[j].clone());
                }
            },
        );
}

/// Two sequential single-shard updates applied via deltas equal a full
/// re-encode of the final state.
#[test]
fn prop_multi_delta_composition() {
    let generator = (
        (2usize..=8, 1usize..=3, 0usize..LENS.len()),
        (
            bolero::produce::<u64>(),
            bolero::produce::<u64>(),
            bolero::produce::<u64>(),
            bolero::produce::<u64>(),
            bolero::produce::<u64>(),
        ),
    );
    bolero::check!(name = "prop_multi_delta_composition")
        .with_generator(generator)
        .with_iterations(256)
        .for_each(
            |&((num_data, num_parity, len_idx), (data_seed, n1, n2, slot_seed, pick))| {
                let len = LENS[len_idx];
                let (dslots, pkinds) = pick_sparse_slots(num_data, num_parity, slot_seed);
                let pc = ParityCode::with_slots(&dslots, &pkinds).unwrap();
                let data0 = gen_data(num_data, len, data_seed);
                let parity0 = encode_all_dirty(&pc, &dslots, &pkinds, &data0, len, 0xAA);

                let a = (pick as usize) % num_data;
                let b = ((pick >> 8) as usize) % num_data;
                let slot_a = dslots[a];
                let slot_b = dslots[b];

                // update a
                let sa = xor_vec(&data0[a], &gen_data(1, len, n1).remove(0));
                let da = xor_vec(&data0[a], &sa);
                let pd_a = delta_encode_dirty(&pc, &pkinds, slot_a, &da, len, 0x5A);
                let mut data1 = data0.clone();
                data1[a] = sa;
                let parity1: Vec<Vec<u8>> = (0..num_parity)
                    .map(|j| xor_vec(&parity0[j], &pd_a[j]))
                    .collect();

                // update b
                let sb = xor_vec(&data1[b], &gen_data(1, len, n2).remove(0));
                let db = xor_vec(&data1[b], &sb);
                let pd_b = delta_encode_dirty(&pc, &pkinds, slot_b, &db, len, 0xCC);
                let mut data2 = data1.clone();
                data2[b] = sb;
                let parity2: Vec<Vec<u8>> = (0..num_parity)
                    .map(|j| xor_vec(&parity1[j], &pd_b[j]))
                    .collect();

                let full = encode_all_dirty(&pc, &dslots, &pkinds, &data2, len, 0xAA);
                for j in 0..num_parity {
                    assert_eq!(parity2[j].clone(), full[j].clone());
                }
            },
        );
}

/// More than P erasures is refused cleanly; never fabricates data.
#[test]
fn prop_beyond_tolerance_is_clean_error() {
    let generator = (
        2usize..=8,
        1usize..=3,
        0usize..LENS.len(),
        bolero::produce::<u64>(),
        bolero::produce::<u64>(),
    );
    bolero::check!(name = "prop_beyond_tolerance_is_clean_error")
        .with_generator(generator)
        .with_iterations(256)
        .for_each(|&(num_data, num_parity, len_idx, data_seed, erase_seed)| {
            let len = LENS[len_idx];
            let total = num_data + num_parity;
            let erase_count = num_parity + 1;
            assert!(erase_count <= total);

            let dslots: Vec<DataSlot> = (0..num_data).map(|i| ds(i as u8)).collect();
            let pkinds: Vec<ParityKind> = ParityKind::ALL[..num_parity].to_vec();
            let mut pc = ParityCode::new(num_data, num_parity).unwrap();
            let data = gen_data(num_data, len, data_seed);
            let parity = encode_all_dirty(&pc, &dslots, &pkinds, &data, len, 0xAA);

            let mut shards: Vec<Vec<u8>> = Vec::with_capacity(total);
            shards.extend(data.iter().cloned());
            shards.extend(parity.iter().cloned());

            let mut positions: Vec<usize> = (0..total).collect();
            let mut rng = StdRng::seed_from_u64(erase_seed);
            positions.shuffle(&mut rng);
            let erased: std::collections::HashSet<usize> =
                positions.into_iter().take(erase_count).collect();

            let present: Vec<Shard<'_>> = (0..total)
                .filter(|k| !erased.contains(k))
                .map(|k| Shard::new(id_of(k, &dslots, &pkinds), shards[k].as_slice()))
                .collect();
            let mut out_bufs: Vec<(ShardId, Vec<u8>)> = erased
                .iter()
                .map(|&k| (id_of(k, &dslots, &pkinds), vec![0xAAu8; len]))
                .collect();

            let mut missing: Vec<ShardMut<'_>> = out_bufs
                .iter_mut()
                .map(|(id, b)| ShardMut::new(*id, b.as_mut_slice()))
                .collect();
            let err = pc.reconstruct(&present, &mut missing).unwrap_err();
            assert_eq!(
                err,
                ParityError::TooManyErasures {
                    num_parity,
                    missing: erase_count,
                }
            );
            assert!(
                out_bufs
                    .iter()
                    .all(|(_, buf)| buf.iter().all(|&b| b == 0xAA)),
                "TooManyErasures must leave output buffers untouched"
            );
        });
}

// ---- throughput smoke (run with --ignored --nocapture) --------------------

#[test]
#[ignore = "throughput smoke; run with --release --test parity_suite -- --ignored parity_throughput --nocapture"]
fn parity_throughput() {
    run_throughput(4, 2);
    run_throughput(4, 1);
}

fn run_throughput(num_data: usize, num_parity: usize) {
    use std::time::Instant;
    let len = 65536usize;
    let target_total = 64 * 1024 * 1024usize;
    let iters = target_total / (num_data * len);

    let dslots: Vec<DataSlot> = (0..num_data).map(|i| ds(i as u8)).collect();
    let pkinds = &ParityKind::ALL[..num_parity];
    let pc = ParityCode::new(num_data, num_parity).unwrap();
    let data = gen_data(num_data, len, 0xABCD);
    let mut parity: Vec<Vec<u8>> = (0..num_parity).map(|_| vec![0u8; len]).collect();
    let data_shards: Vec<DataShard<'_>> = dslots
        .iter()
        .zip(data.iter())
        .map(|(&s, v)| DataShard::new(s, v.as_slice()))
        .collect();

    let start = Instant::now();
    for _ in 0..iters {
        let mut par_shards: Vec<ParityShardMut<'_>> = pkinds
            .iter()
            .zip(parity.iter_mut())
            .map(|(&k, v)| ParityShardMut::new(k, v.as_mut_slice()))
            .collect();
        pc.encode(&data_shards, &mut par_shards).unwrap();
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
