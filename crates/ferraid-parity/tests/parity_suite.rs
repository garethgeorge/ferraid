#![forbid(unsafe_code)]

use ferraid_parity::{
    DataShard, DataSlot, MAX_DATA_DISKS, MAX_DATA_SLOT, MAX_PARITY, Parities, ParityCode,
    ParityError, ParityKind, ShardRole, SolveRequest, UpdateRequest, VerifyRequest,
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

fn xor_into(dst: &mut [u8], src: &[u8]) {
    assert_eq!(dst.len(), src.len());
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d ^= *s;
    }
}

fn xor_vec(a: &[u8], b: &[u8]) -> Vec<u8> {
    a.iter().zip(b).map(|(x, y)| x ^ y).collect()
}

fn parity_inputs<'a>(
    parity_kinds: &[ParityKind],
    parity_bufs: &'a [Vec<u8>],
) -> Parities<Option<&'a [u8]>> {
    let mut out = Parities::default();
    for (&kind, buf) in parity_kinds.iter().zip(parity_bufs.iter()) {
        out[kind] = Some(buf.as_slice());
    }
    out
}

fn parity_roles_out<'a>(
    parity_kinds: &[ParityKind],
    parity_bufs: &'a mut [Vec<u8>],
) -> Parities<ShardRole<'a>> {
    let mut out = Parities::default();
    for (&kind, buf) in parity_kinds.iter().zip(parity_bufs.iter_mut()) {
        out[kind] = ShardRole::Output(buf.as_mut_slice());
    }
    out
}

fn parity_mut_opts<'a>(
    parity_kinds: &[ParityKind],
    parity_bufs: &'a mut [Vec<u8>],
) -> Parities<Option<&'a mut [u8]>> {
    let mut out = Parities::default();
    for (&kind, buf) in parity_kinds.iter().zip(parity_bufs.iter_mut()) {
        out[kind] = Some(buf.as_mut_slice());
    }
    out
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
    let mut data_shards: Vec<DataShard<ShardRole<'_>>> = data_slots
        .iter()
        .zip(data.iter())
        .map(|(&slot, b)| DataShard::new(slot, ShardRole::Input(b.as_slice())))
        .collect();
    let parity_roles = parity_roles_out(parity_kinds, &mut parity);
    pc.solve(SolveRequest {
        data: &mut data_shards,
        parity: parity_roles,
    })
    .unwrap();
    parity
}

fn verify_healthy(
    pc: &ParityCode,
    data_slots: &[DataSlot],
    parity_kinds: &[ParityKind],
    data: &[Vec<u8>],
    parity: &[Vec<u8>],
) -> Result<bool, ParityError> {
    let dshards: Vec<DataShard<Option<&[u8]>>> = data_slots
        .iter()
        .zip(data.iter())
        .map(|(&slot, b)| DataShard::new(slot, Some(b.as_slice())))
        .collect();
    let pinputs = parity_inputs(parity_kinds, parity);
    pc.verify(VerifyRequest {
        data: &dshards,
        parity: pinputs,
    })
}

fn update_all_parities(
    pc: &ParityCode,
    slot: DataSlot,
    old: &[u8],
    new: &[u8],
    parity_kinds: &[ParityKind],
    parity: &mut [Vec<u8>],
) -> Result<(), ParityError> {
    let old_snapshot = old.to_vec();
    let p_mut = parity_mut_opts(parity_kinds, parity);
    let res = pc.update(UpdateRequest {
        slot,
        old,
        new,
        parity: p_mut,
    });
    assert_eq!(old, old_snapshot.as_slice(), "update must never mutate old");
    res
}

fn update_single_parity(
    pc: &ParityCode,
    slot: DataSlot,
    kind: ParityKind,
    old: &[u8],
    new: &[u8],
    parity_buf: &mut [u8],
) -> Result<(), ParityError> {
    let old_snapshot = old.to_vec();
    let parity = Parities::default().with(kind, Some(parity_buf));
    let res = pc.update(UpdateRequest {
        slot,
        old,
        new,
        parity,
    });
    assert_eq!(old, old_snapshot.as_slice(), "update must never mutate old");
    res
}

fn verify_all_erasure_subsets(
    pc: &ParityCode,
    data_slots: &[DataSlot],
    parity_kinds: &[ParityKind],
    data: &[Vec<u8>],
    len: usize,
) {
    let num_data = data_slots.len();
    let num_parity = parity_kinds.len();
    let total = num_data + num_parity;
    let parity = encode_all_dirty(pc, data_slots, parity_kinds, data, len, 0x5A);

    for mask in 0u32..(1u32 << total) {
        if (mask.count_ones() as usize) > num_parity {
            continue;
        }
        let mut data_out: Vec<(usize, DataSlot, Vec<u8>)> = Vec::new();
        for (i, &slot) in data_slots.iter().enumerate() {
            if (mask & (1u32 << i)) != 0 {
                data_out.push((i, slot, vec![0xAAu8; len]));
            }
        }
        let mut par_out: Vec<(usize, ParityKind, Vec<u8>)> = Vec::new();
        for (j, &kind) in parity_kinds.iter().enumerate() {
            if (mask & (1u32 << (num_data + j))) != 0 {
                par_out.push((j, kind, vec![0xAAu8; len]));
            }
        }

        let res = {
            let mut data_roles: Vec<DataShard<ShardRole<'_>>> = Vec::with_capacity(num_data);
            let mut out_iter = data_out.iter_mut();
            for (i, &slot) in data_slots.iter().enumerate() {
                if (mask & (1u32 << i)) != 0 {
                    let (_, _, buf) = out_iter.next().unwrap();
                    data_roles.push(DataShard::new(slot, ShardRole::Output(buf.as_mut_slice())));
                } else {
                    data_roles.push(DataShard::new(slot, ShardRole::Input(data[i].as_slice())));
                }
            }
            let mut parity_roles = Parities::default();
            let mut pout_iter = par_out.iter_mut();
            for (j, &kind) in parity_kinds.iter().enumerate() {
                if (mask & (1u32 << (num_data + j))) != 0 {
                    let (_, _, buf) = pout_iter.next().unwrap();
                    parity_roles[kind] = ShardRole::Output(buf.as_mut_slice());
                } else {
                    parity_roles[kind] = ShardRole::Input(parity[j].as_slice());
                }
            }
            pc.solve(SolveRequest {
                data: &mut data_roles,
                parity: parity_roles,
            })
        };

        if mask == 0 {
            assert_eq!(res, Err(ParityError::NoOutputShards));
            continue;
        }
        res.unwrap();
        for (i, slot, buf) in &data_out {
            assert_eq!(buf, &data[*i], "failed mask={mask:#b}, slot={slot}");
        }
        for (j, kind, buf) in &par_out {
            assert_eq!(buf, &parity[*j], "failed mask={mask:#b}, kind={kind}");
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
    assert_eq!(DataSlot::ZERO.get(), 0);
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
    assert_eq!(ParityKind::from_u8(0), Some(ParityKind::P));
    assert_eq!(ParityKind::from_u8(1), Some(ParityKind::Q));
    assert_eq!(ParityKind::from_u8(2), Some(ParityKind::R));
    assert_eq!(ParityKind::from_u8(3), None);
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
}

#[test]
fn permuted_shard_order_invariance() {
    let slots = [ds(1), ds(9), ds(42), ds(200)];
    let pkinds = [ParityKind::P, ParityKind::Q, ParityKind::R];
    let pc = ParityCode::with_slots(&slots, &pkinds).unwrap();
    let len = 513;
    let data = gen_data(4, len, 0x9E_4D);
    let canonical_parity = encode_all_dirty(&pc, &slots, &pkinds, &data, len, 0xAA);

    // Permuted solve (encode) order.
    let mut p_r = vec![0x5Au8; len];
    let mut p_p = vec![0x5Au8; len];
    let mut p_q = vec![0x5Au8; len];
    {
        let mut perm_data = [
            DataShard::new(ds(200), ShardRole::Input(&data[3])),
            DataShard::new(ds(9), ShardRole::Input(&data[1])),
            DataShard::new(ds(42), ShardRole::Input(&data[2])),
            DataShard::new(ds(1), ShardRole::Input(&data[0])),
        ];
        pc.solve(SolveRequest {
            data: &mut perm_data,
            parity: Parities {
                p: ShardRole::Output(&mut p_p),
                q: ShardRole::Output(&mut p_q),
                r: ShardRole::Output(&mut p_r),
            },
        })
        .unwrap();
    }
    assert_eq!(p_p, canonical_parity[0]);
    assert_eq!(p_q, canonical_parity[1]);
    assert_eq!(p_r, canonical_parity[2]);

    // Permuted verify order.
    let perm_verify = [
        DataShard::new(ds(200), Some(data[3].as_slice())),
        DataShard::new(ds(9), Some(data[1].as_slice())),
        DataShard::new(ds(42), Some(data[2].as_slice())),
        DataShard::new(ds(1), Some(data[0].as_slice())),
    ];
    assert!(
        pc.verify(VerifyRequest {
            data: &perm_verify,
            parity: Parities {
                p: Some(&p_p),
                q: Some(&p_q),
                r: Some(&p_r),
            },
        })
        .unwrap()
    );

    // Permuted solve (reconstruct 2 data + 1 parity missing).
    let mut out_d200 = vec![0xAAu8; len];
    let mut out_r = vec![0xAAu8; len];
    let mut out_d9 = vec![0xAAu8; len];
    {
        let mut data_roles = [
            DataShard::new(ds(200), ShardRole::Output(&mut out_d200)),
            DataShard::new(ds(42), ShardRole::Input(&data[2])),
            DataShard::new(ds(9), ShardRole::Output(&mut out_d9)),
            DataShard::new(ds(1), ShardRole::Input(&data[0])),
        ];
        pc.solve(SolveRequest {
            data: &mut data_roles,
            parity: Parities {
                p: ShardRole::Input(&p_p),
                q: ShardRole::Input(&p_q),
                r: ShardRole::Output(&mut out_r),
            },
        })
        .unwrap();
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
    let pc = ParityCode::with_slots(&slots, &pkinds).unwrap();

    for &len in &lens {
        let data = gen_data(slots.len(), len, 0xD1FF ^ len as u64);
        let parities = encode_all_dirty(&pc, &slots, &pkinds, &data, len, 0xAA);

        let new_s64 = gen_data(1, len, 0x999 ^ len as u64).remove(0);
        let mut applied_single = parities.clone();
        for (j, &kind) in pkinds.iter().enumerate() {
            update_single_parity(
                &pc,
                ds(64),
                kind,
                &data[3],
                &new_s64,
                &mut applied_single[j],
            )
            .unwrap();
        }
        let mut applied_all = parities.clone();
        update_all_parities(&pc, ds(64), &data[3], &new_s64, &pkinds, &mut applied_all).unwrap();

        let mut updated_data = data.clone();
        updated_data[3] = new_s64;
        let expected_parity = encode_all_dirty(&pc, &slots, &pkinds, &updated_data, len, 0x5A);
        assert_eq!(applied_single, expected_parity, "single update len={len}");
        assert_eq!(applied_all, expected_parity, "batch update len={len}");

        assert!(verify_healthy(&pc, &slots, &pkinds, &data, &parities).unwrap());

        let mut bad = parities.clone();
        bad[2][len - 1] ^= 0x01;
        assert!(!verify_healthy(&pc, &slots, &pkinds, &data, &bad).unwrap());

        // Erase 3 data disks {0, 64, 254} and solve into dirty buffers.
        let mut r0 = vec![0xAAu8; len];
        let mut r64 = vec![0x5Au8; len];
        let mut r254 = vec![0xCCu8; len];
        {
            let mut data_roles = [
                DataShard::new(slots[0], ShardRole::Output(&mut r0)),
                DataShard::new(slots[1], ShardRole::Input(&data[1])),
                DataShard::new(slots[2], ShardRole::Input(&data[2])),
                DataShard::new(slots[3], ShardRole::Output(&mut r64)),
                DataShard::new(slots[4], ShardRole::Input(&data[4])),
                DataShard::new(slots[5], ShardRole::Input(&data[5])),
                DataShard::new(slots[6], ShardRole::Output(&mut r254)),
            ];
            pc.solve(SolveRequest {
                data: &mut data_roles,
                parity: Parities {
                    p: ShardRole::Input(&parities[0]),
                    q: ShardRole::Input(&parities[1]),
                    r: ShardRole::Input(&parities[2]),
                },
            })
            .unwrap();
        }
        assert_eq!(r0, data[0], "solve d0 len={len}");
        assert_eq!(r64, data[3], "solve d64 len={len}");
        assert_eq!(r254, data[6], "solve d254 len={len}");
    }
}

// ---- chunk boundary tests -------------------------------------------------

#[test]
fn chunk_boundary_lengths_solve_verify_update() {
    let boundary_lens = [511usize, 512, 513, 4095, 4096, 4097];
    let slots = [ds(0), ds(3), ds(17), ds(64), ds(254)];
    let pkinds = ParityKind::ALL;
    let pc = ParityCode::with_slots(&slots, &pkinds).unwrap();

    for &len in &boundary_lens {
        let data = gen_data(slots.len(), len, 0xCB00 ^ len as u64);
        let parities = encode_all_dirty(&pc, &slots, &pkinds, &data, len, 0xAA);

        // Healthy verify.
        assert!(
            verify_healthy(&pc, &slots, &pkinds, &data, &parities).unwrap(),
            "healthy verify failed at len={len}"
        );
        // Degraded verify (1 missing data with 3 parities).
        let deg_data: Vec<DataShard<Option<&[u8]>>> = slots
            .iter()
            .zip(&data)
            .enumerate()
            .map(|(i, (&s, b))| DataShard::new(s, (i != 2).then_some(b.as_slice())))
            .collect();
        assert!(
            pc.verify(VerifyRequest {
                data: &deg_data,
                parity: parity_inputs(&pkinds, &parities),
            })
            .unwrap(),
            "degraded verify failed at len={len}"
        );

        // Flip last byte and verify catches it.
        let mut bad_p = parities.clone();
        bad_p[2][len - 1] ^= 0x01;
        assert!(!verify_healthy(&pc, &slots, &pkinds, &data, &bad_p).unwrap());
        assert!(
            !pc.verify(VerifyRequest {
                data: &deg_data,
                parity: parity_inputs(&pkinds, &bad_p),
            })
            .unwrap()
        );

        // Update and compare against full re-encode.
        let new_s1 = gen_data(1, len, 0xF00D ^ len as u64).remove(0);
        let mut updated_par = parities.clone();
        update_all_parities(&pc, slots[1], &data[1], &new_s1, &pkinds, &mut updated_par).unwrap();
        let mut updated_data = data.clone();
        updated_data[1] = new_s1;
        let expected = encode_all_dirty(&pc, &slots, &pkinds, &updated_data, len, 0x5A);
        assert_eq!(updated_par, expected, "update mismatch at len={len}");

        // Solve 2 data + 1 parity simultaneously into dirty buffers.
        let mut out_d0 = vec![0xAAu8; len];
        let mut out_d254 = vec![0x5Au8; len];
        let mut out_q = vec![0xCCu8; len];
        {
            let mut data_roles = [
                DataShard::new(slots[0], ShardRole::Output(&mut out_d0)),
                DataShard::new(slots[1], ShardRole::Input(&updated_data[1])),
                DataShard::new(slots[2], ShardRole::Input(&updated_data[2])),
                DataShard::new(slots[3], ShardRole::Input(&updated_data[3])),
                DataShard::new(slots[4], ShardRole::Output(&mut out_d254)),
            ];
            pc.solve(SolveRequest {
                data: &mut data_roles,
                parity: Parities {
                    p: ShardRole::Input(&updated_par[0]),
                    q: ShardRole::Output(&mut out_q),
                    r: ShardRole::Input(&updated_par[2]),
                },
            })
            .unwrap();
        }
        assert_eq!(out_d0, updated_data[0], "solve d0 len={len}");
        assert_eq!(out_d254, updated_data[4], "solve d254 len={len}");
        assert_eq!(out_q, updated_par[1], "solve Q len={len}");
    }
}

// ---- solve, degraded verify, and update behavioral tests ------------------

#[test]
fn solve_over_tolerance_returns_insufficient_parity_independent_of_order() {
    let slots = [ds(0), ds(1), ds(2), ds(3)];
    let pc = ParityCode::with_slots(&slots, &ParityKind::ALL).unwrap();
    let len = 64;
    let p_in = vec![0x11u8; len];
    let q_in = vec![0x22u8; len];
    let r_in = vec![0x33u8; len];

    // [Absent, Absent, Absent, Output]
    let mut out_last = vec![0xAAu8; len];
    {
        let mut data = [
            DataShard::new(ds(0), ShardRole::Absent),
            DataShard::new(ds(1), ShardRole::Absent),
            DataShard::new(ds(2), ShardRole::Absent),
            DataShard::new(ds(3), ShardRole::Output(&mut out_last)),
        ];
        assert_eq!(
            pc.solve(SolveRequest {
                data: &mut data,
                parity: Parities {
                    p: ShardRole::Input(&p_in),
                    q: ShardRole::Input(&q_in),
                    r: ShardRole::Input(&r_in),
                },
            }),
            Err(ParityError::InsufficientParity {
                needed: 4,
                present: 3,
            })
        );
    }

    // [Output, Absent, Absent, Absent]
    let mut out_first = vec![0xAAu8; len];
    {
        let mut data = [
            DataShard::new(ds(0), ShardRole::Output(&mut out_first)),
            DataShard::new(ds(1), ShardRole::Absent),
            DataShard::new(ds(2), ShardRole::Absent),
            DataShard::new(ds(3), ShardRole::Absent),
        ];
        assert_eq!(
            pc.solve(SolveRequest {
                data: &mut data,
                parity: Parities {
                    p: ShardRole::Input(&p_in),
                    q: ShardRole::Input(&q_in),
                    r: ShardRole::Input(&r_in),
                },
            }),
            Err(ParityError::InsufficientParity {
                needed: 4,
                present: 3,
            })
        );
    }
}

#[test]
fn solve_hoists_all_ones_parity_row_from_nonzero_position() {
    // With data slots [85, 170] (since 2^85 = alpha, alpha^2 = 2^170, alpha^3 = 1,
    // 1 ^ alpha ^ alpha^2 = 0), solving [d0, d1] from [P, Q] while outputting R
    // yields R = P ^ Q — an all-ones row at output index 2 that triggers row0_xor hoisting.
    let slots = [ds(85), ds(170)];
    let pc = ParityCode::with_slots(&slots, &ParityKind::ALL).unwrap();
    for len in [63usize, 4096, 4113] {
        let data = gen_data(slots.len(), len, 0x85AA + len as u64);
        let parity = encode_all_dirty(&pc, &slots, &ParityKind::ALL, &data, len, 0xAA);
        let mut out0 = vec![0xCCu8; len];
        let mut out1 = vec![0xCCu8; len];
        let mut out_r = vec![0xCCu8; len];
        let mut data_roles = [
            DataShard::new(slots[0], ShardRole::Output(&mut out0)),
            DataShard::new(slots[1], ShardRole::Output(&mut out1)),
        ];
        pc.solve(SolveRequest {
            data: &mut data_roles,
            parity: Parities {
                p: ShardRole::Input(&parity[0]),
                q: ShardRole::Input(&parity[1]),
                r: ShardRole::Output(&mut out_r),
            },
        })
        .unwrap();
        assert_eq!(out0, data[0], "d0 mismatch len={len}");
        assert_eq!(out1, data[1], "d1 mismatch len={len}");
        assert_eq!(out_r, parity[2], "R mismatch len={len}");
    }
}

#[test]
fn solve_no_output_shards_returns_error() {
    let pc = ParityCode::with_slots(&[ds(0), ds(2), ds(4)], &ParityKind::ALL).unwrap();
    let len = 64;
    let data = gen_data(3, len, 0x1111);
    let parity = encode_all_dirty(
        &pc,
        &[ds(0), ds(2), ds(4)],
        &ParityKind::ALL,
        &data,
        len,
        0xAA,
    );

    let mut data_roles = [
        DataShard::new(ds(0), ShardRole::Input(&data[0])),
        DataShard::new(ds(2), ShardRole::Input(&data[1])),
        DataShard::new(ds(4), ShardRole::Input(&data[2])),
    ];
    let err = pc
        .solve(SolveRequest {
            data: &mut data_roles,
            parity: Parities {
                p: ShardRole::Input(&parity[0]),
                q: ShardRole::Input(&parity[1]),
                r: ShardRole::Input(&parity[2]),
            },
        })
        .unwrap_err();
    assert_eq!(err, ParityError::NoOutputShards);

    // Even with an absent data shard, zero Output shards is rejected.
    let mut data_roles_absent = [
        DataShard::new(ds(0), ShardRole::Absent),
        DataShard::new(ds(2), ShardRole::Input(&data[1])),
        DataShard::new(ds(4), ShardRole::Input(&data[2])),
    ];
    let err_absent = pc
        .solve(SolveRequest {
            data: &mut data_roles_absent,
            parity: Parities {
                p: ShardRole::Input(&parity[0]),
                q: ShardRole::Input(&parity[1]),
                r: ShardRole::Absent,
            },
        })
        .unwrap_err();
    assert_eq!(err_absent, ParityError::NoOutputShards);
}

#[test]
fn solve_with_absent_missing_data_shard() {
    let slots = [ds(0), ds(5), ds(12), ds(200)];
    let pc = ParityCode::with_slots(&slots, &ParityKind::ALL).unwrap();
    let len = 513;
    let data = gen_data(slots.len(), len, 0xAB5E);
    let parity = encode_all_dirty(&pc, &slots, &ParityKind::ALL, &data, len, 0x5A);

    // 2 missing data shards: ds(5) requested as Output, ds(200) marked Absent.
    let mut out_d5 = vec![0xAAu8; len];
    {
        let mut data_roles = [
            DataShard::new(ds(0), ShardRole::Input(&data[0])),
            DataShard::new(ds(5), ShardRole::Output(&mut out_d5)),
            DataShard::new(ds(12), ShardRole::Input(&data[2])),
            DataShard::new(ds(200), ShardRole::Absent),
        ];
        pc.solve(SolveRequest {
            data: &mut data_roles,
            parity: Parities {
                p: ShardRole::Input(&parity[0]),
                q: ShardRole::Input(&parity[1]),
                r: ShardRole::Absent,
            },
        })
        .unwrap();
    }
    assert_eq!(out_d5, data[1]);
}

#[test]
fn solve_ignores_surplus_corrupted_parity_in_pqr_order() {
    let slots = [ds(0), ds(4), ds(19), ds(254)];
    let pc = ParityCode::with_slots(&slots, &ParityKind::ALL).unwrap();
    let len = 257;
    let data = gen_data(slots.len(), len, 0x5011);
    let parity = encode_all_dirty(&pc, &slots, &ParityKind::ALL, &data, len, 0xAA);

    // Corrupt R completely. Since 2 data shards are missing and P, Q, R are all
    // Input, solve must pick strictly the first 2 in canonical P -> Q -> R order
    // (P and Q), ignoring the corrupted surplus R.
    let mut corrupt_r = parity[2].clone();
    corrupt_r[0] ^= 0xFF;
    corrupt_r[len / 2] ^= 0xAA;
    corrupt_r[len - 1] ^= 0x55;

    let mut out_d4 = vec![0xAAu8; len];
    let mut out_d254 = vec![0x5Au8; len];
    {
        let mut data_roles = [
            DataShard::new(ds(0), ShardRole::Input(&data[0])),
            DataShard::new(ds(4), ShardRole::Output(&mut out_d4)),
            DataShard::new(ds(19), ShardRole::Input(&data[2])),
            DataShard::new(ds(254), ShardRole::Output(&mut out_d254)),
        ];
        pc.solve(SolveRequest {
            data: &mut data_roles,
            parity: Parities {
                p: ShardRole::Input(&parity[0]),
                q: ShardRole::Input(&parity[1]),
                r: ShardRole::Input(&corrupt_r),
            },
        })
        .unwrap();
    }
    assert_eq!(out_d4, data[1]);
    assert_eq!(out_d254, data[3]);
}

#[test]
fn degraded_verify_modes_and_insufficient_parity() {
    let slots = [ds(0), ds(7), ds(63), ds(254)];
    let len = 513;
    let data = gen_data(slots.len(), len, 0xDE6A);

    // 1 missing data with 2 parities (P, Q).
    {
        let pkinds = [ParityKind::P, ParityKind::Q];
        let pc = ParityCode::with_slots(&slots, &pkinds).unwrap();
        let parity = encode_all_dirty(&pc, &slots, &pkinds, &data, len, 0xAA);
        let deg_data = [
            DataShard::new(slots[0], Some(data[0].as_slice())),
            DataShard::new(slots[1], None),
            DataShard::new(slots[2], Some(data[2].as_slice())),
            DataShard::new(slots[3], Some(data[3].as_slice())),
        ];

        assert!(
            pc.verify(VerifyRequest {
                data: &deg_data,
                parity: Parities {
                    p: Some(&parity[0]),
                    q: Some(&parity[1]),
                    r: None,
                },
            })
            .unwrap()
        );

        // Flip byte in solve parity (P).
        let mut bad_p = parity[0].clone();
        bad_p[17] ^= 0x01;
        assert!(
            !pc.verify(VerifyRequest {
                data: &deg_data,
                parity: Parities {
                    p: Some(&bad_p),
                    q: Some(&parity[1]),
                    r: None,
                },
            })
            .unwrap()
        );

        // Flip byte in check parity (Q).
        let mut bad_q = parity[1].clone();
        bad_q[len - 1] ^= 0x80;
        assert!(
            !pc.verify(VerifyRequest {
                data: &deg_data,
                parity: Parities {
                    p: Some(&parity[0]),
                    q: Some(&bad_q),
                    r: None,
                },
            })
            .unwrap()
        );

        // Insufficient parity: 1 missing data requires 2 parities, only 1 present.
        assert_eq!(
            pc.verify(VerifyRequest {
                data: &deg_data,
                parity: Parities {
                    p: Some(&parity[0]),
                    q: None,
                    r: None,
                },
            })
            .unwrap_err(),
            ParityError::InsufficientParity {
                needed: 2,
                present: 1
            }
        );
    }

    // 1 missing data and 2 missing data with 3 parities (P, Q, R).
    {
        let pkinds = ParityKind::ALL;
        let pc = ParityCode::with_slots(&slots, &pkinds).unwrap();
        let parity = encode_all_dirty(&pc, &slots, &pkinds, &data, len, 0x5A);

        // 1 missing data with all 3 parities.
        let deg1 = [
            DataShard::new(slots[0], None),
            DataShard::new(slots[1], Some(data[1].as_slice())),
            DataShard::new(slots[2], Some(data[2].as_slice())),
            DataShard::new(slots[3], Some(data[3].as_slice())),
        ];
        assert!(
            pc.verify(VerifyRequest {
                data: &deg1,
                parity: parity_inputs(&pkinds, &parity),
            })
            .unwrap()
        );
        for p_idx in 0..3 {
            let mut bad = parity.clone();
            bad[p_idx][255] ^= 0x04;
            assert!(
                !pc.verify(VerifyRequest {
                    data: &deg1,
                    parity: parity_inputs(&pkinds, &bad),
                })
                .unwrap(),
                "1-missing-data degraded verify missed flip in parity {p_idx}"
            );
        }

        // 2 missing data with all 3 parities.
        let deg2 = [
            DataShard::new(slots[0], None),
            DataShard::new(slots[1], Some(data[1].as_slice())),
            DataShard::new(slots[2], None),
            DataShard::new(slots[3], Some(data[3].as_slice())),
        ];
        assert!(
            pc.verify(VerifyRequest {
                data: &deg2,
                parity: parity_inputs(&pkinds, &parity),
            })
            .unwrap()
        );
        for p_idx in 0..3 {
            let mut bad = parity.clone();
            bad[p_idx][33] ^= 0x20;
            assert!(
                !pc.verify(VerifyRequest {
                    data: &deg2,
                    parity: parity_inputs(&pkinds, &bad),
                })
                .unwrap(),
                "2-missing-data degraded verify missed flip in parity {p_idx}"
            );
        }

        // Insufficient parity: 2 missing data needs 3 parities, only 2 present.
        assert_eq!(
            pc.verify(VerifyRequest {
                data: &deg2,
                parity: Parities {
                    p: Some(&parity[0]),
                    q: Some(&parity[1]),
                    r: None,
                },
            })
            .unwrap_err(),
            ParityError::InsufficientParity {
                needed: 3,
                present: 2
            }
        );

        // Insufficient parity: 3 missing data needs 4 parities, only 3 present.
        let deg3 = [
            DataShard::new(slots[0], None),
            DataShard::new(slots[1], None),
            DataShard::new(slots[2], None),
            DataShard::new(slots[3], Some(data[3].as_slice())),
        ];
        assert_eq!(
            pc.verify(VerifyRequest {
                data: &deg3,
                parity: parity_inputs(&pkinds, &parity),
            })
            .unwrap_err(),
            ParityError::InsufficientParity {
                needed: 4,
                present: 3
            }
        );
    }
}

#[test]
fn update_with_zero_parities_is_validated_noop() {
    let pc = ParityCode::with_slots(&[ds(0), ds(2), ds(4)], &ParityKind::ALL).unwrap();
    let old = vec![0x11u8; 64];
    let new = vec![0x22u8; 64];
    pc.update(UpdateRequest {
        slot: ds(2),
        old: &old,
        new: &new,
        parity: Parities::default(),
    })
    .unwrap();

    // Validation still runs when zero parities are requested.
    assert_eq!(
        pc.update(UpdateRequest {
            slot: ds(1),
            old: &old,
            new: &new,
            parity: Parities::default(),
        })
        .unwrap_err(),
        ParityError::UnknownDataSlot { slot: ds(1) }
    );
    assert_eq!(
        pc.update(UpdateRequest {
            slot: ds(2),
            old: &[],
            new: &[],
            parity: Parities::default(),
        })
        .unwrap_err(),
        ParityError::EmptyShard
    );
    assert_eq!(
        pc.update(UpdateRequest {
            slot: ds(2),
            old: &old,
            new: &[0x22u8; 32],
            parity: Parities::default(),
        })
        .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 64,
            got: 32
        }
    );
}

// ---- exhaustive & subset tests --------------------------------------------

#[test]
fn exhaustive_erasures_sparse_slots_n5_p3() {
    let slots = [ds(0), ds(7), ds(42), ds(128), ds(254)];
    let pc = ParityCode::with_slots(&slots, &ParityKind::ALL).unwrap();
    for &len in &[127usize, 4095] {
        let data = gen_data(slots.len(), len, 0xE5 + len as u64);
        verify_all_erasure_subsets(&pc, &slots, &ParityKind::ALL, &data, len);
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
            let pc = ParityCode::with_slots(slots, pkinds).unwrap();
            verify_all_erasure_subsets(&pc, slots, canonical_pkinds, &data, len);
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
        let pc = ParityCode::with_slots(data_slots, pkinds).unwrap();
        verify_all_erasure_subsets(&pc, data_slots, canonical_pkinds, &data, len);

        let parity = encode_all_dirty(&pc, data_slots, canonical_pkinds, &data, len, 0xAA);
        assert!(verify_healthy(&pc, data_slots, canonical_pkinds, &data, &parity).unwrap());

        let new_s2 = gen_data(1, len, 0xCAFE).remove(0);
        let target_slot = data_slots[2];
        let mut patched = parity.clone();
        update_all_parities(
            &pc,
            target_slot,
            &data[2],
            &new_s2,
            canonical_pkinds,
            &mut patched,
        )
        .unwrap();
        let mut new_data = data.clone();
        new_data[2] = new_s2;
        let full = encode_all_dirty(&pc, data_slots, canonical_pkinds, &new_data, len, 0x5A);
        assert_eq!(patched, full);
    }
}

#[test]
fn max_data_disks_255_full_operations_and_boundaries() {
    let slots: Vec<DataSlot> = (0..=MAX_DATA_SLOT).map(ds).collect();
    let len = 67;
    let data = gen_data(MAX_DATA_DISKS, len, 0x255);

    // Full P+Q+R operations at N=255.
    let pc = ParityCode::new(MAX_DATA_DISKS, MAX_PARITY).unwrap();
    let parity = encode_all_dirty(&pc, &slots, &ParityKind::ALL, &data, len, 0xAA);
    assert!(verify_healthy(&pc, &slots, &ParityKind::ALL, &data, &parity).unwrap());

    let mut bad_parity = parity.clone();
    bad_parity[1][33] ^= 0x04;
    assert!(!verify_healthy(&pc, &slots, &ParityKind::ALL, &data, &bad_parity).unwrap());

    // update across word-boundary slots.
    let delta = gen_data(1, len, 0xBD12).remove(0);
    for &idx in &[0usize, 63, 64, 127, 128, 191, 192, 254] {
        let slot = ds(idx as u8);
        let new_val = xor_vec(&data[idx], &delta);
        let mut updated_data = data.clone();
        updated_data[idx] = new_val.clone();
        let full = encode_all_dirty(&pc, &slots, &ParityKind::ALL, &updated_data, len, 0xAA);
        let mut updated = parity.clone();
        update_all_parities(
            &pc,
            slot,
            &data[idx],
            &new_val,
            &ParityKind::ALL,
            &mut updated,
        )
        .unwrap();
        assert_eq!(updated, full);
    }

    // 3-data erasure {0, 127, 254} with dirty output buffers.
    let mut r0 = vec![0xAAu8; len];
    let mut r127 = vec![0x5Au8; len];
    let mut r254 = vec![0xCCu8; len];
    {
        let mut data_roles: Vec<DataShard<ShardRole<'_>>> = Vec::with_capacity(MAX_DATA_DISKS);
        let mut o0 = Some(r0.as_mut_slice());
        let mut o127 = Some(r127.as_mut_slice());
        let mut o254 = Some(r254.as_mut_slice());
        for i in 0..MAX_DATA_DISKS {
            let role = match i {
                0 => ShardRole::Output(o0.take().unwrap()),
                127 => ShardRole::Output(o127.take().unwrap()),
                254 => ShardRole::Output(o254.take().unwrap()),
                _ => ShardRole::Input(data[i].as_slice()),
            };
            data_roles.push(DataShard::new(slots[i], role));
        }
        pc.solve(SolveRequest {
            data: &mut data_roles,
            parity: Parities {
                p: ShardRole::Input(&parity[0]),
                q: ShardRole::Input(&parity[1]),
                r: ShardRole::Input(&parity[2]),
            },
        })
        .unwrap();
    }
    assert_eq!(r0, data[0]);
    assert_eq!(r127, data[127]);
    assert_eq!(r254, data[254]);

    // Erase word-boundary pairs {63, 64, 191} and {64, 128, 192}.
    for erased in [[63usize, 64, 191], [64, 128, 192]] {
        let mut bufs = vec![vec![0xAAu8; len]; 3];
        {
            let [b0, b1, b2] = bufs.as_mut_slice() else {
                unreachable!()
            };
            let mut b0 = Some(b0.as_mut_slice());
            let mut b1 = Some(b1.as_mut_slice());
            let mut b2 = Some(b2.as_mut_slice());
            let mut data_roles: Vec<DataShard<ShardRole<'_>>> = Vec::with_capacity(MAX_DATA_DISKS);
            for i in 0..MAX_DATA_DISKS {
                let role = if i == erased[0] {
                    ShardRole::Output(b0.take().unwrap())
                } else if i == erased[1] {
                    ShardRole::Output(b1.take().unwrap())
                } else if i == erased[2] {
                    ShardRole::Output(b2.take().unwrap())
                } else {
                    ShardRole::Input(data[i].as_slice())
                };
                data_roles.push(DataShard::new(slots[i], role));
            }
            pc.solve(SolveRequest {
                data: &mut data_roles,
                parity: Parities {
                    p: ShardRole::Input(&parity[0]),
                    q: ShardRole::Input(&parity[1]),
                    r: ShardRole::Input(&parity[2]),
                },
            })
            .unwrap();
        }
        for (j, &i) in erased.iter().enumerate() {
            assert_eq!(bufs[j], data[i], "word-boundary erasure failed at {i}");
        }
    }

    // Erase data[0], data[254], parity[Q] with dirty buffers.
    let mut d0 = vec![0xAAu8; len];
    let mut d254 = vec![0x5Au8; len];
    let mut pq = vec![0xCCu8; len];
    {
        let mut o0 = Some(d0.as_mut_slice());
        let mut o254 = Some(d254.as_mut_slice());
        let mut data_roles: Vec<DataShard<ShardRole<'_>>> = Vec::with_capacity(MAX_DATA_DISKS);
        for i in 0..MAX_DATA_DISKS {
            let role = match i {
                0 => ShardRole::Output(o0.take().unwrap()),
                254 => ShardRole::Output(o254.take().unwrap()),
                _ => ShardRole::Input(data[i].as_slice()),
            };
            data_roles.push(DataShard::new(slots[i], role));
        }
        pc.solve(SolveRequest {
            data: &mut data_roles,
            parity: Parities {
                p: ShardRole::Input(&parity[0]),
                q: ShardRole::Output(&mut pq),
                r: ShardRole::Input(&parity[2]),
            },
        })
        .unwrap();
    }
    assert_eq!(d0, data[0]);
    assert_eq!(d254, data[254]);
    assert_eq!(pq, parity[1]);

    // All 7 non-empty parity subsets at N = 255.
    for &(pkinds, canonical_pkinds) in ALL_SEVEN_PARITY_SUBSETS {
        let pc_sub = ParityCode::with_slots(&slots, pkinds).unwrap();
        let par = encode_all_dirty(&pc_sub, &slots, canonical_pkinds, &data, len, 0x5A);
        assert!(verify_healthy(&pc_sub, &slots, canonical_pkinds, &data, &par).unwrap());

        let k = canonical_pkinds.len();
        let erased_idx = [0usize, 127, 254];
        let erased = &erased_idx[..k];
        let mut bufs: Vec<Vec<u8>> = (0..k).map(|_| vec![0xAAu8; len]).collect();
        {
            let mut out_opts: Vec<Option<&mut [u8]>> =
                bufs.iter_mut().map(|b| Some(b.as_mut_slice())).collect();
            let mut data_roles: Vec<DataShard<ShardRole<'_>>> = Vec::with_capacity(MAX_DATA_DISKS);
            for i in 0..MAX_DATA_DISKS {
                let role = if let Some(pos) = erased.iter().position(|&e| e == i) {
                    ShardRole::Output(out_opts[pos].take().unwrap())
                } else {
                    ShardRole::Input(data[i].as_slice())
                };
                data_roles.push(DataShard::new(slots[i], role));
            }
            let mut parity_roles = Parities::default();
            for (j, &pk) in canonical_pkinds.iter().enumerate() {
                parity_roles[pk] = ShardRole::Input(par[j].as_slice());
            }
            pc_sub
                .solve(SolveRequest {
                    data: &mut data_roles,
                    parity: parity_roles,
                })
                .unwrap();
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
    let pc = ParityCode::with_slots(&slots, &pkinds).unwrap();
    let len = 129usize;
    let data = gen_data(slots.len(), len, 0xB17F);
    let parity = encode_all_dirty(&pc, &slots, &pkinds, &data, len, 0xAA);

    let offsets = [0usize, 15, 16, 31, 32, 63, 64, len - 1];

    // Sanity: clean verify is true.
    assert!(verify_healthy(&pc, &slots, &pkinds, &data, &parity).unwrap());

    // Flip every single bit in every data shard at key SIMD/tail offsets.
    for d_idx in 0..slots.len() {
        for &off in &offsets {
            for bit in 0..8 {
                let mut bad_data = data.clone();
                bad_data[d_idx][off] ^= 1u8 << bit;
                assert!(
                    !verify_healthy(&pc, &slots, &pkinds, &bad_data, &parity).unwrap(),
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
                assert!(
                    !verify_healthy(&pc, &slots, &pkinds, &data, &bad_parity).unwrap(),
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
    assert!(!verify_healthy(&pc, &slots, &pkinds, &data, &bad_parity).unwrap());

    let mut bad_two = parity.clone();
    bad_two[0][17] ^= 0xFF;
    bad_two[1][17] ^= 0xFF;
    assert!(!verify_healthy(&pc, &slots, &pkinds, &data, &bad_two).unwrap());
}

// ---- multi-step delta sequence --------------------------------------------

#[test]
fn update_multi_step_sequence_including_zero_and_self_inverse() {
    let slots = [ds(0), ds(5), ds(63), ds(64), ds(128), ds(254)];
    let pkinds = ParityKind::ALL;
    let pc = ParityCode::with_slots(&slots, &pkinds).unwrap();
    let len = 513usize;

    let initial_data = gen_data(slots.len(), len, 0xD317A);
    let initial_parity = encode_all_dirty(&pc, &slots, &pkinds, &initial_data, len, 0xAA);

    let mut cur_data = initial_data.clone();
    let mut cur_parity = initial_parity.clone();
    let zero_delta = vec![0u8; len];
    let mut rng = StdRng::seed_from_u64(0x5E01_2026);
    let mut history: Vec<(usize, Vec<u8>, Vec<u8>)> = Vec::new();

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

        let old = cur_data[idx].clone();
        let mut new = old.clone();
        xor_into(&mut new, &delta);
        update_all_parities(&pc, slot, &old, &new, &pkinds, &mut cur_parity).unwrap();
        cur_data[idx] = new.clone();
        history.push((idx, old, new));

        let full = encode_all_dirty(&pc, &slots, &pkinds, &cur_data, len, 0x5A);
        assert_eq!(cur_parity, full, "mismatch after step {step}");
        assert!(verify_healthy(&pc, &slots, &pkinds, &cur_data, &cur_parity).unwrap());
    }

    // Apply all updates in reverse order (self-inverse in characteristic 2).
    for (idx, old, new) in history.into_iter().rev() {
        update_all_parities(&pc, slots[idx], &new, &old, &pkinds, &mut cur_parity).unwrap();
        cur_data[idx] = old;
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
        let pc = ParityCode::new(3, np).unwrap();
        let dslots = [ds(0), ds(1), ds(2)];
        let pkinds = &ParityKind::ALL[..np];
        for &len in &[1usize, 7, 4095] {
            let data = gen_data(3, len, len as u64);
            verify_all_erasure_subsets(&pc, &dslots, pkinds, &data, len);
        }

        let mut pbufs: Vec<Vec<u8>> = (0..np).map(|_| Vec::new()).collect();
        let mut data_roles = [
            DataShard::new(ds(0), ShardRole::Input(&[])),
            DataShard::new(ds(1), ShardRole::Input(&[])),
            DataShard::new(ds(2), ShardRole::Input(&[])),
        ];
        assert_eq!(
            pc.solve(SolveRequest {
                data: &mut data_roles,
                parity: parity_roles_out(pkinds, &mut pbufs),
            })
            .unwrap_err(),
            ParityError::EmptyShard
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
    let pc =
        ParityCode::with_slots(&[ds(0), ds(2), ds(4)], &[ParityKind::P, ParityKind::Q]).unwrap();
    let a = vec![0u8; 512];
    let b = vec![0u8; 510];
    let mut p0 = vec![0u8; 512];
    let mut p1 = vec![0u8; 512];
    let mut p1_short = vec![0u8; 510];

    // ---- solve errors ----
    assert_eq!(
        pc.solve(SolveRequest {
            data: &mut [
                DataShard::new(ds(0), ShardRole::Input(&a)),
                DataShard::new(ds(2), ShardRole::Input(&b)),
                DataShard::new(ds(4), ShardRole::Input(&a)),
            ],
            parity: Parities {
                p: ShardRole::Output(&mut p0),
                q: ShardRole::Output(&mut p1),
                r: ShardRole::Absent,
            },
        })
        .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 512,
            got: 510
        }
    );
    assert_eq!(
        pc.solve(SolveRequest {
            data: &mut [
                DataShard::new(ds(0), ShardRole::Input(&a)),
                DataShard::new(ds(2), ShardRole::Input(&a)),
                DataShard::new(ds(4), ShardRole::Input(&a)),
            ],
            parity: Parities {
                p: ShardRole::Output(&mut p0),
                q: ShardRole::Output(&mut p1_short),
                r: ShardRole::Absent,
            },
        })
        .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 512,
            got: 510
        }
    );
    assert_eq!(
        pc.solve(SolveRequest {
            data: &mut [
                DataShard::new(ds(0), ShardRole::Input(&a)),
                DataShard::new(ds(2), ShardRole::Input(&a)),
            ],
            parity: Parities {
                p: ShardRole::Output(&mut p0),
                q: ShardRole::Output(&mut p1),
                r: ShardRole::Absent,
            },
        })
        .unwrap_err(),
        ParityError::IncompleteDataSet
    );
    assert_eq!(
        pc.solve(SolveRequest {
            data: &mut [
                DataShard::new(ds(0), ShardRole::Input(&a)),
                DataShard::new(ds(1), ShardRole::Input(&a)),
                DataShard::new(ds(4), ShardRole::Input(&a)),
            ],
            parity: Parities {
                p: ShardRole::Output(&mut p0),
                q: ShardRole::Output(&mut p1),
                r: ShardRole::Absent,
            },
        })
        .unwrap_err(),
        ParityError::UnknownDataSlot { slot: ds(1) }
    );
    assert_eq!(
        pc.solve(SolveRequest {
            data: &mut [
                DataShard::new(ds(0), ShardRole::Input(&a)),
                DataShard::new(ds(0), ShardRole::Input(&a)),
                DataShard::new(ds(4), ShardRole::Input(&a)),
            ],
            parity: Parities {
                p: ShardRole::Output(&mut p0),
                q: ShardRole::Output(&mut p1),
                r: ShardRole::Absent,
            },
        })
        .unwrap_err(),
        ParityError::DuplicateDataSlot { slot: ds(0) }
    );
    assert_eq!(
        pc.solve(SolveRequest {
            data: &mut [
                DataShard::new(ds(0), ShardRole::Input(&a)),
                DataShard::new(ds(2), ShardRole::Input(&a)),
                DataShard::new(ds(4), ShardRole::Input(&a)),
            ],
            parity: Parities {
                p: ShardRole::Output(&mut p0),
                q: ShardRole::Absent,
                r: ShardRole::Output(&mut p1),
            },
        })
        .unwrap_err(),
        ParityError::UnknownParityKind {
            kind: ParityKind::R
        }
    );
    assert_eq!(
        pc.solve(SolveRequest {
            data: &mut [
                DataShard::new(ds(0), ShardRole::Input(&a)),
                DataShard::new(ds(2), ShardRole::Output(&mut p0)),
                DataShard::new(ds(4), ShardRole::Output(&mut p1)),
            ],
            parity: Parities {
                p: ShardRole::Input(&a),
                q: ShardRole::Absent,
                r: ShardRole::Absent,
            },
        })
        .unwrap_err(),
        ParityError::InsufficientParity {
            needed: 2,
            present: 1
        }
    );
    assert_eq!(
        pc.solve(SolveRequest {
            data: &mut [
                DataShard::new(ds(0), ShardRole::Output(&mut p0)),
                DataShard::new(ds(2), ShardRole::Output(&mut p1)),
                DataShard::new(ds(4), ShardRole::Absent),
            ],
            parity: Parities {
                p: ShardRole::Input(&a),
                q: ShardRole::Input(&a),
                r: ShardRole::Absent,
            },
        })
        .unwrap_err(),
        ParityError::InsufficientParity {
            needed: 3,
            present: 2
        }
    );

    // ---- verify errors ----
    let good_data = [
        DataShard::new(ds(0), Some(a.as_slice())),
        DataShard::new(ds(2), Some(a.as_slice())),
        DataShard::new(ds(4), Some(a.as_slice())),
    ];
    let good_par = Parities {
        p: Some(a.as_slice()),
        q: Some(a.as_slice()),
        r: None,
    };
    assert_eq!(
        pc.verify(VerifyRequest {
            data: &[
                DataShard::new(ds(0), Some(a.as_slice())),
                DataShard::new(ds(1), Some(a.as_slice())),
                DataShard::new(ds(4), Some(a.as_slice())),
            ],
            parity: good_par,
        })
        .unwrap_err(),
        ParityError::UnknownDataSlot { slot: ds(1) }
    );
    assert_eq!(
        pc.verify(VerifyRequest {
            data: &good_data,
            parity: Parities {
                p: Some(a.as_slice()),
                q: None,
                r: Some(a.as_slice()),
            },
        })
        .unwrap_err(),
        ParityError::UnknownParityKind {
            kind: ParityKind::R
        }
    );
    assert_eq!(
        pc.verify(VerifyRequest {
            data: &[
                DataShard::new(ds(0), Some(a.as_slice())),
                DataShard::new(ds(0), Some(a.as_slice())),
                DataShard::new(ds(4), Some(a.as_slice())),
            ],
            parity: good_par,
        })
        .unwrap_err(),
        ParityError::DuplicateDataSlot { slot: ds(0) }
    );
    assert_eq!(
        pc.verify(VerifyRequest {
            data: &[
                DataShard::new(ds(0), Some(a.as_slice())),
                DataShard::new(ds(2), Some(a.as_slice())),
            ],
            parity: good_par,
        })
        .unwrap_err(),
        ParityError::IncompleteDataSet
    );
    assert_eq!(
        pc.verify(VerifyRequest {
            data: &good_data,
            parity: Parities::default(),
        })
        .unwrap_err(),
        ParityError::InsufficientParity {
            needed: 1,
            present: 0
        }
    );
    assert_eq!(
        pc.verify(VerifyRequest {
            data: &[
                DataShard::new(ds(0), Some(&[])),
                DataShard::new(ds(2), Some(&[])),
                DataShard::new(ds(4), Some(&[])),
            ],
            parity: Parities {
                p: Some(&[]),
                q: Some(&[]),
                r: None,
            },
        })
        .unwrap_err(),
        ParityError::EmptyShard
    );
    assert_eq!(
        pc.verify(VerifyRequest {
            data: &good_data,
            parity: Parities {
                p: Some(a.as_slice()),
                q: Some(b.as_slice()),
                r: None,
            },
        })
        .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 512,
            got: 510
        }
    );

    // ---- update errors ----
    assert_eq!(
        pc.update(UpdateRequest {
            slot: ds(1),
            old: &a,
            new: &a,
            parity: Parities {
                p: Some(&mut p0),
                q: Some(&mut p1),
                r: None,
            },
        })
        .unwrap_err(),
        ParityError::UnknownDataSlot { slot: ds(1) }
    );
    assert_eq!(
        pc.update(UpdateRequest {
            slot: ds(0),
            old: &a,
            new: &a,
            parity: Parities {
                p: Some(&mut p0),
                q: None,
                r: Some(&mut p1),
            },
        })
        .unwrap_err(),
        ParityError::UnknownParityKind {
            kind: ParityKind::R
        }
    );
    assert_eq!(
        pc.update(UpdateRequest {
            slot: ds(0),
            old: &[],
            new: &[],
            parity: Parities {
                p: Some(&mut []),
                q: None,
                r: None,
            },
        })
        .unwrap_err(),
        ParityError::EmptyShard
    );
    assert_eq!(
        pc.update(UpdateRequest {
            slot: ds(0),
            old: &b,
            new: &a,
            parity: Parities {
                p: Some(&mut p0),
                q: None,
                r: None,
            },
        })
        .unwrap_err(),
        ParityError::MismatchedShardLen {
            expected: 510,
            got: 512
        }
    );
    assert_eq!(
        pc.update(UpdateRequest {
            slot: ds(0),
            old: &a,
            new: &a,
            parity: Parities {
                p: Some(&mut p0),
                q: Some(&mut p1_short),
                r: None,
            },
        })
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
/// solve into dirty buffers, compare byte-identical.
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
                let pc = if sparse {
                    ParityCode::with_slots(&dslots, &pkinds).unwrap()
                } else {
                    ParityCode::new(num_data, num_parity).unwrap()
                };
                let data = gen_data(num_data, len, data_seed);
                let parity = encode_all_dirty(&pc, &dslots, &pkinds, &data, len, 0x5A);

                let mut positions: Vec<usize> = (0..total).collect();
                let mut rng = StdRng::seed_from_u64(erase_seed);
                positions.shuffle(&mut rng);
                let erased: std::collections::HashSet<usize> =
                    positions.into_iter().take(erase_count).collect();

                let mut data_out: Vec<(usize, Vec<u8>)> = (0..num_data)
                    .filter(|i| erased.contains(i))
                    .map(|i| (i, vec![0xAAu8; len]))
                    .collect();
                let mut par_out: Vec<(usize, Vec<u8>)> = (0..num_parity)
                    .filter(|j| erased.contains(&(num_data + j)))
                    .map(|j| (j, vec![0xAAu8; len]))
                    .collect();

                let res = {
                    let data_out_idxs: Vec<usize> = data_out.iter().map(|(i, _)| *i).collect();
                    let mut out_d_opts: Vec<Option<&mut [u8]>> = data_out
                        .iter_mut()
                        .map(|(_, b)| Some(b.as_mut_slice()))
                        .collect();
                    let mut data_roles: Vec<DataShard<ShardRole<'_>>> = (0..num_data)
                        .map(|i| {
                            if let Some(pos) = data_out_idxs.iter().position(|&idx| idx == i) {
                                DataShard::new(
                                    dslots[i],
                                    ShardRole::Output(out_d_opts[pos].take().unwrap()),
                                )
                            } else {
                                DataShard::new(dslots[i], ShardRole::Input(data[i].as_slice()))
                            }
                        })
                        .collect();
                    data_roles.shuffle(&mut rng);

                    let mut parity_roles: Parities<ShardRole<'_>> = pkinds
                        .iter()
                        .zip(parity.iter())
                        .map(|(&kind, b)| (kind, ShardRole::Input(b.as_slice())))
                        .collect();
                    for (j, b) in &mut par_out {
                        parity_roles[pkinds[*j]] = ShardRole::Output(b.as_mut_slice());
                    }

                    pc.solve(SolveRequest {
                        data: &mut data_roles,
                        parity: parity_roles,
                    })
                };

                if erase_count == 0 {
                    assert_eq!(res, Err(ParityError::NoOutputShards));
                } else {
                    res.unwrap();
                    for (i, buf) in &data_out {
                        assert_eq!(buf, &data[*i]);
                    }
                    for (j, buf) in &par_out {
                        assert_eq!(buf, &parity[*j]);
                    }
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

/// `update` on `old_parity` equals a full re-encode of the new data (and never mutates `old`).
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

                let mut batch = old_parity.clone();
                update_all_parities(&pc, slot, &data[i], &new_shard, &pkinds, &mut batch).unwrap();

                let mut new_data = data.clone();
                new_data[i] = new_shard.clone();
                let full = encode_all_dirty(&pc, &dslots, &pkinds, &new_data, len, 0xCC);

                assert_eq!(batch, full);
                for (j, &kind) in pkinds.iter().enumerate() {
                    let mut single = old_parity[j].clone();
                    update_single_parity(&pc, slot, kind, &data[i], &new_shard, &mut single)
                        .unwrap();
                    assert_eq!(single, full[j]);
                }
            },
        );
}

/// Two sequential single-shard updates equal a full re-encode of the final state.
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
                let mut parity1 = parity0.clone();
                update_all_parities(&pc, slot_a, &data0[a], &sa, &pkinds, &mut parity1).unwrap();
                let mut data1 = data0.clone();
                data1[a] = sa;

                // update b
                let sb = xor_vec(&data1[b], &gen_data(1, len, n2).remove(0));
                let mut parity2 = parity1.clone();
                update_all_parities(&pc, slot_b, &data1[b], &sb, &pkinds, &mut parity2).unwrap();
                let mut data2 = data1.clone();
                data2[b] = sb;

                let full = encode_all_dirty(&pc, &dslots, &pkinds, &data2, len, 0xAA);
                assert_eq!(parity2, full);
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
            let pc = ParityCode::new(num_data, num_parity).unwrap();
            let data = gen_data(num_data, len, data_seed);
            let parity = encode_all_dirty(&pc, &dslots, &pkinds, &data, len, 0xAA);

            let mut positions: Vec<usize> = (0..total).collect();
            let mut rng = StdRng::seed_from_u64(erase_seed);
            positions.shuffle(&mut rng);
            let erased: std::collections::HashSet<usize> =
                positions.into_iter().take(erase_count).collect();

            let missing_data = (0..num_data).filter(|i| erased.contains(i)).count();
            let present_parity = (0..num_parity)
                .filter(|j| !erased.contains(&(num_data + j)))
                .count();
            assert!(present_parity < missing_data);

            let mut data_out: Vec<(usize, Vec<u8>)> = (0..num_data)
                .filter(|i| erased.contains(i))
                .map(|i| (i, vec![0xAAu8; len]))
                .collect();
            let mut par_out: Vec<(usize, Vec<u8>)> = (0..num_parity)
                .filter(|j| erased.contains(&(num_data + j)))
                .map(|j| (j, vec![0xAAu8; len]))
                .collect();

            let err = {
                let data_out_idxs: Vec<usize> = data_out.iter().map(|(i, _)| *i).collect();
                let mut out_d_opts: Vec<Option<&mut [u8]>> = data_out
                    .iter_mut()
                    .map(|(_, b)| Some(b.as_mut_slice()))
                    .collect();
                let mut data_roles: Vec<DataShard<ShardRole<'_>>> = (0..num_data)
                    .map(|i| {
                        if let Some(pos) = data_out_idxs.iter().position(|&idx| idx == i) {
                            DataShard::new(
                                dslots[i],
                                ShardRole::Output(out_d_opts[pos].take().unwrap()),
                            )
                        } else {
                            DataShard::new(dslots[i], ShardRole::Input(data[i].as_slice()))
                        }
                    })
                    .collect();
                let mut parity_roles: Parities<ShardRole<'_>> = pkinds
                    .iter()
                    .zip(parity.iter())
                    .map(|(&kind, b)| (kind, ShardRole::Input(b.as_slice())))
                    .collect();
                for (j, b) in &mut par_out {
                    parity_roles[pkinds[*j]] = ShardRole::Output(b.as_mut_slice());
                }
                pc.solve(SolveRequest {
                    data: &mut data_roles,
                    parity: parity_roles,
                })
                .unwrap_err()
            };

            assert_eq!(
                err,
                ParityError::InsufficientParity {
                    needed: missing_data,
                    present: present_parity,
                }
            );
            assert!(
                data_out
                    .iter()
                    .chain(par_out.iter())
                    .all(|(_, buf)| buf.iter().all(|&b| b == 0xAA)),
                "InsufficientParity must leave output buffers untouched"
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

    let start = Instant::now();
    for _ in 0..iters {
        let mut data_roles: Vec<DataShard<ShardRole<'_>>> = dslots
            .iter()
            .zip(data.iter())
            .map(|(&s, v)| DataShard::new(s, ShardRole::Input(v.as_slice())))
            .collect();
        pc.solve(SolveRequest {
            data: &mut data_roles,
            parity: parity_roles_out(pkinds, &mut parity),
        })
        .unwrap();
    }
    let elapsed = start.elapsed();

    let total_bytes = (num_data * len * iters) as f64;
    let gibs = total_bytes / (1024.0 * 1024.0 * 1024.0) / elapsed.as_secs_f64();
    println!(
        "solve (encode) N={num_data} P={num_parity} len={len}: {gibs:.2} GiB/s over {} MiB ({iters} iters, {:.4}s)",
        (num_data * len * iters) / (1024 * 1024),
        elapsed.as_secs_f64()
    );
}
