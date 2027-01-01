//! Criterion timing for the ferraid-core hot paths: parity coding, the RMW
//! array write path, reads (healthy + degraded), and the background sweep steps.
//!
//! Allocation / bytes-per-op are measured separately in `alloc_counts.rs`
//! (criterion's own machinery allocates during timing, so alloc counts must be
//! taken outside it).

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

use ferraid_core::blockdev::MaybeFilled;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::parity::{
    DataShard, DataSlot, Parities, ShardRole, SolveRequest, UpdateRequest, VerifyRequest,
};

#[path = "support/mod.rs"]
mod support;
use support::*;

const K4: usize = 4 * 1024;
const K64: usize = 64 * 1024;
const K256: usize = 256 * 1024;

/// Production-like geometries: single-parity (P), double-parity (P+Q), and triple-parity (P+Q+R).
const GEOMS: &[(usize, usize, &str)] = &[(2, 1, "2d1p_p"), (4, 2, "4d2p_pq"), (4, 3, "4d3p_pqr")];

// ---- parity ----------------------------------------------------------------

fn bench_parity(c: &mut Criterion) {
    let mut g = c.benchmark_group("parity");
    for &(nd, np, tag) in GEOMS {
        // encode: full parity from N data shards, 64K shard.
        let (code, data, mut parity) = parity_fixture(nd, np, K64);
        let mut data_shards: Vec<DataShard<ShardRole<'_>>> = data
            .iter()
            .enumerate()
            .map(|(i, v)| {
                DataShard::new(
                    DataSlot::new(i as u8).unwrap(),
                    ShardRole::Input(v.as_slice()),
                )
            })
            .collect();
        g.throughput(Throughput::Bytes((nd * K64) as u64));
        g.bench_function(BenchmarkId::new("encode_64k", tag), |b| {
            b.iter(|| {
                code.solve(SolveRequest {
                    data: &mut data_shards,
                    parity: parity_roles_out(&mut parity),
                })
                .unwrap();
            });
        });

        // update at several sizes: the RMW parity primitive. Scaling here
        // tracks WRITE size (the old/new length).
        let slot1 = DataSlot::new(1).unwrap();
        for &sz in &[K4, K64, K256] {
            let (code, _d, mut pdelta) = parity_fixture(nd, np, sz);
            let old = fill_bytes(sz);
            let new = fill_bytes(sz)
                .into_iter()
                .map(|b| b ^ 0x55)
                .collect::<Vec<_>>();
            g.throughput(Throughput::Bytes(sz as u64));
            g.bench_function(
                BenchmarkId::new(format!("update_{}", human(sz)), tag),
                |b| {
                    b.iter(|| {
                        code.update(UpdateRequest {
                            slot: slot1,
                            old: &old,
                            new: &new,
                            parity: parity_opts_mut(&mut pdelta),
                        })
                        .unwrap();
                    });
                },
            );
        }

        // reconstruct_64k: single-data erasure recovery from surviving data + parity.
        let (code, data, mut parity) = parity_fixture(nd, np, K64);
        {
            let mut enc_data: Vec<DataShard<ShardRole<'_>>> = data
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    DataShard::new(
                        DataSlot::new(i as u8).unwrap(),
                        ShardRole::Input(v.as_slice()),
                    )
                })
                .collect();
            code.solve(SolveRequest {
                data: &mut enc_data,
                parity: parity_roles_out(&mut parity),
            })
            .unwrap();
        }
        let mut missing_buf = vec![0u8; K64];
        let mut rec_data: Vec<DataShard<ShardRole<'_>>> = data
            .iter()
            .enumerate()
            .map(|(i, v)| {
                DataShard::new(
                    DataSlot::new(i as u8).unwrap(),
                    ShardRole::Input(v.as_slice()),
                )
            })
            .collect();
        rec_data[1].role = ShardRole::Output(missing_buf.as_mut_slice());
        let p_slice = parity[0].as_slice();
        g.throughput(Throughput::Bytes(K64 as u64));
        g.bench_function(BenchmarkId::new("reconstruct_64k", tag), |b| {
            b.iter(|| {
                code.solve(SolveRequest {
                    data: &mut rec_data,
                    parity: Parities {
                        p: ShardRole::Input(p_slice),
                        q: ShardRole::Absent,
                        r: ShardRole::Absent,
                    },
                })
                .unwrap();
            });
        });

        // verify at 4K and 64K: verify all parity shards match data.
        for &sz in &[K4, K64] {
            let (code, data, mut parity) = parity_fixture(nd, np, sz);
            let mut enc_data: Vec<DataShard<ShardRole<'_>>> = data
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    DataShard::new(
                        DataSlot::new(i as u8).unwrap(),
                        ShardRole::Input(v.as_slice()),
                    )
                })
                .collect();
            code.solve(SolveRequest {
                data: &mut enc_data,
                parity: parity_roles_out(&mut parity),
            })
            .unwrap();
            let verify_data: Vec<DataShard<Option<&[u8]>>> = data
                .iter()
                .enumerate()
                .map(|(i, v)| DataShard::new(DataSlot::new(i as u8).unwrap(), Some(v.as_slice())))
                .collect();
            let verify_parity = parity_opts(&parity);
            g.throughput(Throughput::Bytes((nd * sz) as u64));
            g.bench_function(
                BenchmarkId::new(format!("verify_{}", human(sz)), tag),
                |b| {
                    b.iter(|| {
                        assert!(black_box(
                            code.verify(VerifyRequest {
                                data: &verify_data,
                                parity: verify_parity,
                            })
                            .unwrap()
                        ));
                    });
                },
            );
        }
    }
    g.finish();
}

fn fill_bytes(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 31 + 7) as u8).collect()
}

fn human(sz: usize) -> String {
    format!("{}k", sz / 1024)
}

// ---- array write -----------------------------------------------------------

fn bench_array_write(c: &mut Criterion) {
    let mut g = c.benchmark_group("array_write");
    g.warm_up_time(Duration::from_millis(500));
    for &(nd, np, tag) in GEOMS {
        let array = build_array(nd, np, DISK_LEN);

        // Steady state: region already dirty => intent mark elides (zero IO).
        for &sz in &[K4, K64, K256] {
            let buf = buf_of(0xA5, sz);
            // Pre-dirty region 0 so every measured write takes the fast path.
            block_on(array.write(0, 0, &buf)).unwrap();
            g.throughput(Throughput::Bytes(sz as u64));
            g.bench_function(
                BenchmarkId::new(format!("write_{}_steady", human(sz)), tag),
                |b| {
                    b.iter(|| {
                        block_on(array.write(0, 0, &buf)).unwrap();
                    });
                },
            );
        }

        // First write to a region: intent-mark slow path. `settle` (untimed)
        // flushes + clears every dirty region, so the timed write must re-mark.
        for &sz in &[K4, K64] {
            let buf = buf_of(0x5A, sz);
            g.throughput(Throughput::Bytes(sz as u64));
            g.bench_function(
                BenchmarkId::new(format!("write_{}_first", human(sz)), tag),
                |b| {
                    b.iter_batched(
                        || {
                            block_on(array.settle()).unwrap();
                        },
                        |()| {
                            block_on(array.write(0, 0, &buf)).unwrap();
                        },
                        criterion::BatchSize::PerIteration,
                    );
                },
            );
        }
    }
    g.finish();
}

// ---- array read ------------------------------------------------------------

fn bench_array_read(c: &mut Criterion) {
    let mut g = c.benchmark_group("array_read");
    for &(nd, np, tag) in GEOMS {
        // Healthy passthrough reads.
        let array = build_array(nd, np, DISK_LEN);
        for &sz in &[K4, K64] {
            let mut buf = MaybeFilled::new_unfilled(sz);
            g.throughput(Throughput::Bytes(sz as u64));
            g.bench_function(
                BenchmarkId::new(format!("read_{}_healthy", human(sz)), tag),
                |b| {
                    b.iter(|| {
                        block_on(array.read(0, 0, &mut buf)).unwrap();
                    });
                },
            );
        }

        // Degraded read: fail data disk 1, read vdev 1 through reconstruction.
        let array = build_array(nd, np, DISK_LEN);
        array.fail_disk(DiskRef::Data(1));
        let mut buf = MaybeFilled::new_unfilled(K64);
        g.throughput(Throughput::Bytes(K64 as u64));
        g.bench_function(BenchmarkId::new("read_64k_degraded", tag), |b| {
            b.iter(|| {
                block_on(array.read(1, 0, &mut buf)).unwrap();
            });
        });
    }
    g.finish();
}

// ---- sweep steps -----------------------------------------------------------

fn bench_sweep_step(c: &mut Criterion) {
    let mut g = c.benchmark_group("sweep_step");
    for &(nd, np, tag) in GEOMS {
        // scrub_step over an all-consistent array: one 256 KiB sweep chunk/iteration
        // (verify recomputes parity and compares). Self-advancing cursor cycles
        // through the sweep across criterion iterations.
        let array = build_array(nd, np, DISK_LEN);
        g.throughput(Throughput::Bytes(SWEEP_CHUNK));
        g.bench_function(BenchmarkId::new("scrub_step_chunk", tag), |b| {
            b.iter(|| {
                block_on(array.scrub_step(SWEEP_CHUNK)).unwrap();
            });
        });
    }

    // rebuild_step: reconstruct + write one 256 KiB chunk. Re-arm a fresh spare
    // every iteration (untimed setup) so the target is always mid-rebuild.
    for &(nd, np, tag) in GEOMS {
        let array = build_array(nd, np, REBUILD_DISK_LEN);
        g.throughput(Throughput::Bytes(SWEEP_CHUNK));
        g.bench_function(BenchmarkId::new("rebuild_step_chunk", tag), |b| {
            b.iter_batched(
                || arm_rebuild(&array, DiskRef::Data(1), REBUILD_DISK_LEN),
                |()| {
                    block_on(array.data_rebuild_step(SWEEP_CHUNK)).unwrap();
                },
                criterion::BatchSize::PerIteration,
            );
        });
    }
    g.finish();
}

criterion_group!(
    benches,
    bench_parity,
    bench_array_write,
    bench_array_read,
    bench_sweep_step
);
criterion_main!(benches);
