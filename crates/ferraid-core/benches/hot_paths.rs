//! Criterion timing for the ferraid-core hot paths: parity coding, the RMW
//! array write path, reads (healthy + degraded), and the background sweep steps.
//!
//! Allocation / bytes-per-op are measured separately in `alloc_counts.rs`
//! (criterion's own machinery allocates during timing, so alloc counts must be
//! taken outside it).

use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

use ferraid_core::blockdev::MaybeFilled;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::parity::{DataShard, DataSlot, ParityKind, Shard, ShardMut};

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
        let data_shards: Vec<DataShard<'_>> = data
            .iter()
            .enumerate()
            .map(|(i, v)| DataShard::new(DataSlot::new(i as u8).unwrap(), v.as_slice()))
            .collect();
        g.throughput(Throughput::Bytes((nd * K64) as u64));
        g.bench_function(BenchmarkId::new("encode_64k", tag), |b| {
            b.iter(|| {
                with_parity_mut(&mut parity, |par| {
                    code.encode(&data_shards, par).unwrap();
                });
            });
        });

        // encode_delta at several sizes: the RMW parity primitive. Scaling here
        // tracks WRITE size (the delta length).
        let slot0 = DataSlot::new(0).unwrap();
        for &sz in &[K4, K64, K256] {
            let (code, _d, mut pdelta) = parity_fixture(nd, np, sz);
            let delta = fill_bytes(sz);
            g.throughput(Throughput::Bytes(sz as u64));
            g.bench_function(
                BenchmarkId::new(format!("encode_delta_{}", human(sz)), tag),
                |b| {
                    b.iter(|| {
                        with_parity_mut(&mut pdelta, |par| {
                            code.encode_delta(slot0, &delta, par).unwrap();
                        });
                    });
                },
            );
        }

        // reconstruct_64k: single-data erasure recovery from surviving data + parity.
        let (mut code, data, mut parity) = parity_fixture(nd, np, K64);
        let data_shards: Vec<DataShard<'_>> = data
            .iter()
            .enumerate()
            .map(|(i, v)| DataShard::new(DataSlot::new(i as u8).unwrap(), v.as_slice()))
            .collect();
        with_parity_mut(&mut parity, |par| {
            code.encode(&data_shards, par).unwrap();
        });
        let mut present: Vec<Shard<'_>> = Vec::with_capacity(nd + np - 1);
        for (i, d) in data.iter().enumerate() {
            if i != 1 {
                present.push(Shard::data(DataSlot::new(i as u8).unwrap(), d.as_slice()));
            }
        }
        for (j, p) in parity.iter().enumerate() {
            present.push(Shard::parity(
                ParityKind::try_from(j as u8).unwrap(),
                p.as_slice(),
            ));
        }
        let mut missing_buf = vec![0u8; K64];
        let slot1 = DataSlot::new(1).unwrap();
        g.throughput(Throughput::Bytes(K64 as u64));
        g.bench_function(BenchmarkId::new("reconstruct_64k", tag), |b| {
            b.iter(|| {
                let mut missing = [ShardMut::data(slot1, missing_buf.as_mut_slice())];
                code.reconstruct(&present, &mut missing).unwrap();
            });
        });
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
