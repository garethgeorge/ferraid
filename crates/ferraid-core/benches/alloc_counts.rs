//! Allocation accounting for the ferraid-core hot paths.
//!
//! A counting global allocator wraps the system allocator with atomic counters.
//! Each case runs in a plain counted loop (NOT under criterion, whose own
//! machinery allocates during timing) and we snapshot the counters around the
//! measured op only — per-iteration setup (e.g. `settle`, rebuild re-arm) runs
//! outside the snapshot window. Reported: allocations/op and bytes/op (the
//! authoritative alloc numbers), plus a rough ns/op for context (criterion is
//! authoritative for time).
//!
//! Run: `cargo bench -p ferraid-core --bench alloc_counts`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use ferraid_core::blockdev::MaybeFilled;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::parity::{
    DataShard, DataSlot, Parities, ShardRole, SolveRequest, UpdateRequest, VerifyRequest,
};

#[path = "support/mod.rs"]
mod support;
use support::*;

// ---- counting global allocator ---------------------------------------------

static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

struct Counting;

// Every allocating call (alloc / alloc_zeroed / realloc) bumps the counters,
// then forwards to the system allocator. dealloc is not counted.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn snap() -> (u64, u64) {
    (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    )
}

// ---- measurement -----------------------------------------------------------

struct Row {
    name: String,
    iters: u64,
    allocs_per_op: f64,
    bytes_per_op: f64,
    ns_per_op: f64,
}

/// Run `op` `iters` times, snapshotting the alloc counters around `op` only
/// (per-iteration `setup` is excluded). Returns per-op averages.
fn bench(
    name: impl Into<String>,
    iters: u64,
    mut setup: impl FnMut(),
    mut op: impl FnMut(),
) -> Row {
    // Warm once (fill pools / caches) so steady-state is measured.
    setup();
    op();

    let mut allocs = 0u64;
    let mut bytes = 0u64;
    let mut nanos = 0u128;
    for _ in 0..iters {
        setup();
        let (a0, b0) = snap();
        let t = Instant::now();
        op();
        let dt = t.elapsed();
        let (a1, b1) = snap();
        allocs += a1 - a0;
        bytes += b1 - b0;
        nanos += dt.as_nanos();
    }
    Row {
        name: name.into(),
        iters,
        allocs_per_op: allocs as f64 / iters as f64,
        bytes_per_op: bytes as f64 / iters as f64,
        ns_per_op: nanos as f64 / iters as f64,
    }
}

fn noop() {}

const K4: usize = 4 * 1024;
const K64: usize = 64 * 1024;
const K256: usize = 256 * 1024;
const GEOMS: &[(usize, usize, &str)] = &[(2, 1, "2d1p_p"), (4, 2, "4d2p_pq"), (4, 3, "4d3p_pqr")];

fn main() {
    let n = 1000u64;
    let mut rows: Vec<Row> = Vec::new();

    // ---- parity ----
    for &(nd, np, tag) in GEOMS {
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
        rows.push(bench(format!("parity/encode_64k/{tag}"), n, noop, || {
            code.solve(SolveRequest {
                data: &mut data_shards,
                parity: parity_roles_out(&mut parity),
            })
            .unwrap();
        }));

        let slot1 = DataSlot::new(1).unwrap();
        for &sz in &[K4, K64, K256] {
            let (code, _d, mut pdelta) = parity_fixture(nd, np, sz);
            let old = vec![0x33u8; sz];
            let new = vec![0x66u8; sz];
            rows.push(bench(
                format!("parity/update_{}k/{tag}", sz / 1024),
                n,
                noop,
                || {
                    code.update(UpdateRequest {
                        slot: slot1,
                        old: &old,
                        new: &new,
                        parity: parity_opts_mut(&mut pdelta),
                    })
                    .unwrap();
                },
            ));
        }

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
        rows.push(bench(
            format!("parity/reconstruct_64k/{tag}"),
            n,
            noop,
            || {
                code.solve(SolveRequest {
                    data: &mut rec_data,
                    parity: Parities {
                        p: ShardRole::Input(p_slice),
                        q: ShardRole::Absent,
                        r: ShardRole::Absent,
                    },
                })
                .unwrap();
            },
        ));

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
            rows.push(bench(
                format!("parity/verify_{}k/{tag}", sz / 1024),
                n,
                noop,
                || {
                    assert!(black_box(
                        code.verify(VerifyRequest {
                            data: &verify_data,
                            parity: verify_parity,
                        })
                        .unwrap()
                    ));
                },
            ));
        }
    }

    // ---- array write ----
    for &(nd, np, tag) in GEOMS {
        let array = build_array(nd, np, DISK_LEN);

        for &sz in &[K4, K64, K256] {
            let buf = buf_of(0xA5, sz);
            block_on(array.write(0, 0, &buf)).unwrap(); // pre-dirty region 0
            rows.push(bench(
                format!("array_write/write_{}k_steady/{tag}", sz / 1024),
                n,
                noop,
                || {
                    block_on(array.write(0, 0, &buf)).unwrap();
                },
            ));
        }

        for &sz in &[K4, K64] {
            let buf = buf_of(0x5A, sz);
            rows.push(bench(
                format!("array_write/write_{}k_first/{tag}", sz / 1024),
                n,
                || {
                    block_on(array.settle()).unwrap();
                },
                || {
                    block_on(array.write(0, 0, &buf)).unwrap();
                },
            ));
        }
    }

    // ---- array read ----
    for &(nd, np, tag) in GEOMS {
        let array = build_array(nd, np, DISK_LEN);
        for &sz in &[K4, K64] {
            let mut buf = MaybeFilled::new_unfilled(sz);
            rows.push(bench(
                format!("array_read/read_{}k_healthy/{tag}", sz / 1024),
                n,
                noop,
                || {
                    block_on(array.read(0, 0, &mut buf)).unwrap();
                },
            ));
        }

        let array = build_array(nd, np, DISK_LEN);
        array.fail_disk(DiskRef::Data(1));
        let mut buf = MaybeFilled::new_unfilled(K64);
        rows.push(bench(
            format!("array_read/read_64k_degraded/{tag}"),
            n,
            noop,
            || {
                block_on(array.read(1, 0, &mut buf)).unwrap();
            },
        ));
    }

    // ---- sweep steps ----
    for &(nd, np, tag) in GEOMS {
        let array = build_array(nd, np, DISK_LEN);
        rows.push(bench(
            format!("sweep_step/scrub_step_chunk/{tag}"),
            n,
            noop,
            || {
                block_on(array.scrub_step(SWEEP_CHUNK)).unwrap();
            },
        ));
    }
    for &(nd, np, tag) in GEOMS {
        let array = build_array(nd, np, DISK_LEN);
        rows.push(bench(
            format!("sweep_step/verify_step_chunk/{tag}"),
            n,
            noop,
            || {
                block_on(array.verify_step(SWEEP_CHUNK)).unwrap();
            },
        ));
    }
    for &(nd, np, tag) in GEOMS {
        let array = build_array(nd, np, REBUILD_DISK_LEN);
        rows.push(bench(
            format!("sweep_step/rebuild_step_chunk/{tag}"),
            n,
            || arm_rebuild(&array, DiskRef::Data(1), REBUILD_DISK_LEN),
            || {
                block_on(array.data_rebuild_step(SWEEP_CHUNK)).unwrap();
            },
        ));
    }

    print_table(&rows);
}

fn print_table(rows: &[Row]) {
    println!();
    println!("== ferraid-core hot-path allocation accounting ==");
    println!(
        "(counted over {} ops per case, outside criterion)",
        rows.first().map(|r| r.iters).unwrap_or(0)
    );
    println!();
    println!(
        "{:<42} {:>12} {:>12} {:>14}",
        "case", "allocs/op", "bytes/op", "ns/op (approx)"
    );
    println!("{}", "-".repeat(82));
    for r in rows {
        println!(
            "{:<42} {:>12.1} {:>12.0} {:>14.0}",
            r.name, r.allocs_per_op, r.bytes_per_op, r.ns_per_op
        );
    }
    println!();
}
