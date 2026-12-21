//! M4 integration: `ArrayCore` over `SimDev`s under the deterministic
//! executor. Seeded concurrent workloads — including cross-vdev writes to
//! the same granule index, which contend on parity — followed by a full
//! settle and two verifications on the durable images:
//!
//! 1. read-back through the core matches a shadow model
//! 2. parity bytes equal the RS/XOR codeword of the data at every granule
//!
//! Per-task write lanes within a granule keep same-vdev shadow updates
//! unambiguous while still hammering the stripe locks (same granule, any
//! vdev — and same granule, same vdev, different lanes).

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::blockdev::AlignedBuf;
use ferraid_sim::testkit::{self, RigParams, SimRig};
use ferraid_sim::{RunOutcome, SimExecutor, sim_test_seed, substream};
use rand::Rng;

const GRANULE: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const TASKS: usize = 4;
const OPS_PER_TASK: usize = 60;
const LANE: u64 = GRANULE / TASKS as u64; // 4 KiB write lane per task
const UUID: [u8; 16] = [7u8; 16];

fn params() -> RigParams {
    RigParams::new(GRANULE, REGION, UUID)
}

fn granules(len: u64) -> u64 {
    testkit::granules(len, GRANULE)
}

fn op_payload(master: u64, task: usize, op: usize, len: usize) -> Vec<u8> {
    let mut rng = substream(master, &format!("payload-{task}-{op}"));
    (0..len).map(|_| rng.random()).collect()
}

/// Run the full workload + settle + verification; returns the concatenated
/// durable snapshots (data, parity, ssd) as a determinism fingerprint.
fn run_workload(master: u64, data_lens: Vec<u64>, n_parity: u32) -> Vec<u8> {
    let mut exe = SimExecutor::from_seed(master);

    // Build the rig inside the executor (store creation is async).
    let rig_cell: Rc<RefCell<Option<SimRig>>> = Rc::new(RefCell::new(None));
    {
        let rc = rig_cell.clone();
        let dl = data_lens.clone();
        exe.spawn(async move {
            *rc.borrow_mut() = Some(
                SimRig::build(master, &dl, n_parity, params())
                    .await
                    .expect("rig built"),
            );
        });
    }
    exe.run_until_stalled();
    let rig = rig_cell.borrow_mut().take().expect("rig built");

    // Shadow model: authoritative per-vdev contents. Lanes make concurrent
    // same-vdev updates disjoint, so post-await updates are unambiguous.
    let shadows: Rc<Vec<RefCell<Vec<u8>>>> = Rc::new(
        data_lens
            .iter()
            .map(|&l| RefCell::new(vec![0u8; l as usize]))
            .collect(),
    );

    let done = Rc::new(RefCell::new(0usize));
    for t in 0..TASKS {
        let core = rig.core.clone();
        let shadows = shadows.clone();
        let done = done.clone();
        let dl = data_lens.clone();
        exe.spawn(async move {
            let mut rng = substream(master, &format!("task{t}"));
            for op in 0..OPS_PER_TASK {
                let v = rng.random_range(0..dl.len());
                let vlen = dl[v];
                let g = rng.random_range(0..granules(vlen));
                let lane_start = g * GRANULE + t as u64 * LANE;
                if lane_start >= vlen {
                    continue; // task's lane falls past a short tail granule
                }
                let max_len = LANE.min(vlen - lane_start);
                let len = (rng.random_range(1..=max_len / 512) * 512) as usize;

                let payload = op_payload(master, t, op, len);
                let mut buf = AlignedBuf::new(len);
                buf.as_mut_slice().copy_from_slice(&payload);
                core.write(v, lane_start, &buf).await.expect("write");
                shadows[v].borrow_mut()[lane_start as usize..lane_start as usize + len]
                    .copy_from_slice(&payload);

                if rng.random_range(0..8u32) == 0 {
                    core.flush(v).await.expect("flush");
                }
            }
            *done.borrow_mut() += 1;
        });
    }
    {
        let done = done.clone();
        let out = exe.run_until(move || *done.borrow() == TASKS, 10_000_000);
        assert!(
            matches!(out, RunOutcome::PredicateMet),
            "workload did not finish: {out:?}"
        );
    }

    // Settle: flush everything, clear the intent log.
    let settled = Rc::new(RefCell::new(false));
    {
        let core = rig.core.clone();
        let s = settled.clone();
        exe.spawn(async move {
            core.settle().await.expect("settle");
            *s.borrow_mut() = true;
        });
        let s = settled.clone();
        let out = exe.run_until(move || *s.borrow(), 1_000_000);
        assert!(matches!(out, RunOutcome::PredicateMet), "settle: {out:?}");
        assert!(
            rig.core.dirty_region_union().is_empty(),
            "settle must clear every dirty region on every parity log"
        );
    }

    // (1) Read-back through the core vs the shadow model.
    let readback_ok = Rc::new(RefCell::new(false));
    {
        let core = rig.core.clone();
        let shadows = shadows.clone();
        let dl = data_lens.clone();
        let ok = readback_ok.clone();
        exe.spawn(async move {
            for (v, &vlen) in dl.iter().enumerate() {
                let mut off = 0u64;
                while off < vlen {
                    let chunk = GRANULE.min(vlen - off) as usize;
                    let mut buf = AlignedBuf::new(chunk);
                    core.read(v, off, &mut buf).await.expect("verified read");
                    let shadow = shadows[v].borrow();
                    assert_eq!(
                        buf.as_slice(),
                        &shadow[off as usize..off as usize + chunk],
                        "read-back mismatch vdev {v} at {off}"
                    );
                    off += chunk as u64;
                }
            }
            *ok.borrow_mut() = true;
        });
        let ok = readback_ok.clone();
        let out = exe.run_until(move || *ok.borrow(), 10_000_000);
        assert!(
            matches!(out, RunOutcome::PredicateMet),
            "read-back: {out:?}"
        );
    }

    // (2) Parity codeword consistency on the durable images, over
    // [0, pcover) only (above the usable prefix is the tail metadata
    // window, not parity).
    testkit::check_parity(&rig.data, &rig.parity, &data_lens, n_parity, GRANULE, None)
        .expect("parity codeword consistency");

    // The parity snapshots include each disk's tail metadata window, so the
    // intent-log bytes are part of the fingerprint automatically.
    let dsnaps: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();
    let psnaps: Vec<Vec<u8>> = rig.parity.iter().map(|p| p.durable_snapshot()).collect();
    let mut fingerprint = Vec::new();
    for s in dsnaps.iter().chain(psnaps.iter()) {
        fingerprint.extend_from_slice(s);
    }
    fingerprint
}

/// 512-aligned disk lengths; the third disk ends 8 KiB into its last
/// granule, exercising the zero-extension convention.
fn rs_geometry() -> Vec<u64> {
    vec![512 * 1024, 512 * 1024, 512 * 1024 - 8 * 1024]
}

#[test]
fn random_workload_consistency_rs_3p2() {
    let seed = sim_test_seed("random_workload_consistency_rs_3p2");
    run_workload(seed.get(), rs_geometry(), 2);
}

#[test]
fn random_workload_consistency_xor_2p1() {
    let seed = sim_test_seed("random_workload_consistency_xor_2p1");
    run_workload(seed.get(), vec![256 * 1024, 248 * 1024], 1);
}

#[test]
fn workload_is_deterministic() {
    let seed = sim_test_seed("workload_is_deterministic");
    let a = run_workload(seed.get(), rs_geometry(), 2);
    let b = run_workload(seed.get(), rs_geometry(), 2);
    assert_eq!(a, b, "same seed must produce identical durable state");
    let c = run_workload(seed.derived(1), rs_geometry(), 2);
    assert_ne!(a, c, "different seed should diverge");
}
