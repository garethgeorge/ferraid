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

use ferraid_common::array::ArrayCore;
use ferraid_common::blockdev::{AlignedBuf, BlockDev};
use ferraid_common::dev_adapters::WindowedDev;
use ferraid_common::intent::{IntentLog, IntentParams};
use ferraid_common::layout::ArrayLayout;
use ferraid_common::meta_region::{MetaGeometry, MetaParams};
use ferraid_common::parity::ParityCode;
use ferraid_sim::{RunOutcome, SimDev, SimExecutor, substream};
use rand::Rng;

const GRANULE: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const TASKS: usize = 4;
const OPS_PER_TASK: usize = 60;
const LANE: u64 = GRANULE / TASKS as u64; // 4 KiB write lane per task

/// All members are windowed views over `SimDev`s (mirroring production):
/// each parity disk's tail metadata window carries its own intent log.
type Wdev = WindowedDev<SimDev>;

fn granules(len: u64) -> u64 {
    len.div_ceil(GRANULE)
}

fn pcover(data_lens: &[u64]) -> u64 {
    granules(data_lens.iter().copied().max().unwrap()) * GRANULE
}

/// Sim-scale tail-metadata params (production uses `MetaParams::default()`).
fn small_meta() -> MetaParams {
    MetaParams {
        config_slot_bytes: 4096,
        headroom: 0,
        align: 4096,
    }
}

/// Smallest parity SimDev length whose tail geometry leaves >= `pcover`
/// usable parity bytes (converges immediately at sim scale).
fn parity_dev_len(pcover: u64) -> u64 {
    let mut len = pcover + 8 * 4096;
    loop {
        if let Ok(g) = MetaGeometry::parity(len, REGION, small_meta())
            && g.usable() >= pcover
        {
            return len;
        }
        len += 4096;
    }
}

struct Rig {
    core: Rc<ArrayCore<Wdev>>,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
}

async fn build_rig(master: u64, data_lens: &[u64], n_parity: u32) -> Rig {
    let n_data = data_lens.len() as u32;
    let layout = ArrayLayout::new(GRANULE, REGION, n_data, n_parity).unwrap();

    let data: Vec<SimDev> = data_lens
        .iter()
        .enumerate()
        .map(|(i, &l)| SimDev::new(l, substream(master, &format!("data{i}"))))
        .collect();
    let pc = pcover(data_lens);
    let parity: Vec<SimDev> = (0..n_parity)
        .map(|j| SimDev::new(parity_dev_len(pc), substream(master, &format!("parity{j}"))))
        .collect();

    let region_count = pc.div_ceil(REGION);
    let mut intents: Vec<IntentLog<Wdev>> = Vec::with_capacity(parity.len());
    for dev in &parity {
        let geom = MetaGeometry::parity(dev.len_bytes(), REGION, small_meta()).unwrap();
        let window = geom.intent_window(dev.clone()).unwrap();
        let log = IntentLog::create(window, IntentParams::new([7u8; 16], REGION, region_count))
            .await
            .unwrap();
        intents.push(log);
    }

    let data_members: Vec<Wdev> = data
        .iter()
        .map(|d| WindowedDev::new(d.clone(), 0, d.len_bytes()).unwrap())
        .collect();
    let parity_members: Vec<Wdev> = parity
        .iter()
        .map(|p| {
            let geom = MetaGeometry::parity(p.len_bytes(), REGION, small_meta()).unwrap();
            geom.parity_data(p.clone()).unwrap()
        })
        .collect();

    let core = ArrayCore::new(layout, data_members, parity_members, intents).unwrap();

    Rig { core, data, parity }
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
    let rig_cell: Rc<RefCell<Option<Rig>>> = Rc::new(RefCell::new(None));
    {
        let rc = rig_cell.clone();
        let dl = data_lens.clone();
        exe.spawn(async move {
            *rc.borrow_mut() = Some(build_rig(master, &dl, n_parity).await);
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
    let dsnaps: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();
    let psnaps: Vec<Vec<u8>> = rig.parity.iter().map(|p| p.durable_snapshot()).collect();
    let pcover = pcover(&data_lens) as usize;
    let mut code = ParityCode::new(data_lens.len(), n_parity as usize).unwrap();
    let gsize = GRANULE as usize;
    for gpos in 0..pcover / gsize {
        let gs = gpos * gsize;
        let shards: Vec<Vec<u8>> = dsnaps
            .iter()
            .map(|s| {
                let mut v = vec![0u8; gsize];
                if gs < s.len() {
                    let n = (s.len() - gs).min(gsize);
                    v[..n].copy_from_slice(&s[gs..gs + n]);
                }
                v
            })
            .collect();
        let refs: Vec<&[u8]> = shards.iter().map(|v| v.as_slice()).collect();
        let mut pout: Vec<Vec<u8>> = (0..n_parity).map(|_| vec![0u8; gsize]).collect();
        let mut prefs: Vec<&mut [u8]> = pout.iter_mut().map(|v| v.as_mut_slice()).collect();
        code.encode(&refs, &mut prefs).unwrap();
        for (j, expect) in pout.iter().enumerate() {
            assert_eq!(
                expect.as_slice(),
                &psnaps[j][gs..gs + gsize],
                "parity inconsistent at granule {gpos}, parity disk {j}"
            );
        }
    }

    // The parity snapshots include each disk's tail metadata window, so the
    // intent-log bytes are part of the fingerprint automatically.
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
    run_workload(0xA11CE, rs_geometry(), 2);
}

#[test]
fn random_workload_consistency_xor_2p1() {
    run_workload(0xB0B, vec![256 * 1024, 248 * 1024], 1);
}

#[test]
fn workload_is_deterministic() {
    let a = run_workload(0xD37E12, rs_geometry(), 2);
    let b = run_workload(0xD37E12, rs_geometry(), 2);
    assert_eq!(a, b, "same seed must produce identical durable state");
    let c = run_workload(0xD37E13, rs_geometry(), 2);
    assert_ne!(a, c, "different seed should diverge");
}
