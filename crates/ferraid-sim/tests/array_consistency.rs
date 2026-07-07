//! M4 integration: `ArrayCore` over `SimDev`s under the deterministic
//! executor. Seeded concurrent workloads — including cross-vdev writes to
//! the same granule index, which contend on parity — followed by a full
//! settle and three verifications on the durable images:
//!
//! 1. read-back through the core (verified reads) matches a shadow model
//! 2. parity bytes equal the RS/XOR codeword of the data at every granule
//! 3. every stored blocksum matches the content it covers (UNKNOWN only for
//!    never-written granules, whose content must still be all zeros)
//!
//! Per-task write lanes within a granule keep same-vdev shadow updates
//! unambiguous while still hammering the stripe locks (same granule, any
//! vdev — and same granule, same vdev, different lanes).

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_common::array::{ArrayCore, VerifyMode};
use ferraid_common::blockdev::AlignedBuf;
use ferraid_common::blocksum::{
    BlocksumParams, BlocksumStore, DiskRef, HASH_UNKNOWN, hash_granule,
};
use ferraid_common::intent::{IntentLog, IntentParams};
use ferraid_common::layout::ArrayLayout;
use ferraid_common::parity::ParityCode;
use ferraid_sim::{RunOutcome, SimDev, SimExecutor, substream};
use rand::Rng;

const GRANULE: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const TASKS: usize = 4;
const OPS_PER_TASK: usize = 60;
const LANE: u64 = GRANULE / TASKS as u64; // 4 KiB write lane per task

fn granules(len: u64) -> u64 {
    len.div_ceil(GRANULE)
}

struct Rig {
    core: Rc<ArrayCore<SimDev>>,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    ssd: SimDev,
    ssd_intent: SimDev,
}

async fn build_rig(master: u64, data_lens: &[u64], n_parity: u32) -> Rig {
    let n_data = data_lens.len() as u32;
    let layout = ArrayLayout::new(GRANULE, REGION, n_data, n_parity).unwrap();

    let data: Vec<SimDev> = data_lens
        .iter()
        .enumerate()
        .map(|(i, &l)| SimDev::new(l, substream(master, &format!("data{i}"))))
        .collect();
    let max_len = data_lens.iter().copied().max().unwrap();
    let pcover = granules(max_len) * GRANULE;
    let parity: Vec<SimDev> = (0..n_parity)
        .map(|j| SimDev::new(pcover, substream(master, &format!("parity{j}"))))
        .collect();

    let total_granules: u64 =
        data_lens.iter().map(|&l| granules(l)).sum::<u64>() + n_parity as u64 * granules(pcover);
    let ssd = SimDev::new((16 + total_granules) * 4096, substream(master, "ssd"));

    let mut disks = Vec::new();
    for (i, &l) in data_lens.iter().enumerate() {
        disks.push((DiskRef::Data(i as u32), granules(l)));
    }
    for j in 0..n_parity {
        disks.push((DiskRef::Parity(j), granules(pcover)));
    }
    let params = BlocksumParams::new([7u8; 16], master ^ 0xfeed_beef, GRANULE, disks);
    let store = BlocksumStore::create(ssd.clone(), params).await.unwrap();

    let ssd_intent = SimDev::new(64 * 4096, substream(master, "ssd-intent"));
    let region_count = pcover.div_ceil(REGION);
    let iparams = IntentParams::new([7u8; 16], REGION, region_count);
    let intent = IntentLog::create(ssd_intent.clone(), iparams)
        .await
        .unwrap();

    let core = ArrayCore::new(
        layout,
        data.clone(),
        parity.clone(),
        store,
        intent,
        VerifyMode::Aligned,
    )
    .unwrap();

    Rig {
        core,
        data,
        parity,
        ssd,
        ssd_intent,
    }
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

    // Settle: flush everything, persist blocksums.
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
            rig.core.intent().dirty_regions().is_empty(),
            "settle must clear every dirty region"
        );
    }

    // (1) Read-back through the core (verified reads) vs the shadow model.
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

    // (2) Parity codeword consistency on the durable images.
    let dsnaps: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();
    let psnaps: Vec<Vec<u8>> = rig.parity.iter().map(|p| p.durable_snapshot()).collect();
    let pcover = psnaps[0].len();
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

    // (3) Blocksums match durable content; UNKNOWN only for never-written
    // granules, whose content must still be all zeros.
    let verified = Rc::new(RefCell::new(false));
    {
        let core = rig.core.clone();
        let dsnaps = dsnaps.clone();
        let psnaps = psnaps.clone();
        let dl = data_lens.clone();
        let ok = verified.clone();
        exe.spawn(async move {
            let seed = core.blocksums().params().array_seed();
            let check = |content: &[u8], stored: [u8; 16], what: String| {
                if stored == HASH_UNKNOWN {
                    assert!(
                        content.iter().all(|&b| b == 0),
                        "{what}: UNKNOWN hash but non-zero content"
                    );
                } else {
                    assert_eq!(hash_granule(seed, content), stored, "{what}: hash mismatch");
                }
            };
            for (i, snap) in dsnaps.iter().enumerate() {
                for g in 0..granules(dl[i]) {
                    let gs = (g * GRANULE) as usize;
                    let mut content = vec![0u8; GRANULE as usize];
                    let n = (snap.len() - gs).min(GRANULE as usize);
                    content[..n].copy_from_slice(&snap[gs..gs + n]);
                    let stored = core
                        .blocksums()
                        .get(DiskRef::Data(i as u32), g)
                        .await
                        .expect("get");
                    check(&content, stored, format!("data {i} granule {g}"));
                }
            }
            for (j, snap) in psnaps.iter().enumerate() {
                for g in 0..(snap.len() as u64 / GRANULE) {
                    let gs = (g * GRANULE) as usize;
                    let stored = core
                        .blocksums()
                        .get(DiskRef::Parity(j as u32), g)
                        .await
                        .expect("get");
                    check(
                        &snap[gs..gs + GRANULE as usize],
                        stored,
                        format!("parity {j} granule {g}"),
                    );
                }
            }
            *ok.borrow_mut() = true;
        });
        let ok = verified.clone();
        let out = exe.run_until(move || *ok.borrow(), 10_000_000);
        assert!(
            matches!(out, RunOutcome::PredicateMet),
            "blocksum verify: {out:?}"
        );
    }

    let mut fingerprint = Vec::new();
    for s in dsnaps.iter().chain(psnaps.iter()) {
        fingerprint.extend_from_slice(s);
    }
    fingerprint.extend_from_slice(&rig.ssd.durable_snapshot());
    fingerprint.extend_from_slice(&rig.ssd_intent.durable_snapshot());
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
