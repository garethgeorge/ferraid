//! M5 signature test: crash-point sweep over the write path.
//!
//! A fixed seeded workload runs against `ArrayCore` on SimDevs. For every
//! crash point `k`, an identical run is cut short after exactly `k` executor
//! steps, every device suffers a power cut (random per-sector volatile
//! loss), the array is reopened and recovered, and the durable state must
//! satisfy:
//!
//! 1. **durability** — every write acked before an issued-and-completed
//!    FLUSH on its vdev reads back exactly; every other written lane is
//!    either its payload or untouched zeros (lanes are written at most once)
//! 2. **parity** — data ⊕ parity form a valid codeword at every granule
//!    position (recovery must close every write hole)
//! 3. **blocksums** — every stored hash matches durable content; UNKNOWN
//!    implies never-written (all-zero) content
//! 4. **termination** — recovery completes within a step budget, and a
//!    second crash *during* recovery followed by another recovery still
//!    converges (idempotence)

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_common::array::{ArrayCore, VerifyMode};
use ferraid_common::blockdev::{AlignedBuf, BlockDev};
use ferraid_common::blocksum::{
    BlocksumParams, BlocksumStore, DiskRef, HASH_UNKNOWN, hash_granule,
};
use ferraid_common::intent::{IntentLog, IntentParams};
use ferraid_common::layout::ArrayLayout;
use ferraid_common::parity::ParityCode;
use ferraid_sim::{RunOutcome, SimDev, SimExecutor, substream};
use rand::Rng;
use rand::seq::SliceRandom;

const GRANULE: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const TASKS: usize = 2;
const LANE: u64 = GRANULE / TASKS as u64; // 8 KiB, one write per (task, vdev, granule)
const RECOVERY_BUDGET: u64 = 500_000;

fn granules(len: u64) -> u64 {
    len.div_ceil(GRANULE)
}

#[derive(Clone)]
struct OpRec {
    vdev: usize,
    off: u64,
    payload: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Event {
    WriteAcked { op: usize },
    FlushIssued { vdev: usize, fid: usize },
    FlushDone { fid: usize },
    SettleDone,
}

struct Rig {
    core: Rc<ArrayCore<SimDev>>,
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    ssd_sums: SimDev,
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
    let ssd_sums = SimDev::new((16 + total_granules) * 4096, substream(master, "ssd-sums"));
    let ssd_intent = SimDev::new(64 * 4096, substream(master, "ssd-intent"));

    let mut disks = Vec::new();
    for (i, &l) in data_lens.iter().enumerate() {
        disks.push((DiskRef::Data(i as u32), granules(l)));
    }
    for j in 0..n_parity {
        disks.push((DiskRef::Parity(j), granules(pcover)));
    }
    let sums = BlocksumStore::create(
        ssd_sums.clone(),
        BlocksumParams::new([9u8; 16], master ^ 0x5eed, GRANULE, disks),
    )
    .await
    .unwrap();
    let intent = IntentLog::create(
        ssd_intent.clone(),
        IntentParams::new([9u8; 16], REGION, pcover.div_ceil(REGION)),
    )
    .await
    .unwrap();

    // Creation must be durable before the sweep starts cutting power (in
    // production `ferraid create` fsyncs at format time).
    ssd_sums.flush().await.unwrap();
    ssd_intent.flush().await.unwrap();

    let core = ArrayCore::new(
        layout,
        data.clone(),
        parity.clone(),
        sums,
        intent,
        VerifyMode::Off,
    )
    .unwrap();

    Rig {
        core,
        data,
        parity,
        ssd_sums,
        ssd_intent,
    }
}

/// Deterministic per-task op plans: unique (vdev, granule) pairs per task,
/// lane = task index, so every byte range is written at most once globally.
fn plan_ops(master: u64, data_lens: &[u64], ops_per_task: usize) -> Vec<Vec<OpRec>> {
    let mut plans = Vec::new();
    let mut op_id = 0usize;
    for t in 0..TASKS {
        let mut rng = substream(master, &format!("plan{t}"));
        let mut slots: Vec<(usize, u64)> = Vec::new();
        for (v, &vlen) in data_lens.iter().enumerate() {
            for g in 0..granules(vlen) {
                let lane_start = g * GRANULE + t as u64 * LANE;
                if lane_start + LANE <= vlen {
                    slots.push((v, lane_start));
                }
            }
        }
        slots.shuffle(&mut rng);
        let mut ops = Vec::new();
        for &(vdev, off) in slots.iter().take(ops_per_task) {
            let mut prng = substream(master, &format!("pay-{op_id}"));
            let payload: Vec<u8> = (0..LANE as usize).map(|_| prng.random()).collect();
            ops.push(OpRec { vdev, off, payload });
            op_id += 1;
        }
        plans.push(ops);
    }
    plans
}

struct RunState {
    exe: SimExecutor,
    rig: Rig,
    ops: Vec<OpRec>, // flat, indexed by global op id
    events: Rc<RefCell<Vec<Event>>>,
}

/// Spawn the workload (writes + periodic flushes + final settle) and return
/// the state ready to be stepped.
fn start_run(master: u64, data_lens: &[u64], n_parity: u32, ops_per_task: usize) -> RunState {
    let mut exe = SimExecutor::from_seed(master);

    let rig_cell: Rc<RefCell<Option<Rig>>> = Rc::new(RefCell::new(None));
    {
        let rc = rig_cell.clone();
        let dl = data_lens.to_vec();
        exe.spawn(async move {
            *rc.borrow_mut() = Some(build_rig(master, &dl, n_parity).await);
        });
    }
    exe.run_until_stalled();
    let rig = rig_cell.borrow_mut().take().expect("rig built");

    let plans = plan_ops(master, data_lens, ops_per_task);
    let ops: Vec<OpRec> = plans.iter().flatten().cloned().collect();
    let events: Rc<RefCell<Vec<Event>>> = Rc::new(RefCell::new(Vec::new()));
    let done = Rc::new(RefCell::new(0usize));
    let fid_counter = Rc::new(RefCell::new(0usize));

    let mut base_id = 0usize;
    for plan in plans {
        let core = rig.core.clone();
        let events = events.clone();
        let done = done.clone();
        let fid_counter = fid_counter.clone();
        let base = base_id;
        base_id += plan.len();
        exe.spawn(async move {
            for (i, op) in plan.iter().enumerate() {
                let mut buf = AlignedBuf::new(op.payload.len());
                buf.as_mut_slice().copy_from_slice(&op.payload);
                core.write(op.vdev, op.off, &buf).await.expect("write");
                events.borrow_mut().push(Event::WriteAcked { op: base + i });

                if i % 4 == 3 {
                    let fid = {
                        let mut c = fid_counter.borrow_mut();
                        *c += 1;
                        *c
                    };
                    events
                        .borrow_mut()
                        .push(Event::FlushIssued { vdev: op.vdev, fid });
                    core.flush(op.vdev).await.expect("flush");
                    events.borrow_mut().push(Event::FlushDone { fid });
                }
            }
            *done.borrow_mut() += 1;
        });
    }
    // Supervisor: settle once all writer tasks finish.
    {
        let core = rig.core.clone();
        let events = events.clone();
        let done = done.clone();
        exe.spawn(async move {
            while *done.borrow() < TASKS {
                ferraid_sim::yield_now().await;
            }
            core.settle().await.expect("settle");
            events.borrow_mut().push(Event::SettleDone);
        });
    }

    RunState {
        exe,
        rig,
        ops,
        events,
    }
}

/// Ops committed by the block contract: acked before the issue of a flush on
/// the same vdev whose completion is also in the (pre-crash) log. A completed
/// settle commits everything acked before it.
fn committed_ops(events: &[Event], ops: &[OpRec]) -> Vec<usize> {
    let mut committed = Vec::new();
    for (idx, ev) in events.iter().enumerate() {
        match *ev {
            Event::FlushIssued { vdev, fid } => {
                if events[idx..].contains(&Event::FlushDone { fid }) {
                    for prior in &events[..idx] {
                        if let Event::WriteAcked { op } = *prior
                            && ops[op].vdev == vdev
                            && !committed.contains(&op)
                        {
                            committed.push(op);
                        }
                    }
                }
            }
            Event::SettleDone => {
                for prior in &events[..idx] {
                    if let Event::WriteAcked { op } = *prior
                        && !committed.contains(&op)
                    {
                        committed.push(op);
                    }
                }
            }
            _ => {}
        }
    }
    committed
}

struct Recovered {
    core: Rc<ArrayCore<SimDev>>,
}

/// Reopen the stores from the (post-crash) devices and run recovery to
/// completion within the budget.
fn reopen_and_recover(seed: u64, rig: &Rig, data_lens: &[u64], n_parity: u32) -> Recovered {
    let mut exe = SimExecutor::from_seed(seed);
    let out: Rc<RefCell<Option<Rc<ArrayCore<SimDev>>>>> = Rc::new(RefCell::new(None));
    {
        let ssd_sums = rig.ssd_sums.clone();
        let ssd_intent = rig.ssd_intent.clone();
        let data = rig.data.clone();
        let parity = rig.parity.clone();
        let n_data = data_lens.len() as u32;
        let out = out.clone();
        exe.spawn(async move {
            let sums = BlocksumStore::open(ssd_sums).await.expect("reopen sums");
            let intent = IntentLog::open(ssd_intent).await.expect("reopen intent");
            let layout = ArrayLayout::new(GRANULE, REGION, n_data, n_parity).unwrap();
            let core = ArrayCore::new(layout, data, parity, sums, intent, VerifyMode::Off).unwrap();
            core.recover().await.expect("recover");
            *out.borrow_mut() = Some(core);
        });
    }
    let done = {
        let out = out.clone();
        move || out.borrow().is_some()
    };
    let res = exe.run_until(done, RECOVERY_BUDGET);
    assert!(
        matches!(res, RunOutcome::PredicateMet),
        "recovery did not terminate within budget: {res:?}"
    );
    let core = out.borrow_mut().take().unwrap();
    Recovered { core }
}

/// Audit the durable state after recovery against all invariants.
fn audit(rig: &Rig, recovered: &Recovered, data_lens: &[u64], n_parity: u32, ctx: &str) {
    let dsnaps: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();
    let psnaps: Vec<Vec<u8>> = rig.parity.iter().map(|p| p.durable_snapshot()).collect();
    let gsize = GRANULE as usize;
    let pcover = psnaps[0].len();

    // Invariant 2: parity codeword everywhere.
    let mut code = ParityCode::new(data_lens.len(), n_parity as usize).unwrap();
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
                "{ctx}: write hole — parity inconsistent at granule {gpos}, parity {j}"
            );
        }
    }

    // Invariant 3: blocksums (driven through the recovered core's store).
    let mut exe = SimExecutor::from_seed(0x0b5e55);
    let ok = Rc::new(RefCell::new(false));
    {
        let core = recovered.core.clone();
        let dsnaps = dsnaps.clone();
        let psnaps = psnaps.clone();
        let dl = data_lens.to_vec();
        let ok_task = ok.clone();
        let ctx_task = ctx.to_string();
        exe.spawn(async move {
            let ctx = ctx_task;
            let seed = core.blocksums().params().array_seed();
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
                    if stored == HASH_UNKNOWN {
                        assert!(
                            content.iter().all(|&b| b == 0),
                            "{ctx}: data {i} granule {g}: UNKNOWN but non-zero"
                        );
                    } else {
                        assert_eq!(
                            hash_granule(seed, &content),
                            stored,
                            "{ctx}: data {i} granule {g}: hash mismatch"
                        );
                    }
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
                    if stored == HASH_UNKNOWN {
                        assert!(
                            snap[gs..gs + GRANULE as usize].iter().all(|&b| b == 0),
                            "{ctx}: parity {j} granule {g}: UNKNOWN but non-zero"
                        );
                    } else {
                        assert_eq!(
                            hash_granule(seed, &snap[gs..gs + GRANULE as usize]),
                            stored,
                            "{ctx}: parity {j} granule {g}: hash mismatch"
                        );
                    }
                }
            }
            *ok_task.borrow_mut() = true;
        });
        let ok2 = ok.clone();
        let res = exe.run_until(move || *ok2.borrow(), RECOVERY_BUDGET);
        assert!(
            matches!(res, RunOutcome::PredicateMet),
            "{ctx}: audit stalled"
        );
    }
}

/// Durability check (invariant 1) against the pre-crash event log.
fn audit_durability(rig: &Rig, ops: &[OpRec], events: &[Event], ctx: &str) {
    let dsnaps: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();
    let committed = committed_ops(events, ops);
    for &op_id in &committed {
        let op = &ops[op_id];
        let got = &dsnaps[op.vdev][op.off as usize..op.off as usize + op.payload.len()];
        assert_eq!(
            got,
            &op.payload[..],
            "{ctx}: committed op {op_id} lost (vdev {}, off {})",
            op.vdev,
            op.off
        );
    }
    // Every lane is written at most once. An acked-but-unflushed write may
    // legally tear at sector granularity on power cut, so the legal set is
    // per-sector: each 512-byte sector is either the payload or still zero.
    for (op_id, op) in ops.iter().enumerate() {
        let got = &dsnaps[op.vdev][op.off as usize..op.off as usize + op.payload.len()];
        for (s, sector) in got.chunks(512).enumerate() {
            let want = &op.payload[s * 512..s * 512 + sector.len()];
            let zeros = sector.iter().all(|&b| b == 0);
            assert!(
                zeros || sector == want,
                "{ctx}: op {op_id} sector {s} holds a third value"
            );
        }
    }
}

/// Full length of one run (workload + settle), in executor steps.
fn measure_run(master: u64, data_lens: &[u64], n_parity: u32, ops_per_task: usize) -> u64 {
    let mut st = start_run(master, data_lens, n_parity, ops_per_task);
    let events = st.events.clone();
    let res = st.exe.run_until(
        move || events.borrow().last() == Some(&Event::SettleDone),
        RECOVERY_BUDGET,
    );
    assert!(
        matches!(res, RunOutcome::PredicateMet),
        "reference run: {res:?}"
    );
    st.exe.step_count()
}

fn crash_at(
    master: u64,
    data_lens: &[u64],
    n_parity: u32,
    ops_per_task: usize,
    k: u64,
    recovery_crash_step: Option<u64>,
) {
    let mut st = start_run(master, data_lens, n_parity, ops_per_task);
    let _ = st.exe.run_until(|| false, k); // run exactly k steps (or stall)
    let events = st.events.borrow().clone();

    // Power cut: every device loses a random subset of its volatile cache.
    for d in st.rig.data.iter().chain(st.rig.parity.iter()) {
        d.power_cut();
    }
    st.rig.ssd_sums.power_cut();
    st.rig.ssd_intent.power_cut();
    st.exe.clear_tasks();
    drop(st.exe);

    let ctx = format!("k={k}");
    let recovered = if let Some(j) = recovery_crash_step {
        // Crash again mid-recovery, then recover fully (idempotence).
        let mut exe = SimExecutor::from_seed(master ^ 0xdead ^ k);
        {
            let ssd_sums = st.rig.ssd_sums.clone();
            let ssd_intent = st.rig.ssd_intent.clone();
            let data = st.rig.data.clone();
            let parity = st.rig.parity.clone();
            let n_data = data_lens.len() as u32;
            exe.spawn(async move {
                let sums = BlocksumStore::open(ssd_sums).await.expect("reopen sums");
                let intent = IntentLog::open(ssd_intent).await.expect("reopen intent");
                let layout = ArrayLayout::new(GRANULE, REGION, n_data, n_parity).unwrap();
                let core =
                    ArrayCore::new(layout, data, parity, sums, intent, VerifyMode::Off).unwrap();
                core.recover().await.expect("recover");
            });
        }
        let _ = exe.run_until(|| false, j);
        for d in st.rig.data.iter().chain(st.rig.parity.iter()) {
            d.power_cut();
        }
        st.rig.ssd_sums.power_cut();
        st.rig.ssd_intent.power_cut();
        exe.clear_tasks();
        drop(exe);
        reopen_and_recover(master ^ 0xbeef ^ k, &st.rig, data_lens, n_parity)
    } else {
        reopen_and_recover(master ^ 0xbeef ^ k, &st.rig, data_lens, n_parity)
    };

    audit(&st.rig, &recovered, data_lens, n_parity, &ctx);
    audit_durability(&st.rig, &st.ops, &events, &ctx);
}

fn xor_geometry() -> Vec<u64> {
    vec![192 * 1024, 184 * 1024]
}

#[test]
fn crash_sweep_xor_sampled() {
    let master = 0xc4a5;
    let lens = xor_geometry();
    let total = measure_run(master, &lens, 1, 12);
    assert!(total > 200, "workload too small to be a meaningful sweep");
    let mut k = 0;
    while k <= total {
        crash_at(master, &lens, 1, 12, k, None);
        k += 7;
    }
}

#[test]
#[ignore = "exhaustive sweep; run on demand"]
fn crash_sweep_xor_exhaustive() {
    let master = 0xc4a5;
    let lens = xor_geometry();
    let total = measure_run(master, &lens, 1, 12);
    for k in 0..=total {
        crash_at(master, &lens, 1, 12, k, None);
    }
}

#[test]
fn crash_sweep_rs_3p2_sampled() {
    let master = 0x35c4;
    let lens = vec![192 * 1024, 184 * 1024, 128 * 1024];
    let total = measure_run(master, &lens, 2, 8);
    let mut k = 0;
    while k <= total {
        crash_at(master, &lens, 2, 8, k, None);
        k += 13;
    }
}

#[test]
fn crash_during_recovery_is_idempotent() {
    let master = 0x1d3e;
    let lens = xor_geometry();
    let total = measure_run(master, &lens, 1, 12);
    // Crash mid-workload, then crash the recovery itself at varied depths.
    for (k, j) in [
        (total / 3, 50),
        (total / 3, 500),
        (total / 2, 200),
        (2 * total / 3, 1000),
    ] {
        crash_at(master, &lens, 1, 12, k, Some(j));
    }
}

#[test]
fn crash_after_settle_is_clean() {
    let master = 0xc4a5;
    let lens = xor_geometry();
    let total = measure_run(master, &lens, 1, 12);
    // Everything settled and durable: recovery must be a clean no-op and all
    // ops committed.
    crash_at(master, &lens, 1, 12, total + 100, None);
}
