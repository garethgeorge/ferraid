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
//! 3. **termination** — recovery completes within a step budget, and a
//!    second crash *during* recovery followed by another recovery still
//!    converges (idempotence)

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::ArrayCore;
use ferraid_core::blockdev::AlignedBuf;
use ferraid_sim::testkit::{self, RigParams, SimRig, power_cut_all};
use ferraid_sim::{RunOutcome, SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;
use rand::seq::SliceRandom;

const GRANULE: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const TASKS: usize = 2;
const LANE: u64 = GRANULE / TASKS as u64; // 8 KiB, one write per (task, vdev, granule)
const RECOVERY_BUDGET: u64 = 500_000;
const UUID: [u8; 16] = [9u8; 16];

fn params() -> RigParams {
    RigParams::new(GRANULE, REGION, UUID)
}

fn granules(len: u64) -> u64 {
    testkit::granules(len, GRANULE)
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

/// One clean intent log per parity disk, in its own tail window.
/// `IntentLog::create` flushes, so creation is durable before the sweep
/// starts cutting power (as `ferraid create` fsyncs at format time).
async fn build_rig(master: u64, data_lens: &[u64], n_parity: u32) -> SimRig {
    SimRig::build(master, data_lens, n_parity, params())
        .await
        .expect("rig built")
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
    rig: SimRig,
    ops: Vec<OpRec>, // flat, indexed by global op id
    events: Rc<RefCell<Vec<Event>>>,
}

/// Spawn the workload (writes + periodic flushes + final settle) and return
/// the state ready to be stepped.
fn start_run(master: u64, data_lens: &[u64], n_parity: u32, ops_per_task: usize) -> RunState {
    let mut exe = SimExecutor::from_seed(master);

    let rig_cell: Rc<RefCell<Option<SimRig>>> = Rc::new(RefCell::new(None));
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
            Event::FlushIssued { vdev, fid }
                if events[idx..].contains(&Event::FlushDone { fid }) =>
            {
                for prior in &events[..idx] {
                    if let Event::WriteAcked { op } = *prior
                        && ops[op].vdev == vdev
                        && !committed.contains(&op)
                    {
                        committed.push(op);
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

/// Reassemble the array from the (post-crash) devices: reopen each parity
/// disk's own intent log (recreating all-dirty on a destroyed header) and
/// build the core.
async fn reopen_core(
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intents: Vec<SimDev>,
    data_lens: &[u64],
    n_parity: u32,
) -> Rc<ArrayCore<SimDev>> {
    SimRig::reopen(data, parity, intents, data_lens, n_parity, params())
        .await
        .expect("reopen")
        .core
}

/// Reopen the intent logs from the (post-crash) devices and run recovery to
/// completion within the budget.
fn reopen_and_recover(seed: u64, rig: &SimRig, data_lens: &[u64], n_parity: u32) {
    let mut exe = SimExecutor::from_seed(seed);
    let out: Rc<RefCell<Option<()>>> = Rc::new(RefCell::new(None));
    {
        let data = rig.data.clone();
        let parity = rig.parity.clone();
        let intents = rig.intents.clone();
        let dl = data_lens.to_vec();
        let out = out.clone();
        exe.spawn(async move {
            let core = reopen_core(data, parity, intents, &dl, n_parity).await;
            core.recover().await.expect("recover");
            *out.borrow_mut() = Some(());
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
}

/// Audit the durable state after recovery against the parity invariant.
/// Parity bytes are audited over [0, pcover) only — everything above the
/// usable prefix is the disk's tail metadata window, not parity.
fn audit(rig: &SimRig, data_lens: &[u64], n_parity: u32, ctx: &str) {
    // Invariant 2: parity codeword everywhere.
    testkit::check_parity(&rig.data, &rig.parity, data_lens, n_parity, GRANULE, None)
        .unwrap_or_else(|e| panic!("{ctx}: write hole — {e}"));
}

/// Durability check (invariant 1) against the pre-crash event log.
fn audit_durability(rig: &SimRig, ops: &[OpRec], events: &[Event], ctx: &str) {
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
    // Each parity disk's intent log is torn together with its parity data.
    power_cut_all(&st.rig);
    st.exe.clear_tasks();
    drop(st.exe);

    let ctx = format!("k={k}");
    if let Some(j) = recovery_crash_step {
        // Crash again mid-recovery, then recover fully (idempotence).
        let mut exe = SimExecutor::from_seed(master ^ 0xdead ^ k);
        {
            let data = st.rig.data.clone();
            let parity = st.rig.parity.clone();
            let intents = st.rig.intents.clone();
            let dl = data_lens.to_vec();
            exe.spawn(async move {
                let core = reopen_core(data, parity, intents, &dl, n_parity).await;
                core.recover().await.expect("recover");
            });
        }
        let _ = exe.run_until(|| false, j);
        power_cut_all(&st.rig);
        exe.clear_tasks();
        drop(exe);
    }
    reopen_and_recover(master ^ 0xbeef ^ k, &st.rig, data_lens, n_parity);

    audit(&st.rig, data_lens, n_parity, &ctx);
    audit_durability(&st.rig, &st.ops, &events, &ctx);
}

fn xor_geometry() -> Vec<u64> {
    vec![192 * 1024, 184 * 1024]
}

#[test]
fn crash_sweep_xor_sampled() {
    let _seed = sim_test_seed("crash_sweep_xor_sampled");
    let master = _seed.get();
    let lens = xor_geometry();
    let total = measure_run(master, &lens, 1, 12);
    // Floor re-baselined after blocksum removal (~192) and Phase 6 concurrent
    // per-disk I/O (~147: old-data + old-parity reads and data + parity flushes
    // overlap instead of serializing step-by-step).
    assert!(
        total > 100,
        "workload too small to be a meaningful sweep: {total}"
    );
    let mut k = 0;
    while k <= total {
        crash_at(master, &lens, 1, 12, k, None);
        k += 7;
    }
}

#[test]
#[ignore = "exhaustive sweep; run on demand"]
fn crash_sweep_xor_exhaustive() {
    let _seed = sim_test_seed("crash_sweep_xor_exhaustive");
    let master = _seed.get();
    let lens = xor_geometry();
    let total = measure_run(master, &lens, 1, 12);
    for k in 0..=total {
        crash_at(master, &lens, 1, 12, k, None);
    }
}

#[test]
fn crash_sweep_rs_3p2_sampled() {
    let _seed = sim_test_seed("crash_sweep_rs_3p2_sampled");
    let master = _seed.get();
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
    let _seed = sim_test_seed("crash_during_recovery_is_idempotent");
    let master = _seed.get();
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
    let _seed = sim_test_seed("crash_after_settle_is_clean");
    let master = _seed.get();
    let lens = xor_geometry();
    let total = measure_run(master, &lens, 1, 12);
    // Everything settled and durable: recovery must be a clean no-op and all
    // ops committed.
    crash_at(master, &lens, 1, 12, total + 100, None);
}
