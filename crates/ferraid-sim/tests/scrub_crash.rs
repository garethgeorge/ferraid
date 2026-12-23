//! Crash-point sweep over scrub running CONCURRENTLY with guest writes.
//!
//! The risk being pinned: `scrub_step` repairs an inconsistent granule by
//! rewriting parity **with no intent mark** and flushes only when the whole
//! sweep completes (`array/scrub.rs`). A power cut mid-scrub can therefore
//! leave a repair torn or volatile-reverted in a region whose dirty bit is
//! NOT set, so recovery will not recompute it. The honest design contract —
//! which this suite asserts, and deliberately nothing stronger — is:
//!
//! 1. **durability** — writer lanes committed by the block contract (acked
//!    before an issued-and-completed FLUSH on their vdev, or before a
//!    completed settle) read back exactly after recovery
//! 2. **per-sector legality** — every writer-lane sector is either the
//!    baseline (pre-segment fill) or the writer payload; bytes outside the
//!    writer lanes are byte-identical to the baseline (this also proves
//!    scrub NEVER wrote a data disk, mid-flight or otherwise)
//! 3. **re-run converges** — a scrub re-run to completion after recovery
//!    leaves the durable array a valid codeword at every granule position
//!    (a torn repair may leave parity inconsistent at that granule *until*
//!    the re-run; scrub without per-granule intent logging does not promise more)
//! 4. **completed scrub + settle is already consistent** — when the cut
//!    lands after the scrub finished (its done-flush ran) and the
//!    supervisor settle completed, durable parity is consistent immediately
//!    after recovery, with every seeded corruption repaired, no re-run
//!    needed
//!
//! Scenario per crash point `k`: build a rig, fill every granule with real
//! content and settle, corrupt durable parity at 2-3 granule positions on
//! one parity disk (some overlapping planned writer lanes, some not — both
//! kinds are asserted present), then run a scrub-to-completion task and two
//! disjoint-lane writer tasks concurrently, cut power after exactly `k`
//! steps, reopen, recover, audit. `k` sweeps the whole concurrent segment
//! (sampled by default, exhaustive under `--ignored`), mirroring
//! `crash_recovery_sweep.rs`.

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::ArrayCore;
use ferraid_core::blockdev::AlignedBuf;
use ferraid_sim::testkit::{self, RigParams, SimRig, drive, power_cut_all};
use ferraid_sim::{RunOutcome, SimDev, SimExecutor, sim_test_seed, substream, yield_now};
use rand::Rng;
use rand::seq::SliceRandom;

const GRANULE: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024; // 4 granules per region
const TASKS: usize = 2;
const LANE: u64 = GRANULE / TASKS as u64; // 8 KiB, one write per (task, vdev, granule)
const RECOVERY_BUDGET: u64 = 500_000;
const UUID: [u8; 16] = [0xA5; 16];

fn params() -> RigParams {
    RigParams::new(GRANULE, REGION, UUID)
}

fn granules(len: u64) -> u64 {
    testkit::granules(len, GRANULE)
}

/// Write a seeded pattern into every granule of every vdev, then settle, so
/// the segment under test runs over real (non-zero) content and a durable,
/// consistent codeword. Returns the baseline shadow.
async fn fill_and_settle(core: &ArrayCore<SimDev>, master: u64, data_lens: &[u64]) -> Vec<Vec<u8>> {
    let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();
    for (v, &vlen) in data_lens.iter().enumerate() {
        for gidx in 0..granules(vlen) {
            let off = gidx * GRANULE;
            let len = (vlen - off).min(GRANULE) as usize;
            let mut rng = substream(master, &format!("fill-{v}-{gidx}"));
            let pay: Vec<u8> = (0..len).map(|_| rng.random()).collect();
            let mut buf = AlignedBuf::new(len);
            buf.as_mut_slice().copy_from_slice(&pay);
            core.write(v, off, &buf).await.expect("fill write");
            shadow[v][off as usize..off as usize + len].copy_from_slice(&pay);
        }
    }
    core.settle().await.expect("fill settle");
    shadow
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
    ScrubDone { repaired: u64 },
    SettleDone,
}

/// Deterministic per-task op plans: unique (vdev, granule) pairs per task,
/// lane = task index, so the two writers are DISJOINT from each other and
/// every byte range is written at most once in the segment.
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

/// The seeded corruption plan: granule positions on one parity disk that the
/// segment's scrub must repair. Picks up to two positions a writer lane
/// overlaps and one no writer touches, so both interaction kinds (repair
/// racing an RMW in the same stripe / repair alone in a clean region) appear
/// at every crash point. Ops are single-granule (LANE < GRANULE), so an op's
/// granule position is `off / GRANULE`.
fn plan_corruption(master: u64, data_lens: &[u64], ops: &[OpRec]) -> (usize, Vec<u64>, u32) {
    let n_positions = testkit::pcover(data_lens, GRANULE) / GRANULE;
    let covered: Vec<u64> = {
        let mut c: Vec<u64> = ops.iter().map(|o| o.off / GRANULE).collect();
        c.sort_unstable();
        c.dedup();
        c
    };
    let uncovered: Vec<u64> = (0..n_positions).filter(|g| !covered.contains(g)).collect();
    assert!(
        !covered.is_empty() && !uncovered.is_empty(),
        "geometry must yield both writer-covered and writer-free granules \
         (covered {covered:?} of {n_positions})"
    );
    let mut rng = substream(master, "scrub-victim");
    let victim = rng.random_range(0..u32::MAX); // parity index, reduced by caller
    let mut targets: Vec<u64> = covered.iter().take(2).copied().collect();
    targets.push(uncovered[0]);
    (victim as usize, targets, n_positions as u32)
}

struct RunState {
    exe: SimExecutor,
    rig: SimRig,
    ops: Vec<OpRec>, // flat, indexed by global op id
    events: Rc<RefCell<Vec<Event>>>,
    /// Post-fill, post-corruption durable data-disk images (corruption only
    /// touches parity): the baseline every data byte is judged against.
    baseline: Vec<Vec<u8>>,
    n_corrupt: u64,
}

/// Build the rig, fill + settle, corrupt durable parity, then spawn the
/// concurrent segment: 2 disjoint-lane writers (flush every 3rd write), one
/// scrub-to-completion task, and a supervisor that settles once both finish.
/// Returns with the executor positioned at segment step 0 (everything before
/// this point is deterministic and identical across crash points).
fn start_run(master: u64, data_lens: &[u64], n_parity: u32, ops_per_task: usize) -> RunState {
    let mut exe = SimExecutor::from_seed(master);

    let rig = {
        let dl = data_lens.to_vec();
        drive(&mut exe, async move {
            SimRig::build(master, &dl, n_parity, params())
                .await
                .expect("rig built")
        })
    };
    {
        let core = rig.core.clone();
        let dl = data_lens.to_vec();
        drive(&mut exe, async move {
            fill_and_settle(&core, master, &dl).await;
        });
    }

    let plans = plan_ops(master, data_lens, ops_per_task);
    let ops: Vec<OpRec> = plans.iter().flatten().cloned().collect();

    // Corrupt durable parity at the seam the scrub will repair. Settle left
    // the volatile caches empty, so live reads see the corruption too.
    let (victim_raw, targets, _) = plan_corruption(master, data_lens, &ops);
    let victim = victim_raw % n_parity as usize;
    for (i, &g) in targets.iter().enumerate() {
        let mut crng = substream(master, &format!("scrub-corrupt-{i}"));
        let len = crng.random_range(64..=2048u64);
        let off = g * GRANULE + crng.random_range(0..=(GRANULE - len));
        rig.parity[victim].corrupt_durable(off, len, &mut crng);
    }
    let baseline: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();

    let events: Rc<RefCell<Vec<Event>>> = Rc::new(RefCell::new(Vec::new()));
    let writers_done = Rc::new(RefCell::new(0usize));
    let scrub_done = Rc::new(RefCell::new(false));
    let fid_counter = Rc::new(RefCell::new(0usize));

    // Two writer tasks on mutually disjoint lanes.
    let mut base_id = 0usize;
    for plan in plans {
        let core = rig.core.clone();
        let events = events.clone();
        let writers_done = writers_done.clone();
        let fid_counter = fid_counter.clone();
        let base = base_id;
        base_id += plan.len();
        exe.spawn(async move {
            for (i, op) in plan.iter().enumerate() {
                let mut buf = AlignedBuf::new(op.payload.len());
                buf.as_mut_slice().copy_from_slice(&op.payload);
                core.write(op.vdev, op.off, &buf).await.expect("write");
                events.borrow_mut().push(Event::WriteAcked { op: base + i });

                if i % 3 == 2 {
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
            *writers_done.borrow_mut() += 1;
        });
    }
    // Scrub task: whole-array sweep in small resumable steps, concurrent with
    // the writers (serialized per granule by the stripe lock only).
    {
        let core = rig.core.clone();
        let events = events.clone();
        let scrub_done = scrub_done.clone();
        exe.spawn(async move {
            loop {
                let rep = core.scrub_step(2).await.expect("scrub step");
                if rep.progress.done {
                    events.borrow_mut().push(Event::ScrubDone {
                        repaired: rep.repaired_parity,
                    });
                    *scrub_done.borrow_mut() = true;
                    return;
                }
            }
        });
    }
    // Supervisor: settle once both writers and the scrub have finished.
    {
        let core = rig.core.clone();
        let events = events.clone();
        let writers_done = writers_done.clone();
        let scrub_done = scrub_done.clone();
        exe.spawn(async move {
            while *writers_done.borrow() < TASKS || !*scrub_done.borrow() {
                yield_now().await;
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
        baseline,
        n_corrupt: targets.len() as u64,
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

/// Durability + legality on the post-recovery durable data images:
/// - committed ops read back exactly;
/// - every writer-lane sector is baseline-or-payload (never a third value);
/// - every byte OUTSIDE the writer lanes is byte-identical to the baseline
///   (recovery and scrub write only parity; this pins "scrub never wrote a
///   data disk" even for a scrub cut mid-repair).
fn audit_data(rig: &SimRig, st_baseline: &[Vec<u8>], ops: &[OpRec], events: &[Event], ctx: &str) {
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

    // Lane coverage map, then a per-byte pass over every data disk.
    let mut in_lane: Vec<Vec<bool>> = st_baseline.iter().map(|b| vec![false; b.len()]).collect();
    for op in ops {
        for b in &mut in_lane[op.vdev][op.off as usize..op.off as usize + op.payload.len()] {
            *b = true;
        }
    }
    for (op_id, op) in ops.iter().enumerate() {
        let got = &dsnaps[op.vdev][op.off as usize..op.off as usize + op.payload.len()];
        let base = &st_baseline[op.vdev][op.off as usize..op.off as usize + op.payload.len()];
        for (s, sector) in got.chunks(512).enumerate() {
            let want_new = &op.payload[s * 512..s * 512 + sector.len()];
            let want_old = &base[s * 512..s * 512 + sector.len()];
            assert!(
                sector == want_new || sector == want_old,
                "{ctx}: op {op_id} sector {s} holds a third value"
            );
        }
    }
    for (v, snap) in dsnaps.iter().enumerate() {
        for (i, (&got, &want)) in snap.iter().zip(st_baseline[v].iter()).enumerate() {
            assert!(
                in_lane[v][i] || got == want,
                "{ctx}: vdev {v} byte {i} outside every writer lane changed \
                 (scrub/recovery must never write data disks)"
            );
        }
    }
}

/// Run the segment for exactly `k` steps, cut power on every device (tearing
/// each parity disk's data and its own intent log together), reopen, recover,
/// audit, then re-run scrub to completion and require a green codeword.
/// Returns whether the pre-cut segment had fully settled (the strong branch).
fn crash_at(master: u64, data_lens: &[u64], n_parity: u32, ops_per_task: usize, k: u64) -> bool {
    let mut st = start_run(master, data_lens, n_parity, ops_per_task);
    let _ = st.exe.run_until(|| false, k); // exactly k steps (or quiesce)
    let events = st.events.borrow().clone();

    power_cut_all(&st.rig);
    st.exe.clear_tasks();
    drop(st.exe);

    let ctx = format!("k={k}");
    let mut exe = SimExecutor::from_seed(master ^ 0xbeef ^ k);
    let rig = {
        let (data, parity, intents) = (
            st.rig.data.clone(),
            st.rig.parity.clone(),
            st.rig.intents.clone(),
        );
        let dl = data_lens.to_vec();
        drive(&mut exe, async move {
            SimRig::reopen(data, parity, intents, &dl, n_parity, params())
                .await
                .expect("reopen")
        })
    };
    {
        let core = rig.core.clone();
        let done: Rc<RefCell<bool>> = Rc::new(RefCell::new(false));
        let d2 = done.clone();
        exe.spawn(async move {
            core.recover().await.expect("recover");
            *d2.borrow_mut() = true;
        });
        let probe = done.clone();
        let res = exe.run_until(move || *probe.borrow(), RECOVERY_BUDGET);
        assert!(
            matches!(res, RunOutcome::PredicateMet),
            "{ctx}: recovery did not terminate within budget: {res:?}"
        );
    }

    // (i)+(ii)+(iii): committed durability, per-sector legality, data disks
    // untouched outside the writer lanes.
    audit_data(&rig, &st.baseline, &st.ops, &events, &ctx);

    // (v): the segment settled before the cut ⇒ the scrub completed (its
    // done-flush made every repair durable) and the settle flushed all writer
    // data — durable parity must already be consistent, with every seeded
    // corruption repaired, no re-run needed.
    let settled = events.contains(&Event::SettleDone);
    if settled {
        testkit::check_parity(&rig.data, &rig.parity, data_lens, n_parity, GRANULE, None)
            .unwrap_or_else(|e| panic!("{ctx}: settled pre-cut but parity inconsistent — {e}"));
        let repaired = events
            .iter()
            .find_map(|ev| match *ev {
                Event::ScrubDone { repaired } => Some(repaired),
                _ => None,
            })
            .expect("settled segment implies scrub completed");
        assert!(
            repaired >= st.n_corrupt,
            "{ctx}: completed scrub repaired {repaired} < {} seeded corruptions",
            st.n_corrupt
        );
    }

    // (iv): a RE-RUN scrub converges — this is the honest contract for a cut
    // mid-scrub (a torn unmarked repair may leave that granule inconsistent
    // until now). Data disks must come through the re-run byte-identical.
    let data_before: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            loop {
                let rep = core.scrub_step(4).await.expect("re-run scrub step");
                if rep.progress.done {
                    break;
                }
            }
            // Flush the data disks too (scrub's done-flush covers parity
            // only) so the durable codeword audit below sees settled images.
            core.settle().await.expect("post-rescrub settle");
        });
    }
    testkit::check_parity(&rig.data, &rig.parity, data_lens, n_parity, GRANULE, None)
        .unwrap_or_else(|e| panic!("{ctx}: re-run scrub did not converge — {e}"));
    let data_after: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();
    assert_eq!(
        data_before, data_after,
        "{ctx}: re-run scrub wrote a data disk"
    );

    settled
}

/// Full length of the concurrent segment (writers + scrub + settle), in
/// executor steps from the segment start.
fn measure_segment(master: u64, data_lens: &[u64], n_parity: u32, ops_per_task: usize) -> u64 {
    let mut st = start_run(master, data_lens, n_parity, ops_per_task);
    let start = st.exe.step_count();
    let events = st.events.clone();
    let res = st.exe.run_until(
        move || events.borrow().last() == Some(&Event::SettleDone),
        RECOVERY_BUDGET,
    );
    assert!(
        matches!(res, RunOutcome::PredicateMet),
        "reference run: {res:?}"
    );
    st.exe.step_count() - start
}

fn sweep(master: u64, data_lens: &[u64], n_parity: u32, ops_per_task: usize, stride: u64) {
    let total = measure_segment(master, data_lens, n_parity, ops_per_task);
    // Floor re-baselined after Phase 6 concurrent per-disk I/O: N+P scrub
    // reads, P repair writes, P scrub flushes, and RMW reads overlap (~90-96
    // steps today).
    assert!(
        total > 60,
        "segment too small to be a meaningful sweep: {total}"
    );
    eprintln!("scrub_crash sweep: segment={total} steps, stride={stride}");
    let mut any_settled = false;
    let mut k = 0;
    while k <= total {
        any_settled |= crash_at(master, data_lens, n_parity, ops_per_task, k);
        k += stride;
    }
    // Land one cut strictly past the end so the strong (settled) branch is
    // exercised even if the stride skipped `total` itself.
    any_settled |= crash_at(master, data_lens, n_parity, ops_per_task, total + 25);
    assert!(any_settled, "the settled strong branch never ran");
}

/// Deep first disk (14 / 10 granule positions), so `plan_corruption` always
/// finds both writer-covered and writer-free granules under the planned ops.
fn xor_geometry() -> Vec<u64> {
    vec![224 * 1024, 88 * 1024]
}

fn rs_geometry() -> Vec<u64> {
    vec![160 * 1024, 88 * 1024, 64 * 1024]
}

#[test]
fn scrub_crash_sweep_xor_sampled() {
    let seed = sim_test_seed("scrub_crash_sweep_xor_sampled");
    sweep(seed.get(), &xor_geometry(), 1, 6, 5);
}

#[test]
fn scrub_crash_sweep_rs_2p_sampled() {
    let seed = sim_test_seed("scrub_crash_sweep_rs_2p_sampled");
    sweep(seed.get(), &rs_geometry(), 2, 4, 7);
}

#[test]
#[ignore = "exhaustive sweep; run on demand"]
fn scrub_crash_sweep_xor_exhaustive() {
    let _seed = sim_test_seed("scrub_crash_sweep_xor_exhaustive");
    let master = _seed.get();
    let lens = xor_geometry();
    let total = measure_segment(master, &lens, 1, 6);
    let mut any_settled = false;
    for k in 0..=total {
        any_settled |= crash_at(master, &lens, 1, 6, k);
    }
    any_settled |= crash_at(master, &lens, 1, 6, total + 25);
    assert!(any_settled, "the settled strong branch never ran");
}

#[test]
#[ignore = "exhaustive sweep; run on demand"]
fn scrub_crash_sweep_rs_2p_exhaustive() {
    let _seed = sim_test_seed("scrub_crash_sweep_rs_2p_exhaustive");
    let master = _seed.get();
    let lens = rs_geometry();
    let total = measure_segment(master, &lens, 2, 4);
    let mut any_settled = false;
    for k in 0..=total {
        any_settled |= crash_at(master, &lens, 2, 4, k);
    }
    any_settled |= crash_at(master, &lens, 2, 4, total + 25);
    assert!(any_settled, "the settled strong branch never ran");
}
