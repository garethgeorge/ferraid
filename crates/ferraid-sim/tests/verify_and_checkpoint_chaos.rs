//! Deterministic chaos and edge tests for:
//! 1. Multi-seed `FuzzProfile::Standard` verifying
//!    `verify_runs`, `cancelled_jobs` (`cancel_verify` / `cancel_scrub` /
//!    `cancel_rebuild`), and `multi_crash_checkpoint_resumes` increment cleanly
//!    with zero oracle violations.
//! 2. Read-only `verify_step` racing concurrent writers on both clean parity
//!    (`mismatched_granules == 0`) and silently corrupted parity
//!    (`mismatched_granules > 0`, asserting zero disk/intent writes and
//!    byte-identical durable snapshots).
//! 3. Cooperative mid-sweep cancellation (`cancel_verify`, `cancel_scrub`,
//!    `cancel_rebuild` for both data and parity) alongside active writers,
//!    immediately followed by overlapping multi-granule writers at the exact
//!    cancelled granules verifying zero `RangeLockTable` stripe-lock leaks.
//! 4. Two-crash `cursor_granule` checkpointed rebuild resume via
//!    `replace_disk_at_cursor` for both ragged mixed-AU data targets and
//!    `P = 2` / `P = 1` parity targets against shadow and durable codeword
//!    oracles.

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth, OpKind, ParityMemberInit};
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::MemberRole;
use ferraid_core::parity::ParityKind;
use ferraid_core::rebuild_state::{RebuildResumeDecision, RebuildState, compute_resume_plan};
use ferraid_sim::exec::yield_now;
use ferraid_sim::fuzz::{FuzzConfig, FuzzSummary, fuzz_one};
use ferraid_sim::testkit::{
    RigParams, SimRig, check_parity, create_intent, data_inits, drive, intent_dev_len,
    max_io_align, open_or_recreate_intent, open_sim_core, parity_dev_len, pcover, power_cut_all,
    verify_all,
};
use ferraid_sim::{FuzzProfile, RunOutcome, SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

const GRANULE: u64 = 8 * 1024;
const REGION: u64 = 32 * 1024;
const UUID: [u8; 16] = [0xC7; 16];

type TaskSlot<T> = Rc<RefCell<Option<Result<T, String>>>>;

fn make_buf(len: usize, rng: &mut ChaCha8Rng) -> AlignedBuf {
    let mut b = AlignedBuf::new(len);
    rng.fill(b.as_mut_slice());
    b
}

fn health_for<D: BlockDev>(core: &ArrayCore<D>, disk: DiskRef) -> DiskHealth {
    core.health()
        .into_iter()
        .find(|&(d, _)| d == disk)
        .expect("disk exists")
        .1
}

fn metrics_for<D: BlockDev>(core: &ArrayCore<D>, disk: DiskRef) -> DiskMetrics {
    core.disk_metrics()
        .into_iter()
        .find(|&(d, _)| d == disk)
        .expect("disk exists")
        .1
}

fn populate_and_settle(
    ex: &mut SimExecutor,
    core: &Rc<ArrayCore<SimDev>>,
    data_lens: &[u64],
    granule: u64,
    rng: &mut ChaCha8Rng,
) -> Vec<Vec<u8>> {
    let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();
    for (v, &vlen) in data_lens.iter().enumerate() {
        let mut off = 0u64;
        while off < vlen {
            let chunk = granule.min(vlen - off) as usize;
            let b = make_buf(chunk, rng);
            shadow[v][off as usize..off as usize + chunk].copy_from_slice(b.as_slice());
            let c = core.clone();
            drive(ex, async move { c.write(v, off, &b).await }).unwrap();
            off += chunk as u64;
        }
    }
    let c = core.clone();
    drive(ex, async move { c.settle().await }).unwrap();
    shadow
}

// ============================================================================
// 1. Multi-seed FuzzProfile::Standard coverage
// ============================================================================

#[test]
fn adversarial_multi_seed_verify_cancel_and_checkpoint_resume() {
    let cfg = FuzzConfig::from_profile(FuzzProfile::Standard);
    let mut agg = FuzzSummary::default();
    let _seed = sim_test_seed("adversarial_multi_seed_verify_cancel_and_checkpoint_resume");
    let all_hit = |a: &FuzzSummary| {
        a.verify_runs > 0
            && a.verify_corrupt_runs > 0
            && a.cancelled_jobs > 0
            && a.cancel_verify_runs > 0
            && a.cancel_scrub_runs > 0
            && a.cancel_rebuild_runs > 0
            && a.multi_crash_checkpoint_resumes > 0
    };
    let mut seeds_run = 0u64;
    for k in 0..48u64 {
        let seed = _seed.derived(k);
        agg += fuzz_one(seed, &cfg).unwrap_or_else(|f| panic!("{f}"));
        seeds_run += 1;
        if seeds_run >= 12 && all_hit(&agg) {
            break;
        }
    }
    eprintln!("adversarial verify/cancel/checkpoint aggregate ({seeds_run} seeds): {agg:?}");

    assert!(agg.verify_runs > 0, "adversarial: verify_runs never fired");
    assert!(
        agg.verify_corrupt_runs > 0,
        "adversarial: post-corruption read-only verify never fired"
    );
    assert!(
        agg.cancelled_jobs > 0,
        "adversarial: cancelled_jobs never fired"
    );
    assert!(
        agg.cancel_verify_runs > 0,
        "adversarial: cancel_verify never fired"
    );
    assert!(
        agg.cancel_scrub_runs > 0,
        "adversarial: cancel_scrub never fired"
    );
    assert!(
        agg.cancel_rebuild_runs > 0,
        "adversarial: cancel_rebuild never fired"
    );
    assert!(
        agg.multi_crash_checkpoint_resumes > 0,
        "adversarial: multi_crash_checkpoint_resumes never fired"
    );
}

#[test]
fn chaos_multi_seed_verify_cancel_and_checkpoint_resume() {
    let cfg = FuzzConfig::from_profile(FuzzProfile::Standard);
    let mut agg = FuzzSummary::default();
    let _seed = sim_test_seed("chaos_multi_seed_verify_cancel_and_checkpoint_resume");
    let all_hit = |a: &FuzzSummary| {
        a.chaos_phases > 0
            && a.verify_runs > 0
            && a.verify_corrupt_runs > 0
            && a.cancelled_jobs > 0
            && a.cancel_verify_runs > 0
            && a.cancel_scrub_runs > 0
            && a.cancel_rebuild_runs > 0
            && a.multi_crash_checkpoint_resumes > 0
    };
    let mut seeds_run = 0u64;
    for k in 0..48u64 {
        let seed = _seed.derived(k);
        agg += fuzz_one(seed, &cfg).unwrap_or_else(|f| panic!("{f}"));
        seeds_run += 1;
        if seeds_run >= 16 && all_hit(&agg) {
            break;
        }
    }
    eprintln!("chaos verify/cancel/checkpoint aggregate ({seeds_run} seeds): {agg:?}");

    assert!(agg.chaos_phases > 0, "chaos: no chaos phases ran");
    assert!(agg.verify_runs > 0, "chaos: verify_runs never fired");
    assert!(
        agg.verify_corrupt_runs > 0,
        "chaos: post-corruption read-only verify never fired"
    );
    assert!(agg.cancelled_jobs > 0, "chaos: cancelled_jobs never fired");
    assert!(
        agg.cancel_verify_runs > 0,
        "chaos: cancel_verify never fired"
    );
    assert!(agg.cancel_scrub_runs > 0, "chaos: cancel_scrub never fired");
    assert!(
        agg.cancel_rebuild_runs > 0,
        "chaos: cancel_rebuild never fired"
    );
    assert!(
        agg.multi_crash_checkpoint_resumes > 0,
        "chaos: multi_crash_checkpoint_resumes never fired"
    );
}

// ============================================================================
// 2. Direct edge test: racing verify_step against concurrent writers + bit flips
// ============================================================================

#[test]
fn verify_step_races_concurrent_writers_clean_and_corrupt_read_only() {
    let _seed = sim_test_seed("verify_step_races_concurrent_writers_clean_and_corrupt_read_only");
    for (idx, (label, n_parity)) in [("xor-3d1p", 1u32), ("rs-3d2p", 2u32)]
        .into_iter()
        .enumerate()
    {
        let seed = _seed.derived(idx as u64);
        // Ragged geometry with a partial final granule on Data(0) (10.5 granules = 84 KiB).
        let data_lens = [10 * GRANULE + 4096, 8 * GRANULE, 6 * GRANULE + 2048];
        let total_granules = pcover(&data_lens, GRANULE).div_ceil(GRANULE);
        assert_eq!(total_granules, 11);

        let params = RigParams::new(GRANULE, REGION, UUID);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, label);
        let rig = drive(&mut ex, async move {
            SimRig::build(seed, &data_lens, n_parity, params).await
        })
        .unwrap();
        let mut shadow = populate_and_settle(&mut ex, &rig.core, &data_lens, GRANULE, &mut rng);

        // --- Part A: Clean parity racing 3 concurrent disjoint-lane writer tasks ---
        // Include multi-granule wide lanes crossing granule & region boundaries, plus
        // distinct vdevs contending on the same granule stripes!
        let mut lanes: Vec<(usize, u64, Vec<u8>)> = vec![
            (
                0,
                0,
                make_buf((GRANULE * 3 / 2) as usize, &mut rng)
                    .as_slice()
                    .to_vec(),
            ),
            (
                1,
                0,
                make_buf((GRANULE * 2) as usize, &mut rng)
                    .as_slice()
                    .to_vec(),
            ),
            (
                2,
                GRANULE,
                make_buf((GRANULE * 3 / 2) as usize, &mut rng)
                    .as_slice()
                    .to_vec(),
            ),
            // Cross region boundary (region = 4 granules = 32 KiB)
            (
                0,
                3 * GRANULE + 2048,
                make_buf((GRANULE * 2) as usize, &mut rng)
                    .as_slice()
                    .to_vec(),
            ),
            (
                1,
                3 * GRANULE,
                make_buf((GRANULE * 2) as usize, &mut rng)
                    .as_slice()
                    .to_vec(),
            ),
            // Touch partial final granule on Data(0) and Data(2)
            (
                0,
                10 * GRANULE,
                make_buf(4096, &mut rng).as_slice().to_vec(),
            ),
            (2, 6 * GRANULE, make_buf(2048, &mut rng).as_slice().to_vec()),
        ];
        let lanes_rc = Rc::new(lanes.clone());
        let wres: Vec<TaskSlot<()>> = (0..3).map(|_| Rc::new(RefCell::new(None))).collect();
        for (t, slot) in wres.iter().enumerate() {
            let core = rig.core.clone();
            let ls = lanes_rc.clone();
            let slot = slot.clone();
            ex.spawn(async move {
                let mut out = Ok(());
                let mut k = t;
                while k < ls.len() {
                    let (v, off, ref pay) = ls[k];
                    let mut buf = AlignedBuf::new(pay.len());
                    buf.as_mut_slice().copy_from_slice(pay);
                    if let Err(e) = core.write(v, off, &buf).await {
                        out = Err(format!("{label} writer {t}: {e}"));
                        break;
                    }
                    k += 3;
                }
                *slot.borrow_mut() = Some(out);
            });
        }
        let vres: Rc<RefCell<Option<Result<_, String>>>> = Rc::new(RefCell::new(None));
        {
            let core = rig.core.clone();
            let vres = vres.clone();
            ex.spawn(async move {
                let out = loop {
                    match core.verify_step(1).await {
                        Ok(r) if r.progress.done => break Ok(r),
                        Ok(_) => yield_now().await,
                        Err(e) => break Err(format!("{label} clean verify: {e}")),
                    }
                };
                *vres.borrow_mut() = Some(out);
            });
        }
        let (w_check, v_check) = (wres.clone(), vres.clone());
        let outcome = ex.run_until(
            move || w_check.iter().all(|w| w.borrow().is_some()) && v_check.borrow().is_some(),
            10_000_000,
        );
        assert!(
            matches!(outcome, RunOutcome::PredicateMet),
            "{label}: {outcome:?}"
        );
        for slot in &wres {
            slot.borrow_mut().take().unwrap().unwrap();
        }
        let clean_rep = vres.borrow_mut().take().unwrap().unwrap();
        assert_eq!(clean_rep.progress.kind, OpKind::Verify);
        assert!(clean_rep.progress.done);
        assert!(!clean_rep.aborted);
        assert_eq!(
            clean_rep.mismatched_granules, 0,
            "{label}: clean verify saw mismatch"
        );
        assert_eq!(clean_rep.clean_granules, total_granules);
        assert!(rig.core.verify_report().is_none());

        for (v, off, pay) in lanes.drain(..) {
            shadow[v][off as usize..off as usize + pay.len()].copy_from_slice(&pay);
        }
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        check_parity(&rig.data, &rig.parity, &data_lens, n_parity, GRANULE, None).unwrap();

        // --- Part B: Silent parity bit flips (including partial final granule!) ---
        // Corrupt granule 2 on Parity(0) and partial final granule 10 on last parity disk.
        let p_last = (n_parity - 1) as usize;
        rig.parity[0].corrupt_durable(2 * GRANULE + 128, 64, &mut rng);
        rig.parity[p_last].corrupt_durable(10 * GRANULE + 64, 64, &mut rng);

        // Quiescent strict zero-write check across all disks and counters.
        let stats_before = rig.core.stats();
        let data_snaps_before: Vec<Vec<u8>> =
            rig.data.iter().map(|d| d.durable_snapshot()).collect();
        let parity_snaps_before: Vec<Vec<u8>> =
            rig.parity.iter().map(|p| p.durable_snapshot()).collect();
        for d in rig.data.iter().chain(rig.parity.iter()) {
            assert_eq!(d.volatile_sector_count(), 0);
        }

        let corrupt_rep = {
            let c = rig.core.clone();
            drive(&mut ex, async move {
                loop {
                    let r = c.verify_step(2).await.unwrap();
                    if r.progress.done {
                        return r;
                    }
                }
            })
        };
        assert_eq!(
            corrupt_rep.mismatched_granules, 2,
            "{label}: {corrupt_rep:?}"
        );
        assert_eq!(corrupt_rep.clean_granules, total_granules - 2);
        assert_eq!(corrupt_rep.mismatches.items, vec![2, 10]);
        assert!(!corrupt_rep.aborted);
        assert!(rig.core.verify_report().is_none());

        let stats_after = rig.core.stats();
        assert_eq!(stats_after.dev_writes, stats_before.dev_writes);
        assert_eq!(stats_after.dev_write_bytes, stats_before.dev_write_bytes);
        assert_eq!(stats_after.dev_flushes, stats_before.dev_flushes);
        assert_eq!(stats_after.intent_writes, stats_before.intent_writes);
        assert_eq!(stats_after.intent_flushes, stats_before.intent_flushes);
        for (d, before) in rig.data.iter().zip(&data_snaps_before) {
            assert_eq!(d.volatile_sector_count(), 0);
            assert_eq!(d.durable_snapshot(), *before);
        }
        for (p, before) in rig.parity.iter().zip(&parity_snaps_before) {
            assert_eq!(p.volatile_sector_count(), 0);
            assert_eq!(p.durable_snapshot(), *before);
        }

        // Now race `verify_step(1)` against active writers on BOTH clean granules
        // AND RMW on corrupted granule 2 (GF linear RMW preserves the bit flip!),
        // while leaving corrupted partial final granule 10 untouched by writers!
        let g10_before = parity_snaps_before[p_last]
            [10 * GRANULE as usize..10 * GRANULE as usize + 4096]
            .to_vec();
        let race_lanes = Rc::new(vec![
            (0, 0, make_buf(4096, &mut rng).as_slice().to_vec()),
            (1, 2 * GRANULE, make_buf(4096, &mut rng).as_slice().to_vec()), // RMW on corrupted g2
            (2, 4 * GRANULE, make_buf(4096, &mut rng).as_slice().to_vec()),
            (0, 7 * GRANULE, make_buf(4096, &mut rng).as_slice().to_vec()),
        ]);
        let rw0: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        let rw1: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        for (t, slot) in [(0usize, rw0.clone()), (1usize, rw1.clone())] {
            let core = rig.core.clone();
            let rl = race_lanes.clone();
            ex.spawn(async move {
                let mut out = Ok(());
                let mut k = t;
                while k < rl.len() {
                    let (v, off, ref pay) = rl[k];
                    let mut buf = AlignedBuf::new(pay.len());
                    buf.as_mut_slice().copy_from_slice(pay);
                    if let Err(e) = core.write(v, off, &buf).await {
                        out = Err(format!("{label} race writer {t}: {e}"));
                        break;
                    }
                    k += 2;
                }
                *slot.borrow_mut() = Some(out);
            });
        }
        let rv: Rc<RefCell<Option<Result<_, String>>>> = Rc::new(RefCell::new(None));
        {
            let core = rig.core.clone();
            let rv = rv.clone();
            ex.spawn(async move {
                let out = loop {
                    match core.verify_step(1).await {
                        Ok(r) if r.progress.done => break Ok(r),
                        Ok(_) => yield_now().await,
                        Err(e) => break Err(format!("{label} corrupt race verify: {e}")),
                    }
                };
                *rv.borrow_mut() = Some(out);
            });
        }
        let (c0, c1, cv) = (rw0.clone(), rw1.clone(), rv.clone());
        let outcome = ex.run_until(
            move || c0.borrow().is_some() && c1.borrow().is_some() && cv.borrow().is_some(),
            10_000_000,
        );
        assert!(matches!(outcome, RunOutcome::PredicateMet));
        rw0.borrow_mut().take().unwrap().unwrap();
        rw1.borrow_mut().take().unwrap().unwrap();
        let race_rep = rv.borrow_mut().take().unwrap().unwrap();
        assert_eq!(race_rep.mismatched_granules, 2, "{label}: {race_rep:?}");
        assert_eq!(race_rep.mismatches.items, vec![2, 10]);

        for (v, off, pay) in race_lanes.iter() {
            shadow[*v][*off as usize..*off as usize + pay.len()].copy_from_slice(pay);
        }
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        let g10_after = rig.parity[p_last].durable_snapshot()
            [10 * GRANULE as usize..10 * GRANULE as usize + 4096]
            .to_vec();
        assert_eq!(
            g10_after, g10_before,
            "{label}: racing verify_step modified untouched corrupted parity granule 10"
        );

        // Scrub now repairs both still-corrupted granules cleanly.
        let scrub_rep = {
            let c = rig.core.clone();
            drive(&mut ex, async move {
                loop {
                    let r = c.scrub_step(16).await.unwrap();
                    if r.progress.done {
                        return r;
                    }
                }
            })
        };
        assert_eq!(scrub_rep.repaired_parity, 2);
        check_parity(&rig.data, &rig.parity, &data_lens, n_parity, GRANULE, None).unwrap();
        let c = rig.core.clone();
        let sh = shadow.clone();
        drive(&mut ex, async move {
            verify_all(&c, &data_lens, &sh, GRANULE).await
        })
        .unwrap();
    }
}

// ============================================================================
// 3. Direct edge test: mid-sweep cancel_* + overlapping writers at cancelled granule
// ============================================================================

/// Helper: spawn overlapping concurrent writers across surviving vdevs hitting
/// exact granules `k - 1`, `k`, and a multi-granule range spanning `k - 1..=k + 1`
/// (verifying zero `RangeLockTable` stripe-lock leaks), then settle!
fn assert_overlapping_writers_free_at_granule(
    ex: &mut SimExecutor,
    core: &Rc<ArrayCore<SimDev>>,
    shadow: &mut [Vec<u8>],
    cancelled_cursor: u64,
    exclude_vdev: Option<usize>,
    rng: &mut ChaCha8Rng,
    what: &str,
) {
    let g_prev = cancelled_cursor.saturating_sub(1);
    let g_cur = cancelled_cursor;
    let survivors: Vec<usize> = (0..shadow.len())
        .filter(|&v| exclude_vdev != Some(v))
        .collect();
    assert!(survivors.len() >= 2, "{what}: need >= 2 surviving vdevs");
    let v0 = survivors[0];
    let v1 = survivors[1];

    // Two concurrent tasks writing DIFFERENT vdevs at the EXACT same granules
    // (`g_prev`, `g_cur`, and wide `g_prev..=g_cur+1`), so they contend with
    // each other AND any leaked stripe lock on `g_prev` or `g_cur`!
    let p_prev = make_buf(GRANULE as usize, rng).as_slice().to_vec();
    let p_cur = make_buf(GRANULE as usize, rng).as_slice().to_vec();
    let p_wide = make_buf((GRANULE * 3) as usize, rng).as_slice().to_vec();

    let w0: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
    let w1: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
    {
        let c = core.clone();
        let w0 = w0.clone();
        let a = p_prev.clone();
        let b = p_cur.clone();
        ex.spawn(async move {
            let out = async {
                let mut b1 = AlignedBuf::new(a.len());
                b1.as_mut_slice().copy_from_slice(&a);
                c.write(v0, g_prev * GRANULE, &b1)
                    .await
                    .map_err(|e| format!("w0 g_prev: {e}"))?;
                let mut b2 = AlignedBuf::new(b.len());
                b2.as_mut_slice().copy_from_slice(&b);
                c.write(v0, g_cur * GRANULE, &b2)
                    .await
                    .map_err(|e| format!("w0 g_cur: {e}"))?;
                Ok::<(), String>(())
            }
            .await;
            *w0.borrow_mut() = Some(out);
        });
    }
    {
        let c = core.clone();
        let w1 = w1.clone();
        let w = p_wide.clone();
        ex.spawn(async move {
            let mut buf = AlignedBuf::new(w.len());
            buf.as_mut_slice().copy_from_slice(&w);
            let out = c
                .write(v1, g_prev * GRANULE, &buf)
                .await
                .map_err(|e| format!("w1 wide: {e}"));
            *w1.borrow_mut() = Some(out);
        });
    }
    let (c0, c1) = (w0.clone(), w1.clone());
    let outcome = ex.run_until(
        move || c0.borrow().is_some() && c1.borrow().is_some(),
        10_000_000,
    );
    assert!(
        matches!(outcome, RunOutcome::PredicateMet),
        "{what}: overlapping writers at cancelled granules [{g_prev}, {g_cur}] stalled ({outcome:?}) — RangeLockTable leak!"
    );
    w0.borrow_mut().take().unwrap().unwrap();
    w1.borrow_mut().take().unwrap().unwrap();

    shadow[v0][g_prev as usize * GRANULE as usize..(g_prev as usize + 1) * GRANULE as usize]
        .copy_from_slice(&p_prev);
    shadow[v0][g_cur as usize * GRANULE as usize..(g_cur as usize + 1) * GRANULE as usize]
        .copy_from_slice(&p_cur);
    shadow[v1][g_prev as usize * GRANULE as usize..(g_prev as usize + 3) * GRANULE as usize]
        .copy_from_slice(&p_wide);

    // If a data disk is currently Failed after `cancel_rebuild`, also verify a
    // locked degraded read at `g_prev` and `g_cur` succeeds without hanging!
    if let Some(failed_v) = exclude_vdev {
        for g_idx in [g_prev, g_cur] {
            let off = g_idx * GRANULE;
            let c = core.clone();
            let got = drive(ex, async move {
                let mut buf = AlignedBuf::new(GRANULE as usize);
                c.read(failed_v, off, &mut buf).await.unwrap();
                buf.as_slice().to_vec()
            });
            assert_eq!(
                got.as_slice(),
                &shadow[failed_v][off as usize..off as usize + GRANULE as usize],
                "{what}: degraded read at cancelled granule {g_idx} diverged"
            );
        }
    }

    let c = core.clone();
    drive(ex, async move { c.settle().await }).unwrap();
}

#[test]
fn mid_sweep_cancel_verify_scrub_rebuild_frees_range_locks_for_overlapping_writers() {
    let _seed = sim_test_seed(
        "mid_sweep_cancel_verify_scrub_rebuild_frees_range_locks_for_overlapping_writers",
    );
    let seed = _seed.get();
    let data_lens = [10 * GRANULE, 10 * GRANULE, 10 * GRANULE];
    let n_parity = 2u32;
    let pc = pcover(&data_lens, GRANULE);
    let params = RigParams::new(GRANULE, REGION, UUID);
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng = substream(seed, "cancel-locks");

    let mut rig = drive(&mut ex, async move {
        SimRig::build(seed, &data_lens, n_parity, params).await
    })
    .unwrap();
    let mut shadow = populate_and_settle(&mut ex, &rig.core, &data_lens, GRANULE, &mut rng);

    // --- 1. cancel_verify racing active writers ---
    {
        let bg_pay = make_buf(GRANULE as usize, &mut rng).as_slice().to_vec();
        let wres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let c = rig.core.clone();
            let wres = wres.clone();
            let p = bg_pay.clone();
            ex.spawn(async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                let out = c
                    .write(0, 3 * GRANULE, &buf)
                    .await
                    .map_err(|e| e.to_string());
                *wres.borrow_mut() = Some(out);
            });
        }
        let cres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
        {
            let c = rig.core.clone();
            let cres = cres.clone();
            ex.spawn(async move {
                let out = async {
                    let r1 = c.verify_step(2).await.map_err(|e| e.to_string())?;
                    assert!(!r1.progress.done && r1.progress.cursor == 2);
                    yield_now().await;
                    let r2 = c.verify_step(2).await.map_err(|e| e.to_string())?;
                    assert!(!r2.progress.done && r2.progress.cursor == 4);
                    let rep = c.cancel_verify().expect("active verify cancelled");
                    assert!(rep.aborted && !rep.progress.done && rep.progress.cursor == 4);
                    assert!(c.verify_report().is_none() && c.cancel_verify().is_none());
                    Ok::<u64, String>(rep.progress.cursor)
                }
                .await;
                *cres.borrow_mut() = Some(out);
            });
        }
        let (wc, cc) = (wres.clone(), cres.clone());
        assert!(matches!(
            ex.run_until(
                move || wc.borrow().is_some() && cc.borrow().is_some(),
                10_000_000
            ),
            RunOutcome::PredicateMet
        ));
        wres.borrow_mut().take().unwrap().unwrap();
        let cursor = cres.borrow_mut().take().unwrap().unwrap();
        shadow[0][3 * GRANULE as usize..4 * GRANULE as usize].copy_from_slice(&bg_pay);

        assert_overlapping_writers_free_at_granule(
            &mut ex,
            &rig.core,
            &mut shadow,
            cursor,
            None,
            &mut rng,
            "cancel_verify",
        );

        // Fresh verify starts cleanly from cursor 0 and finishes clean.
        let c = rig.core.clone();
        let rep = drive(&mut ex, async move { c.verify_step(100).await }).unwrap();
        assert!(rep.progress.done && !rep.aborted && rep.mismatched_granules == 0);
    }

    // --- 2. cancel_scrub racing active writers ---
    {
        let bg_pay = make_buf(GRANULE as usize, &mut rng).as_slice().to_vec();
        let wres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let c = rig.core.clone();
            let wres = wres.clone();
            let p = bg_pay.clone();
            ex.spawn(async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                let out = c
                    .write(1, 5 * GRANULE, &buf)
                    .await
                    .map_err(|e| e.to_string());
                *wres.borrow_mut() = Some(out);
            });
        }
        let cres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
        {
            let c = rig.core.clone();
            let cres = cres.clone();
            ex.spawn(async move {
                let out = async {
                    let r1 = c.scrub_step(3).await.map_err(|e| e.to_string())?;
                    assert!(
                        !r1.progress.done && r1.progress.cursor == 3 && r1.repaired_parity == 0
                    );
                    yield_now().await;
                    let r2 = c.scrub_step(2).await.map_err(|e| e.to_string())?;
                    assert!(
                        !r2.progress.done && r2.progress.cursor == 5 && r2.repaired_parity == 0
                    );
                    let rep = c.cancel_scrub().expect("active scrub cancelled");
                    assert!(rep.aborted && !rep.progress.done && rep.progress.cursor == 5);
                    assert!(c.scrub_report().is_none() && c.cancel_scrub().is_none());
                    Ok::<u64, String>(rep.progress.cursor)
                }
                .await;
                *cres.borrow_mut() = Some(out);
            });
        }
        let (wc, cc) = (wres.clone(), cres.clone());
        assert!(matches!(
            ex.run_until(
                move || wc.borrow().is_some() && cc.borrow().is_some(),
                10_000_000
            ),
            RunOutcome::PredicateMet
        ));
        wres.borrow_mut().take().unwrap().unwrap();
        let cursor = cres.borrow_mut().take().unwrap().unwrap();
        shadow[1][5 * GRANULE as usize..6 * GRANULE as usize].copy_from_slice(&bg_pay);

        assert_overlapping_writers_free_at_granule(
            &mut ex,
            &rig.core,
            &mut shadow,
            cursor,
            None,
            &mut rng,
            "cancel_scrub",
        );

        // Fresh scrub starts cleanly from cursor 0 and finishes clean.
        let c = rig.core.clone();
        let rep = drive(&mut ex, async move { c.scrub_step(100).await }).unwrap();
        assert!(rep.progress.done && !rep.aborted && rep.repaired_parity == 0);
    }

    // --- 3 & 4. cancel_rebuild for Data(1) and Parity(0) racing active writers ---
    for target in [DiskRef::Data(1), DiskRef::Parity(0)] {
        rig.core.fail_disk(target);
        let failed_before = rig.core.stats().disks_failed;
        match target {
            DiskRef::Data(i) => {
                let sp = SimDev::new(data_lens[i as usize], substream(seed, "crb-d1-tmp"));
                rig.core.replace_disk(target, sp, None).unwrap();
            }
            DiskRef::Parity(_) => {
                let sp = SimDev::new(parity_dev_len(pc, REGION), substream(seed, "crb-p0-tmp"));
                let sp_int = SimDev::new(
                    intent_dev_len(pc, REGION),
                    substream(seed, "crb-p0-tmp-int"),
                );
                let sp_cl = sp_int.clone();
                let ilog = drive(&mut ex, async move {
                    create_intent(&sp_cl, REGION, pc, UUID, true).await
                })
                .unwrap();
                rig.core.replace_disk(target, sp, Some(ilog)).unwrap();
            }
        }
        assert_eq!(health_for(&rig.core, target), DiskHealth::Rebuilding);

        let bg_v = if target == DiskRef::Data(1) { 0 } else { 2 };
        let bg_pay = make_buf(GRANULE as usize, &mut rng).as_slice().to_vec();
        let wres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let c = rig.core.clone();
            let wres = wres.clone();
            let p = bg_pay.clone();
            ex.spawn(async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                let out = c
                    .write(bg_v, 4 * GRANULE, &buf)
                    .await
                    .map_err(|e| e.to_string());
                *wres.borrow_mut() = Some(out);
            });
        }
        let cres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
        {
            let c = rig.core.clone();
            let cres = cres.clone();
            ex.spawn(async move {
                let out = async {
                    let r1 = c.rebuild_step(2).await.map_err(|e| e.to_string())?;
                    assert!(!r1.progress.done && r1.progress.cursor == 2);
                    yield_now().await;
                    let r2 = c.rebuild_step(2).await.map_err(|e| e.to_string())?;
                    assert!(!r2.progress.done && r2.progress.cursor == 4);
                    let rep = c.cancel_rebuild().expect("active rebuild cancelled");
                    assert_eq!(rep.target, target);
                    assert!(!rep.progress.done && rep.progress.cursor == 4);
                    assert!(c.rebuild_report().is_none() && c.cancel_rebuild().is_none());
                    Ok::<u64, String>(rep.progress.cursor)
                }
                .await;
                *cres.borrow_mut() = Some(out);
            });
        }
        let (wc, cc) = (wres.clone(), cres.clone());
        assert!(matches!(
            ex.run_until(
                move || wc.borrow().is_some() && cc.borrow().is_some(),
                10_000_000
            ),
            RunOutcome::PredicateMet
        ));
        wres.borrow_mut().take().unwrap().unwrap();
        let cursor = cres.borrow_mut().take().unwrap().unwrap();
        shadow[bg_v][4 * GRANULE as usize..5 * GRANULE as usize].copy_from_slice(&bg_pay);

        assert_eq!(health_for(&rig.core, target), DiskHealth::Failed);
        assert_eq!(rig.core.stats().disks_failed, failed_before);

        let exclude = match target {
            DiskRef::Data(i) => Some(i as usize),
            DiskRef::Parity(_) => None,
        };
        assert_overlapping_writers_free_at_granule(
            &mut ex,
            &rig.core,
            &mut shadow,
            cursor,
            exclude,
            &mut rng,
            &format!("cancel_rebuild({target:?})"),
        );

        // Install final spare and rebuild to completion cleanly.
        match target {
            DiskRef::Data(i) => {
                let sp = SimDev::new(data_lens[i as usize], substream(seed, "crb-d1-final"));
                rig.core.replace_disk(target, sp.clone(), None).unwrap();
                rig.data[i as usize] = sp;
            }
            DiskRef::Parity(j) => {
                let sp = SimDev::new(parity_dev_len(pc, REGION), substream(seed, "crb-p0-final"));
                let sp_int = SimDev::new(
                    intent_dev_len(pc, REGION),
                    substream(seed, "crb-p0-final-int"),
                );
                let sp_cl = sp_int.clone();
                let ilog = drive(&mut ex, async move {
                    create_intent(&sp_cl, REGION, pc, UUID, true).await
                })
                .unwrap();
                rig.core
                    .replace_disk(target, sp.clone(), Some(ilog))
                    .unwrap();
                rig.parity[j as usize] = sp;
                rig.intents[j as usize] = sp_int;
            }
        }
        {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move { c.rebuild_step(100).await }).unwrap();
            assert!(rep.progress.done);
        }
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        assert_eq!(health_for(&rig.core, target), DiskHealth::Healthy);
    }

    check_parity(&rig.data, &rig.parity, &data_lens, n_parity, GRANULE, None).unwrap();
    let c = rig.core.clone();
    drive(&mut ex, async move {
        verify_all(&c, &data_lens, &shadow, GRANULE).await
    })
    .unwrap();
}

// ============================================================================
// 4. Direct edge test: 2-crash replace_disk_at_cursor resume (Data + Parity)
// ============================================================================

#[test]
fn two_crash_checkpointed_rebuild_resume_data_and_parity_matches_oracle() {
    let _seed =
        sim_test_seed("two_crash_checkpointed_rebuild_resume_data_and_parity_matches_oracle");
    // --- Case A: Ragged mixed-AU 3D+2P array, Data(1) 2-crash checkpoint resume ---
    {
        let seed = _seed.derived(0);
        // Mixed atomic units (512 on Data(0)/Parity(1), 4096 on Data(1)/Data(2)/Parity(0))
        // and ragged partial final granule on Data(1) (9.5 granules = 76 KiB -> 10 granules).
        let data_lens = [12 * GRANULE, 9 * GRANULE + 4096, 8 * GRANULE];
        let data_au = [512u32, 4096, 4096];
        let parity_au = [4096u32, 512];
        let n_parity = 2u32;
        let pc = pcover(&data_lens, GRANULE);
        let plen = parity_dev_len(pc, REGION);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, "2crash-data");

        let build_mixed = |ex: &mut SimExecutor,
                           data: Vec<SimDev>,
                           parity: Vec<SimDev>,
                           intent_devs: Vec<SimDev>,
                           fresh: bool|
         -> SimRig {
            let layout = ArrayLayout::new(GRANULE, REGION, 3, n_parity).unwrap();
            let mut intents = Vec::with_capacity(2);
            for idev in &intent_devs {
                let i_cl = idev.clone();
                let ilog = drive(ex, async move {
                    if fresh {
                        create_intent(&i_cl, REGION, pc, UUID, false).await
                    } else {
                        open_or_recreate_intent(&i_cl, REGION, pc, UUID).await
                    }
                })
                .unwrap();
                intents.push(ilog);
            }
            let core = open_sim_core(layout, data.clone(), parity.clone(), intents).unwrap();
            SimRig {
                core,
                data,
                parity,
                intents: intent_devs,
            }
        };

        let init_data: Vec<SimDev> = data_lens
            .iter()
            .enumerate()
            .map(|(i, &l)| {
                SimDev::with_atomic_unit(l, data_au[i], substream(seed, &format!("2cd-d{i}")))
            })
            .collect();
        let init_parity: Vec<SimDev> = (0..2usize)
            .map(|j| {
                SimDev::with_atomic_unit(plen, parity_au[j], substream(seed, &format!("2cd-p{j}")))
            })
            .collect();
        let ilen = ferraid_sim::testkit::intent_dev_len(pc, REGION);
        let init_intents: Vec<SimDev> = (0..2usize)
            .map(|j| SimDev::new(ilen, substream(seed, &format!("2cd-i{j}"))))
            .collect();
        let mut rig = build_mixed(&mut ex, init_data, init_parity, init_intents, true);
        let mut shadow = populate_and_settle(&mut ex, &rig.core, &data_lens, GRANULE, &mut rng);

        let target = DiskRef::Data(1);
        let total = data_lens[1].div_ceil(GRANULE); // 10 granules (last is 4 KiB partial)
        assert_eq!(total, 10);
        let ckpt1 = 3u64;
        let ckpt2 = 7u64;

        rig.data[1].kill();
        rig.core.fail_disk(target);

        let spare =
            SimDev::with_atomic_unit(data_lens[1], data_au[1], substream(seed, "2cd-spare"));
        rig.core.replace_disk(target, spare.clone(), None).unwrap();
        rig.data[1] = spare.clone();

        // --- Leg 1: rebuild 0..ckpt1, live write on Data(0), flush spare, persist cursor_1 ---
        {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move { c.rebuild_step(ckpt1).await }).unwrap();
            assert_eq!(rep.progress.cursor, ckpt1);
            assert!(!rep.progress.done);
        }
        {
            let pay = make_buf(4096, &mut rng);
            let off = 4 * GRANULE;
            shadow[0][off as usize..off as usize + 4096].copy_from_slice(pay.as_slice());
            let c = rig.core.clone();
            drive(&mut ex, async move {
                c.write(0, off, &pay).await.unwrap();
                c.flush(0).await.unwrap();
            });
        }
        {
            let sp = spare.clone();
            drive(&mut ex, async move { sp.flush().await }).unwrap();
        }
        assert_eq!(spare.volatile_sector_count(), 0);
        let state1 = RebuildState {
            array_guid: ferraid_core::meta::PoolGuid::from_bytes(UUID).unwrap(),
            member_role: MemberRole::Data,
            clean_pause: false,
            old_part_uuid: ferraid_core::meta::PayloadPartUuid::from_bytes([0x11; 16]).unwrap(),
            new_part_uuid: ferraid_core::meta::PayloadPartUuid::from_bytes([0x22; 16]).unwrap(),
            new_meta_part_uuid: None,
            new_intent_part_uuid: None,
            cursor_granule: ckpt1,
            parity_epoch: 0,
        };
        let dec1 = RebuildState::decode_page(&state1.encode_page()).unwrap();
        let cursor_1: u64 =
            match compute_resume_plan(&dec1, MemberRole::Data, true, 0, None, REGION / GRANULE) {
                RebuildResumeDecision::ResumeAt(c) => c,
                other => panic!("expected ResumeAt({ckpt1}), got {other:?}"),
            };
        assert_eq!(cursor_1, ckpt1);

        // Advance 2 unflushed granules past cursor_1, then POWER CUT #1!
        {
            let c = rig.core.clone();
            let extra = drive(&mut ex, async move { c.rebuild_step(2).await }).unwrap();
            assert_eq!(extra.progress.cursor, ckpt1 + 2);
            assert!(!extra.progress.done);
        }
        for d in rig.data.iter().chain(&rig.parity).chain(&rig.intents) {
            d.power_cut();
        }
        spare.power_cut_deterministic(|_| false);

        // Reopen #1 + mark_absent + recover + OOB check + resume at cursor_1!
        rig = build_mixed(
            &mut ex,
            rig.data.clone(),
            rig.parity.clone(),
            rig.intents.clone(),
            false,
        );
        rig.core.mark_absent(target);
        {
            let c = rig.core.clone();
            let rec = drive(&mut ex, async move { c.recover().await }).unwrap();
            assert_eq!(rec.unrecoverable_granules, 0);
        }
        {
            let err = rig
                .core
                .replace_disk_at_cursor(target, spare.clone(), None, total + 1)
                .unwrap_err();
            assert!(matches!(err, ArrayError::Geometry(_)));
            assert_eq!(health_for(&rig.core, target), DiskHealth::Absent);
        }
        rig.core
            .replace_disk_at_cursor(target, spare.clone(), None, cursor_1)
            .unwrap();
        assert_eq!(rig.core.rebuild_report().unwrap().progress.cursor, cursor_1);

        // --- Leg 2: rebuild cursor_1..ckpt2, live write on Data(2), flush spare, persist cursor_2 ---
        {
            let c = rig.core.clone();
            let rep = drive(
                &mut ex,
                async move { c.rebuild_step(ckpt2 - cursor_1).await },
            )
            .unwrap();
            assert_eq!(rep.progress.cursor, ckpt2);
            assert!(!rep.progress.done);
        }
        {
            let pay = make_buf(4096, &mut rng);
            let off = 2 * GRANULE;
            shadow[2][off as usize..off as usize + 4096].copy_from_slice(pay.as_slice());
            let c = rig.core.clone();
            drive(&mut ex, async move {
                c.write(2, off, &pay).await.unwrap();
                c.flush(2).await.unwrap();
            });
        }
        {
            let sp = spare.clone();
            drive(&mut ex, async move { sp.flush().await }).unwrap();
        }
        assert_eq!(spare.volatile_sector_count(), 0);
        let state2 = RebuildState {
            cursor_granule: ckpt2,
            ..state1
        };
        let dec2 = RebuildState::decode_page(&state2.encode_page()).unwrap();
        let cursor_2: u64 =
            match compute_resume_plan(&dec2, MemberRole::Data, true, 0, None, REGION / GRANULE) {
                RebuildResumeDecision::ResumeAt(c) => c,
                other => panic!("expected ResumeAt({ckpt2}), got {other:?}"),
            };
        assert_eq!(cursor_2, ckpt2);

        // Advance 1 unflushed granule past cursor_2, then POWER CUT #2 (reordered)!
        {
            let c = rig.core.clone();
            let extra = drive(&mut ex, async move { c.rebuild_step(1).await }).unwrap();
            assert_eq!(extra.progress.cursor, ckpt2 + 1);
            assert!(!extra.progress.done);
        }
        for d in rig.data.iter().chain(&rig.parity).chain(&rig.intents) {
            d.power_cut_reordered(&mut rng);
        }

        // Reopen #2 + mark_absent + recover + resume at cursor_2!
        rig = build_mixed(
            &mut ex,
            rig.data.clone(),
            rig.parity.clone(),
            rig.intents.clone(),
            false,
        );
        rig.core.mark_absent(target);
        {
            let c = rig.core.clone();
            let rec = drive(&mut ex, async move { c.recover().await }).unwrap();
            assert_eq!(rec.unrecoverable_granules, 0);
        }
        rig.core
            .replace_disk_at_cursor(target, spare.clone(), None, cursor_2)
            .unwrap();
        assert_eq!(rig.core.rebuild_report().unwrap().progress.cursor, cursor_2);

        // --- Leg 3: finish cursor_2..total racing concurrent writers on Data(0) & Data(2) ---
        let writes_before = metrics_for(&rig.core, target).dev_writes;
        let pay0 = make_buf(4096, &mut rng).as_slice().to_vec();
        let pay2 = make_buf(4096, &mut rng).as_slice().to_vec();
        let wres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let c = rig.core.clone();
            let wres = wres.clone();
            let p0 = pay0.clone();
            let p2 = pay2.clone();
            ex.spawn(async move {
                let out = async {
                    let mut b0 = AlignedBuf::new(p0.len());
                    b0.as_mut_slice().copy_from_slice(&p0);
                    c.write(0, 8 * GRANULE, &b0)
                        .await
                        .map_err(|e| e.to_string())?;
                    let mut b2 = AlignedBuf::new(p2.len());
                    b2.as_mut_slice().copy_from_slice(&p2);
                    c.write(2, 6 * GRANULE, &b2)
                        .await
                        .map_err(|e| e.to_string())?;
                    Ok::<(), String>(())
                }
                .await;
                *wres.borrow_mut() = Some(out);
            });
        }
        let rres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let c = rig.core.clone();
            let rres = rres.clone();
            ex.spawn(async move {
                let out = loop {
                    match c.rebuild_step(1).await {
                        Ok(p) if p.progress.done => break Ok(()),
                        Ok(_) => yield_now().await,
                        Err(e) => break Err(e.to_string()),
                    }
                };
                *rres.borrow_mut() = Some(out);
            });
        }
        let (wc, rc) = (wres.clone(), rres.clone());
        assert!(matches!(
            ex.run_until(
                move || wc.borrow().is_some() && rc.borrow().is_some(),
                10_000_000
            ),
            RunOutcome::PredicateMet
        ));
        wres.borrow_mut().take().unwrap().unwrap();
        rres.borrow_mut().take().unwrap().unwrap();
        shadow[0][8 * GRANULE as usize..8 * GRANULE as usize + 4096].copy_from_slice(&pay0);
        shadow[2][6 * GRANULE as usize..6 * GRANULE as usize + 4096].copy_from_slice(&pay2);

        let writes_after = metrics_for(&rig.core, target).dev_writes;
        assert_eq!(
            writes_after - writes_before,
            total - cursor_2,
            "Leg 3 must write only the remaining granules cursor_2..total"
        );
        assert_eq!(health_for(&rig.core, target), DiskHealth::Healthy);
        assert!(rig.core.rebuild_report().is_none());

        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        check_parity(&rig.data, &rig.parity, &data_lens, n_parity, GRANULE, None).unwrap();
        let c = rig.core.clone();
        drive(&mut ex, async move {
            verify_all(&c, &data_lens, &shadow, GRANULE).await
        })
        .unwrap();
    }

    // --- Case B: Parity(0) 2-crash checkpoint resume on BOTH P = 2 (RS) and P = 1 (XOR) ---
    for (idx, n_parity) in [2u32, 1u32].into_iter().enumerate() {
        let seed = _seed.derived(1 + idx as u64);
        let data_lens = [10 * GRANULE + 2048, 7 * GRANULE, 6 * GRANULE];
        let pc = pcover(&data_lens, GRANULE);
        let total = pc.div_ceil(GRANULE); // 11 granules (partial final granule)
        let ckpt1 = 4u64;
        let ckpt2 = 8u64;
        let params = RigParams::new(GRANULE, REGION, UUID);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, &format!("2crash-par-p{n_parity}"));

        let mut rig = drive(&mut ex, async move {
            SimRig::build(seed, &data_lens, n_parity, params).await
        })
        .unwrap();
        let mut shadow = populate_and_settle(&mut ex, &rig.core, &data_lens, GRANULE, &mut rng);

        let target = DiskRef::Parity(0);
        rig.parity[0].kill();
        rig.core.fail_disk(target);

        let spare_p = SimDev::new(
            parity_dev_len(pc, REGION),
            substream(seed, &format!("2cp-spare-p{n_parity}")),
        );
        let spare_int = SimDev::new(
            intent_dev_len(pc, REGION),
            substream(seed, &format!("2cp-spare-int-p{n_parity}")),
        );
        {
            let sp = spare_int.clone();
            let ilog = drive(&mut ex, async move {
                create_intent(&sp, REGION, pc, UUID, true).await
            })
            .unwrap();
            rig.core
                .replace_disk(target, spare_p.clone(), Some(ilog))
                .unwrap();
        }
        rig.parity[0] = spare_p.clone();
        rig.intents[0] = spare_int.clone();

        let reopen_degraded_p0 = |ex: &mut SimExecutor,
                                  data: Vec<SimDev>,
                                  parity: Vec<SimDev>,
                                  intent_devs: Vec<SimDev>| {
            let layout = ArrayLayout::new(GRANULE, REGION, 3, n_parity).unwrap();
            let d_inits = data_inits(data.clone());
            let mut p_inits = Vec::with_capacity(n_parity as usize);
            p_inits.push(ParityMemberInit::Failed {
                kind: ParityKind::P,
                len_bytes: parity[0].len_bytes(),
                io_align: parity[0].io_align(),
            });
            for (idx, (pdev, idev)) in parity[1..].iter().zip(intent_devs[1..].iter()).enumerate() {
                let i_cl = idev.clone();
                let ilog = drive(ex, async move {
                    open_or_recreate_intent(&i_cl, REGION, pc, UUID).await
                })
                .unwrap();
                p_inits.push(ParityMemberInit::Healthy {
                    kind: ParityKind::try_from((idx + 1) as u8).unwrap(),
                    dev: pdev.clone(),
                    intent: ilog,
                });
            }
            let io_align = max_io_align(&d_inits, &p_inits);
            let core = ArrayCore::new(layout, io_align, d_inits, p_inits).unwrap();
            SimRig {
                core,
                data,
                parity,
                intents: intent_devs,
            }
        };

        // --- Leg 1: rebuild 0..ckpt1, live flushed write, flush spare, unflushed step, Power Cut #1 ---
        {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move { c.rebuild_step(ckpt1).await }).unwrap();
            assert_eq!(rep.progress.cursor, ckpt1);
            assert!(!rep.progress.done);
        }
        {
            // Live write inside ALREADY-rebuilt range (< ckpt1) flushed through Rebuilding parity!
            let pay = make_buf(4096, &mut rng);
            let off = GRANULE;
            shadow[0][off as usize..off as usize + 4096].copy_from_slice(pay.as_slice());
            let c = rig.core.clone();
            drive(&mut ex, async move {
                c.write(0, off, &pay).await.unwrap();
                c.flush(0).await.unwrap();
            });
        }
        {
            let sp = spare_p.clone();
            drive(&mut ex, async move { sp.flush().await }).unwrap();
        }
        {
            let c = rig.core.clone();
            let _ = drive(&mut ex, async move { c.rebuild_step(1).await }).unwrap();
        }
        power_cut_all(&rig);

        // Reopen #1 degraded + recover + resume at ckpt1!
        rig = reopen_degraded_p0(
            &mut ex,
            rig.data.clone(),
            rig.parity.clone(),
            rig.intents.clone(),
        );
        assert_eq!(health_for(&rig.core, target), DiskHealth::Failed);
        {
            let c = rig.core.clone();
            let rec = drive(&mut ex, async move { c.recover().await }).unwrap();
            assert_eq!(rec.unrecoverable_granules, 0);
        }
        {
            let sp = spare_int.clone();
            let ilog = drive(&mut ex, async move {
                create_intent(&sp, REGION, pc, UUID, true).await
            })
            .unwrap();
            rig.core
                .replace_disk_at_cursor(target, spare_p.clone(), Some(ilog), ckpt1)
                .unwrap();
        }

        // --- Leg 2: rebuild ckpt1..ckpt2, live flushed write, flush spare, unflushed step, Power Cut #2 ---
        {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move { c.rebuild_step(ckpt2 - ckpt1).await }).unwrap();
            assert_eq!(rep.progress.cursor, ckpt2);
            assert!(!rep.progress.done);
        }
        {
            let pay = make_buf(4096, &mut rng);
            let off = 5 * GRANULE;
            shadow[1][off as usize..off as usize + 4096].copy_from_slice(pay.as_slice());
            let c = rig.core.clone();
            drive(&mut ex, async move {
                c.write(1, off, &pay).await.unwrap();
                c.flush(1).await.unwrap();
            });
        }
        {
            let sp = spare_p.clone();
            drive(&mut ex, async move { sp.flush().await }).unwrap();
        }
        {
            let c = rig.core.clone();
            let _ = drive(&mut ex, async move { c.rebuild_step(1).await }).unwrap();
        }
        for d in rig.data.iter().chain(&rig.parity).chain(&rig.intents) {
            d.power_cut_reordered(&mut rng);
        }

        // Reopen #2 degraded + recover + resume at ckpt2 to completion!
        rig = reopen_degraded_p0(
            &mut ex,
            rig.data.clone(),
            rig.parity.clone(),
            rig.intents.clone(),
        );
        assert_eq!(health_for(&rig.core, target), DiskHealth::Failed);
        {
            let c = rig.core.clone();
            let rec = drive(&mut ex, async move { c.recover().await }).unwrap();
            assert_eq!(rec.unrecoverable_granules, 0);
        }
        {
            let sp = spare_int.clone();
            let ilog = drive(&mut ex, async move {
                create_intent(&sp, REGION, pc, UUID, true).await
            })
            .unwrap();
            rig.core
                .replace_disk_at_cursor(target, spare_p.clone(), Some(ilog), ckpt2)
                .unwrap();
        }
        let writes_before = metrics_for(&rig.core, target).dev_writes;
        {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move {
                loop {
                    let r = c.rebuild_step(2).await.unwrap();
                    if r.progress.done {
                        return r;
                    }
                }
            });
            assert_eq!(rep.progress.cursor, total);
        }
        let writes_after = metrics_for(&rig.core, target).dev_writes;
        assert_eq!(
            writes_after - writes_before,
            total - ckpt2,
            "P={n_parity}: Leg 3 must only write remaining granules ckpt2..total"
        );
        assert_eq!(health_for(&rig.core, target), DiskHealth::Healthy);
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        check_parity(&rig.data, &rig.parity, &data_lens, n_parity, GRANULE, None).unwrap();
        let c = rig.core.clone();
        drive(&mut ex, async move {
            verify_all(&c, &data_lens, &shadow, GRANULE).await
        })
        .unwrap();
    }
}
