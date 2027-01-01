//! Deterministic chaos and edge tests for:
//! Multi-seed `FuzzProfile::Standard` sweeps live in `tests/sim_soak.rs`.
//! 1. Read-only `verify_step` racing concurrent writers on both clean parity
//!    (`mismatched_bytes == 0`) and silently corrupted parity
//!    (`mismatched_bytes > 0`, asserting zero disk/intent writes and
//!    byte-identical durable snapshots).
//! 2. Cooperative mid-sweep cancellation (`cancel_verify`, `cancel_scrub`,
//!    `cancel_rebuild` for both data and parity) alongside active writers,
//!    immediately followed by overlapping multi-chunk writers at the exact
//!    cancelled offsets verifying zero `RangeLockTable` stripe-lock leaks.
//! 3. Two-crash `cursor_bytes` checkpointed rebuild resume via
//!    `replace_disk_at_cursor` for both ragged mixed-AU data targets and
//!    `P = 2` / `P = 1` parity targets against shadow and durable codeword
//!    oracles.

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth, OpKind, ParityMemberInit};
use ferraid_core::blockdev::{AlignedBuf, BlockDev, MaybeFilled};
use ferraid_core::checkpoints::{
    DecodedTaskCheckpoints, ResumeDecision, TaskCheckpoint, TaskCheckpoints, TaskKind,
    compute_resume_plan,
};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::MemberRole;
use ferraid_core::meta::MemberState;
use ferraid_core::parity::ParityKind;
use ferraid_sim::exec::yield_now;
use ferraid_sim::testkit::{
    RigParams, SimRig, check_parity, create_intent, data_inits, drive, health_for, intent_dev_len,
    make_buf, max_io_align, metrics_for, open_or_recreate_intent, open_sim_core, parity_dev_len,
    pcover, power_cut_all, verify_all,
};
use ferraid_sim::{RunOutcome, SimDev, SimExecutor, sim_test_seed, substream};
use rand_chacha::ChaCha8Rng;

const CHUNK: u64 = 8 * 1024;
const REGION: u64 = 32 * 1024;
const UUID: [u8; 16] = [0xC7; 16];

type TaskSlot<T> = Rc<RefCell<Option<Result<T, String>>>>;

fn populate_and_settle(
    ex: &mut SimExecutor,
    core: &Rc<ArrayCore<SimDev>>,
    data_lens: &[u64],
    step: u64,
    rng: &mut ChaCha8Rng,
) -> Vec<Vec<u8>> {
    let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();
    for (v, &vlen) in data_lens.iter().enumerate() {
        let mut off = 0u64;
        while off < vlen {
            let chunk = step.min(vlen - off) as usize;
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
        // Ragged geometry with a partial final tail on Data(0) (84 KiB).
        let data_lens = [10 * CHUNK + 4096, 8 * CHUNK, 6 * CHUNK + 2048];
        let total_bytes = pcover(&data_lens, 512);
        assert_eq!(total_bytes, 10 * CHUNK + 4096);

        let params = RigParams::new(REGION, UUID);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, label);
        let rig = drive(&mut ex, async move {
            SimRig::build(seed, &data_lens, n_parity, params).await
        })
        .unwrap();
        let mut shadow = populate_and_settle(&mut ex, &rig.core, &data_lens, CHUNK, &mut rng);

        // --- Part A: Clean parity racing 3 concurrent disjoint-lane writer tasks ---
        // Include multi-chunk wide lanes crossing chunk & region boundaries, plus
        // distinct vdevs contending on the same stripes!
        let mut lanes: Vec<(usize, u64, Vec<u8>)> = vec![
            (
                0,
                0,
                make_buf((CHUNK * 3 / 2) as usize, &mut rng)
                    .as_slice()
                    .to_vec(),
            ),
            (
                1,
                0,
                make_buf((CHUNK * 2) as usize, &mut rng).as_slice().to_vec(),
            ),
            (
                2,
                CHUNK,
                make_buf((CHUNK * 3 / 2) as usize, &mut rng)
                    .as_slice()
                    .to_vec(),
            ),
            // Cross region boundary (region = 32 KiB)
            (
                0,
                3 * CHUNK + 2048,
                make_buf((CHUNK * 2) as usize, &mut rng).as_slice().to_vec(),
            ),
            (
                1,
                3 * CHUNK,
                make_buf((CHUNK * 2) as usize, &mut rng).as_slice().to_vec(),
            ),
            // Touch partial final tail on Data(0) and Data(2)
            (0, 10 * CHUNK, make_buf(4096, &mut rng).as_slice().to_vec()),
            (2, 6 * CHUNK, make_buf(2048, &mut rng).as_slice().to_vec()),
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
                    match core.verify_step(CHUNK).await {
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
            clean_rep.mismatched_bytes, 0,
            "{label}: clean verify saw mismatch"
        );
        assert_eq!(clean_rep.clean_bytes, total_bytes);
        assert!(rig.core.verify_report().is_none());

        for (v, off, pay) in lanes.drain(..) {
            shadow[v][off as usize..off as usize + pay.len()].copy_from_slice(&pay);
        }
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        check_parity(&rig.data, &rig.parity, &data_lens, n_parity, None).unwrap();

        // --- Part B: Silent parity bit flips (including partial final tail!) ---
        // Corrupt chunk 2 on Parity(0) and partial final tail at 10*CHUNK on last parity disk.
        let p_last = (n_parity - 1) as usize;
        rig.parity[0].corrupt_durable(2 * CHUNK + 128, 64, &mut rng);
        rig.parity[p_last].corrupt_durable(10 * CHUNK + 64, 64, &mut rng);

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
                    let r = c.verify_step(CHUNK).await.unwrap();
                    if r.progress.done {
                        return r;
                    }
                }
            })
        };
        assert_eq!(
            corrupt_rep.mismatched_bytes,
            CHUNK + 4096,
            "{label}: {corrupt_rep:?}"
        );
        assert_eq!(corrupt_rep.clean_bytes, total_bytes - (CHUNK + 4096));
        assert_eq!(corrupt_rep.mismatches.items, vec![2 * CHUNK, 10 * CHUNK]);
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

        // Now race `verify_step(CHUNK)` against active writers on BOTH clean chunks
        // AND RMW on corrupted chunk 2 (GF linear RMW preserves the bit flip!),
        // while leaving corrupted partial final tail 10 untouched by writers!
        let g10_before =
            parity_snaps_before[p_last][10 * CHUNK as usize..10 * CHUNK as usize + 4096].to_vec();
        let race_lanes = Rc::new(vec![
            (0, 0, make_buf(4096, &mut rng).as_slice().to_vec()),
            (1, 2 * CHUNK, make_buf(4096, &mut rng).as_slice().to_vec()), // RMW on corrupted chunk 2
            (2, 4 * CHUNK, make_buf(4096, &mut rng).as_slice().to_vec()),
            (0, 7 * CHUNK, make_buf(4096, &mut rng).as_slice().to_vec()),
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
                    match core.verify_step(CHUNK).await {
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
        assert_eq!(
            race_rep.mismatched_bytes,
            CHUNK + 4096,
            "{label}: {race_rep:?}"
        );
        assert_eq!(race_rep.mismatches.items, vec![2 * CHUNK, 10 * CHUNK]);

        for (v, off, pay) in race_lanes.iter() {
            shadow[*v][*off as usize..*off as usize + pay.len()].copy_from_slice(pay);
        }
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        let g10_after = rig.parity[p_last].durable_snapshot()
            [10 * CHUNK as usize..10 * CHUNK as usize + 4096]
            .to_vec();
        assert_eq!(
            g10_after, g10_before,
            "{label}: racing verify_step modified untouched corrupted parity tail"
        );

        // Scrub now repairs both still-corrupted chunks cleanly.
        let scrub_rep = {
            let c = rig.core.clone();
            drive(&mut ex, async move {
                loop {
                    let r = c.scrub_step(CHUNK).await.unwrap();
                    if r.progress.done {
                        return r;
                    }
                }
            })
        };
        assert_eq!(scrub_rep.repaired_parity, 2);
        check_parity(&rig.data, &rig.parity, &data_lens, n_parity, None).unwrap();
        let c = rig.core.clone();
        let sh = shadow.clone();
        drive(
            &mut ex,
            async move { verify_all(&c, &data_lens, &sh).await },
        )
        .unwrap();
    }
}

// ============================================================================
// 3. Direct edge test: mid-sweep cancel_* + overlapping writers at cancelled offset
// ============================================================================

/// Helper: spawn overlapping concurrent writers across surviving vdevs hitting
/// exact chunks `k - 1`, `k`, and a multi-chunk range spanning `k - 1..=k + 1`
/// (verifying zero `RangeLockTable` stripe-lock leaks), then settle!
fn assert_overlapping_writers_free_at_offset(
    ex: &mut SimExecutor,
    core: &Rc<ArrayCore<SimDev>>,
    shadow: &mut [Vec<u8>],
    cancelled_cursor_bytes: u64,
    exclude_vdev: Option<usize>,
    rng: &mut ChaCha8Rng,
    what: &str,
) {
    let cancelled_idx = cancelled_cursor_bytes / CHUNK;
    let g_prev = cancelled_idx.saturating_sub(1);
    let g_cur = cancelled_idx;
    let survivors: Vec<usize> = (0..shadow.len())
        .filter(|&v| exclude_vdev != Some(v))
        .collect();
    assert!(survivors.len() >= 2, "{what}: need >= 2 surviving vdevs");
    let v0 = survivors[0];
    let v1 = survivors[1];

    // Two concurrent tasks writing DIFFERENT vdevs at the EXACT same offsets
    // (`g_prev`, `g_cur`, and wide `g_prev..=g_cur+1`), so they contend with
    // each other AND any leaked stripe lock on `g_prev` or `g_cur`!
    let p_prev = make_buf(CHUNK as usize, rng).as_slice().to_vec();
    let p_cur = make_buf(CHUNK as usize, rng).as_slice().to_vec();
    let p_wide = make_buf((CHUNK * 3) as usize, rng).as_slice().to_vec();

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
                c.write(v0, g_prev * CHUNK, &b1)
                    .await
                    .map_err(|e| format!("w0 g_prev: {e}"))?;
                let mut b2 = AlignedBuf::new(b.len());
                b2.as_mut_slice().copy_from_slice(&b);
                c.write(v0, g_cur * CHUNK, &b2)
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
                .write(v1, g_prev * CHUNK, &buf)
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
        "{what}: overlapping writers at cancelled chunks [{g_prev}, {g_cur}] stalled ({outcome:?}) — RangeLockTable leak!"
    );
    w0.borrow_mut().take().unwrap().unwrap();
    w1.borrow_mut().take().unwrap().unwrap();

    shadow[v0][g_prev as usize * CHUNK as usize..(g_prev as usize + 1) * CHUNK as usize]
        .copy_from_slice(&p_prev);
    shadow[v0][g_cur as usize * CHUNK as usize..(g_cur as usize + 1) * CHUNK as usize]
        .copy_from_slice(&p_cur);
    shadow[v1][g_prev as usize * CHUNK as usize..(g_prev as usize + 3) * CHUNK as usize]
        .copy_from_slice(&p_wide);

    // If a data disk is currently Failed after `cancel_rebuild`, also verify a
    // locked degraded read at `g_prev` and `g_cur` succeeds without hanging!
    if let Some(failed_v) = exclude_vdev {
        for g_idx in [g_prev, g_cur] {
            let off = g_idx * CHUNK;
            let c = core.clone();
            let got = drive(ex, async move {
                let mut buf = MaybeFilled::new_unfilled(CHUNK as usize);
                c.read(failed_v, off, &mut buf)
                    .await
                    .unwrap()
                    .as_slice()
                    .to_vec()
            });
            assert_eq!(
                got.as_slice(),
                &shadow[failed_v][off as usize..off as usize + CHUNK as usize],
                "{what}: degraded read at cancelled chunk {g_idx} diverged"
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
    let data_lens = [10 * CHUNK, 10 * CHUNK, 10 * CHUNK];
    let n_parity = 2u32;
    let pc = pcover(&data_lens, 512);
    let params = RigParams::new(REGION, UUID);
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng = substream(seed, "cancel-locks");

    let mut rig = drive(&mut ex, async move {
        SimRig::build(seed, &data_lens, n_parity, params).await
    })
    .unwrap();
    let mut shadow = populate_and_settle(&mut ex, &rig.core, &data_lens, CHUNK, &mut rng);

    // --- 1. cancel_verify racing active writers ---
    {
        let bg_pay = make_buf(CHUNK as usize, &mut rng).as_slice().to_vec();
        let wres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let c = rig.core.clone();
            let wres = wres.clone();
            let p = bg_pay.clone();
            ex.spawn(async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                let out = c.write(0, 3 * CHUNK, &buf).await.map_err(|e| e.to_string());
                *wres.borrow_mut() = Some(out);
            });
        }
        let cres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
        {
            let c = rig.core.clone();
            let cres = cres.clone();
            ex.spawn(async move {
                let out = async {
                    let r1 = c.verify_step(2 * CHUNK).await.map_err(|e| e.to_string())?;
                    assert!(!r1.progress.done && r1.progress.cursor == 2 * CHUNK);
                    yield_now().await;
                    let r2 = c.verify_step(2 * CHUNK).await.map_err(|e| e.to_string())?;
                    assert!(!r2.progress.done && r2.progress.cursor == 4 * CHUNK);
                    let rep = c.cancel_verify().expect("active verify cancelled");
                    assert!(rep.aborted && !rep.progress.done && rep.progress.cursor == 4 * CHUNK);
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
        shadow[0][3 * CHUNK as usize..4 * CHUNK as usize].copy_from_slice(&bg_pay);

        assert_overlapping_writers_free_at_offset(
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
        let rep = drive(&mut ex, async move { c.verify_step(100 * CHUNK).await }).unwrap();
        assert!(rep.progress.done && !rep.aborted && rep.mismatched_bytes == 0);
    }

    // --- 2. cancel_scrub racing active writers ---
    {
        let bg_pay = make_buf(CHUNK as usize, &mut rng).as_slice().to_vec();
        let wres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let c = rig.core.clone();
            let wres = wres.clone();
            let p = bg_pay.clone();
            ex.spawn(async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                let out = c.write(1, 5 * CHUNK, &buf).await.map_err(|e| e.to_string());
                *wres.borrow_mut() = Some(out);
            });
        }
        let cres: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
        {
            let c = rig.core.clone();
            let cres = cres.clone();
            ex.spawn(async move {
                let out = async {
                    let r1 = c.scrub_step(3 * CHUNK).await.map_err(|e| e.to_string())?;
                    assert!(
                        !r1.progress.done
                            && r1.progress.cursor == 3 * CHUNK
                            && r1.repaired_parity == 0
                    );
                    yield_now().await;
                    let r2 = c.scrub_step(2 * CHUNK).await.map_err(|e| e.to_string())?;
                    assert!(
                        !r2.progress.done
                            && r2.progress.cursor == 5 * CHUNK
                            && r2.repaired_parity == 0
                    );
                    let rep = c.cancel_scrub().expect("active scrub cancelled");
                    assert!(rep.aborted && !rep.progress.done && rep.progress.cursor == 5 * CHUNK);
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
        shadow[1][5 * CHUNK as usize..6 * CHUNK as usize].copy_from_slice(&bg_pay);

        assert_overlapping_writers_free_at_offset(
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
        let rep = drive(&mut ex, async move { c.scrub_step(100 * CHUNK).await }).unwrap();
        assert!(rep.progress.done && !rep.aborted && rep.repaired_parity == 0);
    }

    // --- 3 & 4. cancel_data_rebuild / cancel_parity_sync racing active writers ---
    for target in [DiskRef::Data(1), DiskRef::Parity(0)] {
        rig.core.fail_disk(target);
        let failed_before = rig.core.stats().disks_failed;
        match target {
            DiskRef::Data(i) => {
                let sp = SimDev::new(data_lens[i as usize], substream(seed, "crb-d1-tmp"));
                rig.core.replace_data_disk(i as usize, sp).unwrap();
                assert_eq!(health_for(&rig.core, target), DiskHealth::Rebuilding);
            }
            DiskRef::Parity(j) => {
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
                rig.core.replace_parity_disk(j as usize, sp, ilog).unwrap();
                assert_eq!(health_for(&rig.core, target), DiskHealth::Syncing);
            }
        }

        let bg_v = if target == DiskRef::Data(1) { 0 } else { 2 };
        let bg_pay = make_buf(CHUNK as usize, &mut rng).as_slice().to_vec();
        let wres: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
        {
            let c = rig.core.clone();
            let wres = wres.clone();
            let p = bg_pay.clone();
            ex.spawn(async move {
                let mut buf = AlignedBuf::new(p.len());
                buf.as_mut_slice().copy_from_slice(&p);
                let out = c
                    .write(bg_v, 4 * CHUNK, &buf)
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
                    match target {
                        DiskRef::Data(_) => {
                            let r1 = c
                                .data_rebuild_step(2 * CHUNK)
                                .await
                                .map_err(|e| e.to_string())?;
                            assert!(!r1.progress.done && r1.progress.cursor == 2 * CHUNK);
                            yield_now().await;
                            let r2 = c
                                .data_rebuild_step(2 * CHUNK)
                                .await
                                .map_err(|e| e.to_string())?;
                            assert!(!r2.progress.done && r2.progress.cursor == 4 * CHUNK);
                            let rep = c
                                .cancel_data_rebuild()
                                .expect("active data rebuild cancelled");
                            assert_eq!(rep.target, target);
                            assert!(!rep.progress.done && rep.progress.cursor == 4 * CHUNK);
                            assert!(
                                c.data_rebuild_report().is_none()
                                    && c.cancel_data_rebuild().is_none()
                            );
                            Ok::<u64, String>(rep.progress.cursor)
                        }
                        DiskRef::Parity(_) => {
                            let r1 = c
                                .parity_sync_step(2 * CHUNK)
                                .await
                                .map_err(|e| e.to_string())?;
                            assert!(!r1.progress.done && r1.progress.cursor == 2 * CHUNK);
                            yield_now().await;
                            let r2 = c
                                .parity_sync_step(2 * CHUNK)
                                .await
                                .map_err(|e| e.to_string())?;
                            assert!(!r2.progress.done && r2.progress.cursor == 4 * CHUNK);
                            let rep = c
                                .cancel_parity_sync()
                                .expect("active parity sync cancelled");
                            assert!(rep.includes_target(target));
                            assert!(!rep.progress.done && rep.progress.cursor == 4 * CHUNK);
                            assert!(
                                c.parity_sync_report().is_none()
                                    && c.cancel_parity_sync().is_none()
                            );
                            Ok::<u64, String>(rep.progress.cursor)
                        }
                    }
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
        shadow[bg_v][4 * CHUNK as usize..5 * CHUNK as usize].copy_from_slice(&bg_pay);

        assert_eq!(health_for(&rig.core, target), DiskHealth::Failed);
        assert_eq!(rig.core.stats().disks_failed, failed_before);

        let exclude = match target {
            DiskRef::Data(i) => Some(i as usize),
            DiskRef::Parity(_) => None,
        };
        assert_overlapping_writers_free_at_offset(
            &mut ex,
            &rig.core,
            &mut shadow,
            cursor,
            exclude,
            &mut rng,
            &format!("cancel_rebuild({target:?})"),
        );

        // Install final spare and rebuild/sync to completion cleanly.
        match target {
            DiskRef::Data(i) => {
                let sp = SimDev::new(data_lens[i as usize], substream(seed, "crb-d1-final"));
                rig.core.replace_data_disk(i as usize, sp.clone()).unwrap();
                rig.data[i as usize] = sp;
                let c = rig.core.clone();
                let rep = drive(
                    &mut ex,
                    async move { c.data_rebuild_step(100 * CHUNK).await },
                )
                .unwrap();
                assert!(rep.progress.done);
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
                    .replace_parity_disk(j as usize, sp.clone(), ilog)
                    .unwrap();
                rig.parity[j as usize] = sp;
                rig.intents[j as usize] = sp_int;
                let c = rig.core.clone();
                let rep = drive(
                    &mut ex,
                    async move { c.parity_sync_step(100 * CHUNK).await },
                )
                .unwrap();
                assert!(rep.progress.done);
            }
        }
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        assert_eq!(health_for(&rig.core, target), DiskHealth::Healthy);
    }

    check_parity(&rig.data, &rig.parity, &data_lens, n_parity, None).unwrap();
    let c = rig.core.clone();
    drive(
        &mut ex,
        async move { verify_all(&c, &data_lens, &shadow).await },
    )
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
        // and ragged partial final tail on Data(1) (76 KiB).
        let data_lens = [12 * CHUNK, 9 * CHUNK + 4096, 8 * CHUNK];
        let data_au = [512u32, 4096, 4096];
        let parity_au = [4096u32, 512];
        let n_parity = 2u32;
        let pc = pcover(&data_lens, 4096);
        let plen = parity_dev_len(pc, REGION);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, "2crash-data");

        let build_mixed = |ex: &mut SimExecutor,
                           data: Vec<SimDev>,
                           parity: Vec<SimDev>,
                           intent_devs: Vec<SimDev>,
                           fresh: bool|
         -> SimRig {
            let layout = ArrayLayout::new(REGION, 3, n_parity).unwrap();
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
        let mut shadow = populate_and_settle(&mut ex, &rig.core, &data_lens, CHUNK, &mut rng);

        let target = DiskRef::Data(1);
        let total = data_lens[1]; // 76 KiB (last 4 KiB partial)
        let ckpt1 = 3 * CHUNK;
        let ckpt2 = 7 * CHUNK;

        rig.data[1].kill();
        rig.core.fail_disk(target);

        let spare =
            SimDev::with_atomic_unit(data_lens[1], data_au[1], substream(seed, "2cd-spare"));
        rig.core.replace_data_disk(1, spare.clone()).unwrap();
        rig.data[1] = spare.clone();

        // --- Leg 1: rebuild 0..ckpt1, live write on Data(0), flush spare, persist cursor_1 ---
        {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move { c.data_rebuild_step(ckpt1).await }).unwrap();
            assert_eq!(rep.progress.cursor, ckpt1);
            assert!(!rep.progress.done);
        }
        {
            let pay = make_buf(4096, &mut rng);
            let off = 4 * CHUNK;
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
        let state1 = TaskCheckpoints {
            array_guid: ferraid_core::meta::PoolGuid::from_bytes(UUID).unwrap(),
            entries: vec![TaskCheckpoint {
                task_kind: TaskKind::RebuildData,
                clean_pause: false,
                phase: 0,
                old_part_uuid: ferraid_core::meta::PayloadPartUuid::from_bytes([0x11; 16]).unwrap(),
                new_part_uuid: ferraid_core::meta::PayloadPartUuid::from_bytes([0x22; 16]).unwrap(),
                new_meta_part_uuid: None,
                new_intent_part_uuid: None,
                cursor_bytes: ckpt1,
                parity_epoch: 0,
            }],
            last_sweep: None,
        };
        let dec1 = DecodedTaskCheckpoints::decode_slot(
            DecodedTaskCheckpoints {
                epoch: 1,
                state: state1.clone(),
            }
            .encode_slot()
            .unwrap()
            .as_slice(),
            None,
        )
        .unwrap()
        .state;

        // Advance 2 unflushed chunks past ckpt1, then POWER CUT #1!
        {
            let c = rig.core.clone();
            let extra =
                drive(&mut ex, async move { c.data_rebuild_step(2 * CHUNK).await }).unwrap();
            assert_eq!(extra.progress.cursor, ckpt1 + 2 * CHUNK);
            assert!(!extra.progress.done);
        }
        for d in rig.data.iter().chain(&rig.parity).chain(&rig.intents) {
            d.power_cut();
        }
        spare.power_cut_deterministic(|_| false);

        // Reopen #1 + mark_absent + compute fenced resume plan from pre-recovery dirty regions + recover + OOB check + resume!
        rig = build_mixed(
            &mut ex,
            rig.data.clone(),
            rig.parity.clone(),
            rig.intents.clone(),
            false,
        );
        rig.core.mark_absent(target);
        let dirty_1: Vec<u64> = rig.core.dirty_region_union().ones().collect();
        let (cursor_1, recompute_1) = match compute_resume_plan(
            &dec1.entries[0],
            MemberRole::Data,
            MemberState::Failed,
            0,
            Some(&dirty_1),
            REGION,
        ) {
            ResumeDecision::ResumeAt(c) => (c, Vec::new()),
            ResumeDecision::RecomputeRegionsThenResume {
                regions,
                cursor_bytes,
            } => (cursor_bytes, regions),
            other => {
                panic!("expected ResumeAt/RecomputeRegionsThenResume({ckpt1}), got {other:?}")
            }
        };
        assert_eq!(cursor_1, ckpt1);
        {
            let c = rig.core.clone();
            let rec = drive(&mut ex, async move { c.recover().await }).unwrap();
            assert_eq!(rec.unrecoverable_bytes, 0);
        }
        {
            let err = rig
                .core
                .replace_data_disk_at_cursor(1, spare.clone(), total + 1)
                .unwrap_err();
            assert!(matches!(err, ArrayError::Geometry(_)));
            assert_eq!(health_for(&rig.core, target), DiskHealth::Absent);
        }
        rig.core
            .replace_data_disk_at_cursor(1, spare.clone(), cursor_1)
            .unwrap();
        if !recompute_1.is_empty() {
            let c = rig.core.clone();
            drive(&mut ex, async move {
                c.data_rebuild_regions(&recompute_1).await
            })
            .unwrap();
        }
        assert_eq!(
            rig.core.data_rebuild_report().unwrap().progress.cursor,
            cursor_1
        );

        // --- Leg 2: rebuild cursor_1..ckpt2, live write on Data(2), flush spare, persist cursor_2 ---
        {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move {
                c.data_rebuild_step(ckpt2 - cursor_1).await
            })
            .unwrap();
            assert_eq!(rep.progress.cursor, ckpt2);
            assert!(!rep.progress.done);
        }
        {
            let pay = make_buf(4096, &mut rng);
            let off = 2 * CHUNK;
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
        let mut state2 = state1.clone();
        state2.entries[0].cursor_bytes = ckpt2;
        let dec2 = DecodedTaskCheckpoints::decode_slot(
            DecodedTaskCheckpoints {
                epoch: 2,
                state: state2,
            }
            .encode_slot()
            .unwrap()
            .as_slice(),
            None,
        )
        .unwrap()
        .state;

        // Advance 1 unflushed chunk past ckpt2, then POWER CUT #2 (reordered)!
        {
            let c = rig.core.clone();
            let extra = drive(&mut ex, async move { c.data_rebuild_step(CHUNK).await }).unwrap();
            assert_eq!(extra.progress.cursor, ckpt2 + CHUNK);
            assert!(!extra.progress.done);
        }
        for d in rig.data.iter().chain(&rig.parity).chain(&rig.intents) {
            d.power_cut_reordered(&mut rng);
        }

        // Reopen #2 + mark_absent + compute fenced resume plan from pre-recovery dirty regions + recover + resume!
        rig = build_mixed(
            &mut ex,
            rig.data.clone(),
            rig.parity.clone(),
            rig.intents.clone(),
            false,
        );
        rig.core.mark_absent(target);
        let dirty_2: Vec<u64> = rig.core.dirty_region_union().ones().collect();
        let (cursor_2, recompute_2) = match compute_resume_plan(
            &dec2.entries[0],
            MemberRole::Data,
            MemberState::Failed,
            0,
            Some(&dirty_2),
            REGION,
        ) {
            ResumeDecision::ResumeAt(c) => (c, Vec::new()),
            ResumeDecision::RecomputeRegionsThenResume {
                regions,
                cursor_bytes,
            } => (cursor_bytes, regions),
            other => {
                panic!("expected ResumeAt/RecomputeRegionsThenResume({ckpt2}), got {other:?}")
            }
        };
        assert_eq!(cursor_2, ckpt2);
        {
            let c = rig.core.clone();
            let rec = drive(&mut ex, async move { c.recover().await }).unwrap();
            assert_eq!(rec.unrecoverable_bytes, 0);
        }
        rig.core
            .replace_data_disk_at_cursor(1, spare.clone(), cursor_2)
            .unwrap();
        if !recompute_2.is_empty() {
            let c = rig.core.clone();
            drive(&mut ex, async move {
                c.data_rebuild_regions(&recompute_2).await
            })
            .unwrap();
        }
        assert_eq!(
            rig.core.data_rebuild_report().unwrap().progress.cursor,
            cursor_2
        );

        // --- Leg 3: finish cursor_2..total racing concurrent writers on Data(0) & Data(2) ---
        let write_bytes_before = metrics_for(&rig.core, target).dev_write_bytes;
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
                    c.write(0, 8 * CHUNK, &b0)
                        .await
                        .map_err(|e| e.to_string())?;
                    let mut b2 = AlignedBuf::new(p2.len());
                    b2.as_mut_slice().copy_from_slice(&p2);
                    c.write(2, 6 * CHUNK, &b2)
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
                    match c.data_rebuild_step(CHUNK).await {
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
        shadow[0][8 * CHUNK as usize..8 * CHUNK as usize + 4096].copy_from_slice(&pay0);
        shadow[2][6 * CHUNK as usize..6 * CHUNK as usize + 4096].copy_from_slice(&pay2);

        let write_bytes_after = metrics_for(&rig.core, target).dev_write_bytes;
        assert_eq!(
            write_bytes_after - write_bytes_before,
            total - cursor_2,
            "Leg 3 must write only the remaining bytes cursor_2..total"
        );
        assert_eq!(health_for(&rig.core, target), DiskHealth::Healthy);
        assert!(rig.core.data_rebuild_report().is_none());

        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        check_parity(&rig.data, &rig.parity, &data_lens, n_parity, None).unwrap();
        let c = rig.core.clone();
        drive(
            &mut ex,
            async move { verify_all(&c, &data_lens, &shadow).await },
        )
        .unwrap();
    }

    // --- Case B: Parity(0) 2-crash checkpoint resume on BOTH P = 2 (RS) and P = 1 (XOR) ---
    for (idx, n_parity) in [2u32, 1u32].into_iter().enumerate() {
        let seed = _seed.derived(1 + idx as u64);
        let data_lens = [10 * CHUNK + 2048, 7 * CHUNK, 6 * CHUNK];
        let pc = pcover(&data_lens, 512);
        let total = pc; // 82 KiB (partial final tail)
        let ckpt1 = 4 * CHUNK;
        let ckpt2 = 8 * CHUNK;
        let params = RigParams::new(REGION, UUID);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, &format!("2crash-par-p{n_parity}"));

        let mut rig = drive(&mut ex, async move {
            SimRig::build(seed, &data_lens, n_parity, params).await
        })
        .unwrap();
        let mut shadow = populate_and_settle(&mut ex, &rig.core, &data_lens, CHUNK, &mut rng);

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
                .replace_parity_disk(0, spare_p.clone(), ilog)
                .unwrap();
        }
        rig.parity[0] = spare_p.clone();
        rig.intents[0] = spare_int.clone();

        let reopen_degraded_p0 = |ex: &mut SimExecutor,
                                  data: Vec<SimDev>,
                                  parity: Vec<SimDev>,
                                  intent_devs: Vec<SimDev>| {
            let layout = ArrayLayout::new(REGION, 3, n_parity).unwrap();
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

        // --- Leg 1: sync 0..ckpt1, live flushed write, flush spare, unflushed step, Power Cut #1 ---
        {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move { c.parity_sync_step(ckpt1).await }).unwrap();
            assert_eq!(rep.progress.cursor, ckpt1);
            assert!(!rep.progress.done);
        }
        {
            // Live write inside ALREADY-rebuilt range (< ckpt1) flushed through Rebuilding parity!
            let pay = make_buf(4096, &mut rng);
            let off = CHUNK;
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
            let _ = drive(&mut ex, async move { c.parity_sync_step(CHUNK).await }).unwrap();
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
            assert_eq!(rec.unrecoverable_bytes, 0);
        }
        {
            let sp = spare_int.clone();
            let ilog = drive(&mut ex, async move {
                create_intent(&sp, REGION, pc, UUID, true).await
            })
            .unwrap();
            rig.core
                .replace_parity_disk_at_cursor(0, spare_p.clone(), ilog, ckpt1)
                .unwrap();
        }

        // --- Leg 2: sync ckpt1..ckpt2, live flushed write, flush spare, unflushed step, Power Cut #2 ---
        {
            let c = rig.core.clone();
            let rep = drive(
                &mut ex,
                async move { c.parity_sync_step(ckpt2 - ckpt1).await },
            )
            .unwrap();
            assert_eq!(rep.progress.cursor, ckpt2);
            assert!(!rep.progress.done);
        }
        {
            let pay = make_buf(4096, &mut rng);
            let off = 5 * CHUNK;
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
            let _ = drive(&mut ex, async move { c.parity_sync_step(CHUNK).await }).unwrap();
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
            assert_eq!(rec.unrecoverable_bytes, 0);
        }
        {
            let sp = spare_int.clone();
            let ilog = drive(&mut ex, async move {
                create_intent(&sp, REGION, pc, UUID, true).await
            })
            .unwrap();
            rig.core
                .replace_parity_disk_at_cursor(0, spare_p.clone(), ilog, ckpt2)
                .unwrap();
        }
        let write_bytes_before = metrics_for(&rig.core, target).dev_write_bytes;
        {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move {
                loop {
                    let r = c.parity_sync_step(2 * CHUNK).await.unwrap();
                    if r.progress.done {
                        return r;
                    }
                }
            });
            assert_eq!(rep.progress.cursor, total);
        }
        let write_bytes_after = metrics_for(&rig.core, target).dev_write_bytes;
        assert_eq!(
            write_bytes_after - write_bytes_before,
            total - ckpt2,
            "P={n_parity}: Leg 3 must only write remaining bytes ckpt2..total"
        );
        assert_eq!(health_for(&rig.core, target), DiskHealth::Healthy);
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        check_parity(&rig.data, &rig.parity, &data_lens, n_parity, None).unwrap();
        let c = rig.core.clone();
        drive(
            &mut ex,
            async move { verify_all(&c, &data_lens, &shadow).await },
        )
        .unwrap();
    }
}
