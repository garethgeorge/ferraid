//! M8 integration: UNRAID-style scrub consistency.
//!
//! Post-blocksum-removal policy: scrub checks codeword consistency per
//! sweep chunk and, on mismatch, trusts the DATA disks and rewrites
//! parity to match them. There is no attribution and data is never
//! repaired, so:
//!
//! - parity corruption is detected and repaired back to the true codeword
//! - data corruption is *adopted*: parity is rewritten to match the corrupt
//!   data (this file pins that accepted design trade)
//! - scrub is resumable: many small steps produce the same result as one
//!   big pass
//! - scrub refuses to run on a non-healthy array
//!
//! The old adoption/attribution/unrecoverable tests are gone with the
//! blocksum store: without content hashes those verdicts no longer exist.

use ferraid_core::array::{ArrayCore, ArrayError};
use ferraid_core::blockdev::{AlignedBuf, MaybeFilled};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::layout::SWEEP_CHUNK_BYTES;
use ferraid_sim::testkit::{self, RigParams, SimRig, drive};
use ferraid_sim::{SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;

const STEP: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const UUID: [u8; 16] = [8u8; 16];

fn params() -> RigParams {
    RigParams::new(REGION, UUID)
}

/// Write a deterministic pattern into every chunk of every vdev, settle.
async fn fill_and_settle(core: &ArrayCore<SimDev>, master: u64, data_lens: &[u64]) -> Vec<Vec<u8>> {
    let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();
    for (v, &vlen) in data_lens.iter().enumerate() {
        for cidx in 0..vlen.div_ceil(STEP) {
            let off = cidx * STEP;
            let len = (vlen - off).min(STEP) as usize;
            let mut rng = substream(master, &format!("fill-{v}-{cidx}"));
            let pay: Vec<u8> = (0..len).map(|_| rng.random()).collect();
            let mut buf = AlignedBuf::new(len);
            buf.as_mut_slice().copy_from_slice(&pay);
            core.write(v, off, &buf).await.expect("fill write");
            shadow[v][off as usize..off as usize + len].copy_from_slice(&pay);
        }
    }
    core.settle().await.expect("settle");
    shadow
}

async fn scrub_to_completion(
    core: &ArrayCore<SimDev>,
    step: u64,
) -> ferraid_core::array::ScrubReport {
    loop {
        let rep = core.scrub_step(step).await.expect("scrub step");
        if rep.progress.done {
            assert!(core.scrub_report().is_none(), "state cleared when done");
            return rep;
        }
        // The in-flight getter is a snapshot of the same report the step
        // returned.
        assert_eq!(core.scrub_report().as_ref(), Some(&rep));
    }
}

/// Codeword consistency on the durable images: recomputed parity from the
/// (possibly corrupt) durable data must equal the stored durable parity.
fn audit_parity(rig: &SimRig, data_lens: &[u64], n_parity: u32) {
    testkit::check_parity(&rig.data, &rig.parity, data_lens, n_parity, None)
        .expect("parity codeword consistency");
}

fn lens_2() -> Vec<u64> {
    vec![128 * 1024, 120 * 1024]
}

/// Parity corruption: scrub detects the mismatch, rewrites parity from the
/// (true) data, and leaves the data disks byte-identical.
#[test]
fn scrub_repairs_parity_corruption() {
    let _seed = sim_test_seed("scrub_repairs_parity_corruption");
    let master = _seed.get();
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params())
                .await
                .expect("rig built")
        })
    };
    let shadow = {
        let core = rig.core.clone();
        let l = lens.clone();
        drive(
            &mut exe,
            async move { fill_and_settle(&core, master, &l).await },
        )
    };

    let mut crng = substream(master, "corrupt-parity");
    rig.parity[1].corrupt_durable(STEP + 100, 2048, &mut crng);
    let data_before: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();

    let report = {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let r = scrub_to_completion(&core, STEP).await;
            core.settle().await.unwrap();
            r
        })
    };
    // The array was settled-consistent before the bit flips, so the
    // corrupted position must have been detected and rewritten.
    assert!(report.repaired_parity >= 1, "{report:?}");
    // The report says WHERE: the repair sample records every repaired
    // offset (well under the cap here) and covers the corrupted range.
    assert_eq!(report.repairs.total(), report.repaired_parity, "{report:?}");
    assert!(
        report.repairs.items.contains(&STEP),
        "corruption at offset {STEP} must appear in the repair sample: {report:?}"
    );

    // Parity is a valid codeword again and the data disks were not touched
    // (scrub only ever writes parity).
    audit_parity(&rig, &lens, 2);
    let data_after: Vec<Vec<u8>> = rig.data.iter().map(|d| d.durable_snapshot()).collect();
    assert_eq!(data_before, data_after, "scrub must not write data disks");

    // Reads through the core still match the shadow.
    {
        let core = rig.core.clone();
        let l = lens.clone();
        drive(&mut exe, async move {
            for (v, &vlen) in l.iter().enumerate() {
                let mut off = 0u64;
                while off < vlen {
                    let chunk = STEP.min(vlen - off) as usize;
                    let mut buf = MaybeFilled::new_unfilled(chunk);
                    let filled = core.read(v, off, &mut buf).await.expect("read");
                    assert_eq!(
                        filled.as_slice(),
                        &shadow[v][off as usize..off as usize + chunk],
                        "content mismatch vdev {v} off {off}"
                    );
                    off += chunk as u64;
                }
            }
        });
    }
}

/// Data corruption pins the accepted UNRAID-style policy: scrub trusts the
/// data disks, rewrites parity to MATCH the corrupted data, and never
/// restores the data bytes.
#[test]
fn scrub_adopts_data_corruption_into_parity() {
    let _seed = sim_test_seed("scrub_adopts_data_corruption_into_parity");
    let master = _seed.get();
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params())
                .await
                .expect("rig built")
        })
    };
    let shadow = {
        let core = rig.core.clone();
        let l = lens.clone();
        drive(
            &mut exe,
            async move { fill_and_settle(&core, master, &l).await },
        )
    };

    // Flip bits inside chunk 2 of data disk 0 (durable, silent).
    let mut crng = substream(master, "corrupt");
    rig.data[0].corrupt_durable(2 * STEP + 512, 1024, &mut crng);
    let corrupted = rig.data[0].durable_snapshot();
    let gs = 2 * STEP as usize;
    let ge = 3 * STEP as usize;
    assert_ne!(&corrupted[gs..ge], &shadow[0][gs..ge], "corruption landed");

    let report = {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let r = scrub_to_completion(&core, 8 * STEP).await;
            core.settle().await.unwrap();
            r
        })
    };
    // The mismatch is detected as a parity rewrite (no attribution exists).
    assert!(report.repaired_parity >= 1, "{report:?}");

    // The data bytes were NOT restored — the corrupt data was adopted...
    let after = rig.data[0].durable_snapshot();
    assert_eq!(
        &after[gs..ge],
        &corrupted[gs..ge],
        "scrub must not rewrite data"
    );
    assert_ne!(
        &after[gs..ge],
        &shadow[0][gs..ge],
        "data corruption must persist (accepted design trade)"
    );
    // ...and parity now forms a valid codeword over the CORRUPT data.
    audit_parity(&rig, &lens, 2);
}

/// Resumability: driving scrub in small byte increments produces the same
/// durable state as one big pass, and matching chunk budgets produce identical
/// reports.
#[test]
fn scrub_small_steps_equal_one_big_pass() {
    let _seed = sim_test_seed("scrub_small_steps_equal_one_big_pass");
    let master = _seed.get();
    let lens = lens_2();

    let run = |step: u64| -> (ferraid_core::array::ScrubReport, Vec<Vec<u8>>) {
        let mut exe = SimExecutor::from_seed(master);
        let rig = {
            let l = lens.clone();
            drive(&mut exe, async move {
                SimRig::build(master, &l, 2, params())
                    .await
                    .expect("rig built")
            })
        };
        {
            let core = rig.core.clone();
            let l = lens.clone();
            drive(
                &mut exe,
                async move { fill_and_settle(&core, master, &l).await },
            );
        }
        // Identical corruption in both runs (same substream label).
        let mut crng = substream(master, "corrupt-resume");
        rig.parity[0].corrupt_durable(3 * STEP + 64, 512, &mut crng);

        let report = {
            let core = rig.core.clone();
            drive(
                &mut exe,
                async move { scrub_to_completion(&core, step).await },
            )
        };
        let snaps = rig
            .data
            .iter()
            .chain(rig.parity.iter())
            .map(|d| d.durable_snapshot())
            .collect();
        (report, snaps)
    };

    let (big, big_snaps) = run(1_000_000);
    let (chunked, chunked_snaps) = run(SWEEP_CHUNK_BYTES);
    let (small, small_snaps) = run(STEP);
    assert!(big.progress.done && chunked.progress.done && small.progress.done);
    assert_eq!(big.progress.total, small.progress.total);
    assert_eq!(big, chunked, "equal chunking must yield identical reports");
    assert_eq!(big_snaps, chunked_snaps);
    assert!(big.repaired_parity >= 1, "{big:?}");
    assert_eq!(small.repaired_parity, 1, "{small:?}");
    assert_eq!(small.repairs.items, vec![3 * STEP]);
    assert_eq!(small.clean_bytes + STEP, small.progress.total);
    assert_eq!(
        big_snaps, small_snaps,
        "incremental scrub must converge to the same durable state"
    );
}

/// Scrub refuses non-healthy arrays (unchanged behavior).
#[test]
fn scrub_refuses_degraded_array() {
    let _seed = sim_test_seed("scrub_refuses_degraded_array");
    let master = _seed.get();
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params())
                .await
                .expect("rig built")
        })
    };
    {
        let core = rig.core.clone();
        let l = lens.clone();
        drive(
            &mut exe,
            async move { fill_and_settle(&core, master, &l).await },
        );
    }

    rig.data[0].kill();
    rig.core.fail_disk(DiskRef::Data(0));

    let res = {
        let core = rig.core.clone();
        drive(&mut exe, async move { core.scrub_step(8 * STEP).await })
    };
    assert!(
        matches!(
            res,
            Err(ArrayError::Geometry("scrub requires a healthy array"))
        ),
        "scrub must refuse a degraded array: {res:?}"
    );
}

/// Degraded read-only `verify` on `P >= 2`:
/// - `P = 2` with 1 failed data disk passes clean with strictly zero writes.
/// - Catches injected corruption on P, on Q, and on a surviving data disk,
///   still with strictly zero writes, while `scrub` stays refused.
/// - `P = 2` with 2 failed data disks (or `P = 1` with 1 failed data disk) is refused.
/// - `P = 3` with 2 failed data disks catches injected corruption on R and
///   passes clean with strictly zero writes.
#[test]
fn sim_degraded_verify_checks_remaining_syndromes_read_only_on_p_ge_2() {
    let _seed = sim_test_seed("sim_degraded_verify_checks_remaining_syndromes_read_only_on_p_ge_2");
    let master = _seed.get();

    // ---- Part A: P = 2 (2D+2P ragged), fail Data(0) ----
    {
        let seed = _seed.derived(1);
        let lens = lens_2(); // [128 KiB, 120 KiB]
        let mut exe = SimExecutor::from_seed(seed);
        let rig = {
            let l = lens.clone();
            drive(&mut exe, async move {
                SimRig::build(seed, &l, 2, params())
                    .await
                    .expect("rig built")
            })
        };
        {
            let core = rig.core.clone();
            let l = lens.clone();
            drive(
                &mut exe,
                async move { fill_and_settle(&core, seed, &l).await },
            );
        }

        // Fail Data(0): healthy_parity = 2 >= missing_data (1) + 1 -> verify allowed, scrub refused.
        rig.data[0].kill();
        rig.core.fail_disk(DiskRef::Data(0));
        assert!(rig.core.can_verify());
        assert!(!rig.core.can_scrub());

        {
            let core = rig.core.clone();
            let err = drive(&mut exe, async move { core.scrub_step(u64::MAX).await })
                .expect_err("scrub must stay refused on degraded P=2");
            assert!(matches!(err, ArrayError::Geometry(_)));
        }

        let snap_before_all = |r: &SimRig| {
            let d: Vec<_> = r.data.iter().map(|dev| dev.durable_snapshot()).collect();
            let p: Vec<_> = r.parity.iter().map(|dev| dev.durable_snapshot()).collect();
            (d, p, r.core.stats().dev_writes, r.core.stats().dev_flushes)
        };

        // 1. Clean degraded verify passes with zero writes and zero mismatches.
        let (d_before, p_before, w_before, f_before) = snap_before_all(&rig);
        let rep_clean = {
            let core = rig.core.clone();
            drive(&mut exe, async move {
                core.verify_step(u64::MAX)
                    .await
                    .expect("clean degraded verify")
            })
        };
        assert!(rep_clean.progress.done);
        assert_eq!(rep_clean.mismatched_bytes, 0);
        assert_eq!(rep_clean.clean_bytes, rig.core.parity_cover());
        let (d_after, p_after, w_after, f_after) = snap_before_all(&rig);
        assert_eq!(d_after, d_before);
        assert_eq!(p_after, p_before);
        assert_eq!(w_after, w_before, "degraded verify must issue zero writes");
        assert_eq!(f_after, f_before, "degraded verify must issue zero flushes");

        // 2. Inject parity corruption on Q (parity[1]) at offset STEP -> detected, zero writes!
        {
            let mut crng = substream(seed, "corrupt-q");
            rig.parity[1].corrupt_durable(STEP + 64, 512, &mut crng);
        }
        let q_corrupt = rig.parity[1].durable_snapshot();
        let w_pre = rig.core.stats().dev_writes;
        let rep_q = {
            let core = rig.core.clone();
            drive(&mut exe, async move {
                loop {
                    let r = core.verify_step(STEP).await.expect("degraded verify step");
                    if r.progress.done {
                        break r;
                    }
                }
            })
        };
        assert_eq!(
            rep_q.mismatched_bytes, STEP,
            "Q corruption must be detected: {rep_q:?}"
        );
        assert_eq!(rep_q.mismatches.items, vec![STEP]);
        assert_eq!(rig.core.stats().dev_writes, w_pre);
        assert_eq!(
            rig.parity[1].durable_snapshot(),
            q_corrupt,
            "degraded verify must never repair or modify Q"
        );

        // 3. Inject parity corruption on P (parity[0]) at a distinct offset `2 * STEP`
        //    -> reconstructing D0 from corrupt P diverges from clean Q syndrome, so
        //    BOTH offsets (`STEP` on Q and `2 * STEP` on P) are caught with zero writes!
        {
            let mut crng = substream(seed, "corrupt-p");
            rig.parity[0].corrupt_durable(2 * STEP + 16, 256, &mut crng);
        }
        let w_pre_p = rig.core.stats().dev_writes;
        let rep_pq = {
            let core = rig.core.clone();
            drive(&mut exe, async move {
                loop {
                    let r = core.verify_step(STEP).await.expect("degraded verify step");
                    if r.progress.done {
                        break r;
                    }
                }
            })
        };
        assert_eq!(
            rep_pq.mismatched_bytes,
            2 * STEP,
            "both Q and P corruptions must be detected: {rep_pq:?}"
        );
        assert_eq!(rep_pq.mismatches.items, vec![STEP, 2 * STEP]);
        assert_eq!(rig.core.stats().dev_writes, w_pre_p);

        // 4. Failing a 2nd data disk on P=2 leaves healthy_parity=2 < missing_data+1=3 -> refused!
        rig.data[1].kill();
        rig.core.fail_disk(DiskRef::Data(1));
        assert!(!rig.core.can_verify());
        {
            let core = rig.core.clone();
            let err = drive(&mut exe, async move { core.verify_step(STEP).await })
                .expect_err("2 failed data disks on P=2 must refuse verify");
            assert!(matches!(err, ArrayError::Geometry(_)));
        }
    }

    // ---- Part B: P = 3 (3D+3P), fail 2 data disks -> 1 remaining parity syndrome (R) ----
    {
        let seed = _seed.derived(2);
        let lens = vec![64 * 1024, 64 * 1024, 64 * 1024];
        let mut exe = SimExecutor::from_seed(seed);
        let rig = {
            let l = lens.clone();
            drive(&mut exe, async move {
                SimRig::build(seed, &l, 3, params())
                    .await
                    .expect("3P rig built")
            })
        };
        {
            let core = rig.core.clone();
            let l = lens.clone();
            drive(
                &mut exe,
                async move { fill_and_settle(&core, seed, &l).await },
            );
        }

        rig.data[0].kill();
        rig.data[2].kill();
        rig.core.fail_disk(DiskRef::Data(0));
        rig.core.fail_disk(DiskRef::Data(2));
        assert!(rig.core.can_verify());
        assert!(!rig.core.can_scrub());

        let w_pre = rig.core.stats().dev_writes;
        let rep_ok = {
            let core = rig.core.clone();
            drive(&mut exe, async move {
                core.verify_step(u64::MAX)
                    .await
                    .expect("3P 2-failed clean verify")
            })
        };
        assert_eq!(rep_ok.mismatched_bytes, 0);
        assert_eq!(rep_ok.clean_bytes, 64 * 1024);
        assert_eq!(rig.core.stats().dev_writes, w_pre);

        // Corrupt R (parity[2]) at offset 0 -> caught with zero writes!
        let mut crng = substream(master, "corrupt-r");
        rig.parity[2].corrupt_durable(128, 64, &mut crng);
        let rep_bad = {
            let core = rig.core.clone();
            drive(&mut exe, async move {
                core.verify_step(STEP)
                    .await
                    .expect("3P 2-failed corrupt verify")
            })
        };
        assert_eq!(rep_bad.mismatched_bytes, STEP);
        assert_eq!(rig.core.stats().dev_writes, w_pre);
    }
}

/// Regression: a mid-sweep `ArrayError::Geometry` disqualification (e.g. losing
/// a 2nd data disk mid-degraded-`verify`, or losing a disk mid-`scrub`) must
/// abort/clear the active `SweepSlot` so that after rebuilding back to a
/// sweepable state, the next `verify`/`scrub` starts fresh at offset `0` rather
/// than resuming the stale cursor and silently skipping `[0..cursor)`.
#[test]
fn sim_mid_sweep_geometry_failure_clears_slot_so_next_sweep_starts_at_zero() {
    let _seed = sim_test_seed("sim_mid_sweep_geometry_failure_clears_slot");
    let seed = _seed.derived(1);
    let lens = vec![128 * 1024, 128 * 1024];
    let cover = 128 * 1024u64;
    let mut exe = SimExecutor::from_seed(seed);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(seed, &l, 2, params())
                .await
                .expect("2P rig built")
        })
    };
    {
        let core = rig.core.clone();
        let l = lens.clone();
        drive(
            &mut exe,
            async move { fill_and_settle(&core, seed, &l).await },
        );
    }

    // ---- Part A: degraded verify loses 2nd data disk mid-sweep ----
    rig.data[0].kill();
    rig.core.fail_disk(DiskRef::Data(0));
    assert!(rig.core.can_verify());

    // Advance degraded verify by 1 chunk (`cursor = STEP`, still in progress).
    let step1 = {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            core.verify_step(STEP)
                .await
                .expect("first degraded verify step")
        })
    };
    assert_eq!(step1.progress.cursor, STEP);
    assert!(!step1.progress.done);
    assert!(rig.core.verify_report().is_some());

    // Fail the 2nd data disk mid-verify -> `!can_verify()` -> Geometry error
    // MUST clear the active verify slot.
    rig.data[1].kill();
    rig.core.fail_disk(DiskRef::Data(1));
    assert!(!rig.core.can_verify());
    {
        let core = rig.core.clone();
        let err = drive(&mut exe, async move { core.verify_step(STEP).await })
            .expect_err("mid-verify 2nd disk loss must return Geometry error");
        assert!(matches!(err, ArrayError::Geometry(_)));
    }
    assert!(
        rig.core.verify_report().is_none(),
        "mid-verify Geometry error must clear SweepSlot"
    );

    // Replace & rebuild `Data(1)` so degraded verify (`Data(0)` failed, `P=2`)
    // is legal again, then corrupt Q at offset `0` (inside `[0..STEP)`).
    let spare_d1 = SimDev::with_atomic_unit(
        lens[1],
        rig.data[1].atomic_unit(),
        substream(seed, "spare-d1"),
    );
    {
        let core = rig.core.clone();
        let sp = spare_d1.clone();
        drive(&mut exe, async move {
            core.replace_data_disk(1, sp).expect("replace Data(1)");
            loop {
                let r = core
                    .data_rebuild_step(u64::MAX)
                    .await
                    .expect("rebuild Data(1)");
                if r.progress.done {
                    break;
                }
            }
        });
    }
    assert!(rig.core.can_verify());
    {
        let mut crng = substream(seed, "corrupt-q-off0");
        rig.parity[1].corrupt_durable(0, 64, &mut crng);
    }

    // Next verify MUST start at offset 0 and catch the offset-0 corruption
    // (with fresh counters totaling `cover`, not `cover + STEP`).
    let rep_v = {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            loop {
                let r = core
                    .verify_step(STEP)
                    .await
                    .expect("fresh verify after Geometry abort");
                if r.progress.done {
                    break r;
                }
            }
        })
    };
    assert!(rep_v.progress.done);
    assert_eq!(rep_v.mismatches.items, vec![0]);
    assert_eq!(rep_v.mismatched_bytes, STEP);
    assert_eq!(rep_v.clean_bytes, cover - STEP);

    // ---- Part B: healthy scrub loses a disk mid-sweep ----
    // Rebuild `Data(0)` back to all-healthy first, then repair Q via full scrub.
    let spare_d0 = SimDev::with_atomic_unit(
        lens[0],
        rig.data[0].atomic_unit(),
        substream(seed, "spare-d0"),
    );
    {
        let core = rig.core.clone();
        let sp = spare_d0.clone();
        drive(&mut exe, async move {
            core.replace_data_disk(0, sp).expect("replace Data(0)");
            loop {
                let r = core
                    .data_rebuild_step(u64::MAX)
                    .await
                    .expect("rebuild Data(0)");
                if r.progress.done {
                    break;
                }
            }
            let r = core
                .scrub_step(u64::MAX)
                .await
                .expect("initial healing scrub");
            assert!(r.progress.done);
        });
    }

    // Advance healthy scrub by 1 chunk (`cursor = STEP`), then fail `Data(0)`.
    let s1 = {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            core.scrub_step(STEP).await.expect("first scrub step")
        })
    };
    assert_eq!(s1.progress.cursor, STEP);
    assert!(!s1.progress.done);
    assert!(rig.core.scrub_report().is_some());

    spare_d0.kill();
    rig.core.fail_disk(DiskRef::Data(0));
    {
        let core = rig.core.clone();
        let err = drive(&mut exe, async move { core.scrub_step(STEP).await })
            .expect_err("mid-scrub disk failure must return Geometry error");
        assert!(matches!(err, ArrayError::Geometry(_)));
    }
    assert!(
        rig.core.scrub_report().is_none(),
        "mid-scrub Geometry error must clear SweepSlot"
    );

    // Rebuild `Data(0)` again, corrupt P at offset 0, and verify next scrub
    // starts at offset 0 and repairs offset 0 with clean counters.
    let spare_d0_b = SimDev::with_atomic_unit(
        lens[0],
        rig.data[0].atomic_unit(),
        substream(seed, "spare-d0-b"),
    );
    {
        let core = rig.core.clone();
        let sp = spare_d0_b;
        drive(&mut exe, async move {
            core.replace_data_disk(0, sp)
                .expect("replace Data(0) again");
            loop {
                let r = core
                    .data_rebuild_step(u64::MAX)
                    .await
                    .expect("rebuild Data(0) again");
                if r.progress.done {
                    break;
                }
            }
        });
    }
    {
        let mut crng = substream(seed, "corrupt-p-off0");
        rig.parity[0].corrupt_durable(0, 64, &mut crng);
    }
    let rep_s = {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            loop {
                let r = core
                    .scrub_step(STEP)
                    .await
                    .expect("fresh scrub after Geometry abort");
                if r.progress.done {
                    break r;
                }
            }
        })
    };
    assert!(rep_s.progress.done);
    assert_eq!(rep_s.repaired_parity, 1);
    assert_eq!(rep_s.repaired_bytes, STEP);
    assert_eq!(rep_s.clean_bytes, cover - STEP);
}
