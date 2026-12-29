//! Phase 2 deterministic simulation tests for online parallel `Clearing`:
//! - Live data-disk death on `P = 1` while another disk is `Clearing` (zero
//!   data loss; parity tolerance preserved).
//! - Fatal error on a `Clearing` disk (`ClearingFailed`) followed by real
//!   data-disk failure on `P = 1` (parity tolerance preserved; `clear_idle()`
//!   and `settle()` are NOT frozen).
//! - Power-cut crashes mid-`Payload` and mid-`ParityTail` + resume from flushed
//!   checkpoints + missing/corrupt checkpoint fallback to offset 0.

use ferraid_core::array::{ArrayError, ClearPhase, ClearTargetInit, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError};
use ferraid_core::checkpoints::{
    CLEAR_PHASE_PARITY_TAIL, ResumeDecision, TaskCheckpoint, TaskCheckpoints, TaskKind,
    compute_resume_plan,
};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta,
    MemberRole, MemberState, PayloadPartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_sim::testkit::{
    DataSlotSpec, IntentInitMode, ParitySlotSpec, RigParams, SimRig, assemble_sim_core,
    check_parity_against_images, drive, health_for, intent_dev_len, make_buf, parity_dev_len,
    pcover,
};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};
use rand::RngCore;
use rand_chacha::ChaCha8Rng;

const CHUNK: u64 = 8 * 1024;
const REGION: u64 = 32 * 1024;
const UUID: [u8; 16] = [0x62; 16];

fn params() -> RigParams {
    RigParams::new(REGION, UUID)
}

#[test]
fn sim_online_clear_live_data_failure_on_p1_preserves_parity_tolerance() {
    let _seed =
        sim_test_seed("sim_online_clear_live_data_failure_on_p1_preserves_parity_tolerance");
    let seed = _seed.get();
    let mut rng = substream(seed, "clear-live-death-p1");
    let mut exe = SimExecutor::from_seed(seed);

    let data_lens = [2 * REGION, 2 * REGION];
    let pc = pcover(&data_lens, 512);
    let rig = drive(&mut exe, async move {
        SimRig::build(seed, &data_lens, 1, params()).await.unwrap()
    });

    // Populate live data-0 and data-1 and settle P cleanly.
    let mut shadow = vec![vec![0u8; data_lens[0] as usize]; 2];
    for (v, sh) in shadow.iter_mut().enumerate() {
        let w = make_buf(data_lens[v] as usize, &mut rng);
        sh.copy_from_slice(w.as_slice());
        let c = rig.core.clone();
        drive(&mut exe, async move {
            c.write(v, 0, &w).await.unwrap();
        });
    }
    {
        let c = rig.core.clone();
        drive(&mut exe, async move { c.settle().await.unwrap() });
    }

    // Attach a poisoned newly added `data-2` in `Clearing` state (same size <= pc).
    let d2 = SimDev::new(data_lens[0], substream(seed, "clear-d2"));
    d2.corrupt_durable(0, data_lens[0], &mut rng);

    let core = {
        let d0 = rig.data[0].clone();
        let d1 = rig.data[1].clone();
        let d2c = d2.clone();
        let p0 = rig.parity[0].clone();
        let p0_int = rig.intents[0].clone();
        drive(&mut exe, async move {
            assemble_sim_core(
                params(),
                vec![
                    DataSlotSpec::healthy(d0),
                    DataSlotSpec::healthy(d1),
                    DataSlotSpec::clearing(d2c),
                ],
                vec![ParitySlotSpec::healthy(
                    p0,
                    p0_int,
                    IntentInitMode::OpenOrRecreate,
                )],
            )
            .await
            .unwrap()
        })
    };

    assert_eq!(core.failed_disk_count(), 0);
    core.start_clear_at_cursor(&[ClearTargetInit {
        data_idx: 2,
        phase: ClearPhase::Payload,
        cursor_bytes: 0,
    }])
    .unwrap();

    // Advance clear halfway through Payload.
    {
        let c = core.clone();
        let rep = drive(&mut exe, async move { c.clear_step(REGION).await.unwrap() });
        assert!(!rep.progress.done);
    }

    // Kill live `data-0` on P = 1 while `data-2` is still halfway through `Clearing`!
    // Parity tolerance MUST be preserved (`missing_data_count == 1 <= P`).
    core.fail_disk(DiskRef::Data(0));
    assert_eq!(health_for(&core, DiskRef::Data(0)), DiskHealth::Failed);
    assert_eq!(health_for(&core, DiskRef::Data(2)), DiskHealth::Clearing);
    assert_eq!(core.failed_disk_count(), 1);

    // Degraded read of failed `data-0` MUST reconstruct exact shadow (treating
    // poisoned `Clearing` `data-2` as implicit 0, never reading its garbage!).
    {
        let c = core.clone();
        let got = drive(&mut exe, async move {
            let mut buf = AlignedBuf::new(data_lens[0] as usize);
            c.read(0, 0, &mut buf).await.unwrap();
            buf
        });
        assert_eq!(got.as_slice(), shadow[0].as_slice());
    }

    // Degraded write to failed `data-0` MUST succeed too!
    let new_d0 = make_buf(CHUNK as usize, &mut rng);
    shadow[0][CHUNK as usize..(2 * CHUNK) as usize].copy_from_slice(new_d0.as_slice());
    {
        let c = core.clone();
        drive(&mut exe, async move {
            c.write(0, CHUNK, &new_d0).await.unwrap();
            c.flush(0).await.unwrap();
        });
    }

    // Finish clearing `data-2` while `data-0` is failed: `data-2` promotes cleanly
    // and degraded read of `data-0` STILL returns the updated bytes!
    {
        let c = core.clone();
        drive(&mut exe, async move {
            loop {
                let rep = c.clear_step(CHUNK).await.unwrap();
                if rep.progress.done {
                    break;
                }
            }
        });
    }
    assert_eq!(health_for(&core, DiskRef::Data(2)), DiskHealth::Healthy);
    assert!(d2.durable_snapshot().iter().all(|&b| b == 0));

    let got_after = {
        let c = core.clone();
        drive(&mut exe, async move {
            let mut buf = AlignedBuf::new(data_lens[0] as usize);
            c.read(0, 0, &mut buf).await.unwrap();
            buf
        })
    };
    assert_eq!(got_after.as_slice(), shadow[0].as_slice());
    let zero_d2 = vec![0u8; data_lens[0] as usize];
    check_parity_against_images(
        &[&shadow[0], &shadow[1], &zero_d2],
        &[rig.parity[0].clone()],
        512,
        1,
        None,
    )
    .expect("parity must match updated shadow after degraded write + clear completion");
    let _ = pc;
}

#[test]
fn sim_online_clear_clearing_failed_isolates_fault_and_preserves_p1_and_settle() {
    let _seed = sim_test_seed(
        "sim_online_clear_clearing_failed_isolates_fault_and_preserves_p1_and_settle",
    );
    let seed = _seed.get();
    let mut rng = substream(seed, "clear-failed-p1");
    let mut exe = SimExecutor::from_seed(seed);

    let data_lens = [2 * REGION, 2 * REGION];
    let rig = drive(&mut exe, async move {
        SimRig::build(seed, &data_lens, 1, params()).await.unwrap()
    });

    let mut shadow = vec![vec![0u8; data_lens[0] as usize]; 2];
    for (v, sh) in shadow.iter_mut().enumerate() {
        let w = make_buf(data_lens[v] as usize, &mut rng);
        sh.copy_from_slice(w.as_slice());
        let c = rig.core.clone();
        drive(&mut exe, async move {
            c.write(v, 0, &w).await.unwrap();
        });
    }
    {
        let c = rig.core.clone();
        drive(&mut exe, async move { c.settle().await.unwrap() });
    }

    let d2 = SimDev::new(data_lens[0], substream(seed, "clear-fail-d2"));
    d2.corrupt_durable(0, data_lens[0], &mut rng);
    // Inject permanent fatal EIO on write to d2.
    d2.set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });

    let core = {
        let d0 = rig.data[0].clone();
        let d1 = rig.data[1].clone();
        let d2c = d2.clone();
        let p0 = rig.parity[0].clone();
        let p0_int = rig.intents[0].clone();
        drive(&mut exe, async move {
            assemble_sim_core(
                params(),
                vec![
                    DataSlotSpec::healthy(d0),
                    DataSlotSpec::healthy(d1),
                    DataSlotSpec::clearing(d2c),
                ],
                vec![ParitySlotSpec::healthy(
                    p0,
                    p0_int,
                    IntentInitMode::OpenOrRecreate,
                )],
            )
            .await
            .unwrap()
        })
    };

    core.start_clear_at_cursor(&[ClearTargetInit {
        data_idx: 2,
        phase: ClearPhase::Payload,
        cursor_bytes: 0,
    }])
    .unwrap();

    // `clear_step` fails fatally on `d2` -> transitions strictly to `ClearingFailed`.
    let err = {
        let c = core.clone();
        drive(
            &mut exe,
            async move { c.clear_step(CHUNK).await.unwrap_err() },
        )
    };
    assert!(matches!(err, ArrayError::Dev(DevError::Io { .. })));
    assert_eq!(
        health_for(&core, DiskRef::Data(2)),
        DiskHealth::ClearingFailed
    );
    assert_eq!(
        core.failed_disk_count(),
        0,
        "ClearingFailed must NEVER consume a parity tolerance slot"
    );

    // Live guest write + `clear_idle()` + `settle()` MUST succeed (NOT frozen!).
    let w_live = make_buf(CHUNK as usize, &mut rng);
    shadow[1][0..CHUNK as usize].copy_from_slice(w_live.as_slice());
    {
        let c = core.clone();
        drive(&mut exe, async move {
            c.write(1, 0, &w_live).await.unwrap();
            let cleared = c.clear_idle(10, 0).await.unwrap();
            assert!(
                cleared > 0,
                "clear_idle must clear dirty regions while ClearingFailed"
            );
            c.settle().await.unwrap();
            assert_eq!(c.dirty_region_union().count_ones(), 0);
        });
    }

    // Now fail REAL data disk `data-0` on P = 1: degraded reads & writes MUST
    // still succeed with zero data loss!
    core.fail_disk(DiskRef::Data(0));
    assert_eq!(core.failed_disk_count(), 1);
    let got_d0 = {
        let c = core.clone();
        drive(&mut exe, async move {
            let mut buf = AlignedBuf::new(data_lens[0] as usize);
            c.read(0, 0, &mut buf).await.unwrap();
            buf
        })
    };
    assert_eq!(got_d0.as_slice(), shadow[0].as_slice());
}

#[test]
fn sim_online_clear_powercut_mid_payload_and_parity_tail_resume_and_corrupt_fallback() {
    let _seed = sim_test_seed(
        "sim_online_clear_powercut_mid_payload_and_parity_tail_resume_and_corrupt_fallback",
    );
    let seed = _seed.get();
    let mut rng = substream(seed, "clear-powercut");
    let mut exe = SimExecutor::from_seed(seed);

    // d0 = 2*REGION (existing_cover = 2*REGION), p0 sized for 4*REGION.
    let d0_len = 2 * REGION;
    let d1_len = 2 * REGION; // <= existing_cover
    let d2_len = 4 * REGION; // > existing_cover -> triggers ParityTail [2*REGION..4*REGION)
    let new_cover = 4 * REGION;

    let d0 = SimDev::new(d0_len, substream(seed, "pc-d0"));
    let d1 = SimDev::new(d1_len, substream(seed, "pc-d1"));
    let d2 = SimDev::new(d2_len, substream(seed, "pc-d2"));
    let p0 = SimDev::new(parity_dev_len(new_cover, REGION), substream(seed, "pc-p0"));
    let p0_int = SimDev::new(
        intent_dev_len(new_cover, REGION),
        substream(seed, "pc-p0-int"),
    );

    // Format initial 1D+1P array at d0_len and write live data on d0.
    let mut shadow0 = vec![0u8; d0_len as usize];
    {
        let w0 = make_buf(d0_len as usize, &mut rng);
        shadow0.copy_from_slice(w0.as_slice());
        let d0c = d0.clone();
        let p0c = p0.clone();
        let p0ic = p0_int.clone();
        drive(&mut exe, async move {
            let core0 = assemble_sim_core(
                params(),
                vec![DataSlotSpec::healthy(d0c)],
                vec![ParitySlotSpec::healthy(
                    p0c,
                    p0ic,
                    IntentInitMode::CreateClean,
                )],
            )
            .await
            .unwrap();
            core0.write(0, 0, &w0).await.unwrap();
            core0.settle().await.unwrap();
        });
    }

    // Poison d1, d2, and p0's expanded tail [d0_len..new_cover), and cleanly
    // resize p0's intent log to `new_cover` (matching `expand_parity_intent_clean`).
    d1.corrupt_durable(0, d1_len, &mut rng);
    d2.corrupt_durable(0, d2_len, &mut rng);
    p0.corrupt_durable(d0_len, new_cover - d0_len, &mut rng);
    {
        let p0ic = p0_int.clone();
        drive(&mut exe, async move {
            ferraid_sim::testkit::create_intent(&p0ic, REGION, new_cover, UUID, false)
                .await
                .unwrap();
        });
    }

    let open_all = |exe: &mut SimExecutor, d1_done: bool| {
        let d0c = d0.clone();
        let d1c = d1.clone();
        let d2c = d2.clone();
        let p0c = p0.clone();
        let p0ic = p0_int.clone();
        drive(exe, async move {
            let d1_spec = if d1_done {
                DataSlotSpec::healthy(d1c)
            } else {
                DataSlotSpec::clearing(d1c)
            };
            assemble_sim_core(
                params(),
                vec![
                    DataSlotSpec::healthy(d0c),
                    d1_spec,
                    DataSlotSpec::clearing(d2c),
                ],
                vec![ParitySlotSpec::healthy(
                    p0c,
                    p0ic,
                    IntentInitMode::OpenOrRecreate,
                )],
            )
            .await
            .unwrap()
        })
    };

    // --- Boot 1: Advance Payload halfway, checkpoint after flush, advance 1
    //     unflushed chunk, then POWER-CUT (`crash_unflushed`)! ---
    let (cp_d1_phase, cp_d1_cur, cp_d2_phase, cp_d2_cur) = {
        let core1 = open_all(&mut exe, false);
        let rec = {
            let c = core1.clone();
            drive(&mut exe, async move { c.recover().await.unwrap() })
        };
        assert!(rec.was_clean, "expanded clean intent log must boot clean");

        core1
            .start_clear_at_cursor(&[
                ClearTargetInit {
                    data_idx: 1,
                    phase: ClearPhase::Payload,
                    cursor_bytes: 0,
                },
                ClearTargetInit {
                    data_idx: 2,
                    phase: ClearPhase::Payload,
                    cursor_bytes: 0,
                },
            ])
            .unwrap();

        let (s1, s2) = {
            let c = core1.clone();
            drive(&mut exe, async move {
                c.clear_step(REGION).await.unwrap();
                let fl = c.flush_clearing_disks().await;
                assert!(fl.iter().all(|(_, r)| r.is_ok()));
                let snaps = c.clear_disk_snapshots().unwrap();
                let s1 = snaps.iter().find(|s| s.data_idx == 1).copied().unwrap();
                let s2 = snaps.iter().find(|s| s.data_idx == 2).copied().unwrap();
                // Write one MORE unflushed chunk before power-cut!
                c.clear_step(CHUNK).await.unwrap();
                (s1, s2)
            })
        };
        assert_eq!(s1.phase, ClearPhase::Payload);
        assert_eq!(s1.cursor_bytes, REGION);
        assert_eq!(s2.phase, ClearPhase::Payload);
        assert_eq!(s2.cursor_bytes, REGION);
        (s1.phase, s1.cursor_bytes, s2.phase, s2.cursor_bytes)
    };
    for dev in [&d0, &d1, &d2, &p0, &p0_int] {
        dev.power_cut();
    }

    // --- Boot 2: Resume from flushed Payload checkpoint -> d1 promotes early,
    //     d2 enters ParityTail -> advance tail 1 chunk, flush & checkpoint, write
    //     1 more unflushed tail chunk, then POWER-CUT mid-ParityTail! ---
    let cp_d2_tail_cur = {
        let core2 = open_all(&mut exe, false);
        core2
            .start_clear_at_cursor(&[
                ClearTargetInit {
                    data_idx: 1,
                    phase: cp_d1_phase,
                    cursor_bytes: cp_d1_cur,
                },
                ClearTargetInit {
                    data_idx: 2,
                    phase: cp_d2_phase,
                    cursor_bytes: cp_d2_cur,
                },
            ])
            .unwrap();

        let c = core2.clone();
        drive(&mut exe, async move {
            // Step until d1 promotes and d2 transitions into ParityTail.
            loop {
                c.clear_step(CHUNK).await.unwrap();
                let snaps = c.clear_disk_snapshots().unwrap();
                let d2s = snaps.iter().find(|s| s.data_idx == 2).copied().unwrap();
                if d2s.phase == ClearPhase::ParityTail {
                    break;
                }
            }
            assert_eq!(health_for(&c, DiskRef::Data(1)), DiskHealth::Healthy);
            assert_eq!(health_for(&c, DiskRef::Data(2)), DiskHealth::Clearing);

            // Zero 1 tail chunk, flush parity tail (checkpoint), then zero 1 unflushed chunk.
            c.clear_step(CHUNK).await.unwrap();
            let flushed = c.flush_clear_parity_tail().await.unwrap();
            assert_eq!(flushed, d0_len + CHUNK);
            c.clear_step(CHUNK).await.unwrap();
            flushed
        })
    };
    for dev in [&d0, &d1, &d2, &p0, &p0_int] {
        dev.power_cut();
    }

    // --- Boot 3: Recover dirty tail region from crash, resume d2 from flushed
    //     ParityTail checkpoint, finish & verify 0 mismatches! ---
    {
        let core3 = open_all(&mut exe, true);
        let c = core3.clone();
        drive(&mut exe, async move {
            c.recover().await.unwrap();
            c.start_clear_at_cursor(&[ClearTargetInit {
                data_idx: 2,
                phase: ClearPhase::ParityTail,
                cursor_bytes: cp_d2_tail_cur,
            }])
            .unwrap();
            loop {
                let rep = c.clear_step(CHUNK).await.unwrap();
                if rep.progress.done {
                    break;
                }
            }
            assert_eq!(health_for(&c, DiskRef::Data(2)), DiskHealth::Healthy);
            c.settle().await.unwrap();
            let ver = c.verify_step(new_cover).await.unwrap();
            assert!(ver.progress.done);
            assert_eq!(ver.mismatched_bytes, 0);
        });
    }
    let zero1 = vec![0u8; d1_len as usize];
    let zero2 = vec![0u8; d2_len as usize];
    check_parity_against_images(
        &[&shadow0, &zero1, &zero2],
        std::slice::from_ref(&p0),
        512,
        1,
        None,
    )
    .expect("parity must match exact shadow after Payload & ParityTail power-cuts");

    // --- Part B: Corrupt/missing checkpoint fallback restarts from Payload @ 0
    //     and cleanly zeroes even poisoned prefix bytes ---
    let d3 = SimDev::new(d0_len, substream(seed, "pc-d3-corrupt-cp"));
    d3.corrupt_durable(0, d0_len, &mut rng);
    let core4 = {
        let d0c = d0.clone();
        let d1c = d1.clone();
        let d2c = d2.clone();
        let d3c = d3.clone();
        let p0c = p0.clone();
        let p0ic = p0_int.clone();
        drive(&mut exe, async move {
            assemble_sim_core(
                params(),
                vec![
                    DataSlotSpec::healthy(d0c),
                    DataSlotSpec::healthy(d1c),
                    DataSlotSpec::healthy(d2c),
                    DataSlotSpec::clearing(d3c),
                ],
                vec![ParitySlotSpec::healthy(
                    p0c,
                    p0ic,
                    IntentInitMode::OpenOrRecreate,
                )],
            )
            .await
            .unwrap()
        })
    };
    {
        let c = core4.clone();
        drive(&mut exe, async move {
            c.start_clear_at_cursor(&[ClearTargetInit {
                data_idx: 3,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            }])
            .unwrap();
            loop {
                let rep = c.clear_step(CHUNK).await.unwrap();
                if rep.progress.done {
                    break;
                }
            }
            c.settle().await.unwrap();
            let ver = c.verify_step(new_cover).await.unwrap();
            assert_eq!(ver.mismatched_bytes, 0);
        });
    }
    assert!(d3.durable_snapshot().iter().all(|&b| b == 0));
}

/// Durably pre-fill `dev[off..off + len)` with non-zero garbage bytes:
/// explicit `0xA5` sentinel bytes alternating with seeded non-zero random
/// bytes so stale-tail bugs fail loudly on both constant and pseudo-random
/// patterns.
fn fill_nonzero_garbage_durable(
    exe: &mut SimExecutor,
    dev: &SimDev,
    off: u64,
    len: u64,
    rng: &mut ChaCha8Rng,
) {
    let mut buf = AlignedBuf::new(len as usize);
    let half = buf.len() / 2;
    buf.as_mut_slice()[..half].fill(0xA5);
    rng.fill_bytes(&mut buf.as_mut_slice()[half..]);
    for b in &mut buf.as_mut_slice()[half..] {
        *b |= 1;
    }
    let d = dev.clone();
    drive(exe, async move {
        d.write_at(off, &buf).await.unwrap();
        d.flush().await.unwrap();
    });
    let snap = dev.durable_snapshot();
    assert!(
        snap[off as usize..(off + len) as usize]
            .iter()
            .all(|&b| b != 0),
        "precondition: pre-filled tail [{off}..{}) must be strictly non-zero",
        off + len
    );
}

#[test]
fn sim_online_clear_grow_over_nonzero_parity_tail_crash_p0_death_and_tail_reconstruct() {
    let _seed = sim_test_seed(
        "sim_online_clear_grow_over_nonzero_parity_tail_crash_p0_death_and_tail_reconstruct",
    );
    let seed = _seed.get();
    let mut rng = substream(seed, "tail-garbage-p0-death");
    let mut exe = SimExecutor::from_seed(seed);

    // Initial 2D + 2P (P, Q) with d0 = d1 = 2*REGION, parity sized for 5*REGION.
    let small_len = 2 * REGION;
    let large_len = 5 * REGION;
    let old_cover = small_len;
    let new_cover = large_len;

    let d0 = SimDev::new(small_len, substream(seed, "tg-d0"));
    let d1 = SimDev::new(small_len, substream(seed, "tg-d1"));
    let d2 = SimDev::new(large_len, substream(seed, "tg-d2"));
    let p0 = SimDev::new(parity_dev_len(new_cover, REGION), substream(seed, "tg-p0"));
    let p1 = SimDev::new(parity_dev_len(new_cover, REGION), substream(seed, "tg-p1"));
    let p0_int = SimDev::new(
        intent_dev_len(new_cover, REGION),
        substream(seed, "tg-p0-int"),
    );
    let p1_int = SimDev::new(
        intent_dev_len(new_cover, REGION),
        substream(seed, "tg-p1-int"),
    );

    // Populate live d0 and d1 and settle P and Q over [0..old_cover).
    let mut shadow0 = vec![0u8; small_len as usize];
    let mut shadow1 = vec![0u8; small_len as usize];
    {
        let w0 = make_buf(small_len as usize, &mut rng);
        let w1 = make_buf(small_len as usize, &mut rng);
        shadow0.copy_from_slice(w0.as_slice());
        shadow1.copy_from_slice(w1.as_slice());
        let (d0c, d1c, p0c, p1c, p0ic, p1ic) = (
            d0.clone(),
            d1.clone(),
            p0.clone(),
            p1.clone(),
            p0_int.clone(),
            p1_int.clone(),
        );
        drive(&mut exe, async move {
            let core0 = assemble_sim_core(
                params(),
                vec![DataSlotSpec::healthy(d0c), DataSlotSpec::healthy(d1c)],
                vec![
                    ParitySlotSpec::healthy(p0c, p0ic, IntentInitMode::CreateClean),
                    ParitySlotSpec::healthy(p1c, p1ic, IntentInitMode::CreateClean),
                ],
            )
            .await
            .unwrap();
            core0.write(0, 0, &w0).await.unwrap();
            core0.write(1, 0, &w1).await.unwrap();
            core0.settle().await.unwrap();
        });
    }

    // Explicitly pre-fill BOTH parity tails [old_cover..new_cover) AND the new
    // Clearing disk `d2` with explicit 0xA5 + seeded non-zero random garbage.
    fill_nonzero_garbage_durable(&mut exe, &p0, old_cover, new_cover - old_cover, &mut rng);
    fill_nonzero_garbage_durable(&mut exe, &p1, old_cover, new_cover - old_cover, &mut rng);
    fill_nonzero_garbage_durable(&mut exe, &d2, 0, large_len, &mut rng);

    // Cleanly expand P and Q intent logs to `new_cover` (matching `expand_parity_intent_clean`).
    for int_dev in [&p0_int, &p1_int] {
        let ic = int_dev.clone();
        drive(&mut exe, async move {
            ferraid_sim::testkit::create_intent(&ic, REGION, new_cover, UUID, false)
                .await
                .unwrap();
        });
    }

    // Track committed ArrayMeta + real sealed `checkpoints.state` bytes.
    let array_guid = PoolGuid::from_bytes(UUID).unwrap();
    let d0_pu = PayloadPartUuid::from_bytes([0x10; 16]).unwrap();
    let d1_pu = PayloadPartUuid::from_bytes([0x11; 16]).unwrap();
    let d2_pu = PayloadPartUuid::from_bytes([0x12; 16]).unwrap();
    let p0_pu = PayloadPartUuid::from_bytes([0x20; 16]).unwrap();
    let p1_pu = PayloadPartUuid::from_bytes([0x21; 16]).unwrap();
    let mut meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::Host,
        array_guid,
        array_name: PoolName::new("tailgrow").unwrap(),
        region_size: REGION,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                d0_pu,
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                small_len,
                None,
            ),
            MemberMeta::new_data(
                d1_pu,
                DataSlot::new(1).unwrap(),
                MemberState::Ok,
                small_len,
                None,
            ),
            MemberMeta::new_data(
                d2_pu,
                DataSlot::new(2).unwrap(),
                MemberState::Clearing,
                large_len,
                None,
            ),
            MemberMeta::new_parity(
                p0_pu,
                ParityKind::P,
                MemberState::Ok,
                new_cover,
                0,
                None,
                None,
            ),
            MemberMeta::new_parity(
                p1_pu,
                ParityKind::Q,
                MemberState::Ok,
                new_cover,
                0,
                None,
                None,
            ),
        ],
    };

    // --- Boot 1: finish Payload, enter ParityTail, zero 1 tail chunk, flush,
    //     seal `checkpoints.state`, write 1 unflushed chunk, POWER-CUT! ---
    let cp_page_bytes = {
        let (d0c, d1c, d2c, p0c, p1c, p0ic, p1ic) = (
            d0.clone(),
            d1.clone(),
            d2.clone(),
            p0.clone(),
            p1.clone(),
            p0_int.clone(),
            p1_int.clone(),
        );
        let core1 = drive(&mut exe, async move {
            assemble_sim_core(
                params(),
                vec![
                    DataSlotSpec::healthy(d0c),
                    DataSlotSpec::healthy(d1c),
                    DataSlotSpec::clearing(d2c),
                ],
                vec![
                    ParitySlotSpec::healthy(p0c, p0ic, IntentInitMode::OpenOrRecreate),
                    ParitySlotSpec::healthy(p1c, p1ic, IntentInitMode::OpenOrRecreate),
                ],
            )
            .await
            .unwrap()
        });
        let c = core1.clone();
        let flushed_tail = drive(&mut exe, async move {
            let rec = c.recover().await.unwrap();
            assert!(rec.was_clean);
            c.start_clear_at_cursor(&[ClearTargetInit {
                data_idx: 2,
                phase: ClearPhase::Payload,
                cursor_bytes: 0,
            }])
            .unwrap();
            loop {
                c.clear_step(REGION).await.unwrap();
                let s = c.clear_disk_snapshots().unwrap()[0];
                if s.phase == ClearPhase::ParityTail {
                    break;
                }
            }
            c.clear_step(CHUNK).await.unwrap();
            let flushed = c.flush_clear_parity_tail().await.unwrap();
            assert_eq!(flushed, old_cover + CHUNK);
            // Advance one MORE unflushed tail chunk before power-cut.
            c.clear_step(CHUNK).await.unwrap();
            flushed
        });
        let cp = TaskCheckpoints {
            array_guid,
            entries: vec![TaskCheckpoint {
                task_kind: TaskKind::ClearData,
                clean_pause: false,
                phase: CLEAR_PHASE_PARITY_TAIL,
                old_part_uuid: d2_pu,
                new_part_uuid: d2_pu,
                new_meta_part_uuid: None,
                new_intent_part_uuid: None,
                cursor_bytes: flushed_tail,
                parity_epoch: 0,
            }],
        };
        cp.encode_page()
            .expect("encode valid checkpoints.state page")
    };
    for dev in [&d0, &d1, &d2, &p0, &p1, &p0_int, &p1_int] {
        dev.power_cut();
    }

    // --- Boot 2: decode `checkpoints.state`, resume `ParityTail`, kill `P0`
    //     mid-`ParityTail` -> fence `P0` (`Failed`, `parity_epoch == 1`) before
    //     advancing checkpoint / promoting `d2`, finish across surviving `Q`! ---
    let decoded_cp =
        TaskCheckpoints::decode_page(&cp_page_bytes).expect("decode checkpoints.state");
    assert_eq!(decoded_cp.entries.len(), 1);
    let entry = &decoded_cp.entries[0];
    let resume_cursor = match compute_resume_plan(
        entry,
        MemberRole::Data,
        meta.member(d2_pu).unwrap().state,
        0,
        None,
        REGION,
    ) {
        ResumeDecision::ResumeAt(cur) => cur,
        other => panic!("expected ResumeAt for ClearData ParityTail, got {other:?}"),
    };
    assert_eq!(entry.phase, CLEAR_PHASE_PARITY_TAIL);
    assert_eq!(resume_cursor, old_cover + CHUNK);

    let core2 = {
        let (d0c, d1c, d2c, p0c, p1c, p0ic, p1ic) = (
            d0.clone(),
            d1.clone(),
            d2.clone(),
            p0.clone(),
            p1.clone(),
            p0_int.clone(),
            p1_int.clone(),
        );
        drive(&mut exe, async move {
            assemble_sim_core(
                params(),
                vec![
                    DataSlotSpec::healthy(d0c),
                    DataSlotSpec::healthy(d1c),
                    DataSlotSpec::clearing(d2c),
                ],
                vec![
                    ParitySlotSpec::healthy(p0c, p0ic, IntentInitMode::OpenOrRecreate),
                    ParitySlotSpec::healthy(p1c, p1ic, IntentInitMode::OpenOrRecreate),
                ],
            )
            .await
            .unwrap()
        })
    };

    // Recover any dirty tail region from Boot 1's crash first, then resume ParityTail.
    {
        let c = core2.clone();
        let entry_phase = entry.phase;
        drive(&mut exe, async move {
            c.recover().await.unwrap();
            c.start_clear_at_cursor(&[ClearTargetInit {
                data_idx: 2,
                phase: ClearPhase::from_wire(entry_phase).unwrap(),
                cursor_bytes: resume_cursor,
            }])
            .unwrap();
            // Step 1 chunk with both P0 and Q healthy, then inject permanent EIO on P0!
            c.clear_step(CHUNK).await.unwrap();
        });
    }
    p0.set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });

    // Next `clear_step` hits fatal EIO on P0 -> P0 transitions to Failed while Q survives.
    {
        let c = core2.clone();
        drive(&mut exe, async move {
            c.clear_step(CHUNK).await.unwrap();
        });
    }
    assert_eq!(health_for(&core2, DiskRef::Parity(0)), DiskHealth::Failed);
    assert_eq!(health_for(&core2, DiskRef::Parity(1)), DiskHealth::Healthy);
    assert_eq!(health_for(&core2, DiskRef::Data(2)), DiskHealth::Clearing);

    // Enforce the ParityTail fencing barrier BEFORE advancing checkpoint or promoting d2:
    // fence runtime-failed P0 (`MemberState::Failed` + `parity_epoch += 1`).
    meta.fail_parity_members_bumping_epoch(&[p0_pu]).unwrap();
    let p0_meta = meta.member(p0_pu).unwrap();
    assert_eq!(p0_meta.state, MemberState::Failed);
    assert_eq!(p0_meta.parity_epoch(), 1);
    assert_eq!(meta.member(d2_pu).unwrap().state, MemberState::Clearing);

    // Finish remaining ParityTail across surviving Q and promote d2 -> Healthy/Ok.
    {
        let c = core2.clone();
        drive(&mut exe, async move {
            loop {
                let rep = c.clear_step(CHUNK).await.unwrap();
                if rep.progress.done {
                    break;
                }
            }
        });
    }
    assert_eq!(health_for(&core2, DiskRef::Data(2)), DiskHealth::Healthy);
    meta.members
        .iter_mut()
        .find(|m| m.part_uuid == d2_pu)
        .unwrap()
        .state = MemberState::Ok;

    // Q's entire expanded tail [old_cover..new_cover) MUST be strictly 0x00,
    // while failed P0 STILL holds unzeroed non-zero garbage in its upper tail
    // (confirming why the epoch-fencing barrier is load-bearing).
    assert!(
        p1.durable_snapshot()[old_cover as usize..new_cover as usize]
            .iter()
            .all(|&b| b == 0),
        "surviving Q parity tail must be completely zeroed after ParityTail completion"
    );
    assert!(
        p0.durable_snapshot()[(new_cover - CHUNK) as usize..new_cover as usize]
            .iter()
            .any(|&b| b != 0),
        "failed P0 must retain unzeroed upper tail proving epoch fencing was essential"
    );

    // Post-promotion guest writes into d2's grown tail [old_cover..new_cover)
    // AND prefix [0..old_cover), flushed & settled with surviving Q.
    let mut shadow2 = vec![0u8; large_len as usize];
    let tail_write = make_buf((new_cover - old_cover) as usize, &mut rng);
    let prefix_write = make_buf(CHUNK as usize, &mut rng);
    shadow2[0..CHUNK as usize].copy_from_slice(prefix_write.as_slice());
    shadow2[old_cover as usize..new_cover as usize].copy_from_slice(tail_write.as_slice());
    {
        let c = core2.clone();
        drive(&mut exe, async move {
            c.write(2, 0, &prefix_write).await.unwrap();
            c.write(2, old_cover, &tail_write).await.unwrap();
            c.flush(2).await.unwrap();
            c.settle().await.unwrap();
        });
    }

    // Fail newly promoted d2 while P0 is STILL failed: surviving Q alone MUST
    // reconstruct d2 across BOTH prefix and the entire grown tail [old_cover..new_cover)!
    core2.fail_disk(DiskRef::Data(2));
    assert_eq!(health_for(&core2, DiskRef::Data(2)), DiskHealth::Failed);
    let got_d2 = {
        let c = core2.clone();
        drive(&mut exe, async move {
            let mut buf = AlignedBuf::new(large_len as usize);
            c.read(2, 0, &mut buf).await.unwrap();
            buf
        })
    };
    assert_eq!(
        got_d2.as_slice(),
        shadow2.as_slice(),
        "degraded reconstruction of newly promoted d2 via surviving Q must match bit-for-bit across prefix AND grown tail"
    );

    // Replace/sync fenced P0 onto a fresh replacement device at `parity_epoch == 1`,
    // reopen with all 3 data disks + rebuilt P0 + Q, and assert full `verify` has 0 mismatches!
    let p0_new = SimDev::new(
        parity_dev_len(new_cover, REGION),
        substream(seed, "tg-p0-new"),
    );
    fill_nonzero_garbage_durable(&mut exe, &p0_new, 0, new_cover, &mut rng);
    let p0_new_int = SimDev::new(
        intent_dev_len(new_cover, REGION),
        substream(seed, "tg-p0-new-int"),
    );
    let core3 = {
        let (d0c, d1c, d2c, p0nc, p0nic, p1c, p1ic) = (
            d0.clone(),
            d1.clone(),
            d2.clone(),
            p0_new.clone(),
            p0_new_int.clone(),
            p1.clone(),
            p1_int.clone(),
        );
        drive(&mut exe, async move {
            assemble_sim_core(
                params(),
                vec![
                    DataSlotSpec::healthy(d0c),
                    DataSlotSpec::healthy(d1c),
                    DataSlotSpec::healthy(d2c),
                ],
                vec![
                    ParitySlotSpec::syncing(p0nc, p0nic),
                    ParitySlotSpec::healthy(p1c, p1ic, IntentInitMode::OpenOrRecreate),
                ],
            )
            .await
            .unwrap()
        })
    };
    {
        let c = core3.clone();
        drive(&mut exe, async move {
            c.start_parity_sync_at_cursor(&[(0, 0)]).unwrap();
            loop {
                let rep = c.rebuild_step(REGION).await.unwrap();
                if rep.progress.done {
                    break;
                }
            }
            c.settle().await.unwrap();
            let ver = c.verify_step(new_cover).await.unwrap();
            assert!(ver.progress.done);
            assert_eq!(ver.mismatched_bytes, 0);
        });
    }
    check_parity_against_images(&[&shadow0, &shadow1, &shadow2], &[p0_new, p1], 512, 2, None)
        .expect("full P+Q parity must match all 3 disks including grown tail with 0 mismatches");
}

#[test]
fn sim_online_clear_shrink_then_grow_over_stale_nonzero_parity_tail() {
    let _seed = sim_test_seed("sim_online_clear_shrink_then_grow_over_stale_nonzero_parity_tail");
    let seed = _seed.get();
    let mut rng = substream(seed, "shrink-then-grow");
    let mut exe = SimExecutor::from_seed(seed);

    let small_len = 2 * REGION;
    let large_len = 5 * REGION;

    for precleared in [false, true] {
        let tag = if precleared { "precleared" } else { "clearing" };
        let d0 = SimDev::new(small_len, substream(seed, &format!("stg-{tag}-d0")));
        let d1_old = SimDev::new(large_len, substream(seed, &format!("stg-{tag}-d1-old")));
        let p0 = SimDev::new(
            parity_dev_len(large_len, REGION),
            substream(seed, &format!("stg-{tag}-p0")),
        );
        let p1 = SimDev::new(
            parity_dev_len(large_len, REGION),
            substream(seed, &format!("stg-{tag}-p1")),
        );
        let p0_int = SimDev::new(
            intent_dev_len(large_len, REGION),
            substream(seed, &format!("stg-{tag}-p0-int")),
        );
        let p1_int = SimDev::new(
            intent_dev_len(large_len, REGION),
            substream(seed, &format!("stg-{tag}-p1-int")),
        );

        // 1. Start with small d0 (2*REGION) + large d1_old (5*REGION) + P + Q.
        //    Write non-zero random data across ALL of d0 AND ALL of d1_old so
        //    both P and Q hold non-zero parity bytes in [small_len..large_len).
        let mut shadow0 = vec![0u8; small_len as usize];
        {
            let w0 = make_buf(small_len as usize, &mut rng);
            let w1 = make_buf(large_len as usize, &mut rng);
            shadow0.copy_from_slice(w0.as_slice());
            let (d0c, d1c, p0c, p1c, p0ic, p1ic) = (
                d0.clone(),
                d1_old.clone(),
                p0.clone(),
                p1.clone(),
                p0_int.clone(),
                p1_int.clone(),
            );
            drive(&mut exe, async move {
                let core0 = assemble_sim_core(
                    params(),
                    vec![DataSlotSpec::healthy(d0c), DataSlotSpec::healthy(d1c)],
                    vec![
                        ParitySlotSpec::healthy(p0c, p0ic, IntentInitMode::CreateClean),
                        ParitySlotSpec::healthy(p1c, p1ic, IntentInitMode::CreateClean),
                    ],
                )
                .await
                .unwrap();
                core0.write(0, 0, &w0).await.unwrap();
                core0.write(1, 0, &w1).await.unwrap();
                core0.settle().await.unwrap();
            });
        }
        assert!(
            p0.durable_snapshot()[small_len as usize..large_len as usize]
                .iter()
                .any(|&b| b != 0)
                && p1.durable_snapshot()[small_len as usize..large_len as usize]
                    .iter()
                    .any(|&b| b != 0),
            "{tag}: P and Q upper tails must contain non-zero parity bytes from d1_old"
        );

        // 2. Fail & remove d1_old: shrink array to [d0] (`small_len`), recreate
        //    parity intent logs all-dirty at `small_len`, and run recovery over
        //    [0..small_len) — leaving old non-zero parity bytes untouched in
        //    [small_len..large_len)!
        {
            let (d0c, p0c, p1c, p0ic, p1ic) = (
                d0.clone(),
                p0.clone(),
                p1.clone(),
                p0_int.clone(),
                p1_int.clone(),
            );
            drive(&mut exe, async move {
                ferraid_sim::testkit::create_intent(&p0ic, REGION, small_len, UUID, true)
                    .await
                    .unwrap();
                ferraid_sim::testkit::create_intent(&p1ic, REGION, small_len, UUID, true)
                    .await
                    .unwrap();
                let shrunk = assemble_sim_core(
                    params(),
                    vec![DataSlotSpec::healthy(d0c)],
                    vec![
                        ParitySlotSpec::healthy(p0c, p0ic, IntentInitMode::OpenOrRecreate),
                        ParitySlotSpec::healthy(p1c, p1ic, IntentInitMode::OpenOrRecreate),
                    ],
                )
                .await
                .unwrap();
                let rec = shrunk.recover().await.unwrap();
                assert!(!rec.was_clean);
                assert_eq!(rec.bytes_rewritten, small_len);
                shrunk.settle().await.unwrap();
            });
        }
        assert!(
            p0.durable_snapshot()[small_len as usize..large_len as usize]
                .iter()
                .any(|&b| b != 0)
                && p1.durable_snapshot()[small_len as usize..large_len as usize]
                    .iter()
                    .any(|&b| b != 0),
            "{tag}: stale non-zero parity bytes must remain in [small_len..large_len) after shrink"
        );

        // 3. Re-grow with a new larger disk `d1_new` (5*REGION):
        //    - Clearing path: poisoned `d1_new`, clean expanded intent log, online `Clear`.
        //    - Precleared path: all-zero `d1_new`, tail-only dirty intent log (`mark_parity_tail_dirty`).
        let d1_new = SimDev::new(large_len, substream(seed, &format!("stg-{tag}-d1-new")));
        if !precleared {
            fill_nonzero_garbage_durable(&mut exe, &d1_new, 0, large_len, &mut rng);
        }
        for int_dev in [&p0_int, &p1_int] {
            let ic = int_dev.clone();
            drive(&mut exe, async move {
                let log = ferraid_sim::testkit::create_intent(&ic, REGION, large_len, UUID, false)
                    .await
                    .unwrap();
                if precleared {
                    let tail_start = small_len / REGION;
                    let tail_end = large_len.div_ceil(REGION);
                    log.mark_dirty(tail_start..tail_end).await.unwrap();
                }
            });
        }

        let grown = {
            let (d0c, d1c, p0c, p1c, p0ic, p1ic) = (
                d0.clone(),
                d1_new.clone(),
                p0.clone(),
                p1.clone(),
                p0_int.clone(),
                p1_int.clone(),
            );
            drive(&mut exe, async move {
                let d1_spec = if precleared {
                    DataSlotSpec::healthy(d1c)
                } else {
                    DataSlotSpec::clearing(d1c)
                };
                assemble_sim_core(
                    params(),
                    vec![DataSlotSpec::healthy(d0c), d1_spec],
                    vec![
                        ParitySlotSpec::healthy(p0c, p0ic, IntentInitMode::OpenOrRecreate),
                        ParitySlotSpec::healthy(p1c, p1ic, IntentInitMode::OpenOrRecreate),
                    ],
                )
                .await
                .unwrap()
            })
        };

        {
            let c = grown.clone();
            drive(&mut exe, async move {
                let rec = c.recover().await.unwrap();
                if precleared {
                    assert!(!rec.was_clean);
                    assert_eq!(rec.progress.total, (large_len - small_len) / REGION);
                    assert_eq!(rec.bytes_rewritten, large_len - small_len);
                } else {
                    assert!(rec.was_clean);
                    c.start_clear_at_cursor(&[ClearTargetInit {
                        data_idx: 1,
                        phase: ClearPhase::Payload,
                        cursor_bytes: 0,
                    }])
                    .unwrap();
                    loop {
                        let rep = c.clear_step(CHUNK).await.unwrap();
                        if rep.progress.done {
                            break;
                        }
                    }
                }
                c.settle().await.unwrap();
            });
        }
        assert_eq!(health_for(&grown, DiskRef::Data(1)), DiskHealth::Healthy);
        // Right after clear / tail recovery, upper parity tail [small_len..large_len) is zeroed!
        assert!(
            p0.durable_snapshot()[small_len as usize..large_len as usize]
                .iter()
                .all(|&b| b == 0)
                && p1.durable_snapshot()[small_len as usize..large_len as usize]
                    .iter()
                    .all(|&b| b == 0),
            "{tag}: parity tails must be cleanly zeroed over stale bytes after grow"
        );

        // 4. Write fresh non-zero guest data into d1_new (both prefix and upper tail),
        //    settle, verify 0 mismatches, and confirm clean degraded reconstruction
        //    across the ENTIRE grown extent [0..large_len)!
        let mut shadow1 = vec![0u8; large_len as usize];
        let w_pref = make_buf(CHUNK as usize, &mut rng);
        let w_tail = make_buf((large_len - small_len) as usize, &mut rng);
        shadow1[0..CHUNK as usize].copy_from_slice(w_pref.as_slice());
        shadow1[small_len as usize..large_len as usize].copy_from_slice(w_tail.as_slice());
        {
            let c = grown.clone();
            drive(&mut exe, async move {
                c.write(1, 0, &w_pref).await.unwrap();
                c.write(1, small_len, &w_tail).await.unwrap();
                c.flush(1).await.unwrap();
                c.settle().await.unwrap();
                let ver = c.verify_step(large_len).await.unwrap();
                assert!(ver.progress.done);
                assert_eq!(ver.mismatched_bytes, 0);
            });
        }
        check_parity_against_images(
            &[&shadow0, &shadow1],
            &[p0.clone(), p1.clone()],
            512,
            2,
            None,
        )
        .unwrap_or_else(|e| panic!("{tag}: parity check failed after shrink-then-grow: {e}"));

        // Degraded reconstruction of `d1_new` across the entire [0..large_len) extent.
        grown.fail_disk(DiskRef::Data(1));
        let recon = {
            let c = grown.clone();
            drive(&mut exe, async move {
                let mut buf = AlignedBuf::new(large_len as usize);
                c.read(1, 0, &mut buf).await.unwrap();
                buf
            })
        };
        assert_eq!(
            recon.as_slice(),
            shadow1.as_slice(),
            "{tag}: degraded reconstruction of grown disk must match bit-for-bit across entire extent"
        );
    }
}

#[test]
fn sim_online_clear_mixed_size_parallel_over_nonzero_parity_tail_garbage() {
    let _seed =
        sim_test_seed("sim_online_clear_mixed_size_parallel_over_nonzero_parity_tail_garbage");
    let seed = _seed.get();
    let mut rng = substream(seed, "mixed-parallel-tail");
    let mut exe = SimExecutor::from_seed(seed);

    let small_len = 2 * REGION;
    let large_len = 5 * REGION;

    let d0 = SimDev::new(small_len, substream(seed, "mp-d0"));
    let d1_small = SimDev::new(small_len, substream(seed, "mp-d1-small"));
    let d2_large = SimDev::new(large_len, substream(seed, "mp-d2-large"));
    let p0 = SimDev::new(parity_dev_len(large_len, REGION), substream(seed, "mp-p0"));
    let p1 = SimDev::new(parity_dev_len(large_len, REGION), substream(seed, "mp-p1"));
    let p0_int = SimDev::new(
        intent_dev_len(large_len, REGION),
        substream(seed, "mp-p0-int"),
    );
    let p1_int = SimDev::new(
        intent_dev_len(large_len, REGION),
        substream(seed, "mp-p1-int"),
    );

    // Seed initial 1D + 2P pool at `small_len`.
    let mut shadow0 = vec![0u8; small_len as usize];
    {
        let w0 = make_buf(small_len as usize, &mut rng);
        shadow0.copy_from_slice(w0.as_slice());
        let (d0c, p0c, p1c, p0ic, p1ic) = (
            d0.clone(),
            p0.clone(),
            p1.clone(),
            p0_int.clone(),
            p1_int.clone(),
        );
        drive(&mut exe, async move {
            let core0 = assemble_sim_core(
                params(),
                vec![DataSlotSpec::healthy(d0c)],
                vec![
                    ParitySlotSpec::healthy(p0c, p0ic, IntentInitMode::CreateClean),
                    ParitySlotSpec::healthy(p1c, p1ic, IntentInitMode::CreateClean),
                ],
            )
            .await
            .unwrap();
            core0.write(0, 0, &w0).await.unwrap();
            core0.settle().await.unwrap();
        });
    }

    // Pre-fill BOTH parity tails [small_len..large_len) and both Clearing disks
    // with explicit 0xA5 + seeded non-zero random garbage.
    fill_nonzero_garbage_durable(&mut exe, &p0, small_len, large_len - small_len, &mut rng);
    fill_nonzero_garbage_durable(&mut exe, &p1, small_len, large_len - small_len, &mut rng);
    fill_nonzero_garbage_durable(&mut exe, &d1_small, 0, small_len, &mut rng);
    fill_nonzero_garbage_durable(&mut exe, &d2_large, 0, large_len, &mut rng);

    for int_dev in [&p0_int, &p1_int] {
        let ic = int_dev.clone();
        drive(&mut exe, async move {
            ferraid_sim::testkit::create_intent(&ic, REGION, large_len, UUID, false)
                .await
                .unwrap();
        });
    }

    let core = {
        let (d0c, d1c, d2c, p0c, p1c, p0ic, p1ic) = (
            d0.clone(),
            d1_small.clone(),
            d2_large.clone(),
            p0.clone(),
            p1.clone(),
            p0_int.clone(),
            p1_int.clone(),
        );
        drive(&mut exe, async move {
            assemble_sim_core(
                params(),
                vec![
                    DataSlotSpec::healthy(d0c),
                    DataSlotSpec::clearing(d1c),
                    DataSlotSpec::clearing(d2c),
                ],
                vec![
                    ParitySlotSpec::healthy(p0c, p0ic, IntentInitMode::OpenOrRecreate),
                    ParitySlotSpec::healthy(p1c, p1ic, IntentInitMode::OpenOrRecreate),
                ],
            )
            .await
            .unwrap()
        })
    };

    core.start_clear_at_cursor(&[
        ClearTargetInit {
            data_idx: 1,
            phase: ClearPhase::Payload,
            cursor_bytes: 0,
        },
        ClearTargetInit {
            data_idx: 2,
            phase: ClearPhase::Payload,
            cursor_bytes: 0,
        },
    ])
    .unwrap();

    // Step until smaller `d1_small` promotes early while `d2_large` is still Clearing!
    {
        let c = core.clone();
        drive(&mut exe, async move {
            loop {
                c.clear_step(CHUNK).await.unwrap();
                if health_for(&c, DiskRef::Data(1)) == DiskHealth::Healthy {
                    break;
                }
            }
        });
    }
    assert_eq!(health_for(&core, DiskRef::Data(1)), DiskHealth::Healthy);
    assert_eq!(
        health_for(&core, DiskRef::Data(2)),
        DiskHealth::Clearing,
        "larger d2_large must still be Clearing when smaller d1_small promotes early"
    );

    // Immediately issue live guest writes to early-promoted `d1_small` WHILE
    // `d2_large` finishes its Payload + ParityTail over the pre-filled garbage!
    let mut shadow1 = vec![0u8; small_len as usize];
    let w1_live = make_buf(small_len as usize, &mut rng);
    shadow1.copy_from_slice(w1_live.as_slice());
    {
        let c = core.clone();
        drive(&mut exe, async move {
            c.write(1, 0, &w1_live).await.unwrap();
            c.flush(1).await.unwrap();
            loop {
                let rep = c.clear_step(CHUNK).await.unwrap();
                if rep.progress.done {
                    break;
                }
            }
        });
    }
    assert_eq!(health_for(&core, DiskRef::Data(2)), DiskHealth::Healthy);
    assert!(d2_large.durable_snapshot().iter().all(|&b| b == 0));

    // Write live guest data across `d2_large` (prefix AND grown tail), settle,
    // and verify 0 mismatches across the entire grown array.
    let mut shadow2 = vec![0u8; large_len as usize];
    let w2_all = make_buf(large_len as usize, &mut rng);
    shadow2.copy_from_slice(w2_all.as_slice());
    {
        let c = core.clone();
        drive(&mut exe, async move {
            c.write(2, 0, &w2_all).await.unwrap();
            c.flush(2).await.unwrap();
            c.settle().await.unwrap();
            let ver = c.verify_step(large_len).await.unwrap();
            assert!(ver.progress.done);
            assert_eq!(ver.mismatched_bytes, 0);
        });
    }
    check_parity_against_images(&[&shadow0, &shadow1, &shadow2], &[p0, p1], 512, 2, None)
        .expect("P+Q must match d0 + early-promoted d1_small + tail-grown d2_large");

    // Fail BOTH d1_small and d2_large simultaneously (P+Q tolerates 2 failures)
    // and verify exact degraded reconstruction across both disks including d2's tail!
    core.fail_disk(DiskRef::Data(1));
    core.fail_disk(DiskRef::Data(2));
    let (got1, got2) = {
        let c = core.clone();
        drive(&mut exe, async move {
            let mut b1 = AlignedBuf::new(small_len as usize);
            let mut b2 = AlignedBuf::new(large_len as usize);
            c.read(1, 0, &mut b1).await.unwrap();
            c.read(2, 0, &mut b2).await.unwrap();
            (b1, b2)
        })
    };
    assert_eq!(got1.as_slice(), shadow1.as_slice());
    assert_eq!(got2.as_slice(), shadow2.as_slice());
}
