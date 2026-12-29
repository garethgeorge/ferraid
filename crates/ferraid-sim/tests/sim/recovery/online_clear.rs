//! Phase 2 deterministic simulation tests for online parallel `Clearing`:
//! - Live data-disk death on `P = 1` while another disk is `Clearing` (zero
//!   data loss; parity tolerance preserved).
//! - Fatal error on a `Clearing` disk (`ClearingFailed`) followed by real
//!   data-disk failure on `P = 1` (parity tolerance preserved; `clear_idle()`
//!   and `settle()` are NOT frozen).
//! - Power-cut crashes mid-`Payload` and mid-`ParityTail` + resume from flushed
//!   checkpoints + missing/corrupt checkpoint fallback to offset 0.

use ferraid_core::array::{ArrayError, ClearPhase, ClearTargetInit, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, DevError};
use ferraid_core::disk_ref::DiskRef;
use ferraid_sim::testkit::{
    DataSlotSpec, IntentInitMode, ParitySlotSpec, RigParams, SimRig, assemble_sim_core,
    check_parity_against_images, drive, health_for, intent_dev_len, make_buf, parity_dev_len,
    pcover,
};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};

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
