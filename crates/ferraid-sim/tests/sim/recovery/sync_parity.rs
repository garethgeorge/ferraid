//! Phase 1 deterministic simulation tests for online single-pass parallel
//! parity sync (`ParityMemberInit::Syncing` / `start_parity_sync_at_cursor`),
//! `healthy_dirty_region_union()` boot-recovery isolation, `TaskCheckpoints`
//! crash/resume fencing, and absent `Syncing` parity R/W degraded fencing.

use ferraid_core::array::DiskHealth;
use ferraid_core::blockdev::{AlignedBuf, BlockDev, MaybeFilled};
use ferraid_core::checkpoints::{
    DecodedTaskCheckpoints, ResumeDecision, TaskCheckpoint, TaskCheckpoints, TaskKind,
    compute_resume_plan,
};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta,
    MemberRole, MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_sim::testkit::{
    DataSlotSpec, IntentInitMode, ParitySlotSpec, RigParams, SimRig, assemble_sim_core,
    check_parity_against_images, drive, health_for, intent_dev_len, make_buf, metrics_for,
    parity_dev_len, pcover,
};
use ferraid_sim::{SimDev, SimExecutor, sim_test_seed, substream};

const CHUNK: u64 = 8 * 1024;
const REGION: u64 = 32 * 1024;
const UUID: [u8; 16] = [0x61; 16];

fn params() -> RigParams {
    RigParams::new(REGION, UUID)
}

#[test]
fn sim_sync_parity_p_stays_healthy_and_recovers_failed_data_without_reading_syncing_q() {
    let _seed = sim_test_seed(
        "sim_sync_parity_p_stays_healthy_and_recovers_failed_data_without_reading_syncing_q",
    );
    let seed = _seed.get();
    let mut rng = substream(seed, "sync-p-healthy");
    let mut exe = SimExecutor::from_seed(seed);

    let data_lens = [4 * REGION, 4 * REGION];
    let pc = pcover(&data_lens, 512);
    let rig = drive(&mut exe, async move {
        SimRig::build(seed, &data_lens, 1, params()).await.unwrap()
    });

    // Populate D0 and D1 and settle P cleanly.
    let mut shadow = vec![vec![0u8; data_lens[0] as usize]; 2];
    {
        let c = rig.core.clone();
        let w0 = make_buf(REGION as usize, &mut rng);
        let w1 = make_buf(REGION as usize, &mut rng);
        shadow[0][..REGION as usize].copy_from_slice(w0.as_slice());
        shadow[1][..REGION as usize].copy_from_slice(w1.as_slice());
        let w0_r2 = make_buf(CHUNK as usize, &mut rng);
        shadow[0][(2 * REGION) as usize..(2 * REGION + CHUNK) as usize]
            .copy_from_slice(w0_r2.as_slice());
        drive(&mut exe, async move {
            c.settle().await.unwrap();
            c.write(0, 0, &w0).await.unwrap();
            c.write(1, 0, &w1).await.unwrap();
            c.write(0, 2 * REGION, &w0_r2).await.unwrap();
            c.settle().await.unwrap();
        });
    }

    // Add a poisoned Syncing Q parity disk (all-dirty intent log, garbage payload).
    let q_dev = SimDev::new(parity_dev_len(pc, REGION), substream(seed, "q-dev"));
    q_dev.corrupt_durable(0, pc, &mut rng);
    let q_intent = SimDev::new(intent_dev_len(pc, REGION), substream(seed, "q-int"));

    // Boot degraded with Data(0) Failed/Absent, P Healthy+clean, Q Syncing (all-dirty).
    let core = {
        let d1 = rig.data[1].clone();
        let p0 = rig.parity[0].clone();
        let p0_int = rig.intents[0].clone();
        let q = q_dev.clone();
        let qi = q_intent.clone();
        drive(&mut exe, async move {
            assemble_sim_core(
                params(),
                vec![
                    DataSlotSpec::failed(data_lens[0], 512),
                    DataSlotSpec::healthy(d1),
                ],
                vec![
                    ParitySlotSpec::healthy(p0, p0_int, IntentInitMode::OpenOrRecreate),
                    ParitySlotSpec::syncing(q, qi),
                ],
            )
            .await
            .unwrap()
        })
    };

    assert_eq!(health_for(&core, DiskRef::Data(0)), DiskHealth::Failed);
    assert_eq!(health_for(&core, DiskRef::Parity(0)), DiskHealth::Healthy);
    assert_eq!(health_for(&core, DiskRef::Parity(1)), DiskHealth::Syncing);

    // CRITICAL invariant: healthy_dirty_region_union() MUST be empty (Q's all-dirty
    // log must NOT trigger boot recovery or false dirty-degraded warnings).
    assert_eq!(
        core.healthy_dirty_region_union().count_ones(),
        0,
        "Syncing Q's all-dirty intent log must be excluded from healthy_dirty_region_union"
    );
    assert!(
        core.dirty_region_union().count_ones() > 0,
        "precondition: Q's own intent log is all-dirty"
    );

    // Boot recovery must return immediately as clean (0 regions recovered).
    let rec = {
        let c = core.clone();
        drive(&mut exe, async move { c.recover().await.unwrap() })
    };
    assert!(rec.was_clean, "expected clean boot recovery, got {rec:?}");
    assert_eq!(rec.bytes_rewritten, 0);

    // Degraded reads on failed Data(0) must reconstruct exact original data from
    // Data(1) + Healthy P WITHOUT ever reading uninitialized Syncing Q.
    for &(off, len) in &[(0u64, REGION as usize), (2 * REGION, CHUNK as usize)] {
        let c = core.clone();
        let got = drive(&mut exe, async move {
            let mut buf = MaybeFilled::new_unfilled(len);
            c.read(0, off, &mut buf).await.unwrap();
            buf.into_aligned().unwrap()
        });
        assert_eq!(
            got.as_slice(),
            &shadow[0][off as usize..off as usize + len],
            "failed data-0 must reconstruct accurately from Healthy P"
        );
    }
    assert_eq!(
        metrics_for(&core, DiskRef::Parity(1)).dev_reads,
        0,
        "uninitialized Syncing Q must NEVER be read during degraded reads or boot recovery"
    );

    // Now test genuine dirty region 0 on P alongside Syncing Q:
    // recovery must scan ONLY region 0 (not Q's all-dirty regions 1..4) and write
    // region 0 to BOTH P and Q.
    {
        let p0_int = rig.intents[0].clone();
        drive(&mut exe, async move {
            let log = ferraid_core::intent::IntentLog::open(p0_int).await.unwrap();
            log.mark_dirty(0..1).await.unwrap();
        });
    }
    let core2 = {
        let d0 = rig.data[0].clone();
        let d1 = rig.data[1].clone();
        let p0 = rig.parity[0].clone();
        let p0_int = rig.intents[0].clone();
        let q = q_dev.clone();
        let qi = q_intent.clone();
        drive(&mut exe, async move {
            assemble_sim_core(
                params(),
                vec![DataSlotSpec::healthy(d0), DataSlotSpec::healthy(d1)],
                vec![
                    ParitySlotSpec::healthy(p0, p0_int, IntentInitMode::OpenOrRecreate),
                    ParitySlotSpec::syncing(q, qi),
                ],
            )
            .await
            .unwrap()
        })
    };
    assert_eq!(
        core2
            .healthy_dirty_region_union()
            .ones()
            .collect::<Vec<_>>(),
        vec![0]
    );
    let rec2 = {
        let c = core2.clone();
        drive(&mut exe, async move { c.recover().await.unwrap() })
    };
    assert!(!rec2.was_clean);
    assert_eq!(rec2.progress.total, 1);
    assert_eq!(rec2.bytes_rewritten, REGION);
    assert_eq!(metrics_for(&core2, DiskRef::Parity(1)).dev_reads, 0);
    assert!(
        metrics_for(&core2, DiskRef::Parity(1)).dev_writes > 0,
        "genuine dirty region 0 must still be written to writable Syncing Q"
    );
}

#[test]
fn sim_sync_parity_single_pass_parallel_qr_and_asymmetric_resume() {
    let _seed = sim_test_seed("sim_sync_parity_single_pass_parallel_qr_and_asymmetric_resume");
    let seed = _seed.get();
    let mut rng = substream(seed, "sync-qr-parallel");
    let mut exe = SimExecutor::from_seed(seed);

    let data_lens = [3 * REGION, 3 * REGION];
    let pc = pcover(&data_lens, 512);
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

    // --- Part A: Single-pass parallel Q+R sync verifies exact 1x data-read pass ---
    let q_dev = SimDev::new(parity_dev_len(pc, REGION), substream(seed, "qr-q"));
    let r_dev = SimDev::new(parity_dev_len(pc, REGION), substream(seed, "qr-r"));
    q_dev.corrupt_durable(0, pc, &mut rng);
    r_dev.corrupt_durable(0, pc, &mut rng);
    let q_int = SimDev::new(intent_dev_len(pc, REGION), substream(seed, "qr-q-int"));
    let r_int = SimDev::new(intent_dev_len(pc, REGION), substream(seed, "qr-r-int"));

    let core = {
        let d0 = rig.data[0].clone();
        let d1 = rig.data[1].clone();
        let p0 = rig.parity[0].clone();
        let p0_int = rig.intents[0].clone();
        let q = q_dev.clone();
        let qi = q_int.clone();
        let r = r_dev.clone();
        let ri = r_int.clone();
        drive(&mut exe, async move {
            assemble_sim_core(
                params(),
                vec![DataSlotSpec::healthy(d0), DataSlotSpec::healthy(d1)],
                vec![
                    ParitySlotSpec::healthy(p0, p0_int, IntentInitMode::OpenOrRecreate),
                    ParitySlotSpec::syncing(q, qi),
                    ParitySlotSpec::syncing(r, ri),
                ],
            )
            .await
            .unwrap()
        })
    };

    core.start_parity_sync_at_cursor(&[(1, 0), (2, 0)]).unwrap();
    let reads_before = [
        metrics_for(&core, DiskRef::Data(0)).dev_reads,
        metrics_for(&core, DiskRef::Data(1)).dev_reads,
    ];
    let step_bytes = ferraid_core::layout::SWEEP_CHUNK_BYTES;
    let expected_chunks = pc.div_ceil(step_bytes);

    loop {
        let c = core.clone();
        let rep = drive(&mut exe, async move {
            c.parity_sync_step(step_bytes).await.unwrap()
        });
        if rep.progress.done {
            break;
        }
    }

    // Verify SINGLE-PASS: each data disk read EXACTLY `expected_chunks` times (not 2x!).
    for (d_idx, &before) in reads_before.iter().enumerate() {
        let delta_reads = metrics_for(&core, DiskRef::Data(d_idx as u32)).dev_reads - before;
        assert_eq!(
            delta_reads, expected_chunks,
            "data-{d_idx} must be read ONCE per chunk during parallel Q+R sync (expected {expected_chunks}, got {delta_reads})"
        );
    }
    assert_eq!(health_for(&core, DiskRef::Parity(0)), DiskHealth::Healthy);
    assert_eq!(health_for(&core, DiskRef::Parity(1)), DiskHealth::Healthy);
    assert_eq!(health_for(&core, DiskRef::Parity(2)), DiskHealth::Healthy);

    {
        let c = core.clone();
        drive(&mut exe, async move {
            c.settle().await.unwrap();
            let ver = c.verify_step(pc).await.unwrap();
            assert!(ver.progress.done);
            assert_eq!(ver.mismatched_bytes, 0);
        });
    }
    let data_refs: Vec<&[u8]> = shadow.iter().map(Vec::as_slice).collect();
    check_parity_against_images(
        &data_refs,
        &[rig.parity[0].clone(), q_dev.clone(), r_dev.clone()],
        512,
        3,
        None,
    )
    .expect("P, Q, R must all match data after single-pass parallel sync");

    // --- Part B: Asymmetric resumed cursors skip writes below each parity's cursor
    //     and tolerate interleaved live guest writes + parity_sync_regions(&[0]) ---
    let q2_dev = SimDev::new(parity_dev_len(pc, REGION), substream(seed, "asym-q"));
    let r2_dev = SimDev::new(parity_dev_len(pc, REGION), substream(seed, "asym-r"));
    // Seed q2 and r2 from the already-consistent q_dev/r_dev, then poison:
    // - q2 at [2*CHUNK..pc] (at/above Q's cursor 2*CHUNK)
    // - r2 at [5*CHUNK..pc] (at/above R's cursor 5*CHUNK) AND a sentinel at [2*CHUNK..3*CHUNK)
    //   which is BELOW R's cursor (must be SKIPPED during sweep!)
    {
        let q_snap = q_dev.durable_snapshot();
        let r_snap = r_dev.durable_snapshot();
        let q2 = q2_dev.clone();
        let r2 = r2_dev.clone();
        drive(&mut exe, async move {
            let mut qb = AlignedBuf::new(q_snap.len());
            qb.as_mut_slice().copy_from_slice(&q_snap);
            q2.write_at(0, &qb).await.unwrap();
            q2.flush().await.unwrap();
            let mut rb = AlignedBuf::new(r_snap.len());
            rb.as_mut_slice().copy_from_slice(&r_snap);
            r2.write_at(0, &rb).await.unwrap();
            r2.flush().await.unwrap();
        });
    }
    q2_dev.corrupt_durable(2 * CHUNK, pc - 2 * CHUNK, &mut rng);
    r2_dev.corrupt_durable(5 * CHUNK, pc - 5 * CHUNK, &mut rng);
    let r_sentinel_off = 2 * CHUNK;
    let sentinel_bytes = vec![0xA5u8; CHUNK as usize];
    {
        let r2 = r2_dev.clone();
        let sb = sentinel_bytes.clone();
        drive(&mut exe, async move {
            let mut buf = AlignedBuf::new(sb.len());
            buf.as_mut_slice().copy_from_slice(&sb);
            r2.write_at(r_sentinel_off, &buf).await.unwrap();
            r2.flush().await.unwrap();
        });
    }
    let q2_int = SimDev::new(intent_dev_len(pc, REGION), substream(seed, "asym-q-int"));
    let r2_int = SimDev::new(intent_dev_len(pc, REGION), substream(seed, "asym-r-int"));

    let core_asym = {
        let d0 = rig.data[0].clone();
        let d1 = rig.data[1].clone();
        let p0 = rig.parity[0].clone();
        let p0_int = rig.intents[0].clone();
        let q = q2_dev.clone();
        let qi = q2_int.clone();
        let r = r2_dev.clone();
        let ri = r2_int.clone();
        drive(&mut exe, async move {
            assemble_sim_core(
                params(),
                vec![DataSlotSpec::healthy(d0), DataSlotSpec::healthy(d1)],
                vec![
                    ParitySlotSpec::healthy(p0, p0_int, IntentInitMode::OpenOrRecreate),
                    ParitySlotSpec::syncing(q, qi),
                    ParitySlotSpec::syncing(r, ri),
                ],
            )
            .await
            .unwrap()
        })
    };

    core_asym
        .start_parity_sync_at_cursor(&[(1, 2 * CHUNK), (2, 5 * CHUNK)])
        .unwrap();
    // Advance one chunk [2*CHUNK..3*CHUNK) — writes Q only, skips R!
    {
        let c = core_asym.clone();
        let rep = drive(
            &mut exe,
            async move { c.parity_sync_step(CHUNK).await.unwrap() },
        );
        assert_eq!(rep.progress.cursor, 3 * CHUNK);
        assert!(!rep.progress.done);
    }
    // Verify R's sentinel at [2*CHUNK..3*CHUNK) was NOT overwritten because 2*CHUNK < R's cursor (5*CHUNK)!
    assert_eq!(
        &r2_dev.durable_snapshot()[r_sentinel_off as usize..(r_sentinel_off + CHUNK) as usize],
        sentinel_bytes.as_slice(),
        "parity sync must skip writes to R below R's resumed cursor"
    );

    // Now invoke parity_sync_regions(&[0]) (recomputing region 0 containing r_sentinel_off!),
    // interleave a live guest write in region 1, and finish the sweep.
    {
        let c = core_asym.clone();
        let live_w = make_buf(CHUNK as usize, &mut rng);
        shadow[0][REGION as usize..(REGION + CHUNK) as usize].copy_from_slice(live_w.as_slice());
        drive(&mut exe, async move {
            c.parity_sync_regions(&[0]).await.unwrap();
            c.write(0, REGION, &live_w).await.unwrap();
            c.flush(0).await.unwrap();
            loop {
                let rep = c.parity_sync_step(CHUNK).await.unwrap();
                if rep.progress.done {
                    break;
                }
            }
            c.settle().await.unwrap();
            let ver = c.verify_step(pc).await.unwrap();
            assert_eq!(ver.mismatched_bytes, 0);
        });
    }
    let data_refs2: Vec<&[u8]> = shadow.iter().map(Vec::as_slice).collect();
    check_parity_against_images(
        &data_refs2,
        &[rig.parity[0].clone(), q2_dev, r2_dev],
        512,
        3,
        None,
    )
    .expect("asymmetric resumed Q+R + parity_sync_regions + live write must all be consistent");
}

#[test]
fn sim_sync_parity_fatal_failure_of_one_allows_sibling_completion() {
    let _seed = sim_test_seed("sim_sync_parity_fatal_failure_of_one_allows_sibling_completion");
    let seed = _seed.get();
    let mut rng = substream(seed, "sync-qr-fatal");
    let mut exe = SimExecutor::from_seed(seed);

    let data_lens = [2 * REGION, 2 * REGION];
    let pc = pcover(&data_lens, 512);
    let rig = drive(&mut exe, async move {
        SimRig::build(seed, &data_lens, 1, params()).await.unwrap()
    });
    {
        let w = make_buf(data_lens[0] as usize, &mut rng);
        let c = rig.core.clone();
        drive(&mut exe, async move {
            c.write(0, 0, &w).await.unwrap();
            c.settle().await.unwrap();
        });
    }

    let q_dev = SimDev::new(parity_dev_len(pc, REGION), substream(seed, "fatal-q"));
    let r_dev = SimDev::new(parity_dev_len(pc, REGION), substream(seed, "fatal-r"));
    q_dev.corrupt_durable(0, pc, &mut rng);
    r_dev.corrupt_durable(0, pc, &mut rng);
    let q_int = SimDev::new(intent_dev_len(pc, REGION), substream(seed, "fatal-q-int"));
    let r_int = SimDev::new(intent_dev_len(pc, REGION), substream(seed, "fatal-r-int"));

    let core = {
        let d0 = rig.data[0].clone();
        let d1 = rig.data[1].clone();
        let p0 = rig.parity[0].clone();
        let p0_int = rig.intents[0].clone();
        let q = q_dev.clone();
        let qi = q_int.clone();
        let r = r_dev.clone();
        let ri = r_int.clone();
        drive(&mut exe, async move {
            assemble_sim_core(
                params(),
                vec![DataSlotSpec::healthy(d0), DataSlotSpec::healthy(d1)],
                vec![
                    ParitySlotSpec::healthy(p0, p0_int, IntentInitMode::OpenOrRecreate),
                    ParitySlotSpec::syncing(q, qi),
                    ParitySlotSpec::syncing(r, ri),
                ],
            )
            .await
            .unwrap()
        })
    };

    core.start_parity_sync_at_cursor(&[(1, 0), (2, 0)]).unwrap();
    // Advance one chunk, then inject a permanent Fatal write error on Q.
    {
        let c = core.clone();
        let rep = drive(
            &mut exe,
            async move { c.parity_sync_step(CHUNK).await.unwrap() },
        );
        assert!(!rep.progress.done);
    }
    q_dev.kill();

    // Sweep must survive Q's fatal write error and finish promoting sibling R!
    loop {
        let c = core.clone();
        let rep = drive(
            &mut exe,
            async move { c.parity_sync_step(CHUNK).await.unwrap() },
        );
        if rep.progress.done {
            break;
        }
    }

    assert_eq!(health_for(&core, DiskRef::Parity(0)), DiskHealth::Healthy);
    assert_eq!(health_for(&core, DiskRef::Parity(1)), DiskHealth::Failed);
    assert_eq!(health_for(&core, DiskRef::Parity(2)), DiskHealth::Healthy);

    // Fail Data(0) + P: surviving R alone must reconstruct Data(0) cleanly!
    core.fail_disk(DiskRef::Data(0));
    core.fail_disk(DiskRef::Parity(0));
    let expected_d0 = rig.data[0].durable_snapshot();
    let d0_len = expected_d0.len();
    let got = {
        let c = core.clone();
        drive(&mut exe, async move {
            let mut buf = MaybeFilled::new_unfilled(d0_len);
            c.read(0, 0, &mut buf).await.unwrap();
            buf.into_aligned().unwrap()
        })
    };
    assert_eq!(got.as_slice(), expected_d0.as_slice());
}

#[test]
fn sim_sync_parity_checkpoints_crash_resume_and_absent_fence() {
    let array_guid = PoolGuid::from_bytes([0xAB; 16]).unwrap();
    let d0_pu = PayloadPartUuid::from_bytes([0x10; 16]).unwrap();
    let p0_pu = PayloadPartUuid::from_bytes([0x20; 16]).unwrap();
    let q0_pu = PayloadPartUuid::from_bytes([0x21; 16]).unwrap();
    let r0_pu = PayloadPartUuid::from_bytes([0x22; 16]).unwrap();

    // 1. Multi-entry TaskCheckpoints roundtrip + compute_resume_plan for SyncParity.
    let doc = TaskCheckpoints {
        array_guid,
        entries: vec![
            TaskCheckpoint {
                task_kind: TaskKind::SyncParity,
                clean_pause: true,
                phase: 0,
                old_part_uuid: q0_pu,
                new_part_uuid: q0_pu,
                new_meta_part_uuid: Some(MetaPartUuid::from_bytes([0x31; 16]).unwrap()),
                new_intent_part_uuid: None,
                cursor_bytes: 2 * REGION,
                parity_epoch: 0,
            },
            TaskCheckpoint {
                task_kind: TaskKind::SyncParity,
                clean_pause: false,
                phase: 0,
                old_part_uuid: r0_pu,
                new_part_uuid: r0_pu,
                new_meta_part_uuid: Some(MetaPartUuid::from_bytes([0x32; 16]).unwrap()),
                new_intent_part_uuid: None,
                cursor_bytes: 2 * REGION,
                parity_epoch: 0,
            },
        ],
        last_sweep: None,
    };
    let encoded = DecodedTaskCheckpoints {
        epoch: 1,
        state: doc.clone(),
    }
    .encode_slot()
    .unwrap();
    let decoded = DecodedTaskCheckpoints::decode_slot(encoded.as_slice(), None)
        .unwrap()
        .state;
    assert_eq!(decoded, doc);

    // Clean pause resumes directly at cursor.
    assert_eq!(
        compute_resume_plan(
            &decoded.entries[0],
            MemberRole::Parity,
            MemberState::Syncing,
            0,
            Some(&[0, 1, 3]),
            REGION,
        ),
        ResumeDecision::ResumeAt(2 * REGION)
    );
    // Unclean crash recomputes witness dirty regions strictly below cursor (0, 1) and ignores >= 2.
    assert_eq!(
        compute_resume_plan(
            &decoded.entries[1],
            MemberRole::Parity,
            MemberState::Syncing,
            0,
            Some(&[0, 1, 3]),
            REGION,
        ),
        ResumeDecision::RecomputeRegionsThenResume {
            regions: vec![0, 1],
            cursor_bytes: 2 * REGION,
        }
    );
    // Epoch mismatch fences to RestartFromZero.
    assert_eq!(
        compute_resume_plan(
            &decoded.entries[0],
            MemberRole::Parity,
            MemberState::Syncing,
            1,
            Some(&[]),
            REGION,
        ),
        ResumeDecision::RestartFromZero
    );
    // Already promoted (Ok) or fenced (Failed) member yields Invalid.
    assert_eq!(
        compute_resume_plan(
            &decoded.entries[0],
            MemberRole::Parity,
            MemberState::Ok,
            0,
            Some(&[]),
            REGION,
        ),
        ResumeDecision::Invalid
    );
    assert_eq!(
        compute_resume_plan(
            &decoded.entries[0],
            MemberRole::Parity,
            MemberState::Failed,
            0,
            Some(&[]),
            REGION,
        ),
        ResumeDecision::Invalid
    );

    // 2. fence_absent_parity_for_rw_degraded fences BOTH Ok and Syncing absent parities.
    let mut meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid,
        array_name: PoolName::new("syncfence").unwrap(),
        region_size: REGION,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                d0_pu,
                DataSlot::new(0).unwrap(),
                MemberState::Ok,
                4 * REGION,
                Some(MetaPartUuid::from_bytes([0x40; 16]).unwrap()),
            ),
            MemberMeta::new_parity(
                p0_pu,
                ParityKind::P,
                MemberState::Ok,
                4 * REGION,
                0,
                Some(MetaPartUuid::from_bytes([0x41; 16]).unwrap()),
                None,
            ),
            MemberMeta::new_parity(
                q0_pu,
                ParityKind::Q,
                MemberState::Syncing,
                4 * REGION,
                0,
                Some(MetaPartUuid::from_bytes([0x42; 16]).unwrap()),
                None,
            ),
        ],
    };
    meta.validate().unwrap();
    let fenced = meta.fence_absent_parity_for_rw_degraded(&[q0_pu]).unwrap();
    assert_eq!(fenced, vec![q0_pu]);
    let q_after = meta.member(q0_pu).unwrap();
    assert_eq!(q_after.state, MemberState::Failed);
    assert_eq!(q_after.parity_epoch(), 1);
    // Present P stays untouched.
    let p_after = meta.member(p0_pu).unwrap();
    assert_eq!(p_after.state, MemberState::Ok);
    assert_eq!(p_after.parity_epoch(), 0);
    // Re-running is idempotent (already Failed).
    let fenced_again = meta.fence_absent_parity_for_rw_degraded(&[q0_pu]).unwrap();
    assert!(fenced_again.is_empty());
}

#[test]
fn sim_sync_parity_detach_unblocks_replace_after_not_enough_disks() {
    let _seed = sim_test_seed("sim_sync_parity_detach_unblocks_replace_after_not_enough_disks");
    let seed = _seed.get();
    let mut rng = substream(seed, "sync-detach-replace");
    let mut exe = SimExecutor::from_seed(seed);

    let data_lens = [2 * REGION, 2 * REGION];
    let pc = pcover(&data_lens, 512);
    let rig = drive(&mut exe, async move {
        SimRig::build(seed, &data_lens, 1, params()).await.unwrap()
    });
    {
        let w = make_buf(data_lens[0] as usize, &mut rng);
        let c = rig.core.clone();
        drive(&mut exe, async move {
            c.write(0, 0, &w).await.unwrap();
            c.settle().await.unwrap();
        });
    }

    let q_dev = SimDev::new(parity_dev_len(pc, REGION), substream(seed, "detach-q"));
    let q_int = SimDev::new(intent_dev_len(pc, REGION), substream(seed, "detach-q-int"));
    let core = {
        let d0 = rig.data[0].clone();
        let d1 = rig.data[1].clone();
        let p0 = rig.parity[0].clone();
        let p0_int = rig.intents[0].clone();
        let q = q_dev.clone();
        let qi = q_int.clone();
        drive(&mut exe, async move {
            assemble_sim_core(
                params(),
                vec![DataSlotSpec::healthy(d0), DataSlotSpec::healthy(d1)],
                vec![
                    ParitySlotSpec::healthy(p0, p0_int, IntentInitMode::OpenOrRecreate),
                    ParitySlotSpec::syncing(q, qi),
                ],
            )
            .await
            .unwrap()
        })
    };

    core.start_parity_sync_at_cursor(&[(1, 0)]).unwrap();
    {
        let c = core.clone();
        let rep = drive(
            &mut exe,
            async move { c.parity_sync_step(CHUNK).await.unwrap() },
        );
        assert_eq!(rep.progress.cursor, CHUNK);
        assert!(!rep.progress.done);
    }

    // Fail BOTH Data(0) and Healthy P so rebuilding Q hits NotEnoughDisks while
    // Q itself stays DiskHealth::Syncing (never hit a write error).
    core.fail_disk(DiskRef::Data(0));
    core.fail_disk(DiskRef::Parity(0));
    let err = {
        let c = core.clone();
        drive(&mut exe, async move {
            c.parity_sync_step(CHUNK).await.unwrap_err()
        })
    };
    assert!(
        matches!(
            err,
            ferraid_core::array::ArrayError::Dev(ferraid_core::blockdev::DevError::Dead)
                | ferraid_core::array::ArrayError::Parity(_)
        ),
        "expected unrecoverable dead/parity error, got {err:?}"
    );
    assert_eq!(health_for(&core, DiskRef::Parity(1)), DiskHealth::Syncing);
    assert!(core.parity_sync_report().is_some());

    // Without detach, replace_data_disk_at_cursor would be blocked by active ParitySync.
    let spare = SimDev::new(data_lens[0], substream(seed, "detach-spare"));
    assert!(
        core.replace_data_disk_at_cursor(0, spare.clone(), 0)
            .is_err()
    );

    // Detach releases the active rebuild slot WITHOUT failing healthy syncing Q,
    // immediately unblocking replace_data_disk_at_cursor!
    let detached = core.detach_parity_sync();
    assert!(detached.is_some());
    assert!(core.parity_sync_report().is_none());
    assert_eq!(
        health_for(&core, DiskRef::Parity(1)),
        DiskHealth::Syncing,
        "detach_parity_sync must preserve ParitySlotState::Syncing on healthy syncing Q"
    );
    core.replace_data_disk_at_cursor(0, spare, 0)
        .expect("replace_data_disk_at_cursor must succeed after detach_parity_sync");
}
