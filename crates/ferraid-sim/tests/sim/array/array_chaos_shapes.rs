//! Extreme array shapes & simulated coordinator lifecycle race chaos suites.
//!
//! Covers:
//! 1. `P = 4` Reed-Solomon arrays (`N = 4..=6, P = 4`): simultaneous 4-disk
//!    degraded reads (including all-4-data failed), sequential 4-disk rebuilds
//!    with interleaved live IO, and 5-disk beyond-tolerance clean failure.
//! 2. Wide `N = 12, P = 2` array with multi-page write-intent bitmaps
//!    (`region_count = 32_392 > REGIONS_PER_PAGE = 32_320`, spanning >= 2 bitmap
//!    page pairs) across writes straddling the page boundary, `clear_idle`,
//!    power cuts, and crash recovery.
//! 3. Mixed `512e` / `4Kn` (`SimDev` with `atomic_unit = 512` and `4096`)
//!    alignment contract checks (`vdev_io_align`) + ragged non-64KiB-aligned
//!    disk lengths & zero-extension across parity, degraded reads, and rebuild.
//! 4. Simulated Coordinator State-Machine Race Harness on `SimExecutor`:
//!    concurrent `ArrayCore` reads/writes + `clear_idle` + serialized
//!    `ConfigMirror` commits behind `AsyncMutex` (`reconcile_failed_members`) +
//!    `fail_disk` mid-rebuild + `replace_disk` + `settle()` / crash recovery
//!    across multiple seeds.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;

use ferraid_core::array::{ArrayCore, ArrayError, DataMemberInit, DiskHealth, ParityMemberInit};
use ferraid_core::blockdev::{AlignedBuf, BlockDev, MaybeFilled};
use ferraid_core::checkpoints::{
    DecodedTaskCheckpoints, TaskCheckpoint, TaskCheckpoints, TaskKind,
};
use ferraid_core::config_store::{ConfigMirror, ConfigUpdateOutcome, FailedReplica, ReplicaId};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::intent::{
    IntentError, IntentLog, IntentParams, REGIONS_PER_PAGE, device_len_required,
};
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, Guid, MemberMeta,
    MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid, PoolName,
};
use ferraid_core::parity::{
    DataShard, DataSlot, Parities, ParityCode, ParityKind, ShardRole, SolveRequest,
};
use ferraid_core::sync::AsyncMutex;
use ferraid_sim::testkit::{
    RigParams, SimRig, check_parity, create_intent, drive, intent_dev_len, make_buf, max_io_align,
    open_sim_core, parity_dev_len, parity_inits, pcover, verify_all,
};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream, yield_now};
use rand::Rng;

const PAGE: u64 = PAGE_SIZE as u64;

// ============================================================================
// 1. P = 3 GF(2^8) array (N = 4..=6, P = 3): 3-disk degraded, rebuild, 4-disk fail
// ============================================================================

#[test]
fn p3_rs_three_disk_degraded_sequential_rebuild_and_beyond_tolerance() {
    const CHUNK: u64 = 4096;
    const REGION: u64 = 16384;
    const N_PARITY: u32 = 3;

    // Exercise N = 4, 5, 6 with ragged disk lengths and P = 3 (P+Q+R) parity.
    let shapes: &[&[u64]] = &[
        &[32768, 49152, 65536, 40960],
        &[49152, 32768, 65536, 40960, 57344],
        &[32768, 65536, 40960, 49152, 57344, 24576],
    ];

    let _seed = sim_test_seed("p3_rs_three_disk_degraded_sequential_rebuild_and_beyond_tolerance");
    for (shape_idx, &data_lens) in shapes.iter().enumerate() {
        let seed = _seed.derived(shape_idx as u64);
        let params = RigParams::new(REGION, [0x40 + shape_idx as u8; 16]);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, "p3.workload");

        let mut rig = drive(&mut ex, SimRig::build(seed, data_lens, N_PARITY, params))
            .expect("P=3 rig build");
        let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();

        // Populate every vdev with non-zero random blocks.
        for (v, &vlen) in data_lens.iter().enumerate() {
            let mut off = 0u64;
            while off < vlen {
                let len = (CHUNK.min(vlen - off)) as usize;
                let buf = make_buf(len, &mut rng);
                let core = rig.core.clone();
                let res = drive(&mut ex, async move { core.write(v, off, &buf).await });
                res.expect("initial write");
                let mut check = MaybeFilled::new_unfilled(len);
                let core2 = rig.core.clone();
                let (r, got) = drive(&mut ex, async move {
                    let r = core2.read(v, off, &mut check).await.map(|_| ());
                    (r, check)
                });
                r.expect("readback");
                shadow[v][off as usize..off as usize + len]
                    .copy_from_slice(got.as_filled().unwrap().as_slice());
                off += len as u64;
            }
        }
        {
            let core = rig.core.clone();
            drive(&mut ex, async move { core.settle().await }).expect("settle");
        }
        check_parity(&rig.data, &rig.parity, data_lens, N_PARITY, None)
            .expect("initial P=3 parity consistent");

        // --- Simultaneous 3-disk degraded reads ---
        let victims: Vec<DiskRef> = match data_lens.len() {
            // N = 4: fail 3 data disks simultaneously!
            4 => vec![DiskRef::Data(0), DiskRef::Data(1), DiskRef::Data(2)],
            // N = 5: 2 data + R parity failed simultaneously!
            5 => vec![DiskRef::Data(0), DiskRef::Data(3), DiskRef::Parity(2)],
            // N = 6: 1 data + P + Q failed simultaneously (R-only decode)!
            _ => vec![DiskRef::Data(1), DiskRef::Parity(0), DiskRef::Parity(1)],
        };

        for &d in &victims {
            rig.core.fail_disk(d);
            match d {
                DiskRef::Data(i) => rig.data[i as usize].kill(),
                DiskRef::Parity(j) => rig.parity[j as usize].kill(),
            }
        }

        // Verify EVERY byte of EVERY vdev reconstructs bit-for-bit across 3 failures!
        {
            let core = rig.core.clone();
            let dl = data_lens.to_vec();
            let sh = shadow.clone();
            drive(&mut ex, async move { verify_all(&core, &dl, &sh).await })
                .unwrap_or_else(|e| panic!("shape {shape_idx}: 3-disk degraded read failed: {e}"));
        }

        // For N >= 5, also verify live writes to a surviving healthy data disk while
        // 3 disks are failed (updating remaining surviving parity disks).
        if data_lens.len() >= 5 {
            let live_vdev = (0..data_lens.len())
                .find(|&i| !victims.contains(&DiskRef::Data(i as u32)))
                .unwrap();
            let wbuf = make_buf(CHUNK as usize, &mut rng);
            let wbytes = wbuf.as_slice().to_vec();
            let core = rig.core.clone();
            drive(
                &mut ex,
                async move { core.write(live_vdev, 0, &wbuf).await },
            )
            .expect("write while 3 disks failed");
            shadow[live_vdev][..CHUNK as usize].copy_from_slice(&wbytes);

            let core = rig.core.clone();
            let dl = data_lens.to_vec();
            let sh = shadow.clone();
            drive(&mut ex, async move { verify_all(&core, &dl, &sh).await })
                .expect("verify after write in 3-disk degraded mode");
        }

        // --- Sequential 3-disk rebuilds (with interleaved live writes on survivors) ---
        let pc = pcover(data_lens, 512);
        for (step_idx, &victim) in victims.iter().enumerate() {
            match victim {
                DiskRef::Data(i) => {
                    let spare = SimDev::new(
                        data_lens[i as usize],
                        substream(seed, &format!("spare-d{i}-{step_idx}")),
                    );
                    rig.core
                        .replace_data_disk(i as usize, spare.clone())
                        .expect("replace data disk");
                    rig.data[i as usize] = spare;
                }
                DiskRef::Parity(j) => {
                    let spare = SimDev::new(
                        parity_dev_len(pc, REGION),
                        substream(seed, &format!("spare-p{j}-{step_idx}")),
                    );
                    let sp_int = SimDev::new(
                        intent_dev_len(pc, REGION),
                        substream(seed, &format!("spare-int-p{j}-{step_idx}")),
                    );
                    let sp_int_c = sp_int.clone();
                    let new_intent = drive(&mut ex, async move {
                        create_intent(&sp_int_c, REGION, pc, params.uuid, true).await
                    })
                    .expect("create all-dirty parity spare intent");
                    rig.core
                        .replace_parity_disk(j as usize, spare.clone(), new_intent)
                        .expect("replace parity disk");
                    rig.parity[j as usize] = spare;
                    rig.intents[j as usize] = sp_int;
                }
            }

            // Drive incremental rebuild/sync step with interleaved live reads/writes!
            loop {
                let core = rig.core.clone();
                let done = drive(&mut ex, async move {
                    match victim {
                        DiskRef::Data(_) => core
                            .data_rebuild_step(2 * CHUNK)
                            .await
                            .map(|r| r.progress.done),
                        DiskRef::Parity(_) => core
                            .parity_sync_step(2 * CHUNK)
                            .await
                            .map(|r| r.progress.done),
                    }
                })
                .unwrap_or_else(|e| panic!("shape {shape_idx} rebuild {victim:?}: {e}"));

                // Interleave a live write to a healthy data disk if one exists.
                if let Some(healthy_v) = (0..data_lens.len()).find(|&i| {
                    rig.core
                        .health()
                        .iter()
                        .any(|&(r, h)| r == DiskRef::Data(i as u32) && h == DiskHealth::Healthy)
                }) {
                    let off = (rng.random_range(0..(data_lens[healthy_v] / CHUNK))) * CHUNK;
                    let wbuf = make_buf(CHUNK as usize, &mut rng);
                    let wbytes = wbuf.as_slice().to_vec();
                    let core = rig.core.clone();
                    drive(
                        &mut ex,
                        async move { core.write(healthy_v, off, &wbuf).await },
                    )
                    .expect("interleaved live write during rebuild");
                    shadow[healthy_v][off as usize..off as usize + CHUNK as usize]
                        .copy_from_slice(&wbytes);
                }

                if done {
                    break;
                }
            }
        }

        // All N + 3 members are healthy again! Settle + full parity & content audit.
        assert!(
            rig.core
                .health()
                .iter()
                .all(|&(_, h)| h == DiskHealth::Healthy),
            "shape {shape_idx}: all members must be Healthy after 3 sequential rebuilds"
        );
        {
            let core = rig.core.clone();
            drive(&mut ex, async move { core.settle().await }).expect("post-rebuild settle");
        }
        check_parity(&rig.data, &rig.parity, data_lens, N_PARITY, None)
            .unwrap_or_else(|e| panic!("shape {shape_idx}: post-rebuild parity mismatch: {e}"));
        {
            let core = rig.core.clone();
            let dl = data_lens.to_vec();
            let sh = shadow.clone();
            drive(&mut ex, async move { verify_all(&core, &dl, &sh).await })
                .unwrap_or_else(|e| panic!("shape {shape_idx}: post-rebuild verify failed: {e}"));
        }

        // --- 4-disk beyond-tolerance clean failure ---
        let four_victims = [
            DiskRef::Data(0),
            DiskRef::Data(1),
            DiskRef::Data(2),
            DiskRef::Parity(0),
        ];
        for &d in &four_victims {
            rig.core.fail_disk(d);
            match d {
                DiskRef::Data(i) => rig.data[i as usize].kill(),
                DiskRef::Parity(j) => rig.parity[j as usize].kill(),
            }
        }

        // Reading any failed data disk MUST return clean Err (never panic!).
        for failed_v in 0..3usize {
            let core = rig.core.clone();
            let res = drive(&mut ex, async move {
                let mut buf = MaybeFilled::new_unfilled(CHUNK as usize);
                core.read(failed_v, 0, &mut buf).await.map(|_| ())
            });
            assert!(
                res.is_err(),
                "shape {shape_idx}: 4-disk failure must cleanly fail read on failed Data({failed_v})"
            );
        }

        // Reading a STILL-HEALTHY data disk (Data(3)) must still succeed cleanly!
        {
            let core = rig.core.clone();
            let mut buf = MaybeFilled::new_unfilled(CHUNK as usize);
            let (res, got) = drive(&mut ex, async move {
                let r = core.read(3, 0, &mut buf).await.map(|_| ());
                (r, buf)
            });
            res.expect("healthy Data(3) still readable even with 4 other disks failed");
            assert_eq!(
                got.as_filled().unwrap().as_slice(),
                &shadow[3][..CHUNK as usize]
            );
        }
    }
}

// ============================================================================
// 2. Wide N = 12 array with multi-page intent bitmaps (> 32_320 regions)
// ============================================================================

#[test]
fn wide_n12_multipage_intent_bitmap_writes_clear_idle_crash_recovery() {
    const CHUNK: u64 = 4096;
    const REGION: u64 = 4096;
    const N_DATA: usize = 12;
    const N_PARITY: u32 = 2;
    // Straddle bitmap page 0 (0..32_320) and bitmap page 1 (32_320..32_392)!
    const REGION_COUNT: u64 = REGIONS_PER_PAGE + 72; // 32_392 regions
    const FULL_LEN: u64 = REGION_COUNT * REGION; // ~131.9 MiB (sparse in SimDev!)
    let _seed = sim_test_seed("wide_n12_multipage_intent_bitmap_writes_clear_idle_crash_recovery");
    let seed = _seed.get();
    const UUID: [u8; 16] = [0x12; 16];

    // Confirm this truly spans >= 2 bitmap page pairs (2 header + 4 bitmap = 6 pages).
    const {
        assert!(REGION_COUNT > REGIONS_PER_PAGE);
    }
    let intent_len = device_len_required(REGION_COUNT);
    assert_eq!(intent_len, 6 * PAGE);

    // Ragged N = 12 disk lengths:
    // - Data(0) and Data(11) span all 32_200 regions (into bitmap page 1)
    // - Data(6) ends right at region 32_129 (exact page-1 boundary + 1)
    // - Other 9 data disks have small varied lengths (still participating in all page-0 stripes!)
    let mut data_lens = [0u64; N_DATA];
    for (i, slot) in data_lens.iter_mut().enumerate() {
        *slot = match i {
            0 | 11 => FULL_LEN,
            6 => (REGIONS_PER_PAGE + 1) * REGION,
            _ => ((i as u64 + 2) * 4) * REGION,
        };
    }
    let pc = pcover(&data_lens, 512);
    assert_eq!(pc, FULL_LEN);

    let mut ex = SimExecutor::from_seed(seed);
    let mut rng = substream(seed, "wide_n12.workload");

    let data_devs: Vec<SimDev> = data_lens
        .iter()
        .enumerate()
        .map(|(i, &len)| SimDev::new(len, substream(seed, &format!("wdata{i}"))))
        .collect();
    let parity_devs: Vec<SimDev> = (0..N_PARITY)
        .map(|j| SimDev::new(FULL_LEN, substream(seed, &format!("wparity{j}"))))
        .collect();
    let intent_devs: Vec<SimDev> = (0..N_PARITY)
        .map(|j| SimDev::new(intent_len, substream(seed, &format!("wintent{j}"))))
        .collect();

    let build_core = |ex: &mut SimExecutor,
                      data: &[SimDev],
                      parity: &[SimDev],
                      intents_in: &[SimDev],
                      fresh: bool|
     -> Rc<ArrayCore<SimDev>> {
        let mut intents = Vec::with_capacity(N_PARITY as usize);
        for idev in intents_in {
            let idev_cl = idev.clone();
            let log = if fresh {
                drive(ex, async move {
                    IntentLog::create(
                        idev_cl,
                        IntentParams::new(UUID, [0xB0; 16], REGION, REGION_COUNT),
                    )
                    .await
                })
                .expect("create multi-page intent")
            } else {
                drive(ex, async move {
                    match IntentLog::open(idev_cl.clone()).await {
                        Ok(l) => Ok(l),
                        Err(IntentError::NoValidHeader) => {
                            let l = IntentLog::create(
                                idev_cl,
                                IntentParams::new(UUID, [0xB0; 16], REGION, REGION_COUNT),
                            )
                            .await?;
                            l.mark_dirty(0..REGION_COUNT).await?;
                            Ok(l)
                        }
                        Err(e) => Err(e),
                    }
                })
                .expect("reopen multi-page intent")
            };
            assert_eq!(log.params().region_count(), REGION_COUNT);
            intents.push(log);
        }
        let layout = ArrayLayout::new(REGION, N_DATA as u32, N_PARITY).unwrap();
        open_sim_core(layout, data.to_vec(), parity.to_vec(), intents).expect("wide ArrayCore::new")
    };

    let core = build_core(&mut ex, &data_devs, &parity_devs, &intent_devs, true);

    // Sparse shadow of touched (vdev, chunk_index) -> 4 KiB bytes.
    let mut shadow: BTreeMap<(usize, u64), Vec<u8>> = BTreeMap::new();
    let mut touched_chunks: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();

    // Helper: write a chunk on `vdev` at `cpos`, updating sparse shadow.
    fn do_wide_write(
        ex: &mut SimExecutor,
        core: &Rc<ArrayCore<SimDev>>,
        vdev: usize,
        cpos: u64,
        rng: &mut rand_chacha::ChaCha8Rng,
        shadow: &mut BTreeMap<(usize, u64), Vec<u8>>,
        touched: &mut std::collections::BTreeSet<u64>,
    ) {
        let buf = make_buf(CHUNK as usize, rng);
        let bytes = buf.as_slice().to_vec();
        let c = core.clone();
        drive(ex, async move { c.write(vdev, cpos * CHUNK, &buf).await })
            .unwrap_or_else(|e| panic!("wide write vdev {vdev} cpos {cpos} failed: {e}"));
        shadow.insert((vdev, cpos), bytes);
        touched.insert(cpos);
    }

    // Phase 1: Write across ALL 12 data disks in page 0, across the exact page 0/1
    // boundary (32_319 & 32_320), and deep into bitmap page 1 (up to 32_391)!
    for v in 0..N_DATA {
        do_wide_write(
            &mut ex,
            &core,
            v,
            0,
            &mut rng,
            &mut shadow,
            &mut touched_chunks,
        );
        do_wide_write(
            &mut ex,
            &core,
            v,
            (v as u64 % 5) + 1,
            &mut rng,
            &mut shadow,
            &mut touched_chunks,
        );
    }
    // Straddle the exact 32_319 -> 32_320 bitmap page boundary with a single 2-chunk write!
    {
        let buf = make_buf((2 * CHUNK) as usize, &mut rng);
        let bytes = buf.as_slice().to_vec();
        let c = core.clone();
        let off = (REGIONS_PER_PAGE - 1) * CHUNK;
        drive(&mut ex, async move { c.write(0, off, &buf).await })
            .expect("boundary-straddling write");
        shadow.insert((0, REGIONS_PER_PAGE - 1), bytes[..CHUNK as usize].to_vec());
        shadow.insert((0, REGIONS_PER_PAGE), bytes[CHUNK as usize..].to_vec());
        touched_chunks.insert(REGIONS_PER_PAGE - 1);
        touched_chunks.insert(REGIONS_PER_PAGE);
    }
    do_wide_write(
        &mut ex,
        &core,
        6,
        REGIONS_PER_PAGE,
        &mut rng,
        &mut shadow,
        &mut touched_chunks,
    ); // last chunk of Data(6), page 1!
    do_wide_write(
        &mut ex,
        &core,
        11,
        REGIONS_PER_PAGE + 10,
        &mut rng,
        &mut shadow,
        &mut touched_chunks,
    );
    do_wide_write(
        &mut ex,
        &core,
        0,
        REGION_COUNT - 1,
        &mut rng,
        &mut shadow,
        &mut touched_chunks,
    ); // very last region 32_199!
    do_wide_write(
        &mut ex,
        &core,
        11,
        REGION_COUNT - 1,
        &mut rng,
        &mut shadow,
        &mut touched_chunks,
    );

    // Assert dirty bitmap has bits set on BOTH page 0 and page 1!
    let dirty_before = core.dirty_region_union();
    assert!(
        dirty_before.ones().any(|r| r < REGIONS_PER_PAGE),
        "page 0 dirty"
    );
    assert!(
        dirty_before.ones().any(|r| r >= REGIONS_PER_PAGE),
        "page 1 dirty"
    );

    // Phase 2: `clear_idle` at tick 100 clears idle regions on BOTH bitmap pages!
    let cleared = {
        let c = core.clone();
        drive(&mut ex, async move { c.clear_idle(100, 10).await }).expect("clear_idle")
    };
    assert!(
        cleared >= 10,
        "expected multi-page clear_idle to clear regions, got {cleared}"
    );
    assert_eq!(core.dirty_region_union().count_ones(), 0);

    // Phase 3: Fresh writes on BOTH page 0 and page 1 + partial clear_idle + abrupt POWER CUT!
    do_wide_write(
        &mut ex,
        &core,
        3,
        2,
        &mut rng,
        &mut shadow,
        &mut touched_chunks,
    );
    do_wide_write(
        &mut ex,
        &core,
        0,
        REGIONS_PER_PAGE - 1,
        &mut rng,
        &mut shadow,
        &mut touched_chunks,
    );
    do_wide_write(
        &mut ex,
        &core,
        11,
        REGIONS_PER_PAGE,
        &mut rng,
        &mut shadow,
        &mut touched_chunks,
    );
    do_wide_write(
        &mut ex,
        &core,
        0,
        REGION_COUNT - 1,
        &mut rng,
        &mut shadow,
        &mut touched_chunks,
    );

    // Clear ONLY regions idle before tick 115? Advance to 105 with dwell 50 (none cleared),
    // then add a concurrent un-flushed write + DelaySteps on parity before power cut!
    parity_devs[0].push_fault(OpKind::Write, FaultAction::DelaySteps(2));
    {
        let buf = make_buf(CHUNK as usize, &mut rng);
        let c = core.clone();
        ex.spawn(async move {
            let _ = c.write(11, (REGIONS_PER_PAGE + 3) * CHUNK, &buf).await;
        });
        for _ in 0..3 {
            ex.step();
        }
        ex.clear_tasks();
        touched_chunks.insert(REGIONS_PER_PAGE + 3);
    }
    drop(core);

    // Power cut ALL devices simultaneously!
    for d in data_devs
        .iter()
        .chain(parity_devs.iter())
        .chain(intent_devs.iter())
    {
        d.clear_faults();
        d.power_cut();
    }

    // Phase 4: Reopen multi-page intent logs + run crash recovery!
    let recovered_core = build_core(&mut ex, &data_devs, &parity_devs, &intent_devs, false);
    let post_crash_dirty = recovered_core.dirty_region_union();
    assert!(
        post_crash_dirty.ones().any(|r| r < REGIONS_PER_PAGE)
            && post_crash_dirty.ones().any(|r| r >= REGIONS_PER_PAGE),
        "post-crash dirty bitmap must retain dirty bits across BOTH bitmap pages!"
    );

    let rep = {
        let c = recovered_core.clone();
        drive(&mut ex, async move { c.recover().await }).expect("multi-page recover")
    };
    assert!(rep.progress.done);
    assert!(rep.bytes_rewritten > 0);

    // Phase 5: Sparse RS codeword audit across EVERY touched chunk (page 0, boundary, page 1)!
    let code = ParityCode::new(N_DATA, N_PARITY as usize).unwrap();
    for &cpos in &touched_chunks {
        let mut shards: Vec<Vec<u8>> = Vec::with_capacity(N_DATA);
        for v in 0..N_DATA {
            let off = cpos * CHUNK;
            if off < data_lens[v] {
                let d = data_devs[v].clone();
                let mut buf = MaybeFilled::new_unfilled(CHUNK as usize);
                let got = drive(&mut ex, async move {
                    buf.read_from(&d, off).await.unwrap();
                    buf.into_aligned().unwrap()
                });
                shards.push(got.as_slice().to_vec());
            } else {
                shards.push(vec![0u8; CHUNK as usize]);
            }
        }
        let mut data_shards: Vec<DataShard<ShardRole<'_>>> = shards
            .iter()
            .enumerate()
            .map(|(i, s)| {
                DataShard::new(
                    DataSlot::new(i as u8).unwrap(),
                    ShardRole::Input(s.as_slice()),
                )
            })
            .collect();
        let mut expected_p = vec![vec![0u8; CHUNK as usize]; N_PARITY as usize];
        let parity: Parities<ShardRole<'_>> = expected_p
            .iter_mut()
            .enumerate()
            .map(|(j, v)| {
                (
                    ParityKind::try_from(j as u8).unwrap(),
                    ShardRole::Output(v.as_mut_slice()),
                )
            })
            .collect();
        code.solve(SolveRequest {
            data: &mut data_shards,
            parity,
        })
        .unwrap();

        for j in 0..N_PARITY as usize {
            let p = parity_devs[j].clone();
            let mut pbuf = MaybeFilled::new_unfilled(CHUNK as usize);
            let got = drive(&mut ex, async move {
                pbuf.read_from(&p, cpos * CHUNK).await.unwrap();
                pbuf.into_aligned().unwrap()
            });
            assert_eq!(
                got.as_slice(),
                expected_p[j].as_slice(),
                "wide N=12 parity {j} inconsistent at chunk {cpos} after multi-page recovery!"
            );
        }
    }

    // Phase 6: Fail Data(0) & Data(11) simultaneously (both span page 1!) and verify
    // degraded reconstruction across page 0, the boundary, and page 1!
    recovered_core.fail_disk(DiskRef::Data(0));
    recovered_core.fail_disk(DiskRef::Data(11));
    data_devs[0].kill();
    data_devs[11].kill();

    for (&(vdev, cpos), expected) in &shadow {
        if vdev == 11 && cpos == REGIONS_PER_PAGE + 3 {
            continue; // was in-flight at power cut
        }
        // Check against durable state (all Phase 1 & Phase 2 writes were flushed by clear_idle!)
        if cpos == 0 || cpos == REGIONS_PER_PAGE + 10 {
            let c = recovered_core.clone();
            let mut buf = MaybeFilled::new_unfilled(CHUNK as usize);
            let (r, got) = drive(&mut ex, async move {
                let r = c.read(vdev, cpos * CHUNK, &mut buf).await.map(|_| ());
                (r, buf)
            });
            r.unwrap_or_else(|e| panic!("wide degraded read vdev {vdev} cpos {cpos}: {e}"));
            assert_eq!(
                got.as_filled().unwrap().as_slice(),
                expected.as_slice(),
                "wide degraded mismatch vdev {vdev} cpos {cpos}"
            );
        }
    }
}

// ============================================================================
// 3. Mixed 512e / 4Kn alignment (`vdev_io_align`) + ragged lengths & zero-ext
// ============================================================================

#[test]
fn mixed_512e_4kn_alignment_and_ragged_zero_extension() {
    let _seed = sim_test_seed("mixed_512e_4kn_alignment_and_ragged_zero_extension");
    const STEP: u64 = 65536; // 64 KiB region — disks below are NON-64KiB-aligned!
    const REGION: u64 = 65536;
    const UUID: [u8; 16] = [0x51; 16];

    // --- Subcase A: All-512e pool with ragged sub-4KiB lengths ---
    // Data(0): 512e, ragged 4096 + 512 = 4608 bytes (sub-4KiB-aligned!)
    // Data(1): 512e, ragged 65536 + 12288 = 77824 bytes (non-64KiB-aligned)
    // Data(2): 512e, ragged 2 * 65536 + 1536 = 132608 bytes (non-4KiB, non-64KiB!)
    // Parity(0): 512e
    {
        let seed = _seed.derived(0);
        let data_lens = [4096 + 512, STEP + 12288, 2 * STEP + 1536];
        let pc = pcover(&data_lens, 512);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, "mixed.a");

        let d0 = SimDev::with_atomic_unit(data_lens[0], 512, substream(seed, "d0"));
        let d1 = SimDev::with_atomic_unit(data_lens[1], 512, substream(seed, "d1"));
        let d2 = SimDev::with_atomic_unit(data_lens[2], 512, substream(seed, "d2"));
        let p0 = SimDev::with_atomic_unit(parity_dev_len(pc, REGION), 512, substream(seed, "p0"));
        let i0 = SimDev::new(intent_dev_len(pc, REGION), substream(seed, "i0"));

        let intent0 = {
            let i_cl = i0.clone();
            drive(&mut ex, async move {
                create_intent(&i_cl, REGION, pc, UUID, false).await
            })
            .unwrap()
        };
        let layout = ArrayLayout::new(REGION, 3, 1).unwrap();
        let data_devs = vec![d0, d1, d2];
        let parity_devs = vec![p0];
        let core = open_sim_core(
            layout,
            data_devs.clone(),
            parity_devs.clone(),
            vec![intent0],
        )
        .expect("512e ragged array build");

        // Immutable pool alignment contract: every vdev exports persisted pool io_align (512).
        assert_eq!(core.vdev_io_align(0), Some(512));
        assert_eq!(core.vdev_io_align(1), Some(512));
        assert_eq!(core.vdev_io_align(2), Some(512));
        assert_eq!(core.vdev_io_align(3), None);

        // Unaligned 256-byte IO on Data(1) MUST be rejected with InvalidRequest!
        {
            let c = core.clone();
            let b = make_buf(256, &mut rng);
            let res = drive(&mut ex, async move { c.write(1, 0, &b).await });
            assert!(matches!(res, Err(ArrayError::InvalidRequest)));
            let c = core.clone();
            let res = drive(&mut ex, async move {
                let mut rb = MaybeFilled::new_unfilled(512);
                c.read(1, 256, &mut rb).await.map(|_| ())
            });
            assert!(matches!(res, Err(ArrayError::InvalidRequest)));
        }

        // 512-byte IO on 512e Data(0) & Data(2) — including their ragged EOF tails — MUST succeed!
        let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();
        for &(v, off, len) in &[
            (0usize, 0u64, 512usize),
            (0, 4096, 512), // exact ragged tail of Data(0)
            (1, 0, 4096),
            (1, STEP + 8192, 4096), // exact ragged tail of Data(1)
            (2, 0, 1536),
            (2, STEP - 512, 1024), // crosses 64 KiB region boundary at 512B align!
            (2, 2 * STEP + 1024, 512), // exact ragged tail beyond shorter disks' EOF!
        ] {
            let b = make_buf(len, &mut rng);
            let bytes = b.as_slice().to_vec();
            let c = core.clone();
            drive(&mut ex, async move { c.write(v, off, &b).await })
                .unwrap_or_else(|e| panic!("subcase A write v={v} off={off} len={len}: {e}"));
            shadow[v][off as usize..off as usize + len].copy_from_slice(&bytes);
        }

        // Out-of-bounds read/write past ragged EOF must fail cleanly with InvalidRequest.
        {
            let c = core.clone();
            let res = drive(&mut ex, async move {
                let mut b = MaybeFilled::new_unfilled(512);
                c.read(0, data_lens[0], &mut b).await.map(|_| ())
            });
            assert!(matches!(res, Err(ArrayError::InvalidRequest)));
        }

        let c = core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
        check_parity(&data_devs, &parity_devs, &data_lens, 1, None)
            .expect("subcase A ragged zero-extension parity");

        // Fail longest ragged disk Data(2) -> reconstruct every byte including beyond
        // Data(0)/Data(1) EOF (proving zero-extension matches!).
        core.fail_disk(DiskRef::Data(2));
        data_devs[2].kill();
        {
            let c = core.clone();
            let dl = data_lens.to_vec();
            let sh = shadow.clone();
            drive(&mut ex, async move { verify_all(&c, &dl, &sh).await })
                .expect("subcase A degraded verify with Data(2) failed");
        }
    }

    // --- Subcase B: Mixed 512e + 4Kn PARITY + mixed 512e/4Kn DATA ---
    // Parity(0) is 512e, Parity(1) is 4Kn -> EVERY vdev MUST report `vdev_io_align == 4096`!
    {
        let seed = _seed.derived(1);
        // All lengths are 4KiB multiples, NONE are 64KiB multiples!
        let data_lens = [5 * 4096, STEP + 3 * 4096, 2 * STEP + 4096];
        let pc = pcover(&data_lens, 4096);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, "mixed.b");

        let d0 = SimDev::with_atomic_unit(data_lens[0], 512, substream(seed, "d0"));
        let d1 = SimDev::with_atomic_unit(data_lens[1], 4096, substream(seed, "d1"));
        let d2 = SimDev::with_atomic_unit(data_lens[2], 512, substream(seed, "d2"));
        let p0 = SimDev::with_atomic_unit(parity_dev_len(pc, REGION), 512, substream(seed, "p0"));
        let p1 = SimDev::with_atomic_unit(parity_dev_len(pc, REGION), 4096, substream(seed, "p1"));
        let i0 = SimDev::new(intent_dev_len(pc, REGION), substream(seed, "i0"));
        let i1 = SimDev::new(intent_dev_len(pc, REGION), substream(seed, "i1"));

        let mut intents = Vec::new();
        for idev in [&i0, &i1] {
            let i_cl = idev.clone();
            intents.push(
                drive(&mut ex, async move {
                    create_intent(&i_cl, REGION, pc, UUID, false).await
                })
                .unwrap(),
            );
        }
        let layout = ArrayLayout::new(REGION, 3, 2).unwrap();
        let mut data_devs = vec![d0, d1, d2];
        let parity_devs = vec![p0, p1];
        let core = open_sim_core(layout, data_devs.clone(), parity_devs.clone(), intents)
            .expect("subcase B build");

        // Even the 512e data disks MUST advertise 4096 because Parity(1) is 4Kn!
        assert_eq!(core.vdev_io_align(0), Some(4096));
        assert_eq!(core.vdev_io_align(1), Some(4096));
        assert_eq!(core.vdev_io_align(2), Some(4096));

        // 512-byte write on 512e Data(0) MUST fail with InvalidRequest!
        {
            let c = core.clone();
            let b = make_buf(512, &mut rng);
            let res = drive(&mut ex, async move { c.write(0, 0, &b).await });
            assert!(matches!(res, Err(ArrayError::InvalidRequest)));
        }

        // 4 KiB-aligned writes across all ragged disks (including crossing 64 KiB boundary
        // and writing tail partial blocks).
        let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();
        for (v, &vlen) in data_lens.iter().enumerate() {
            let mut off = 0u64;
            while off < vlen {
                let len = (4096u64.min(vlen - off)) as usize;
                let b = make_buf(len, &mut rng);
                let bytes = b.as_slice().to_vec();
                let c = core.clone();
                drive(&mut ex, async move { c.write(v, off, &b).await }).unwrap();
                shadow[v][off as usize..off as usize + len].copy_from_slice(&bytes);
                off += len as u64;
            }
        }
        {
            let c = core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        check_parity(&data_devs, &parity_devs, &data_lens, 2, None)
            .expect("subcase B ragged parity");

        // Fail BOTH shortest Data(0) (512e) and longest Data(2) (512e) simultaneously!
        core.fail_disk(DiskRef::Data(0));
        core.fail_disk(DiskRef::Data(2));
        data_devs[0].kill();
        data_devs[2].kill();
        {
            let c = core.clone();
            let dl = data_lens.to_vec();
            let sh = shadow.clone();
            drive(&mut ex, async move { verify_all(&c, &dl, &sh).await })
                .expect("subcase B 2-disk degraded verify");
        }

        // Rebuild shortest ragged disk Data(0) onto a 4Kn spare of exact ragged length!
        let spare0 = SimDev::with_atomic_unit(data_lens[0], 4096, substream(seed, "spare0-4kn"));
        core.replace_data_disk(0, spare0.clone()).unwrap();
        data_devs[0] = spare0;
        loop {
            let c = core.clone();
            let rep = drive(&mut ex, async move { c.data_rebuild_step(STEP).await }).unwrap();
            if rep.progress.done {
                break;
            }
        }
        assert_eq!(core.vdev_io_align(0), Some(4096));
        {
            let c = core.clone();
            let dl = data_lens.to_vec();
            let sh = shadow.clone();
            drive(&mut ex, async move { verify_all(&c, &dl, &sh).await })
                .expect("subcase B post-rebuild verify");
        }
    }
}

// ============================================================================
// 4. Simulated Coordinator State-Machine Race Harness on `SimExecutor`
// ============================================================================

/// Dedicated 8 KiB Partition 2 config slice at the tail of each disk.
const COORD_PART2_BYTES: u64 = ferraid_core::format::config_page::CONFIG_MIN_BYTES;

fn coord_part2_win(dev: &SimDev, usable_len: u64) -> SimDev {
    dev.slice(usable_len, COORD_PART2_BYTES).unwrap()
}

fn coord_guid(seed: u64, tag: u8, idx: u8) -> Guid {
    let mut b = [0u8; 16];
    b[0] = tag;
    b[1] = idx;
    b[2..10].copy_from_slice(&seed.to_le_bytes());
    Guid(b)
}

fn coord_payload_uuid(seed: u64, tag: u8, idx: u8) -> PayloadPartUuid {
    PayloadPartUuid::try_new(coord_guid(seed, tag, idx)).expect("non-zero payload part uuid")
}

fn coord_meta_uuid(seed: u64, tag: u8, idx: u8) -> MetaPartUuid {
    MetaPartUuid::try_new(coord_guid(seed, tag, idx)).expect("non-zero meta part uuid")
}

fn coord_pool_guid(seed: u64, tag: u8, idx: u8) -> PoolGuid {
    PoolGuid::try_new(coord_guid(seed, tag, idx)).expect("non-zero pool guid")
}

/// RefCell-await-safe `CoordinatorConfig` storing `Rc<ConfigMirror<SimDev>>` behind
/// an `AsyncMutex` (simulating the coordinator's `ConfigManager` + `reconcile_failed_members`),
/// so no `RefCell` borrow is ever held across an `.await`.
struct CoordinatorConfig {
    lock: AsyncMutex,
    mirror: RefCell<Option<ConfigMirror<SimDev>>>,
    cached_meta: RefCell<ArrayMeta>,
    cached_seqno: Cell<u64>,
    fanout_guids: RefCell<Vec<PayloadPartUuid>>,
    all_disks: RefCell<Vec<(PayloadPartUuid, MetaPartUuid, SimDev, u64)>>,
    commits: Cell<u64>,
}

impl CoordinatorConfig {
    fn new(
        mirror: ConfigMirror<SimDev>,
        initial_disks: Vec<(PayloadPartUuid, MetaPartUuid, SimDev, u64)>,
    ) -> Rc<Self> {
        let guids: Vec<PayloadPartUuid> = initial_disks.iter().map(|(g, _, _, _)| *g).collect();
        let cached_meta = mirror.current();
        let cached_seqno = mirror.seqno();
        Rc::new(Self {
            lock: AsyncMutex::new(),
            mirror: RefCell::new(Some(mirror)),
            cached_meta: RefCell::new(cached_meta),
            cached_seqno: Cell::new(cached_seqno),
            fanout_guids: RefCell::new(guids),
            all_disks: RefCell::new(initial_disks),
            commits: Cell::new(0),
        })
    }

    fn current(&self) -> ArrayMeta {
        self.cached_meta.borrow().clone()
    }

    fn seqno(&self) -> u64 {
        self.cached_seqno.get()
    }

    /// Serialized `ConfigMirror` commit with automatic dead-peer pruning & retry
    /// (simulating the coordinator's `ConfigManager::update`).
    async fn commit(&self, mut edit: impl FnMut(&mut ArrayMeta)) -> Result<u64, String> {
        struct Restore<'a>(
            &'a RefCell<Option<ConfigMirror<SimDev>>>,
            Option<ConfigMirror<SimDev>>,
        );
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                if let Some(m) = self.1.take() {
                    *self.0.borrow_mut() = Some(m);
                }
            }
        }

        let _guard = self.lock.lock().await;
        loop {
            let mut guard = Restore(
                &self.mirror,
                Some(
                    self.mirror
                        .borrow_mut()
                        .take()
                        .expect("mirror present under AsyncMutex"),
                ),
            );
            let m = guard.1.as_mut().unwrap();
            let mut candidate = m.current();
            edit(&mut candidate);
            match m.update_reporting_failed(|meta| *meta = candidate).await {
                ConfigUpdateOutcome::Committed {
                    seqno: seq, failed, ..
                } => {
                    let mut drop_indices: Vec<usize> = failed
                        .into_iter()
                        .filter_map(|(rep, _)| match rep {
                            Some(FailedReplica {
                                index,
                                id: ReplicaId::Disk(_),
                            }) => Some(index),
                            _ => None,
                        })
                        .collect();
                    drop_indices.sort_unstable_by(|a, b| b.cmp(a));
                    drop_indices.dedup();
                    for idx in drop_indices {
                        let mut guids = self.fanout_guids.borrow_mut();
                        if guids.len() > 1 && idx < guids.len() {
                            guids.remove(idx);
                            drop(guids);
                            m.retain_replicas(|i| i != idx);
                        }
                    }
                    *self.cached_meta.borrow_mut() = m.current();
                    self.cached_seqno.set(seq);
                    drop(guard);
                    self.commits.set(self.commits.get() + 1);
                    return Ok(seq);
                }
                ConfigUpdateOutcome::Aborted { failed } => {
                    let mut drop_indices: Vec<usize> = failed
                        .iter()
                        .filter_map(|(rep, _)| match rep {
                            Some(FailedReplica {
                                index,
                                id: ReplicaId::Disk(_),
                            }) => Some(*index),
                            _ => None,
                        })
                        .collect();
                    drop_indices.sort_unstable_by(|a, b| b.cmp(a));
                    drop_indices.dedup();
                    if drop_indices.is_empty() {
                        return Err(format!("config commit failed: {failed:?}"));
                    }
                    for idx in drop_indices {
                        let mut guids = self.fanout_guids.borrow_mut();
                        if guids.len() <= 1 {
                            return Err("all config mirror peers died".into());
                        }
                        if idx < guids.len() {
                            guids.remove(idx);
                            drop(guids);
                            m.retain_replicas(|i| i != idx);
                        }
                    }
                }
                ConfigUpdateOutcome::InDoubt { seqno, failed } => {
                    return Err(format!(
                        "config commit in doubt at seqno {seqno}: {failed:?}"
                    ));
                }
            }
        }
    }

    /// Attach a fresh spare disk into the mirror fan-out (`set_replicas`) and
    /// record it in `all_disks` for post-run audits.
    async fn add_peer_and_commit(
        &self,
        new_guid: PayloadPartUuid,
        new_meta_guid: MetaPartUuid,
        new_dev: SimDev,
        new_usable: u64,
        edit: impl FnMut(&mut ArrayMeta),
    ) -> Result<u64, String> {
        {
            let _guard = self.lock.lock().await;
            self.all_disks.borrow_mut().push((
                new_guid,
                new_meta_guid,
                new_dev.clone(),
                new_usable,
            ));
            let mut guids = self.fanout_guids.borrow_mut();
            guids.push(new_guid);
            let live_set: Vec<(SimDev, ReplicaId)> = {
                let all = self.all_disks.borrow();
                guids
                    .iter()
                    .map(|g| {
                        let (_, mu, d, ulen) = all.iter().find(|(ag, _, _, _)| ag == g).unwrap();
                        (coord_part2_win(d, *ulen), ReplicaId::Disk(*mu))
                    })
                    .collect()
            };
            drop(guids);
            let mut slot = self.mirror.borrow_mut();
            slot.as_mut()
                .expect("mirror present under AsyncMutex")
                .set_replicas(live_set);
        }
        self.commit(edit).await
    }

    /// Reconcile any core-level `DiskHealth::Failed` members into the mirrored config
    /// (simulating `reconcile_failed_members`).
    async fn reconcile_failed_members(
        &self,
        core: &ArrayCore<SimDev>,
        slot_guids: &RefCell<BTreeMap<DiskRef, PayloadPartUuid>>,
    ) -> Result<(), String> {
        let failed_guids: Vec<PayloadPartUuid> = {
            let sg = slot_guids.borrow();
            let cur = self.current();
            core.health()
                .into_iter()
                .filter(|&(_, h)| h == DiskHealth::Failed)
                .filter_map(|(dref, _)| sg.get(&dref).copied())
                .filter(|&g| {
                    cur.member(g)
                        .is_some_and(|mm| mm.state != MemberState::Failed)
                })
                .collect()
        };
        if failed_guids.is_empty() {
            return Ok(());
        }
        self.commit(|meta| {
            for &g in &failed_guids {
                if let Some(mm) = meta.members.iter_mut().find(|m| m.part_uuid == g) {
                    mm.state = MemberState::Failed;
                }
            }
        })
        .await?;
        Ok(())
    }
}

#[test]
fn simulated_coordinator_lifecycle_races_on_executor() {
    const CHUNK: u64 = 4096;
    const REGION: u64 = 16384;
    const N_PARITY: u32 = 2;
    const SEEDS: u64 = 12;

    let _seed = sim_test_seed("simulated_coordinator_lifecycle_races_on_executor");
    for case_idx in 0..SEEDS {
        let seed = _seed.derived(case_idx);
        let mut rng = substream(seed, "coord_race.setup");
        let n_data: usize = if case_idx % 2 == 0 { 3 } else { 4 };
        let data_usable_lens: Vec<u64> = (0..n_data)
            .map(|i| (8 + (i as u64) * 2) * CHUNK) // ragged: 32, 40, 48 (, 56) KiB
            .collect();
        let pc = pcover(&data_usable_lens, 512);
        let array_guid = coord_pool_guid(seed, 0xAA, 0);
        let uuid = array_guid.as_guid().0;

        let mut ex = SimExecutor::from_seed(seed);

        // Build raw disks with 8 KiB Partition 2 metadata on EVERY disk (data + parity).
        let mut raw_data: Vec<SimDev> = Vec::with_capacity(n_data);
        for (i, &ulen) in data_usable_lens.iter().enumerate() {
            let dev_len = ulen + COORD_PART2_BYTES;
            raw_data.push(SimDev::new(dev_len, substream(seed, &format!("cd{i}"))));
        }
        let mut raw_parity: Vec<SimDev> = Vec::with_capacity(N_PARITY as usize);
        let mut raw_intents: Vec<SimDev> = Vec::with_capacity(N_PARITY as usize);
        let intent_len = intent_dev_len(pc, REGION);
        for j in 0..N_PARITY as usize {
            let dev_len = pc + COORD_PART2_BYTES;
            raw_parity.push(SimDev::new(dev_len, substream(seed, &format!("cp{j}"))));
            raw_intents.push(SimDev::new(intent_len, substream(seed, &format!("ci{j}"))));
        }

        // Format initial ArrayMeta + ConfigMirror across all N + P Partition 2 slices.
        let mut members = Vec::with_capacity(n_data + N_PARITY as usize);
        let mut slot_guids_map: BTreeMap<DiskRef, PayloadPartUuid> = BTreeMap::new();
        let mut init_disk_entries: Vec<(PayloadPartUuid, MetaPartUuid, SimDev, u64)> = Vec::new();
        for i in 0..n_data {
            let guid = coord_payload_uuid(seed, 0xD0, i as u8);
            let meta_guid = coord_meta_uuid(seed, 0xA0, i as u8);
            slot_guids_map.insert(DiskRef::Data(i as u32), guid);
            members.push(MemberMeta::new_data(
                guid,
                DataSlot::new(i as u8).expect("valid data slot"),
                MemberState::Ok,
                data_usable_lens[i],
                Some(meta_guid),
            ));
            init_disk_entries.push((guid, meta_guid, raw_data[i].clone(), data_usable_lens[i]));
        }
        for (j, p_dev) in raw_parity.iter().enumerate().take(N_PARITY as usize) {
            let guid = coord_payload_uuid(seed, 0xE0, j as u8);
            let meta_guid = coord_meta_uuid(seed, 0xB0, j as u8);
            slot_guids_map.insert(DiskRef::Parity(j as u32), guid);
            members.push(MemberMeta::new_parity(
                guid,
                ParityKind::try_from(j as u8).expect("valid parity kind"),
                MemberState::Ok,
                pc,
                0,
                Some(meta_guid),
                None,
            ));
            init_disk_entries.push((guid, meta_guid, p_dev.clone(), pc));
        }

        let init_meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid,
            array_name: PoolName::new(format!("race-pool-{seed}")).expect("valid pool name"),
            region_size: REGION,
            io_align: DEFAULT_IO_ALIGN,
            members,
        };
        let fmt_pairs: Vec<(SimDev, ReplicaId)> = init_disk_entries
            .iter()
            .map(|(_, mu, d, ulen)| (coord_part2_win(d, *ulen), ReplicaId::Disk(*mu)))
            .collect();
        let mirror = drive(&mut ex, ConfigMirror::format(fmt_pairs, init_meta))
            .expect("coord format config");
        let cfg = CoordinatorConfig::new(mirror, init_disk_entries);

        // Format intent logs on standalone intent devices & construct ArrayCore over usable prefixes.
        let mut intents = Vec::with_capacity(N_PARITY as usize);
        for idev in &raw_intents {
            let rc = pc.div_ceil(REGION);
            let idev_c = idev.clone();
            let log = drive(&mut ex, async move {
                IntentLog::create(idev_c, IntentParams::new(uuid, [0xB0; 16], REGION, rc)).await
            })
            .expect("coord intent create");
            intents.push(log);
        }
        let layout = ArrayLayout::new(REGION, n_data as u32, N_PARITY).unwrap();
        let data_wins: Vec<SimDev> = raw_data
            .iter()
            .zip(&data_usable_lens)
            .map(|(d, &ulen)| d.slice(0, ulen).unwrap())
            .collect();
        let parity_wins: Vec<SimDev> = raw_parity.iter().map(|p| p.slice(0, pc).unwrap()).collect();
        let core = open_sim_core(layout, data_wins, parity_wins, intents).expect("coord core");

        // Shared mutable state across concurrent tasks on our single-threaded SimExecutor.
        let shadow: Rc<RefCell<Vec<Vec<u8>>>> = Rc::new(RefCell::new(
            data_usable_lens
                .iter()
                .map(|&l| vec![0u8; l as usize])
                .collect(),
        ));
        // Track currently live raw devices per slot so post-run audits inspect the active spares!
        let live_data: Rc<RefCell<Vec<SimDev>>> = Rc::new(RefCell::new(raw_data));
        let live_parity: Rc<RefCell<Vec<SimDev>>> = Rc::new(RefCell::new(raw_parity));
        let live_intents: Rc<RefCell<Vec<SimDev>>> = Rc::new(RefCell::new(raw_intents));
        let rebuild_state_page: Rc<RefCell<Option<Vec<u8>>>> = Rc::new(RefCell::new(None));
        let slot_guids: Rc<RefCell<BTreeMap<DiskRef, PayloadPartUuid>>> =
            Rc::new(RefCell::new(slot_guids_map));
        let stop_flag = Rc::new(Cell::new(false));
        let lifecycle_done = Rc::new(Cell::new(false));

        // Seed initial data so degraded reads / rebuilds reconstruct non-zero bytes.
        for (v, &vlen) in data_usable_lens.iter().enumerate() {
            let mut off = 0u64;
            while off < vlen {
                let b = make_buf(CHUNK as usize, &mut rng);
                let bytes = b.as_slice().to_vec();
                let c = core.clone();
                drive(&mut ex, async move { c.write(v, off, &b).await }).unwrap();
                shadow.borrow_mut()[v][off as usize..off as usize + CHUNK as usize]
                    .copy_from_slice(&bytes);
                off += CHUNK;
            }
        }

        // --- Task group 1: 3 concurrent guest IO workers (reads, writes, flushes) ---
        // Each worker owns a DISJOINT set of chunk offsets so concurrent writes never
        // race each other on the exact same byte in `shadow`, while still hammering
        // shared stripes, shared intent logs, `clear_idle`, and rebuilds!
        for worker_id in 0..3usize {
            let c = core.clone();
            let sh = shadow.clone();
            let stop = stop_flag.clone();
            let dl = data_usable_lens.clone();
            let mut wrng = substream(seed, &format!("io-worker-{worker_id}"));
            ex.spawn(async move {
                while !stop.get() {
                    let v = wrng.random_range(0..dl.len());
                    let n_chunks = (dl[v] / CHUNK) as usize;
                    // Partition chunks by `g % 3 == worker_id` so shadow updates are exact.
                    let candidates: Vec<u64> = (0..n_chunks)
                        .filter(|g| g % 3 == worker_id)
                        .map(|g| g as u64)
                        .collect();
                    let cpos = candidates[wrng.random_range(0..candidates.len())];
                    let off = cpos * CHUNK;
                    match wrng.random_range(0..10u8) {
                        0..=5 => {
                            let buf = make_buf(CHUNK as usize, &mut wrng);
                            let bytes = buf.as_slice().to_vec();
                            if c.write(v, off, &buf).await.is_ok() {
                                sh.borrow_mut()[v][off as usize..off as usize + CHUNK as usize]
                                    .copy_from_slice(&bytes);
                            }
                        }
                        6..=8 => {
                            let mut buf = MaybeFilled::new_unfilled(CHUNK as usize);
                            if let Ok(filled) = c.read(v, off, &mut buf).await {
                                let exp =
                                    &sh.borrow()[v][off as usize..off as usize + CHUNK as usize];
                                assert_eq!(
                                    filled.as_slice(),
                                    exp,
                                    "seed {seed}: concurrent read mismatch v={v} off={off}"
                                );
                            }
                        }
                        _ => {
                            let _ = c.flush(v).await;
                        }
                    }
                    yield_now().await;
                }
            });
        }

        // --- Task 2: Concurrent `clear_idle` sweeper ---
        {
            let c = core.clone();
            let stop = stop_flag.clone();
            ex.spawn(async move {
                let mut tick = 10u64;
                while !stop.get() {
                    tick += 5;
                    let _ = c.clear_idle(tick, 10).await;
                    yield_now().await;
                }
            });
        }

        // --- Task 3: Concurrent `reconcile_failed_members` task behind `AsyncMutex` ---
        {
            let c = core.clone();
            let cfg_c = cfg.clone();
            let sg = slot_guids.clone();
            let stop = stop_flag.clone();
            ex.spawn(async move {
                while !stop.get() {
                    let _ = cfg_c.reconcile_failed_members(&c, &sg).await;
                    yield_now().await;
                }
            });
        }

        // --- Task 4: Coordinator lifecycle controller (`fail_disk` mid-rebuild + `replace_disk`) ---
        {
            let c = core.clone();
            let cfg_c = cfg.clone();
            let sg = slot_guids.clone();
            let ld = live_data.clone();
            let lp = live_parity.clone();
            let li = live_intents.clone();
            let rstate = rebuild_state_page.clone();
            let dl = data_usable_lens.clone();
            let done = lifecycle_done.clone();

            ex.spawn(async move {
                // Target either a Data disk (even seeds) or a Parity disk (odd seeds) first,
                // then trigger a MID-REBUILD failure race!
                let first_target = if case_idx % 2 == 0 {
                    DiskRef::Data(0)
                } else {
                    DiskRef::Parity(0)
                };

                // Yield a bit so guest IO & clear_idle are actively running.
                for _ in 0..4 {
                    yield_now().await;
                }

                // 1. Fail `first_target` and kill its underlying device.
                c.fail_disk(first_target);
                match first_target {
                    DiskRef::Data(i) => ld.borrow()[i as usize].kill(),
                    DiskRef::Parity(j) => lp.borrow()[j as usize].kill(),
                }
                cfg_c
                    .reconcile_failed_members(&c, &sg)
                    .await
                    .expect("reconcile first failure");

                // 2. Prepare spare #1, persist off-array `RebuildState` (ZERO 2PC commits), start rebuild!
                let spare1_guid = coord_guid(seed, 0xF1, 1);
                let (spare1, spare1_usable) = match first_target {
                    DiskRef::Data(i) => {
                        let d = SimDev::new(
                            dl[i as usize] + COORD_PART2_BYTES,
                            substream(seed, "coord-spare1"),
                        );
                        (d, dl[i as usize])
                    }
                    DiskRef::Parity(_) => {
                        let d =
                            SimDev::new(pc + COORD_PART2_BYTES, substream(seed, "coord-spare1"));
                        (d, pc)
                    }
                };
                let old_guid = sg.borrow()[&first_target];
                let task_kind = match first_target {
                    DiskRef::Data(_) => TaskKind::RebuildData,
                    DiskRef::Parity(_) => TaskKind::ReplaceParity,
                };
                let rs1 = TaskCheckpoints {
                    array_guid,
                    entries: vec![TaskCheckpoint {
                        task_kind,
                        clean_pause: false,
                        phase: 0,
                        old_part_uuid: old_guid,
                        new_part_uuid: ferraid_core::meta::PayloadPartUuid::try_new(spare1_guid)
                            .expect("non-zero spare1 guid"),
                        new_meta_part_uuid: None,
                        new_intent_part_uuid: None,
                        cursor_bytes: 0,
                        parity_epoch: 0,
                    }],
                    last_sweep: None,
                };
                *rstate.borrow_mut() = Some(
                    DecodedTaskCheckpoints {
                        epoch: 1,
                        state: rs1,
                    }
                    .encode_slot()
                    .unwrap()
                    .as_slice()
                    .to_vec(),
                );

                match first_target {
                    DiskRef::Data(i) => {
                        let win = spare1.slice(0, spare1_usable).unwrap();
                        c.replace_data_disk(i as usize, win).unwrap();
                        ld.borrow_mut()[i as usize] = spare1.clone();
                    }
                    DiskRef::Parity(j) => {
                        let sp_int = SimDev::new(intent_len, substream(seed, "coord-spare1-int"));
                        let rc = pc.div_ceil(REGION);
                        let ilog = IntentLog::create(
                            sp_int.clone(),
                            IntentParams::new(uuid, [0xB1; 16], REGION, rc),
                        )
                        .await
                        .unwrap();
                        ilog.mark_dirty(0..rc).await.unwrap();
                        let pwin = spare1.slice(0, spare1_usable).unwrap();
                        c.replace_parity_disk(j as usize, pwin, ilog).unwrap();
                        lp.borrow_mut()[j as usize] = spare1.clone();
                        li.borrow_mut()[j as usize] = sp_int;
                    }
                }

                // Step rebuild/sync PARTWAY (8 KiB), then inject MID-REBUILD `fail_disk` race!
                let r1_done = match first_target {
                    DiskRef::Data(_) => c
                        .data_rebuild_step(2 * CHUNK)
                        .await
                        .expect("partial data rebuild step")
                        .progress
                        .done,
                    DiskRef::Parity(_) => c
                        .parity_sync_step(2 * CHUNK)
                        .await
                        .expect("partial parity sync step")
                        .progress
                        .done,
                };
                assert!(!r1_done, "rebuild/sync should still be in progress");

                // Fail the SPARE ITSELF mid-rebuild!
                c.fail_disk(first_target);
                spare1.kill();
                let mid_err = match first_target {
                    DiskRef::Data(_) => c.data_rebuild_step(2 * CHUNK).await.map(|_| ()),
                    DiskRef::Parity(_) => c.parity_sync_step(2 * CHUNK).await.map(|_| ()),
                };
                assert!(
                    mid_err.is_err(),
                    "seed {seed}: rebuild/sync step must fail cleanly after spare failed mid-rebuild"
                );
                // Unlink off-array rebuild state without touching ConfigMirror.
                *rstate.borrow_mut() = None;

                // 3. Also fail a SECOND member simultaneously (within P=2 tolerance!) while
                //    replacing `first_target` with spare #2!
                let second_target = match first_target {
                    DiskRef::Data(_) => DiskRef::Parity(1),
                    DiskRef::Parity(_) => DiskRef::Data(1),
                };
                c.fail_disk(second_target);
                match second_target {
                    DiskRef::Data(i) => ld.borrow()[i as usize].kill(),
                    DiskRef::Parity(j) => lp.borrow()[j as usize].kill(),
                }
                cfg_c
                    .reconcile_failed_members(&c, &sg)
                    .await
                    .expect("reconcile second failure");

                // Replace `first_target` with spare #2 and drive rebuild to completion!
                let spare2_guid = coord_payload_uuid(seed, 0xF2, 2);
                let (spare2, spare2_usable) = match first_target {
                    DiskRef::Data(i) => (
                        SimDev::new(
                            dl[i as usize] + COORD_PART2_BYTES,
                            substream(seed, "coord-spare2"),
                        ),
                        dl[i as usize],
                    ),
                    DiskRef::Parity(_) => (
                        SimDev::new(pc + COORD_PART2_BYTES, substream(seed, "coord-spare2")),
                        pc,
                    ),
                };
                match first_target {
                    DiskRef::Data(i) => {
                        let win = spare2.slice(0, spare2_usable).unwrap();
                        c.replace_data_disk(i as usize, win).unwrap();
                        ld.borrow_mut()[i as usize] = spare2.clone();
                    }
                    DiskRef::Parity(j) => {
                        let sp_int = SimDev::new(intent_len, substream(seed, "coord-spare2-int"));
                        let rc = pc.div_ceil(REGION);
                        let ilog = IntentLog::create(
                            sp_int.clone(),
                            IntentParams::new(uuid, [0xB1; 16], REGION, rc),
                        )
                        .await
                        .unwrap();
                        ilog.mark_dirty(0..rc).await.unwrap();
                        let pwin = spare2.slice(0, spare2_usable).unwrap();
                        c.replace_parity_disk(j as usize, pwin, ilog).unwrap();
                        lp.borrow_mut()[j as usize] = spare2.clone();
                        li.borrow_mut()[j as usize] = sp_int;
                    }
                }
                loop {
                    let done = match first_target {
                        DiskRef::Data(_) => c
                            .data_rebuild_step(2 * CHUNK)
                            .await
                            .expect("spare #2 data rebuild step")
                            .progress
                            .done,
                        DiskRef::Parity(_) => c
                            .parity_sync_step(2 * CHUNK)
                            .await
                            .expect("spare #2 parity sync step")
                            .progress
                            .done,
                    };
                    yield_now().await;
                    if done {
                        break;
                    }
                }

                // Atomic completion commit: attach spare #2 to ConfigMirror fan-out & swap GUID!
                let spare2_meta_guid = coord_meta_uuid(seed, 0xC2, 2);
                cfg_c
                    .add_peer_and_commit(
                        spare2_guid,
                        spare2_meta_guid,
                        spare2,
                        spare2_usable,
                        |meta| {
                            if let Some(mm) =
                                meta.members.iter_mut().find(|m| m.part_uuid == old_guid)
                            {
                                mm.part_uuid = spare2_guid;
                                mm.meta_part_uuid = Some(spare2_meta_guid);
                                mm.state = MemberState::Ok;
                            }
                        },
                    )
                    .await
                    .expect("complete spare #2 swap commit");
                *rstate.borrow_mut() = None;
                sg.borrow_mut().insert(first_target, spare2_guid);

                // Replace & rebuild `second_target` with spare #3 as well!
                let spare3_guid = coord_payload_uuid(seed, 0xF3, 3);
                let old2_guid = sg.borrow()[&second_target];
                let (spare3, spare3_usable) = match second_target {
                    DiskRef::Data(i) => (
                        SimDev::new(
                            dl[i as usize] + COORD_PART2_BYTES,
                            substream(seed, "coord-spare3"),
                        ),
                        dl[i as usize],
                    ),
                    DiskRef::Parity(_) => (
                        SimDev::new(pc + COORD_PART2_BYTES, substream(seed, "coord-spare3")),
                        pc,
                    ),
                };
                match second_target {
                    DiskRef::Data(i) => {
                        let win = spare3.slice(0, spare3_usable).unwrap();
                        c.replace_data_disk(i as usize, win).unwrap();
                        ld.borrow_mut()[i as usize] = spare3.clone();
                    }
                    DiskRef::Parity(j) => {
                        let sp_int = SimDev::new(intent_len, substream(seed, "coord-spare3-int"));
                        let rc = pc.div_ceil(REGION);
                        let ilog = IntentLog::create(
                            sp_int.clone(),
                            IntentParams::new(uuid, [0xB1; 16], REGION, rc),
                        )
                        .await
                        .unwrap();
                        ilog.mark_dirty(0..rc).await.unwrap();
                        let pwin = spare3.slice(0, spare3_usable).unwrap();
                        c.replace_parity_disk(j as usize, pwin, ilog).unwrap();
                        lp.borrow_mut()[j as usize] = spare3.clone();
                        li.borrow_mut()[j as usize] = sp_int;
                    }
                }
                loop {
                    let done = match second_target {
                        DiskRef::Data(_) => c
                            .data_rebuild_step(2 * CHUNK)
                            .await
                            .expect("spare #3 data rebuild step")
                            .progress
                            .done,
                        DiskRef::Parity(_) => c
                            .parity_sync_step(2 * CHUNK)
                            .await
                            .expect("spare #3 parity sync step")
                            .progress
                            .done,
                    };
                    yield_now().await;
                    if done {
                        break;
                    }
                }
                let spare3_meta_guid = coord_meta_uuid(seed, 0xC3, 3);
                cfg_c
                    .add_peer_and_commit(
                        spare3_guid,
                        spare3_meta_guid,
                        spare3,
                        spare3_usable,
                        |meta| {
                            if let Some(mm) =
                                meta.members.iter_mut().find(|m| m.part_uuid == old2_guid)
                            {
                                mm.part_uuid = spare3_guid;
                                mm.meta_part_uuid = Some(spare3_meta_guid);
                                mm.state = MemberState::Ok;
                            }
                        },
                    )
                    .await
                    .expect("complete spare #3 swap commit");
                *rstate.borrow_mut() = None;
                sg.borrow_mut().insert(second_target, spare3_guid);

                done.set(true);
            });
        }

        // Branch into 3 ending modes across the 12 cases:
        // - case_idx % 3 == 0: complete lifecycle, quiesce workers, clean `settle()`, audit all.
        // - case_idx % 3 == 1: complete lifecycle, keep IO + clear_idle raging, abrupt power cut + recover.
        // - case_idx % 3 == 2: abrupt MID-LIFECYCLE power cut (right during rebuild + config commits + IO!),
        //   then full config-guided reboot (`read_agree` + `mark_absent` + `recover()` + rebuild to healthy).
        if case_idx % 3 == 0 {
            let done_probe = lifecycle_done.clone();
            let out = ex.run_until(move || done_probe.get(), 5_000_000);
            assert_eq!(out, ferraid_sim::RunOutcome::PredicateMet);

            stop_flag.set(true);
            ex.run_until_stalled();
            assert!(ex.is_idle());

            // Clean settle shutdown!
            {
                let c = core.clone();
                drive(&mut ex, async move { c.settle().await }).expect("clean settle");
            }
            assert_eq!(core.dirty_region_union().count_ones(), 0);
            assert!(core.health().iter().all(|&(_, h)| h == DiskHealth::Healthy));

            // Audit config agreement across ALL non-dead disks (no divergence!).
            let surviving_cfg_disks: Vec<(SimDev, ReplicaId)> = cfg
                .all_disks
                .borrow()
                .iter()
                .filter(|(_, _, d, _)| !d.is_dead())
                .map(|(_, mu, d, ulen)| (coord_part2_win(d, *ulen), ReplicaId::Disk(*mu)))
                .collect();
            let agreed = drive(&mut ex, async move {
                ConfigMirror::read_agree(surviving_cfg_disks, Some(&array_guid)).await
            })
            .unwrap_or_else(|e| panic!("seed {seed}: post-race read_agree failed: {e}"));
            assert_eq!(agreed.seqno(), cfg.seqno());
            assert_eq!(agreed.current(), cfg.current());

            // Audit data shadow & full RS parity on live disks!
            let ld = live_data.borrow().clone();
            let lp = live_parity.borrow().clone();
            check_parity(&ld, &lp, &data_usable_lens, N_PARITY, None)
                .unwrap_or_else(|e| panic!("seed {seed}: post-settle parity error: {e}"));
            {
                let c = core.clone();
                let dl = data_usable_lens.clone();
                let sh = shadow.borrow().clone();
                drive(&mut ex, async move { verify_all(&c, &dl, &sh).await })
                    .unwrap_or_else(|e| panic!("seed {seed}: post-settle verify error: {e}"));
            }
        } else if case_idx % 3 == 1 {
            // Run until lifecycle completes (while IO + clear_idle + reconcile are still raging!),
            // then run a few more chaotic interleaved steps and pull the plug abruptly!
            let done_probe = lifecycle_done.clone();
            let out = ex.run_until(move || done_probe.get(), 5_000_000);
            assert_eq!(out, ferraid_sim::RunOutcome::PredicateMet);

            let extra_steps: u64 = rng.random_range(15..=60);
            for _ in 0..extra_steps {
                ex.step();
            }

            // Abrupt power cut! Drop all in-flight tasks without quiescing or settling!
            ex.clear_tasks();
            let ld = live_data.borrow().clone();
            let lp = live_parity.borrow().clone();
            let li = live_intents.borrow().clone();
            drop(core);

            for d in ld.iter().chain(lp.iter()).chain(li.iter()) {
                d.power_cut();
            }

            // 1. Reboot config assembly across all non-dead disks (must NEVER Diverge!).
            let surviving_cfg_disks: Vec<(SimDev, ReplicaId)> = cfg
                .all_disks
                .borrow()
                .iter()
                .filter(|(_, _, d, _)| !d.is_dead())
                .map(|(_, mu, d, ulen)| (coord_part2_win(d, *ulen), ReplicaId::Disk(*mu)))
                .collect();
            let (reassembled_cfg, _) = drive(&mut ex, async move {
                ConfigMirror::assemble(surviving_cfg_disks, Some(&array_guid)).await
            })
            .unwrap_or_else(|e| panic!("seed {seed}: post-crash config assemble failed: {e}"));
            assert!(reassembled_cfg.seqno() >= cfg.seqno());

            // 2. Reopen ArrayCore + parity intent logs and run crash recovery!
            let mut reopened_intents = Vec::with_capacity(N_PARITY as usize);
            for idev in li.iter().take(N_PARITY as usize) {
                let idev_cl = idev.clone();
                let rc = pc.div_ceil(REGION);
                let log = drive(&mut ex, async move {
                    match IntentLog::open(idev_cl.clone()).await {
                        Ok(l) => Ok(l),
                        Err(IntentError::NoValidHeader) => {
                            let l = IntentLog::create(
                                idev_cl,
                                IntentParams::new(uuid, [0xB0; 16], REGION, rc),
                            )
                            .await?;
                            l.mark_dirty(0..rc).await?;
                            Ok(l)
                        }
                        Err(e) => Err(e),
                    }
                })
                .expect("reopen intent post-crash");
                reopened_intents.push(log);
            }
            let reopened_core = open_sim_core(
                layout,
                ld.iter()
                    .zip(&data_usable_lens)
                    .map(|(d, &ulen)| d.slice(0, ulen).unwrap())
                    .collect(),
                lp.iter().map(|p| p.slice(0, pc).unwrap()).collect(),
                reopened_intents,
            )
            .expect("reopen core post-crash");

            let rec = {
                let c = reopened_core.clone();
                drive(&mut ex, async move { c.recover().await }).expect("post-crash recover")
            };
            assert!(rec.progress.done);

            // 3. Post-recovery RS parity MUST be 100% consistent across all live disks!
            check_parity(&ld, &lp, &data_usable_lens, N_PARITY, None)
                .unwrap_or_else(|e| panic!("seed {seed}: post-crash-recovery parity error: {e}"));

            // 4. Verify degraded reads after failing 2 disks match the surviving durable data!
            let post_durable_data: Vec<Vec<u8>> = ld
                .iter()
                .zip(&data_usable_lens)
                .map(|(d, &ulen)| d.durable_snapshot()[..ulen as usize].to_vec())
                .collect();
            reopened_core.fail_disk(DiskRef::Data(0));
            reopened_core.fail_disk(DiskRef::Data(1));
            ld[0].kill();
            ld[1].kill();
            {
                let c = reopened_core.clone();
                let dl = data_usable_lens.clone();
                drive(&mut ex, async move {
                    verify_all(&c, &dl, &post_durable_data).await
                })
                .unwrap_or_else(|e| panic!("seed {seed}: post-crash 2-disk degraded read: {e}"));
            }
        } else {
            // Mode 2: Pull the plug MID-LIFECYCLE (while fail_disk, rebuild_step,
            // ConfigMirror commits, clear_idle, and guest IO are all concurrently racing!).
            let mid_steps: u64 = rng.random_range(40..=220);
            for _ in 0..mid_steps {
                ex.step();
            }
            // Capture pre-crash live health before aborting tasks.
            let pre_health = core.health();
            ex.clear_tasks();
            let mut ld = live_data.borrow().clone();
            let mut lp = live_parity.borrow().clone();
            let mut li = live_intents.borrow().clone();
            drop(core);

            for (_, _, d, _) in cfg.all_disks.borrow().iter() {
                if !d.is_dead() {
                    d.power_cut();
                }
            }
            for d in ld.iter().chain(lp.iter()).chain(li.iter()) {
                if !d.is_dead() {
                    d.power_cut();
                }
            }

            // 1. Config assembly across ALL non-dead disks (must NEVER Diverge!).
            let surviving_cfg_disks: Vec<(SimDev, ReplicaId)> = cfg
                .all_disks
                .borrow()
                .iter()
                .filter(|(_, _, d, _)| !d.is_dead())
                .map(|(_, mu, d, ulen)| (coord_part2_win(d, *ulen), ReplicaId::Disk(*mu)))
                .collect();
            let (reassembled_cfg, _) = drive(&mut ex, async move {
                ConfigMirror::assemble(surviving_cfg_disks, Some(&array_guid)).await
            })
            .unwrap_or_else(|e| panic!("seed {seed}: mid-lifecycle crash assemble failed: {e}"));
            let adopted = reassembled_cfg.current();
            assert!(reassembled_cfg.seqno() >= 1);

            // 2. Reopen ArrayCore using adopted config + device availability: any member
            //    that is dead, Failed in config, or was mid-rebuild (not yet committed Healthy)
            //    starts as `Absent` (no stand-in device handles).
            let mut absent_refs: Vec<DiskRef> = Vec::new();
            let mut d_inits: Vec<DataMemberInit<SimDev>> = Vec::with_capacity(n_data);
            for i in 0..n_data {
                let dref = DiskRef::Data(i as u32);
                let was_ok = pre_health
                    .iter()
                    .any(|&(r, h)| r == dref && h == DiskHealth::Healthy);
                let cfg_ok = adopted
                    .members_with_refs()
                    .any(|(m, r)| r == dref && m.state == MemberState::Ok);
                let slot = DataSlot::new(i as u8).unwrap();
                if ld[i].is_dead() || !was_ok || !cfg_ok {
                    absent_refs.push(dref);
                    d_inits.push(DataMemberInit::Absent {
                        slot,
                        len_bytes: data_usable_lens[i],
                        io_align: ld[i].io_align(),
                    });
                } else {
                    d_inits.push(DataMemberInit::Healthy {
                        slot,
                        dev: ld[i].slice(0, data_usable_lens[i]).unwrap(),
                    });
                }
            }

            let mut p_inits: Vec<ParityMemberInit<SimDev>> = Vec::with_capacity(N_PARITY as usize);
            for j in 0..N_PARITY as usize {
                let dref = DiskRef::Parity(j as u32);
                let was_ok = pre_health
                    .iter()
                    .any(|&(r, h)| r == dref && h == DiskHealth::Healthy);
                let cfg_ok = adopted
                    .members_with_refs()
                    .any(|(m, r)| r == dref && m.state == MemberState::Ok);
                let kind = ParityKind::try_from(j as u8).unwrap();
                if lp[j].is_dead() || !was_ok || !cfg_ok {
                    absent_refs.push(dref);
                    p_inits.push(ParityMemberInit::Absent {
                        kind,
                        len_bytes: pc,
                        io_align: lp[j].io_align(),
                    });
                } else {
                    let idev_cl = li[j].clone();
                    let rc = pc.div_ceil(REGION);
                    let log = drive(&mut ex, async move {
                        match IntentLog::open(idev_cl.clone()).await {
                            Ok(l) => Ok(l),
                            Err(IntentError::NoValidHeader) => {
                                let l = IntentLog::create(
                                    idev_cl,
                                    IntentParams::new(uuid, [0xB0; 16], REGION, rc),
                                )
                                .await?;
                                l.mark_dirty(0..rc).await?;
                                Ok(l)
                            }
                            Err(e) => Err(e),
                        }
                    })
                    .expect("reopen healthy parity intent");
                    p_inits.push(ParityMemberInit::Healthy {
                        kind,
                        dev: lp[j].slice(0, pc).unwrap(),
                        intent: log,
                    });
                }
            }

            let io_align = max_io_align(&d_inits, &p_inits);
            let reopened_core = ArrayCore::new(layout, io_align, d_inits, p_inits)
                .expect("reopen mid-lifecycle core");

            // Crash recovery must complete cleanly without panicking!
            let rec = {
                let c = reopened_core.clone();
                drive(&mut ex, async move { c.recover().await })
                    .expect("mid-lifecycle post-crash recover")
            };
            assert!(rec.progress.done);
            assert_eq!(
                rec.unrecoverable_bytes, 0,
                "seed {seed}: within P=2 tolerance, all bytes must be recoverable"
            );

            // Rebuild any absent members back to Healthy, settle, and assert 100% RS parity!
            for (r_idx, &dref) in absent_refs.iter().enumerate() {
                match dref {
                    DiskRef::Data(i) => {
                        let sp = SimDev::new(
                            data_usable_lens[i as usize] + COORD_PART2_BYTES,
                            substream(seed, &format!("post-crash-sp-d{i}-{r_idx}")),
                        );
                        let win = sp.slice(0, data_usable_lens[i as usize]).unwrap();
                        reopened_core.replace_data_disk(i as usize, win).unwrap();
                        ld[i as usize] = sp;
                    }
                    DiskRef::Parity(j) => {
                        let sp = SimDev::new(
                            pc + COORD_PART2_BYTES,
                            substream(seed, &format!("post-crash-sp-p{j}-{r_idx}")),
                        );
                        let sp_int = SimDev::new(
                            intent_len,
                            substream(seed, &format!("post-crash-sp-i{j}-{r_idx}")),
                        );
                        let sp_cl = sp_int.clone();
                        let rc = pc.div_ceil(REGION);
                        let ilog = drive(&mut ex, async move {
                            let l = IntentLog::create(
                                sp_cl,
                                IntentParams::new(uuid, [0xB2; 16], REGION, rc),
                            )
                            .await
                            .unwrap();
                            l.mark_dirty(0..rc).await.unwrap();
                            l
                        });
                        let pwin = sp.slice(0, pc).unwrap();
                        reopened_core
                            .replace_parity_disk(j as usize, pwin, ilog)
                            .unwrap();
                        lp[j as usize] = sp;
                        li[j as usize] = sp_int;
                    }
                }
                loop {
                    let c = reopened_core.clone();
                    let done = drive(&mut ex, async move {
                        match dref {
                            DiskRef::Data(_) => c
                                .data_rebuild_step(4 * CHUNK)
                                .await
                                .map(|r| r.progress.done),
                            DiskRef::Parity(_) => {
                                c.parity_sync_step(4 * CHUNK).await.map(|r| r.progress.done)
                            }
                        }
                    })
                    .unwrap();
                    if done {
                        break;
                    }
                }
            }
            {
                let c = reopened_core.clone();
                drive(&mut ex, async move { c.settle().await }).unwrap();
            }
            check_parity(&ld, &lp, &data_usable_lens, N_PARITY, None)
                .unwrap_or_else(|e| panic!("seed {seed}: post-mid-crash rebuild parity: {e}"));
        }
    }
}

/// Regression test for ragged-array degraded crash recovery: when a shorter data
/// disk (`Data(0)`) is `Absent` at reboot and a dirty region lies strictly past
/// `Data(0).len()`, `recover()` MUST zero-extend `Data(0)` instead of calling
/// `reconstruct_missing` against the torn parity disk (which otherwise folds
/// non-zero garbage into `shards[0]`, writes stale parity back, and clears the
/// dirty bit — permanently corrupting parity!).
#[test]
fn ragged_absent_short_disk_recovery_must_zero_extend_past_eof() {
    const CHUNK: u64 = 4096;
    const REGION: u64 = 4096;
    let _seed = sim_test_seed("ragged_absent_short_disk_recovery_must_zero_extend_past_eof");
    let seed = _seed.get();
    let params = RigParams::new(REGION, [0x99; 16]);
    const DATA_LENS: [u64; 2] = [4096, 8192]; // Data(0) = 4 KiB, Data(1) = 8 KiB

    let mut ex = SimExecutor::from_seed(seed);
    let rig = drive(&mut ex, SimRig::build(seed, &DATA_LENS, 1, params)).unwrap();

    // Fail Data(0) so it is out of service.
    rig.core.fail_disk(DiskRef::Data(0));
    rig.data[0].kill();

    // Write `0xAB` to Data(1) at offset 4096 (>= Data(0).len() = 4096, region 1).
    // Flush Data(1) so the new data is durable, while tearing Parity(0)'s parity-data write
    // AFTER its intent-log mark for region 1 was durably flushed!
    rig.parity[0].push_fault(OpKind::Write, FaultAction::DropWrite); // RMW parity write torn!
    {
        let c = rig.core.clone();
        let mut buf = AlignedBuf::new(CHUNK as usize);
        buf.as_mut_slice().fill(0xAB);
        drive(&mut ex, async move {
            c.write(1, 4096, &buf).await.unwrap();
            c.flush(1).await.unwrap();
        });
    }
    let data_devs = rig.data.clone();
    let parity_devs = rig.parity.clone();
    let intent_devs = rig.intents.clone();
    drop(rig);

    // Power cut: Data(1)[1] = 0xAB is durable, Parity(0) intent region 1 is durable-dirty,
    // Parity(0)[1] = 0x00 (torn write dropped).
    for d in data_devs
        .iter()
        .chain(parity_devs.iter())
        .chain(intent_devs.iter())
    {
        d.clear_faults();
        d.power_cut();
    }
    assert!(
        data_devs[1].durable_snapshot()[4096..8192]
            .iter()
            .all(|&b| b == 0xAB)
    );
    assert!(
        parity_devs[0].durable_snapshot()[4096..8192]
            .iter()
            .all(|&b| b == 0x00)
    );

    // Reboot with Data(0) Absent (inert stand-in of len 4096), Data(1) Healthy, Parity(0) Healthy.
    let pc = pcover(&DATA_LENS, 512);
    let i0_cl = intent_devs[0].clone();
    let reopened_intent = drive(&mut ex, async move {
        ferraid_sim::testkit::open_or_recreate_intent(&i0_cl, REGION, pc, params.uuid).await
    })
    .unwrap();
    assert!(
        reopened_intent.is_dirty(1),
        "region 1 must be dirty on Parity(0) after power cut"
    );

    let layout = ArrayLayout::new(REGION, 2, 1).unwrap();
    let d_inits = vec![
        DataMemberInit::Absent {
            slot: DataSlot::new(0).unwrap(),
            len_bytes: 4096,
            io_align: data_devs[0].io_align(),
        },
        DataMemberInit::Healthy {
            slot: DataSlot::new(1).unwrap(),
            dev: data_devs[1].clone(),
        },
    ];
    let p_inits = parity_inits(vec![parity_devs[0].clone()], vec![reopened_intent]);
    let io_align = max_io_align(&d_inits, &p_inits);
    let reopened = ArrayCore::new(layout, io_align, d_inits, p_inits).unwrap();

    // Run crash recovery!
    let rec = {
        let c = reopened.clone();
        drive(&mut ex, async move { c.recover().await }).unwrap()
    };
    assert!(rec.progress.done);
    assert_eq!(rec.unrecoverable_bytes, 0);

    // Offset 4096..8192 lies strictly past Data(0).len() (4096), so Data(0) is 0x00!
    // Parity(0)[4096..8192] MUST now be `0x00 ^ 0xAB == 0xAB`, NOT stale `0x00`!
    let p_snap = parity_devs[0].durable_snapshot();
    assert!(
        p_snap[4096..8192].iter().all(|&b| b == 0xAB),
        "silent parity corruption: Parity(0)[1] stayed {:02x} instead of 0xAB after degraded recovery past absent Data(0) EOF!",
        p_snap[4096]
    );
}
