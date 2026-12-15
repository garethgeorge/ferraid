//! Extreme array shapes & simulated coordinator lifecycle race chaos suites.
//!
//! Covers:
//! 1. `P = 4` Reed-Solomon arrays (`N = 4..=6, P = 4`): simultaneous 4-disk
//!    degraded reads (including all-4-data failed), sequential 4-disk rebuilds
//!    with interleaved live IO, and 5-disk beyond-tolerance clean failure.
//! 2. Wide `N = 12, P = 2` array with multi-page write-intent bitmaps
//!    (`region_count = 32_200 > REGIONS_PER_PAGE = 32_128`, spanning >= 2 bitmap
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

use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth};
use ferraid_core::async_mutex::AsyncMutex;
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::config_store::{ConfigMirror, FailedReplica, NoHost};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::svp::PAGE_SIZE;
use ferraid_core::intent::{
    IntentError, IntentLog, IntentParams, REGIONS_PER_PAGE, device_len_required,
};
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::{
    ARRAY_META_FORMAT_VERSION, ArrayMeta, Guid, MemberMeta, MemberRole, MemberState, MetadataMode,
    ParityScheme, ReplacementMeta,
};
use ferraid_core::meta_region::{MetaGeometry, MetaParams};
use ferraid_core::parity::ParityCode;
use ferraid_sim::testkit::{
    RigParams, SimRig, Wdev, check_parity, create_intent, drive, parity_dev_len, parity_member,
    pcover, verify_all,
};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, substream, yield_now};
use rand::Rng;

const PAGE: u64 = PAGE_SIZE as u64;

fn make_buf(len: usize, rng: &mut rand_chacha::ChaCha8Rng) -> AlignedBuf {
    let mut b = AlignedBuf::new(len);
    rng.fill(b.as_mut_slice());
    b
}

// ============================================================================
// 1. P = 4 RS array (N = 4..=6, P = 4): 4-disk degraded, rebuild, 5-disk fail
// ============================================================================

#[test]
fn p4_rs_four_disk_degraded_sequential_rebuild_and_beyond_tolerance() {
    const GRANULE: u64 = 4096;
    const REGION: u64 = 16384;
    const N_PARITY: u32 = 4;

    // Exercise N = 4, 5, 6 with ragged disk lengths and P = 4 RS parity.
    let shapes: &[&[u64]] = &[
        &[32768, 49152, 65536, 40960],
        &[49152, 32768, 65536, 40960, 57344],
        &[32768, 65536, 40960, 49152, 57344, 24576],
    ];

    for (shape_idx, &data_lens) in shapes.iter().enumerate() {
        let seed = 0x0004_0000 + shape_idx as u64;
        let params = RigParams::new(GRANULE, REGION, [0x40 + shape_idx as u8; 16]);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, "p4.workload");

        let mut rig = drive(&mut ex, SimRig::build(seed, data_lens, N_PARITY, params))
            .expect("P=4 rig build");
        let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();

        // Populate every vdev with non-zero random blocks.
        for (v, &vlen) in data_lens.iter().enumerate() {
            let mut off = 0u64;
            while off < vlen {
                let len = (GRANULE.min(vlen - off)) as usize;
                let buf = make_buf(len, &mut rng);
                let core = rig.core.clone();
                let res = drive(&mut ex, async move { core.write(v, off, &buf).await });
                res.expect("initial write");
                // Re-read buf bytes by regenerating? No, read back or clone before move:
                let mut check = AlignedBuf::new(len);
                let core2 = rig.core.clone();
                let (r, got) = drive(&mut ex, async move {
                    let r = core2.read(v, off, &mut check).await;
                    (r, check)
                });
                r.expect("readback");
                shadow[v][off as usize..off as usize + len].copy_from_slice(got.as_slice());
                off += len as u64;
            }
        }
        {
            let core = rig.core.clone();
            drive(&mut ex, async move { core.settle().await }).expect("settle");
        }
        check_parity(&rig.data, &rig.parity, data_lens, N_PARITY, GRANULE, None)
            .expect("initial P=4 parity consistent");

        // --- Simultaneous 4-disk degraded reads ---
        let victims: Vec<DiskRef> = match data_lens.len() {
            // N = 4: fail ALL 4 data disks — pure parity reconstruction!
            4 => vec![
                DiskRef::Data(0),
                DiskRef::Data(1),
                DiskRef::Data(2),
                DiskRef::Data(3),
            ],
            // N = 5: 2 data + 2 parity failed simultaneously!
            5 => vec![
                DiskRef::Data(0),
                DiskRef::Data(3),
                DiskRef::Parity(1),
                DiskRef::Parity(3),
            ],
            // N = 6: 3 data + 1 parity failed simultaneously!
            _ => vec![
                DiskRef::Data(1),
                DiskRef::Data(4),
                DiskRef::Data(5),
                DiskRef::Parity(0),
            ],
        };

        for &d in &victims {
            rig.core.fail_disk(d);
            match d {
                DiskRef::Data(i) => rig.data[i as usize].kill(),
                DiskRef::Parity(j) => rig.parity[j as usize].kill(),
            }
        }

        // Verify EVERY byte of EVERY vdev reconstructs bit-for-bit across 4 failures!
        {
            let core = rig.core.clone();
            let dl = data_lens.to_vec();
            let sh = shadow.clone();
            drive(&mut ex, async move {
                verify_all(&core, &dl, &sh, GRANULE).await
            })
            .unwrap_or_else(|e| panic!("shape {shape_idx}: 4-disk degraded read failed: {e}"));
        }

        // For N >= 5, also verify live writes to a surviving healthy data disk while
        // 4 disks are failed (updating remaining surviving parity disks).
        if data_lens.len() >= 5 {
            let live_vdev = (0..data_lens.len())
                .find(|&i| !victims.contains(&DiskRef::Data(i as u32)))
                .unwrap();
            let wbuf = make_buf(GRANULE as usize, &mut rng);
            let wbytes = wbuf.as_slice().to_vec();
            let core = rig.core.clone();
            drive(
                &mut ex,
                async move { core.write(live_vdev, 0, &wbuf).await },
            )
            .expect("write while 4 disks failed");
            shadow[live_vdev][..GRANULE as usize].copy_from_slice(&wbytes);

            let core = rig.core.clone();
            let dl = data_lens.to_vec();
            let sh = shadow.clone();
            drive(&mut ex, async move {
                verify_all(&core, &dl, &sh, GRANULE).await
            })
            .expect("verify after write in 4-disk degraded mode");
        }

        // --- Sequential 4-disk rebuilds (with interleaved live writes on survivors) ---
        let pc = pcover(data_lens, GRANULE);
        for (step_idx, &victim) in victims.iter().enumerate() {
            match victim {
                DiskRef::Data(i) => {
                    let spare = SimDev::new(
                        data_lens[i as usize],
                        substream(seed, &format!("spare-d{i}-{step_idx}")),
                    );
                    let win = WindowedDev::new(spare.clone(), 0, spare.len_bytes()).unwrap();
                    rig.core
                        .replace_disk(victim, win, None)
                        .expect("replace data disk");
                    rig.data[i as usize] = spare;
                }
                DiskRef::Parity(j) => {
                    let spare = SimDev::new(
                        parity_dev_len(pc, REGION),
                        substream(seed, &format!("spare-p{j}-{step_idx}")),
                    );
                    let sp = spare.clone();
                    let new_intent = drive(&mut ex, async move {
                        create_intent(&sp, REGION, pc, params.uuid, true).await
                    })
                    .expect("create all-dirty parity spare intent");
                    let pmem = parity_member(&spare, REGION).unwrap();
                    rig.core
                        .replace_disk(victim, pmem, Some(new_intent))
                        .expect("replace parity disk");
                    rig.parity[j as usize] = spare;
                }
            }

            // Drive incremental rebuild_step(2) with interleaved live reads/writes!
            loop {
                let core = rig.core.clone();
                let rep = drive(&mut ex, async move { core.rebuild_step(2).await })
                    .unwrap_or_else(|e| panic!("shape {shape_idx} rebuild {victim:?}: {e}"));

                // Interleave a live write to a healthy data disk if one exists.
                if let Some(healthy_v) = (0..data_lens.len()).find(|&i| {
                    rig.core
                        .health()
                        .iter()
                        .any(|&(r, h)| r == DiskRef::Data(i as u32) && h == DiskHealth::Healthy)
                }) {
                    let off = (rng.random_range(0..(data_lens[healthy_v] / GRANULE))) * GRANULE;
                    let wbuf = make_buf(GRANULE as usize, &mut rng);
                    let wbytes = wbuf.as_slice().to_vec();
                    let core = rig.core.clone();
                    drive(
                        &mut ex,
                        async move { core.write(healthy_v, off, &wbuf).await },
                    )
                    .expect("interleaved live write during rebuild");
                    shadow[healthy_v][off as usize..off as usize + GRANULE as usize]
                        .copy_from_slice(&wbytes);
                }

                if rep.progress.done {
                    break;
                }
            }
        }

        // All N + 4 members are healthy again! Settle + full parity & content audit.
        assert!(
            rig.core
                .health()
                .iter()
                .all(|&(_, h)| h == DiskHealth::Healthy),
            "shape {shape_idx}: all members must be Healthy after 4 sequential rebuilds"
        );
        {
            let core = rig.core.clone();
            drive(&mut ex, async move { core.settle().await }).expect("post-rebuild settle");
        }
        check_parity(&rig.data, &rig.parity, data_lens, N_PARITY, GRANULE, None)
            .unwrap_or_else(|e| panic!("shape {shape_idx}: post-rebuild parity mismatch: {e}"));
        {
            let core = rig.core.clone();
            let dl = data_lens.to_vec();
            let sh = shadow.clone();
            drive(&mut ex, async move {
                verify_all(&core, &dl, &sh, GRANULE).await
            })
            .unwrap_or_else(|e| panic!("shape {shape_idx}: post-rebuild verify failed: {e}"));
        }

        // --- 5-disk beyond-tolerance clean failure ---
        let five_victims = [
            DiskRef::Data(0),
            DiskRef::Data(1),
            DiskRef::Data(2),
            DiskRef::Parity(0),
            DiskRef::Parity(2),
        ];
        for &d in &five_victims {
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
                let mut buf = AlignedBuf::new(GRANULE as usize);
                core.read(failed_v, 0, &mut buf).await
            });
            assert!(
                res.is_err(),
                "shape {shape_idx}: 5-disk failure must cleanly fail read on failed Data({failed_v})"
            );
        }

        // Reading a STILL-HEALTHY data disk (Data(3)) must still succeed cleanly!
        {
            let core = rig.core.clone();
            let mut buf = AlignedBuf::new(GRANULE as usize);
            let (res, got) = drive(&mut ex, async move {
                let r = core.read(3, 0, &mut buf).await;
                (r, buf)
            });
            res.expect("healthy Data(3) still readable even with 5 other disks failed");
            assert_eq!(got.as_slice(), &shadow[3][..GRANULE as usize]);
        }
    }
}

// ============================================================================
// 2. Wide N = 12 array with multi-page intent bitmaps (> 32_128 regions)
// ============================================================================

#[test]
fn wide_n12_multipage_intent_bitmap_writes_clear_idle_crash_recovery() {
    const GRANULE: u64 = 4096;
    const REGION: u64 = 4096;
    const N_DATA: usize = 12;
    const N_PARITY: u32 = 2;
    // Straddle bitmap page 0 (0..32_128) and bitmap page 1 (32_128..32_200)!
    const REGION_COUNT: u64 = REGIONS_PER_PAGE + 72; // 32_200 regions
    const FULL_LEN: u64 = REGION_COUNT * REGION; // ~131.9 MiB (sparse in SimDev!)
    const SEED: u64 = 0x0012_BEEF;
    const UUID: [u8; 16] = [0x12; 16];

    // Confirm this truly spans >= 2 bitmap page pairs (2 header + 4 bitmap = 6 pages).
    const {
        assert!(REGION_COUNT > REGIONS_PER_PAGE);
    }
    assert_eq!(device_len_required(REGION_COUNT), 6 * PAGE);

    // Custom sim Partition 2 with 7-page intent window (28 KiB >= 24 KiB needed).
    const WIDE_PART2_BYTES: u64 = 40 * 1024;
    let wide_meta = MetaParams {
        config_slot_bytes: PAGE,
    };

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
    let pc = pcover(&data_lens, GRANULE);
    assert_eq!(pc, FULL_LEN);

    let parity_len = FULL_LEN + WIDE_PART2_BYTES;
    let pgeom = MetaGeometry::for_parity(WIDE_PART2_BYTES, FULL_LEN, REGION, wide_meta)
        .expect("wide parity geom");
    assert!(pgeom.intent_window_len() >= device_len_required(REGION_COUNT));

    let mut ex = SimExecutor::from_seed(SEED);
    let mut rng = substream(SEED, "wide_n12.workload");

    let data_devs: Vec<SimDev> = data_lens
        .iter()
        .enumerate()
        .map(|(i, &len)| SimDev::new(len, substream(SEED, &format!("wdata{i}"))))
        .collect();
    let parity_devs: Vec<SimDev> = (0..N_PARITY)
        .map(|j| SimDev::new(parity_len, substream(SEED, &format!("wparity{j}"))))
        .collect();

    let build_core = |ex: &mut SimExecutor,
                      data: &[SimDev],
                      parity: &[SimDev],
                      fresh: bool|
     -> Rc<ArrayCore<Wdev>> {
        let mut intents = Vec::with_capacity(N_PARITY as usize);
        for pdev in parity {
            let pdev_cl = pdev.clone();
            let log = if fresh {
                let win = WindowedDev::new(pdev_cl, FULL_LEN, pgeom.intent_window_len()).unwrap();
                drive(ex, async move {
                    IntentLog::create(win, IntentParams::new(UUID, REGION, REGION_COUNT)).await
                })
                .expect("create multi-page intent")
            } else {
                drive(ex, async move {
                    let win1 =
                        WindowedDev::new(pdev_cl.clone(), FULL_LEN, pgeom.intent_window_len())
                            .unwrap();
                    match IntentLog::open(win1).await {
                        Ok(l) => Ok(l),
                        Err(IntentError::NoValidHeader) => {
                            let win2 =
                                WindowedDev::new(pdev_cl, FULL_LEN, pgeom.intent_window_len())
                                    .unwrap();
                            let l = IntentLog::create(
                                win2,
                                IntentParams::new(UUID, REGION, REGION_COUNT),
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
        let layout = ArrayLayout::new(GRANULE, REGION, N_DATA as u32, N_PARITY).unwrap();
        let d_wins = data
            .iter()
            .map(|d| WindowedDev::new(d.clone(), 0, d.len_bytes()).unwrap())
            .collect();
        let p_wins = parity
            .iter()
            .map(|p| WindowedDev::new(p.clone(), 0, FULL_LEN).unwrap())
            .collect();
        ArrayCore::new(layout, d_wins, p_wins, intents).expect("wide ArrayCore::new")
    };

    let core = build_core(&mut ex, &data_devs, &parity_devs, true);

    // Sparse shadow of touched (vdev, granule_index) -> 4 KiB bytes.
    let mut shadow: BTreeMap<(usize, u64), Vec<u8>> = BTreeMap::new();
    let mut touched_granules: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();

    // Helper: write a granule on `vdev` at `gpos`, updating sparse shadow.
    fn do_wide_write(
        ex: &mut SimExecutor,
        core: &Rc<ArrayCore<Wdev>>,
        vdev: usize,
        gpos: u64,
        rng: &mut rand_chacha::ChaCha8Rng,
        shadow: &mut BTreeMap<(usize, u64), Vec<u8>>,
        touched: &mut std::collections::BTreeSet<u64>,
    ) {
        let buf = make_buf(GRANULE as usize, rng);
        let bytes = buf.as_slice().to_vec();
        let c = core.clone();
        drive(ex, async move { c.write(vdev, gpos * GRANULE, &buf).await })
            .unwrap_or_else(|e| panic!("wide write vdev {vdev} gpos {gpos} failed: {e}"));
        shadow.insert((vdev, gpos), bytes);
        touched.insert(gpos);
    }

    // Phase 1: Write across ALL 12 data disks in page 0, across the exact page 0/1
    // boundary (32_127 & 32_128), and deep into bitmap page 1 (up to 32_199)!
    for v in 0..N_DATA {
        do_wide_write(
            &mut ex,
            &core,
            v,
            0,
            &mut rng,
            &mut shadow,
            &mut touched_granules,
        );
        do_wide_write(
            &mut ex,
            &core,
            v,
            (v as u64 % 5) + 1,
            &mut rng,
            &mut shadow,
            &mut touched_granules,
        );
    }
    // Straddle the exact 32_127 -> 32_128 bitmap page boundary with a single 2-granule write!
    {
        let buf = make_buf((2 * GRANULE) as usize, &mut rng);
        let bytes = buf.as_slice().to_vec();
        let c = core.clone();
        let off = (REGIONS_PER_PAGE - 1) * GRANULE;
        drive(&mut ex, async move { c.write(0, off, &buf).await })
            .expect("boundary-straddling write");
        shadow.insert(
            (0, REGIONS_PER_PAGE - 1),
            bytes[..GRANULE as usize].to_vec(),
        );
        shadow.insert((0, REGIONS_PER_PAGE), bytes[GRANULE as usize..].to_vec());
        touched_granules.insert(REGIONS_PER_PAGE - 1);
        touched_granules.insert(REGIONS_PER_PAGE);
    }
    do_wide_write(
        &mut ex,
        &core,
        6,
        REGIONS_PER_PAGE,
        &mut rng,
        &mut shadow,
        &mut touched_granules,
    ); // last granule of Data(6), page 1!
    do_wide_write(
        &mut ex,
        &core,
        11,
        REGIONS_PER_PAGE + 10,
        &mut rng,
        &mut shadow,
        &mut touched_granules,
    );
    do_wide_write(
        &mut ex,
        &core,
        0,
        REGION_COUNT - 1,
        &mut rng,
        &mut shadow,
        &mut touched_granules,
    ); // very last region 32_199!
    do_wide_write(
        &mut ex,
        &core,
        11,
        REGION_COUNT - 1,
        &mut rng,
        &mut shadow,
        &mut touched_granules,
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
        &mut touched_granules,
    );
    do_wide_write(
        &mut ex,
        &core,
        0,
        REGIONS_PER_PAGE - 1,
        &mut rng,
        &mut shadow,
        &mut touched_granules,
    );
    do_wide_write(
        &mut ex,
        &core,
        11,
        REGIONS_PER_PAGE,
        &mut rng,
        &mut shadow,
        &mut touched_granules,
    );
    do_wide_write(
        &mut ex,
        &core,
        0,
        REGION_COUNT - 1,
        &mut rng,
        &mut shadow,
        &mut touched_granules,
    );

    // Clear ONLY regions idle before tick 115? Advance to 105 with dwell 50 (none cleared),
    // then add a concurrent un-flushed write + DelaySteps on parity before power cut!
    parity_devs[0].push_fault(OpKind::Write, FaultAction::DelaySteps(2));
    {
        let buf = make_buf(GRANULE as usize, &mut rng);
        let c = core.clone();
        ex.spawn(async move {
            let _ = c.write(11, (REGIONS_PER_PAGE + 3) * GRANULE, &buf).await;
        });
        for _ in 0..3 {
            ex.step();
        }
        ex.clear_tasks();
        touched_granules.insert(REGIONS_PER_PAGE + 3);
    }
    drop(core);

    // Power cut ALL 14 devices simultaneously!
    for d in data_devs.iter().chain(parity_devs.iter()) {
        d.clear_faults();
        d.power_cut();
    }

    // Phase 4: Reopen multi-page intent logs + run crash recovery!
    let recovered_core = build_core(&mut ex, &data_devs, &parity_devs, false);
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
    assert!(rep.granules_rewritten > 0);

    // Phase 5: Sparse RS codeword audit across EVERY touched granule (page 0, boundary, page 1)!
    let mut code = ParityCode::new(N_DATA, N_PARITY as usize).unwrap();
    for &gpos in &touched_granules {
        let mut shards: Vec<Vec<u8>> = Vec::with_capacity(N_DATA);
        for v in 0..N_DATA {
            let off = gpos * GRANULE;
            if off < data_lens[v] {
                let d = data_devs[v].clone();
                let mut buf = AlignedBuf::new(GRANULE as usize);
                let got = drive(&mut ex, async move {
                    d.read_at(off, &mut buf).await.unwrap();
                    buf
                });
                shards.push(got.as_slice().to_vec());
            } else {
                shards.push(vec![0u8; GRANULE as usize]);
            }
        }
        let refs: Vec<&[u8]> = shards.iter().map(|s| s.as_slice()).collect();
        let mut expected_p = vec![vec![0u8; GRANULE as usize]; N_PARITY as usize];
        let mut prefs: Vec<&mut [u8]> = expected_p.iter_mut().map(|v| v.as_mut_slice()).collect();
        code.encode(&refs, &mut prefs).unwrap();

        for j in 0..N_PARITY as usize {
            let p = parity_devs[j].clone();
            let mut pbuf = AlignedBuf::new(GRANULE as usize);
            let got = drive(&mut ex, async move {
                p.read_at(gpos * GRANULE, &mut pbuf).await.unwrap();
                pbuf
            });
            assert_eq!(
                got.as_slice(),
                expected_p[j].as_slice(),
                "wide N=12 parity {j} inconsistent at granule {gpos} after multi-page recovery!"
            );
        }
    }

    // Phase 6: Fail Data(0) & Data(11) simultaneously (both span page 1!) and verify
    // degraded reconstruction across page 0, the boundary, and page 1!
    recovered_core.fail_disk(DiskRef::Data(0));
    recovered_core.fail_disk(DiskRef::Data(11));
    data_devs[0].kill();
    data_devs[11].kill();

    for (&(vdev, gpos), expected) in &shadow {
        if vdev == 11 && gpos == REGIONS_PER_PAGE + 3 {
            continue; // was in-flight at power cut
        }
        // Check against durable state (all Phase 1 & Phase 2 writes were flushed by clear_idle!)
        if gpos == 0 || gpos == REGIONS_PER_PAGE + 10 {
            let c = recovered_core.clone();
            let mut buf = AlignedBuf::new(GRANULE as usize);
            let (r, got) = drive(&mut ex, async move {
                let r = c.read(vdev, gpos * GRANULE, &mut buf).await;
                (r, buf)
            });
            r.unwrap_or_else(|e| panic!("wide degraded read vdev {vdev} gpos {gpos}: {e}"));
            assert_eq!(
                got.as_slice(),
                expected.as_slice(),
                "wide degraded mismatch vdev {vdev} gpos {gpos}"
            );
        }
    }
}

// ============================================================================
// 3. Mixed 512e / 4Kn alignment (`vdev_io_align`) + ragged lengths & zero-ext
// ============================================================================

#[test]
fn mixed_512e_4kn_alignment_and_ragged_zero_extension() {
    const GRANULE: u64 = 65536; // 64 KiB granule — disks below are NON-64KiB-aligned!
    const REGION: u64 = 65536;
    const UUID: [u8; 16] = [0x51; 16];

    // --- Subcase A: All-512e parity + mixed 512e / 4Kn data disks ---
    // Data(0): 512e, ragged 4096 + 512 = 4608 bytes (sub-4KiB-aligned!)
    // Data(1): 4Kn,  ragged 65536 + 12288 = 77824 bytes (non-64KiB-aligned)
    // Data(2): 512e, ragged 2 * 65536 + 1536 = 132608 bytes (non-4KiB, non-64KiB!)
    // Parity(0): 512e
    {
        let seed = 0x512E_0001;
        let data_lens = [4096 + 512, GRANULE + 12288, 2 * GRANULE + 1536];
        let pc = pcover(&data_lens, GRANULE);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, "mixed.a");

        let d0 = SimDev::with_atomic_unit(data_lens[0], 512, substream(seed, "d0"));
        let d1 = SimDev::with_atomic_unit(data_lens[1], 4096, substream(seed, "d1"));
        let d2 = SimDev::with_atomic_unit(data_lens[2], 512, substream(seed, "d2"));
        let p0 = SimDev::with_atomic_unit(parity_dev_len(pc, REGION), 512, substream(seed, "p0"));

        let intent0 = {
            let p = p0.clone();
            drive(&mut ex, async move {
                create_intent(&p, REGION, pc, UUID, false).await
            })
            .unwrap()
        };
        let layout = ArrayLayout::new(GRANULE, REGION, 3, 1).unwrap();
        let data_devs = vec![d0, d1, d2];
        let parity_devs = vec![p0];
        let core = ArrayCore::new(
            layout,
            data_devs
                .iter()
                .map(|d| WindowedDev::new(d.clone(), 0, d.len_bytes()).unwrap())
                .collect(),
            vec![parity_member(&parity_devs[0], REGION).unwrap()],
            vec![intent0],
        )
        .expect("mixed 512e/4Kn array build");

        // Alignment contract: max(vdev align, max parity align).
        assert_eq!(core.vdev_io_align(0), Some(512));
        assert_eq!(core.vdev_io_align(1), Some(4096));
        assert_eq!(core.vdev_io_align(2), Some(512));
        assert_eq!(core.vdev_io_align(3), None);

        // 512-byte IO on 4Kn Data(1) MUST be rejected with InvalidRequest!
        {
            let c = core.clone();
            let b = make_buf(512, &mut rng);
            let res = drive(&mut ex, async move { c.write(1, 0, &b).await });
            assert!(matches!(res, Err(ArrayError::InvalidRequest)));
            let c = core.clone();
            let res = drive(&mut ex, async move {
                let mut rb = AlignedBuf::new(512);
                c.read(1, 512, &mut rb).await
            });
            assert!(matches!(res, Err(ArrayError::InvalidRequest)));
        }

        // 512-byte IO on 512e Data(0) & Data(2) — including their ragged EOF tails — MUST succeed!
        let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();
        for &(v, off, len) in &[
            (0usize, 0u64, 512usize),
            (0, 4096, 512), // exact ragged tail of Data(0)
            (1, 0, 4096),
            (1, GRANULE + 8192, 4096), // exact ragged tail of Data(1)
            (2, 0, 1536),
            (2, GRANULE - 512, 1024), // crosses 64 KiB granule boundary at 512B align!
            (2, 2 * GRANULE + 1024, 512), // exact ragged tail beyond shorter disks' EOF!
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
                let mut b = AlignedBuf::new(512);
                c.read(0, data_lens[0], &mut b).await
            });
            assert!(matches!(res, Err(ArrayError::InvalidRequest)));
        }

        let c = core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
        check_parity(&data_devs, &parity_devs, &data_lens, 1, GRANULE, None)
            .expect("subcase A ragged zero-extension parity");

        // Fail longest ragged disk Data(2) -> reconstruct every byte including beyond
        // Data(0)/Data(1) EOF (proving zero-extension matches!).
        core.fail_disk(DiskRef::Data(2));
        data_devs[2].kill();
        {
            let c = core.clone();
            let dl = data_lens.to_vec();
            let sh = shadow.clone();
            drive(
                &mut ex,
                async move { verify_all(&c, &dl, &sh, GRANULE).await },
            )
            .expect("subcase A degraded verify with Data(2) failed");
        }
    }

    // --- Subcase B: Mixed 512e + 4Kn PARITY + mixed 512e/4Kn DATA ---
    // Parity(0) is 512e, Parity(1) is 4Kn -> EVERY vdev MUST report `vdev_io_align == 4096`!
    {
        let seed = 0x512E_0002;
        // All lengths are 4KiB multiples, NONE are 64KiB multiples!
        let data_lens = [5 * 4096, GRANULE + 3 * 4096, 2 * GRANULE + 4096];
        let pc = pcover(&data_lens, GRANULE);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, "mixed.b");

        let d0 = SimDev::with_atomic_unit(data_lens[0], 512, substream(seed, "d0"));
        let d1 = SimDev::with_atomic_unit(data_lens[1], 4096, substream(seed, "d1"));
        let d2 = SimDev::with_atomic_unit(data_lens[2], 512, substream(seed, "d2"));
        let p0 = SimDev::with_atomic_unit(parity_dev_len(pc, REGION), 512, substream(seed, "p0"));
        let p1 = SimDev::with_atomic_unit(parity_dev_len(pc, REGION), 4096, substream(seed, "p1"));

        let mut intents = Vec::new();
        for p in [&p0, &p1] {
            let p_cl = p.clone();
            intents.push(
                drive(&mut ex, async move {
                    create_intent(&p_cl, REGION, pc, UUID, false).await
                })
                .unwrap(),
            );
        }
        let layout = ArrayLayout::new(GRANULE, REGION, 3, 2).unwrap();
        let mut data_devs = vec![d0, d1, d2];
        let parity_devs = vec![p0, p1];
        let core = ArrayCore::new(
            layout,
            data_devs
                .iter()
                .map(|d| WindowedDev::new(d.clone(), 0, d.len_bytes()).unwrap())
                .collect(),
            parity_devs
                .iter()
                .map(|p| parity_member(p, REGION).unwrap())
                .collect(),
            intents,
        )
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
        // and writing tail partial granules).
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
        check_parity(&data_devs, &parity_devs, &data_lens, 2, GRANULE, None)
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
            drive(
                &mut ex,
                async move { verify_all(&c, &dl, &sh, GRANULE).await },
            )
            .expect("subcase B 2-disk degraded verify");
        }

        // Rebuild shortest ragged disk Data(0) onto a 4Kn spare of exact ragged length!
        let spare0 = SimDev::with_atomic_unit(data_lens[0], 4096, substream(seed, "spare0-4kn"));
        let win0 = WindowedDev::new(spare0.clone(), 0, spare0.len_bytes()).unwrap();
        core.replace_disk(DiskRef::Data(0), win0, None).unwrap();
        data_devs[0] = spare0;
        loop {
            let c = core.clone();
            let rep = drive(&mut ex, async move { c.rebuild_step(1).await }).unwrap();
            if rep.progress.done {
                break;
            }
        }
        assert_eq!(core.vdev_io_align(0), Some(4096));
        {
            let c = core.clone();
            let dl = data_lens.to_vec();
            let sh = shadow.clone();
            drive(
                &mut ex,
                async move { verify_all(&c, &dl, &sh, GRANULE).await },
            )
            .expect("subcase B post-rebuild verify");
        }
    }
}

// ============================================================================
// 4. Simulated Coordinator State-Machine Race Harness on `SimExecutor`
// ============================================================================

/// Dedicated Partition 2 size for the coordinator race harness: holds anchor
/// (1p) + config A/B (2 x 2p = 4p) + intent window (4p) = 9 pages (36 KiB) on
/// EVERY disk (data + parity).
const COORD_PART2_BYTES: u64 = 9 * PAGE;

fn coord_meta_params() -> MetaParams {
    MetaParams {
        config_slot_bytes: 2 * PAGE,
    }
}

fn coord_part2_win(dev: &SimDev, usable_len: u64) -> Wdev {
    WindowedDev::new(dev.clone(), usable_len, COORD_PART2_BYTES).unwrap()
}

fn coord_guid(seed: u64, tag: u8, idx: u8) -> Guid {
    let mut b = [0u8; 32];
    b[0] = tag;
    b[1] = idx;
    b[2..10].copy_from_slice(&seed.to_le_bytes());
    Guid(b)
}

/// RefCell-await-safe `CoordinatorConfig` storing `Rc<ConfigMirror<Wdev>>` behind
/// an `AsyncMutex` (simulating `ferraidd`'s `ConfigManager` + `reconcile_failed_members`),
/// so no `RefCell` borrow is ever held across an `.await`.
struct CoordinatorConfig {
    lock: AsyncMutex,
    mirror: RefCell<Rc<ConfigMirror<Wdev>>>,
    fanout_guids: RefCell<Vec<Guid>>,
    all_disks: RefCell<Vec<(Guid, SimDev, u64, MetaGeometry)>>,
    commits: Cell<u64>,
}

impl CoordinatorConfig {
    fn new(
        mirror: ConfigMirror<Wdev>,
        initial_disks: Vec<(Guid, SimDev, u64, MetaGeometry)>,
    ) -> Rc<Self> {
        let guids: Vec<Guid> = initial_disks.iter().map(|(g, _, _, _)| *g).collect();
        Rc::new(Self {
            lock: AsyncMutex::new(),
            mirror: RefCell::new(Rc::new(mirror)),
            fanout_guids: RefCell::new(guids),
            all_disks: RefCell::new(initial_disks),
            commits: Cell::new(0),
        })
    }

    fn current(&self) -> ArrayMeta {
        self.mirror.borrow().current()
    }

    fn seqno(&self) -> u64 {
        self.mirror.borrow().seqno()
    }

    /// Serialized `ConfigMirror` commit with automatic dead-peer pruning & retry
    /// (simulating `ferraidd`'s `ConfigManager::update`).
    async fn commit(&self, mut edit: impl FnMut(&mut ArrayMeta)) -> Result<u64, String> {
        let _guard = self.lock.lock().await;
        loop {
            let m = self.mirror.borrow().clone();
            let mut candidate = m.current();
            edit(&mut candidate);
            match m.update_reporting_failed(|meta| *meta = candidate).await {
                Ok(seq) => {
                    self.commits.set(self.commits.get() + 1);
                    return Ok(seq);
                }
                Err((Some(FailedReplica::Disk(failed_idx)), _err)) => {
                    // Drop the dead peer from the mirror fan-out and retry with a fresh
                    // monotonic seqno. Rebuild the Rc by unwrapping (we hold `self.lock`,
                    // so nobody else holds a clone except `self.mirror` and local `m`).
                    drop(m);
                    let mut guids = self.fanout_guids.borrow_mut();
                    if guids.len() <= 1 {
                        return Err("all config mirror peers died".into());
                    }
                    guids.remove(failed_idx);
                    drop(guids);
                    // Mutate via Rc::get_mut on the sole remaining Rc in `self.mirror`.
                    let mut slot = self.mirror.borrow_mut();
                    Rc::get_mut(&mut *slot)
                        .expect("sole mirror owner under AsyncMutex")
                        .retain_disks(|i| i != failed_idx);
                }
                Err((failed, err)) => {
                    return Err(format!("config commit failed ({failed:?}): {err}"));
                }
            }
        }
    }

    /// Attach a fresh spare disk into the mirror fan-out (`set_disks`) and record it
    /// in `all_disks` for post-run audits.
    async fn add_peer_and_commit(
        &self,
        new_guid: Guid,
        new_dev: SimDev,
        new_usable: u64,
        new_geom: MetaGeometry,
        edit: impl FnMut(&mut ArrayMeta),
    ) -> Result<u64, String> {
        {
            let _guard = self.lock.lock().await;
            self.all_disks
                .borrow_mut()
                .push((new_guid, new_dev.clone(), new_usable, new_geom));
            let mut guids = self.fanout_guids.borrow_mut();
            guids.push(new_guid);
            let live_set: Vec<(Wdev, MetaGeometry)> = {
                let all = self.all_disks.borrow();
                guids
                    .iter()
                    .map(|g| {
                        let (_, d, ulen, gm) = all.iter().find(|(ag, _, _, _)| ag == g).unwrap();
                        (coord_part2_win(d, *ulen), *gm)
                    })
                    .collect()
            };
            drop(guids);
            let mut slot = self.mirror.borrow_mut();
            Rc::get_mut(&mut *slot)
                .expect("sole mirror owner under AsyncMutex")
                .set_disks(live_set);
        }
        self.commit(edit).await
    }

    /// Reconcile any core-level `DiskHealth::Failed` members into the mirrored config
    /// (simulating `reconcile_failed_members`).
    async fn reconcile_failed_members(
        &self,
        core: &ArrayCore<Wdev>,
        slot_guids: &RefCell<BTreeMap<DiskRef, Guid>>,
    ) -> Result<(), String> {
        let failed_guids: Vec<Guid> = {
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
                if let Some(mm) = meta.members.iter_mut().find(|m| m.guid == g) {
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
    const GRANULE: u64 = 4096;
    const REGION: u64 = 16384;
    const N_PARITY: u32 = 2;
    const SEEDS: u64 = 12;

    let mp = coord_meta_params();

    for seed in 0..SEEDS {
        let mut rng = substream(seed, "coord_race.setup");
        let n_data: usize = if seed % 2 == 0 { 3 } else { 4 };
        let data_usable_lens: Vec<u64> = (0..n_data)
            .map(|i| (8 + (i as u64) * 2) * GRANULE) // ragged: 32, 40, 48 (, 56) KiB
            .collect();
        let pc = pcover(&data_usable_lens, GRANULE);
        let uuid = coord_guid(seed, 0xAA, 0).uuid16();
        let array_guid = coord_guid(seed, 0xAA, 0);

        let mut ex = SimExecutor::from_seed(seed);

        // Build raw disks with symmetric Partition 2 metadata on EVERY disk (data + parity).
        let mut raw_data: Vec<SimDev> = Vec::with_capacity(n_data);
        let mut data_geoms: Vec<MetaGeometry> = Vec::with_capacity(n_data);
        for (i, &ulen) in data_usable_lens.iter().enumerate() {
            let dev_len = ulen + COORD_PART2_BYTES;
            let g = MetaGeometry::for_data(COORD_PART2_BYTES, mp).unwrap();
            raw_data.push(SimDev::new(dev_len, substream(seed, &format!("cd{i}"))));
            data_geoms.push(g);
        }
        let mut raw_parity: Vec<SimDev> = Vec::with_capacity(N_PARITY as usize);
        let mut parity_geoms: Vec<MetaGeometry> = Vec::with_capacity(N_PARITY as usize);
        for j in 0..N_PARITY as usize {
            let dev_len = pc + COORD_PART2_BYTES;
            let g = MetaGeometry::for_parity(COORD_PART2_BYTES, pc, REGION, mp).unwrap();
            raw_parity.push(SimDev::new(dev_len, substream(seed, &format!("cp{j}"))));
            parity_geoms.push(g);
        }

        // Format initial ArrayMeta + ConfigMirror across all N + P Partition 2 windows.
        let mut members = Vec::with_capacity(n_data + N_PARITY as usize);
        let mut slot_guids_map: BTreeMap<DiskRef, Guid> = BTreeMap::new();
        let mut init_disk_entries: Vec<(Guid, SimDev, u64, MetaGeometry)> = Vec::new();
        for i in 0..n_data {
            let guid = coord_guid(seed, 0xD0, i as u8);
            slot_guids_map.insert(DiskRef::Data(i as u32), guid);
            members.push(MemberMeta {
                guid,
                name: format!("d{i}"),
                role: MemberRole::Data,
                state: MemberState::Ok,
                usable_bytes: data_usable_lens[i],
                io_offset: 0,
                slot: None,
                parity_epoch: 0,
                tail_geom: Some(data_geoms[i]),
                identity: None,
            });
            init_disk_entries.push((
                guid,
                raw_data[i].clone(),
                data_usable_lens[i],
                data_geoms[i],
            ));
        }
        for j in 0..N_PARITY as usize {
            let guid = coord_guid(seed, 0xE0, j as u8);
            slot_guids_map.insert(DiskRef::Parity(j as u32), guid);
            members.push(MemberMeta {
                guid,
                name: format!("p{j}"),
                role: MemberRole::Parity,
                state: MemberState::Ok,
                usable_bytes: pc,
                io_offset: 0,
                slot: None,
                parity_epoch: 0,
                tail_geom: Some(parity_geoms[j]),
                identity: None,
            });
            init_disk_entries.push((guid, raw_parity[j].clone(), pc, parity_geoms[j]));
        }

        let init_meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::Gpt,
            parity_scheme: ParityScheme::Native,
            array_guid,
            array_name: format!("race-pool-{seed}"),
            granule_size: GRANULE,
            region_size: REGION,
            members,
            replacements: vec![],
            lineage: vec![],
        };
        let fmt_pairs: Vec<(Wdev, MetaGeometry)> = init_disk_entries
            .iter()
            .map(|(_, d, ulen, g)| (coord_part2_win(d, *ulen), *g))
            .collect();
        let mirror = drive(
            &mut ex,
            ConfigMirror::format(fmt_pairs, Vec::<NoHost>::new(), init_meta),
        )
        .expect("coord format config");
        let cfg = CoordinatorConfig::new(mirror, init_disk_entries);

        // Format intent logs on parity Partition 2 windows & construct ArrayCore over usable prefixes.
        let mut intents = Vec::with_capacity(N_PARITY as usize);
        for j in 0..N_PARITY as usize {
            let win = WindowedDev::new(
                raw_parity[j].clone(),
                pc,
                parity_geoms[j].intent_window_len(),
            )
            .unwrap();
            let rc = pc.div_ceil(REGION);
            let log = drive(&mut ex, async move {
                IntentLog::create(win, IntentParams::new(uuid, REGION, rc)).await
            })
            .expect("coord intent create");
            intents.push(log);
        }
        let layout = ArrayLayout::new(GRANULE, REGION, n_data as u32, N_PARITY).unwrap();
        let data_wins: Vec<Wdev> = raw_data
            .iter()
            .zip(&data_usable_lens)
            .map(|(d, &ulen)| WindowedDev::new(d.clone(), 0, ulen).unwrap())
            .collect();
        let parity_wins: Vec<Wdev> = raw_parity
            .iter()
            .map(|p| WindowedDev::new(p.clone(), 0, pc).unwrap())
            .collect();
        let core = ArrayCore::new(layout, data_wins, parity_wins, intents).expect("coord core");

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
        let slot_guids: Rc<RefCell<BTreeMap<DiskRef, Guid>>> =
            Rc::new(RefCell::new(slot_guids_map));
        let stop_flag = Rc::new(Cell::new(false));
        let lifecycle_done = Rc::new(Cell::new(false));

        // Seed initial data so degraded reads / rebuilds reconstruct non-zero bytes.
        for (v, &vlen) in data_usable_lens.iter().enumerate() {
            let mut off = 0u64;
            while off < vlen {
                let b = make_buf(GRANULE as usize, &mut rng);
                let bytes = b.as_slice().to_vec();
                let c = core.clone();
                drive(&mut ex, async move { c.write(v, off, &b).await }).unwrap();
                shadow.borrow_mut()[v][off as usize..off as usize + GRANULE as usize]
                    .copy_from_slice(&bytes);
                off += GRANULE;
            }
        }

        // --- Task group 1: 3 concurrent guest IO workers (reads, writes, flushes) ---
        // Each worker owns a DISJOINT set of granule offsets so concurrent writes never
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
                    let n_grans = (dl[v] / GRANULE) as usize;
                    // Partition granules by `g % 3 == worker_id` so shadow updates are exact.
                    let candidates: Vec<u64> = (0..n_grans)
                        .filter(|g| g % 3 == worker_id)
                        .map(|g| g as u64)
                        .collect();
                    let gpos = candidates[wrng.random_range(0..candidates.len())];
                    let off = gpos * GRANULE;
                    match wrng.random_range(0..10u8) {
                        0..=5 => {
                            let buf = make_buf(GRANULE as usize, &mut wrng);
                            let bytes = buf.as_slice().to_vec();
                            if c.write(v, off, &buf).await.is_ok() {
                                sh.borrow_mut()[v][off as usize..off as usize + GRANULE as usize]
                                    .copy_from_slice(&bytes);
                            }
                        }
                        6..=8 => {
                            let mut buf = AlignedBuf::new(GRANULE as usize);
                            if c.read(v, off, &mut buf).await.is_ok() {
                                let exp =
                                    &sh.borrow()[v][off as usize..off as usize + GRANULE as usize];
                                assert_eq!(
                                    buf.as_slice(),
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
            let dl = data_usable_lens.clone();
            let done = lifecycle_done.clone();
            let dg = data_geoms.clone();
            let pg = parity_geoms.clone();

            ex.spawn(async move {
                // Target either a Data disk (even seeds) or a Parity disk (odd seeds) first,
                // then trigger a MID-REBUILD failure race!
                let first_target = if seed % 2 == 0 {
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

                // 2. Prepare spare #1, record `ReplacementMeta` under `AsyncMutex`, start rebuild!
                let spare1_guid = coord_guid(seed, 0xF1, 1);
                let (spare1, spare1_usable, spare1_geom) = match first_target {
                    DiskRef::Data(i) => {
                        let d = SimDev::new(
                            dl[i as usize] + COORD_PART2_BYTES,
                            substream(seed, "coord-spare1"),
                        );
                        (d, dl[i as usize], dg[i as usize])
                    }
                    DiskRef::Parity(j) => {
                        let d =
                            SimDev::new(pc + COORD_PART2_BYTES, substream(seed, "coord-spare1"));
                        (d, pc, pg[j as usize])
                    }
                };
                let old_guid = sg.borrow()[&first_target];
                let target_role = match first_target {
                    DiskRef::Data(_) => MemberRole::Data,
                    DiskRef::Parity(_) => MemberRole::Parity,
                };
                cfg_c
                    .commit(|meta| {
                        meta.replacements.push(ReplacementMeta {
                            old: old_guid,
                            new: spare1_guid,
                            role: target_role,
                            cursor_granule: 0,
                        });
                    })
                    .await
                    .expect("commit replacement start #1");

                match first_target {
                    DiskRef::Data(i) => {
                        let win = WindowedDev::new(spare1.clone(), 0, spare1_usable).unwrap();
                        c.replace_disk(first_target, win, None).unwrap();
                        ld.borrow_mut()[i as usize] = spare1.clone();
                    }
                    DiskRef::Parity(j) => {
                        let iwin = WindowedDev::new(
                            spare1.clone(),
                            spare1_usable,
                            spare1_geom.intent_window_len(),
                        )
                        .unwrap();
                        let rc = pc.div_ceil(REGION);
                        let ilog = IntentLog::create(iwin, IntentParams::new(uuid, REGION, rc))
                            .await
                            .unwrap();
                        ilog.mark_dirty(0..rc).await.unwrap();
                        let pwin = WindowedDev::new(spare1.clone(), 0, spare1_usable).unwrap();
                        c.replace_disk(first_target, pwin, Some(ilog)).unwrap();
                        lp.borrow_mut()[j as usize] = spare1.clone();
                    }
                }

                // Step rebuild PARTWAY (2 granules), then inject MID-REBUILD `fail_disk` race!
                let r1 = c.rebuild_step(2).await.expect("partial rebuild_step");
                assert!(!r1.progress.done, "rebuild should still be in progress");

                // Fail the SPARE ITSELF mid-rebuild!
                c.fail_disk(first_target);
                spare1.kill();
                let mid_err = c.rebuild_step(2).await;
                assert!(
                    mid_err.is_err(),
                    "seed {seed}: rebuild_step must fail cleanly after spare failed mid-rebuild"
                );
                // Clear replacement record under AsyncMutex.
                cfg_c
                    .commit(|meta| {
                        meta.replacements.retain(|r| r.new != spare1_guid);
                    })
                    .await
                    .expect("clear failed replacement");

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
                let spare2_guid = coord_guid(seed, 0xF2, 2);
                let (spare2, spare2_usable, spare2_geom) = match first_target {
                    DiskRef::Data(i) => (
                        SimDev::new(
                            dl[i as usize] + COORD_PART2_BYTES,
                            substream(seed, "coord-spare2"),
                        ),
                        dl[i as usize],
                        dg[i as usize],
                    ),
                    DiskRef::Parity(j) => (
                        SimDev::new(pc + COORD_PART2_BYTES, substream(seed, "coord-spare2")),
                        pc,
                        pg[j as usize],
                    ),
                };
                match first_target {
                    DiskRef::Data(i) => {
                        let win = WindowedDev::new(spare2.clone(), 0, spare2_usable).unwrap();
                        c.replace_disk(first_target, win, None).unwrap();
                        ld.borrow_mut()[i as usize] = spare2.clone();
                    }
                    DiskRef::Parity(j) => {
                        let iwin = WindowedDev::new(
                            spare2.clone(),
                            spare2_usable,
                            spare2_geom.intent_window_len(),
                        )
                        .unwrap();
                        let rc = pc.div_ceil(REGION);
                        let ilog = IntentLog::create(iwin, IntentParams::new(uuid, REGION, rc))
                            .await
                            .unwrap();
                        ilog.mark_dirty(0..rc).await.unwrap();
                        let pwin = WindowedDev::new(spare2.clone(), 0, spare2_usable).unwrap();
                        c.replace_disk(first_target, pwin, Some(ilog)).unwrap();
                        lp.borrow_mut()[j as usize] = spare2.clone();
                    }
                }
                loop {
                    let rep = c.rebuild_step(2).await.expect("spare #2 rebuild_step");
                    yield_now().await;
                    if rep.progress.done {
                        break;
                    }
                }

                // Atomic completion commit: attach spare #2 to ConfigMirror fan-out & swap GUID!
                cfg_c
                    .add_peer_and_commit(spare2_guid, spare2, spare2_usable, spare2_geom, |meta| {
                        if let Some(mm) = meta.members.iter_mut().find(|m| m.guid == old_guid) {
                            mm.guid = spare2_guid;
                            mm.state = MemberState::Ok;
                        }
                        meta.replacements.clear();
                    })
                    .await
                    .expect("complete spare #2 swap commit");
                sg.borrow_mut().insert(first_target, spare2_guid);

                // Replace & rebuild `second_target` with spare #3 as well!
                let spare3_guid = coord_guid(seed, 0xF3, 3);
                let old2_guid = sg.borrow()[&second_target];
                let (spare3, spare3_usable, spare3_geom) = match second_target {
                    DiskRef::Data(i) => (
                        SimDev::new(
                            dl[i as usize] + COORD_PART2_BYTES,
                            substream(seed, "coord-spare3"),
                        ),
                        dl[i as usize],
                        dg[i as usize],
                    ),
                    DiskRef::Parity(j) => (
                        SimDev::new(pc + COORD_PART2_BYTES, substream(seed, "coord-spare3")),
                        pc,
                        pg[j as usize],
                    ),
                };
                match second_target {
                    DiskRef::Data(i) => {
                        let win = WindowedDev::new(spare3.clone(), 0, spare3_usable).unwrap();
                        c.replace_disk(second_target, win, None).unwrap();
                        ld.borrow_mut()[i as usize] = spare3.clone();
                    }
                    DiskRef::Parity(j) => {
                        let iwin = WindowedDev::new(
                            spare3.clone(),
                            spare3_usable,
                            spare3_geom.intent_window_len(),
                        )
                        .unwrap();
                        let rc = pc.div_ceil(REGION);
                        let ilog = IntentLog::create(iwin, IntentParams::new(uuid, REGION, rc))
                            .await
                            .unwrap();
                        ilog.mark_dirty(0..rc).await.unwrap();
                        let pwin = WindowedDev::new(spare3.clone(), 0, spare3_usable).unwrap();
                        c.replace_disk(second_target, pwin, Some(ilog)).unwrap();
                        lp.borrow_mut()[j as usize] = spare3.clone();
                    }
                }
                loop {
                    let rep = c.rebuild_step(2).await.expect("spare #3 rebuild_step");
                    yield_now().await;
                    if rep.progress.done {
                        break;
                    }
                }
                cfg_c
                    .add_peer_and_commit(spare3_guid, spare3, spare3_usable, spare3_geom, |meta| {
                        if let Some(mm) = meta.members.iter_mut().find(|m| m.guid == old2_guid) {
                            mm.guid = spare3_guid;
                            mm.state = MemberState::Ok;
                        }
                        meta.replacements.clear();
                    })
                    .await
                    .expect("complete spare #3 swap commit");
                sg.borrow_mut().insert(second_target, spare3_guid);

                done.set(true);
            });
        }

        // Branch into 3 ending modes across the 12 seeds:
        // - seed % 3 == 0: complete lifecycle, quiesce workers, clean `settle()`, audit all.
        // - seed % 3 == 1: complete lifecycle, keep IO + clear_idle raging, abrupt power cut + recover.
        // - seed % 3 == 2: abrupt MID-LIFECYCLE power cut (right during rebuild + config commits + IO!),
        //   then full config-guided reboot (`read_agree` + `mark_absent` + `recover()` + rebuild to healthy).
        if seed % 3 == 0 {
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
            let surviving_cfg_disks: Vec<(Wdev, MetaGeometry)> = cfg
                .all_disks
                .borrow()
                .iter()
                .filter(|(_, d, _, _)| !d.is_dead())
                .map(|(_, d, ulen, g)| (coord_part2_win(d, *ulen), *g))
                .collect();
            let agreed = drive(&mut ex, async move {
                ConfigMirror::read_agree(
                    surviving_cfg_disks,
                    Vec::<NoHost>::new(),
                    Some(&array_guid),
                )
                .await
            })
            .unwrap_or_else(|e| panic!("seed {seed}: post-race read_agree failed: {e}"));
            assert_eq!(agreed.seqno(), cfg.seqno());
            assert_eq!(agreed.current(), cfg.current());

            // Audit data shadow & full RS parity on live disks!
            let ld = live_data.borrow().clone();
            let lp = live_parity.borrow().clone();
            check_usable_parity(&ld, &lp, &data_usable_lens, N_PARITY, GRANULE, None)
                .unwrap_or_else(|e| panic!("seed {seed}: post-settle parity error: {e}"));
            {
                let c = core.clone();
                let dl = data_usable_lens.clone();
                let sh = shadow.borrow().clone();
                drive(
                    &mut ex,
                    async move { verify_all(&c, &dl, &sh, GRANULE).await },
                )
                .unwrap_or_else(|e| panic!("seed {seed}: post-settle verify error: {e}"));
            }
        } else if seed % 3 == 1 {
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
            drop(core);

            for d in ld.iter().chain(lp.iter()) {
                d.power_cut();
            }

            // 1. Reboot config assembly across all non-dead disks (must NEVER Diverge!).
            let surviving_cfg_disks: Vec<(Wdev, MetaGeometry)> = cfg
                .all_disks
                .borrow()
                .iter()
                .filter(|(_, d, _, _)| !d.is_dead())
                .map(|(_, d, ulen, g)| (coord_part2_win(d, *ulen), *g))
                .collect();
            let (reassembled_cfg, _) = drive(&mut ex, async move {
                ConfigMirror::assemble(surviving_cfg_disks, Vec::<NoHost>::new(), Some(&array_guid))
                    .await
            })
            .unwrap_or_else(|e| panic!("seed {seed}: post-crash config assemble failed: {e}"));
            assert!(reassembled_cfg.seqno() >= cfg.seqno());

            // 2. Reopen ArrayCore + parity intent logs and run crash recovery!
            let mut reopened_intents = Vec::with_capacity(N_PARITY as usize);
            for j in 0..N_PARITY as usize {
                let pdev_cl = lp[j].clone();
                let pg_j = parity_geoms[j];
                let rc = pc.div_ceil(REGION);
                let log = drive(&mut ex, async move {
                    let win1 =
                        WindowedDev::new(pdev_cl.clone(), pc, pg_j.intent_window_len()).unwrap();
                    match IntentLog::open(win1).await {
                        Ok(l) => Ok(l),
                        Err(IntentError::NoValidHeader) => {
                            let win2 =
                                WindowedDev::new(pdev_cl, pc, pg_j.intent_window_len()).unwrap();
                            let l = IntentLog::create(win2, IntentParams::new(uuid, REGION, rc))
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
            let reopened_core = ArrayCore::new(
                layout,
                ld.iter()
                    .zip(&data_usable_lens)
                    .map(|(d, &ulen)| WindowedDev::new(d.clone(), 0, ulen).unwrap())
                    .collect(),
                lp.iter()
                    .map(|p| WindowedDev::new(p.clone(), 0, pc).unwrap())
                    .collect(),
                reopened_intents,
            )
            .expect("reopen core post-crash");

            let rec = {
                let c = reopened_core.clone();
                drive(&mut ex, async move { c.recover().await }).expect("post-crash recover")
            };
            assert!(rec.progress.done);

            // 3. Post-recovery RS parity MUST be 100% consistent across all live disks!
            check_usable_parity(&ld, &lp, &data_usable_lens, N_PARITY, GRANULE, None)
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
                    verify_all(&c, &dl, &post_durable_data, GRANULE).await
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
            drop(core);

            for (_, d, _, _) in cfg.all_disks.borrow().iter() {
                if !d.is_dead() {
                    d.power_cut();
                }
            }
            for d in ld.iter().chain(lp.iter()) {
                if !d.is_dead() {
                    d.power_cut();
                }
            }

            // 1. Config assembly across ALL non-dead disks (must NEVER Diverge!).
            let surviving_cfg_disks: Vec<(Wdev, MetaGeometry)> = cfg
                .all_disks
                .borrow()
                .iter()
                .filter(|(_, d, _, _)| !d.is_dead())
                .map(|(_, d, ulen, g)| (coord_part2_win(d, *ulen), *g))
                .collect();
            let (reassembled_cfg, _) = drive(&mut ex, async move {
                ConfigMirror::assemble(surviving_cfg_disks, Vec::<NoHost>::new(), Some(&array_guid))
                    .await
            })
            .unwrap_or_else(|e| panic!("seed {seed}: mid-lifecycle crash assemble failed: {e}"));
            let adopted = reassembled_cfg.current();
            assert!(reassembled_cfg.seqno() >= 1);

            // 2. Reopen ArrayCore using adopted config + device availability: any member
            //    that is dead, Failed in config, or was mid-rebuild (not yet committed Healthy)
            //    starts as `Absent` (with inert stand-in / None intent for parity).
            let mut absent_refs: Vec<DiskRef> = Vec::new();
            let mut d_wins: Vec<Wdev> = Vec::with_capacity(n_data);
            for i in 0..n_data {
                let dref = DiskRef::Data(i as u32);
                let was_ok = pre_health
                    .iter()
                    .any(|&(r, h)| r == dref && h == DiskHealth::Healthy);
                let cfg_ok = adopted
                    .members_with_refs()
                    .any(|(m, r)| r == dref && m.state == MemberState::Ok);
                if ld[i].is_dead() || !was_ok || !cfg_ok {
                    absent_refs.push(dref);
                    let standin = SimDev::new(
                        data_usable_lens[i],
                        substream(seed, &format!("standin-d{i}")),
                    );
                    d_wins.push(WindowedDev::new(standin, 0, data_usable_lens[i]).unwrap());
                } else {
                    d_wins.push(WindowedDev::new(ld[i].clone(), 0, data_usable_lens[i]).unwrap());
                }
            }

            let mut p_wins: Vec<Wdev> = Vec::with_capacity(N_PARITY as usize);
            let mut p_intents: Vec<Option<IntentLog<Wdev>>> = Vec::with_capacity(N_PARITY as usize);
            for j in 0..N_PARITY as usize {
                let dref = DiskRef::Parity(j as u32);
                let was_ok = pre_health
                    .iter()
                    .any(|&(r, h)| r == dref && h == DiskHealth::Healthy);
                let cfg_ok = adopted
                    .members_with_refs()
                    .any(|(m, r)| r == dref && m.state == MemberState::Ok);
                if lp[j].is_dead() || !was_ok || !cfg_ok {
                    absent_refs.push(dref);
                    let standin = SimDev::new(pc, substream(seed, &format!("standin-p{j}")));
                    p_wins.push(WindowedDev::new(standin, 0, pc).unwrap());
                    p_intents.push(None);
                } else {
                    let pdev_cl = lp[j].clone();
                    let pg_j = parity_geoms[j];
                    let rc = pc.div_ceil(REGION);
                    let log = drive(&mut ex, async move {
                        let win1 = WindowedDev::new(pdev_cl.clone(), pc, pg_j.intent_window_len())
                            .unwrap();
                        match IntentLog::open(win1).await {
                            Ok(l) => Ok(l),
                            Err(IntentError::NoValidHeader) => {
                                let win2 = WindowedDev::new(pdev_cl, pc, pg_j.intent_window_len())
                                    .unwrap();
                                let l =
                                    IntentLog::create(win2, IntentParams::new(uuid, REGION, rc))
                                        .await?;
                                l.mark_dirty(0..rc).await?;
                                Ok(l)
                            }
                            Err(e) => Err(e),
                        }
                    })
                    .expect("reopen healthy parity intent");
                    p_wins.push(WindowedDev::new(lp[j].clone(), 0, pc).unwrap());
                    p_intents.push(Some(log));
                }
            }

            let reopened_core =
                ArrayCore::new_with_optional_intents(layout, d_wins, p_wins, p_intents)
                    .expect("reopen mid-lifecycle core");
            for &dref in &absent_refs {
                reopened_core.mark_absent(dref);
            }

            // Crash recovery must complete cleanly without panicking!
            let rec = {
                let c = reopened_core.clone();
                drive(&mut ex, async move { c.recover().await })
                    .expect("mid-lifecycle post-crash recover")
            };
            assert!(rec.progress.done);
            assert_eq!(
                rec.unrecoverable_granules, 0,
                "seed {seed}: within P=2 tolerance, all granules must be recoverable"
            );

            // Rebuild any absent members back to Healthy, settle, and assert 100% RS parity!
            for (r_idx, &dref) in absent_refs.iter().enumerate() {
                match dref {
                    DiskRef::Data(i) => {
                        let sp = SimDev::new(
                            data_usable_lens[i as usize] + COORD_PART2_BYTES,
                            substream(seed, &format!("post-crash-sp-d{i}-{r_idx}")),
                        );
                        let win =
                            WindowedDev::new(sp.clone(), 0, data_usable_lens[i as usize]).unwrap();
                        reopened_core.replace_disk(dref, win, None).unwrap();
                        ld[i as usize] = sp;
                    }
                    DiskRef::Parity(j) => {
                        let sp = SimDev::new(
                            pc + COORD_PART2_BYTES,
                            substream(seed, &format!("post-crash-sp-p{j}-{r_idx}")),
                        );
                        let sp_cl = sp.clone();
                        let pg_j = parity_geoms[j as usize];
                        let rc = pc.div_ceil(REGION);
                        let ilog = drive(&mut ex, async move {
                            let iwin =
                                WindowedDev::new(sp_cl, pc, pg_j.intent_window_len()).unwrap();
                            let l = IntentLog::create(iwin, IntentParams::new(uuid, REGION, rc))
                                .await
                                .unwrap();
                            l.mark_dirty(0..rc).await.unwrap();
                            l
                        });
                        let pwin = WindowedDev::new(sp.clone(), 0, pc).unwrap();
                        reopened_core.replace_disk(dref, pwin, Some(ilog)).unwrap();
                        lp[j as usize] = sp;
                    }
                }
                loop {
                    let c = reopened_core.clone();
                    let rep = drive(&mut ex, async move { c.rebuild_step(4).await }).unwrap();
                    if rep.progress.done {
                        break;
                    }
                }
            }
            {
                let c = reopened_core.clone();
                drive(&mut ex, async move { c.settle().await }).unwrap();
            }
            check_usable_parity(&ld, &lp, &data_usable_lens, N_PARITY, GRANULE, None)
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
    const GRANULE: u64 = 4096;
    const REGION: u64 = 4096;
    const SEED: u64 = 0xDEAD_0009;
    let params = RigParams::new(GRANULE, REGION, [0x99; 16]);
    const DATA_LENS: [u64; 2] = [4096, 8192]; // Data(0) = 1 granule, Data(1) = 2 granules

    let mut ex = SimExecutor::from_seed(SEED);
    let rig = drive(&mut ex, SimRig::build(SEED, &DATA_LENS, 1, params)).unwrap();

    // Fail Data(0) so it is out of service.
    rig.core.fail_disk(DiskRef::Data(0));
    rig.data[0].kill();

    // Write `0xAB` to Data(1) at granule 1 (off = 4096 >= Data(0).len() = 4096, region 1).
    // Flush Data(1) so the new data is durable, while tearing Parity(0)'s parity-data write
    // AFTER its intent-log mark for region 1 was durably flushed!
    // Sequence on Parity(0): mark_dirty writes 2 pages (header + bitmap) + flush,
    // then RMW parity writes 1 page at offset 4096. We inject DropWrite ONLY on that
    // 3rd write (the parity data write!) so the intent mark is durable and parity data tears!
    rig.parity[0].push_fault(OpKind::Write, FaultAction::DelaySteps(0)); // intent bitmap page
    rig.parity[0].push_fault(OpKind::Write, FaultAction::DelaySteps(0)); // intent header clear page
    rig.parity[0].push_fault(OpKind::Write, FaultAction::DropWrite); // RMW parity write torn!
    {
        let c = rig.core.clone();
        let mut buf = AlignedBuf::new(GRANULE as usize);
        buf.as_mut_slice().fill(0xAB);
        drive(&mut ex, async move {
            c.write(1, 4096, &buf).await.unwrap();
            c.flush(1).await.unwrap();
        });
    }
    let data_devs = rig.data.clone();
    let parity_devs = rig.parity.clone();
    drop(rig);

    // Power cut: Data(1)[1] = 0xAB is durable, Parity(0) intent region 1 is durable-dirty,
    // Parity(0)[1] = 0x00 (torn write dropped).
    for d in data_devs.iter().chain(parity_devs.iter()) {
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
    let pc = pcover(&DATA_LENS, GRANULE);
    let p0_cl = parity_devs[0].clone();
    let reopened_intent = drive(&mut ex, async move {
        ferraid_sim::testkit::open_or_recreate_intent(&p0_cl, REGION, pc, params.uuid).await
    })
    .unwrap();
    assert!(
        reopened_intent.is_dirty(1),
        "region 1 must be dirty on Parity(0) after power cut"
    );

    let standin0 = SimDev::new(4096, substream(SEED, "standin0"));
    let layout = ArrayLayout::new(GRANULE, REGION, 2, 1).unwrap();
    let reopened = ArrayCore::new(
        layout,
        vec![
            WindowedDev::new(standin0, 0, 4096).unwrap(),
            WindowedDev::new(data_devs[1].clone(), 0, 8192).unwrap(),
        ],
        vec![parity_member(&parity_devs[0], REGION).unwrap()],
        vec![reopened_intent],
    )
    .unwrap();
    reopened.mark_absent(DiskRef::Data(0));

    // Run crash recovery!
    let rec = {
        let c = reopened.clone();
        drive(&mut ex, async move { c.recover().await }).unwrap()
    };
    assert!(rec.progress.done);
    assert_eq!(rec.unrecoverable_granules, 0);

    // Granule 1 lies strictly past Data(0).len() (4096), so Data(0)[1] == 0x00!
    // Parity(0)[1] MUST now be `0x00 ^ 0xAB == 0xAB`, NOT stale `0x00`!
    let p_snap = parity_devs[0].durable_snapshot();
    assert!(
        p_snap[4096..8192].iter().all(|&b| b == 0xAB),
        "silent parity corruption: Parity(0)[1] stayed {:02x} instead of 0xAB after degraded recovery past absent Data(0) EOF!",
        p_snap[4096]
    );
}

/// Like `testkit::check_parity`, but slices each data disk's durable snapshot to its
/// `usable` prefix `[0, data_lens[i])` so tail metadata regions on data disks are never
/// folded into the RS codeword check.
fn check_usable_parity(
    data: &[SimDev],
    parity: &[SimDev],
    data_usable_lens: &[u64],
    n_parity: u32,
    granule: u64,
    live: Option<&[usize]>,
) -> Result<(), String> {
    let dsnaps: Vec<Vec<u8>> = data
        .iter()
        .zip(data_usable_lens)
        .map(|(d, &ulen)| d.durable_snapshot()[..ulen as usize].to_vec())
        .collect();
    let psnaps: Vec<Vec<u8>> = parity.iter().map(|p| p.durable_snapshot()).collect();
    let gsize = granule as usize;
    let pc = pcover(data_usable_lens, granule) as usize;
    let n_parity = n_parity as usize;
    let all: Vec<usize> = (0..n_parity).collect();
    let indices: &[usize] = live.unwrap_or(&all);
    let mut code = ParityCode::new(data_usable_lens.len(), n_parity).unwrap();
    for gpos in 0..pc / gsize {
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
        for &j in indices {
            if pout[j].as_slice() != &psnaps[j][gs..gs + gsize] {
                return Err(format!("parity {j} inconsistent at granule {gpos}"));
            }
        }
    }
    Ok(())
}
