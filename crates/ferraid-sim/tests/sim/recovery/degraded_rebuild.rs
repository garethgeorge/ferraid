//! M7 integration: degraded reads and rebuild.
//!
//! - kill ≤P disks: reads on dead vdevs reconstruct correctly (verified
//!   against a shadow model), writes to dead vdevs fail cleanly, healthy
//!   vdevs keep working
//! - kill >P disks: degraded reads fail cleanly — never wrong data
//! - replace + rebuild restores a disk (data or parity) while live IO runs;
//!   afterwards the parity codeword audit and a full read-back pass
//!
//! (The old hash-verification assertions are gone with the blocksum store:
//! reconstruction is exact whenever the survivors are intact, and silent
//! survivor corruption is undetectable by design.)

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError, MaybeFilled};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::IntentLog;
use ferraid_sim::testkit::{self, RigParams, SimRig, drive};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;

const STEP: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const LANE: u64 = 4096;
const UUID: [u8; 16] = [3u8; 16];

fn params() -> RigParams {
    RigParams::new(REGION, UUID)
}

fn chunk_count(len: u64) -> u64 {
    len.div_ceil(STEP)
}

fn pcover(data_lens: &[u64]) -> u64 {
    testkit::pcover(data_lens, 512)
}

/// Format a fresh intent log on `dev`, optionally all-dirty (the parity-spare path).
async fn create_intent(dev: &SimDev, pc: u64, all_dirty: bool) -> IntentLog<SimDev> {
    testkit::create_intent(dev, REGION, pc, UUID, all_dirty)
        .await
        .unwrap()
}

fn payload(master: u64, tag: u64, len: usize) -> Vec<u8> {
    let mut rng = substream(master, &format!("pay-{tag}"));
    (0..len).map(|_| rng.random()).collect()
}

/// Write `lanes` deterministic lanes across the vdevs, updating `shadow`.
async fn seed_writes(
    core: &ArrayCore<SimDev>,
    master: u64,
    data_lens: &[u64],
    shadow: &mut [Vec<u8>],
    lanes: u64,
) {
    let mut rng = substream(master, "seed-writes");
    for k in 0..lanes {
        let v = rng.random_range(0..data_lens.len());
        let gc = chunk_count(data_lens[v]);
        let g = rng.random_range(0..gc);
        let off = g * STEP;
        let max = (data_lens[v] - off).min(LANE);
        let mut buf = AlignedBuf::new(max as usize);
        let pay = payload(master, k, max as usize);
        buf.as_mut_slice().copy_from_slice(&pay);
        core.write(v, off, &buf).await.expect("seed write");
        shadow[v][off as usize..(off + max) as usize].copy_from_slice(&pay);
    }
}

/// Read every vdev fully through the core and compare with the shadow.
async fn verify_all(core: &ArrayCore<SimDev>, data_lens: &[u64], shadow: &[Vec<u8>]) {
    testkit::verify_all(core, data_lens, shadow)
        .await
        .expect("read-back matches shadow");
}

/// Parity codeword audit against durable snapshots (post-settle), over
/// [0, pcover) only — above the usable prefix is the tail metadata window.
fn audit(rig: &SimRig, data_lens: &[u64], n_parity: u32) {
    testkit::check_parity(&rig.data, &rig.parity, data_lens, n_parity, None)
        .expect("parity codeword consistency");
}

fn lens_3() -> Vec<u64> {
    vec![256 * 1024, 256 * 1024, 248 * 1024]
}

#[test]
fn degraded_reads_survive_p_failures() {
    let _seed = sim_test_seed("degraded_reads_survive_p_failures");
    let master = _seed.get();
    let lens = lens_3();
    let mut exe = SimExecutor::from_seed(master);

    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params())
                .await
                .expect("rig built")
        })
    };
    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            seed_writes(&core, master, &l, &mut s, 40).await;
            core.settle().await.unwrap();
            *sh2.borrow_mut() = s;
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }

    // Kill two data disks (= P). Failure is detected lazily on first IO.
    rig.data[0].kill();
    rig.data[2].kill();

    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = shadow.clone();
        drive(&mut exe, async move {
            // All reads still correct: vdevs 0 and 2 via reconstruction.
            verify_all(&core, &l, &sh).await;

            // Writes to dead vdevs succeed via reconstruct-write while
            // missing_data (2) <= healthy_parity (2).
            let mut b0 = AlignedBuf::new(4096);
            b0.as_mut_slice().fill(0xAA);
            core.write(0, 0, &b0)
                .await
                .expect("dead vdev 0 reconstruct-write succeeds under P=2");
            let mut b2 = AlignedBuf::new(4096);
            b2.as_mut_slice().fill(0xBB);
            core.write(2, 0, &b2)
                .await
                .expect("dead vdev 2 reconstruct-write succeeds under P=2");

            let mut r0 = MaybeFilled::new_unfilled(4096);
            let mut r2 = MaybeFilled::new_unfilled(4096);
            let f0 = core.read(0, 0, &mut r0).await.unwrap();
            let f2 = core.read(2, 0, &mut r2).await.unwrap();
            assert!(f0.as_slice().iter().all(|&b| b == 0xAA));
            assert!(f2.as_slice().iter().all(|&b| b == 0xBB));
        });
    }
    let health = rig.core.health();
    assert_eq!(
        health
            .iter()
            .filter(|(_, h)| *h == DiskHealth::Failed)
            .count(),
        2
    );

    // Healthy vdev still accepts writes and reads them back.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let mut buf = AlignedBuf::new(4096);
            buf.as_mut_slice().fill(0xEE);
            core.write(1, 8192, &buf).await.expect("healthy write");
            let mut back = MaybeFilled::new_unfilled(4096);
            let filled = core.read(1, 8192, &mut back).await.expect("healthy read");
            assert!(filled.as_slice().iter().all(|&b| b == 0xEE));

            // Failing a parity disk drops healthy_parity (1) < missing_data (2):
            // writes to dead vdevs must now fail cleanly with Dead.
            core.fail_disk(DiskRef::Parity(0));
            let z = AlignedBuf::new(4096);
            assert!(
                matches!(
                    core.write(0, 0, &z).await,
                    Err(ArrayError::Dev(DevError::Dead))
                ),
                "dead vdev 0 write must fail with Dead once healthy_parity < missing_data"
            );
            assert!(
                matches!(
                    core.write(2, 0, &z).await,
                    Err(ArrayError::Dev(DevError::Dead))
                ),
                "dead vdev 2 write must fail with Dead once healthy_parity < missing_data"
            );
        });
    }
    let stats = rig.core.stats();
    assert!(stats.degraded_reads > 0);
    assert!(stats.reconstructed_bytes > 0);
}

#[test]
fn beyond_tolerance_fails_cleanly() {
    let _seed = sim_test_seed("beyond_tolerance_fails_cleanly");
    let master = _seed.get();
    let lens = lens_3();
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
        drive(&mut exe, async move {
            let mut shadow: Vec<Vec<u8>> = l.iter().map(|&x| vec![0u8; x as usize]).collect();
            seed_writes(&core, master, &l, &mut shadow, 20).await;
            core.settle().await.unwrap();
        });
    }

    // 3 failures > P=2.
    rig.data[0].kill();
    rig.data[1].kill();
    rig.parity[0].kill();
    rig.core.fail_disk(DiskRef::Data(0));
    rig.core.fail_disk(DiskRef::Data(1));
    rig.core.fail_disk(DiskRef::Parity(0));

    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let mut buf = MaybeFilled::new_unfilled(4096);
            // Dead vdev reads must error, never fabricate.
            assert!(
                matches!(
                    core.read(0, 0, &mut buf).await,
                    Err(ArrayError::Dev(DevError::Dead))
                ),
                "dead vdev 0 read must fail with Dead"
            );
            assert!(
                matches!(
                    core.read(1, 0, &mut buf).await,
                    Err(ArrayError::Dev(DevError::Dead))
                ),
                "dead vdev 1 read must fail with Dead"
            );
            // vdev 2 is still healthy and direct-readable.
            core.read(2, 0, &mut buf).await.expect("healthy read");
        });
    }
}

fn rebuild_case(master: u64, target: DiskRef) {
    let lens = lens_3();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params())
                .await
                .expect("rig built")
        })
    };
    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            seed_writes(&core, master, &l, &mut s, 40).await;
            core.settle().await.unwrap();
            *sh2.borrow_mut() = s;
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }

    // Kill + administratively fail the target, then swap in a fresh spare.
    // A parity spare is parity-shaped (usable prefix + tail metadata window)
    // and MUST come with a fresh ALL-DIRTY intent log on its own tail (the
    // old log died with the old disk).
    let pc = pcover(&lens);
    let (old_dev, spare_len) = match target {
        DiskRef::Data(i) => (&rig.data[i as usize], lens[i as usize]),
        DiskRef::Parity(j) => (&rig.parity[j as usize], testkit::parity_dev_len(pc, REGION)),
    };
    old_dev.kill();
    rig.core.fail_disk(target);
    let spare = SimDev::new(spare_len, substream(master, "spare"));
    let spare_intent = match target {
        DiskRef::Data(i) => {
            rig.core
                .replace_data_disk(i as usize, spare.clone())
                .expect("replace");
            None
        }
        DiskRef::Parity(j) => {
            let sp_int = SimDev::new(
                testkit::intent_dev_len(pc, REGION),
                substream(master, "spare-intent"),
            );
            let log = {
                let sp = sp_int.clone();
                drive(&mut exe, async move { create_intent(&sp, pc, true).await })
            };
            rig.core
                .replace_parity_disk(j as usize, spare.clone(), log)
                .expect("replace");
            Some(sp_int)
        }
    };

    // Drive the rebuild/sync interleaved with live writes to a healthy vdev.
    {
        let core = rig.core.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        let healthy_vdev = match target {
            DiskRef::Data(1) => 0,
            _ => 1,
        };
        drive(&mut exe, async move {
            let mut k = 0u64;
            loop {
                let done = match target {
                    DiskRef::Data(_) => {
                        core.data_rebuild_step(4 * STEP)
                            .await
                            .expect("data rebuild step")
                            .progress
                            .done
                    }
                    DiskRef::Parity(_) => {
                        core.parity_sync_step(4 * STEP)
                            .await
                            .expect("parity sync step")
                            .progress
                            .done
                    }
                };
                // Interleave a live write on a healthy vdev.
                let off = (k % 8) * STEP;
                let mut buf = AlignedBuf::new(LANE as usize);
                let pay = payload(master ^ k, k, LANE as usize);
                buf.as_mut_slice().copy_from_slice(&pay);
                core.write(healthy_vdev, off, &buf)
                    .await
                    .expect("live write");
                sh2.borrow_mut()[healthy_vdev][off as usize..(off + LANE) as usize]
                    .copy_from_slice(&pay);
                k += 1;
                if done {
                    break;
                }
            }
            core.settle().await.unwrap();
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }

    // Everything healthy again; contents verified via the core and audit.
    assert!(
        rig.core
            .health()
            .iter()
            .all(|(_, h)| *h == DiskHealth::Healthy)
    );
    // Swap our snapshot handle for the spare where applicable.
    let rig = SimRig {
        core: rig.core.clone(),
        data: match target {
            DiskRef::Data(i) => {
                let mut d = rig.data.clone();
                d[i as usize] = spare.clone();
                d
            }
            _ => rig.data.clone(),
        },
        parity: match target {
            DiskRef::Parity(j) => {
                let mut p = rig.parity.clone();
                p[j as usize] = spare.clone();
                p
            }
            _ => rig.parity.clone(),
        },
        intents: match (target, spare_intent) {
            (DiskRef::Parity(j), Some(si)) => {
                let mut i = rig.intents.clone();
                i[j as usize] = si;
                i
            }
            _ => rig.intents.clone(),
        },
    };
    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = shadow.clone();
        drive(&mut exe, async move {
            verify_all(&core, &l, &sh).await;
        });
    }
    audit(&rig, &lens, 2);

    // Rebuild completion does NOT clear the spare's all-dirty intent bits —
    // they clear via settle (or dwell-based clearing). The settle above ran,
    // so a crashless reopen of every parity disk's own log must now report a
    // clean array (no dirty regions, clean shutdown recorded).
    {
        let data = rig.data.clone();
        let parity = rig.parity.clone();
        let intents = rig.intents.clone();
        let l = lens.clone();
        drive(&mut exe, async move {
            let core = SimRig::reopen(data, parity, intents, &l, 2, params())
                .await
                .expect("crashless reopen")
                .core;
            let report = core.recover().await.expect("recover");
            assert!(
                report.was_clean,
                "post-rebuild settle + crashless reopen must be clean: {report:?}"
            );
        });
    }
}

#[test]
fn rebuild_restores_data_disk() {
    let seed = sim_test_seed("rebuild_restores_data_disk");
    rebuild_case(seed.get(), DiskRef::Data(1));
}

#[test]
fn rebuild_restores_parity_disk() {
    let seed = sim_test_seed("rebuild_restores_parity_disk");
    rebuild_case(seed.get(), DiskRef::Parity(0));
}

/// Regression (#8.3): calling `replace_disk` while a healthy read is suspended
/// in flight on that disk MUST NOT panic with `RefCell::borrow_mut`
/// `BorrowMutError`; the in-flight read and subsequent rebuild must both
/// complete cleanly.
#[test]
fn replace_disk_with_inflight_read_no_panic() {
    let _seed = sim_test_seed("replace_disk_with_inflight_read_no_panic");
    let master = _seed.get();
    let lens = lens_3();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params())
                .await
                .expect("rig built")
        })
    };
    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            seed_writes(&core, master, &l, &mut s, 20).await;
            core.settle().await.unwrap();
            *sh2.borrow_mut() = s;
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }

    // Hold a healthy read on data[0] suspended inside `ManagedDisk::read_at`.
    rig.data[0].push_fault(OpKind::Read, FaultAction::DelaySteps(12));
    type ReadSlot = Rc<RefCell<Option<Result<Vec<u8>, String>>>>;
    let read_res: ReadSlot = Rc::new(RefCell::new(None));
    {
        let core = rig.core.clone();
        let out = read_res.clone();
        exe.spawn(async move {
            let mut buf = MaybeFilled::new_unfilled(LANE as usize);
            let res = core
                .read(0, 0, &mut buf)
                .await
                .map(|b| b.as_slice().to_vec())
                .map_err(|e| e.to_string());
            *out.borrow_mut() = Some(res);
        });
    }
    // One poll enters `ManagedDisk::read_at` and yields inside `SimDev::read_at`.
    exe.step();
    assert!(
        read_res.borrow().is_none(),
        "read must be suspended in flight"
    );

    // Administratively fail data[0] and immediately call `replace_disk` while
    // the in-flight read task is still suspended on the old device.
    rig.core.fail_disk(DiskRef::Data(0));
    let spare = SimDev::new(lens[0], substream(master, "spare-inflight"));
    rig.core
        .replace_data_disk(0, spare.clone())
        .expect("replace_data_disk must not panic or fail while a read is in flight");

    // Let the suspended read finish cleanly with the original shadow bytes.
    exe.run_until_stalled();
    let got = read_res
        .borrow_mut()
        .take()
        .expect("in-flight read completed")
        .expect("in-flight read ok");
    assert_eq!(got, &shadow[0][..LANE as usize]);

    // Drive the rebuild on the replacement spare to completion and verify all.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            loop {
                let p = core
                    .data_rebuild_step(8 * STEP)
                    .await
                    .expect("rebuild step");
                if p.progress.done {
                    break;
                }
            }
            core.settle().await.unwrap();
        });
    }
    let mut new_data = rig.data.clone();
    new_data[0] = spare;
    let rig = SimRig {
        core: rig.core.clone(),
        data: new_data,
        parity: rig.parity.clone(),
        intents: rig.intents.clone(),
    };
    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = shadow.clone();
        drive(&mut exe, async move {
            verify_all(&core, &l, &sh).await;
        });
    }
    audit(&rig, &lens, 2);
}

/// Regression (#8.9): calling `fail_disk` on the rebuild target mid-rebuild
/// MUST abort subsequent `rebuild_step` calls and NEVER promote the failed
/// member back to `DiskHealth::Healthy`.
#[test]
fn fail_disk_mid_rebuild_aborts_and_never_promotes_healthy() {
    let _seed = sim_test_seed("fail_disk_mid_rebuild_aborts_and_never_promotes_healthy");
    let master = _seed.get();
    let lens = lens_3();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params())
                .await
                .expect("rig built")
        })
    };
    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            seed_writes(&core, master, &l, &mut s, 20).await;
            core.settle().await.unwrap();
            *sh2.borrow_mut() = s;
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }

    // Replace data[1] with spare1 and advance one partial rebuild step.
    rig.data[1].kill();
    rig.core.fail_disk(DiskRef::Data(1));
    let spare1 = SimDev::new(lens[1], substream(master, "spare-1"));
    rig.core
        .replace_data_disk(1, spare1.clone())
        .expect("replace 1");
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let p = core
                .data_rebuild_step(4 * STEP)
                .await
                .expect("initial rebuild step");
            assert!(!p.progress.done, "must pause mid-rebuild");
        });
    }

    // Administratively fail data[1] mid-rebuild, then snapshot spare1.
    rig.core.fail_disk(DiskRef::Data(1));
    let snap_at_fail = spare1.durable_snapshot();
    let vol_at_fail = spare1.volatile_sector_count();

    // Driving data_rebuild_step must error out instead of writing more chunks or
    // promoting the failed target back to Healthy.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let mut res = Ok(());
            for _ in 0..16 {
                match core.data_rebuild_step(16 * STEP).await {
                    Ok(p) if p.progress.done => break,
                    Ok(_) => {}
                    Err(e) => {
                        res = Err(e);
                        break;
                    }
                }
            }
            assert!(
                matches!(res, Err(ArrayError::Dev(DevError::Dead))),
                "data_rebuild_step must abort with Dead after target is failed mid-rebuild: {res:?}"
            );
        });
    }

    assert!(
        rig.core
            .health()
            .contains(&(DiskRef::Data(1), DiskHealth::Failed)),
        "failed rebuild target must stay Failed, never promoted to Healthy: {:?}",
        rig.core.health()
    );
    assert!(
        rig.core.data_rebuild_report().is_none(),
        "aborted rebuild state must be cleared"
    );
    assert_eq!(
        spare1.durable_snapshot(),
        snap_at_fail,
        "failed spare must take no further writes"
    );
    assert_eq!(
        spare1.volatile_sector_count(),
        vol_at_fail,
        "failed spare must take no further volatile writes"
    );

    // Replacing with a second spare must still succeed and restore the array.
    let spare2 = SimDev::new(lens[1], substream(master, "spare-2"));
    rig.core
        .replace_data_disk(1, spare2.clone())
        .expect("second replace after mid-rebuild abort");
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            loop {
                let p = core.data_rebuild_step(8 * STEP).await.expect("rebuild 2");
                if p.progress.done {
                    break;
                }
            }
            core.settle().await.unwrap();
        });
    }
    let mut new_data = rig.data.clone();
    new_data[1] = spare2;
    let rig = SimRig {
        core: rig.core.clone(),
        data: new_data,
        parity: rig.parity.clone(),
        intents: rig.intents.clone(),
    };
    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = shadow.clone();
        drive(&mut exe, async move {
            verify_all(&core, &l, &sh).await;
        });
    }
    audit(&rig, &lens, 2);
}

#[test]
fn sim_rebuild_regions_dedups_flushes_and_guards_target() {
    let _seed = sim_test_seed("sim_rebuild_regions_dedups_flushes_and_guards_target");
    let master = _seed.get();
    let lens = lens_3();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params())
                .await
                .expect("rig built")
        })
    };
    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();
    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            seed_writes(&core, master, &l, &mut s, 24).await;
            core.settle().await.unwrap();
            *sh2.borrow_mut() = s;
        });
        let _ = Rc::try_unwrap(sh).unwrap().into_inner();
    }
    let ref_p0 = rig.parity[0].durable_snapshot();
    let p_len = rig.parity[0].len_bytes();
    let rc = p_len.div_ceil(REGION);

    let make_fresh_intent = |ex: &mut SimExecutor, label: &str| {
        let idev = SimDev::new(
            ferraid_core::intent::device_len_required(rc),
            substream(master, label),
        );
        let d = idev.clone();
        let log = drive(ex, async move {
            let p = ferraid_core::intent::IntentParams::new(UUID, [0x90; 16], REGION, rc);
            let l = IntentLog::create(d, p).await.unwrap();
            l.mark_dirty(0..rc).await.unwrap();
            l
        });
        (idev, log)
    };

    // 1. Data target IS supported by data_rebuild_regions (for crashed data rebuild resume fencing).
    //    Cursor must cover the tested region because data_rebuild_regions clamps to `off < cursor`.
    let ref_d0 = rig.data[0].durable_snapshot();
    rig.core.fail_disk(DiskRef::Data(0));
    let d_spare = SimDev::new(lens[0], substream(master, "rr-data-spare"));
    rig.core
        .replace_data_disk_at_cursor(0, d_spare.clone(), REGION)
        .unwrap();
    {
        let core = rig.core.clone();
        drive(
            &mut exe,
            async move { core.data_rebuild_regions(&[0]).await },
        )
        .unwrap();
    }
    let d_snap = d_spare.durable_snapshot();
    let r0_end = (REGION as usize).min(lens[0] as usize);
    assert_eq!(
        &d_snap[..r0_end],
        &ref_d0[..r0_end],
        "region 0 reconstructed data mismatch"
    );
    assert!(
        d_snap[r0_end..].iter().all(|&b| b == 0),
        "untouched regions beyond region 0 must remain zero"
    );
    assert!(rig.core.cancel_data_rebuild().is_some());
    // Restore data[0] before parity sync checks.
    let d_spare2 = SimDev::new(lens[0], substream(master, "rr-data-spare-2"));
    rig.core.replace_data_disk(0, d_spare2.clone()).unwrap();
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            assert!(
                core.data_rebuild_step(100 * STEP)
                    .await
                    .unwrap()
                    .progress
                    .done
            );
        });
    }
    let mut new_data = rig.data.clone();
    new_data[0] = d_spare2;
    let rig = SimRig {
        core: rig.core,
        data: new_data,
        parity: rig.parity,
        intents: rig.intents,
    };

    // 2. Empty regions is a no-op Ok(()). Install at cursor = 3 * REGION so
    //    subtest 3 covers regions 0, 1, and 2 while leaving region 3 untouched.
    rig.core.fail_disk(DiskRef::Parity(0));
    let p_spare1 = SimDev::new(p_len, substream(master, "rr-p-spare-1"));
    let (_i_spare1, log1) = make_fresh_intent(&mut exe, "rr-i-spare-1");
    rig.core
        .replace_parity_disk_at_cursor(0, p_spare1.clone(), log1, 3 * REGION)
        .unwrap();
    {
        let core = rig.core.clone();
        drive(&mut exe, async move { core.parity_sync_regions(&[]).await }).unwrap();
    }
    assert!(
        rig.core
            .health()
            .contains(&(DiskRef::Parity(0), DiskHealth::Syncing))
    );

    // 3. Unsorted/duplicate regions recomputed & flushed matching reference parity; untouched stays 0.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            core.parity_sync_regions(&[2, 0, 2, 1, 0]).await
        })
        .unwrap();
    }
    let snap1 = p_spare1.durable_snapshot();
    for r in 0..3usize {
        let start = r * REGION as usize;
        let end = (start + REGION as usize).min(p_len as usize);
        assert_eq!(
            &snap1[start..end],
            &ref_p0[start..end],
            "region {r} parity mismatch"
        );
    }
    let r3_start = 3 * REGION as usize;
    if r3_start < p_len as usize {
        assert!(snap1[r3_start..].iter().all(|&b| b == 0));
    }

    // 4. Fatal spare write triggers cleanup_dead_parity_sync and releases spare handles.
    p_spare1.set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    {
        let core = rig.core.clone();
        let err = drive(
            &mut exe,
            async move { core.parity_sync_regions(&[0]).await },
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                ArrayError::Dev(DevError::Io {
                    transient: false,
                    ..
                })
            ),
            "expected fatal DevError::Io, got {err:?}"
        );
    }
    assert!(
        rig.core
            .health()
            .contains(&(DiskRef::Parity(0), DiskHealth::Failed))
    );
    assert!(rig.core.parity_sync_report().is_none());

    // 5. Mid-flush fail_disk returns DevError::Dead without promoting spare.
    let p_spare2 = SimDev::new(p_len, substream(master, "rr-p-spare-2"));
    let (_i_spare2, log2) = make_fresh_intent(&mut exe, "rr-i-spare-2");
    rig.core
        .replace_parity_disk_at_cursor(0, p_spare2.clone(), log2, REGION)
        .unwrap();
    p_spare2.push_fault(OpKind::Flush, FaultAction::DelaySteps(12));
    let rr_res: Rc<RefCell<Option<Result<(), ArrayError>>>> = Rc::new(RefCell::new(None));
    {
        let core = rig.core.clone();
        let out = rr_res.clone();
        exe.spawn(async move {
            *out.borrow_mut() = Some(core.parity_sync_regions(&[0]).await);
        });
    }
    // Wait until the flush fault actually fires and parks `parity_sync_regions` mid-flush.
    let p_check = p_spare2.clone();
    let outcome = exe.run_until(move || p_check.fault_fires().delay >= 1, 10_000);
    assert!(matches!(outcome, ferraid_sim::RunOutcome::PredicateMet));
    assert!(
        rr_res.borrow().is_none(),
        "parity_sync_regions must be parked on flush delay"
    );
    rig.core.fail_disk(DiskRef::Parity(0));
    for _ in 0..64 {
        if rr_res.borrow().is_some() {
            break;
        }
        exe.step();
    }
    let res = rr_res
        .borrow_mut()
        .take()
        .expect("parity_sync_regions must finish after fail_disk");
    assert!(
        matches!(res, Err(ArrayError::Dev(DevError::Dead))),
        "expected Dead after mid-flush fail_disk, got {res:?}"
    );
    assert!(
        rig.core
            .health()
            .contains(&(DiskRef::Parity(0), DiskHealth::Failed))
    );
    assert!(rig.core.parity_sync_report().is_none());
}

#[test]
fn sim_degraded_read_propagates_transient_fallback_parity_error() {
    let _seed = sim_test_seed("sim_degraded_read_propagates_transient_fallback_parity_error");
    let master = _seed.get();
    let lens = lens_3();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params())
                .await
                .expect("rig built")
        })
    };
    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();
    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            seed_writes(&core, master, &l, &mut s, 12).await;
            core.settle().await.unwrap();
            *sh2.borrow_mut() = s;
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }

    // Fail data[0], leave parity[0] Healthy (picked first in Step 1), fail parity[0]
    // fatally in Step 2, and inject transient EAGAIN on fallback parity[1] in Step 3.
    rig.core.fail_disk(DiskRef::Data(0));
    assert!(
        rig.core
            .health()
            .contains(&(DiskRef::Parity(0), DiskHealth::Healthy))
    );
    rig.parity[0].push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
    rig.parity[1].push_fault(OpKind::Read, FaultAction::ErrIo { transient: true });

    {
        let core = rig.core.clone();
        let err = drive(&mut exe, async move {
            let mut buf = MaybeFilled::new_unfilled(4096);
            core.read(0, 0, &mut buf).await.map(|b| b.len())
        })
        .unwrap_err();
        assert!(
            matches!(
                err,
                ArrayError::Dev(DevError::Io {
                    transient: true,
                    ..
                })
            ),
            "expected transient DevError::Io from fallback parity[1], got {err:?}"
        );
    }

    let health = rig.core.health();
    assert!(health.contains(&(DiskRef::Parity(0), DiskHealth::Failed)));
    assert!(health.contains(&(DiskRef::Parity(1), DiskHealth::Healthy)));

    // Retry succeeds via surviving parity[1] with exact bytes.
    let got = {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let mut buf = MaybeFilled::new_unfilled(4096);
            core.read(0, 0, &mut buf).await.unwrap().as_slice().to_vec()
        })
    };
    assert_eq!(got, shadow[0][..4096]);
}
