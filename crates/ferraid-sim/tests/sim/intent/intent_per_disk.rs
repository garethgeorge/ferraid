//! M2 integration: per-parity-disk write-intent logs.
//!
//! Each parity disk carries its OWN intent log in its tail metadata window;
//! a log describes only its own disk's consistency. These tests pin the new
//! behaviors that the crash sweep and fuzzer exercise only incidentally:
//!
//! - dwell-based lazy clearing (`clear_idle`): idle dirty regions clear
//!   durably; freshly-written regions are skipped until their dwell elapses
//! - failed parity members are skipped by intent marking (marks land only on
//!   writable members' logs), and recovery with a member still failed keeps
//!   the survivors consistent
//! - a parity replace takes a fresh ALL-DIRTY log, which is exactly what
//!   makes a crash mid-rebuild safe (full recovery of the new disk)
//! - with zero writable parity members, guest writes proceed with no intent
//!   IO at all (there is nothing to protect)

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, MaybeFilled};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::{IntentError, IntentLog};
use ferraid_sim::testkit::{self, RigParams, SimRig, drive, intent_dev_len, power_cut_all};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;

const STEP: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const LANE: u64 = 4096;
/// Logical dwell (ticks are test-chosen; no wall clock anywhere).
const DWELL: u64 = 1_000;
const UUID: [u8; 16] = [0x2D; 16];

fn params() -> RigParams {
    RigParams::new(REGION, UUID)
}

fn pcover(data_lens: &[u64]) -> u64 {
    testkit::pcover(data_lens, 512)
}

/// A fresh intent log on `dev`, optionally all-dirty (the parity-spare path).
async fn create_intent(dev: &SimDev, pc: u64, all_dirty: bool) -> IntentLog<SimDev> {
    testkit::create_intent(dev, REGION, pc, UUID, all_dirty)
        .await
        .unwrap()
}

/// Reassemble from (possibly post-crash) devices, reopening each parity
/// disk's own log.
async fn reopen_core(
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    intents: Vec<SimDev>,
    data_lens: &[u64],
    n_parity: u32,
) -> Rc<ArrayCore<SimDev>> {
    SimRig::reopen(data, parity, intents, data_lens, n_parity, params())
        .await
        .unwrap()
        .core
}

/// Write one `LANE`-byte lane at the start of `region` on `vdev`, updating
/// `shadow` if given. Payload derived via a substream of `master`.
async fn write_lane(
    core: &ArrayCore<SimDev>,
    master: u64,
    tag: &str,
    vdev: usize,
    region: u64,
    shadow: Option<&mut [Vec<u8>]>,
) {
    let off = region * REGION;
    let mut rng = substream(master, &format!("lane-{tag}"));
    let pay: Vec<u8> = (0..LANE as usize).map(|_| rng.random()).collect();
    let mut buf = AlignedBuf::new(pay.len());
    buf.as_mut_slice().copy_from_slice(&pay);
    core.write(vdev, off, &buf).await.expect("write lane");
    if let Some(shadow) = shadow {
        shadow[vdev][off as usize..(off + LANE) as usize].copy_from_slice(&pay);
    }
}

/// Full read-back of every vdev through the core vs the shadow.
async fn verify_all(core: &ArrayCore<SimDev>, data_lens: &[u64], shadow: &[Vec<u8>]) {
    testkit::verify_all(core, data_lens, shadow)
        .await
        .expect("read-back matches shadow");
}

/// Parity codeword audit on durable snapshots over [0, pcover), restricted
/// to the parity disks in `live` (a failed member's bytes prove nothing).
fn audit_parity(rig: &SimRig, data_lens: &[u64], live: &[usize]) {
    testkit::check_parity(
        &rig.data,
        &rig.parity,
        data_lens,
        rig.parity.len() as u32,
        Some(live),
    )
    .expect("parity codeword consistency");
}

fn lens_2() -> Vec<u64> {
    vec![256 * 1024, 248 * 1024] // pcover = 256 KiB = 4 regions
}

// ---------------------------------------------------------------------------

/// Dwell semantics: a dirty region clears only once it has been write-idle
/// for the full dwell; the clear is durable (survives crash + reopen +
/// recover with zero regions recovered); a later write re-dirties it.
#[test]
fn dwell_clear_semantics() {
    let _seed = sim_test_seed("dwell_clear_semantics");
    let master = _seed.get();
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params())
                .await
                .expect("rig built")
        })
    };

    // Write at logical time 0 (the core's clock starts at 0): region 0 dirty.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            write_lane(&core, master, "w0", 0, 0, None).await;
        });
    }
    assert_eq!(
        rig.core.dirty_region_union().ones().collect::<Vec<_>>(),
        vec![0],
        "write marks dirty"
    );

    // Dwell not yet elapsed: nothing clears.
    {
        let core = rig.core.clone();
        let cleared = drive(&mut exe, async move {
            core.clear_idle(DWELL - 1, DWELL).await.unwrap()
        });
        assert_eq!(
            cleared,
            0,
            "region written {} ticks ago must not clear",
            DWELL - 1
        );
        assert_eq!(
            rig.core.dirty_region_union().ones().collect::<Vec<_>>(),
            vec![0]
        );
    }

    // Dwell elapsed: durably cleared.
    {
        let core = rig.core.clone();
        let cleared = drive(&mut exe, async move {
            core.clear_idle(DWELL, DWELL).await.unwrap()
        });
        assert_eq!(cleared, 1, "idle region clears at exactly the dwell");
        assert!(rig.core.dirty_region_union().is_empty());
    }

    // Crash + reopen + recover: the clear was durable, so recovery has no
    // work (recovered 0 regions) — and clear_idle flushed data+parity first,
    // so the array is consistent without it.
    exe.clear_tasks();
    power_cut_all(&rig);
    let core = {
        let (d, p, i, l) = (
            rig.data.clone(),
            rig.parity.clone(),
            rig.intents.clone(),
            lens.clone(),
        );
        drive(&mut exe, async move {
            let core = reopen_core(d, p, i, &l, 1).await;
            let report = core.recover().await.expect("recover");
            assert_eq!(
                report.progress.cursor, 0,
                "durably cleared region must not be recovery work: {report:?}"
            );
            core
        })
    };
    audit_parity(&rig, &lens, &[0]);

    // A new write re-dirties the region.
    {
        let c = core.clone();
        drive(&mut exe, async move {
            write_lane(&c, master, "w1", 0, 0, None).await;
        });
    }
    assert_eq!(
        core.dirty_region_union().ones().collect::<Vec<_>>(),
        vec![0],
        "write after clear re-dirties"
    );
}

/// A region written after the last clock refresh is NOT cleared even when
/// older idle regions are, in the same `clear_idle` call.
#[test]
fn clear_idle_skips_regions_written_after_flush() {
    let _seed = sim_test_seed("clear_idle_skips_regions_written_after_flush");
    let master = _seed.get();
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params())
                .await
                .expect("rig built")
        })
    };

    // Region 0 written at tick 0.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            write_lane(&core, master, "old", 0, 0, None).await;
        });
    }
    // Advance the core's clock to DWELL-1 (this clear finds nothing idle),
    // then write region 2 — stamped at DWELL-1.
    {
        let core = rig.core.clone();
        let cleared = drive(&mut exe, async move {
            let cleared = core.clear_idle(DWELL - 1, DWELL).await.unwrap();
            write_lane(&core, master, "fresh", 0, 2, None).await;
            cleared
        });
        assert_eq!(cleared, 0);
    }
    assert_eq!(
        rig.core.dirty_region_union().ones().collect::<Vec<_>>(),
        vec![0, 2]
    );

    // At tick DWELL: region 0 has been idle a full dwell (clears); region 2
    // was written 1 tick ago (must be skipped).
    let cleared = {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            core.clear_idle(DWELL, DWELL).await.unwrap()
        })
    };
    assert_eq!(cleared, 1, "only the idle region clears");
    assert_eq!(
        rig.core.dirty_region_union().ones().collect::<Vec<_>>(),
        vec![2],
        "the freshly-written region must stay dirty"
    );
}

/// P=2 with parity 0 failed: writes still succeed, marks land ONLY on
/// parity 1's own log, and crash + recovery (parity 0 still failed) keeps
/// parity 1 consistent. Replacing parity 0 with a spare + fresh all-dirty
/// log then rebuilding restores full redundancy.
#[test]
fn failed_parity_skipped_and_replaced() {
    let _seed = sim_test_seed("failed_parity_skipped_and_replaced");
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
    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    // Baseline: a settled write in region 0 (both logs clean afterwards).
    {
        let core = rig.core.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            write_lane(&core, master, "base", 0, 0, Some(&mut s)).await;
            core.settle().await.unwrap();
            *sh2.borrow_mut() = s;
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }
    assert!(rig.core.dirty_region_union().is_empty());

    // Fail parity 0 (administratively: the write path must skip it on
    // health alone). Degraded writes must succeed and mark only parity 1's
    // log. Flush so the crash below cannot tear the lanes (this test is
    // about intent scoping, not the torn-write contract).
    rig.core.fail_disk(DiskRef::Parity(0));
    {
        let core = rig.core.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            write_lane(&core, master, "deg1", 0, 1, Some(&mut s)).await;
            write_lane(&core, master, "deg3", 0, 3, Some(&mut s)).await;
            core.flush(0).await.unwrap();
            *sh2.borrow_mut() = s;
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }
    assert_eq!(
        rig.core.dirty_region_union().ones().collect::<Vec<_>>(),
        vec![1, 3],
        "marks land on the writable parity member's log"
    );

    // Crash, then prove directly that parity 0's own on-disk log took no
    // marks while it was failed (its log is still clean from the settle).
    exe.clear_tasks();
    power_cut_all(&rig);
    {
        let i0 = rig.intents[0].clone();
        drive(&mut exe, async move {
            let log = IntentLog::open(i0)
                .await
                .expect("parity 0's log is intact (the disk never died)");
            assert!(
                log.dirty_regions().is_empty(),
                "no marks may land on a failed member's log"
            );
            assert!(log.was_clean_shutdown());
        });
    }

    // Reopen with parity 0 STILL failed; recovery must restore parity 1
    // from parity 1's own dirty list.
    let core = {
        let (d, p, i, l) = (
            rig.data.clone(),
            rig.parity.clone(),
            rig.intents.clone(),
            lens.clone(),
        );
        drive(&mut exe, async move {
            let core = reopen_core(d, p, i, &l, 2).await;
            core.fail_disk(DiskRef::Parity(0));
            core.recover().await.expect("recover");
            core
        })
    };
    // Parity audit restricted to parity 1 — parity 0 is failed and stale.
    audit_parity(&rig, &lens, &[1]);

    // Replace parity 0 with a spare + fresh ALL-DIRTY log, rebuild to done,
    // settle: full redundancy again, both parities audit green.
    let rig = {
        let pc = pcover(&lens);
        let spare = SimDev::new(
            testkit::parity_dev_len(pc, REGION),
            substream(master, "spare"),
        );
        let spare_intent = SimDev::new(
            intent_dev_len(pc, REGION),
            substream(master, "spare-intent"),
        );
        let log = {
            let sp = spare_intent.clone();
            drive(&mut exe, async move { create_intent(&sp, pc, true).await })
        };
        core.replace_parity_disk(0, spare.clone(), log)
            .expect("replace parity 0");
        let mut parity = rig.parity.clone();
        parity[0] = spare;
        let mut intents = rig.intents.clone();
        intents[0] = spare_intent;
        SimRig {
            core: core.clone(),
            data: rig.data.clone(),
            parity,
            intents,
        }
    };
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            loop {
                let p = core
                    .parity_sync_step(4 * STEP)
                    .await
                    .expect("parity sync step");
                if p.progress.done {
                    break;
                }
            }
            core.settle().await.unwrap();
        });
    }
    audit_parity(&rig, &lens, &[0, 1]);
    {
        let core = rig.core.clone();
        let (l, sh) = (lens.clone(), shadow.clone());
        drive(&mut exe, async move {
            verify_all(&core, &l, &sh).await;
        });
    }
}

/// P=1 with the only parity disk dead: there is nothing to protect, so
/// guest writes proceed with zero intent IO (any attempted mark would hit
/// the dead disk and fail the write) and reads verify against the shadow.
#[test]
fn zero_writable_parity_writes_proceed() {
    let _seed = sim_test_seed("zero_writable_parity_writes_proceed");
    let master = _seed.get();
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params())
                .await
                .expect("rig built")
        })
    };
    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    // Kill the parity disk outright: intent IO (log shares the disk) and
    // parity writes would both error. Then fail it administratively.
    rig.parity[0].kill();
    rig.core.fail_disk(DiskRef::Parity(0));

    {
        let core = rig.core.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            for r in 0..4u64 {
                write_lane(&core, master, &format!("w{r}"), 0, r, Some(&mut s)).await;
                write_lane(&core, master, &format!("v1-{r}"), 1, r, Some(&mut s)).await;
            }
            core.flush(0).await.expect("flush without parity");
            *sh2.borrow_mut() = s;
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }
    assert!(
        rig.core.dirty_region_union().is_empty(),
        "no writable parity member => no marks anywhere"
    );
    {
        let core = rig.core.clone();
        let (l, sh) = (lens.clone(), shadow.clone());
        drive(&mut exe, async move {
            verify_all(&core, &l, &sh).await;
        });
    }
}

/// Crash mid-rebuild of a parity spare: on reopen the spare is simply "the
/// parity disk", its log all-dirty (or torn back to all-dirty), and
/// recovery recomputes it in full — the parity audit is green.
#[test]
fn crash_mid_rebuild_all_dirty_recovers() {
    let _seed = sim_test_seed("crash_mid_rebuild_all_dirty_recovers");
    let master = _seed.get();
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params())
                .await
                .expect("rig built")
        })
    };
    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    // Durable baseline across every region.
    {
        let core = rig.core.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            for r in 0..4u64 {
                write_lane(&core, master, &format!("f0-{r}"), 0, r, Some(&mut s)).await;
                write_lane(&core, master, &format!("f1-{r}"), 1, r, Some(&mut s)).await;
            }
            core.settle().await.unwrap();
            *sh2.borrow_mut() = s;
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }

    // Kill the parity disk, swap in a spare with a fresh ALL-DIRTY log.
    rig.parity[0].kill();
    rig.core.fail_disk(DiskRef::Parity(0));
    let pc = pcover(&lens);
    let spare = SimDev::new(
        testkit::parity_dev_len(pc, REGION),
        substream(master, "spare"),
    );
    let spare_intent = SimDev::new(
        intent_dev_len(pc, REGION),
        substream(master, "spare-intent"),
    );
    let log = {
        let sp = spare_intent.clone();
        drive(&mut exe, async move { create_intent(&sp, pc, true).await })
    };
    rig.core
        .replace_parity_disk(0, spare.clone(), log)
        .expect("replace");
    let rig = SimRig {
        core: rig.core.clone(),
        data: rig.data.clone(),
        parity: vec![spare],
        intents: vec![spare_intent],
    };

    // Rebuild part-way (128 KiB of 256 KiB), then crash.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let p = core
                .parity_sync_step(4 * STEP)
                .await
                .expect("parity sync step");
            assert!(!p.progress.done);
            // The in-flight getter is a snapshot of the same report the
            // step returned.
            assert_eq!(core.parity_sync_report(), Some(p));
            let p = core
                .parity_sync_step(4 * STEP)
                .await
                .expect("parity sync step");
            assert!(!p.progress.done, "crash must land mid-rebuild");
        });
    }
    exe.clear_tasks();
    power_cut_all(&rig);

    // Reopen: the spare is now just "the parity disk". Its log reads back
    // all-dirty (create + mark were durable) — or, torn beyond both header
    // slots, is recreated all-dirty. Recovery recomputes every region.
    let core = {
        let (d, p, i, l) = (
            rig.data.clone(),
            rig.parity.clone(),
            rig.intents.clone(),
            lens.clone(),
        );
        drive(&mut exe, async move {
            let core = reopen_core(d, p, i, &l, 1).await;
            let report = core.recover().await.expect("recover");
            assert_eq!(
                report.progress.cursor, 4,
                "all-dirty spare log => full recovery: {report:?}"
            );
            core.settle().await.unwrap();
            core
        })
    };
    audit_parity(&rig, &lens, &[0]);
    {
        let (l, sh) = (lens.clone(), shadow.clone());
        drive(&mut exe, async move {
            verify_all(&core, &l, &sh).await;
        });
    }
}

/// recover_step-driven recovery is equivalent to one-shot recover(): same
/// final durable state, monotonic non-overlapping progress, and a live
/// recovery_report() snapshot equal to each step's return while stepping.
#[test]
fn recover_step_equals_one_shot() {
    let _seed = sim_test_seed("recover_step_equals_one_shot");
    let master = _seed.get();
    let lens = vec![4 * REGION, 3 * REGION];
    let mut exe = SimExecutor::from_seed(master);

    // Build two identical rigs (distinct substream namespaces) and dirty the
    // same three regions on each, then crash both identically.
    let rig_a = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params())
                .await
                .expect("rig built")
        })
    };
    let rig_b = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master ^ 0xb, &l, 2, params())
                .await
                .expect("rig built")
        })
    };
    for (tag, rig) in [("a", &rig_a), ("b", &rig_b)] {
        for region in [0u64, 1, 3] {
            let core = rig.core.clone();
            let tag = format!("eq-{tag}-{region}");
            drive(&mut exe, async move {
                write_lane(&core, master, &tag, 0, region, None).await;
            });
        }
    }
    exe.clear_tasks();
    for d in rig_a.data.iter().chain(&rig_a.parity).chain(&rig_a.intents) {
        d.power_cut_deterministic(|_| true); // keep-all: identical images
    }
    for d in rig_b.data.iter().chain(&rig_b.parity).chain(&rig_b.intents) {
        d.power_cut_deterministic(|_| true);
    }

    // Rig A: one-shot recover().
    let core_a = {
        let (d, p, i, l) = (
            rig_a.data.clone(),
            rig_a.parity.clone(),
            rig_a.intents.clone(),
            lens.clone(),
        );
        drive(&mut exe, async move { reopen_core(d, p, i, &l, 2).await })
    };
    let report_a = {
        let core = core_a.clone();
        drive(&mut exe, async move { core.recover().await.unwrap() })
    };

    // Rig B: step in increments of 1 region, checking monotonic progress and
    // the live cursor.
    let core_b = {
        let (d, p, i, l) = (
            rig_b.data.clone(),
            rig_b.parity.clone(),
            rig_b.intents.clone(),
            lens.clone(),
        );
        drive(&mut exe, async move { reopen_core(d, p, i, &l, 2).await })
    };
    let progress_b = {
        let core = core_b.clone();
        drive(&mut exe, async move {
            let mut last_done = 0u64;
            let mut steps = 0u32;
            loop {
                let p = core.recover_step(1).await.unwrap();
                assert!(p.progress.cursor >= last_done, "progress must be monotonic");
                if !p.progress.done {
                    // The in-flight getter is a snapshot of the same report
                    // the step returned.
                    let live = core.recovery_report().expect("in-flight report");
                    assert_eq!(live, p);
                }
                last_done = p.progress.cursor;
                steps += 1;
                assert!(steps < 100, "runaway stepping");
                if p.progress.done {
                    assert!(core.recovery_report().is_none(), "state cleared");
                    return p;
                }
            }
        })
    };

    assert_eq!(report_a.was_clean, progress_b.was_clean);
    assert!(!report_a.was_clean, "the crash left dirty regions");
    assert_eq!(report_a.progress.total, progress_b.progress.total);
    assert_eq!(report_a.bytes_rewritten, progress_b.bytes_rewritten);
    // Both converge to clean: a crashless reopen + recover reports clean.
    for (data, parity, intents) in [
        (
            rig_a.data.clone(),
            rig_a.parity.clone(),
            rig_a.intents.clone(),
        ),
        (
            rig_b.data.clone(),
            rig_b.parity.clone(),
            rig_b.intents.clone(),
        ),
    ] {
        let l = lens.clone();
        let clean = drive(&mut exe, async move {
            let core = reopen_core(data, parity, intents, &l, 2).await;
            core.recover().await.unwrap().was_clean
        });
        assert!(clean, "recovered array must reopen clean");
    }
}

/// Regression (#8.1A): if a data write succeeds and a parity write fails with
/// a *transient* IO error on an already-dirty region, `clear_idle` MUST NOT
/// flush the mismatched data+parity durable and clear that region's dirty bit
/// (which would open a permanent write hole across a power cut).
#[test]
fn clear_idle_after_transient_parity_write_error_preserves_dirty() {
    let _seed = sim_test_seed("clear_idle_after_transient_parity_write_error_preserves_dirty");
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

    // Baseline: settle clean, then dirty region 0 at tick 0 with a normal write
    // (at offset LANE so offset 0 stays baseline zeros). Because region 0 is
    // already dirty, the subsequent write below will skip `mark_regions_dirty`
    // and its very first write on parity[1] will be the parity-data write.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            core.settle().await.unwrap();
            let mut buf = AlignedBuf::new(LANE as usize);
            buf.as_mut_slice().fill(0x11);
            core.write(0, LANE, &buf)
                .await
                .expect("initial dirty write");
        });
    }
    assert_eq!(
        rig.core.dirty_region_union().ones().collect::<Vec<_>>(),
        vec![0]
    );

    // Arm a single transient write error on parity[1], then write non-zero data
    // to (vdev 0, off 0) in region 0: data[0] write succeeds, parity[0] write
    // succeeds, parity[1] write errors transiently (parity[1] stays Healthy).
    rig.parity[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    let new_pay = vec![0xA5u8; LANE as usize];
    {
        let core = rig.core.clone();
        let pay = new_pay.clone();
        drive(&mut exe, async move {
            let mut buf = AlignedBuf::new(pay.len());
            buf.as_mut_slice().copy_from_slice(&pay);
            let err = core
                .write(0, 0, &buf)
                .await
                .expect_err("transient parity write error must propagate");
            assert!(
                matches!(
                    err,
                    ferraid_core::array::ArrayError::Dev(ferraid_core::blockdev::DevError::Io {
                        transient: true,
                        ..
                    })
                ),
                "expected transient IO error, got {err:?}"
            );
        });
    }
    assert!(
        rig.core
            .health()
            .iter()
            .all(|(_, h)| *h == DiskHealth::Healthy),
        "transient error must not fail parity[1]"
    );

    // Advance well past dwell and run clear_idle: region 0 has an unsettled
    // parity divergence on parity[1], so it MUST stay dirty on disk.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let _ = core.clear_idle(DWELL * 2, DWELL).await.unwrap();
        });
    }

    // Power cut keeping all volatile writes (so data[0]'s new payload survives
    // alongside parity[1]'s stale parity), reopen, and recover.
    exe.clear_tasks();
    for d in rig.data.iter().chain(&rig.parity).chain(&rig.intents) {
        d.power_cut_deterministic(|_| true);
    }
    let core = {
        let (d, p, i, l) = (
            rig.data.clone(),
            rig.parity.clone(),
            rig.intents.clone(),
            lens.clone(),
        );
        drive(&mut exe, async move {
            let core = reopen_core(d, p, i, &l, 2).await;
            core.recover().await.expect("recover after transient error");
            core
        })
    };

    // Parity must match data on BOTH parity disks (no write hole on parity[1]).
    audit_parity(&rig, &lens, &[0, 1]);

    // Data at (0, 0) must be per-sector legal ({0x00 baseline, 0xA5 new}).
    let read_back = {
        let core = core.clone();
        drive(&mut exe, async move {
            let mut buf = MaybeFilled::new_unfilled(LANE as usize);
            core.read(0, 0, &mut buf).await.unwrap().as_slice().to_vec()
        })
    };
    for (s, sector) in read_back.chunks(512).enumerate() {
        assert!(
            sector.iter().all(|&b| b == 0x00) || sector == &new_pay[s * 512..(s + 1) * 512],
            "sector {s} holds illegal third value"
        );
    }
}

/// Regression (#17.4): `clear_idle(now_ticks, 0)` (zero dwell) racing a
/// concurrent write that completes AFTER `flush_all_writable()` MUST NOT clear
/// the region's dirty bit over unflushed volatile data/parity.
#[test]
fn clear_idle_zero_dwell_concurrent_write_preserves_dirty() {
    let _seed = sim_test_seed("clear_idle_zero_dwell_concurrent_write_preserves_dirty");
    let master = _seed.get();
    let lens = lens_2();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params())
                .await
                .expect("rig built")
        })
    };

    // Settle clean, then dirty region 0 so the racing write below takes the
    // fast path (no intent IO) and `clear_idle` sees region 0 as a candidate.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            core.settle().await.unwrap();
            write_lane(&core, master, "seed-r0", 0, 0, None).await;
        });
    }

    // Hold the racing write inside `data[0].write_at` while it holds region 0's
    // stripe lock, long enough for `clear_idle`'s `flush_all_writable()` to
    // finish BEFORE the write enters volatile cache.
    rig.data[0].push_fault(OpKind::Write, FaultAction::DelaySteps(12));

    let w_done: Rc<RefCell<Option<Result<(), String>>>> = Rc::new(RefCell::new(None));
    {
        let core = rig.core.clone();
        let w_done = w_done.clone();
        exe.spawn(async move {
            let mut buf = AlignedBuf::new(LANE as usize);
            buf.as_mut_slice().fill(0xCC);
            let res = core.write(0, LANE, &buf).await.map_err(|e| e.to_string());
            *w_done.borrow_mut() = Some(res);
        });
    }
    // Advance until writer holds the stripe lock and is stalled in data[0].write_at.
    for _ in 0..4 {
        exe.step();
    }
    assert!(
        w_done.borrow().is_none(),
        "racing write should still be delayed inside write_at"
    );

    // Spawn clear_idle with dwell == 0: its flush pass completes while the
    // write is still delayed, then it blocks on region 0's stripe lock until
    // the write lands in volatile cache and releases the lock.
    let c_done: Rc<RefCell<Option<Result<u64, String>>>> = Rc::new(RefCell::new(None));
    {
        let core = rig.core.clone();
        let c_done = c_done.clone();
        exe.spawn(async move {
            let res = core.clear_idle(DWELL, 0).await.map_err(|e| e.to_string());
            *c_done.borrow_mut() = Some(res);
        });
    }

    exe.run_until_stalled();
    w_done
        .borrow_mut()
        .take()
        .expect("racing write finished")
        .expect("racing write ok");
    c_done
        .borrow_mut()
        .take()
        .expect("clear_idle finished")
        .expect("clear_idle ok");

    // Torn power cut: `clear_dirty` flushed parity[0] (making the racing
    // write's new parity AND the cleared intent bit durable on parity[0]),
    // while data[0]'s post-flush volatile write was NEVER flushed. Drop
    // volatile sectors on all devices so data[0] reverts to baseline while
    // parity[0] retains the post-flush parity alongside a clean intent bit.
    exe.clear_tasks();
    rig.data[0].power_cut_deterministic(|_| false);
    rig.data[1].power_cut_deterministic(|_| false);
    rig.parity[0].power_cut_deterministic(|_| false);
    rig.intents[0].power_cut_deterministic(|_| false);

    // Reopen + recover: region 0 MUST still have been dirty so recovery closes
    // the torn write and leaves parity consistent.
    {
        let (d, p, i, l) = (
            rig.data.clone(),
            rig.parity.clone(),
            rig.intents.clone(),
            lens.clone(),
        );
        drive(&mut exe, async move {
            let core = reopen_core(d, p, i, &l, 1).await;
            core.recover().await.expect("recover");
        });
    }
    audit_parity(&rig, &lens, &[0]);
}

/// Regression (#8.1B & #17.3): neither `clear_idle` nor `settle` may clear
/// dirty intent bits or mark clean shutdown on a `Rebuilding` parity disk.
#[test]
fn clear_idle_and_settle_skip_rebuilding_parity() {
    let _seed = sim_test_seed("clear_idle_and_settle_skip_rebuilding_parity");
    for (tag, use_settle) in [("clear_idle", false), ("settle", true)] {
        let master = _seed.derived(u64::from(use_settle));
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

        // Non-zero durable baseline across all 4 regions, then settle clean.
        {
            let core = rig.core.clone();
            drive(&mut exe, async move {
                for r in 0..4u64 {
                    write_lane(&core, master, &format!("{tag}-0-{r}"), 0, r, None).await;
                    write_lane(&core, master, &format!("{tag}-1-{r}"), 1, r, None).await;
                }
                core.settle().await.unwrap();
            });
        }

        // Fail + kill parity[0], replace with fresh zeroed spare + ALL-DIRTY log.
        rig.parity[0].kill();
        rig.core.fail_disk(DiskRef::Parity(0));
        let pc = pcover(&lens);
        let spare = SimDev::new(
            testkit::parity_dev_len(pc, REGION),
            substream(master, &format!("sp-{tag}")),
        );
        let spare_intent = SimDev::new(
            intent_dev_len(pc, REGION),
            substream(master, &format!("sp-int-{tag}")),
        );
        let log = {
            let sp = spare_intent.clone();
            drive(&mut exe, async move { create_intent(&sp, pc, true).await })
        };
        rig.core
            .replace_parity_disk(0, spare.clone(), log)
            .expect("replace parity 0");
        let rig = SimRig {
            core: rig.core.clone(),
            data: rig.data.clone(),
            parity: vec![spare.clone(), rig.parity[1].clone()],
            intents: vec![spare_intent.clone(), rig.intents[1].clone()],
        };

        // Rebuild only region 0 (64 KiB); regions 1..3 remain zeros on spare.
        {
            let core = rig.core.clone();
            drive(&mut exe, async move {
                let p = core
                    .parity_sync_step(4 * STEP)
                    .await
                    .expect("partial parity sync step");
                assert!(!p.progress.done, "{tag}: must stop mid-rebuild");
                if use_settle {
                    core.settle().await.expect("settle mid-rebuild");
                } else {
                    let _ = core
                        .clear_idle(DWELL * 2, DWELL)
                        .await
                        .expect("clear_idle mid-rebuild");
                }
            });
        }

        // Inspect spare's on-disk intent log BEFORE reopen: un-rebuilt regions
        // 1..3 MUST still be dirty, and clean_shutdown MUST be false.
        {
            let sp = spare_intent.clone();
            drive(&mut exe, async move {
                let log = IntentLog::open(sp).await.expect("open spare intent log");
                assert!(
                    !log.was_clean_shutdown(),
                    "{tag}: rebuilding parity spare must NOT be marked clean_shutdown"
                );
                for r in 1..4u64 {
                    assert!(
                        log.is_dirty(r),
                        "{tag}: un-rebuilt region {r} on rebuilding parity spare must stay dirty"
                    );
                }
            });
        }

        // Power cut + reopen + recover: all un-rebuilt regions must be
        // reconstructed so the full parity audit on [0, 1] is green.
        exe.clear_tasks();
        power_cut_all(&rig);
        {
            let (d, p, i, l) = (
                rig.data.clone(),
                rig.parity.clone(),
                rig.intents.clone(),
                lens.clone(),
            );
            drive(&mut exe, async move {
                let core = reopen_core(d, p, i, &l, 2).await;
                core.recover().await.expect("recover mid-rebuild spare");
                core.settle().await.unwrap();
            });
        }
        audit_parity(&rig, &lens, &[0, 1]);
    }
}

/// Regression (#17.2): on P=2, a fatal IO error on parity[0]'s intent log
/// during `recover()`'s final settle must degrade parity[0] to `Failed` and
/// finish cleanly on parity[1], rather than aborting array recovery.
#[test]
fn recover_settle_degrades_on_fatal_parity_intent_error() {
    let _seed = sim_test_seed("recover_settle_degrades_on_fatal_parity_intent_error");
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

    // Settle baseline, then write & flush ONE dirty region (region 0 = 64 KiB)
    // without settling so recovery must recompute region 0 and then settle logs.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            core.settle().await.unwrap();
            write_lane(&core, master, "dirty-r0", 0, 0, None).await;
            core.flush(0).await.unwrap();
        });
    }
    exe.clear_tasks();
    for d in rig.data.iter().chain(&rig.parity).chain(&rig.intents) {
        d.power_cut_deterministic(|_| true);
    }

    let core = {
        let (d, p, i, l) = (
            rig.data.clone(),
            rig.parity.clone(),
            rig.intents.clone(),
            lens.clone(),
        );
        drive(&mut exe, async move { reopen_core(d, p, i, &l, 2).await })
    };

    // Fail writes on parity[0]'s intent log (targeting `clear_dirty` /
    // `set_clean_shutdown` inside `settle_parity_logs`) with a fatal EIO.
    rig.intents[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });

    let report = {
        let core = core.clone();
        drive(&mut exe, async move {
            core.recover()
                .await
                .expect("recover must degrade parity[0] on fatal intent-settle EIO and complete on parity[1]")
        })
    };
    assert!(report.progress.done);

    let health = core.health();
    assert!(
        health.contains(&(DiskRef::Parity(0), DiskHealth::Failed)),
        "parity[0] must be marked Failed after fatal intent-settle EIO: {health:?}"
    );
    assert!(
        health.contains(&(DiskRef::Parity(1), DiskHealth::Healthy)),
        "parity[1] must remain Healthy: {health:?}"
    );

    // Surviving parity[1] must be consistent and cleanly settled on disk.
    audit_parity(&rig, &lens, &[1]);
    {
        let i1 = rig.intents[1].clone();
        drive(&mut exe, async move {
            let log = IntentLog::open(i1)
                .await
                .expect("open parity[1] intent log");
            assert!(log.dirty_regions().is_empty());
            assert!(log.was_clean_shutdown());
        });
    }
}

#[test]
fn settle_and_clear_idle_handle_fatal_and_transient_intent_errors() {
    let _seed = sim_test_seed("settle_and_clear_idle_handle_fatal_and_transient_intent_errors");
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

    // Dirty region 0 and verify transient clear_dirty error in clear_idle propagates.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            write_lane(&core, master, "ci-r0", 0, 0, None).await;
        });
    }
    rig.intents[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: true });
    {
        let core = rig.core.clone();
        let err = drive(&mut exe, async move { core.clear_idle(DWELL, DWELL).await }).unwrap_err();
        assert!(
            matches!(err, ArrayError::Intent(IntentError::Dev(e)) if !e.is_fatal()),
            "expected transient IntentError::Dev from clear_idle: {err:?}"
        );
    }
    assert!(
        rig.core
            .health()
            .contains(&(DiskRef::Parity(0), DiskHealth::Healthy))
    );

    // Transient clear_dirty error in settle also propagates without failing parity[0].
    {
        let core = rig.core.clone();
        let err = drive(&mut exe, async move { core.settle().await }).unwrap_err();
        assert!(
            matches!(err, ArrayError::Intent(IntentError::Dev(e)) if !e.is_fatal()),
            "expected transient IntentError::Dev from settle clear_dirty: {err:?}"
        );
    }
    assert!(
        rig.core
            .health()
            .contains(&(DiskRef::Parity(0), DiskHealth::Healthy))
    );

    // Clear dirty bits via clear_idle (leaving clean_shutdown == false), then test
    // transient and fatal set_clean_shutdown errors in settle().
    rig.intents[0].clear_faults();
    {
        let core = rig.core.clone();
        let cleared = drive(&mut exe, async move {
            core.clear_idle(DWELL * 2, DWELL).await.unwrap()
        });
        assert_eq!(cleared, 1);
    }
    rig.intents[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: true });
    {
        let core = rig.core.clone();
        let err = drive(&mut exe, async move { core.settle().await }).unwrap_err();
        assert!(
            matches!(err, ArrayError::Intent(IntentError::Dev(e)) if !e.is_fatal()),
            "expected transient IntentError::Dev from settle set_clean_shutdown: {err:?}"
        );
    }
    assert!(
        rig.core
            .health()
            .contains(&(DiskRef::Parity(0), DiskHealth::Healthy))
    );

    // Fatal set_clean_shutdown degrades parity[0] and succeeds on parity[1].
    rig.intents[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    {
        let core = rig.core.clone();
        drive(&mut exe, async move { core.settle().await }).unwrap();
    }
    let health = rig.core.health();
    assert!(health.contains(&(DiskRef::Parity(0), DiskHealth::Failed)));
    assert!(health.contains(&(DiskRef::Parity(1), DiskHealth::Healthy)));
    {
        let i1 = rig.intents[1].clone();
        drive(&mut exe, async move {
            assert!(IntentLog::open(i1).await.unwrap().was_clean_shutdown());
        });
    }

    // Fatal clear_dirty inside clear_idle degrades parity[0] and clears parity[1].
    let mut exe2 = SimExecutor::from_seed(master ^ 0x55);
    let rig2 = {
        let l = lens.clone();
        drive(&mut exe2, async move {
            SimRig::build(master ^ 0x55, &l, 2, params())
                .await
                .expect("rig2 built")
        })
    };
    {
        let core = rig2.core.clone();
        drive(&mut exe2, async move {
            write_lane(&core, master ^ 0x55, "ci-fatal-r0", 0, 0, None).await;
        });
    }
    rig2.intents[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    let cleared = {
        let core = rig2.core.clone();
        drive(&mut exe2, async move {
            core.clear_idle(DWELL, DWELL).await.unwrap()
        })
    };
    assert_eq!(cleared, 1);
    let health2 = rig2.core.health();
    assert!(health2.contains(&(DiskRef::Parity(0), DiskHealth::Failed)));
    assert!(health2.contains(&(DiskRef::Parity(1), DiskHealth::Healthy)));
    assert!(rig2.core.dirty_region_union().is_empty());
}
