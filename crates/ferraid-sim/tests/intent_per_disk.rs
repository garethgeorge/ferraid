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

use ferraid_common::array::ArrayCore;
use ferraid_common::blockdev::{AlignedBuf, BlockDev};
use ferraid_common::disk_ref::DiskRef;
use ferraid_common::intent::IntentLog;
use ferraid_common::meta_region::MetaGeometry;
use ferraid_sim::testkit::{self, RigParams, SimRig, Wdev, drive, power_cut_all, small_meta};
use ferraid_sim::{SimDev, SimExecutor, substream};
use rand::Rng;

const GRANULE: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const LANE: u64 = 4096;
/// Logical dwell (ticks are test-chosen; no wall clock anywhere).
const DWELL: u64 = 1_000;
const UUID: [u8; 16] = [0x2D; 16];

fn params() -> RigParams {
    RigParams::new(GRANULE, REGION, UUID)
}

fn pcover(data_lens: &[u64]) -> u64 {
    testkit::pcover(data_lens, GRANULE)
}

fn parity_dev_len(pcover: u64) -> u64 {
    testkit::parity_dev_len(pcover, REGION)
}

/// The parity-data member view of one parity SimDev.
fn parity_member(dev: &SimDev) -> Wdev {
    testkit::parity_member(dev, REGION).unwrap()
}

/// A fresh intent log on `dev`'s tail window, optionally all-dirty (the
/// parity-spare path).
async fn create_intent(dev: &SimDev, pc: u64, all_dirty: bool) -> IntentLog<Wdev> {
    testkit::create_intent(dev, REGION, pc, UUID, all_dirty)
        .await
        .unwrap()
}

/// Reassemble from (possibly post-crash) devices, reopening each parity
/// disk's own log.
async fn reopen_core(
    data: Vec<SimDev>,
    parity: Vec<SimDev>,
    data_lens: &[u64],
    n_parity: u32,
) -> Rc<ArrayCore<Wdev>> {
    SimRig::reopen(data, parity, data_lens, n_parity, params())
        .await
        .unwrap()
        .core
}

/// Write one `LANE`-byte lane at the start of `region` on `vdev`, updating
/// `shadow` if given. Payload derived via a substream of `master`.
async fn write_lane(
    core: &ArrayCore<Wdev>,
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
async fn verify_all(core: &ArrayCore<Wdev>, data_lens: &[u64], shadow: &[Vec<u8>]) {
    testkit::verify_all(core, data_lens, shadow, GRANULE)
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
        GRANULE,
        Some(live),
    )
    .expect("parity codeword consistency");
}

fn lens_2() -> Vec<u64> {
    vec![256 * 1024, 248 * 1024] // pcover = 256 KiB = 4 regions, 16 granules
}

// ---------------------------------------------------------------------------

/// Dwell semantics: a dirty region clears only once it has been write-idle
/// for the full dwell; the clear is durable (survives crash + reopen +
/// recover with zero regions recovered); a later write re-dirties it.
#[test]
fn dwell_clear_semantics() {
    let master = 0x001d_3a01;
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
        let (d, p, l) = (rig.data.clone(), rig.parity.clone(), lens.clone());
        drive(&mut exe, async move {
            let core = reopen_core(d, p, &l, 1).await;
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
    let master = 0x001d_3a02;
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
    let master = 0x001d_3a03;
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
        let p0 = rig.parity[0].clone();
        drive(&mut exe, async move {
            let geom = MetaGeometry::parity(p0.len_bytes(), REGION, small_meta()).unwrap();
            let log = IntentLog::open(geom.intent_window(p0.clone()).unwrap())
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
        let (d, p, l) = (rig.data.clone(), rig.parity.clone(), lens.clone());
        drive(&mut exe, async move {
            let core = reopen_core(d, p, &l, 2).await;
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
        let spare = SimDev::new(parity_dev_len(pc), substream(master, "spare"));
        let log = {
            let sp = spare.clone();
            drive(&mut exe, async move { create_intent(&sp, pc, true).await })
        };
        core.replace_disk(DiskRef::Parity(0), parity_member(&spare), Some(log))
            .expect("replace parity 0");
        let mut parity = rig.parity.clone();
        parity[0] = spare;
        SimRig {
            core: core.clone(),
            data: rig.data.clone(),
            parity,
        }
    };
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            loop {
                let p = core.rebuild_step(4).await.expect("rebuild step");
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
    let master = 0x001d_3a04;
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
    let master = 0x001d_3a05;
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
    let spare = SimDev::new(parity_dev_len(pc), substream(master, "spare"));
    let log = {
        let sp = spare.clone();
        drive(&mut exe, async move { create_intent(&sp, pc, true).await })
    };
    rig.core
        .replace_disk(DiskRef::Parity(0), parity_member(&spare), Some(log))
        .expect("replace");
    let rig = SimRig {
        core: rig.core.clone(),
        data: rig.data.clone(),
        parity: vec![spare],
    };

    // Rebuild part-way (8 of 16 granules), then crash.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let p = core.rebuild_step(4).await.expect("rebuild step");
            assert!(!p.progress.done);
            // The in-flight getter is a snapshot of the same report the
            // step returned.
            assert_eq!(core.rebuild_report(), Some(p));
            let p = core.rebuild_step(4).await.expect("rebuild step");
            assert!(!p.progress.done, "crash must land mid-rebuild");
        });
    }
    exe.clear_tasks();
    power_cut_all(&rig);

    // Reopen: the spare is now just "the parity disk". Its log reads back
    // all-dirty (create + mark were durable) — or, torn beyond both header
    // slots, is recreated all-dirty. Recovery recomputes every region.
    let core = {
        let (d, p, l) = (rig.data.clone(), rig.parity.clone(), lens.clone());
        drive(&mut exe, async move {
            let core = reopen_core(d, p, &l, 1).await;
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
    let master = 0x57e9_0001u64;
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
    for d in rig_a.data.iter().chain(&rig_a.parity) {
        d.power_cut_deterministic(|_| true); // keep-all: identical images
    }
    for d in rig_b.data.iter().chain(&rig_b.parity) {
        d.power_cut_deterministic(|_| true);
    }

    // Rig A: one-shot recover().
    let core_a = {
        let (d, p, l) = (rig_a.data.clone(), rig_a.parity.clone(), lens.clone());
        drive(&mut exe, async move { reopen_core(d, p, &l, 2).await })
    };
    let report_a = {
        let core = core_a.clone();
        drive(&mut exe, async move { core.recover().await.unwrap() })
    };

    // Rig B: step in increments of 1 region, checking monotonic progress and
    // the live cursor.
    let core_b = {
        let (d, p, l) = (rig_b.data.clone(), rig_b.parity.clone(), lens.clone());
        drive(&mut exe, async move { reopen_core(d, p, &l, 2).await })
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
    assert_eq!(report_a.granules_rewritten, progress_b.granules_rewritten);
    // Both converge to clean: a crashless reopen + recover reports clean.
    for (data, parity) in [
        (rig_a.data.clone(), rig_a.parity.clone()),
        (rig_b.data.clone(), rig_b.parity.clone()),
    ] {
        let l = lens.clone();
        let clean = drive(&mut exe, async move {
            let core = reopen_core(data, parity, &l, 2).await;
            core.recover().await.unwrap().was_clean
        });
        assert!(clean, "recovered array must reopen clean");
    }
}
