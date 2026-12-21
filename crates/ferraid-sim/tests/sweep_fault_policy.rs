//! Fault policy of the three background sweeps (rebuild, recovery, scrub):
//! a fatal device error must mark the offending disk Failed at the
//! `ManagedDisk` level (not just at guest-path call sites), and each sweep
//! applies its documented policy on top:
//!
//! - rebuild: a fatal write on the SPARE fails the spare, the step errors,
//!   the dead rebuild state is dropped, and a fresh `replace_disk` with a
//!   new spare succeeds and completes.
//! - recovery: a fatal error on one PARITY disk degrades and continues —
//!   the disk ends Failed, recovery COMPLETES on the survivors, and the
//!   surviving parity remains codeword-consistent (one flaky parity disk
//!   must never wedge array start).
//! - scrub: a fatal error fails the disk and aborts the scrub with an
//!   error; the healthy-array gate then refuses further steps.
//!
//! Faults are injected with `SimDev`'s `push_fault`/`set_fault_all`
//! (`ErrIo { transient: false }` == a fatal media error).

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::disk_ref::DiskRef;
use ferraid_sim::testkit::{self, RigParams, SimRig, drive};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;

const GRANULE: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const LANE: u64 = 4096;
const UUID: [u8; 16] = [7u8; 16];

fn params() -> RigParams {
    RigParams::new(GRANULE, REGION, UUID)
}

fn granules(len: u64) -> u64 {
    testkit::granules(len, GRANULE)
}

async fn build_rig(master: u64, data_lens: &[u64], n_parity: u32) -> SimRig {
    SimRig::build(master, data_lens, n_parity, params())
        .await
        .expect("rig built")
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
        let gc = granules(data_lens[v]);
        let g = rng.random_range(0..gc);
        let off = g * GRANULE;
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
    testkit::verify_all(core, data_lens, shadow, GRANULE)
        .await
        .expect("read-back matches shadow");
}

/// Parity codeword audit against durable snapshots, restricted to the parity
/// members in `check_parity` (survivor-only audits pass their live indices).
fn audit_survivors(rig: &SimRig, data_lens: &[u64], n_parity: u32, check_parity: &[usize]) {
    testkit::check_parity(
        &rig.data,
        &rig.parity,
        data_lens,
        n_parity,
        GRANULE,
        Some(check_parity),
    )
    .expect("parity codeword consistency");
}

fn lens_3() -> Vec<u64> {
    vec![256 * 1024, 256 * 1024, 248 * 1024]
}

/// A fatal write error on the spare mid-rebuild fails the SPARE (not just
/// the request), the step surfaces the error, the dead rebuild state is
/// dropped, and a second `replace_disk` with a fresh spare succeeds and the
/// rebuild then completes with correct contents.
#[test]
fn rebuild_spare_fatal_fails_spare_and_fresh_replace_succeeds() {
    let _seed = sim_test_seed("rebuild_spare_fatal_fails_spare_and_fresh_replace_succeeds");
    let master = _seed.get();
    let lens = lens_3();
    let target = DiskRef::Data(1);
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move { build_rig(master, &l, 2).await })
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

    // Kill + administratively fail the target, swap in spare 1.
    rig.data[1].kill();
    rig.core.fail_disk(target);
    let spare1 = SimDev::new(lens[1], substream(master, "spare1"));
    rig.core
        .replace_disk(target, spare1.clone(), None)
        .expect("first replace");

    // The spare's very first rebuild write dies with a fatal media error.
    spare1.push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let err = core.rebuild_step(4).await;
            assert!(err.is_err(), "rebuild step must surface the fatal error");
        });
    }
    // The spare marked itself Failed (re-enabling replace)...
    let health = rig.core.health();
    let (_, h) = health.iter().find(|(d, _)| *d == target).unwrap();
    assert_eq!(*h, DiskHealth::Failed, "spare must end Failed");
    // ...and the dead rebuild state is gone.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let err = core.rebuild_step(1).await;
            assert!(
                matches!(err, Err(ArrayError::Geometry(_))),
                "stale rebuild state must be dropped: {err:?}"
            );
        });
    }

    // A second replace with a fresh spare starts cleanly and completes.
    let spare2 = SimDev::new(lens[1], substream(master, "spare2"));
    rig.core
        .replace_disk(target, spare2.clone(), None)
        .expect("second replace with a fresh spare must succeed");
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
    assert!(
        rig.core
            .health()
            .iter()
            .all(|(_, h)| *h == DiskHealth::Healthy)
    );
    // Two genuine failure events: the original disk and spare 1.
    assert_eq!(rig.core.stats().disks_failed, 2, "no double-counting");

    // Contents and parity are fully restored on spare 2.
    let rig = SimRig {
        core: rig.core.clone(),
        data: {
            let mut d = rig.data.clone();
            d[1] = spare2.clone();
            d
        },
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
    audit_survivors(&rig, &lens, 2, &[0, 1]);
}

/// A fatal error on ONE parity disk mid-recovery degrades and continues:
/// the disk ends Failed, recovery completes on the remaining members, the
/// dirty bits clear, and the surviving parity disk stays codeword-consistent.
#[test]
fn recovery_survives_parity_disk_failure() {
    let _seed = sim_test_seed("recovery_survives_parity_disk_failure");
    let master = _seed.get();
    let lens = lens_3();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move { build_rig(master, &l, 2).await })
    };
    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    // Seed writes and flush them durable WITHOUT settling: the touched
    // regions stay dirty, exactly the post-crash recovery work list.
    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
        let sh2 = sh.clone();
        drive(&mut exe, async move {
            let mut s = sh2.take();
            seed_writes(&core, master, &l, &mut s, 30).await;
            for v in 0..l.len() {
                core.flush(v).await.unwrap();
            }
            *sh2.borrow_mut() = s;
        });
        shadow = Rc::try_unwrap(sh).unwrap().into_inner();
    }
    assert!(
        !rig.core.dirty_region_union().is_empty(),
        "test needs dirty regions for recovery to chew on"
    );

    // Every write to parity 0 now dies fatally. If recovery failed to skip
    // the disk after the first fatal error, the sticky fault would error
    // every later granule too — completing at all proves the skip.
    rig.parity[0].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });

    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let report = core.recover().await.expect(
                "recovery must degrade-and-continue past a fatal parity-disk error, not abort",
            );
            assert!(!report.was_clean);
            assert!(report.progress.cursor > 0);
        });
    }

    // The flaky disk ended Failed; everything else stayed healthy.
    for (d, h) in rig.core.health() {
        let expect = if d == DiskRef::Parity(0) {
            DiskHealth::Failed
        } else {
            DiskHealth::Healthy
        };
        assert_eq!(h, expect, "unexpected health for {d:?}");
    }
    assert_eq!(
        rig.core.stats().disks_failed,
        1,
        "exactly one failure event"
    );
    // The IO error itself is counted, distinct from the health edge.
    assert!(
        rig.core.stats().write_errors >= 1,
        "fatal parity write must bump the write-error counter: {:?}",
        rig.core.stats()
    );
    // Recovery completed: the surviving log's bits are clear.
    assert!(
        rig.core.dirty_region_union().is_empty(),
        "survivor logs must be settled after recovery"
    );

    // Survivor parity audit: parity 1 must be codeword-consistent with the
    // (durable) data everywhere; parity 0 is dead and exempt.
    audit_survivors(&rig, &lens, 2, &[1]);

    // And the array still serves correct reads afterwards.
    {
        let core = rig.core.clone();
        let l = lens.clone();
        let sh = shadow.clone();
        drive(&mut exe, async move {
            verify_all(&core, &l, &sh).await;
        });
    }
}

/// A fatal read error mid-scrub fails the disk (self-marked) and aborts the
/// scrub with an error; the healthy-array gate then refuses further steps.
#[test]
fn scrub_fatal_error_fails_disk_and_aborts() {
    let _seed = sim_test_seed("scrub_fatal_error_fails_disk_and_aborts");
    let master = _seed.get();
    let lens = lens_3();
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move { build_rig(master, &l, 2).await })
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

    // The first scrub read on data disk 0 dies with a fatal media error.
    rig.data[0].push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let err = core.scrub_step(8).await;
            assert!(err.is_err(), "scrub must abort on a fatal error");
        });
    }
    let health = rig.core.health();
    let (_, h) = health.iter().find(|(d, _)| *d == DiskRef::Data(0)).unwrap();
    assert_eq!(*h, DiskHealth::Failed, "disk must end Failed");
    assert_eq!(rig.core.stats().disks_failed, 1);
    // The IO error itself is counted, distinct from the health edge.
    assert!(
        rig.core.stats().read_errors >= 1,
        "fatal read must bump the read-error counter: {:?}",
        rig.core.stats()
    );

    // Degraded now: the healthy-array gate refuses further scrub steps.
    {
        let core = rig.core.clone();
        drive(&mut exe, async move {
            let err = core.scrub_step(1).await;
            assert!(
                matches!(err, Err(ArrayError::Geometry(_))),
                "degraded array must refuse scrub: {err:?}"
            );
        });
    }
}
