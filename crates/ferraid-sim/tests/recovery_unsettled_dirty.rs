//! Multi-reboot simulation tests for P0-1 (`RegionDirtyTracker`, positive
//! `RecoverState::recovered_clean` allowlist, and `settle_recovered_parity_logs`):
//!
//! - When crash recovery runs beyond parity tolerance (> P absent data disks),
//!   unrecoverable regions MUST stay dirty in the on-disk intent log, MUST keep
//!   `!was_clean_shutdown()`, and MUST remain pinned unsettled across subsequent
//!   `clear_idle` and `settle` calls.
//! - When missing disk(s) return on the next boot (bringing the array back
//!   within parity tolerance or fully healthy), recovery MUST run again (not
//!   take the clean-shutdown fast path), recompute parity from ground-truth
//!   data, heal the torn write hole, clear the dirty bits, and record clean
//!   shutdown.
//! - On a ragged array with mixed unrecoverable and recoverable regions in the
//!   same recovery pass, ONLY regions in the positive `recovered_clean`
//!   allowlist have their dirty bits cleared; unrecoverable regions stay dirty
//!   and keep `!was_clean_shutdown()` until missing disks return.

use std::rc::Rc;

use ferraid_core::array::{ArrayCore, DataMemberInit, ParityMemberInit};
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::IntentLog;
use ferraid_core::layout::ArrayLayout;
use ferraid_core::parity::{DataSlot, ParityKind};
use ferraid_sim::testkit::{RigParams, SimRig, check_parity, drive, max_io_align, power_cut_all};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;

const GRANULE: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const UUID: [u8; 16] = [0x91; 16];

fn params() -> RigParams {
    RigParams::new(GRANULE, REGION, UUID)
}

fn payload(master: u64, tag: u64, len: usize) -> Vec<u8> {
    let mut rng = substream(master, &format!("pay-{tag}"));
    (0..len).map(|_| rng.random()).collect()
}

async fn write_at(core: &ArrayCore<SimDev>, vdev: usize, off: u64, data: &[u8]) {
    let mut buf = AlignedBuf::new(data.len());
    buf.as_mut_slice().copy_from_slice(data);
    core.write(vdev, off, &buf).await.expect("write");
}

async fn open_with_absent_data(
    data: &[SimDev],
    parity: &[SimDev],
    intents: &[SimDev],
    data_lens: &[u64],
    absent_data: &[usize],
) -> Rc<ArrayCore<SimDev>> {
    let n_data = data.len();
    let n_parity = parity.len();
    let layout = ArrayLayout::new(GRANULE, REGION, n_data as u32, n_parity as u32).unwrap();
    let data_inits: Vec<DataMemberInit<SimDev>> = data
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let slot = DataSlot::new(i as u8).unwrap();
            if absent_data.contains(&i) {
                DataMemberInit::Absent {
                    slot,
                    len_bytes: data_lens[i],
                    io_align: d.io_align(),
                }
            } else {
                DataMemberInit::Healthy {
                    slot,
                    dev: d.clone(),
                }
            }
        })
        .collect();
    let mut parity_inits = Vec::with_capacity(n_parity);
    for (j, (pdev, idev)) in parity.iter().zip(intents.iter()).enumerate() {
        let log = IntentLog::open(idev.clone())
            .await
            .expect("open intent log");
        parity_inits.push(ParityMemberInit::Healthy {
            kind: ParityKind::try_from(j as u8).unwrap(),
            dev: pdev.clone(),
            intent: log,
        });
    }
    let io_align = max_io_align(&data_inits, &parity_inits);
    ArrayCore::new(layout, io_align, data_inits, parity_inits).expect("assemble core")
}

#[test]
fn beyond_tolerance_recovery_preserves_dirty_and_recomputes_on_disk_return() {
    // 3 data + 1 parity, 2 regions (128 KiB per disk).
    let _seed =
        sim_test_seed("beyond_tolerance_recovery_preserves_dirty_and_recomputes_on_disk_return");
    let master = _seed.get();
    let lens = vec![128 * 1024, 128 * 1024, 128 * 1024];
    let mut exe = SimExecutor::from_seed(master);

    // Boot 0: create healthy array, establish known consistent baseline, then
    // induce a real torn write-hole in region 0 (data[0] flushed, parity[0] NOT
    // flushed before power cut).
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params()).await.expect("rig")
        })
    };

    let p0_old = payload(master, 0, GRANULE as usize);
    let p0_new = payload(master, 10, GRANULE as usize);
    let p1 = payload(master, 1, GRANULE as usize);
    let p2 = payload(master, 2, GRANULE as usize);
    let p2_r1 = payload(master, 21, GRANULE as usize);

    {
        let core = rig.core.clone();
        let d0 = rig.data[0].clone();
        let (p0_old, p0_new, p1, p2, p2_r1) = (
            p0_old.clone(),
            p0_new.clone(),
            p1.clone(),
            p2.clone(),
            p2_r1.clone(),
        );
        drive(&mut exe, async move {
            core.settle().await.unwrap();
            write_at(&core, 0, 0, &p0_old).await;
            write_at(&core, 1, 0, &p1).await;
            write_at(&core, 2, 0, &p2).await;
            write_at(&core, 2, REGION, &p2_r1).await;
            core.settle().await.unwrap();

            // Write new data to Data(0) in region 0: intent marks region 0 dirty
            // durably, then only Data(0) flushes before power loss — parity[0]
            // loses its update (a genuine torn write hole in region 0).
            write_at(&core, 0, 0, &p0_new).await;
            d0.flush().await.unwrap();
        });
    }
    power_cut_all(&rig);
    assert!(
        check_parity(&rig.data, &rig.parity, &lens, 1, GRANULE, None).is_err(),
        "precondition: parity must be inconsistent with durable data after torn write"
    );

    // Boot 1: start degraded beyond tolerance (Data(0) and Data(1) both absent
    // with P=1). Recovery must complete without wedging, leave region 0 dirty
    // on disk AND `!was_clean_shutdown()`, and resist clear_idle + settle.
    {
        let data = rig.data.clone();
        let parity = rig.parity.clone();
        let intents = rig.intents.clone();
        let l = lens.clone();
        let p2 = p2.clone();
        let p2_r1 = p2_r1.clone();
        drive(&mut exe, async move {
            let core1 = open_with_absent_data(&data, &parity, &intents, &l, &[0, 1]).await;
            let rep1 = core1.recover().await.expect("degraded recover completes");
            assert!(rep1.progress.done);
            assert!(!rep1.was_clean);
            assert!(
                rep1.unrecoverable_granules > 0,
                "two absent data disks past P=1 must leave unrecoverable granules: {rep1:?}"
            );
            assert!(
                core1.dirty_region_union().get(0),
                "unrecoverable region 0 must remain dirty in memory"
            );

            // Durable intent log on disk must STILL have region 0 dirty and
            // clean_shutdown == false.
            let log_after_rec = IntentLog::open(intents[0].clone()).await.unwrap();
            assert!(
                log_after_rec.is_dirty(0),
                "unrecoverable region 0 must remain dirty on disk after recovery"
            );
            assert!(
                !log_after_rec.was_clean_shutdown(),
                "clean_shutdown must stay false after unrecoverable recovery"
            );

            // Subsequent clear_idle and clean settle while still degraded must
            // NOT clear pinned unrecoverable region 0 or claim clean shutdown.
            assert_eq!(core1.clear_idle(1_000_000, 0).await.unwrap(), 0);
            core1.settle().await.unwrap();
            let log_after_settle = IntentLog::open(intents[0].clone()).await.unwrap();
            assert!(
                log_after_settle.is_dirty(0),
                "settle must not clear pinned unrecoverable region 0"
            );
            assert!(
                !log_after_settle.was_clean_shutdown(),
                "settle must not record clean shutdown while region 0 is unsettled"
            );

            // Surviving Data(2) continues serving its own intact bytes.
            let mut b2 = AlignedBuf::new(GRANULE as usize);
            core1.read(2, 0, &mut b2).await.unwrap();
            assert_eq!(b2.as_slice(), &p2[..]);
            core1.read(2, REGION, &mut b2).await.unwrap();
            assert_eq!(b2.as_slice(), &p2_r1[..]);
        });
    }
    power_cut_all(&rig);

    // Boot 2: missing disks return! Recovery MUST run (not fast-path clean),
    // recompute region 0 parity from ground-truth data (including `p0_new`),
    // clear region 0, and record clean shutdown.
    {
        let data = rig.data.clone();
        let parity = rig.parity.clone();
        let intents = rig.intents.clone();
        let l = lens.clone();
        let p0_new = p0_new.clone();
        drive(&mut exe, async move {
            let log_before_boot2 = IntentLog::open(intents[0].clone()).await.unwrap();
            assert!(log_before_boot2.is_dirty(0));
            assert!(!log_before_boot2.was_clean_shutdown());

            let core2 = open_with_absent_data(&data, &parity, &intents, &l, &[]).await;
            let rep2 = core2.recover().await.expect("recovery on disk return");
            assert!(rep2.progress.done);
            assert!(
                !rep2.was_clean,
                "boot 2 must run recovery rather than taking clean fast path"
            );
            assert_eq!(rep2.unrecoverable_granules, 0);
            assert!(
                rep2.granules_rewritten > 0,
                "boot 2 recovery must rewrite region 0 parity: {rep2:?}"
            );
            assert!(core2.dirty_region_union().is_empty());

            let log_after_boot2 = IntentLog::open(intents[0].clone()).await.unwrap();
            assert!(log_after_boot2.dirty_regions().is_empty());
            assert!(log_after_boot2.was_clean_shutdown());

            // Verify zero parity mismatches and accurate degraded reconstruction.
            let ver = core2.verify_step(1000).await.unwrap();
            assert!(ver.progress.done);
            assert_eq!(ver.mismatched_granules, 0);

            core2.fail_disk(DiskRef::Data(0));
            let mut rebuilt0 = AlignedBuf::new(GRANULE as usize);
            core2.read(0, 0, &mut rebuilt0).await.unwrap();
            assert_eq!(
                rebuilt0.as_slice(),
                &p0_new[..],
                "recomputed parity must reconstruct the post-crash p0_new payload"
            );
        });
    }

    check_parity(&rig.data, &rig.parity, &lens, 1, GRANULE, None)
        .expect("durable parity must match all data disks after boot 2 recovery");
}

#[test]
fn beyond_tolerance_partial_ragged_recovery_clears_only_recovered_clean_regions() {
    // Ragged 3 data + 1 parity:
    //   Data(0): 64 KiB (region 0 only)
    //   Data(1): 64 KiB (region 0 only)
    //   Data(2): 128 KiB (regions 0 and 1)
    // With Data(0) and Data(1) absent (past P=1), region 0 is unrecoverable,
    // while region 1 is covered solely by healthy Data(2) (zero-extended for
    // Data(0) and Data(1)) and IS recoverable.
    let _seed = sim_test_seed(
        "beyond_tolerance_partial_ragged_recovery_clears_only_recovered_clean_regions",
    );
    let master = _seed.get();
    let lens = vec![64 * 1024, 64 * 1024, 128 * 1024];
    let mut exe = SimExecutor::from_seed(master);

    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params()).await.expect("rig")
        })
    };

    let p0 = payload(master, 0, GRANULE as usize);
    let p1 = payload(master, 1, GRANULE as usize);
    let p2_r0 = payload(master, 20, GRANULE as usize);
    let p2_r1 = payload(master, 21, GRANULE as usize);
    let p0_torn = payload(master, 30, GRANULE as usize);
    let p2_r1_torn = payload(master, 31, GRANULE as usize);

    {
        let core = rig.core.clone();
        let d0 = rig.data[0].clone();
        let d2 = rig.data[2].clone();
        let (p0, p1, p2_r0, p2_r1, p0_torn, p2_r1_torn) = (
            p0.clone(),
            p1.clone(),
            p2_r0.clone(),
            p2_r1.clone(),
            p0_torn.clone(),
            p2_r1_torn.clone(),
        );
        drive(&mut exe, async move {
            core.settle().await.unwrap();
            write_at(&core, 0, 0, &p0).await;
            write_at(&core, 1, 0, &p1).await;
            write_at(&core, 2, 0, &p2_r0).await;
            write_at(&core, 2, REGION, &p2_r1).await;
            core.settle().await.unwrap();

            // Tear BOTH region 0 and region 1 (data flushed, parity lost).
            write_at(&core, 0, 0, &p0_torn).await;
            write_at(&core, 2, REGION, &p2_r1_torn).await;
            d0.flush().await.unwrap();
            d2.flush().await.unwrap();
        });
    }
    power_cut_all(&rig);

    // Boot 1: Data(0) & Data(1) absent. Region 0 must stay dirty; region 1 MUST
    // be recomputed and cleared (positive `recovered_clean` allowlist), while
    // `clean_shutdown` remains false.
    {
        let data = rig.data.clone();
        let parity = rig.parity.clone();
        let intents = rig.intents.clone();
        let l = lens.clone();
        drive(&mut exe, async move {
            let core1 = open_with_absent_data(&data, &parity, &intents, &l, &[0, 1]).await;
            let rep1 = core1.recover().await.unwrap();
            assert!(rep1.progress.done);
            assert!(!rep1.was_clean);
            assert_eq!(rep1.unrecoverable_granules, REGION / GRANULE);
            assert_eq!(rep1.granules_rewritten, REGION / GRANULE);

            let log = IntentLog::open(intents[0].clone()).await.unwrap();
            assert!(log.is_dirty(0), "unrecoverable region 0 must stay dirty");
            assert!(
                !log.is_dirty(1),
                "recoverable region 1 in recovered_clean allowlist must be cleared"
            );
            assert!(!log.was_clean_shutdown());
        });
    }
    power_cut_all(&rig);

    // Boot 2: missing disks return. Recovery processes ONLY region 0 (region 1
    // was already cleanly settled on Boot 1), then clears region 0 and sets
    // clean_shutdown = true.
    {
        let data = rig.data.clone();
        let parity = rig.parity.clone();
        let intents = rig.intents.clone();
        let l = lens.clone();
        drive(&mut exe, async move {
            let core2 = open_with_absent_data(&data, &parity, &intents, &l, &[]).await;
            let rep2 = core2.recover().await.unwrap();
            assert!(rep2.progress.done);
            assert!(!rep2.was_clean);
            assert_eq!(rep2.unrecoverable_granules, 0);
            assert_eq!(rep2.progress.total, 1, "only region 0 should remain dirty");
            assert_eq!(rep2.granules_rewritten, REGION / GRANULE);

            let log = IntentLog::open(intents[0].clone()).await.unwrap();
            assert!(log.dirty_regions().is_empty());
            assert!(log.was_clean_shutdown());
        });
    }

    check_parity(&rig.data, &rig.parity, &lens, 1, GRANULE, None)
        .expect("both regions must have consistent durable parity after boot 2");
}

#[test]
fn beyond_tolerance_p2_returning_single_disk_recovers_within_tolerance() {
    // 4 data + 2 parity (P+Q): 3 absent disks exceed P=2 on Boot 1; returning
    // ONE disk (Data(2)) on Boot 2 brings missing count to 2 (within P=2),
    // triggering recovery that clears both parity logs and preserves exact
    // reconstructability of both still-absent disks.
    let _seed =
        sim_test_seed("beyond_tolerance_p2_returning_single_disk_recovers_within_tolerance");
    let master = _seed.get();
    let lens = vec![64 * 1024; 4];
    let mut exe = SimExecutor::from_seed(master);

    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params()).await.expect("rig")
        })
    };

    let p0 = payload(master, 0, GRANULE as usize);
    let p1 = payload(master, 1, GRANULE as usize);
    let p2 = payload(master, 2, GRANULE as usize);
    let p3 = payload(master, 3, GRANULE as usize);

    {
        let core = rig.core.clone();
        let (p0, p1, p2, p3) = (p0.clone(), p1.clone(), p2.clone(), p3.clone());
        drive(&mut exe, async move {
            core.settle().await.unwrap();
            write_at(&core, 0, 0, &p0).await;
            write_at(&core, 1, 0, &p1).await;
            write_at(&core, 2, 0, &p2).await;
            write_at(&core, 3, 0, &p3).await;
            // Flush all data+parity so parity is valid for reconstruction,
            // while leaving region 0 dirty (no settle) as in an unclean crash.
            core.flush_all().await.unwrap();
        });
    }
    power_cut_all(&rig);

    // Boot 1: 3 data disks absent (> P=2) -> unrecoverable; BOTH parity intent
    // logs must retain region 0 dirty and `!was_clean_shutdown()`.
    {
        let data = rig.data.clone();
        let parity = rig.parity.clone();
        let intents = rig.intents.clone();
        let l = lens.clone();
        drive(&mut exe, async move {
            let core1 = open_with_absent_data(&data, &parity, &intents, &l, &[0, 1, 2]).await;
            let rep1 = core1.recover().await.unwrap();
            assert!(rep1.progress.done);
            assert!(!rep1.was_clean);
            assert!(rep1.unrecoverable_granules > 0);
            for (j, idev) in intents.iter().enumerate() {
                let log = IntentLog::open(idev.clone()).await.unwrap();
                assert!(
                    log.is_dirty(0),
                    "parity {j} log must keep unrecoverable region 0 dirty"
                );
                assert!(
                    !log.was_clean_shutdown(),
                    "parity {j} log must keep clean_shutdown false"
                );
            }
        });
    }
    power_cut_all(&rig);

    // Boot 2: Data(2) returns (only Data(0) and Data(1) absent == P=2).
    // Recovery runs, reconstructs Data(0) and Data(1) from survivors + P + Q,
    // clears region 0 on both parity logs, and records clean shutdown.
    {
        let data = rig.data.clone();
        let parity = rig.parity.clone();
        let intents = rig.intents.clone();
        let l = lens.clone();
        let (p0, p1) = (p0.clone(), p1.clone());
        drive(&mut exe, async move {
            let core2 = open_with_absent_data(&data, &parity, &intents, &l, &[0, 1]).await;
            let rep2 = core2.recover().await.unwrap();
            assert!(rep2.progress.done);
            assert!(!rep2.was_clean);
            assert_eq!(rep2.unrecoverable_granules, 0);
            assert!(rep2.granules_rewritten > 0);

            for (j, idev) in intents.iter().enumerate() {
                let log = IntentLog::open(idev.clone()).await.unwrap();
                assert!(
                    log.dirty_regions().is_empty(),
                    "parity {j} log must clear region 0 after within-tolerance recovery"
                );
                assert!(
                    log.was_clean_shutdown(),
                    "parity {j} log must record clean shutdown after recovery"
                );
            }

            let mut r0 = AlignedBuf::new(GRANULE as usize);
            let mut r1 = AlignedBuf::new(GRANULE as usize);
            core2.read(0, 0, &mut r0).await.unwrap();
            core2.read(1, 0, &mut r1).await.unwrap();
            assert_eq!(r0.as_slice(), &p0[..]);
            assert_eq!(r1.as_slice(), &p1[..]);
        });
    }
}

/// Regression (array fuzz seeds `0xffea6d7beb3cb165`, `0x9a84e0baae07a14a`,
/// `0xd666aa6b99af7415`): when a data disk accepts an unflushed write and then
/// fails fatally, `flush_all_writable()` skips it while flushing parity.
/// Neither `clear_idle()` nor `settle()` may clear dirty bits or record
/// `clean_shutdown = 1`, or a power cut opens a silent write hole.
#[test]
fn unflushed_failed_data_disk_preserves_dirty_bits_across_clear_idle_and_settle() {
    let _seed = sim_test_seed(
        "unflushed_failed_data_disk_preserves_dirty_bits_across_clear_idle_and_settle",
    );
    let master = _seed.get();
    let lens = vec![64 * 1024; 2];
    let mut exe = SimExecutor::from_seed(master);

    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params()).await.expect("rig")
        })
    };

    let p_old = payload(master, 1, GRANULE as usize);
    let p_new = payload(master, 2, GRANULE as usize);
    {
        let core = rig.core.clone();
        let d0 = rig.data[0].clone();
        let p_old = p_old.clone();
        let p_new = p_new.clone();
        drive(&mut exe, async move {
            write_at(&core, 0, 0, &p_old).await;
            core.settle().await.unwrap();

            // Write new data + parity into volatile caches without flushing data 0.
            write_at(&core, 0, 0, &p_new).await;
            // Fail data 0 fatally before flush so `flush_all_writable()` skips it.
            d0.set_fault_all(OpKind::Read, FaultAction::ErrIo { transient: false });
            let mut tmp = AlignedBuf::new(GRANULE as usize);
            let _ = core.read(0, 0, &mut tmp).await;
            d0.clear_faults();

            assert_eq!(core.clear_idle(10_000, 0).await.unwrap(), 0);
            core.settle().await.unwrap();
        });
    }

    // Dirty bit must remain set and clean_shutdown must remain false.
    {
        let idev = rig.intents[0].clone();
        drive(&mut exe, async move {
            let log = IntentLog::open(idev).await.unwrap();
            assert!(
                log.is_dirty(0),
                "region 0 must stay dirty when failed data disk has unflushed writes"
            );
            assert!(
                !log.was_clean_shutdown(),
                "clean_shutdown must stay false when failed data disk has unflushed writes"
            );
        });
    }

    power_cut_all(&rig);
    {
        let data = rig.data.clone();
        let parity = rig.parity.clone();
        let intents = rig.intents.clone();
        let l = lens.clone();
        drive(&mut exe, async move {
            let core = open_with_absent_data(&data, &parity, &intents, &l, &[]).await;
            let rep = core.recover().await.unwrap();
            assert!(rep.progress.done);
            assert!(!rep.was_clean);
            assert_eq!(rep.unrecoverable_granules, 0);
        });
    }
    check_parity(&rig.data, &rig.parity, &lens, 1, GRANULE, None)
        .expect("durable parity must match all data disks after power cut + recovery");
}
