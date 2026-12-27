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
            // Fail data 0 fatally (read + write) so self-heal cannot flush it
            // before marking it Failed, leaving `has_unflushed_writes()` true.
            d0.set_fault_all(OpKind::Read, FaultAction::ErrIo { transient: false });
            d0.set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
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

mod unsettled_param_fuzz {
    use std::cell::RefCell;
    use std::collections::BTreeSet;
    use std::rc::Rc;

    use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth};
    use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError};
    use ferraid_core::disk_ref::DiskRef;
    use ferraid_core::intent::IntentLog;
    use ferraid_core::layout::{align_down, align_up};
    use ferraid_sim::testkit::{
        self, DataSlotSpec, IntentInitMode, ParitySlotSpec, RigParams, SimRig, assemble_sim_core,
        check_parity, check_parity_against_images, drive, health_for, intent_dev_len,
        parity_dev_len, pcover, power_cut_all,
    };
    use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, substream};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    #[derive(Clone)]
    pub(super) struct CaseGeom {
        pub(super) p_i: usize,
        pub(super) r_i: usize,
        pub(super) a_i: usize,
        pub(super) n_parity: u32,
        pub(super) ratio: u64,
        pub(super) granule: u64,
        pub(super) region: u64,
        pub(super) io_align: u32,
        pub(super) data_lens: Vec<u64>,
        pub(super) victims: Vec<usize>,
        pub(super) survivor_idx: usize,
        pub(super) uuid: [u8; 16],
    }

    impl CaseGeom {
        pub(super) fn align_bit(&self) -> u8 {
            1u8 << self.a_i
        }

        pub(super) fn ratio_bit(&self) -> u8 {
            1u8 << self.r_i
        }

        pub(super) fn arm2(&self) -> usize {
            (self.p_i + self.r_i) % 2
        }

        pub(super) fn arm3(&self) -> usize {
            (self.p_i + self.r_i + self.a_i) % 3
        }

        pub(super) fn params(&self) -> RigParams {
            RigParams::new(self.granule, self.region, self.uuid)
        }

        pub(super) fn parity_cover(&self) -> u64 {
            let max_len = self.data_lens.iter().copied().max().unwrap_or(0);
            align_up(max_len, self.io_align as u64)
        }

        pub(super) fn last_region(&self) -> u64 {
            (self.parity_cover() - 1) / self.region
        }

        pub(super) fn last_region_granules(&self) -> u64 {
            let rstart = self.last_region() * self.region;
            (self.parity_cover() - rstart).div_ceil(self.granule)
        }
    }

    #[derive(Default, Debug)]
    pub(super) struct Coverage {
        pub(super) cases: usize,
        pub(super) p1: usize,
        pub(super) p2: usize,
        pub(super) p3: usize,
        pub(super) ratio1: usize,
        pub(super) ratio4: usize,
        pub(super) ratio16: usize,
        pub(super) align512_non4k_tail: usize,
        pub(super) align4096_partial_tail: usize,
        pub(super) ragged_allowlist_cases: usize,
        pub(super) final_partial_unrecoverable_cases: usize,
        pub(super) partial_return_within_tolerance_cases: usize,
        pub(super) recover_final_transient_retry: usize,
        pub(super) transient_parity_write_unsettled: usize,
        pub(super) unflushed_failed_data_unsettled: usize,
        pub(super) clear_idle_race_preserved_unsettled: usize,
        // 2-bit io_align (0b11) and 3-bit ratio (0b111) masks per arm.
        pub(super) ragged_allowlist_align_mask: u8,
        pub(super) ragged_allowlist_ratio_mask: u8,
        pub(super) final_partial_unrec_align_mask: u8,
        pub(super) final_partial_unrec_ratio_mask: u8,
        pub(super) partial_return_align_mask: u8,
        pub(super) partial_return_ratio_mask: u8,
        pub(super) recover_transient_align_mask: u8,
        pub(super) transient_parity_align_mask: u8,
        pub(super) unflushed_failed_align_mask: u8,
    }

    fn make_dev(len: u64, io_align: u32, rng: ChaCha8Rng) -> SimDev {
        if io_align == 512 {
            SimDev::new(len, rng)
        } else {
            SimDev::with_atomic_unit(len, io_align, rng)
        }
    }

    fn pick_partial_tail(granule: u64, io_align: u32, rng: &mut ChaCha8Rng) -> u64 {
        if io_align == 512 {
            const ODD_512: &[u64] = &[512, 1536, 2560, 3584];
            ODD_512[rng.random_range(0..ODD_512.len())]
        } else {
            let max_blocks = (granule / 4096) - 1;
            rng.random_range(1..=max_blocks) * 4096
        }
    }

    pub(super) const PARITIES: [u32; 3] = [1, 2, 3];
    pub(super) const RATIOS: [u64; 3] = [1, 4, 16];
    pub(super) const ALIGNS: [u32; 2] = [512, 4096];

    pub(super) fn make_geom(
        case_idx: usize,
        p_i: usize,
        r_i: usize,
        a_i: usize,
        rng: &mut ChaCha8Rng,
    ) -> CaseGeom {
        let n_parity = PARITIES[p_i];
        let ratio = RATIOS[r_i];
        let io_align = ALIGNS[a_i];
        let granule: u64 = if io_align == 512 { 4096 } else { 8192 };
        let region = granule * ratio;
        let n_data = (n_parity as usize) + 2;
        let survivor_idx = rng.random_range(0..n_data);
        let victims: Vec<usize> = (0..n_data).filter(|&i| i != survivor_idx).collect();
        assert_eq!(victims.len(), (n_parity as usize) + 1);

        let tall_tail = pick_partial_tail(granule, io_align, rng);
        let tall_len = region + tall_tail;
        assert_ne!(tall_len % granule, 0);
        if io_align == 512 {
            assert_eq!(tall_len % 512, 0);
            assert_ne!(tall_len % 4096, 0);
        } else {
            assert_eq!(tall_len % 4096, 0);
        }

        let mut data_lens = vec![0u64; n_data];
        match (p_i + r_i + a_i) % 3 {
            0 => {
                // Ragged allowlist split: all P+1 victims stay strictly inside
                // region 0 (`<= region`), while the tall survivor extends into
                // region 1 (`tall_len = region + partial_tail`). When ratio > 1,
                // give one victim a shorter partial length inside region 0 so
                // region 0 has BOTH unrecoverable and recoverable granules
                // (proving the whole region stays dirty).
                data_lens[survivor_idx] = tall_len;
                for (k, &v) in victims.iter().enumerate() {
                    if k == 0 && ratio >= 4 {
                        let short_tail = pick_partial_tail(granule, io_align, rng);
                        data_lens[v] = granule + short_tail;
                    } else if k == 0 && io_align == 512 {
                        data_lens[v] = region - 512;
                    } else {
                        data_lens[v] = region;
                    }
                }
            }
            1 => {
                // All P+1 victims AND the survivor cover the final partial
                // granule in region 1 so the final partial granule ITSELF is
                // unrecoverable on Boot 1!
                data_lens[survivor_idx] = tall_len;
                for (k, &v) in victims.iter().enumerate() {
                    data_lens[v] = if k == 0 {
                        tall_len
                    } else {
                        // Still covers `region` (start of final partial granule)
                        // with distinct ragged tails!
                        region + io_align as u64
                    };
                }
            }
            _ => {
                // Partial return within tolerance (`P+1 -> P`): ragged lengths
                // where multiple victims (including the one returning and those
                // staying absent) cover the final partial granule.
                data_lens[survivor_idx] = region;
                for (k, &v) in victims.iter().enumerate() {
                    data_lens[v] = if k < 2 {
                        tall_len
                    } else {
                        let t = pick_partial_tail(granule, io_align, rng);
                        (region + t).min(tall_len)
                    };
                }
            }
        }

        let mut uuid = [0x92u8; 16];
        uuid[0] = (case_idx as u8).wrapping_add(1);
        uuid[1] = n_parity as u8;
        uuid[2] = ratio as u8;
        uuid[3] = (io_align / 512) as u8;

        CaseGeom {
            p_i,
            r_i,
            a_i,
            n_parity,
            ratio,
            granule,
            region,
            io_align,
            data_lens,
            victims,
            survivor_idx,
            uuid,
        }
    }

    async fn build_rig(case_seed: u64, tag: &str, g: &CaseGeom) -> Result<SimRig, String> {
        let pc = pcover(&g.data_lens, g.granule);
        let plen = parity_dev_len(pc, g.region);
        let ilen = intent_dev_len(pc, g.region);

        let data: Vec<SimDev> = g
            .data_lens
            .iter()
            .enumerate()
            .map(|(i, &l)| make_dev(l, g.io_align, substream(case_seed, &format!("{tag}-d{i}"))))
            .collect();
        let parity: Vec<SimDev> = (0..g.n_parity as usize)
            .map(|j| {
                make_dev(
                    plen,
                    g.io_align,
                    substream(case_seed, &format!("{tag}-p{j}")),
                )
            })
            .collect();
        let intents: Vec<SimDev> = (0..g.n_parity as usize)
            .map(|j| SimDev::new(ilen, substream(case_seed, &format!("{tag}-i{j}"))))
            .collect();

        let data_specs: Vec<DataSlotSpec> =
            data.iter().cloned().map(DataSlotSpec::healthy).collect();
        let parity_specs: Vec<ParitySlotSpec> = parity
            .iter()
            .cloned()
            .zip(intents.iter().cloned())
            .map(|(p, i)| ParitySlotSpec::healthy(p, i, IntentInitMode::CreateClean))
            .collect();

        let core = assemble_sim_core(g.params(), data_specs, parity_specs).await?;
        assert_eq!(core.io_align(), g.io_align);
        assert_eq!(core.parity_cover(), g.parity_cover());
        Ok(SimRig {
            core,
            data,
            parity,
            intents,
        })
    }

    async fn reopen_with_absent(
        g: &CaseGeom,
        data: &[SimDev],
        parity: &[SimDev],
        intents: &[SimDev],
        absent_data: &[usize],
    ) -> Rc<ArrayCore<SimDev>> {
        let data_specs: Vec<DataSlotSpec> = data
            .iter()
            .enumerate()
            .map(|(i, d)| {
                if absent_data.contains(&i) {
                    DataSlotSpec::absent(g.data_lens[i], d.io_align())
                } else {
                    DataSlotSpec::healthy(d.clone())
                }
            })
            .collect();
        let parity_specs: Vec<ParitySlotSpec> = parity
            .iter()
            .zip(intents.iter())
            .map(|(p, i)| {
                ParitySlotSpec::healthy(p.clone(), i.clone(), IntentInitMode::OpenOrRecreate)
            })
            .collect();
        let core = assemble_sim_core(g.params(), data_specs, parity_specs)
            .await
            .expect("reopen_with_absent");
        assert_eq!(core.io_align(), g.io_align);
        assert_eq!(core.parity_cover(), g.parity_cover());
        core
    }

    fn fill_bytes(rng: &mut ChaCha8Rng, len: usize) -> Vec<u8> {
        (0..len).map(|_| rng.random()).collect()
    }

    async fn write_clamped(
        core: &ArrayCore<SimDev>,
        g: &CaseGeom,
        vdev: usize,
        off: u64,
        shadow: &mut [Vec<u8>],
        rng: &mut ChaCha8Rng,
    ) -> Result<(), ArrayError> {
        let vlen = g.data_lens[vdev];
        let len = align_down((vlen - off).min(g.granule), g.io_align as u64) as usize;
        assert!(len > 0);
        let pay = fill_bytes(rng, len);
        let mut buf = AlignedBuf::new(len);
        buf.as_mut_slice().copy_from_slice(&pay);
        core.write(vdev, off, &buf).await?;
        shadow[vdev][off as usize..off as usize + len].copy_from_slice(&pay);
        Ok(())
    }

    async fn populate_all(
        core: &ArrayCore<SimDev>,
        g: &CaseGeom,
        seed: u64,
        tag: &str,
        settle: bool,
    ) -> Vec<Vec<u8>> {
        let mut rng = substream(seed, tag);
        let mut shadow: Vec<Vec<u8>> = g.data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();
        for (v, &vlen) in g.data_lens.iter().enumerate() {
            let gc = vlen.div_ceil(g.granule);
            let indices: Vec<u64> = if gc <= 6 {
                (0..gc).collect()
            } else {
                vec![0, 1, gc / 2, gc - 2, gc - 1]
            };
            for gidx in indices {
                let off = gidx * g.granule;
                let len = align_down((vlen - off).min(g.granule), g.io_align as u64);
                if len == 0 {
                    continue;
                }
                write_clamped(core, g, v, off, &mut shadow, &mut rng)
                    .await
                    .expect("populate write");
            }
        }
        if settle {
            core.settle().await.expect("populate settle");
        }
        shadow
    }

    async fn verify_vdev_shadow(
        core: &ArrayCore<SimDev>,
        g: &CaseGeom,
        vdev: usize,
        expected: &[u8],
    ) {
        let vlen = g.data_lens[vdev];
        let mut off = 0u64;
        while off < vlen {
            let len = align_down((vlen - off).min(g.granule), g.io_align as u64) as usize;
            let mut buf = AlignedBuf::new(len);
            core.read(vdev, off, &mut buf).await.expect("vdev read");
            assert_eq!(
                buf.as_slice(),
                &expected[off as usize..off as usize + len],
                "vdev {vdev} mismatch at off {off}"
            );
            off += len as u64;
        }
    }

    /// Exact pure oracle for degraded recovery over `dirty_regions`.
    fn expected_recovery_outcome(
        g: &CaseGeom,
        absent_data: &[usize],
        dirty_regions: &[u64],
    ) -> (u64, u64, BTreeSet<u64>, BTreeSet<u64>) {
        let pc = g.parity_cover();
        let gpr = g.region / g.granule;
        let mut unrec = 0u64;
        let mut rewritten = 0u64;
        let mut clean_regions = BTreeSet::new();
        let mut dirty_kept = BTreeSet::new();
        for &r in dirty_regions {
            let mut region_unrec = false;
            let start_g = r * gpr;
            let end_g = (r + 1) * gpr;
            for gidx in start_g..end_g {
                let gstart = gidx * g.granule;
                if gstart >= pc {
                    break;
                }
                let missing = absent_data
                    .iter()
                    .filter(|&&i| gstart < g.data_lens[i])
                    .count();
                if missing > g.n_parity as usize {
                    unrec += 1;
                    region_unrec = true;
                } else {
                    rewritten += 1;
                }
            }
            if region_unrec {
                dirty_kept.insert(r);
            } else {
                clean_regions.insert(r);
            }
        }
        (unrec, rewritten, clean_regions, dirty_kept)
    }

    fn substream_seed(master: u64, label: &str) -> u64 {
        substream(master, label).random()
    }

    /// Arm 1: Beyond-tolerance multi-reboot recovery across `P ∈ {1,2,3}`,
    /// `ratio ∈ {1,4,16}`, `io_align ∈ {512,4096}`, testing:
    /// - ragged `recovered_clean` positive allowlist (`arm3 == 0`)
    /// - unrecoverable final partial granule + concurrent `clear_idle` race (`arm3 == 1`)
    /// - partial return within tolerance `P+1 -> P` (`arm3 == 2`)
    pub(super) fn run_beyond_tolerance_arm(case_seed: u64, g: &CaseGeom, cov: &mut Coverage) {
        let mut exe = SimExecutor::from_seed(substream_seed(case_seed, "exec-bt"));
        let rig = {
            let g = g.clone();
            drive(&mut exe, async move {
                build_rig(case_seed, "bt", &g).await.expect("bt rig")
            })
        };
        let last_r = g.last_region();
        assert_eq!(last_r, 1);

        match g.arm3() {
            0 => {
                // Ragged split: region 0 unrecoverable (P+1 absent), region 1
                // (containing the partial final granule) recoverable via
                // positive `recovered_clean` allowlist.
                let shadow = {
                    let core = rig.core.clone();
                    let g = g.clone();
                    let d_v0 = rig.data[g.victims[0]].clone();
                    let d_surv = rig.data[g.survivor_idx].clone();
                    drive(&mut exe, async move {
                        let mut s = populate_all(&core, &g, case_seed, "bt0-fill", true).await;
                        let mut wrng = substream(case_seed, "bt0-tear");
                        // Tear BOTH region 0 (on victim 0) AND region 1's final
                        // partial granule (on tall survivor).
                        write_clamped(&core, &g, g.victims[0], 0, &mut s, &mut wrng)
                            .await
                            .expect("tear r0");
                        let surv_last_off =
                            (g.data_lens[g.survivor_idx].div_ceil(g.granule) - 1) * g.granule;
                        write_clamped(&core, &g, g.survivor_idx, surv_last_off, &mut s, &mut wrng)
                            .await
                            .expect("tear r1 final");
                        d_v0.flush().await.unwrap();
                        d_surv.flush().await.unwrap();
                        s
                    })
                };
                for p in &rig.parity {
                    p.power_cut_deterministic(|_| false);
                }
                power_cut_all(&rig);
                assert!(
                    check_parity(
                        &rig.data,
                        &rig.parity,
                        &g.data_lens,
                        g.n_parity,
                        g.granule,
                        None
                    )
                    .is_err(),
                    "precondition: torn write hole must break parity"
                );

                let (exp_unrec, exp_rewritten, exp_clean, exp_dirty) =
                    expected_recovery_outcome(g, &g.victims, &[0, 1]);
                assert!(exp_unrec > 0);
                assert!(exp_clean.contains(&1));
                assert!(exp_dirty.contains(&0));

                // Boot 1: P+1 victims absent, injecting a transient parity
                // write fault on region 1's exact final partial granule.
                {
                    let g = g.clone();
                    let d = rig.data.clone();
                    let p = rig.parity.clone();
                    let i = rig.intents.clone();
                    let surv_shadow = shadow[g.survivor_idx].clone();
                    drive(&mut exe, async move {
                        let core1 = reopen_with_absent(&g, &d, &p, &i, &g.victims).await;
                        let r0 = core1.recover_step(1).await.expect("recover r0");
                        assert!(!r0.progress.done);
                        let skip = g.last_region_granules() - 1;
                        for _ in 0..skip {
                            p[0].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
                        }
                        p[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
                        let err = core1
                            .recover_step(1)
                            .await
                            .expect_err("transient parity write on final granule must error");
                        assert!(matches!(
                            err,
                            ArrayError::Dev(DevError::Io {
                                transient: true,
                                ..
                            })
                        ));
                        assert_eq!(p[0].fault_fires().transient_eio, 1);
                        // Dirty bits must remain set before retry completes.
                        let log_mid = IntentLog::open(i[0].clone()).await.unwrap();
                        assert!(log_mid.is_dirty(0));
                        assert!(log_mid.is_dirty(1));

                        let rep1 = core1.recover().await.expect("boot 1 recover");
                        assert!(rep1.progress.done);
                        assert!(!rep1.was_clean);
                        assert_eq!(rep1.unrecoverable_granules, exp_unrec);
                        assert_eq!(rep1.granules_rewritten, exp_rewritten);

                        for (j, idev) in i.iter().enumerate() {
                            let log = IntentLog::open(idev.clone()).await.unwrap();
                            assert!(
                                log.is_dirty(0),
                                "parity {j}: unrecoverable region 0 must stay dirty"
                            );
                            assert!(
                                !log.is_dirty(1),
                                "parity {j}: recovered_clean region 1 must clear"
                            );
                            assert!(!log.was_clean_shutdown());
                        }
                        // Zero false clears under clear_idle + settle.
                        assert_eq!(core1.clear_idle(10_000, 0).await.unwrap(), 0);
                        core1.settle().await.unwrap();
                        for (j, idev) in i.iter().enumerate() {
                            let log = IntentLog::open(idev.clone()).await.unwrap();
                            assert!(
                                log.is_dirty(0),
                                "parity {j}: settle must preserve pinned region 0"
                            );
                            assert!(!log.was_clean_shutdown());
                        }
                        verify_vdev_shadow(&core1, &g, g.survivor_idx, &surv_shadow).await;
                    });
                }
                cov.recover_final_transient_retry += 1;
                cov.recover_transient_align_mask |= g.align_bit();
                power_cut_all(&rig);

                // Boot 2: all disks return; ONLY region 0 remains dirty.
                {
                    let g = g.clone();
                    let d = rig.data.clone();
                    let p = rig.parity.clone();
                    let i = rig.intents.clone();
                    let sh = shadow.clone();
                    drive(&mut exe, async move {
                        let core2 = reopen_with_absent(&g, &d, &p, &i, &[]).await;
                        let rep2 = core2.recover().await.expect("boot 2 recover");
                        assert!(rep2.progress.done);
                        assert!(!rep2.was_clean);
                        assert_eq!(rep2.unrecoverable_granules, 0);
                        assert_eq!(rep2.progress.total, 1);
                        assert_eq!(rep2.granules_rewritten, g.ratio);

                        for (j, idev) in i.iter().enumerate() {
                            let log = IntentLog::open(idev.clone()).await.unwrap();
                            assert!(
                                log.dirty_regions().is_empty(),
                                "parity {j}: dirty bits must clear on boot 2"
                            );
                            assert!(log.was_clean_shutdown());
                        }
                        let ver = core2.verify_step(1000).await.unwrap();
                        assert!(ver.progress.done);
                        assert_eq!(ver.mismatched_granules, 0);
                        testkit::verify_all(&core2, &g.data_lens, &sh, g.granule)
                            .await
                            .expect("boot 2 shadow equality");
                    });
                }
                check_parity(
                    &rig.data,
                    &rig.parity,
                    &g.data_lens,
                    g.n_parity,
                    g.granule,
                    None,
                )
                .expect("boot 2 durable parity consistent");
                cov.ragged_allowlist_cases += 1;
                cov.ragged_allowlist_align_mask |= g.align_bit();
                cov.ragged_allowlist_ratio_mask |= g.ratio_bit();
            }
            1 => {
                // Final partial granule itself is covered by all P+1 absent
                // disks -> unrecoverable on Boot 1; verify concurrent
                // clear_idle + survivor write race NEVER false-clears pinned
                // region 1, and Boot 2 heals the final partial granule.
                let mut shadow = {
                    let core = rig.core.clone();
                    let g = g.clone();
                    let d_v0 = rig.data[g.victims[0]].clone();
                    drive(&mut exe, async move {
                        let mut s = populate_all(&core, &g, case_seed, "bt1-fill", true).await;
                        let mut wrng = substream(case_seed, "bt1-tear");
                        let v0 = g.victims[0];
                        let last_off = (g.data_lens[v0].div_ceil(g.granule) - 1) * g.granule;
                        write_clamped(&core, &g, v0, last_off, &mut s, &mut wrng)
                            .await
                            .expect("tear final partial granule");
                        d_v0.flush().await.unwrap();
                        s
                    })
                };
                for p in &rig.parity {
                    p.power_cut_deterministic(|_| false);
                }
                power_cut_all(&rig);
                assert!(
                    check_parity(
                        &rig.data,
                        &rig.parity,
                        &g.data_lens,
                        g.n_parity,
                        g.granule,
                        None
                    )
                    .is_err()
                );

                let (exp_unrec, exp_rewritten, _, exp_dirty) =
                    expected_recovery_outcome(g, &g.victims, &[1]);
                assert!(exp_unrec > 0);
                assert!(exp_dirty.contains(&1));

                // Boot 1: P+1 absent.
                let core1 = {
                    let g = g.clone();
                    let d = rig.data.clone();
                    let p = rig.parity.clone();
                    let i = rig.intents.clone();
                    drive(&mut exe, async move {
                        let c = reopen_with_absent(&g, &d, &p, &i, &g.victims).await;
                        let rep = c.recover().await.expect("boot 1 recover");
                        assert!(rep.progress.done);
                        assert!(!rep.was_clean);
                        assert_eq!(rep.unrecoverable_granules, exp_unrec);
                        assert_eq!(rep.granules_rewritten, exp_rewritten);
                        c
                    })
                };
                for (j, idev) in rig.intents.iter().enumerate() {
                    let idev_c = idev.clone();
                    drive(&mut exe, async move {
                        let log = IntentLog::open(idev_c).await.unwrap();
                        assert!(
                            log.is_dirty(1),
                            "parity {j}: final region 1 must stay dirty"
                        );
                        assert!(!log.was_clean_shutdown());
                    });
                }

                // Live write to healthy survivor in region 0, then race
                // `clear_idle(20_000, 0)` with an overlapping survivor write in
                // region 0 while region 1 stays pinned unsettled!
                shadow = {
                    let c = core1.clone();
                    let g = g.clone();
                    drive(&mut exe, async move {
                        let mut wrng = substream(case_seed, "bt1-surv-pre");
                        write_clamped(&c, &g, g.survivor_idx, 0, &mut shadow, &mut wrng)
                            .await
                            .expect("surv r0 pre");
                        shadow
                    })
                };
                rig.parity[0].push_fault(OpKind::Flush, FaultAction::DelaySteps(16));
                let ci_done = Rc::new(RefCell::new(None::<u64>));
                {
                    let c = core1.clone();
                    let ci_done = ci_done.clone();
                    exe.spawn(async move {
                        let n = c.clear_idle(20_000, 0).await.unwrap();
                        *ci_done.borrow_mut() = Some(n);
                    });
                }
                {
                    let d_surv = rig.data[g.survivor_idx].clone();
                    let mid = exe.run_until(move || d_surv.volatile_sector_count() == 0, 100_000);
                    assert!(matches!(mid, ferraid_sim::RunOutcome::PredicateMet));
                }
                assert!(ci_done.borrow().is_none());

                let wr_done = Rc::new(RefCell::new(false));
                let sh_cell = Rc::new(RefCell::new(std::mem::take(&mut shadow)));
                {
                    let c = core1.clone();
                    let g = g.clone();
                    let wr_done = wr_done.clone();
                    let sh2 = sh_cell.clone();
                    exe.spawn(async move {
                        let mut s = sh2.take();
                        let mut wrng = substream(case_seed, "bt1-surv-race");
                        write_clamped(&c, &g, g.survivor_idx, 0, &mut s, &mut wrng)
                            .await
                            .expect("surv r0 race");
                        *sh2.borrow_mut() = s;
                        *wr_done.borrow_mut() = true;
                    });
                }
                let ci_probe = ci_done.clone();
                let wr_probe = wr_done.clone();
                let out = exe.run_until(
                    move || ci_probe.borrow().is_some() && *wr_probe.borrow(),
                    1_000_000,
                );
                assert!(matches!(out, ferraid_sim::RunOutcome::PredicateMet));
                shadow = Rc::try_unwrap(sh_cell).unwrap().into_inner();
                assert_eq!(
                    ci_done.borrow().unwrap(),
                    0,
                    "neither r0 nor pinned r1 may clear"
                );
                assert!(
                    rig.data[g.survivor_idx].volatile_sector_count() > 0,
                    "overlapping survivor write must still be volatile after clear_idle"
                );
                for (j, idev) in rig.intents.iter().enumerate() {
                    let idev_c = idev.clone();
                    drive(&mut exe, async move {
                        let log = IntentLog::open(idev_c).await.unwrap();
                        assert!(
                            log.is_dirty(0),
                            "parity {j}: overlapping write in r0 must not be falsely cleared"
                        );
                        assert!(
                            log.is_dirty(1),
                            "parity {j}: pinned final region 1 must not be falsely cleared"
                        );
                    });
                }

                {
                    let c = core1.clone();
                    let i = rig.intents.clone();
                    drive(&mut exe, async move {
                        c.settle().await.unwrap();
                        for (j, idev) in i.iter().enumerate() {
                            let log = IntentLog::open(idev.clone()).await.unwrap();
                            assert!(
                                log.is_dirty(1),
                                "parity {j}: pinned final region 1 must survive settle"
                            );
                            assert!(!log.was_clean_shutdown());
                        }
                    });
                }
                cov.clear_idle_race_preserved_unsettled += 1;
                drop(core1);
                power_cut_all(&rig);

                // Boot 2: all disks return; recovery heals final partial granule.
                {
                    let g = g.clone();
                    let d = rig.data.clone();
                    let p = rig.parity.clone();
                    let i = rig.intents.clone();
                    let sh = shadow.clone();
                    drive(&mut exe, async move {
                        let core2 = reopen_with_absent(&g, &d, &p, &i, &[]).await;
                        let rep2 = core2.recover().await.expect("boot 2 recover");
                        assert!(rep2.progress.done);
                        assert!(!rep2.was_clean);
                        assert_eq!(rep2.unrecoverable_granules, 0);
                        assert!(rep2.granules_rewritten >= g.last_region_granules());
                        for idev in &i {
                            let log = IntentLog::open(idev.clone()).await.unwrap();
                            assert!(log.dirty_regions().is_empty());
                            assert!(log.was_clean_shutdown());
                        }
                        let ver = core2.verify_step(1000).await.unwrap();
                        assert!(ver.progress.done);
                        assert_eq!(ver.mismatched_granules, 0);
                        testkit::verify_all(&core2, &g.data_lens, &sh, g.granule)
                            .await
                            .expect("boot 2 shadow equality");
                    });
                }
                check_parity(
                    &rig.data,
                    &rig.parity,
                    &g.data_lens,
                    g.n_parity,
                    g.granule,
                    None,
                )
                .expect("boot 2 durable parity consistent");
                cov.final_partial_unrecoverable_cases += 1;
                cov.final_partial_unrec_align_mask |= g.align_bit();
                cov.final_partial_unrec_ratio_mask |= g.ratio_bit();
            }
            _ => {
                // Partial return within tolerance (`P+1` absent on Boot 1 ->
                // `P` absent on Boot 2): Boot 0 flushes all (valid parity,
                // dirty intent logs, no settle).
                let shadow = {
                    let core = rig.core.clone();
                    let g = g.clone();
                    drive(&mut exe, async move {
                        let s = populate_all(&core, &g, case_seed, "bt2-fill", false).await;
                        core.flush_all().await.expect("flush_all without settle");
                        s
                    })
                };
                power_cut_all(&rig);

                // Boot 1: P+1 absent -> unrecoverable regions stay dirty across
                // clear_idle & settle.
                {
                    let g = g.clone();
                    let d = rig.data.clone();
                    let p = rig.parity.clone();
                    let i = rig.intents.clone();
                    let (exp_unrec, exp_rewritten, _, exp_dirty) =
                        expected_recovery_outcome(&g, &g.victims, &[0, 1]);
                    assert!(exp_unrec > 0);
                    drive(&mut exe, async move {
                        let core1 = reopen_with_absent(&g, &d, &p, &i, &g.victims).await;
                        let rep1 = core1.recover().await.expect("boot 1 recover");
                        assert!(rep1.progress.done);
                        assert!(!rep1.was_clean);
                        assert_eq!(rep1.unrecoverable_granules, exp_unrec);
                        assert_eq!(rep1.granules_rewritten, exp_rewritten);
                        assert_eq!(core1.clear_idle(10_000, 0).await.unwrap(), 0);
                        core1.settle().await.unwrap();
                        for (j, idev) in i.iter().enumerate() {
                            let log = IntentLog::open(idev.clone()).await.unwrap();
                            for &r in &exp_dirty {
                                assert!(
                                    log.is_dirty(r),
                                    "parity {j}: unrecoverable region {r} must stay dirty"
                                );
                            }
                            assert!(!log.was_clean_shutdown());
                        }
                    });
                }
                power_cut_all(&rig);

                // Boot 2: return 1 absent disk -> exactly `P` absent (within
                // tolerance!). Recovery reconstructs all `P` still-absent disks
                // including partial final granules, clears logs, records clean.
                let still_absent = g.victims[..g.n_parity as usize].to_vec();
                {
                    let g = g.clone();
                    let d = rig.data.clone();
                    let p = rig.parity.clone();
                    let i = rig.intents.clone();
                    let sh = shadow.clone();
                    drive(&mut exe, async move {
                        let core2 = reopen_with_absent(&g, &d, &p, &i, &still_absent).await;
                        let rep2 = core2
                            .recover()
                            .await
                            .expect("boot 2 within-tolerance recover");
                        assert!(rep2.progress.done);
                        assert!(!rep2.was_clean);
                        assert_eq!(rep2.unrecoverable_granules, 0);
                        assert!(rep2.granules_rewritten > 0);
                        for (j, idev) in i.iter().enumerate() {
                            let log = IntentLog::open(idev.clone()).await.unwrap();
                            assert!(
                                log.dirty_regions().is_empty(),
                                "parity {j}: must clear after within-tolerance recovery"
                            );
                            assert!(log.was_clean_shutdown());
                        }
                        testkit::verify_all(&core2, &g.data_lens, &sh, g.granule)
                            .await
                            .expect(
                                "all disks (incl. P still-absent) must reconstruct exact shadow",
                            );
                    });
                }
                let slices: Vec<&[u8]> = shadow.iter().map(Vec::as_slice).collect();
                check_parity_against_images(
                    &slices,
                    &rig.parity,
                    g.io_align,
                    g.n_parity,
                    g.granule,
                    None,
                )
                .expect("parity matches shadow after partial-return within-tolerance recovery");
                cov.partial_return_within_tolerance_cases += 1;
                cov.partial_return_align_mask |= g.align_bit();
                cov.partial_return_ratio_mask |= g.ratio_bit();
            }
        }
    }

    /// Arm 2: Transient parity write rollback (`arm2 == 0`) OR unflushed failed
    /// data disk (`arm2 == 1`) on the final partial granule -> `clear_idle` &
    /// `settle` preserve dirty bits + `!was_clean_shutdown()` -> power cut +
    /// recovery heals and clears cleanly.
    pub(super) fn run_unsettled_write_arm(case_seed: u64, g: &CaseGeom, cov: &mut Coverage) {
        let mut exe = SimExecutor::from_seed(substream_seed(case_seed, "exec-uw"));
        let rig = {
            let g = g.clone();
            drive(&mut exe, async move {
                build_rig(case_seed, "uw", &g).await.expect("uw rig")
            })
        };
        let mut shadow = {
            let core = rig.core.clone();
            let g = g.clone();
            drive(&mut exe, async move {
                populate_all(&core, &g, case_seed, "uw-fill", true).await
            })
        };

        // Pick a data disk whose length covers the final partial granule.
        let tall_v = g
            .data_lens
            .iter()
            .enumerate()
            .max_by_key(|&(_, &l)| l)
            .unwrap()
            .0;
        let last_off = (g.data_lens[tall_v].div_ceil(g.granule) - 1) * g.granule;
        let last_r = g.last_region();
        let is_transient_arm = g.arm2() == 0;

        if is_transient_arm {
            // Transient parity write error on final partial granule -> rollback
            // + pin_unsettled_range.
            let p_vic = g.arm3() % g.n_parity as usize;
            rig.parity[p_vic].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
            {
                let core = rig.core.clone();
                let g = g.clone();
                let sh_orig = shadow.clone();
                let mut scratch_shadow = shadow.clone();
                drive(&mut exe, async move {
                    let mut wrng = substream(case_seed, "uw-trans");
                    let err =
                        write_clamped(&core, &g, tall_v, last_off, &mut scratch_shadow, &mut wrng)
                            .await
                            .expect_err("transient parity write must fail write");
                    assert!(matches!(
                        err,
                        ArrayError::Dev(DevError::Io {
                            transient: true,
                            ..
                        })
                    ));
                    // Rollback must preserve pre-write data on live read-back.
                    verify_vdev_shadow(&core, &g, tall_v, &sh_orig[tall_v]).await;
                    assert_eq!(core.clear_idle(100_000, 0).await.unwrap(), 0);
                    core.settle().await.unwrap();
                });
            }
            for (j, idev) in rig.intents.iter().enumerate() {
                let idev_c = idev.clone();
                drive(&mut exe, async move {
                    let log = IntentLog::open(idev_c).await.unwrap();
                    assert!(
                        log.is_dirty(last_r),
                        "parity {j}: transient rollback must keep final region {last_r} dirty"
                    );
                    assert!(!log.was_clean_shutdown());
                });
            }
            cov.transient_parity_write_unsettled += 1;
            cov.transient_parity_align_mask |= g.align_bit();
        } else {
            // Unflushed write to final partial granule + fatal failure of data
            // disk -> `has_unflushed_failed_data()` blocks clear_idle + settle.
            shadow = {
                let core = rig.core.clone();
                let g = g.clone();
                let d_tall = rig.data[tall_v].clone();
                drive(&mut exe, async move {
                    let mut wrng = substream(case_seed, "uw-unflushed");
                    write_clamped(&core, &g, tall_v, last_off, &mut shadow, &mut wrng)
                        .await
                        .expect("unflushed final write");
                    // Fail read + write so sector self-healing cannot flush
                    // `d_tall` before marking it Failed.
                    d_tall.set_fault_all(OpKind::Read, FaultAction::ErrIo { transient: false });
                    d_tall.set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
                    let mut tmp = AlignedBuf::new(g.io_align as usize);
                    let _ = core.read(tall_v, last_off, &mut tmp).await;
                    d_tall.clear_faults();
                    assert_eq!(
                        health_for(&core, DiskRef::Data(tall_v as u32)),
                        DiskHealth::Failed,
                        "fatal read must self-mark data disk Failed"
                    );

                    assert_eq!(core.clear_idle(100_000, 0).await.unwrap(), 0);
                    core.settle().await.unwrap();
                    shadow
                })
            };
            for (j, idev) in rig.intents.iter().enumerate() {
                let idev_c = idev.clone();
                drive(&mut exe, async move {
                    let log = IntentLog::open(idev_c).await.unwrap();
                    assert!(
                        log.is_dirty(last_r),
                        "parity {j}: unflushed failed data must keep final region {last_r} dirty"
                    );
                    assert!(!log.was_clean_shutdown());
                });
            }
            cov.unflushed_failed_data_unsettled += 1;
            cov.unflushed_failed_align_mask |= g.align_bit();
        }

        // Reboot healthy after power cut: recovery MUST run and restore exact
        // durable parity consistency across every granule including final tail.
        power_cut_all(&rig);
        {
            let g = g.clone();
            let d = rig.data.clone();
            let p = rig.parity.clone();
            let i = rig.intents.clone();
            let sh = shadow.clone();
            drive(&mut exe, async move {
                let core2 = reopen_with_absent(&g, &d, &p, &i, &[]).await;
                let rep = core2.recover().await.expect("post-unsettled recover");
                assert!(rep.progress.done);
                assert!(!rep.was_clean);
                assert_eq!(rep.unrecoverable_granules, 0);
                for idev in &i {
                    let log = IntentLog::open(idev.clone()).await.unwrap();
                    assert!(log.dirty_regions().is_empty());
                    assert!(log.was_clean_shutdown());
                }
                if is_transient_arm {
                    testkit::verify_all(&core2, &g.data_lens, &sh, g.granule)
                        .await
                        .expect("rolled-back shadow preserved after reboot recovery");
                }
            });
        }
        check_parity(
            &rig.data,
            &rig.parity,
            &g.data_lens,
            g.n_parity,
            g.granule,
            None,
        )
        .expect("durable parity consistent after unsettled reboot recovery");
    }
}

/// Parameterized unsettled-dirty & multi-reboot recovery matrix covering all
/// combinations of `P ∈ {1, 2, 3}`, `region/granule ∈ {1, 4, 16}`, and
/// `io_align ∈ {512 (non-4K partial final granules), 4096 (4Kn partial final granules)}`.
#[test]
fn sim_recovery_unsettled_dirty_sweep() {
    let seed = sim_test_seed("sim_recovery_unsettled_dirty_sweep");
    let mut cov = unsettled_param_fuzz::Coverage::default();

    let mut case_idx = 0usize;
    for (p_i, &n_parity) in [1u32, 2, 3].iter().enumerate() {
        for (r_i, &ratio) in [1u64, 4, 16].iter().enumerate() {
            for (a_i, &io_align) in [512u32, 4096].iter().enumerate() {
                let case_seed = seed.derived(case_idx as u64);
                let mut grng = substream(case_seed, "geom");
                let g = unsettled_param_fuzz::make_geom(case_idx, p_i, r_i, a_i, &mut grng);

                cov.cases += 1;
                match n_parity {
                    1 => cov.p1 += 1,
                    2 => cov.p2 += 1,
                    _ => cov.p3 += 1,
                }
                match ratio {
                    1 => cov.ratio1 += 1,
                    4 => cov.ratio4 += 1,
                    _ => cov.ratio16 += 1,
                }
                if io_align == 512 {
                    cov.align512_non4k_tail += 1;
                } else {
                    cov.align4096_partial_tail += 1;
                }

                unsettled_param_fuzz::run_beyond_tolerance_arm(case_seed, &g, &mut cov);
                if ratio < 16 || matches!((n_parity, io_align), (1, 512) | (2, 4096) | (3, 512)) {
                    unsettled_param_fuzz::run_unsettled_write_arm(case_seed, &g, &mut cov);
                }

                case_idx += 1;
            }
        }
    }

    assert_eq!(cov.cases, 18);
    assert_eq!(cov.p1, 6);
    assert_eq!(cov.p2, 6);
    assert_eq!(cov.p3, 6);
    assert_eq!(cov.ratio1, 6);
    assert_eq!(cov.ratio4, 6);
    assert_eq!(cov.ratio16, 6);
    assert_eq!(cov.align512_non4k_tail, 9);
    assert_eq!(cov.align4096_partial_tail, 9);
    assert_eq!(cov.ragged_allowlist_cases, 6);
    assert_eq!(cov.final_partial_unrecoverable_cases, 6);
    assert_eq!(cov.partial_return_within_tolerance_cases, 6);
    assert_eq!(cov.recover_final_transient_retry, 6);
    assert!(cov.transient_parity_write_unsettled > 0);
    assert!(cov.unflushed_failed_data_unsettled > 0);
    assert_eq!(cov.clear_idle_race_preserved_unsettled, 6);
    assert_eq!(cov.ragged_allowlist_align_mask, 0b11);
    assert_eq!(cov.ragged_allowlist_ratio_mask, 0b111);
    assert_eq!(cov.final_partial_unrec_align_mask, 0b11);
    assert_eq!(cov.final_partial_unrec_ratio_mask, 0b111);
    assert_eq!(cov.partial_return_align_mask, 0b11);
    assert_eq!(cov.partial_return_ratio_mask, 0b111);
    assert_eq!(cov.recover_transient_align_mask, 0b11);
    assert_eq!(cov.transient_parity_align_mask, 0b11);
    assert_eq!(cov.unflushed_failed_align_mask, 0b11);
    eprintln!("[sim_recovery_unsettled_dirty_sweep] coverage: {cov:?}");
}
