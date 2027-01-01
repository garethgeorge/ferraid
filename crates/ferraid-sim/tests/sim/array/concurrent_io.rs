//! Phase 6 deterministic stress tests for zero-alloc concurrent per-disk I/O
//! and minimal-parity decode under staggered `FaultAction::DelaySteps(k)` and
//! mixed fatal/transient error injection:
//!
//! (a) Concurrent `ArrayCore::write` rollback when `parity[0]` fails transiently
//!     while higher-index `parity[1]` (and `parity[2]`) complete `Ok(())` —
//!     verifying drain-all completion, full rollback of ALL written parities
//!     (not just `..failed_j`), codeword consistency, and unsettled dirty pinning.
//! (b) Minimal-parity reconstruction with `P` fatal read -> `Q` fallback —
//!     verifying surviving data shards are preserved (read once), `P` is marked
//!     Failed, data is intact, and `R` sees zero reads and zero spurious
//!     `reconstructed_bytes`.
//! (c) Parity rebuild with all data healthy — verifying **0** parity reads on
//!     healthy parity siblings (`dev_reads == 0`), zero inflation of
//!     `reconstructed_bytes` on healthy parity disks, and degraded parity
//!     rebuild reading only `m_d` healthy parities.
//! (d) Out-of-order concurrent `flush` / `flush_all` / `scrub` / `verify` /
//!     `recover` completions with staggered delays, mixed fatal/transient
//!     errors, and mid-batch scrub cancellation draining cleanly.

use std::cell::RefCell;
use std::rc::Rc;

use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, DevError, MaybeFilled};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_sim::testkit::{
    RigParams, SimRig, check_parity, create_intent, drive, intent_dev_len, parity_dev_len, pcover,
    power_cut_all,
};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;

const STEP: u64 = 16 * 1024;
const REGION: u64 = 64 * 1024;
const UUID: [u8; 16] = [0x66; 16];

fn params() -> RigParams {
    RigParams::new(REGION, UUID)
}

fn metrics_for(core: &ArrayCore<SimDev>, disk: DiskRef) -> DiskMetrics {
    core.disk_metrics()
        .into_iter()
        .find(|(d, _)| *d == disk)
        .expect("disk exists")
        .1
}

fn payload(master: u64, tag: &str, len: usize) -> Vec<u8> {
    let mut rng = substream(master, tag);
    (0..len).map(|_| rng.random()).collect()
}

async fn write_bytes(core: &ArrayCore<SimDev>, vdev: usize, off: u64, bytes: &[u8]) {
    let mut buf = AlignedBuf::new(bytes.len());
    buf.as_mut_slice().copy_from_slice(bytes);
    core.write(vdev, off, &buf).await.expect("write");
}

/// Seed every data disk with distinct deterministic non-zero content and settle.
async fn seed_all_disks(core: &ArrayCore<SimDev>, master: u64, data_lens: &[u64]) -> Vec<Vec<u8>> {
    let mut shadows = Vec::with_capacity(data_lens.len());
    for (v, &len) in data_lens.iter().enumerate() {
        let data = payload(master, &format!("init-d{v}"), len as usize);
        let mut off = 0u64;
        while off < len {
            let chunk = (len - off).min(STEP) as usize;
            write_bytes(core, v, off, &data[off as usize..off as usize + chunk]).await;
            off += chunk as u64;
        }
        shadows.push(data);
    }
    core.settle().await.expect("initial settle");
    shadows
}

// ---------------------------------------------------------------------------
// (a) Concurrent write rollback: parity[0] transient err + parity[1] Ok
// ---------------------------------------------------------------------------

#[test]
fn concurrent_write_parity0_transient_err_rolls_back_parity1_and_pins_unsettled() {
    let seed = sim_test_seed(
        "concurrent_write_parity0_transient_err_rolls_back_parity1_and_pins_unsettled",
    );
    let master = seed.get();
    let mut ex = SimExecutor::from_seed(master);
    let data_lens = vec![128 * 1024; 3]; // 3d2p, 2 regions

    let rig = drive(&mut ex, async move {
        SimRig::build(master, &data_lens, 2, params())
            .await
            .expect("build 3d2p")
    });
    let data_lens = vec![128 * 1024; 3];
    let shadows = {
        let core = rig.core.clone();
        let lens = data_lens.clone();
        drive(&mut ex, async move {
            seed_all_disks(&core, master, &lens).await
        })
    };

    // Snapshot per-disk write counters before the faulted concurrent write.
    let d0_before = metrics_for(&rig.core, DiskRef::Data(0));
    let p0_before = metrics_for(&rig.core, DiskRef::Parity(0));
    let p1_before = metrics_for(&rig.core, DiskRef::Parity(1));

    // Stagger Phase A concurrent reads (old_data + old_parity) out of order:
    // parity[0] slow (3), data[0] medium (1), parity[1] fast (0).
    rig.data[0].push_fault(OpKind::Read, FaultAction::DelaySteps(1));
    rig.parity[0].push_fault(OpKind::Read, FaultAction::DelaySteps(3));
    rig.parity[1].push_fault(OpKind::Read, FaultAction::DelaySteps(0));

    // Phase B writes:
    // - data[0] forward write succeeds (DelaySteps(0)); rollback write staggered (DelaySteps(4)).
    // - parity[0] fails transiently FAST (completes well before parity[1]).
    // - parity[1] forward write stays in flight for DelaySteps(4) AFTER parity[0] fails,
    //   proving drain-all completes parity[1] and sets wrote_parity[1] == true!
    // - parity[1] rollback write (DelaySteps(2)) restores old Q concurrently with data[0] rollback!
    rig.data[0].push_fault(OpKind::Write, FaultAction::DelaySteps(0));
    rig.data[0].push_fault(OpKind::Write, FaultAction::DelaySteps(4));
    rig.parity[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    rig.parity[1].push_fault(OpKind::Write, FaultAction::DelaySteps(4));
    rig.parity[1].push_fault(OpKind::Write, FaultAction::DelaySteps(2));

    let overwrite = payload(master, "overwrite-b", 4096);
    let write_res = {
        let core = rig.core.clone();
        let ov = overwrite.clone();
        drive(&mut ex, async move {
            let mut buf = AlignedBuf::new(ov.len());
            buf.as_mut_slice().copy_from_slice(&ov);
            core.write(0, 0, &buf).await
        })
    };
    assert!(
        matches!(
            write_res,
            Err(ArrayError::Dev(DevError::Io {
                transient: true,
                ..
            }))
        ),
        "expected transient write error from parity[0], got {write_res:?}"
    );

    // 1. All members remain Healthy (transient error rolled back cleanly).
    assert_eq!(rig.core.data_health(0), Some(DiskHealth::Healthy));
    assert_eq!(rig.core.failed_disk_count(), 0);

    // 2. Both data[0] AND parity[1] received 2 writes (forward + rollback);
    //    parity[0] received 1 failed write attempt (no rollback needed for it).
    let d0_after = metrics_for(&rig.core, DiskRef::Data(0));
    let p0_after = metrics_for(&rig.core, DiskRef::Parity(0));
    let p1_after = metrics_for(&rig.core, DiskRef::Parity(1));
    assert_eq!(d0_after.dev_writes - d0_before.dev_writes, 2);
    assert_eq!(p0_after.dev_writes - p0_before.dev_writes, 1);
    assert_eq!(p1_after.dev_writes - p1_before.dev_writes, 2);
    assert_eq!(d0_after.inflight, 0);
    assert_eq!(p0_after.inflight, 0);
    assert_eq!(p1_after.inflight, 0);

    // 3. Region 0 MUST be pinned unsettled so clear_idle(dwell=0) preserves the dirty bit.
    assert!(rig.core.dirty_region_union().get(0));
    let cleared = {
        let core = rig.core.clone();
        drive(&mut ex, async move { core.clear_idle(100_000, 0).await }).expect("clear_idle")
    };
    assert_eq!(
        cleared, 0,
        "unsettled region 0 must NOT be cleared by clear_idle even at dwell=0"
    );
    assert!(
        rig.core.dirty_region_union().get(0),
        "region 0 dirty bit must remain pinned after rollback"
    );

    // 4. Flush all devices and verify data[0] holds the original payload AND BOTH
    //    parity[0] and parity[1] are codeword-consistent (proving parity[1] WAS rolled back!).
    {
        let core = rig.core.clone();
        drive(&mut ex, async move { core.flush_all().await }).expect("flush_all");
    }
    let read_back = {
        let core = rig.core.clone();
        drive(&mut ex, async move {
            let mut rbuf = MaybeFilled::new_unfilled(4096);
            core.read(0, 0, &mut rbuf)
                .await
                .expect("read")
                .as_slice()
                .to_vec()
        })
    };
    assert_eq!(
        read_back,
        &shadows[0][..4096],
        "data[0] must be rolled back to original payload"
    );
    check_parity(&rig.data, &rig.parity, &data_lens, 2, None)
        .expect("both P and Q must match original data after rollback");

    let ver = {
        let core = rig.core.clone();
        drive(&mut ex, async move { core.verify_step(u64::MAX).await }).expect("verify")
    };
    assert!(ver.progress.done);
    assert_eq!(ver.mismatched_bytes, 0);
}

#[test]
fn concurrent_write_3p_mixed_transient_fatal_and_ok_rolls_back_higher_parity() {
    let seed =
        sim_test_seed("concurrent_write_3p_mixed_transient_fatal_and_ok_rolls_back_higher_parity");
    let master = seed.get();
    let mut ex = SimExecutor::from_seed(master);
    let data_lens = vec![128 * 1024; 3]; // 3d3p

    let rig = drive(&mut ex, async move {
        SimRig::build(master, &data_lens, 3, params())
            .await
            .expect("build 3d3p")
    });
    let data_lens = vec![128 * 1024; 3];
    let shadows = {
        let core = rig.core.clone();
        let lens = data_lens.clone();
        drive(&mut ex, async move {
            seed_all_disks(&core, master, &lens).await
        })
    };

    let p2_before = metrics_for(&rig.core, DiskRef::Parity(2));

    // Concurrent parity writes:
    // - parity[0] (P): transient error (triggers rollback)
    // - parity[1] (Q): fatal error (self-marks Failed, must NOT be rolled back)
    // - parity[2] (R): slow DelaySteps(4) Ok (MUST drain and MUST be rolled back!)
    rig.parity[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    rig.parity[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    rig.parity[2].push_fault(OpKind::Write, FaultAction::DelaySteps(4));
    rig.parity[2].push_fault(OpKind::Write, FaultAction::DelaySteps(1));

    let overwrite = payload(master, "overwrite-3p", 4096);
    let write_res = {
        let core = rig.core.clone();
        let ov = overwrite.clone();
        drive(&mut ex, async move {
            let mut buf = AlignedBuf::new(ov.len());
            buf.as_mut_slice().copy_from_slice(&ov);
            core.write(0, 0, &buf).await
        })
    };
    assert!(matches!(
        write_res,
        Err(ArrayError::Dev(DevError::Io {
            transient: true,
            ..
        }))
    ));

    // Q is Failed; P and R remain Healthy; R received 2 writes (forward + rollback).
    let health = rig.core.health();
    assert!(health.contains(&(DiskRef::Parity(0), DiskHealth::Healthy)));
    assert!(health.contains(&(DiskRef::Parity(1), DiskHealth::Failed)));
    assert!(health.contains(&(DiskRef::Parity(2), DiskHealth::Healthy)));
    let p2_after = metrics_for(&rig.core, DiskRef::Parity(2));
    assert_eq!(p2_after.dev_writes - p2_before.dev_writes, 2);

    // Region 0 stays pinned unsettled.
    assert_eq!(
        drive(&mut ex, {
            let c = rig.core.clone();
            async move { c.clear_idle(100_000, 0).await }
        })
        .expect("clear_idle"),
        0
    );
    assert!(rig.core.dirty_region_union().get(0));

    // Flush and audit surviving P (0) and R (2): both match original data!
    drive(&mut ex, {
        let c = rig.core.clone();
        async move { c.flush_all().await }
    })
    .expect("flush_all");
    let read_back = drive(&mut ex, {
        let c = rig.core.clone();
        async move {
            let mut rbuf = MaybeFilled::new_unfilled(4096);
            c.read(0, 0, &mut rbuf)
                .await
                .expect("read")
                .as_slice()
                .to_vec()
        }
    });
    assert_eq!(read_back, &shadows[0][..4096]);
    check_parity(&rig.data, &rig.parity, &data_lens, 3, Some(&[0, 2]))
        .expect("surviving P and R must both match original data after rollback");
}

// ---------------------------------------------------------------------------
// (b) Minimal-parity decode: P fatal read -> Q fallback without touching R
// ---------------------------------------------------------------------------

#[test]
fn minimal_parity_decode_p_fatal_falls_back_to_q_preserving_survivors_and_skipping_r() {
    let seed = sim_test_seed(
        "minimal_parity_decode_p_fatal_falls_back_to_q_preserving_survivors_and_skipping_r",
    );
    let master = seed.get();
    let mut ex = SimExecutor::from_seed(master);
    let data_lens = vec![64 * 1024; 4]; // 4d3p, 64 KiB

    let rig = drive(&mut ex, async move {
        SimRig::build(master, &data_lens, 3, params())
            .await
            .expect("build 4d3p")
    });
    let data_lens = vec![64 * 1024; 4];
    let shadows = {
        let core = rig.core.clone();
        let lens = data_lens.clone();
        drive(&mut ex, async move {
            seed_all_disks(&core, master, &lens).await
        })
    };

    // Fail Data(1), then snapshot every disk's counters.
    rig.core.fail_disk(DiskRef::Data(1));
    let before: Vec<(DiskRef, DiskMetrics)> = rig.core.disk_metrics();
    let delta = |after: &ArrayCore<SimDev>, dref: DiskRef| -> (u64, u64) {
        let b = before.iter().find(|(r, _)| *r == dref).unwrap().1;
        let a = metrics_for(after, dref);
        (
            a.dev_reads - b.dev_reads,
            a.reconstructed_bytes - b.reconstructed_bytes,
        )
    };

    // Stagger surviving data reads; make P (parity[0]) fail fatally BEFORE slow
    // data[3] (DelaySteps(5)) completes; make Q (parity[1]) succeed after DelaySteps(2).
    rig.data[0].push_fault(OpKind::Read, FaultAction::DelaySteps(3));
    rig.data[2].push_fault(OpKind::Read, FaultAction::DelaySteps(1));
    rig.data[3].push_fault(OpKind::Read, FaultAction::DelaySteps(5));
    rig.parity[0].push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
    rig.parity[1].push_fault(OpKind::Read, FaultAction::DelaySteps(2));

    // Degraded read of 16 KiB on Data(1).
    let got = drive(&mut ex, {
        let c = rig.core.clone();
        async move {
            let mut rbuf = MaybeFilled::new_unfilled(STEP as usize);
            c.read(1, 0, &mut rbuf)
                .await
                .expect("degraded read with Q fallback")
                .as_slice()
                .to_vec()
        }
    });
    assert_eq!(got, &shadows[1][..STEP as usize]);

    // P must be marked Failed; Q and R stay Healthy.
    let health = rig.core.health();
    assert!(health.contains(&(DiskRef::Parity(0), DiskHealth::Failed)));
    assert!(health.contains(&(DiskRef::Parity(1), DiskHealth::Healthy)));
    assert!(health.contains(&(DiskRef::Parity(2), DiskHealth::Healthy)));

    // Surviving data disks were each read EXACTLY ONCE (already-read shards preserved!).
    assert_eq!(delta(&rig.core, DiskRef::Data(0)), (1, 0));
    assert_eq!(delta(&rig.core, DiskRef::Data(2)), (1, 0));
    assert_eq!(delta(&rig.core, DiskRef::Data(3)), (1, 0));
    // Target Data(1) had 0 physical reads and STEP reconstructed bytes.
    assert_eq!(delta(&rig.core, DiskRef::Data(1)), (0, STEP));
    // P attempted 1 read (failed fatally), 0 reconstructed.
    assert_eq!(delta(&rig.core, DiskRef::Parity(0)), (1, 0));
    // Q served the fallback with 1 read and 0 reconstructed.
    assert_eq!(delta(&rig.core, DiskRef::Parity(1)), (1, 0));
    // R was NEVER read and NEVER had reconstructed_bytes bumped!
    assert_eq!(delta(&rig.core, DiskRef::Parity(2)), (0, 0));

    // Also test a mid-reconstruction fatal DATA read error on 4d3p:
    // Start fresh with Data(0) failed; P succeeds, Data(2) fails fatally during
    // Round 1 -> preserved Data(1), Data(3), P are NOT re-read; fallback reads
    // ONLY Q (never R!) to solve the 2-erasure system {Data(0), Data(2)}!
    let rig2 = drive(&mut ex, {
        let lens = data_lens.clone();
        async move {
            SimRig::build(master ^ 0xB2, &lens, 3, params())
                .await
                .expect("build 4d3p #2")
        }
    });
    let shadows2 = {
        let core = rig2.core.clone();
        let lens = data_lens.clone();
        drive(&mut ex, async move {
            seed_all_disks(&core, master ^ 0xB2, &lens).await
        })
    };
    rig2.core.fail_disk(DiskRef::Data(0));
    let before2: Vec<(DiskRef, DiskMetrics)> = rig2.core.disk_metrics();
    let delta2 = |dref: DiskRef| -> (u64, u64) {
        let b = before2.iter().find(|(r, _)| *r == dref).unwrap().1;
        let a = metrics_for(&rig2.core, dref);
        (
            a.dev_reads - b.dev_reads,
            a.reconstructed_bytes - b.reconstructed_bytes,
        )
    };

    rig2.data[1].push_fault(OpKind::Read, FaultAction::DelaySteps(3));
    rig2.data[2].push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
    rig2.data[3].push_fault(OpKind::Read, FaultAction::DelaySteps(1));
    rig2.parity[0].push_fault(OpKind::Read, FaultAction::DelaySteps(4));
    rig2.parity[1].push_fault(OpKind::Read, FaultAction::DelaySteps(2));

    let got2 = drive(&mut ex, {
        let c = rig2.core.clone();
        async move {
            let mut rbuf = MaybeFilled::new_unfilled(STEP as usize);
            c.read(0, STEP, &mut rbuf)
                .await
                .expect("2-erasure fallback read via P+Q")
                .as_slice()
                .to_vec()
        }
    });
    assert_eq!(got2, &shadows2[0][STEP as usize..(2 * STEP) as usize]);

    assert_eq!(rig2.core.data_health(2), Some(DiskHealth::Failed));
    assert_eq!(delta2(DiskRef::Data(1)), (1, 0));
    assert_eq!(delta2(DiskRef::Data(3)), (1, 0));
    assert_eq!(delta2(DiskRef::Parity(0)), (1, 0));
    assert_eq!(delta2(DiskRef::Parity(1)), (1, 0));
    assert_eq!(delta2(DiskRef::Parity(2)), (0, 0)); // R untouched!
    assert_eq!(delta2(DiskRef::Data(0)), (0, STEP));
    assert_eq!(delta2(DiskRef::Data(2)), (1, STEP)); // failed read + solved in 2x2 system
}

// ---------------------------------------------------------------------------
// (c) Parity rebuild with all data healthy: 0 parity reads & 0 sibling recon
// ---------------------------------------------------------------------------

#[test]
fn parity_rebuild_all_data_healthy_issues_zero_parity_reads_and_no_spurious_recon() {
    let seed = sim_test_seed(
        "parity_rebuild_all_data_healthy_issues_zero_parity_reads_and_no_spurious_recon",
    );
    let master = seed.get();
    let mut ex = SimExecutor::from_seed(master);
    let data_lens = vec![128 * 1024; 4]; // 4d3p, 8 x 16 KiB steps
    let total_steps = 128 * 1024 / STEP;
    let total_bytes = 128 * 1024;

    let mut rig = drive(&mut ex, {
        let lens = data_lens.clone();
        async move {
            SimRig::build(master, &lens, 3, params())
                .await
                .expect("build 4d3p")
        }
    });
    drive(&mut ex, {
        let core = rig.core.clone();
        let lens = data_lens.clone();
        async move { seed_all_disks(&core, master, &lens).await }
    });

    // Fail Q (Parity(1)) and install a fresh spare with all-dirty intent log.
    rig.core.fail_disk(DiskRef::Parity(1));
    let pc = pcover(&data_lens, 512);
    let spare_p = SimDev::new(parity_dev_len(pc, REGION), substream(master, "spare-q"));
    let spare_i = SimDev::new(intent_dev_len(pc, REGION), substream(master, "spare-qi"));
    let spare_log = drive(&mut ex, {
        let si = spare_i.clone();
        async move {
            create_intent(&si, REGION, pc, UUID, true)
                .await
                .expect("create spare intent")
        }
    });
    rig.core
        .replace_parity_disk(1, spare_p.clone(), spare_log)
        .expect("replace Q");
    rig.parity[1] = spare_p;
    rig.intents[1] = spare_i;

    // Stagger data reads across steps so they complete out of order.
    for g in 0..total_steps {
        rig.data[0].push_fault(OpKind::Read, FaultAction::DelaySteps(((g + 3) % 5) as u32));
        rig.data[1].push_fault(OpKind::Read, FaultAction::DelaySteps(((g + 1) % 4) as u32));
        rig.data[2].push_fault(OpKind::Read, FaultAction::DelaySteps(((g + 2) % 3) as u32));
        rig.data[3].push_fault(OpKind::Read, FaultAction::DelaySteps(0));
    }

    let p0_before = metrics_for(&rig.core, DiskRef::Parity(0));
    let p1_before = metrics_for(&rig.core, DiskRef::Parity(1));
    let p2_before = metrics_for(&rig.core, DiskRef::Parity(2));
    let d_before: Vec<DiskMetrics> = (0..4)
        .map(|i| metrics_for(&rig.core, DiskRef::Data(i)))
        .collect();

    let rep = drive(&mut ex, {
        let c = rig.core.clone();
        async move {
            loop {
                let r = c.parity_sync_step(STEP).await?;
                if r.progress.done {
                    return Ok::<_, ArrayError>(r);
                }
            }
        }
    })
    .expect("rebuild Q");
    assert!(rep.progress.done);
    assert_eq!(rep.progress.cursor, total_bytes);

    let p0_after = metrics_for(&rig.core, DiskRef::Parity(0));
    let p1_after = metrics_for(&rig.core, DiskRef::Parity(1));
    let p2_after = metrics_for(&rig.core, DiskRef::Parity(2));

    // Healthy parity siblings P and R MUST see ZERO reads and ZERO reconstructed_bytes!
    assert_eq!(
        p0_after.dev_reads - p0_before.dev_reads,
        0,
        "healthy P must receive 0 reads during all-data-healthy Q rebuild"
    );
    assert_eq!(
        p2_after.dev_reads - p2_before.dev_reads,
        0,
        "healthy R must receive 0 reads during all-data-healthy Q rebuild"
    );
    assert_eq!(
        p0_after.reconstructed_bytes - p0_before.reconstructed_bytes,
        0,
        "healthy P must NOT inflate reconstructed_bytes"
    );
    assert_eq!(
        p2_after.reconstructed_bytes - p2_before.reconstructed_bytes,
        0,
        "healthy R must NOT inflate reconstructed_bytes"
    );

    // Target Q wrote and reconstructed every byte and promoted Healthy.
    assert!(
        rig.core
            .health()
            .contains(&(DiskRef::Parity(1), DiskHealth::Healthy))
    );
    assert_eq!(p1_after.dev_writes - p1_before.dev_writes, total_steps);
    assert_eq!(
        p1_after.reconstructed_bytes - p1_before.reconstructed_bytes,
        total_bytes
    );
    for (i, b) in d_before.iter().enumerate() {
        let a = metrics_for(&rig.core, DiskRef::Data(i as u32));
        assert_eq!(a.dev_reads - b.dev_reads, total_steps);
        assert_eq!(a.reconstructed_bytes - b.reconstructed_bytes, 0);
    }

    // All 3 parities must match the data codeword-for-codeword.
    check_parity(&rig.data, &rig.parity, &data_lens, 3, None)
        .expect("all 3 parities consistent after minimal-read Q rebuild");

    // Degraded parity rebuild: fail Data(0) AND Parity(1) (Q) on 4d3p ->
    // rebuilding Q reads ONLY Data(1..4) + P (1 parity), NEVER touching R!
    rig.core.fail_disk(DiskRef::Data(0));
    rig.core.fail_disk(DiskRef::Parity(1));
    let spare_p2 = SimDev::new(parity_dev_len(pc, REGION), substream(master, "spare-q2"));
    let spare_i2 = SimDev::new(intent_dev_len(pc, REGION), substream(master, "spare-qi2"));
    let spare_log2 = drive(&mut ex, {
        let si = spare_i2.clone();
        async move {
            create_intent(&si, REGION, pc, UUID, true)
                .await
                .expect("create spare intent 2")
        }
    });
    rig.core
        .replace_parity_disk(1, spare_p2.clone(), spare_log2)
        .expect("replace Q degraded");
    rig.parity[1] = spare_p2;
    rig.intents[1] = spare_i2;

    let p0_deg_before = metrics_for(&rig.core, DiskRef::Parity(0));
    let p2_deg_before = metrics_for(&rig.core, DiskRef::Parity(2));

    let rep2 = drive(&mut ex, {
        let c = rig.core.clone();
        async move {
            loop {
                let r = c.parity_sync_step(STEP).await?;
                if r.progress.done {
                    return Ok::<_, ArrayError>(r);
                }
            }
        }
    })
    .expect("degraded Q rebuild");
    assert!(rep2.progress.done);

    let p0_deg_after = metrics_for(&rig.core, DiskRef::Parity(0));
    let p2_deg_after = metrics_for(&rig.core, DiskRef::Parity(2));
    assert_eq!(
        p0_deg_after.dev_reads - p0_deg_before.dev_reads,
        total_steps
    );
    assert_eq!(
        p0_deg_after.reconstructed_bytes - p0_deg_before.reconstructed_bytes,
        0
    );
    assert_eq!(
        p2_deg_after.dev_reads - p2_deg_before.dev_reads,
        0,
        "R must remain untouched during 1-data-missing Q rebuild"
    );
    assert_eq!(
        p2_deg_after.reconstructed_bytes - p2_deg_before.reconstructed_bytes,
        0
    );
    check_parity(&rig.data, &rig.parity, &data_lens, 3, None)
        .expect("rebuilt Q matches codeword even under degraded data");
}

// ---------------------------------------------------------------------------
// (d) Out-of-order concurrent flush / scrub / verify / recover completions
// ---------------------------------------------------------------------------

#[test]
fn out_of_order_concurrent_flush_and_flush_all_preserve_error_semantics() {
    let seed =
        sim_test_seed("out_of_order_concurrent_flush_and_flush_all_preserve_error_semantics");
    let master = seed.get();
    let mut ex = SimExecutor::from_seed(master);
    let data_lens = vec![64 * 1024; 4]; // 4d3p

    let rig = drive(&mut ex, {
        let lens = data_lens.clone();
        async move {
            SimRig::build(master, &lens, 3, params())
                .await
                .expect("build 4d3p")
        }
    });
    drive(&mut ex, {
        let core = rig.core.clone();
        let lens = data_lens.clone();
        async move { seed_all_disks(&core, master, &lens).await }
    });

    // 1. Out-of-order healthy `flush(vdev)`: data slow (4), P medium (2), Q fast (0), R slow (5).
    let w = payload(master, "flush-w", 4096);
    drive(&mut ex, {
        let c = rig.core.clone();
        let w = w.clone();
        async move { write_bytes(&c, 0, 0, &w).await }
    });
    rig.data[0].push_fault(OpKind::Flush, FaultAction::DelaySteps(4));
    rig.parity[0].push_fault(OpKind::Flush, FaultAction::DelaySteps(2));
    rig.parity[1].push_fault(OpKind::Flush, FaultAction::DelaySteps(0));
    rig.parity[2].push_fault(OpKind::Flush, FaultAction::DelaySteps(5));

    let flushes_before: Vec<u64> = (0..4)
        .map(|i| metrics_for(&rig.core, DiskRef::Data(i)).dev_flushes)
        .chain((0..3).map(|j| metrics_for(&rig.core, DiskRef::Parity(j)).dev_flushes))
        .collect();
    drive(&mut ex, {
        let c = rig.core.clone();
        async move { c.flush(0).await }
    })
    .expect("concurrent flush(0)");
    assert_eq!(
        metrics_for(&rig.core, DiskRef::Data(0)).dev_flushes - flushes_before[0],
        1
    );
    for (i, &before) in flushes_before[..4].iter().enumerate().skip(1) {
        assert_eq!(
            metrics_for(&rig.core, DiskRef::Data(i as u32)).dev_flushes - before,
            0
        );
    }
    for (j, &before) in flushes_before[4..7].iter().enumerate() {
        assert_eq!(
            metrics_for(&rig.core, DiskRef::Parity(j as u32)).dev_flushes - before,
            1
        );
    }

    // 2. Mixed error on `flush(1)`: data[1] transient err (fast), parity[0] fatal err,
    //    parity[1] slow Ok (DelaySteps(5)), parity[2] Ok (DelaySteps(2)).
    //    Data-first error must be returned, parity[0] degraded to Failed, parity[1] drained!
    let p1_flushes = metrics_for(&rig.core, DiskRef::Parity(1)).dev_flushes;
    rig.data[1].push_fault(OpKind::Flush, FaultAction::ErrIo { transient: true });
    rig.parity[0].push_fault(OpKind::Flush, FaultAction::ErrIo { transient: false });
    rig.parity[1].push_fault(OpKind::Flush, FaultAction::DelaySteps(5));
    rig.parity[2].push_fault(OpKind::Flush, FaultAction::DelaySteps(2));

    let flush_err = drive(&mut ex, {
        let c = rig.core.clone();
        async move { c.flush(1).await }
    });
    assert!(matches!(
        flush_err,
        Err(ArrayError::Dev(DevError::Io {
            transient: true,
            ..
        }))
    ));
    assert_eq!(rig.core.data_health(1), Some(DiskHealth::Healthy));
    assert!(
        rig.core
            .health()
            .contains(&(DiskRef::Parity(0), DiskHealth::Failed))
    );
    assert_eq!(
        metrics_for(&rig.core, DiskRef::Parity(1)).dev_flushes - p1_flushes,
        1,
        "slow parity[1] flush must have drained to completion despite early data error"
    );
    assert_eq!(rig.core.stats().inflight, 0);

    // 3. Out-of-order `flush_all` + `settle` across all 4 data + 2 surviving parities,
    //    followed by a power cut proving full durability.
    let w2 = payload(master, "flush-all-w", 4096);
    drive(&mut ex, {
        let c = rig.core.clone();
        let w2 = w2.clone();
        async move { write_bytes(&c, 2, STEP, &w2).await }
    });
    for (i, d) in [6u32, 1, 4, 0].into_iter().enumerate() {
        rig.data[i].push_fault(OpKind::Flush, FaultAction::DelaySteps(d));
    }
    rig.parity[1].push_fault(OpKind::Flush, FaultAction::DelaySteps(5));
    rig.parity[2].push_fault(OpKind::Flush, FaultAction::DelaySteps(2));

    drive(&mut ex, {
        let c = rig.core.clone();
        async move { c.settle().await }
    })
    .expect("concurrent settle");
    power_cut_all(&rig);
    check_parity(&rig.data, &rig.parity, &data_lens, 3, Some(&[1, 2]))
        .expect("durable surviving parities consistent after out-of-order settle + power cut");
}

#[test]
fn out_of_order_concurrent_verify_scrub_and_cancel_drain_cleanly() {
    let seed = sim_test_seed("out_of_order_concurrent_verify_scrub_and_cancel_drain_cleanly");
    let master = seed.get();
    let mut ex = SimExecutor::from_seed(master);
    let data_lens = vec![64 * 1024; 4]; // 4d3p, 64 KiB

    let rig = drive(&mut ex, {
        let lens = data_lens.clone();
        async move {
            SimRig::build(master, &lens, 3, params())
                .await
                .expect("build 4d3p")
        }
    });
    drive(&mut ex, {
        let core = rig.core.clone();
        let lens = data_lens.clone();
        async move { seed_all_disks(&core, master, &lens).await }
    });

    // Corrupt offset 0 on P and offset 2*STEP on R.
    let mut corrupt_rng = substream(master, "corrupt");
    rig.parity[0].corrupt_durable(0, 32, &mut corrupt_rng);
    rig.parity[2].corrupt_durable(2 * STEP, 32, &mut corrupt_rng);

    // 1. Out-of-order concurrent `verify_step` across all 4+3=7 disks.
    for g in 0..4u32 {
        for (i, delay) in [5u32, 1, 4, 0].into_iter().enumerate() {
            rig.data[i].push_fault(OpKind::Read, FaultAction::DelaySteps((delay + g) % 6));
        }
        for (j, delay) in [3u32, 6, 1].into_iter().enumerate() {
            rig.parity[j].push_fault(OpKind::Read, FaultAction::DelaySteps((delay + g) % 7));
        }
    }
    let ver = drive(&mut ex, {
        let c = rig.core.clone();
        async move {
            loop {
                let r = c.verify_step(STEP).await?;
                if r.progress.done {
                    return Ok::<_, ArrayError>(r);
                }
            }
        }
    })
    .expect("concurrent verify");
    assert!(ver.progress.done);
    assert_eq!(ver.clean_bytes, 2 * STEP);
    assert_eq!(ver.mismatched_bytes, 2 * STEP);
    assert_eq!(ver.mismatches.items, vec![0, 2 * STEP]);
    assert_eq!(rig.core.stats().inflight, 0);

    // 2. Mid-batch scrub cancellation: arm slow read on parity[2], step the
    //    executor until the concurrent N+P read batch is actively in flight
    //    (`inflight > 0`), cancel scrub synchronously mid-batch, and drive to
    //    completion -> batch MUST drain cleanly and return Err(Cancelled) with
    //    `inflight == 0` on EVERY seed!
    rig.data[0].push_fault(OpKind::Read, FaultAction::DelaySteps(1));
    rig.parity[2].push_fault(OpKind::Read, FaultAction::DelaySteps(6));
    let cancel_out: Rc<RefCell<Option<Result<_, ArrayError>>>> = Rc::new(RefCell::new(None));
    {
        let core = rig.core.clone();
        let out = Rc::clone(&cancel_out);
        ex.spawn(async move {
            *out.borrow_mut() = Some(core.scrub_step(10 * STEP).await);
        });
    }
    ex.step();
    ex.step();
    assert!(
        rig.core.stats().inflight > 0,
        "scrub read batch must still be in flight when cancel_scrub fires"
    );
    assert!(
        rig.core.cancel_scrub().is_some(),
        "active scrub must be cancelled mid-batch"
    );
    ex.run_until_stalled();
    assert!(ex.is_idle());
    assert!(
        matches!(
            cancel_out.borrow().as_ref(),
            Some(Err(ArrayError::Cancelled))
        ),
        "expected Cancelled after in-flight scrub batch drained, got {:?}",
        cancel_out.borrow()
    );
    assert_eq!(rig.core.stats().inflight, 0);

    // 3. Full out-of-order concurrent `scrub_step` (staggered reads, staggered repair
    //    writes at 0 & 2*STEP, and staggered end-of-scrub parity flushes).
    for g in 0..4u32 {
        for (i, delay) in [4u32, 0, 3, 1].into_iter().enumerate() {
            rig.data[i].push_fault(OpKind::Read, FaultAction::DelaySteps((delay + g) % 5));
        }
        for (j, delay) in [5u32, 2, 6].into_iter().enumerate() {
            rig.parity[j].push_fault(OpKind::Read, FaultAction::DelaySteps((delay + g) % 7));
        }
    }
    for _ in 0..2 {
        rig.parity[0].push_fault(OpKind::Write, FaultAction::DelaySteps(4));
        rig.parity[1].push_fault(OpKind::Write, FaultAction::DelaySteps(1));
        rig.parity[2].push_fault(OpKind::Write, FaultAction::DelaySteps(3));
    }
    rig.parity[0].push_fault(OpKind::Flush, FaultAction::DelaySteps(3));
    rig.parity[1].push_fault(OpKind::Flush, FaultAction::DelaySteps(5));
    rig.parity[2].push_fault(OpKind::Flush, FaultAction::DelaySteps(1));

    let scrub = drive(&mut ex, {
        let c = rig.core.clone();
        async move {
            loop {
                let r = c.scrub_step(STEP).await?;
                if r.progress.done {
                    return Ok::<_, ArrayError>(r);
                }
            }
        }
    })
    .expect("concurrent scrub");
    assert!(scrub.progress.done);
    assert_eq!(scrub.clean_bytes, 2 * STEP);
    assert_eq!(scrub.repaired_parity, 2);
    assert_eq!(rig.core.stats().inflight, 0);

    // Power cut proves end-of-scrub concurrent flushes persisted all repairs.
    power_cut_all(&rig);
    check_parity(&rig.data, &rig.parity, &data_lens, 3, None)
        .expect("all 3 parities durable and consistent after concurrent scrub");
}

#[test]
fn out_of_order_concurrent_recover_completes_with_mid_recovery_parity_failure() {
    let seed =
        sim_test_seed("out_of_order_concurrent_recover_completes_with_mid_recovery_parity_failure");
    let master = seed.get();
    let mut ex = SimExecutor::from_seed(master);
    let data_lens = vec![128 * 1024; 4]; // 4d3p, 2 regions (64 KiB each)

    let rig = drive(&mut ex, {
        let lens = data_lens.clone();
        async move {
            SimRig::build(master, &lens, 3, params())
                .await
                .expect("build 4d3p")
        }
    });
    // Write to both region 0 and region 1 without settling, then power-cut to
    // force a real dirty-region crash recovery.
    let w0 = payload(master, "rec-r0", STEP as usize);
    let w1 = payload(master, "rec-r1", STEP as usize);
    drive(&mut ex, {
        let c = rig.core.clone();
        let w0 = w0.clone();
        let w1 = w1.clone();
        async move {
            write_bytes(&c, 0, 0, &w0).await;
            write_bytes(&c, 2, REGION, &w1).await;
            // Flush data disks only (leaving parity dirty & potentially stale on power cut).
            c.flush_all().await.expect("flush");
        }
    });
    // Corrupt durable parity[1] and parity[2] so recovery genuinely has to rewrite them.
    let mut rng = substream(master, "rec-corrupt");
    rig.parity[1].corrupt_durable(0, 64, &mut rng);
    rig.parity[2].corrupt_durable(REGION, 64, &mut rng);
    power_cut_all(&rig);

    // Reopen on the post-crash images.
    let reopened = drive(&mut ex, {
        let data = rig.data.clone();
        let parity = rig.parity.clone();
        let intents = rig.intents.clone();
        let lens = data_lens.clone();
        async move {
            SimRig::reopen(data, parity, intents, &lens, 3, params())
                .await
                .expect("reopen")
        }
    });

    // Stagger concurrent N data reads across both 64 KiB regions, stagger P parity
    // writes, inject a fatal write error on parity[0] at region 1 while
    // parity[1] & parity[2] finish out of order, and stagger final parity flushes.
    for g in 0..2u32 {
        reopened.data[0].push_fault(OpKind::Read, FaultAction::DelaySteps((g + 4) % 5));
        reopened.data[1].push_fault(OpKind::Read, FaultAction::DelaySteps((g + 1) % 4));
        reopened.data[2].push_fault(OpKind::Read, FaultAction::DelaySteps((g + 2) % 3));
        reopened.data[3].push_fault(OpKind::Read, FaultAction::DelaySteps(0));
    }
    reopened.parity[0].push_fault(OpKind::Write, FaultAction::DelaySteps(2));
    reopened.parity[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: false });
    for g in 0..2u32 {
        reopened.parity[1].push_fault(OpKind::Write, FaultAction::DelaySteps((g + 3) % 5));
        reopened.parity[2].push_fault(OpKind::Write, FaultAction::DelaySteps((g + 1) % 4));
    }
    reopened.parity[1].push_fault(OpKind::Flush, FaultAction::DelaySteps(4));
    reopened.parity[2].push_fault(OpKind::Flush, FaultAction::DelaySteps(1));

    let rep = drive(&mut ex, {
        let c = reopened.core.clone();
        async move { c.recover().await }
    })
    .expect("concurrent recover degrades failed P and completes on Q+R");
    assert!(rep.progress.done);
    assert!(!rep.was_clean);
    assert_eq!(rep.bytes_rewritten, 128 * 1024);
    assert_eq!(rep.unrecoverable_bytes, 0);
    assert_eq!(reopened.core.stats().inflight, 0);

    // P failed mid-recovery; Q and R survived, flushed durably, and match data!
    assert!(
        reopened
            .core
            .health()
            .contains(&(DiskRef::Parity(0), DiskHealth::Failed))
    );
    assert!(
        reopened
            .core
            .health()
            .contains(&(DiskRef::Parity(1), DiskHealth::Healthy))
    );
    assert!(
        reopened
            .core
            .health()
            .contains(&(DiskRef::Parity(2), DiskHealth::Healthy))
    );
    assert!(reopened.core.dirty_region_union().is_empty());

    power_cut_all(&reopened);
    check_parity(
        &reopened.data,
        &reopened.parity,
        &data_lens,
        3,
        Some(&[1, 2]),
    )
    .expect("surviving Q and R must be durable and codeword-consistent after concurrent recover");
}
