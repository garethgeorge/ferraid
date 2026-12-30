//! Deterministic simulator tests for telemetry, error accounting, read-only
//! verify, cooperative job control, and rebuild checkpoints:
//! 1. Exact `guest_*`, `dev_*`, and `intent_*` counter & byte ratios under RMW
//!    writes (clean vs steady-state dirty), guest flushes, healthy reads,
//!    degraded reads, rebuild, scrub, and read-only verify.
//! 2. RAII `inflight` drop-cancellation safety and `CoreDiskError` /
//!    `transient_errors` / `last_error` recording on `ManagedDisk` and
//!    `IntentMeteredDev`.
//! 3. `External` `IntentError::Dev` (write and flush faults, `DegradeIntent`
//!    and `FailClosed`) bumping `intent_errors` + `last_error` and latching
//!    `intent_degraded` without failing healthy parity disks, contrasted with
//!    `OnParityDisk`.
//! 4. Read-only `verify_step`, `verify_report`, partial-final-tail handling,
//!    mismatch sample capping, and `cancel_verify`.
//! 5. `cancel_scrub` and `cancel_rebuild` (data and parity) cleanly resetting
//!    active ops and returning rebuilding members to `Failed`.
//! 6. Mid-rebuild simulated crash at persisted `RebuildState::cursor_bytes`
//!    resumed via `replace_disk_at_cursor` reconstructing the full disk matching
//!    the oracle 100% (both data and parity rebuilds, plus `start == total`
//!    and `start > total` boundary checks).

use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

use ferraid_core::array::{
    ArrayCore, ArrayError, ArrayStats, DiskHealth, ExternalIntentErrorPolicy, IntentLocation,
    OpKind, ParityMemberInit, VERIFY_MISMATCH_SAMPLE_CAP,
};
use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError};
use ferraid_core::checkpoints::{
    DecodedTaskCheckpoints, ResumeDecision, TaskCheckpoint, TaskCheckpoints, TaskKind,
    compute_resume_plan,
};
use ferraid_core::disk::{DevErrorClass, DiskMetrics, IntentMeteredDev, IoOpKind};
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::intent::{IntentError, IntentLog, IntentParams, device_len_required};
use ferraid_core::layout::ArrayLayout;
use ferraid_core::meta::MemberRole;
use ferraid_core::meta::MemberState;
use ferraid_core::parity::ParityKind;
use ferraid_proto::telemetry::{LatencyHist, compute_array_totals, compute_disk_rates};
use ferraid_sim::testkit::{
    RigParams, SimRig, check_parity, create_intent, data_inits, drive, health_for, intent_dev_len,
    make_buf, max_io_align, metrics_for, open_or_recreate_intent, open_sim_core, parity_dev_len,
    pcover, verify_all,
};
use ferraid_sim::{FaultAction, OpKind as DevOp, SimDev, SimExecutor, sim_test_seed, substream};

const CHUNK: u64 = 4096;
const REGION: u64 = 16 * 1024;
const UUID: [u8; 16] = [0xD2; 16];

fn assert_stats_sum_with_retired<D: BlockDev>(core: &ArrayCore<D>, retired: ArrayStats) {
    let stats = core.stats();
    let mut expected = retired;
    for (_, m) in core.disk_metrics() {
        expected.guest_reads += m.guest_reads;
        expected.guest_writes += m.guest_writes;
        expected.guest_read_bytes += m.guest_read_bytes;
        expected.guest_write_bytes += m.guest_write_bytes;
        expected.degraded_reads += m.degraded_reads;
        expected.reconstructed_bytes += m.reconstructed_bytes;
        expected.dev_reads += m.dev_reads;
        expected.dev_writes += m.dev_writes;
        expected.dev_read_bytes += m.dev_read_bytes;
        expected.dev_write_bytes += m.dev_write_bytes;
        expected.dev_flushes += m.dev_flushes;
        expected.intent_reads += m.intent_reads;
        expected.intent_writes += m.intent_writes;
        expected.intent_bytes += m.intent_bytes;
        expected.intent_read_bytes += m.intent_read_bytes;
        expected.intent_write_bytes += m.intent_write_bytes;
        expected.intent_flushes += m.intent_flushes;
        expected.inflight = expected.inflight.saturating_add(m.inflight);
        expected.disks_failed += m.failed;
        expected.read_errors += m.read_errors;
        expected.write_errors += m.write_errors;
        expected.transient_errors += m.transient_errors;
        expected.intent_errors += m.intent_errors;
    }
    assert_eq!(
        stats, expected,
        "ArrayStats must equal retired_stats + sum of active DiskMetrics"
    );
    assert_eq!(
        stats.intent_bytes,
        stats.intent_read_bytes + stats.intent_write_bytes,
        "intent_bytes must equal intent_read_bytes + intent_write_bytes"
    );
}

fn assert_stats_sum_matches_disks<D: BlockDev>(core: &ArrayCore<D>) {
    assert_stats_sum_with_retired(core, ArrayStats::default());
}

// ============================================================================
// 1. Exact guest_* / dev_* / intent_* counter & byte ratios across workloads
// ============================================================================

#[test]
fn exact_counters_and_write_amp_rmw_degraded_rebuild_scrub_verify() {
    let _seed = sim_test_seed("exact_counters_and_write_amp_rmw_degraded_rebuild_scrub_verify");
    for &(n_data, n_parity) in &[(2usize, 1u32), (3usize, 2u32)] {
        let seed = _seed.derived(n_parity as u64);
        let data_lens = vec![32 * 1024; n_data]; // 32 KiB, 2 regions
        let params = RigParams::new(REGION, UUID);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, "counters");

        let mut rig = {
            let dl = data_lens.clone();
            drive(&mut ex, async move {
                SimRig::build(seed, &dl, n_parity, params).await
            })
            .expect("build rig")
        };
        let p = n_parity as u64;

        // Fresh array starts with all-zero counters.
        assert_eq!(rig.core.stats(), ArrayStats::default());

        // --- A. First RMW write to clean region 0 (4 KiB) ---
        let s0 = rig.core.stats();
        let wlen = 4096u64;
        let wbuf = make_buf(wlen as usize, &mut rng);
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.write(0, 0, &wbuf).await }).unwrap();
        }
        let s1 = rig.core.stats();
        assert_stats_sum_matches_disks(&rig.core);

        // Target data disk d0: 1 guest write + 1 dev read (old data) + 1 dev write (new data).
        let d0 = metrics_for(&rig.core, DiskRef::Data(0));
        assert_eq!(d0.guest_writes, 1);
        assert_eq!(d0.guest_write_bytes, wlen);
        assert_eq!(d0.guest_reads, 0);
        assert_eq!(d0.dev_reads, 1);
        assert_eq!(d0.dev_read_bytes, wlen);
        assert_eq!(d0.dev_writes, 1);
        assert_eq!(d0.dev_write_bytes, wlen);
        assert_eq!(d0.intent_writes, 0);
        assert_eq!(d0.inflight, 0);

        // Untouched data disk d1: zero IO.
        let d1 = metrics_for(&rig.core, DiskRef::Data(1));
        assert_eq!(d1, DiskMetrics::default());

        // Each parity disk: 0 guest IO, 1 dev read + 1 dev write, PLUS 2 intent page writes
        // (bitmap page + clean-shutdown header clear) and 1 intent flush!
        for j in 0..n_parity {
            let pm = metrics_for(&rig.core, DiskRef::Parity(j));
            assert_eq!(pm.guest_writes, 0);
            assert_eq!(pm.guest_reads, 0);
            assert_eq!(pm.dev_reads, 1);
            assert_eq!(pm.dev_read_bytes, wlen);
            assert_eq!(pm.dev_writes, 1);
            assert_eq!(pm.dev_write_bytes, wlen);
            assert_eq!(pm.intent_writes, 2);
            assert_eq!(pm.intent_bytes, 2 * PAGE_SIZE as u64);
            assert_eq!(pm.intent_read_bytes, 0);
            assert_eq!(pm.intent_write_bytes, 2 * PAGE_SIZE as u64);
            assert_eq!(pm.intent_flushes, 1);
            assert_eq!(pm.intent_errors, 0);
            assert_eq!(pm.inflight, 0);
        }

        // Array-wide write amplification on clean-region first write:
        // ((1 + P) * 4096 + P * 2 * 4096) * 100 / 4096 = (1 + 3P) * 100.
        let t_first = compute_array_totals(&s0, &s1, 1000, None, None);
        assert_eq!(t_first.guest_write_iops, 1);
        assert_eq!(t_first.guest_write_bps, wlen);
        assert_eq!(t_first.dev_read_iops, 1 + p);
        assert_eq!(t_first.dev_write_iops, 1 + p);
        assert_eq!(t_first.intent_writes_per_sec, 2 * p);
        assert_eq!(t_first.intent_bps, 2 * p * PAGE_SIZE as u64);
        assert_eq!(t_first.write_amp_x100, Some(((1 + 3 * p) * 100) as u32));

        // --- B. Steady-state RMW write to ALREADY-DIRTY region 0 (8 KiB) ---
        let wlen2 = 8192u64;
        let wbuf2 = make_buf(wlen2 as usize, &mut rng);
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.write(0, 4096, &wbuf2).await }).unwrap();
        }
        let s2 = rig.core.stats();
        assert_stats_sum_matches_disks(&rig.core);

        // Zero intent IO on already-dirty region; exact (1 + P)x write amp!
        assert_eq!(s2.intent_writes - s1.intent_writes, 0);
        assert_eq!(s2.intent_bytes - s1.intent_bytes, 0);
        assert_eq!(s2.intent_flushes - s1.intent_flushes, 0);
        let t_steady = compute_array_totals(&s1, &s2, 1000, None, None);
        assert_eq!(t_steady.guest_write_iops, 1);
        assert_eq!(t_steady.guest_write_bps, wlen2);
        assert_eq!(t_steady.dev_read_iops, 1 + p);
        assert_eq!(t_steady.dev_write_iops, 1 + p);
        assert_eq!(t_steady.dev_write_bps, (1 + p) * wlen2);
        assert_eq!(t_steady.intent_writes_per_sec, 0);
        assert_eq!(t_steady.write_amp_x100, Some(((1 + p) * 100) as u32));

        // --- C. Guest flush ---
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.flush(0).await }).unwrap();
        }
        let s3 = rig.core.stats();
        assert_eq!(s3.dev_flushes - s2.dev_flushes, 1 + p);
        assert_eq!(s3.intent_flushes - s2.intent_flushes, 0);

        // --- D. Healthy read (8 KiB) ---
        {
            let c = rig.core.clone();
            drive(&mut ex, async move {
                let mut rbuf = AlignedBuf::new(8192);
                c.read(0, 4096, &mut rbuf).await
            })
            .unwrap();
        }
        let s4 = rig.core.stats();
        assert_eq!(s4.guest_reads - s3.guest_reads, 1);
        assert_eq!(s4.guest_read_bytes - s3.guest_read_bytes, 8192);
        assert_eq!(s4.dev_reads - s3.dev_reads, 1);
        assert_eq!(s4.dev_read_bytes - s3.dev_read_bytes, 8192);
        assert_eq!(s4.degraded_reads, 0);

        // --- E. Degraded read of 8 KiB on failed Data(0) ---
        let d0_before = metrics_for(&rig.core, DiskRef::Data(0));
        rig.core.fail_disk(DiskRef::Data(0));
        {
            let c = rig.core.clone();
            drive(&mut ex, async move {
                let mut rbuf = AlignedBuf::new(8192);
                c.read(0, 0, &mut rbuf).await
            })
            .unwrap();
        }
        let s5 = rig.core.stats();
        let d0_after = metrics_for(&rig.core, DiskRef::Data(0));
        assert_eq!(d0_after.guest_reads - d0_before.guest_reads, 1);
        assert_eq!(d0_after.guest_read_bytes - d0_before.guest_read_bytes, 8192);
        assert_eq!(d0_after.degraded_reads - d0_before.degraded_reads, 1);
        assert_eq!(
            d0_after.reconstructed_bytes - d0_before.reconstructed_bytes,
            8192
        );
        // Failed disk itself received ZERO physical reads!
        assert_eq!(d0_after.dev_reads - d0_before.dev_reads, 0);
        // Minimal-parity decode reads (n_data - 1) healthy data disks + only 1
        // healthy parity disk (`P`) = `n_data` disks in a single 8 KiB span
        // (extra healthy parities `Q`/`R` are neither read nor reconstructed).
        let minimal_survivors = n_data as u64;
        assert_eq!(s5.dev_reads - s4.dev_reads, minimal_survivors);
        assert_eq!(
            s5.dev_read_bytes - s4.dev_read_bytes,
            minimal_survivors * 8192
        );

        // --- F. Rebuild Data(0) ---
        // Capture evicted physical counters of Data(0) right before replace:
        // replacement archives physical counters into `retired_stats` and resets
        // them on the fresh spare while preserving vdev-scoped `guest_*`.
        let d0_evicted = metrics_for(&rig.core, DiskRef::Data(0));
        let retired_d0 = ArrayStats {
            dev_reads: d0_evicted.dev_reads,
            dev_writes: d0_evicted.dev_writes,
            dev_read_bytes: d0_evicted.dev_read_bytes,
            dev_write_bytes: d0_evicted.dev_write_bytes,
            dev_flushes: d0_evicted.dev_flushes,
            intent_reads: d0_evicted.intent_reads,
            intent_writes: d0_evicted.intent_writes,
            intent_bytes: d0_evicted.intent_bytes,
            intent_read_bytes: d0_evicted.intent_read_bytes,
            intent_write_bytes: d0_evicted.intent_write_bytes,
            intent_flushes: d0_evicted.intent_flushes,
            disks_failed: d0_evicted.failed,
            read_errors: d0_evicted.read_errors,
            write_errors: d0_evicted.write_errors,
            transient_errors: d0_evicted.transient_errors,
            intent_errors: d0_evicted.intent_errors,
            ..ArrayStats::default()
        };
        let total_chunks = data_lens[0] / CHUNK;
        let spare = SimDev::new(data_lens[0], substream(seed, "spare-d0"));
        rig.core.replace_data_disk(0, spare.clone()).unwrap();
        rig.data[0] = spare;

        let d0_pre_rb = metrics_for(&rig.core, DiskRef::Data(0));
        // Fresh spare starts with zero physical counters, while vdev-scoped guest
        // counters survive and array-wide `stats()` stays strictly monotonic!
        assert_eq!(d0_pre_rb.dev_reads, 0);
        assert_eq!(d0_pre_rb.dev_writes, 0);
        assert_eq!(d0_pre_rb.dev_read_bytes, 0);
        assert_eq!(d0_pre_rb.dev_write_bytes, 0);
        assert_eq!(d0_pre_rb.dev_flushes, 0);
        assert_eq!(d0_pre_rb.failed, 0);
        assert_eq!(d0_pre_rb.last_error, None);
        assert_eq!(d0_pre_rb.guest_reads, d0_evicted.guest_reads);
        assert_eq!(d0_pre_rb.guest_writes, d0_evicted.guest_writes);
        assert_eq!(d0_pre_rb.guest_read_bytes, d0_evicted.guest_read_bytes);
        assert_eq!(d0_pre_rb.guest_write_bytes, d0_evicted.guest_write_bytes);
        assert_eq!(d0_pre_rb.degraded_reads, d0_evicted.degraded_reads);
        assert_eq!(
            d0_pre_rb.reconstructed_bytes,
            d0_evicted.reconstructed_bytes
        );
        let s_pre_rb = rig.core.stats();
        assert_eq!(
            s_pre_rb, s5,
            "ArrayCore::stats() must be monotonic across replace"
        );
        {
            let c = rig.core.clone();
            let rep = drive(
                &mut ex,
                async move { c.data_rebuild_step(100 * CHUNK).await },
            )
            .unwrap();
            assert!(rep.progress.done);
        }
        let d0_post_rb = metrics_for(&rig.core, DiskRef::Data(0));
        let s_post_rb = rig.core.stats();
        assert_eq!(d0_post_rb.guest_writes - d0_pre_rb.guest_writes, 0);
        assert_eq!(d0_post_rb.dev_writes - d0_pre_rb.dev_writes, 1);
        assert_eq!(
            d0_post_rb.dev_write_bytes - d0_pre_rb.dev_write_bytes,
            data_lens[0]
        );
        assert_eq!(d0_post_rb.dev_flushes - d0_pre_rb.dev_flushes, 1);
        assert_eq!(
            d0_post_rb.reconstructed_bytes - d0_pre_rb.reconstructed_bytes,
            data_lens[0]
        );
        assert_eq!(s_post_rb.dev_reads - s_pre_rb.dev_reads, minimal_survivors);
        assert_eq!(
            s_post_rb.dev_read_bytes - s_pre_rb.dev_read_bytes,
            data_lens[0] * minimal_survivors
        );

        // Settle before verify/scrub so parity is completely clean.
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }

        // Corrupt 2 parity chunks directly on Parity(0).
        rig.parity[0].corrupt_durable(0, 16, &mut rng);
        rig.parity[0].corrupt_durable(3 * CHUNK, 16, &mut rng);
        let p0_before_verify = rig.parity[0].durable_snapshot();

        // --- G. Verify (strictly read-only!) ---
        let s_pre_ver = rig.core.stats();
        {
            let c = rig.core.clone();
            let vrep = drive(&mut ex, async move {
                loop {
                    let r = c.verify_step(CHUNK).await.unwrap();
                    if r.progress.done {
                        return r;
                    }
                }
            });
            assert!(vrep.progress.done);
            assert!(!vrep.aborted);
            assert_eq!(vrep.clean_bytes, data_lens[0] - 2 * CHUNK);
            assert_eq!(vrep.mismatched_bytes, 2 * CHUNK);
            assert_eq!(vrep.mismatches.items, vec![0, 3 * CHUNK]);
        }
        let s_post_ver = rig.core.stats();
        assert_eq!(s_post_ver.guest_reads - s_pre_ver.guest_reads, 0);
        assert_eq!(s_post_ver.guest_writes - s_pre_ver.guest_writes, 0);
        assert_eq!(s_post_ver.dev_writes - s_pre_ver.dev_writes, 0);
        assert_eq!(s_post_ver.dev_flushes - s_pre_ver.dev_flushes, 0);
        let all_members = n_data as u64 + p;
        assert_eq!(
            s_post_ver.dev_reads - s_pre_ver.dev_reads,
            total_chunks * all_members
        );
        assert_eq!(
            rig.parity[0].durable_snapshot(),
            p0_before_verify,
            "verify must NEVER mutate parity bytes"
        );

        // --- H. Scrub repairs the 2 mismatched chunks ---
        let s_pre_scrub = rig.core.stats();
        {
            let c = rig.core.clone();
            let srep = drive(&mut ex, async move {
                loop {
                    let r = c.scrub_step(CHUNK).await.unwrap();
                    if r.progress.done {
                        return r;
                    }
                }
            });
            assert!(srep.progress.done);
            assert!(!srep.aborted);
            assert_eq!(srep.clean_bytes, data_lens[0] - 2 * CHUNK);
            assert_eq!(srep.repaired_parity, 2);
            assert_eq!(srep.repairs.items, vec![0, 3 * CHUNK]);
        }
        let s_post_scrub = rig.core.stats();
        assert_eq!(s_post_scrub.guest_reads - s_pre_scrub.guest_reads, 0);
        assert_eq!(s_post_scrub.guest_writes - s_pre_scrub.guest_writes, 0);
        assert_eq!(
            s_post_scrub.dev_reads - s_pre_scrub.dev_reads,
            total_chunks * all_members
        );
        // Only the 2 mismatched chunks rewrite parity (all P parity disks), then flush P parity disks.
        assert_eq!(s_post_scrub.dev_writes - s_pre_scrub.dev_writes, 2 * p);
        assert_eq!(
            s_post_scrub.dev_write_bytes - s_pre_scrub.dev_write_bytes,
            2 * p * CHUNK
        );
        assert_eq!(s_post_scrub.dev_flushes - s_pre_scrub.dev_flushes, p);
        assert_stats_sum_with_retired(&rig.core, retired_d0);
    }
}

// ============================================================================
// 2. RAII inflight cancellation safety + CoreDiskError / IntentMeteredDev
// ============================================================================

#[test]
fn inflight_guard_never_leaks_on_cancellation_and_errors_record_exact_metadata() {
    let _seed = sim_test_seed(
        "inflight_guard_never_leaks_on_cancellation_and_errors_record_exact_metadata",
    );
    let seed = _seed.get();
    let data_lens = [32 * 1024, 32 * 1024];
    let params = RigParams::new(REGION, UUID);
    let mut ex = SimExecutor::from_seed(seed);
    let rig = drive(&mut ex, async move {
        SimRig::build(seed, &data_lens, 1, params).await
    })
    .unwrap();

    // Delay a read on Data(0), poll once so it suspends mid-flight, observe
    // inflight == 1, then DROP the future -> inflight must return to 0!
    rig.data[0].push_fault(DevOp::Read, FaultAction::DelaySteps(5));
    {
        let mut rbuf = AlignedBuf::new(4096);
        let fut = rig.core.read(0, 0, &mut rbuf);
        let mut fut = std::pin::pin!(fut);
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        assert!(matches!(Pin::as_mut(&mut fut).poll(&mut cx), Poll::Pending));
        assert_eq!(metrics_for(&rig.core, DiskRef::Data(0)).inflight, 1);
        assert_eq!(rig.core.stats().inflight, 1);
    }
    assert_eq!(
        metrics_for(&rig.core, DiskRef::Data(0)).inflight,
        0,
        "dropping in-flight future must decrement inflight via RAII guard"
    );
    assert_eq!(rig.core.stats().inflight, 0);

    // Transient read error: bumps read_errors + transient_errors, records
    // CoreDiskError { op: Read, offset: 8192, errno: Some(_), class: Transient },
    // disk stays Healthy (failed == 0).
    rig.data[0].push_fault(DevOp::Read, FaultAction::ErrIo { transient: true });
    {
        let c = rig.core.clone();
        let err = drive(&mut ex, async move {
            let mut buf = AlignedBuf::new(4096);
            c.read(0, 8192, &mut buf).await
        })
        .expect_err("transient read error propagates");
        assert!(matches!(
            err,
            ArrayError::Dev(DevError::Io {
                transient: true,
                ..
            })
        ));
    }
    let m0 = metrics_for(&rig.core, DiskRef::Data(0));
    assert_eq!(health_for(&rig.core, DiskRef::Data(0)), DiskHealth::Healthy);
    assert_eq!(m0.read_errors, 1);
    assert_eq!(m0.write_errors, 0);
    assert_eq!(m0.transient_errors, 1);
    assert_eq!(m0.failed, 0);
    assert_eq!(m0.inflight, 0);
    let last = m0.last_error.expect("last_error recorded");
    assert_eq!(last.op, IoOpKind::Read);
    assert_eq!(last.offset, 8192);
    assert!(last.errno.is_some());
    assert_eq!(last.class, DevErrorClass::Transient);

    // Fatal write error on Data(1): bumps write_errors, does NOT bump
    // transient_errors, transitions disk to Failed (failed == 1), stamps
    // last_error with IoOpKind::Write and exact offset 12288, and seamlessly
    // fails over to healthy parity within the same request (zero EIO).
    rig.data[1].push_fault(DevOp::Write, FaultAction::ErrIo { transient: false });
    {
        let c = rig.core.clone();
        drive(&mut ex, async move {
            let mut buf = AlignedBuf::new(4096);
            buf.as_mut_slice().fill(0x5A);
            c.write(1, 12288, &buf).await
        })
        .expect("fatal data write seamlessly fails over to healthy parity");
    }
    let m1 = metrics_for(&rig.core, DiskRef::Data(1));
    assert_eq!(health_for(&rig.core, DiskRef::Data(1)), DiskHealth::Failed);
    assert_eq!(m1.write_errors, 1);
    assert_eq!(m1.transient_errors, 0);
    assert_eq!(m1.failed, 1);
    assert_eq!(m1.inflight, 0);
    let last1 = m1.last_error.expect("last_error recorded");
    assert_eq!(last1.op, IoOpKind::Write);
    assert_eq!(last1.offset, 12288);
    assert!(last1.errno.is_some());
    assert_eq!(last1.class, DevErrorClass::Fatal);

    // Second fatal write error on Data(0) exceeds healthy parity (2 > 1), so
    // the fatal DevError propagates to the caller and stamps Data(0) metadata.
    rig.data[0].push_fault(DevOp::Write, FaultAction::ErrIo { transient: false });
    {
        let c = rig.core.clone();
        let err = drive(&mut ex, async move {
            let buf = AlignedBuf::new(4096);
            c.write(0, 16384, &buf).await
        })
        .expect_err("fatal write beyond parity coverage fails request");
        assert!(matches!(
            err,
            ArrayError::Dev(DevError::Io {
                transient: false,
                ..
            })
        ));
    }
    let m0_after = metrics_for(&rig.core, DiskRef::Data(0));
    assert_eq!(health_for(&rig.core, DiskRef::Data(0)), DiskHealth::Failed);
    assert_eq!(m0_after.write_errors, 1);
    assert_eq!(m0_after.failed, 1);
    assert_eq!(m0_after.inflight, 0);
    let last0 = m0_after.last_error.expect("last_error recorded on Data(0)");
    assert_eq!(last0.op, IoOpKind::Write);
    assert_eq!(last0.offset, 16384);
    assert_eq!(last0.class, DevErrorClass::Fatal);

    // Direct IntentMeteredDev verification (read/write/flush + cancellation + errors).
    let shared = Rc::new(Cell::new(DiskMetrics::default()));
    let raw = SimDev::new(16 * 1024, substream(seed, "intent-metered-unit"));
    let metered = IntentMeteredDev::new(raw.clone(), Rc::clone(&shared));

    // Mid-flight drop cancellation on IntentMeteredDev::write_at.
    raw.push_fault(DevOp::Write, FaultAction::DelaySteps(5));
    {
        let buf = AlignedBuf::new(4096);
        let fut = metered.write_at(4096, &buf);
        let mut fut = std::pin::pin!(fut);
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        assert!(matches!(Pin::as_mut(&mut fut).poll(&mut cx), Poll::Pending));
        assert_eq!(shared.get().inflight, 1);
    }
    assert_eq!(shared.get().inflight, 0);

    // Transient IntentRead error + fatal IntentFlush error.
    raw.push_fault(DevOp::Read, FaultAction::ErrIo { transient: true });
    raw.push_fault(DevOp::Flush, FaultAction::ErrIo { transient: false });
    let m_shared = Rc::clone(&shared);
    drive(&mut ex, async move {
        let mut rbuf = AlignedBuf::new(4096);
        assert!(metered.read_at(4096, &mut rbuf).await.is_err());
        let snap1 = m_shared.get();
        assert_eq!(snap1.intent_reads, 1);
        assert_eq!(snap1.intent_bytes, 4096 + 4096); // prior cancelled write + this read
        assert_eq!(snap1.intent_read_bytes, 4096);
        assert_eq!(snap1.intent_write_bytes, 4096);
        assert_eq!(snap1.intent_errors, 1);
        assert_eq!(snap1.transient_errors, 1);
        let e1 = snap1.last_error.unwrap();
        assert_eq!(e1.op, IoOpKind::IntentRead);
        assert_eq!(e1.offset, 4096);
        assert_eq!(e1.class, DevErrorClass::Transient);

        assert!(metered.flush().await.is_err());
        let snap2 = m_shared.get();
        assert_eq!(snap2.intent_flushes, 1);
        assert_eq!(snap2.intent_errors, 2);
        assert_eq!(snap2.transient_errors, 1);
        let e2 = snap2.last_error.unwrap();
        assert_eq!(e2.op, IoOpKind::IntentFlush);
        assert_eq!(e2.offset, 0);
        assert_eq!(e2.class, DevErrorClass::Fatal);
    });
}

// ============================================================================
// 3. External IntentError::Dev bumps intent_errors without failing parity disk
// ============================================================================

#[test]
fn external_intent_eio_bumps_intent_errors_and_latches_degraded_without_failing_parity() {
    let _seed = sim_test_seed(
        "external_intent_eio_bumps_intent_errors_and_latches_degraded_without_failing_parity",
    );
    let seed = _seed.get();
    let disk_len = 4 * REGION;
    let rc = disk_len / REGION;
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng = substream(seed, "external-telemetry");

    for &(policy, fault_op, expected_op) in &[
        (
            ExternalIntentErrorPolicy::DegradeIntent,
            DevOp::Write,
            IoOpKind::IntentWrite,
        ),
        (
            ExternalIntentErrorPolicy::DegradeIntent,
            DevOp::Flush,
            IoOpKind::IntentFlush,
        ),
        (
            ExternalIntentErrorPolicy::FailClosed,
            DevOp::Write,
            IoOpKind::IntentWrite,
        ),
        (
            ExternalIntentErrorPolicy::FailClosed,
            DevOp::Flush,
            IoOpKind::IntentFlush,
        ),
    ] {
        let layout = ArrayLayout::new(REGION, 2, 1).unwrap();
        let d0 = SimDev::new(disk_len, substream(seed, "oa-d0"));
        let d1 = SimDev::new(disk_len, substream(seed, "oa-d1"));
        let p0 = SimDev::new(disk_len, substream(seed, "oa-p0"));
        let intent_dev = SimDev::new(device_len_required(rc), substream(seed, "oa-intent"));
        let log = {
            let id = intent_dev.clone();
            drive(&mut ex, async move {
                IntentLog::create(id, IntentParams::new(UUID, [0xB0; 16], REGION, rc)).await
            })
            .unwrap()
        };
        let core = open_sim_core(layout, vec![d0, d1], vec![p0], vec![log]).unwrap();
        core.set_parity_intent_location(0, IntentLocation::External, policy);

        intent_dev.set_fault_all(fault_op, FaultAction::ErrIo { transient: false });

        let wbuf = make_buf(4096, &mut rng);
        let c = core.clone();
        let res = drive(&mut ex, async move { c.write(0, 0, &wbuf).await });
        match policy {
            ExternalIntentErrorPolicy::DegradeIntent => {
                res.expect("DegradeIntent must keep serving guest writes");
            }
            ExternalIntentErrorPolicy::FailClosed => {
                assert!(
                    matches!(
                        res,
                        Err(ArrayError::Intent(IntentError::Dev(e))) if e.is_fatal()
                    ),
                    "FailClosed must reject clean-region write with fatal IntentError::Dev: {res:?}"
                );
            }
        }

        // Parity disk MUST stay Healthy with write_errors == 0 and failed == 0,
        // while intent_errors >= 1, last_error.op == expected_op, and intent_degraded == true!
        assert!(core.parity_intent_degraded(0));
        assert_eq!(health_for(&core, DiskRef::Parity(0)), DiskHealth::Healthy);
        let pm = metrics_for(&core, DiskRef::Parity(0));
        assert_eq!(pm.write_errors, 0);
        assert_eq!(pm.failed, 0);
        assert_eq!(pm.intent_errors, 1);
        let last = pm.last_error.expect("last_error set on intent EIO");
        assert_eq!(last.op, expected_op);
        assert_eq!(last.class, DevErrorClass::Fatal);
        assert_eq!(core.stats().intent_errors, 1);
        assert_stats_sum_matches_disks(&core);
    }

    // Contrast: OnParityDisk fatal intent EIO records intent_errors AND marks parity Failed.
    let layout = ArrayLayout::new(REGION, 2, 1).unwrap();
    let d0 = SimDev::new(disk_len, substream(seed, "op-d0"));
    let d1 = SimDev::new(disk_len, substream(seed, "op-d1"));
    let p0 = SimDev::new(disk_len, substream(seed, "op-p0"));
    let intent_dev = SimDev::new(device_len_required(rc), substream(seed, "op-intent"));
    let log = {
        let id = intent_dev.clone();
        drive(&mut ex, async move {
            IntentLog::create(id, IntentParams::new(UUID, [0xB0; 16], REGION, rc)).await
        })
        .unwrap()
    };
    let core = open_sim_core(layout, vec![d0, d1], vec![p0], vec![log]).unwrap();
    intent_dev.set_fault_all(DevOp::Write, FaultAction::ErrIo { transient: false });

    let wbuf = make_buf(4096, &mut rng);
    let c = core.clone();
    drive(&mut ex, async move { c.write(0, 0, &wbuf).await }).unwrap();
    assert!(!core.parity_intent_degraded(0));
    assert_eq!(health_for(&core, DiskRef::Parity(0)), DiskHealth::Failed);
    let pm = metrics_for(&core, DiskRef::Parity(0));
    assert_eq!(pm.intent_errors, 1);
    assert_eq!(pm.failed, 1);
    assert_eq!(pm.last_error.unwrap().op, IoOpKind::IntentWrite);
}

// ============================================================================
// 4. Verify (read-only), partial final tail, mismatch cap, and cancel_verify
// ============================================================================

#[test]
fn verify_step_detects_mismatches_read_only_partial_tail_cap_and_cancel() {
    let _seed =
        sim_test_seed("verify_step_detects_mismatches_read_only_partial_tail_cap_and_cancel");
    // Part A: Partial final tail (data_lens = [68 KiB, 32 KiB], parity_cover = 68 KiB).
    {
        let seed = _seed.derived(0);
        const C64: u64 = 64 * 1024;
        const R64: u64 = 64 * 1024;
        let data_lens = [68 * 1024u64, 32 * 1024u64];
        let parity_len = 68 * 1024u64;
        let rc = parity_len.div_ceil(R64);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, "verify-partial");

        let layout = ArrayLayout::new(R64, 2, 2).unwrap();
        let d_devs: Vec<SimDev> = data_lens
            .iter()
            .enumerate()
            .map(|(i, &l)| SimDev::new(l, substream(seed, &format!("vp-d{i}"))))
            .collect();
        let p_devs: Vec<SimDev> = (0..2)
            .map(|j| SimDev::new(parity_len, substream(seed, &format!("vp-p{j}"))))
            .collect();
        let intents: Vec<IntentLog<SimDev>> = (0..2)
            .map(|j| {
                let id = SimDev::new(
                    device_len_required(rc),
                    substream(seed, &format!("vp-i{j}")),
                );
                drive(&mut ex, async move {
                    IntentLog::create(id, IntentParams::new(UUID, [0xB0 + j as u8; 16], R64, rc))
                        .await
                })
                .unwrap()
            })
            .collect();
        let core = open_sim_core(layout, d_devs.clone(), p_devs.clone(), intents).unwrap();

        // Populate data including the 4 KiB partial final tail [64 KiB..68 KiB).
        let wbuf = make_buf(4096, &mut rng);
        {
            let c = core.clone();
            drive(&mut ex, async move {
                c.write(0, 64 * 1024, &wbuf).await.unwrap();
                c.settle().await.unwrap();
            });
        }

        // Clean verify over 68 KiB (64 KiB + 4 KiB partial).
        {
            let c = core.clone();
            let rep = drive(&mut ex, async move { c.verify_step(10 * C64).await }).unwrap();
            assert_eq!(rep.progress.kind, OpKind::Verify);
            assert_eq!(rep.progress.total, parity_len);
            assert_eq!(rep.progress.cursor, parity_len);
            assert!(rep.progress.done);
            assert!(!rep.aborted);
            assert_eq!(rep.clean_bytes, parity_len);
            assert_eq!(rep.mismatched_bytes, 0);
            assert!(core.verify_report().is_none());
        }

        // Corrupt bytes inside the partial final tail on Parity(1) and verify read-only!
        p_devs[1].corrupt_durable(64 * 1024 + 17, 16, &mut rng);
        let p1_snap = p_devs[1].durable_snapshot();
        let pre_writes = core.stats().dev_writes;
        {
            let c = core.clone();
            let rep = drive(&mut ex, async move {
                loop {
                    let r = c.verify_step(C64).await.unwrap();
                    if r.progress.done {
                        return r;
                    }
                }
            });
            assert!(rep.progress.done);
            assert_eq!(rep.clean_bytes, C64);
            assert_eq!(rep.mismatched_bytes, 4096);
            assert_eq!(rep.mismatches.items, vec![C64]);
        }
        assert_eq!(core.stats().dev_writes, pre_writes);
        assert_eq!(
            p_devs[1].durable_snapshot(),
            p1_snap,
            "verify must not rewrite partial final tail on parity"
        );
    }

    // Part B: Sample cap (> 16 mismatches), incremental stepping, cancel_verify, and degraded gate.
    {
        let seed = _seed.derived(1);
        let total_chunks = 24u64;
        let data_lens = [total_chunks * CHUNK, total_chunks * CHUNK];
        let params = RigParams::new(REGION, UUID);
        let mut ex = SimExecutor::from_seed(seed);
        let mut rng = substream(seed, "verify-cap");
        let rig = drive(&mut ex, async move {
            SimRig::build(seed, &data_lens, 1, params).await
        })
        .unwrap();

        // Corrupt 20 out of 24 chunks on Parity(0).
        for g in 0..20u64 {
            rig.parity[0].corrupt_durable(g * CHUNK + 3, 16, &mut rng);
        }
        let parity_before = rig.parity[0].durable_snapshot();

        // Step 1: check first 5 chunks, inspect live verify_report(), then cancel!
        {
            let c = rig.core.clone();
            let r1 = drive(&mut ex, async move {
                let mut last = None;
                for _ in 0..5 {
                    last = Some(c.verify_step(CHUNK).await.unwrap());
                }
                last.unwrap()
            });
            assert!(!r1.progress.done);
            assert!(!r1.aborted);
            assert_eq!(r1.progress.cursor, 5 * CHUNK);
            assert_eq!(r1.mismatched_bytes, 5 * CHUNK);
            assert_eq!(rig.core.verify_report(), Some(r1));
        }

        let cancelled = rig.core.cancel_verify().expect("active verify cancelled");
        assert!(cancelled.aborted);
        assert!(!cancelled.progress.done);
        assert_eq!(cancelled.progress.cursor, 5 * CHUNK);
        assert_eq!(cancelled.mismatched_bytes, 5 * CHUNK);
        assert!(rig.core.verify_report().is_none());
        assert!(rig.core.cancel_verify().is_none());

        // Starting verify again after cancel restarts cleanly from cursor 0 and caps sample at 16.
        let mut steps = 0u64;
        let final_rep = loop {
            let c = rig.core.clone();
            let r = drive(&mut ex, async move { c.verify_step(CHUNK).await }).unwrap();
            steps += 1;
            if r.progress.done {
                break r;
            }
            assert!(rig.core.verify_report().is_some());
        };
        assert_eq!(steps, total_chunks);
        assert!(!final_rep.aborted);
        assert_eq!(final_rep.clean_bytes, 4 * CHUNK);
        assert_eq!(final_rep.mismatched_bytes, 20 * CHUNK);
        assert_eq!(final_rep.mismatches.items.len(), VERIFY_MISMATCH_SAMPLE_CAP);
        assert_eq!(
            final_rep.mismatches.dropped,
            20 - VERIFY_MISMATCH_SAMPLE_CAP as u64
        );
        assert_eq!(final_rep.mismatches.total(), 20);
        assert_eq!(rig.parity[0].durable_snapshot(), parity_before);
        assert!(rig.core.verify_report().is_none());

        // Degraded array refuses verify_step.
        rig.core.fail_disk(DiskRef::Data(0));
        let c = rig.core.clone();
        let err = drive(&mut ex, async move { c.verify_step(CHUNK).await })
            .expect_err("degraded array must refuse verify");
        assert!(matches!(err, ArrayError::Geometry(_)));
    }
}

// ============================================================================
// 5. cancel_scrub and cancel_rebuild cleanly reset active ops
// ============================================================================

#[test]
fn cancel_scrub_and_cancel_rebuild_reset_active_ops_cleanly() {
    let _seed = sim_test_seed("cancel_scrub_and_cancel_rebuild_reset_active_ops_cleanly");
    let seed = _seed.get();
    let data_lens = [32 * 1024, 32 * 1024]; // 8 chunks
    let params = RigParams::new(REGION, UUID);
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng = substream(seed, "cancel-ops");
    let mut rig = drive(&mut ex, async move {
        SimRig::build(seed, &data_lens, 2, params).await
    })
    .unwrap();
    let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    // Populate both data disks + settle.
    for (v, &vlen) in data_lens.iter().enumerate() {
        let mut off = 0;
        while off < vlen {
            let b = make_buf(CHUNK as usize, &mut rng);
            shadow[v][off as usize..off as usize + CHUNK as usize].copy_from_slice(b.as_slice());
            let c = rig.core.clone();
            drive(&mut ex, async move { c.write(v, off, &b).await }).unwrap();
            off += CHUNK;
        }
    }
    {
        let c = rig.core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
    }

    // --- cancel_scrub ---
    assert!(rig.core.cancel_scrub().is_none());
    {
        let c = rig.core.clone();
        let r = drive(&mut ex, async move { c.scrub_step(3 * CHUNK).await }).unwrap();
        assert!(!r.progress.done);
        assert!(!r.aborted);
        assert_eq!(r.progress.cursor, 3 * CHUNK);
        assert!(rig.core.scrub_report().is_some());
    }
    let cancelled_scrub = rig.core.cancel_scrub().expect("active scrub cancelled");
    assert!(cancelled_scrub.aborted);
    assert!(!cancelled_scrub.progress.done);
    assert_eq!(cancelled_scrub.progress.cursor, 3 * CHUNK);
    assert!(rig.core.scrub_report().is_none());
    assert!(rig.core.cancel_scrub().is_none());
    // Subsequent scrub restarts cleanly from cursor 0.
    {
        let c = rig.core.clone();
        let r = drive(&mut ex, async move { c.scrub_step(2 * CHUNK).await }).unwrap();
        assert_eq!(r.progress.cursor, 2 * CHUNK);
        assert!(!r.aborted);
    }
    let _ = rig.core.cancel_scrub();

    // --- cancel_data_rebuild / cancel_parity_sync (both Data(1) and Parity(0)) ---
    assert!(rig.core.cancel_data_rebuild().is_none());
    assert!(rig.core.cancel_parity_sync().is_none());
    let pc = pcover(&data_lens, 512);

    for target in [DiskRef::Data(1), DiskRef::Parity(0)] {
        rig.core.fail_disk(target);
        let failed_before = rig.core.stats().disks_failed;

        // Start rebuild/sync #1 onto a spare, advance 12 KiB, then cancel.
        match target {
            DiskRef::Data(i) => {
                let sp = SimDev::new(data_lens[i as usize], substream(seed, "cancel-d-sp1"));
                rig.core.replace_data_disk(i as usize, sp).unwrap();
                assert_eq!(health_for(&rig.core, target), DiskHealth::Rebuilding);
            }
            DiskRef::Parity(j) => {
                let sp = SimDev::new(parity_dev_len(pc, REGION), substream(seed, "cancel-p-sp1"));
                let sp_int = SimDev::new(
                    intent_dev_len(pc, REGION),
                    substream(seed, "cancel-p-sp1-int"),
                );
                let sp_cl = sp_int.clone();
                let ilog = drive(&mut ex, async move {
                    create_intent(&sp_cl, REGION, pc, UUID, true).await
                })
                .unwrap();
                rig.core.replace_parity_disk(j as usize, sp, ilog).unwrap();
                assert_eq!(health_for(&rig.core, target), DiskHealth::Syncing);
            }
        }

        match target {
            DiskRef::Data(_) => {
                let c = rig.core.clone();
                let r =
                    drive(&mut ex, async move { c.data_rebuild_step(3 * CHUNK).await }).unwrap();
                assert!(!r.progress.done);
                assert_eq!(r.progress.cursor, 3 * CHUNK);
                assert!(rig.core.data_rebuild_report().is_some());

                let cancelled_rb = rig
                    .core
                    .cancel_data_rebuild()
                    .expect("active data rebuild cancelled");
                assert_eq!(cancelled_rb.target, target);
                assert_eq!(cancelled_rb.progress.cursor, 3 * CHUNK);
                assert!(!cancelled_rb.progress.done);
                assert!(rig.core.data_rebuild_report().is_none());
                assert!(rig.core.cancel_data_rebuild().is_none());
            }
            DiskRef::Parity(_) => {
                let c = rig.core.clone();
                let r = drive(&mut ex, async move { c.parity_sync_step(3 * CHUNK).await }).unwrap();
                assert!(!r.progress.done);
                assert_eq!(r.progress.cursor, 3 * CHUNK);
                assert!(rig.core.parity_sync_report().is_some());

                let cancelled_ps = rig
                    .core
                    .cancel_parity_sync()
                    .expect("active parity sync cancelled");
                assert!(cancelled_ps.includes_target(target));
                assert_eq!(cancelled_ps.progress.cursor, 3 * CHUNK);
                assert!(!cancelled_ps.progress.done);
                assert!(rig.core.parity_sync_report().is_none());
                assert!(rig.core.cancel_parity_sync().is_none());
            }
        }
        assert_eq!(
            health_for(&rig.core, target),
            DiskHealth::Failed,
            "cancelled rebuild/sync must return target to Failed"
        );
        assert_eq!(
            rig.core.stats().disks_failed,
            failed_before,
            "cancelling rebuild/sync must not double-count disks_failed"
        );
        {
            let c = rig.core.clone();
            let is_geom = drive(&mut ex, async move {
                match target {
                    DiskRef::Data(_) => {
                        matches!(
                            c.data_rebuild_step(CHUNK).await,
                            Err(ArrayError::Geometry(_))
                        )
                    }
                    DiskRef::Parity(_) => {
                        matches!(
                            c.parity_sync_step(CHUNK).await,
                            Err(ArrayError::Geometry(_))
                        )
                    }
                }
            });
            assert!(is_geom, "no rebuild/sync in progress after cancel");
        }

        // Now a fresh replace + rebuild/sync to completion succeeds cleanly!
        match target {
            DiskRef::Data(i) => {
                let sp = SimDev::new(data_lens[i as usize], substream(seed, "cancel-d-sp2"));
                rig.core.replace_data_disk(i as usize, sp.clone()).unwrap();
                rig.data[i as usize] = sp;
                let c = rig.core.clone();
                let rep = drive(
                    &mut ex,
                    async move { c.data_rebuild_step(100 * CHUNK).await },
                )
                .unwrap();
                assert!(rep.progress.done);
            }
            DiskRef::Parity(j) => {
                let sp = SimDev::new(parity_dev_len(pc, REGION), substream(seed, "cancel-p-sp2"));
                let sp_int = SimDev::new(
                    intent_dev_len(pc, REGION),
                    substream(seed, "cancel-p-sp2-int"),
                );
                let sp_cl = sp_int.clone();
                let ilog = drive(&mut ex, async move {
                    create_intent(&sp_cl, REGION, pc, UUID, true).await
                })
                .unwrap();
                rig.core
                    .replace_parity_disk(j as usize, sp.clone(), ilog)
                    .unwrap();
                rig.parity[j as usize] = sp;
                rig.intents[j as usize] = sp_int;
                let c = rig.core.clone();
                let rep = drive(
                    &mut ex,
                    async move { c.parity_sync_step(100 * CHUNK).await },
                )
                .unwrap();
                assert!(rep.progress.done);
            }
        }
        {
            let c = rig.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        assert_eq!(health_for(&rig.core, target), DiskHealth::Healthy);
    }

    check_parity(&rig.data, &rig.parity, &data_lens, 2, None).unwrap();
    let c = rig.core.clone();
    drive(
        &mut ex,
        async move { verify_all(&c, &data_lens, &shadow).await },
    )
    .unwrap();
}

// ============================================================================
// 6. Mid-rebuild simulated crash at cursor_bytes resumed via replace_disk_at_cursor
// ============================================================================

#[test]
fn mid_rebuild_crash_resumed_at_cursor_bytes_matches_oracle() {
    let _seed = sim_test_seed("mid_rebuild_crash_resumed_at_cursor_bytes_matches_oracle");
    let seed = _seed.get();
    // Ragged 3D + 2P RS array (data disks: 48, 40, 32 KiB; parity_cover = 48 KiB).
    let data_lens = [12 * CHUNK, 10 * CHUNK, 8 * CHUNK];
    let n_parity = 2u32;
    let pc = pcover(&data_lens, 512);
    let params = RigParams::new(REGION, UUID);
    let mut ex = SimExecutor::from_seed(seed);
    let mut rng = substream(seed, "resume-cursor");

    let mut rig = drive(&mut ex, async move {
        SimRig::build(seed, &data_lens, n_parity, params).await
    })
    .unwrap();
    let mut shadow: Vec<Vec<u8>> = data_lens.iter().map(|&l| vec![0u8; l as usize]).collect();

    // Populate every chunk on all 3 data disks with deterministic random bytes.
    for (v, &vlen) in data_lens.iter().enumerate() {
        let mut off = 0u64;
        while off < vlen {
            let b = make_buf(CHUNK as usize, &mut rng);
            shadow[v][off as usize..off as usize + CHUNK as usize].copy_from_slice(b.as_slice());
            let c = rig.core.clone();
            drive(&mut ex, async move { c.write(v, off, &b).await }).unwrap();
            off += CHUNK;
        }
    }
    {
        let c = rig.core.clone();
        drive(&mut ex, async move { c.settle().await }).unwrap();
    }
    check_parity(&rig.data, &rig.parity, &data_lens, n_parity, None).unwrap();

    // --- Case A: Data(1) mid-rebuild crash + checkpoint resume ---
    {
        let target = DiskRef::Data(1);
        let total = data_lens[1]; // 40 KiB
        let checkpoint = 5 * CHUNK; // 20 KiB

        rig.core.fail_disk(target);
        rig.data[1].kill();

        let spare = SimDev::new(data_lens[1], substream(seed, "resume-d1-spare"));
        rig.core.replace_data_disk(1, spare.clone()).unwrap();

        // Rebuild 0..checkpoint, then FLUSH spare and persist RebuildState checkpoint.
        {
            let c = rig.core.clone();
            let rep = drive(
                &mut ex,
                async move { c.data_rebuild_step(checkpoint).await },
            )
            .unwrap();
            assert_eq!(rep.progress.cursor, checkpoint);
            assert!(!rep.progress.done);
        }
        {
            let sp = spare.clone();
            drive(&mut ex, async move { sp.flush().await }).unwrap();
        }
        let persisted_state = TaskCheckpoints {
            array_guid: ferraid_core::meta::PoolGuid::from_bytes(UUID).unwrap(),
            entries: vec![TaskCheckpoint {
                task_kind: TaskKind::RebuildData,
                clean_pause: false,
                phase: 0,
                old_part_uuid: ferraid_core::meta::PayloadPartUuid::from_bytes([0x11; 16]).unwrap(),
                new_part_uuid: ferraid_core::meta::PayloadPartUuid::from_bytes([0x22; 16]).unwrap(),
                new_meta_part_uuid: None,
                new_intent_part_uuid: None,
                cursor_bytes: checkpoint,
                parity_epoch: 0,
            }],
            last_sweep: None,
        };
        let state_page = DecodedTaskCheckpoints {
            epoch: 1,
            state: persisted_state,
        }
        .encode_slot()
        .unwrap();
        let reloaded_doc = DecodedTaskCheckpoints::decode_slot(state_page.as_slice(), None)
            .unwrap()
            .state;
        let reloaded_state = &reloaded_doc.entries[0];
        assert_eq!(reloaded_state.cursor_bytes, checkpoint);

        // Advance 8 KiB MORE WITHOUT flushing + issue an interleaved live write
        // to surviving Data(0), then simulate an unclean power cut!
        {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move { c.data_rebuild_step(2 * CHUNK).await }).unwrap();
            assert_eq!(rep.progress.cursor, checkpoint + 2 * CHUNK);
        }
        {
            let wbuf = make_buf(CHUNK as usize, &mut rng);
            let off = 2 * CHUNK;
            shadow[0][off as usize..off as usize + CHUNK as usize].copy_from_slice(wbuf.as_slice());
            let c = rig.core.clone();
            drive(&mut ex, async move {
                c.write(0, off, &wbuf).await.unwrap();
                c.flush(0).await.unwrap();
            });
        }

        // Power-cut everything: spare's flushed 0..checkpoint is durable; unflushed writes past checkpoint are lost!
        for d in rig
            .data
            .iter()
            .chain(rig.parity.iter())
            .chain(rig.intents.iter())
        {
            d.power_cut();
        }
        spare.power_cut_deterministic(|_| false); // drop all unflushed writes past checkpoint!

        // Reassemble from durable images (putting old killed data[1] placeholder in slot 1,
        // marking Data(1) Absent as boot assembly does, fencing resume on boot dirty regions,
        // and running recovery first).
        let reopened = {
            let d = rig.data.clone();
            let p = rig.parity.clone();
            let i = rig.intents.clone();
            drive(&mut ex, async move {
                SimRig::reopen(d, p, i, &data_lens, n_parity, params).await
            })
            .unwrap()
        };
        reopened.core.mark_absent(target);
        let boot_dirty: Vec<u64> = reopened.core.dirty_region_union().ones().collect();
        let (resume_cursor, recompute_regions) = match compute_resume_plan(
            reloaded_state,
            MemberRole::Data,
            MemberState::Failed,
            0,
            Some(&boot_dirty),
            REGION,
        ) {
            ResumeDecision::ResumeAt(c) => (c, Vec::new()),
            ResumeDecision::RecomputeRegionsThenResume {
                regions,
                cursor_bytes,
            } => (cursor_bytes, regions),
            other => {
                panic!("expected ResumeAt/RecomputeRegionsThenResume({checkpoint}), got {other:?}")
            }
        };
        assert_eq!(resume_cursor, checkpoint);
        {
            let c = reopened.core.clone();
            drive(&mut ex, async move { c.recover().await }).unwrap();
        }

        // Out-of-bounds start_bytes > total and unaligned start_bytes must be rejected WITHOUT mutating health!
        {
            let err = reopened
                .core
                .replace_data_disk_at_cursor(1, spare.clone(), total + 1)
                .expect_err("start_bytes > total must be rejected");
            assert!(matches!(err, ArrayError::Geometry(_)));
            let err_unaligned = reopened
                .core
                .replace_data_disk_at_cursor(1, spare.clone(), checkpoint + 1)
                .expect_err("unaligned start_bytes must be rejected");
            assert!(matches!(err_unaligned, ArrayError::Geometry(_)));
            assert_eq!(health_for(&reopened.core, target), DiskHealth::Absent);
        }

        // Resume rebuild from persisted `resume_cursor` after recomputing any dirty regions!
        reopened
            .core
            .replace_data_disk_at_cursor(1, spare.clone(), resume_cursor)
            .unwrap();
        if !recompute_regions.is_empty() {
            let c = reopened.core.clone();
            drive(&mut ex, async move {
                c.data_rebuild_regions(&recompute_regions).await
            })
            .unwrap();
        }
        let rb_snap = reopened.core.data_rebuild_report().unwrap();
        assert_eq!(rb_snap.progress.cursor, checkpoint);
        assert_eq!(rb_snap.progress.total, total);
        assert!(!rb_snap.progress.done);

        // Resume to completion in 8 KiB chunks with interleaved live writes on Data(2)!
        let write_bytes_before = metrics_for(&reopened.core, target).dev_write_bytes;
        let mut live_g = 0u64;
        loop {
            let c = reopened.core.clone();
            let rep = drive(&mut ex, async move { c.data_rebuild_step(2 * CHUNK).await }).unwrap();
            if live_g < data_lens[2] / CHUNK {
                let off = live_g * CHUNK;
                let wbuf = make_buf(CHUNK as usize, &mut rng);
                shadow[2][off as usize..off as usize + CHUNK as usize]
                    .copy_from_slice(wbuf.as_slice());
                let c2 = reopened.core.clone();
                drive(&mut ex, async move { c2.write(2, off, &wbuf).await }).unwrap();
                live_g += 1;
            }
            if rep.progress.done {
                break;
            }
        }
        // Only the remaining `total - checkpoint` bytes were rewritten to the spare!
        let write_bytes_after = metrics_for(&reopened.core, target).dev_write_bytes;
        assert_eq!(write_bytes_after - write_bytes_before, total - checkpoint);
        assert_eq!(health_for(&reopened.core, target), DiskHealth::Healthy);

        {
            let c = reopened.core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        rig = SimRig {
            core: reopened.core,
            data: vec![reopened.data[0].clone(), spare, reopened.data[2].clone()],
            parity: reopened.parity,
            intents: reopened.intents,
        };
        check_parity(&rig.data, &rig.parity, &data_lens, n_parity, None).unwrap();
        let c = rig.core.clone();
        let sh = shadow.clone();
        drive(
            &mut ex,
            async move { verify_all(&c, &data_lens, &sh).await },
        )
        .unwrap();
    }

    // --- Case B: Parity(0) mid-rebuild crash + checkpoint resume + start == total edge ---
    {
        let target = DiskRef::Parity(0);
        let total = pc; // 48 KiB
        let checkpoint = 6 * CHUNK; // 24 KiB

        rig.core.fail_disk(target);
        rig.parity[0].kill();

        let spare_p = SimDev::new(
            parity_dev_len(pc, REGION),
            substream(seed, "resume-p0-spare"),
        );
        let spare_intent = SimDev::new(
            intent_dev_len(pc, REGION),
            substream(seed, "resume-p0-spare-int"),
        );
        let sp_cl = spare_intent.clone();
        let ilog = drive(&mut ex, async move {
            create_intent(&sp_cl, REGION, pc, UUID, true).await
        })
        .unwrap();
        rig.core
            .replace_parity_disk(0, spare_p.clone(), ilog)
            .unwrap();

        // Sync 0..checkpoint, flush spare, advance 8 KiB unflushed, then power-cut!
        {
            let c = rig.core.clone();
            let rep = drive(&mut ex, async move { c.parity_sync_step(checkpoint).await }).unwrap();
            assert_eq!(rep.progress.cursor, checkpoint);
        }
        {
            let sp = spare_p.clone();
            drive(&mut ex, async move { sp.flush().await }).unwrap();
        }
        {
            let c = rig.core.clone();
            let _ = drive(&mut ex, async move { c.parity_sync_step(2 * CHUNK).await }).unwrap();
        }
        for d in rig
            .data
            .iter()
            .chain(rig.parity.iter())
            .chain(rig.intents.iter())
        {
            d.power_cut();
        }
        spare_p.power_cut_deterministic(|_| false);
        spare_intent.power_cut_deterministic(|_| false);

        // Reopen via new_with_optional_intents (mirroring daemon boot for a Failed parity
        // slot: slot 0 gets `None` intent so zero IO hits the dead old parity disk; slot 1
        // reopens its live intent log), then resume rebuild on spare_p at checkpoint!
        let layout = ArrayLayout::new(REGION, 3, n_parity).unwrap();
        let i1_clone = rig.intents[1].clone();
        let p1_log = drive(&mut ex, async move {
            open_or_recreate_intent(&i1_clone, REGION, pc, UUID).await
        })
        .unwrap();
        let d_inits = data_inits(rig.data.clone());
        let p_inits = vec![
            ParityMemberInit::Failed {
                kind: ParityKind::P,
                len_bytes: rig.parity[0].len_bytes(),
                io_align: rig.parity[0].io_align(),
            },
            ParityMemberInit::Healthy {
                kind: ParityKind::Q,
                dev: rig.parity[1].clone(),
                intent: p1_log,
            },
        ];
        let io_align = max_io_align(&d_inits, &p_inits);
        let reopened_core = ArrayCore::new(layout, io_align, d_inits, p_inits).unwrap();
        assert_eq!(health_for(&reopened_core, target), DiskHealth::Failed);

        let sp_cl2 = spare_intent.clone();
        let ilog2 = drive(&mut ex, async move {
            create_intent(&sp_cl2, REGION, pc, UUID, true).await
        })
        .unwrap();
        reopened_core
            .replace_parity_disk_at_cursor(0, spare_p.clone(), ilog2, checkpoint)
            .unwrap();
        {
            let c = reopened_core.clone();
            let rep = drive(
                &mut ex,
                async move { c.parity_sync_step(100 * CHUNK).await },
            )
            .unwrap();
            assert!(rep.progress.done);
            assert_eq!(rep.progress.cursor, total);
        }
        {
            let c = reopened_core.clone();
            drive(&mut ex, async move { c.settle().await }).unwrap();
        }
        let parity_now = vec![spare_p.clone(), rig.parity[1].clone()];
        check_parity(&rig.data, &parity_now, &data_lens, n_parity, None).unwrap();

        // Edge case: resuming at `start_bytes == total` completes immediately on first step.
        reopened_core.fail_disk(target);
        let sp_cl3 = spare_intent.clone();
        let ilog3 = drive(&mut ex, async move {
            create_intent(&sp_cl3, REGION, pc, UUID, true).await
        })
        .unwrap();
        reopened_core
            .replace_parity_disk_at_cursor(0, spare_p.clone(), ilog3, total)
            .unwrap();
        let writes_before = metrics_for(&reopened_core, target).dev_writes;
        {
            let c = reopened_core.clone();
            let rep = drive(&mut ex, async move { c.parity_sync_step(CHUNK).await }).unwrap();
            assert!(rep.progress.done);
            assert_eq!(rep.progress.cursor, total);
        }
        assert_eq!(
            metrics_for(&reopened_core, target).dev_writes,
            writes_before
        );
        assert_eq!(health_for(&reopened_core, target), DiskHealth::Healthy);
    }
}

// ============================================================================
// 7. 24-bucket LatencyHist covers HDD seeks without overflow at 32.7 ms
// ============================================================================

#[test]
fn latency_hist_24_buckets_cover_hdd_seeks_and_overflow() {
    assert_eq!(LatencyHist::NUM_BUCKETS, 24);
    let mut read_hist = LatencyHist::default();
    let mut write_hist = LatencyHist::default();

    // Realistic HDD seeks (32.7 ms..2 s) must land in finite buckets 15..22, never bucket 23.
    for &us in &[32_768u64, 50_000, 120_000, 500_000, 2_000_000] {
        read_hist.record_us(us);
        assert!(
            LatencyHist::bucket_index(us) < 23,
            "HDD seek {us} us must not overflow into bucket 23"
        );
    }
    assert_eq!(read_hist.buckets[23], 0);

    // Extreme stall (>= 8.39 s) lands in bucket 23 with open upper bound.
    write_hist.record_us(9_000_000);
    assert_eq!(write_hist.buckets[23], 1);
    assert_eq!(LatencyHist::bucket_upper_bound_us(22), Some(8_388_608));
    assert_eq!(LatencyHist::bucket_upper_bound_us(23), None);

    let rates = compute_disk_rates(
        &DiskMetrics::default(),
        &DiskMetrics {
            dev_reads: 5,
            dev_writes: 1,
            dev_read_bytes: 5 * 4096,
            dev_write_bytes: 4096,
            ..Default::default()
        },
        &LatencyHist::default(),
        &read_hist,
        &LatencyHist::default(),
        &write_hist,
        1000,
    );
    let r_p50 = rates.read_p50_us.unwrap();
    let r_p99 = rates.read_p99_us.unwrap();
    assert!((65_536..=262_144).contains(&r_p50), "r_p50={r_p50}");
    assert!((1_048_576..=2_000_000).contains(&r_p99), "r_p99={r_p99}");
    assert!(r_p50 <= r_p99);
    assert!((8_388_608..=9_000_000).contains(&rates.write_p99_us.unwrap()));
}
