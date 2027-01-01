//! Focused simulation tests for Wave 3 degraded read/write, seamless failover,
//! rebuilding parity-first write ordering, read-error sector self-healing, and
//! crashed `MemberRole::Data` rebuild resume fencing.

use ferraid_core::array::{ArrayCore, ArrayError, DiskHealth};
use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError, MaybeFilled};
use ferraid_core::checkpoints::{ResumeDecision, TaskCheckpoint, TaskKind, compute_resume_plan};
use ferraid_core::disk::IoOpKind;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::intent::IntentLog;
use ferraid_core::meta::{MemberRole, MemberState, PayloadPartUuid};
use ferraid_sim::testkit::{
    DataSlotSpec, IntentInitMode, ParitySlotSpec, RigParams, SimRig, assemble_sim_core,
    check_parity_against_images, drive, health_for, intent_dev_len, metrics_for, parity_dev_len,
    pcover, power_cut_all,
};
use ferraid_sim::{FaultAction, OpKind, SimDev, SimExecutor, sim_test_seed, substream};
use rand::Rng;

const CHUNK: u64 = 8 * 1024;
const REGION: u64 = 32 * 1024;
const UUID: [u8; 16] = [0x33; 16];

fn params() -> RigParams {
    RigParams::new(REGION, UUID)
}

fn fill_bytes(seed: u64, tag: &str, len: usize) -> Vec<u8> {
    let mut rng = substream(seed, tag);
    let mut b = vec![0u8; len];
    rng.fill(b.as_mut_slice());
    b
}

fn to_aligned(bytes: &[u8]) -> AlignedBuf {
    let mut b = AlignedBuf::new(bytes.len());
    b.as_mut_slice().copy_from_slice(bytes);
    b
}

async fn write_full(core: &ArrayCore<SimDev>, vdev: usize, off: u64, bytes: &[u8]) {
    let b = to_aligned(bytes);
    core.write(vdev, off, &b).await.expect("write");
}

#[test]
fn sim_degraded_write_single_missing_zero_parity_reads_and_reconstructs() {
    let seed =
        sim_test_seed("sim_degraded_write_single_missing_zero_parity_reads_and_reconstructs");
    let master = seed.get();
    let lens = vec![64 * 1024, 64 * 1024, 64 * 1024];
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params()).await.expect("rig")
        })
    };

    let b0_init = fill_bytes(master, "d0-init", CHUNK as usize);
    let b1_init = fill_bytes(master, "d1-init", CHUNK as usize);
    let b2_init = fill_bytes(master, "d2-init", CHUNK as usize);
    let b0_deg = fill_bytes(master, "d0-deg", CHUNK as usize);

    {
        let c = rig.core.clone();
        let (a, b, d) = (b0_init.clone(), b1_init.clone(), b2_init.clone());
        drive(&mut exe, async move {
            c.settle().await.unwrap();
            write_full(&c, 0, 0, &a).await;
            write_full(&c, 1, 0, &b).await;
            write_full(&c, 2, 0, &d).await;
            c.settle().await.unwrap();
        });
    }

    // Fail Data(0) (`missing_data == 1 <= healthy_parity == 1`).
    rig.core.fail_disk(DiskRef::Data(0));
    let p_reads_before = metrics_for(&rig.core, DiskRef::Parity(0)).dev_reads;
    let p_writes_before = metrics_for(&rig.core, DiskRef::Parity(0)).dev_writes;

    {
        let c = rig.core.clone();
        let w = b0_deg.clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            c.write(0, 0, &wb).await.expect("degraded write on Data(0)");
            c.flush(0).await.expect("degraded flush on Data(0)");
        });
    }

    // Zero parity reads on `missing_data == 1` reconstruct-write!
    let p_metrics = metrics_for(&rig.core, DiskRef::Parity(0));
    assert_eq!(
        p_metrics.dev_reads, p_reads_before,
        "missing_data == 1 degraded write must perform zero parity reads"
    );
    assert!(p_metrics.dev_writes > p_writes_before);

    // Reopen with DataMemberInit::Failed (Data(0)'s platter still holds stale `b0_init`)
    // and confirm dirty recovery preserves `b0_deg` authoritatively from parity.
    power_cut_all(&rig);
    let reopened = {
        let data_specs = vec![
            DataSlotSpec::failed(lens[0], rig.data[0].io_align()),
            DataSlotSpec::healthy(rig.data[1].clone()),
            DataSlotSpec::healthy(rig.data[2].clone()),
        ];
        let parity_specs = vec![ParitySlotSpec::healthy(
            rig.parity[0].clone(),
            rig.intents[0].clone(),
            IntentInitMode::OpenOrRecreate,
        )];
        drive(&mut exe, async move {
            assemble_sim_core(params(), data_specs, parity_specs)
                .await
                .expect("reopen")
        })
    };
    {
        let c = reopened.clone();
        let expect = b0_deg.clone();
        drive(&mut exe, async move {
            let rep = c.recover().await.unwrap();
            assert_eq!(rep.unrecoverable_bytes, 0);
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled = c.read(0, 0, &mut got).await.unwrap();
            assert_eq!(filled.as_slice(), expect.as_slice());
        });
    }

    // Failing a second data disk on P=1 exceeds parity -> write and flush fail with Dead.
    reopened.fail_disk(DiskRef::Data(1));
    {
        let c = reopened.clone();
        let w = b0_deg.clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            let err_w = c.write(0, 0, &wb).await.unwrap_err();
            assert!(
                matches!(err_w, ArrayError::Dev(DevError::Dead)),
                "{err_w:?}"
            );
            let err_f = c.flush(0).await.unwrap_err();
            assert!(
                matches!(err_f, ArrayError::Dev(DevError::Dead)),
                "{err_f:?}"
            );
        });
    }
}

#[test]
fn sim_degraded_write_multi_missing_and_transient_parity_rollback() {
    let seed = sim_test_seed("sim_degraded_write_multi_missing_and_transient_parity_rollback");
    let master = seed.get();
    let lens = vec![64 * 1024; 4];
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params()).await.expect("rig")
        })
    };

    let init: Vec<Vec<u8>> = (0..4)
        .map(|i| fill_bytes(master, &format!("init-{i}"), CHUNK as usize))
        .collect();
    let d0_new = fill_bytes(master, "d0-new", CHUNK as usize);
    let d0_abort = fill_bytes(master, "d0-abort", CHUNK as usize);

    {
        let c = rig.core.clone();
        let init = init.clone();
        drive(&mut exe, async move {
            c.settle().await.unwrap();
            for (i, b) in init.iter().enumerate() {
                write_full(&c, i, 0, b).await;
            }
            c.settle().await.unwrap();
        });
    }

    // Part A: `missing_data == 1` (`P = 2`, only Data(0) failed) + transient error on Q
    // while P succeeds -> returns transient Err and pins region 0 unsettled!
    rig.core.fail_disk(DiskRef::Data(0));
    rig.parity[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    {
        let c = rig.core.clone();
        let w = d0_abort.clone();
        let i0 = rig.intents[0].clone();
        let i1 = rig.intents[1].clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            let err = c.write(0, 0, &wb).await.unwrap_err();
            assert!(
                matches!(
                    err,
                    ArrayError::Dev(DevError::Io {
                        transient: true,
                        ..
                    })
                ),
                "expected transient Err, got {err:?}"
            );
            assert_eq!(c.clear_idle(100_000, 0).await.unwrap(), 0);
            c.settle().await.unwrap();
            for idev in [i0, i1] {
                let log = IntentLog::open(idev).await.unwrap();
                assert!(log.is_dirty(0), "region 0 must stay pinned unsettled");
                assert!(!log.was_clean_shutdown());
            }
        });
    }
    // Retry succeeds and heals both P and Q to `d0_new`.
    {
        let c = rig.core.clone();
        let w = d0_new.clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            c.write(0, 0, &wb).await.unwrap();
            let rep = c.recover().await.unwrap();
            assert_eq!(rep.unrecoverable_bytes, 0);
            c.settle().await.unwrap();
        });
    }

    // Part B: `missing_data == 2` (`Data(0)` + `Data(1)` failed, `P = 2` healthy):
    // 1. Degraded write to `Data(0)` reconstructs `Data(1)` from `D2, D3, P, Q`,
    //    writes `P', Q'`, and leaves `Data(1)` intact!
    rig.core.fail_disk(DiskRef::Data(1));
    let d0_v2 = fill_bytes(master, "d0-v2", CHUNK as usize);
    {
        let c = rig.core.clone();
        let w = d0_v2.clone();
        let expect_d1 = init[1].clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            c.write(0, 0, &wb)
                .await
                .expect("missing_data==2 degraded write");
            c.flush(0).await.expect("missing_data==2 degraded flush");
            let mut r0 = MaybeFilled::new_unfilled(CHUNK as usize);
            let mut r1 = MaybeFilled::new_unfilled(CHUNK as usize);
            let f0 = c.read(0, 0, &mut r0).await.unwrap();
            let f1 = c.read(1, 0, &mut r1).await.unwrap();
            assert_eq!(f0.as_slice(), w.as_slice());
            assert_eq!(f1.as_slice(), expect_d1.as_slice());
        });
    }

    // 2. Transient Q write error during `missing_data == 2` rolls back P so
    //    innocent bystander `Data(1)` still reconstructs identically!
    rig.parity[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    {
        let c = rig.core.clone();
        let w = d0_abort.clone();
        let expect_d0 = d0_v2.clone();
        let expect_d1 = init[1].clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            let err = c.write(0, 0, &wb).await.unwrap_err();
            assert!(matches!(
                err,
                ArrayError::Dev(DevError::Io {
                    transient: true,
                    ..
                })
            ));
            let mut r0 = MaybeFilled::new_unfilled(CHUNK as usize);
            let mut r1 = MaybeFilled::new_unfilled(CHUNK as usize);
            let f0 = c.read(0, 0, &mut r0).await.unwrap();
            let f1 = c.read(1, 0, &mut r1).await.unwrap();
            assert_eq!(
                f0.as_slice(),
                expect_d0.as_slice(),
                "P rollback must preserve previous Data(0) bytes"
            );
            assert_eq!(
                f1.as_slice(),
                expect_d1.as_slice(),
                "P rollback must keep innocent bystander Data(1) uncorrupted"
            );
        });
    }
}

#[test]
fn sim_degraded_write_rebuilding_data_parity_first_and_p_healthy_q_rebuilding() {
    let seed =
        sim_test_seed("sim_degraded_write_rebuilding_data_parity_first_and_p_healthy_q_rebuilding");
    let master = seed.get();
    let lens = vec![64 * 1024; 3];
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 2, params()).await.expect("rig")
        })
    };

    let init0 = fill_bytes(master, "r-init0", CHUNK as usize);
    let init1 = fill_bytes(master, "r-init1", CHUNK as usize);
    let w_fail_p = fill_bytes(master, "r-fail-p", CHUNK as usize);
    let w_ok = fill_bytes(master, "r-ok", CHUNK as usize);
    let w_fail_sp = fill_bytes(master, "r-fail-sp", CHUNK as usize);

    {
        let c = rig.core.clone();
        let (a, b) = (init0.clone(), init1.clone());
        drive(&mut exe, async move {
            c.settle().await.unwrap();
            write_full(&c, 0, 0, &a).await;
            write_full(&c, 1, 0, &b).await;
            c.settle().await.unwrap();
        });
    }

    // Part A: Data(0) is Rebuilding onto `sp0`.
    rig.core.fail_disk(DiskRef::Data(0));
    let sp0 = SimDev::new(lens[0], substream(master, "sp0"));
    rig.core.replace_data_disk(0, sp0.clone()).unwrap();
    {
        let c = rig.core.clone();
        drive(&mut exe, async move {
            c.data_rebuild_step(2 * CHUNK).await.unwrap()
        });
    }
    let sp0_writes_before = metrics_for(&rig.core, DiskRef::Data(0)).dev_writes;

    // 1. Parity-first check: transient write error on P0 aborts BEFORE touching `sp0`.
    rig.parity[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    {
        let c = rig.core.clone();
        let w = w_fail_p.clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            let err = c.write(0, 0, &wb).await.unwrap_err();
            assert!(matches!(
                err,
                ArrayError::Dev(DevError::Io {
                    transient: true,
                    ..
                })
            ));
        });
    }
    assert_eq!(
        metrics_for(&rig.core, DiskRef::Data(0)).dev_writes,
        sp0_writes_before,
        "parity-first ordering must NOT write Rebuilding spare when parity write errors"
    );
    assert_eq!(
        health_for(&rig.core, DiskRef::Data(0)),
        DiskHealth::Rebuilding
    );

    // 2. Normal write while Rebuilding updates parities first, then mirrors to `sp0`.
    {
        let c = rig.core.clone();
        let w = w_ok.clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            c.write(0, 0, &wb).await.unwrap();
            c.flush(0).await.unwrap();
        });
    }
    assert_eq!(
        &sp0.durable_snapshot()[..CHUNK as usize],
        w_ok.as_slice(),
        "successful write on Rebuilding data spare must mirror bytes to spare"
    );

    // 3. Transient post-parity write error on `sp0` fails the spare via
    //    `mark_failed_if_valid` while the guest write still succeeds via parity!
    sp0.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    {
        let c = rig.core.clone();
        let w = w_fail_sp.clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            c.write(0, 0, &wb)
                .await
                .expect("write must succeed via parity when post-parity spare write fails");
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled = c.read(0, 0, &mut got).await.unwrap();
            assert_eq!(filled.as_slice(), w.as_slice());
        });
    }
    assert_eq!(
        health_for(&rig.core, DiskRef::Data(0)),
        DiskHealth::Failed,
        "transient post-parity spare write failure must mark Rebuilding spare Failed"
    );

    // Part B: `P = Healthy, Q = Rebuilding` with `missing_data == 1` (`Data(0)` Failed):
    // `1 <= 1` passes and writes BOTH P and Rebuilding Q; fatal Q write degrades Q
    // while guest write still succeeds via P; flush succeeds while P survives and
    // fails with Dead when P dies fatally!
    rig.core.fail_disk(DiskRef::Parity(1));
    let pc = pcover(&lens, 512);
    let q_spare = SimDev::new(parity_dev_len(pc, REGION), substream(master, "q-spare"));
    let q_int_dev = SimDev::new(intent_dev_len(pc, REGION), substream(master, "q-int"));
    let q_log = {
        let d = q_int_dev.clone();
        drive(&mut exe, async move {
            let rc = pc.div_ceil(REGION);
            let p = ferraid_core::intent::IntentParams::new(UUID, [0x99; 16], REGION, rc);
            let l = IntentLog::create(d, p).await.unwrap();
            l.mark_dirty(0..rc).await.unwrap();
            l
        })
    };
    rig.core
        .replace_parity_disk(1, q_spare.clone(), q_log)
        .unwrap();
    assert_eq!(
        health_for(&rig.core, DiskRef::Parity(0)),
        DiskHealth::Healthy
    );
    assert_eq!(
        health_for(&rig.core, DiskRef::Parity(1)),
        DiskHealth::Syncing
    );

    let w_pq = fill_bytes(master, "r-pq", CHUNK as usize);
    let q_writes_before = metrics_for(&rig.core, DiskRef::Parity(1)).dev_writes;
    {
        let c = rig.core.clone();
        let w = w_pq.clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            c.write(0, 0, &wb)
                .await
                .expect("P=Healthy, Q=Rebuilding with missing_data==1 must succeed");
            c.flush(0)
                .await
                .expect("flush with P=Healthy, Q=Rebuilding");
        });
    }
    assert!(
        metrics_for(&rig.core, DiskRef::Parity(1)).dev_writes > q_writes_before,
        "reconstruct_write must also write Rebuilding Q"
    );

    // Fatal write on Rebuilding Q degrades Q while guest write still succeeds via P.
    let w_p_only = fill_bytes(master, "r-p-only", CHUNK as usize);
    q_spare.set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    {
        let c = rig.core.clone();
        let w = w_p_only.clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            c.write(0, 0, &wb)
                .await
                .expect("fatal write on Rebuilding Q must degrade Q and succeed via P");
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled = c.read(0, 0, &mut got).await.unwrap();
            assert_eq!(filled.as_slice(), w.as_slice());
        });
    }
    assert_eq!(
        health_for(&rig.core, DiskRef::Parity(1)),
        DiskHealth::Failed
    );

    // Fatal flush on surviving P drops healthy parities to 0 < missing_data(1) -> Dead!
    rig.parity[0].set_fault_all(OpKind::Flush, FaultAction::ErrIo { transient: false });
    {
        let c = rig.core.clone();
        drive(&mut exe, async move {
            let err = c.flush(0).await.unwrap_err();
            assert!(matches!(err, ArrayError::Dev(DevError::Dead)), "{err:?}");
        });
    }
}

#[test]
fn sim_seamless_healthy_write_and_flush_failover() {
    let seed = sim_test_seed("sim_seamless_healthy_write_and_flush_failover");
    let master = seed.get();
    let lens = vec![64 * 1024; 3];
    let mut exe = SimExecutor::from_seed(master);

    // Subtest 1: Fatal RMW read error on Healthy Data(0) seamlessly fails over.
    let rig1 = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params()).await.expect("rig1")
        })
    };
    let w1 = fill_bytes(master, "sf-w1", CHUNK as usize);
    rig1.data[0].set_fault_all(OpKind::Read, FaultAction::ErrIo { transient: false });
    {
        let c = rig1.core.clone();
        let w = w1.clone();
        drive(&mut exe, async move {
            c.settle().await.unwrap();
            let wb = to_aligned(&w);
            c.write(0, 0, &wb)
                .await
                .expect("fatal RMW read error must seamlessly fail over to degraded write");
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled = c.read(0, 0, &mut got).await.unwrap();
            assert_eq!(filled.as_slice(), w.as_slice());
        });
    }
    assert_eq!(health_for(&rig1.core, DiskRef::Data(0)), DiskHealth::Failed);

    // Subtest 2: Fatal RMW write error on Healthy Data(1) seamlessly fails over;
    // transient write error on Healthy Data(0) does NOT fail over.
    let rig2 = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master ^ 1, &l, 1, params())
                .await
                .expect("rig2")
        })
    };
    let w2 = fill_bytes(master, "sf-w2", CHUNK as usize);
    rig2.data[0].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    rig2.data[1].set_fault_all(OpKind::Write, FaultAction::ErrIo { transient: false });
    {
        let c = rig2.core.clone();
        let w = w2.clone();
        drive(&mut exe, async move {
            c.settle().await.unwrap();
            let wb = to_aligned(&w);
            let terr = c.write(0, 0, &wb).await.unwrap_err();
            assert!(matches!(
                terr,
                ArrayError::Dev(DevError::Io {
                    transient: true,
                    ..
                })
            ));
            assert_eq!(health_for(&c, DiskRef::Data(0)), DiskHealth::Healthy);

            c.write(1, 0, &wb)
                .await
                .expect("fatal RMW write error must seamlessly fail over to degraded write");
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled = c.read(1, 0, &mut got).await.unwrap();
            assert_eq!(filled.as_slice(), w.as_slice());
        });
    }
    assert_eq!(health_for(&rig2.core, DiskRef::Data(1)), DiskHealth::Failed);

    // Subtest 3: Fatal flush error on Healthy Data(0) seamlessly fails over via
    // durable parity flush and survives power cut + Failed reopen.
    let rig3 = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master ^ 2, &l, 1, params())
                .await
                .expect("rig3")
        })
    };
    let w3 = fill_bytes(master, "sf-w3", CHUNK as usize);
    {
        let c = rig3.core.clone();
        let w = w3.clone();
        drive(&mut exe, async move {
            c.settle().await.unwrap();
            let wb = to_aligned(&w);
            c.write(0, 0, &wb).await.unwrap();
        });
    }
    rig3.data[0].set_fault_all(OpKind::Flush, FaultAction::ErrIo { transient: false });
    {
        let c = rig3.core.clone();
        drive(&mut exe, async move {
            c.flush(0)
                .await
                .expect("fatal flush on Data(0) must succeed via durable parity flush");
        });
    }
    assert_eq!(health_for(&rig3.core, DiskRef::Data(0)), DiskHealth::Failed);
    power_cut_all(&rig3);
    let reopened3 = {
        let data_specs = vec![
            DataSlotSpec::failed(lens[0], rig3.data[0].io_align()),
            DataSlotSpec::healthy(rig3.data[1].clone()),
            DataSlotSpec::healthy(rig3.data[2].clone()),
        ];
        let parity_specs = vec![ParitySlotSpec::healthy(
            rig3.parity[0].clone(),
            rig3.intents[0].clone(),
            IntentInitMode::OpenOrRecreate,
        )];
        drive(&mut exe, async move {
            assemble_sim_core(params(), data_specs, parity_specs)
                .await
                .expect("reopen3")
        })
    };
    {
        let c = reopened3.clone();
        let expect = w3.clone();
        drive(&mut exe, async move {
            c.recover().await.unwrap();
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled = c.read(0, 0, &mut got).await.unwrap();
            assert_eq!(filled.as_slice(), expect.as_slice());
        });
    }
}

#[test]
fn sim_read_error_sector_self_healing() {
    let seed = sim_test_seed("sim_read_error_sector_self_healing");
    let master = seed.get();
    let lens = vec![64 * 1024; 3];
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params()).await.expect("rig")
        })
    };

    let b0 = fill_bytes(master, "sh-b0", CHUNK as usize);
    let b1 = fill_bytes(master, "sh-b1", CHUNK as usize);
    let b2 = fill_bytes(master, "sh-b2", CHUNK as usize);

    {
        let c = rig.core.clone();
        let (a, b, d) = (b0.clone(), b1.clone(), b2.clone());
        drive(&mut exe, async move {
            c.settle().await.unwrap();
            write_full(&c, 0, 0, &a).await;
            write_full(&c, 1, 0, &b).await;
            write_full(&c, 2, 0, &d).await;
            c.settle().await.unwrap();
        });
    }

    // 1. One-shot bad sector on Data(0): reconstruct -> rewrite -> flush -> verify read
    //    succeeds, keeping Data(0) Healthy and recording the read error!
    rig.data[0].corrupt_durable(0, CHUNK, &mut substream(master, "sh-corrupt-0"));
    rig.data[0].push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
    let writes_before = metrics_for(&rig.core, DiskRef::Data(0)).dev_writes;
    {
        let c = rig.core.clone();
        let expect = b0.clone();
        drive(&mut exe, async move {
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled = c.read(0, 0, &mut got).await.expect("self-healed read");
            assert_eq!(filled.as_slice(), expect.as_slice());
        });
    }
    assert_eq!(
        health_for(&rig.core, DiskRef::Data(0)),
        DiskHealth::Healthy,
        "one-shot bad sector must self-heal and keep Data(0) Healthy"
    );
    let m0 = metrics_for(&rig.core, DiskRef::Data(0));
    assert_eq!(m0.read_errors, 1);
    assert_eq!(m0.failed, 0);
    assert!(m0.dev_writes > writes_before);
    assert_eq!(
        &rig.data[0].durable_snapshot()[..CHUNK as usize],
        b0.as_slice(),
        "self-heal rewrite + flush must persist reconstructed bytes onto Data(0)"
    );
    // Subsequent read hits Data(0) directly without degraded reconstruction.
    let deg_before = m0.degraded_reads;
    {
        let c = rig.core.clone();
        let expect = b0.clone();
        drive(&mut exe, async move {
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled = c.read(0, 0, &mut got).await.unwrap();
            assert_eq!(filled.as_slice(), expect.as_slice());
        });
    }
    assert_eq!(
        metrics_for(&rig.core, DiskRef::Data(0)).degraded_reads,
        deg_before
    );

    // 2. Corrupted verify read (`SilentCorruptRead` on verify read):
    //    verify read catches `verify_buf != buf` and fails Data(0) while returning exact data.
    rig.data[0].push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
    rig.data[0].push_fault(OpKind::Read, FaultAction::SilentCorruptRead);
    {
        let c = rig.core.clone();
        let expect = b0.clone();
        drive(&mut exe, async move {
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled = c
                .read(0, 0, &mut got)
                .await
                .expect("read must still return reconstructed bytes on verify mismatch");
            assert_eq!(filled.as_slice(), expect.as_slice());
        });
    }
    assert_eq!(
        health_for(&rig.core, DiskRef::Data(0)),
        DiskHealth::Failed,
        "verify_buf != buf mismatch must fail Data(0)"
    );

    // 3. Sticky read-only fault on Data(1) (writes & flushes succeed, ALL reads fail):
    //    verify read catches sticky read fault, fails Data(1), and returns reconstructed bytes!
    let rig2 = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master ^ 7, &l, 1, params())
                .await
                .expect("rig2")
        })
    };
    {
        let c = rig2.core.clone();
        let (a, b) = (b0.clone(), b1.clone());
        drive(&mut exe, async move {
            c.settle().await.unwrap();
            write_full(&c, 0, 0, &a).await;
            write_full(&c, 1, 0, &b).await;
            c.settle().await.unwrap();
        });
    }
    rig2.data[1].set_fault_all(OpKind::Read, FaultAction::ErrIo { transient: false });
    {
        let c = rig2.core.clone();
        let expect = b1.clone();
        drive(&mut exe, async move {
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled = c
                .read(1, 0, &mut got)
                .await
                .expect("sticky read-only fault must still return reconstructed bytes");
            assert_eq!(filled.as_slice(), expect.as_slice());
        });
    }
    assert_eq!(
        health_for(&rig2.core, DiskRef::Data(1)),
        DiskHealth::Failed,
        "sticky read-only fault must fail Data(1) via verify read"
    );

    // 4. Unhealable fatal read with 0 healthy parities fails the disk and returns Dead.
    rig2.core.fail_disk(DiskRef::Parity(0));
    rig2.data[0].push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
    {
        let c = rig2.core.clone();
        drive(&mut exe, async move {
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let err = c.read(0, 0, &mut got).await.unwrap_err();
            assert!(matches!(err, ArrayError::Dev(DevError::Dead)), "{err:?}");
        });
    }
    assert_eq!(
        health_for(&rig2.core, DiskRef::Data(0)),
        DiskHealth::Failed,
        "unhealable fatal read with 0 parity must mark Data(0) Failed"
    );
}

#[test]
fn sim_data_rebuild_crash_resume_fencing_recomputes_dirty_regions() {
    let seed = sim_test_seed("sim_data_rebuild_crash_resume_fencing_recomputes_dirty_regions");
    let master = seed.get();
    let lens = vec![64 * 1024; 3]; // 8 chunks, 2 regions (4 chunks/region)
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params()).await.expect("rig")
        })
    };

    let mut shadow: Vec<Vec<u8>> = lens.iter().map(|&l| vec![0u8; l as usize]).collect();
    {
        let c = rig.core.clone();
        let mut s = shadow.clone();
        shadow = drive(&mut exe, async move {
            c.settle().await.unwrap();
            for (v, sv) in s.iter_mut().enumerate() {
                for g in 0..8u64 {
                    let b = fill_bytes(master, &format!("init-{v}-{g}"), CHUNK as usize);
                    let off = g * CHUNK;
                    sv[off as usize..off as usize + CHUNK as usize].copy_from_slice(b.as_slice());
                    write_full(&c, v, off, &b).await;
                }
            }
            c.settle().await.unwrap();
            s
        });
    }

    // Fail Data(0), start rebuild onto `sp0`, advance to checkpoint 5*STEP (region 1), flush `sp0`.
    rig.core.fail_disk(DiskRef::Data(0));
    let sp0 = SimDev::new(lens[0], substream(master, "fence-sp0"));
    rig.core.replace_data_disk(0, sp0.clone()).unwrap();
    let ckpt = 5 * CHUNK;
    {
        let c = rig.core.clone();
        let sp = sp0.clone();
        drive(&mut exe, async move {
            let rep = c.data_rebuild_step(ckpt).await.unwrap();
            assert_eq!(rep.progress.cursor, ckpt);
            sp.flush().await.unwrap();
        });
    }

    let rstate = TaskCheckpoint {
        task_kind: TaskKind::RebuildData,
        clean_pause: false,
        phase: 0,
        old_part_uuid: PayloadPartUuid::from_bytes([0x11; 16]).unwrap(),
        new_part_uuid: PayloadPartUuid::from_bytes([0x22; 16]).unwrap(),
        new_meta_part_uuid: None,
        new_intent_part_uuid: None,
        cursor_bytes: ckpt,
        parity_epoch: 0,
    };

    // Issue a live degraded write to Rebuilding Data(0) in region 0 (offset STEP < ckpt!).
    // Parity lands durably with region 0 marked dirty, while `sp0`'s volatile
    // write is lost on the simulated power cut!
    let updated_g1 = fill_bytes(master, "updated-g1", CHUNK as usize);
    shadow[0][CHUNK as usize..2 * CHUNK as usize].copy_from_slice(updated_g1.as_slice());
    {
        let c = rig.core.clone();
        let p0 = rig.parity[0].clone();
        let w = updated_g1.clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            c.write(0, CHUNK, &wb).await.unwrap();
            p0.flush().await.unwrap();
        });
    }
    // Simulate unclean crash: spare loses volatile write; parity kept it.
    sp0.power_cut_deterministic(|_| false);
    power_cut_all(&rig);
    assert_ne!(
        &sp0.durable_snapshot()[CHUNK as usize..2 * CHUNK as usize],
        updated_g1.as_slice(),
        "precondition: spare lost volatile update below cursor_bytes"
    );

    // Reboot: Data(0) is Failed, read `boot_dirty_regions` BEFORE recovery, fence resume plan!
    let reopened = {
        let data_specs = vec![
            DataSlotSpec::failed(lens[0], rig.data[0].io_align()),
            DataSlotSpec::healthy(rig.data[1].clone()),
            DataSlotSpec::healthy(rig.data[2].clone()),
        ];
        let parity_specs = vec![ParitySlotSpec::healthy(
            rig.parity[0].clone(),
            rig.intents[0].clone(),
            IntentInitMode::OpenOrRecreate,
        )];
        drive(&mut exe, async move {
            assemble_sim_core(params(), data_specs, parity_specs)
                .await
                .expect("reopen")
        })
    };
    let boot_dirty: Vec<u64> = reopened.dirty_region_union().ones().collect();
    assert!(boot_dirty.contains(&0), "region 0 must be dirty at boot");
    let decision = compute_resume_plan(
        &rstate,
        MemberRole::Data,
        MemberState::Failed,
        0,
        Some(&boot_dirty),
        REGION,
    );
    assert_eq!(
        decision,
        ResumeDecision::RecomputeRegionsThenResume {
            regions: vec![0],
            cursor_bytes: ckpt,
        }
    );

    // Recover -> resume at `ckpt` -> `data_rebuild_regions(&[0])` -> finish rebuild -> verify!
    {
        let c = reopened.clone();
        let sp = sp0.clone();
        drive(&mut exe, async move {
            c.recover().await.unwrap();
            c.replace_data_disk_at_cursor(0, sp, ckpt).unwrap();
            c.data_rebuild_regions(&[0]).await.unwrap();
            let done = c.data_rebuild_step(64 * CHUNK).await.unwrap();
            assert!(done.progress.done);
            c.settle().await.unwrap();
            let ver = c.verify_step(64 * CHUNK).await.unwrap();
            assert!(ver.progress.done);
            assert_eq!(ver.mismatched_bytes, 0);
        });
    }

    assert_eq!(
        sp0.durable_snapshot(),
        shadow[0],
        "fenced data rebuild must recompute dirty region 0 onto spare and match full shadow"
    );
    let slices: Vec<&[u8]> = shadow.iter().map(Vec::as_slice).collect();
    check_parity_against_images(&slices, &rig.parity, 512, 1, None)
        .expect("parity consistent with shadow after fenced data rebuild");
}

fn build_seeded_2d2p(
    exe: &mut SimExecutor,
    seed: u64,
    lens: &[u64],
    b0: &[u8],
    b1: &[u8],
) -> SimRig {
    let l = lens.to_vec();
    let rig = drive(exe, async move {
        SimRig::build(seed, &l, 2, params()).await.expect("rig")
    });
    let c = rig.core.clone();
    let (a, b) = (b0.to_vec(), b1.to_vec());
    drive(exe, async move {
        c.settle().await.unwrap();
        write_full(&c, 0, 0, &a).await;
        write_full(&c, 1, 0, &b).await;
        c.settle().await.unwrap();
    });
    rig
}

#[test]
fn sim_degraded_write_single_missing_transient_parity_partial_rollback_and_fallback() {
    let seed = sim_test_seed(
        "sim_degraded_write_single_missing_transient_parity_partial_rollback_and_fallback",
    );
    let master = seed.get();
    let lens = vec![64 * 1024, 64 * 1024]; // N = 2, P = 2
    let mut exe = SimExecutor::from_seed(master);

    let b0 = fill_bytes(master, "p-old-d0", CHUNK as usize);
    let b1 = fill_bytes(master, "p-old-d1", CHUNK as usize);
    let b0_new = fill_bytes(master, "p-new-d0", CHUNK as usize);

    // Path A: Rebuilding Data(0) (chunk 0 already holds b0), P & Q Healthy.
    // Guest writes `b0_new` to Data(0); P writes NEW, Q fails transiently.
    // Rollback must read Q, restore P to OLD, and after rebuild promotes
    // Data(0) to Healthy (no crash!), verify == 0 and failing Data(1)
    // reconstructs exact `b1` from Data(0) + P.
    let rig_a = build_seeded_2d2p(&mut exe, master ^ 1, &lens, &b0, &b1);
    rig_a.core.fail_disk(DiskRef::Data(0));
    let sp_a = SimDev::new(lens[0], substream(master, "sp-a"));
    rig_a.core.replace_data_disk(0, sp_a.clone()).unwrap();
    {
        let c = rig_a.core.clone();
        drive(&mut exe, async move {
            let rep = c.data_rebuild_step(CHUNK).await.unwrap();
            assert!(!rep.progress.done);
        });
    }
    rig_a.parity[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    {
        let c = rig_a.core.clone();
        let w = b0_new.clone();
        let expect_d1 = b1.clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            let err = c
                .write(0, 0, &wb)
                .await
                .expect_err("transient Q write must fail request");
            assert!(matches!(
                err,
                ArrayError::Dev(DevError::Io {
                    transient: true,
                    ..
                })
            ));
            // Finish rebuild without crashing: Data(0) promotes Healthy!
            let done = c.data_rebuild_step(64 * CHUNK).await.unwrap();
            assert!(done.progress.done);
            assert_eq!(health_for(&c, DiskRef::Data(0)), DiskHealth::Healthy);
            assert_eq!(health_for(&c, DiskRef::Parity(0)), DiskHealth::Healthy);
            assert_eq!(health_for(&c, DiskRef::Parity(1)), DiskHealth::Healthy);

            let ver = c.verify_step(64 * CHUNK).await.unwrap();
            assert!(ver.progress.done);
            assert_eq!(
                ver.mismatched_bytes, 0,
                "Path A: rollback from Q must restore P to OLD so promoted Data(0) matches P and Q"
            );

            // Fail Data(1) and Q so Data(1) is reconstructed strictly from Data(0) + P.
            c.fail_disk(DiskRef::Data(1));
            c.fail_disk(DiskRef::Parity(1));
            let mut got_d1 = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled_d1 = c.read(1, 0, &mut got_d1).await.unwrap();
            assert_eq!(filled_d1.as_slice(), expect_d1.as_slice());
        });
    }

    // Path B: Failed Data(0), P & Q Healthy. Guest writes `b0_new` to Data(0);
    // P writes NEW, Q fails transiently -> rollback restores P to OLD ->
    // Data(1) fails online (`missing_data == 2`): degraded_read(Data(1)) must
    // solve RS(P, Q) cleanly and return exact original `b1` (never corrupting D1!).
    let rig_b = build_seeded_2d2p(&mut exe, master ^ 2, &lens, &b0, &b1);
    rig_b.core.fail_disk(DiskRef::Data(0));
    rig_b.parity[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    {
        let c = rig_b.core.clone();
        let w = b0_new.clone();
        let (expect_d0, expect_d1) = (b0.clone(), b1.clone());
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            let err = c.write(0, 0, &wb).await.unwrap_err();
            assert!(matches!(
                err,
                ArrayError::Dev(DevError::Io {
                    transient: true,
                    ..
                })
            ));
            // Now Data(1) fails online without any crash -> missing_data == 2.
            c.fail_disk(DiskRef::Data(1));
            let mut got_d1 = MaybeFilled::new_unfilled(CHUNK as usize);
            let mut got_d0 = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled_d1 = c.read(1, 0, &mut got_d1).await.unwrap();
            let filled_d0 = c.read(0, 0, &mut got_d0).await.unwrap();
            assert_eq!(
                filled_d1.as_slice(),
                expect_d1.as_slice(),
                "Path B: degraded_read(D1) must match exact original D1"
            );
            assert_eq!(
                filled_d0.as_slice(),
                expect_d0.as_slice(),
                "Path B: degraded_read(D0) must match rolled-back original D0"
            );
        });
    }

    // Path C (fallback 2a): Q fails transiently on BOTH the write AND the
    // rollback read -> P (which wrote NEW) must be marked Failed so surviving
    // healthy Q stays consistent with OLD and Rebuilding Data(0) promotes cleanly.
    let rig_c = build_seeded_2d2p(&mut exe, master ^ 3, &lens, &b0, &b1);
    rig_c.core.fail_disk(DiskRef::Data(0));
    let sp_c = SimDev::new(lens[0], substream(master, "sp-c"));
    rig_c.core.replace_data_disk(0, sp_c).unwrap();
    {
        let c = rig_c.core.clone();
        drive(&mut exe, async move {
            let _ = c.data_rebuild_step(CHUNK).await.unwrap();
        });
    }
    rig_c.parity[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    rig_c.parity[1].push_fault(OpKind::Read, FaultAction::ErrIo { transient: true });
    {
        let c = rig_c.core.clone();
        let w = b0_new.clone();
        let (expect_d0, expect_d1) = (b0.clone(), b1.clone());
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            let err = c.write(0, 0, &wb).await.unwrap_err();
            assert!(matches!(
                err,
                ArrayError::Dev(DevError::Io {
                    transient: true,
                    ..
                })
            ));
            assert_eq!(
                health_for(&c, DiskRef::Parity(0)),
                DiskHealth::Failed,
                "Path C: written P must be marked Failed when rollback read on healthy Q fails"
            );
            assert_eq!(health_for(&c, DiskRef::Parity(1)), DiskHealth::Healthy);
            let done = c.data_rebuild_step(64 * CHUNK).await.unwrap();
            assert!(done.progress.done);
            assert_eq!(health_for(&c, DiskRef::Data(0)), DiskHealth::Healthy);

            // Prove promoted Data(0) and surviving healthy Q both agree on OLD:
            // read Data(0) directly == b0, and fail Data(1) to reconstruct b1 via Data(0) + Q.
            let mut got_d0 = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled_d0 = c.read(0, 0, &mut got_d0).await.unwrap();
            assert_eq!(filled_d0.as_slice(), expect_d0.as_slice());
            c.fail_disk(DiskRef::Data(1));
            let mut got_d1 = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled_d1 = c.read(1, 0, &mut got_d1).await.unwrap();
            assert_eq!(filled_d1.as_slice(), expect_d1.as_slice());
        });
    }

    // Path D1 (fallback 2b, Rebuilding Q): P=Healthy, Q=Rebuilding, D0=Failed.
    // P writes NEW, Rebuilding Q fails transiently -> no unwritten Healthy
    // parity exists, so Rebuilding Q must be marked Failed against NEW P.
    let rig_d = build_seeded_2d2p(&mut exe, master ^ 4, &lens, &b0, &b1);
    rig_d.core.fail_disk(DiskRef::Parity(1));
    let q_spare = SimDev::new(
        parity_dev_len(pcover(&lens, 512), REGION),
        substream(master, "path-d-q-spare"),
    );
    let q_intent = SimDev::new(
        intent_dev_len(pcover(&lens, 512), REGION),
        substream(master, "path-d-q-intent"),
    );
    {
        let c = rig_d.core.clone();
        let qi = q_intent.clone();
        let qs = q_spare.clone();
        let region_count = pcover(&lens, 512).div_ceil(REGION);
        drive(&mut exe, async move {
            let ip =
                ferraid_core::intent::IntentParams::new(UUID, [0x9D; 16], REGION, region_count);
            let log = IntentLog::create(qi, ip).await.unwrap();
            c.replace_parity_disk(1, qs, log).unwrap();
        });
    }
    rig_d.core.fail_disk(DiskRef::Data(0));
    q_spare.push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    {
        let c = rig_d.core.clone();
        let w = b0_new.clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            let err = c.write(0, 0, &wb).await.unwrap_err();
            assert!(matches!(
                err,
                ArrayError::Dev(DevError::Io {
                    transient: true,
                    ..
                })
            ));
            assert_eq!(health_for(&c, DiskRef::Parity(0)), DiskHealth::Healthy);
            assert_eq!(
                health_for(&c, DiskRef::Parity(1)),
                DiskHealth::Failed,
                "Path D1: unwritten Rebuilding Q must be marked Failed against NEW P"
            );
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled = c.read(0, 0, &mut got).await.unwrap();
            assert_eq!(filled.as_slice(), w.as_slice());
        });
    }

    // Path D2 (fallback 2b, Rebuilding D0 spare): P & Q Healthy, D0 Rebuilding;
    // P writes NEW, Q fails transiently on write AND dies fatally on rollback
    // read -> no unwritten Healthy parity survives -> Rebuilding D0 spare MUST
    // be marked Failed so it cannot promote stale OLD bytes against NEW P.
    let rig_d2 = build_seeded_2d2p(&mut exe, master ^ 5, &lens, &b0, &b1);
    rig_d2.core.fail_disk(DiskRef::Data(0));
    let sp_d2 = SimDev::new(lens[0], substream(master, "sp-d2"));
    rig_d2.core.replace_data_disk(0, sp_d2).unwrap();
    {
        let c = rig_d2.core.clone();
        drive(&mut exe, async move {
            let _ = c.data_rebuild_step(CHUNK).await.unwrap();
        });
    }
    rig_d2.parity[1].push_fault(OpKind::Write, FaultAction::ErrIo { transient: true });
    rig_d2.parity[1].push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
    {
        let c = rig_d2.core.clone();
        let w = b0_new.clone();
        drive(&mut exe, async move {
            let wb = to_aligned(&w);
            let err = c.write(0, 0, &wb).await.unwrap_err();
            assert!(matches!(
                err,
                ArrayError::Dev(DevError::Io {
                    transient: true,
                    ..
                })
            ));
            assert_eq!(health_for(&c, DiskRef::Parity(0)), DiskHealth::Healthy);
            assert_eq!(health_for(&c, DiskRef::Parity(1)), DiskHealth::Failed);
            assert_eq!(
                health_for(&c, DiskRef::Data(0)),
                DiskHealth::Failed,
                "Path D2: Rebuilding D0 spare must be marked Failed so it cannot promote stale OLD against NEW P"
            );
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled = c.read(0, 0, &mut got).await.unwrap();
            assert_eq!(filled.as_slice(), w.as_slice());
        });
    }
}

#[test]
fn sim_read_only_fatal_read_never_writes_and_preserves_read_error() {
    let seed = sim_test_seed("sim_read_only_fatal_read_never_writes_and_preserves_read_error");
    let master = seed.get();
    let lens = vec![64 * 1024, 64 * 1024];
    let mut exe = SimExecutor::from_seed(master);
    let rig = {
        let l = lens.clone();
        drive(&mut exe, async move {
            SimRig::build(master, &l, 1, params()).await.expect("rig")
        })
    };

    let b0 = fill_bytes(master, "ro-d0", CHUNK as usize);
    let b1 = fill_bytes(master, "ro-d1", CHUNK as usize);
    {
        let c = rig.core.clone();
        let (a, b) = (b0.clone(), b1.clone());
        drive(&mut exe, async move {
            c.settle().await.unwrap();
            write_full(&c, 0, 0, &a).await;
            write_full(&c, 1, 0, &b).await;
            c.settle().await.unwrap();
        });
    }

    // Put core into `--read-only` mode (e.g. `ferraid up --read-only`).
    rig.core.set_read_only(true);
    assert!(rig.core.is_read_only());

    let writes_before = metrics_for(&rig.core, DiskRef::Data(1)).dev_writes;
    let flushes_before = metrics_for(&rig.core, DiskRef::Data(1)).dev_flushes;
    rig.data[1].push_fault(OpKind::Read, FaultAction::ErrIo { transient: false });
    {
        let c = rig.core.clone();
        let expect = b1.clone();
        drive(&mut exe, async move {
            let mut got = MaybeFilled::new_unfilled(CHUNK as usize);
            let filled = c
                .read(1, 0, &mut got)
                .await
                .expect("read-only fatal read must still reconstruct from parity");
            assert_eq!(filled.as_slice(), expect.as_slice());
        });
    }

    assert_eq!(
        health_for(&rig.core, DiskRef::Data(1)),
        DiskHealth::Failed,
        "read-only fatal read must fail Data(1) without attempting rewrite"
    );
    let m1 = metrics_for(&rig.core, DiskRef::Data(1));
    assert_eq!(
        m1.dev_writes, writes_before,
        "read-only mode must issue ZERO device writes during fatal read handling"
    );
    assert_eq!(
        m1.dev_flushes, flushes_before,
        "read-only mode must issue ZERO device flushes during fatal read handling"
    );
    assert_eq!(m1.write_errors, 0);
    assert_eq!(m1.read_errors, 1);
    let last = m1.last_error.expect("last_error recorded");
    assert_eq!(
        last.op,
        IoOpKind::Read,
        "read-only fatal read must preserve original IoOpKind::Read error"
    );
}
