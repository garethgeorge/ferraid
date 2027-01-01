use super::*;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ferraid_core::array::{ArrayStats, OpUnit, Progress, RecoveryReport};
use ferraid_core::disk::{CoreDiskError, DiskMetrics};
use ferraid_proto::status::{
    ArrayState, ArrayStatus, JobHandle, JobOutcome, JobTerminalState, LiveJobSnapshot,
    MemberStatus, MetadataStatus, OpProgress, WindowedRate,
};

use super::super::faults::format_core_disk_error;
use super::super::replace::classify_and_verify_exclusive;

fn sample_snapshot(read_only: bool, recovering: bool) -> CoreSnapshot {
    let ops = if recovering {
        vec![OpProgress {
            boot_id: 1,
            job_id: 1,
            snapshot: LiveJobSnapshot::Resync(RecoveryReport {
                progress: Progress {
                    kind: OpKind::Resync,
                    unit: OpUnit::Regions,
                    cursor: 0,
                    total: 4,
                    done: false,
                },
                bytes_rewritten: 0,
                unrecoverable_bytes: 0,
                total_bytes: 0,
                was_clean: false,
            }),
            elapsed_ms: 10,
            rate: WindowedRate::default(),
            paused: false,
            cancellable: false,
        }]
    } else {
        Vec::new()
    };
    CoreSnapshot {
        snapshot_version: 1,
        boot_id: 1,
        started_at: Instant::now(),
        status: ArrayStatus {
            array_name: "tank".into(),
            array_guid: Guid([0x55; 16]),
            config_seqno: 7,
            state: if recovering {
                ArrayState::Resyncing
            } else {
                ArrayState::Healthy
            },
            stats: ArrayStats::default(),
            dirty_regions: 0,
            members: vec![
                MemberStatus {
                    guid: Guid([0xaa; 16]),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    dref: DiskRef::Data(0),
                    dev_path: "/tmp/d0.img".into(),
                    health: DiskHealth::Healthy,
                    size_bytes: 1 << 20,
                    metrics: DiskMetrics::default(),
                    slot: 0,
                    failure_reason: None,
                },
                MemberStatus {
                    guid: {
                        let mut b = [0xab; 16];
                        b[15] = 0x01;
                        Guid(b)
                    },
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    dref: DiskRef::Data(1),
                    dev_path: "/tmp/d1.img".into(),
                    health: DiskHealth::Healthy,
                    size_bytes: 1 << 20,
                    metrics: DiskMetrics::default(),
                    slot: 1,
                    failure_reason: None,
                },
                MemberStatus {
                    guid: {
                        let mut b = [0xab; 16];
                        b[15] = 0x02;
                        Guid(b)
                    },
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    dref: DiskRef::Parity(0),
                    dev_path: String::new(),
                    health: DiskHealth::Healthy,
                    size_bytes: 1 << 20,
                    metrics: DiskMetrics::default(),
                    slot: 0,
                    failure_reason: None,
                },
            ],
            ops,
            recent_jobs: Vec::new(),
            region_size: 65536,
            parity_cover: 1 << 20,
            metadata: MetadataStatus::default(),
            read_only,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
        },
        disk_telemetry: Vec::new(),
        vdevs: Vec::new(),
        user_recovery_unavailable: false,
        last_sweep: None,
    }
}

#[test]
fn preview_online_plan_resolves_name_guid_and_dev_path_and_checks_preconditions() {
    let snap = sample_snapshot(false, false);

    // Name, 8-hex GUID prefix, full GUID, and dev_path all produce identical plans for data-0.
    let p_name = preview_online_plan(
        &snap,
        &PlanAction::DiskFail {
            disk: "data-0".into(),
        },
    )
    .unwrap();
    let p_prefix = preview_online_plan(
        &snap,
        &PlanAction::DiskFail {
            disk: "aaaaaaaa".into(),
        },
    )
    .unwrap();
    let p_full = preview_online_plan(
        &snap,
        &PlanAction::DiskFail {
            disk: Guid([0xaa; 16]).to_hex().to_uppercase(),
        },
    )
    .unwrap();
    let p_path = preview_online_plan(
        &snap,
        &PlanAction::DiskFail {
            disk: "/tmp/d0.img".into(),
        },
    )
    .unwrap();
    assert_eq!(p_name.config_seqno, 7);
    assert_eq!(p_name.target_fingerprint, p_prefix.target_fingerprint);
    assert_eq!(p_name.target_fingerprint, p_full.target_fingerprint);
    assert_eq!(p_name.target_fingerprint, p_path.target_fingerprint);

    // Ambiguous GUID prefix (`abababab`) and unknown member map to NotFound.
    assert!(matches!(
        preview_online_plan(
            &snap,
            &PlanAction::DiskFail {
                disk: "abababab".into()
            }
        ),
        Err(CoordRpcError::Error {
            code: RpcErrorCode::NotFound,
            ..
        })
    ));
    assert!(matches!(
        preview_online_plan(
            &snap,
            &PlanAction::DiskFail {
                disk: "missing".into()
            }
        ),
        Err(CoordRpcError::Error {
            code: RpcErrorCode::NotFound,
            ..
        })
    ));

    // Reattach without recorded dev_path maps to InvalidRequest.
    assert!(matches!(
        preview_online_plan(
            &snap,
            &PlanAction::DiskReattach {
                disk: "parity-0".into()
            }
        ),
        Err(CoordRpcError::Error {
            code: RpcErrorCode::InvalidRequest,
            ..
        })
    ));

    // Distinct members at the same seqno produce distinct DiskFail fingerprints.
    let p_data1 = preview_online_plan(
        &snap,
        &PlanAction::DiskFail {
            disk: "data-1".into(),
        },
    )
    .unwrap();
    assert_ne!(p_name.target_fingerprint, p_data1.target_fingerprint);

    // Read-only and recovering states map to InvalidState.
    let ro_snap = sample_snapshot(true, false);
    assert!(matches!(
        preview_online_plan(
            &ro_snap,
            &PlanAction::DiskFail {
                disk: "data-0".into()
            }
        ),
        Err(CoordRpcError::Error {
            code: RpcErrorCode::InvalidState,
            ..
        })
    ));
    let rec_snap = sample_snapshot(false, true);
    assert!(matches!(
        preview_online_plan(
            &rec_snap,
            &PlanAction::DiskFail {
                disk: "data-0".into()
            }
        ),
        Err(CoordRpcError::Error {
            code: RpcErrorCode::InvalidState,
            ..
        })
    ));
}

#[test]
fn online_plan_helpers_and_health_summary_cover_edge_cases() {
    assert_eq!(
        online_action_target_disk(&PlanAction::DiskFail {
            disk: "data-0".into()
        }),
        "data-0"
    );
    assert_eq!(
        online_action_target_disk(&PlanAction::DiskReplace {
            disk: "data-0".into(),
            new_dev: "/dev/sdc".into(),
        }),
        "data-0"
    );
    assert_eq!(
        online_action_target_disk(&PlanAction::DiskReattach {
            disk: "data-0".into(),
        }),
        "data-0"
    );

    let (healthy_parity, missing_data) = count_health_summary([
        (MemberRole::Data, DiskHealth::Healthy),
        (MemberRole::Data, DiskHealth::Failed),
        (MemberRole::Parity, DiskHealth::Healthy),
        (MemberRole::Parity, DiskHealth::Absent),
    ]);
    assert_eq!(healthy_parity, 1);
    assert_eq!(missing_data, 1);

    let snap = sample_snapshot(false, false);
    let reattach = preview_online_plan(
        &snap,
        &PlanAction::DiskReattach {
            disk: "data-0".into(),
        },
    )
    .expect("reattach with recorded dev_path should plan cleanly");
    assert_eq!(reattach.config_seqno, 7);
}

#[test]
fn format_core_disk_error_uses_os_error_for_errno_and_display_without_errno() {
    use ferraid_core::disk::metrics::{DevErrorClass, IoOpKind};

    let eio = format_core_disk_error(CoreDiskError {
        op: IoOpKind::Read,
        offset: 64 * 1024,
        errno: Some(libc::EIO),
        class: DevErrorClass::Fatal,
    });
    assert!(
        eio.starts_with("read error @ 64 KiB: "),
        "unexpected EIO text: {eio}"
    );
    assert!(
        eio.contains("os error 5"),
        "missing OS errno detail in: {eio}"
    );
    assert!(
        !eio.contains("CoreDiskError {"),
        "must not emit Debug syntax: {eio}"
    );

    let eagain = format_core_disk_error(CoreDiskError {
        op: IoOpKind::Write,
        offset: 4096,
        errno: Some(libc::EAGAIN),
        class: DevErrorClass::Transient,
    });
    assert!(
        eagain.starts_with("transient write error @ 4 KiB: "),
        "unexpected EAGAIN text: {eagain}"
    );

    let dead = format_core_disk_error(CoreDiskError {
        op: IoOpKind::Read,
        offset: 64 * 1024,
        errno: None,
        class: DevErrorClass::Fatal,
    });
    assert_eq!(dead, "read error @ 64 KiB (device dead)");

    let invalid = format_core_disk_error(CoreDiskError {
        op: IoOpKind::Flush,
        offset: 512,
        errno: None,
        class: DevErrorClass::InvalidRange,
    });
    assert_eq!(invalid, "flush error @ 512 B (invalid range)");
}

#[test]
fn reconcile_failed_members_persists_second_failure_after_first_enters_rebuilding() {
    use crate::coordinator::boot::StartOptions;
    use crate::coordinator::mailbox::{CoordMsg, DoorbellChannel};
    use crate::coordinator::tests::build_inprocess_coord_state;
    use crate::disk::host_config::{
        CONFIG_IMG_FILENAME, create_or_ensure_config_img, pool_intent_path,
    };
    use crate::disk::member_format::{
        commit_gpt_member, format_host_intent_file, generate_guid, intent_params_with_epoch,
        plan_gpt_member,
    };
    use crate::io::metered_dev::{AtomicDiskTelemetry, MeteredUringDev};
    use crate::io::uring_dev::{UringDev, UringReactor};
    use crate::test_support::{make_sparse, tempdir};
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta,
        PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use ferraid_proto::telemetry::IoClass;

    // Build a 2-parity (N=2, P=2) pool so failing data-0 -> replacing data-0
    // (Rebuilding) -> failing data-1 keeps the array operable while aliasing
    // `failed_disk_count() == 1` across two distinct failed members.
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let disk_len = 4u64 << 20;
    let region_size = 16u64 << 10;
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let p1 = dir.path().join("p1.img");
    let spare0 = dir.path().join("spare0.img");
    for p in [&d0, &d1, &p0, &p1, &spare0] {
        make_sparse(p, disk_len);
    }

    let array_guid = generate_guid().unwrap();
    let mut members = Vec::with_capacity(4);
    let mut replicas = Vec::new();
    let has_cfg = ConfigPlacement::OnDisk.has_disk_config();
    for (i, path) in [&d0, &d1].iter().enumerate() {
        let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
        let plan = plan_gpt_member(
            path,
            lock.as_backing_ref(),
            MemberRole::Data,
            has_cfg,
            false,
            "p2p",
        )
        .unwrap();
        let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
        replicas.push((
            fmt.meta_slice.unwrap(),
            ReplicaId::Disk(fmt.meta_part_uuid.unwrap()),
        ));
        members.push(MemberMeta::new_data(
            fmt.part_uuid,
            DataSlot::new(i as u8).unwrap(),
            MemberState::Ok,
            fmt.usable_bytes,
            fmt.meta_part_uuid,
        ));
    }
    let parity_cover = members[0].usable_bytes;
    for (kind, path) in [(ParityKind::P, &p0), (ParityKind::Q, &p1)] {
        let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
        let plan = plan_gpt_member(
            path,
            lock.as_backing_ref(),
            MemberRole::Parity,
            has_cfg,
            false,
            "p2p",
        )
        .unwrap();
        let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
        let iparams = intent_params_with_epoch(
            *array_guid.as_bytes(),
            *fmt.part_uuid.as_bytes(),
            region_size,
            parity_cover,
            0,
        );
        format_host_intent_file(
            &pool_intent_path(&pools_dir, &array_guid.to_hex(), &fmt.part_uuid.to_hex()),
            &iparams,
        )
        .unwrap();
        replicas.push((
            fmt.meta_slice.unwrap(),
            ReplicaId::Disk(fmt.meta_part_uuid.unwrap()),
        ));
        members.push(MemberMeta::new_parity(
            fmt.part_uuid,
            kind,
            MemberState::Ok,
            fmt.usable_bytes,
            0,
            fmt.meta_part_uuid,
            None,
        ));
    }
    let d0_pu = members[0].part_uuid;
    let d1_pu = members[1].part_uuid;

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::OnDisk,
        array_guid: PoolGuid::try_from(array_guid).unwrap(),
        array_name: PoolName::new("p2p").unwrap(),
        region_size,
        io_align: DEFAULT_IO_ALIGN,
        members,
    };
    let cfg_img = pools_dir
        .join(array_guid.to_hex())
        .join(CONFIG_IMG_FILENAME);
    create_or_ensure_config_img(&cfg_img).unwrap();
    replicas.push((FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0)));
    smol::block_on(ConfigMirror::format(replicas, meta)).unwrap();

    let mut opts = StartOptions::for_pool("p2p");
    opts.host_config_dir = Some(pools_dir);
    opts.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
    let mut doorbell_buf = Box::new(0u64);
    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

    let drive_idle = |exe: &Rc<smol::LocalExecutor<'static>>,
                      reactor: &UringReactor,
                      channel: &Arc<DoorbellChannel<CoordMsg>>,
                      doorbell_buf: &mut Box<u64>,
                      state: &Rc<CoordState>| {
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            assert!(Instant::now() < deadline, "reconcile timed out");
            while exe.try_tick() {}
            if !state.config.commit_in_flight() {
                break;
            }
            if reactor.submit_and_drain().unwrap() {
                reactor
                    .arm_doorbell(
                        channel.eventfd_raw(),
                        &mut **doorbell_buf as *mut u64 as *mut u8,
                    )
                    .unwrap();
            }
        }
        while exe.try_tick() {}
    };

    // 1. Fail data-0 -> housekeeping reconcile persists MemberState::Failed + emits DiskFailed.
    state.core.fail_disk(DiskRef::Data(0));
    assert_eq!(state.core.failed_disk_count(), 1);
    state.reconcile_failed_members();
    drive_idle(&exe, &reactor, &channel, &mut doorbell_buf, &state);
    assert_eq!(
        state.config.current().0.member(d0_pu).unwrap().state,
        MemberState::Failed
    );

    // 2. Replace data-0 (Failed -> Rebuilding: failed_disk_count drops 1 -> 0).
    let spare_dev = UringDev::open(&spare0, reactor.clone())
        .unwrap()
        .slice(0, parity_cover)
        .unwrap();
    let metered_spare = MeteredUringDev::with_telemetry(
        spare_dev,
        Arc::new(AtomicDiskTelemetry::new(state.boot.started_at)),
        IoClass::Data,
    );
    state
        .core
        .replace_data_disk_at_cursor(0, metered_spare, 0)
        .unwrap();
    assert_eq!(state.core.failed_disk_count(), 0);

    // 3. Before any housekeeping tick runs, fail data-1 (failed_disk_count returns to 1!).
    state.core.fail_disk(DiskRef::Data(1));
    assert_eq!(state.core.failed_disk_count(), 1);

    // 4. Housekeeping tick MUST NOT alias failed_disk_count == 1: data-1 MUST be
    //    persisted MemberState::Failed and emit EventKind::DiskFailed.
    state.reconcile_failed_members();
    drive_idle(&exe, &reactor, &channel, &mut doorbell_buf, &state);

    assert_eq!(
        state.config.current().0.member(d1_pu).unwrap().state,
        MemberState::Failed,
        "data-1 must be persisted Failed despite equal failed_disk_count == 1"
    );
    let (events, _, _) = state.peek.events(None, None);
    assert!(
        events
            .iter()
            .any(|e| matches!(&e.kind, EventKind::DiskFailed { disk, .. } if disk == "data-1")),
        "expected DiskFailed event for data-1, got {events:?}"
    );
    assert!(
        events.iter().any(
            |e| matches!(&e.kind, EventKind::FailurePersisted { disk, .. } if disk == "data-1")
        ),
        "expected FailurePersisted event for data-1, got {events:?}"
    );

    reactor.cancel_and_drain();
}

#[test]
fn failed_reattach_open_and_inode_drift_preserve_config_replica_and_classify_held_fd() {
    use crate::coordinator::boot::StartOptions;
    use crate::coordinator::mailbox::{CoordMsg, DoorbellChannel};
    use crate::coordinator::tests::{build_inprocess_coord_state, create_gpt_fixture_sized};
    use crate::io::uring_dev::UringReactor;
    use crate::test_support::make_sparse;

    let fx = create_gpt_fixture_sized("reattach_p6", "reapool", 4 << 20, 16 << 10);
    let mut opts = StartOptions::for_pool("reapool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = crate::disk::probe::ScanConfig::only_dir(fx._dir.path());
    let mut doorbell_buf = Box::new(0u64);
    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let state = build_inprocess_coord_state(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

    let (_, d0_guid, _) = state.resolve("data-0").unwrap();
    let d0_pu = PayloadPartUuid::try_new(d0_guid).unwrap();
    let d0_inode = state.dev_inode(d0_guid).expect("d0 dev_inode recorded");
    assert!(state.config.contains_disk_replica(d0_pu));
    let replicas_before = state.config.disk_replica_count();
    assert_eq!(replicas_before, 3);

    // Fail data-0; its config replica remains intact until an actual replacement opens it.
    state.core.fail_disk(DiskRef::Data(0));

    let drive_rx = |exe: &Rc<smol::LocalExecutor<'static>>,
                    reactor: &UringReactor,
                    channel: &Arc<DoorbellChannel<CoordMsg>>,
                    doorbell_buf: &mut Box<u64>,
                    rx: &mpsc::Receiver<Result<JobHandle, String>>| {
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            assert!(Instant::now() < deadline, "reattach reply timed out");
            while exe.try_tick() {}
            if let Ok(res) = rx.try_recv() {
                return res;
            }
            if reactor.submit_and_drain().unwrap() {
                reactor
                    .arm_doorbell(
                        channel.eventfd_raw(),
                        &mut **doorbell_buf as *mut u64 as *mut u8,
                    )
                    .unwrap();
            }
        }
    };

    // 1. Missing backing file on reattach: open fails and MUST NOT drop d0's config replica.
    let parked_d0 = fx._dir.path().join("d0_parked.img");
    std::fs::rename(&fx.d0, &parked_d0).unwrap();
    let (tx, rx) = mpsc::channel();
    state.start_replace("data-0".into(), ReplaceMode::Reattach, move |r| {
        let _ = tx.send(r);
    });
    let missing_err = drive_rx(&exe, &reactor, &channel, &mut doorbell_buf, &rx)
        .expect_err("reattach on missing file must fail");
    assert!(
        !missing_err.is_empty(),
        "expected error detail on missing reattach target"
    );
    assert!(
        state.config.contains_disk_replica(d0_pu),
        "failed reattach open must not prematurely drop config replica"
    );
    assert_eq!(state.config.disk_replica_count(), replicas_before);

    // 2. Path swap to a different file (inode drift) on reattach: rejected without dropping replica.
    make_sparse(&fx.d0, 4 << 20);
    let (tx, rx) = mpsc::channel();
    state.start_replace("data-0".into(), ReplaceMode::Reattach, move |r| {
        let _ = tx.send(r);
    });
    let drift_err = drive_rx(&exe, &reactor, &channel, &mut doorbell_buf, &rx)
        .expect_err("reattach on swapped inode must fail");
    assert!(
        drift_err.contains("changed identity"),
        "unexpected drift error: {drift_err}"
    );
    assert!(
        state.config.contains_disk_replica(d0_pu),
        "inode-drift reattach must not prematurely drop config replica"
    );
    assert_eq!(state.config.disk_replica_count(), replicas_before);

    // 3. Held-fd classification matches actual opened inode (never a pre-open stat):
    //    opening the swapped spare classifies as Spare, while opening the original
    //    d0 file (after removing the swap) classifies as SelfMember.
    let spare_backing = open_exclusive_backing::<ReadWrite>(&fx.d0).unwrap();
    let classified_spare = classify_and_verify_exclusive(
        fx.d0.clone(),
        spare_backing,
        Some(d0_inode),
        MemberRole::Data,
        false,
        false,
    )
    .unwrap();
    assert!(matches!(classified_spare, PreparedReplaceTarget::Spare(_)));
    drop(classified_spare);

    // Restore original d0.img and verify reattach succeeds via NeedsSelfRelease
    // preserving d0's original part_uuid (`self_replace == true`).
    std::fs::remove_file(&fx.d0).unwrap();
    std::fs::rename(&parked_d0, &fx.d0).unwrap();
    let (tx, rx) = mpsc::channel();
    state.start_replace("data-0".into(), ReplaceMode::Reattach, move |r| {
        let _ = tx.send(r);
    });
    drive_rx(&exe, &reactor, &channel, &mut doorbell_buf, &rx)
        .expect("reattach on restored original d0 must succeed");

    let finish_deadline = Instant::now() + Duration::from_secs(30);
    loop {
        assert!(
            Instant::now() < finish_deadline,
            "reattach rebuild timed out"
        );
        while exe.try_tick() {}
        if !state.jobs.rebuild.running() {
            break;
        }
        if reactor.submit_and_drain().unwrap() {
            reactor
                .arm_doorbell(
                    channel.eventfd_raw(),
                    &mut *doorbell_buf as *mut u64 as *mut u8,
                )
                .unwrap();
        }
    }
    while exe.try_tick() {}
    assert_eq!(
        state.config.current().0.member(d0_pu).unwrap().state,
        MemberState::Ok,
        "self-replace must preserve original payload part_uuid"
    );
    assert!(state.config.contains_disk_replica(d0_pu));
    reactor.cancel_and_drain();
}

#[test]
fn on_execute_classifies_self_replace_from_held_fd_without_preopen_stat() {
    use crate::coordinator::boot::{StartOptions, assemble_core};
    use crate::coordinator::mailbox::{CoordMsg, DoorbellChannel};
    use crate::disk::host_config::{
        CONFIG_IMG_FILENAME, create_or_ensure_config_img, pool_intent_path,
    };
    use crate::disk::member_format::{
        commit_gpt_member, format_host_intent_file, generate_guid, intent_params_with_epoch,
        plan_gpt_member,
    };
    use crate::io::uring_dev::UringReactor;
    use crate::test_support::{make_sparse, tempdir};
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta,
        PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};

    // Use ConfigPlacement::Host so d0 is NOT flocked by ConfigManager after fail_disk;
    // this directly exercises `on_execute`'s locked fast-path opening d0.img!
    let dir = tempdir();
    let pools_dir = dir.path().join("pools");
    let disk_len = 4u64 << 20;
    let region_size = 16u64 << 10;
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let spare = dir.path().join("spare.img");
    for p in [&d0, &d1, &p0, &spare] {
        make_sparse(p, disk_len);
    }
    let array_guid = generate_guid().unwrap();
    let mut members = Vec::with_capacity(3);
    let has_cfg = ConfigPlacement::Host.has_disk_config();
    for (i, path) in [&d0, &d1].iter().enumerate() {
        let lock = open_exclusive_backing::<ReadWrite>(path).unwrap();
        let plan = plan_gpt_member(
            path,
            lock.as_backing_ref(),
            MemberRole::Data,
            has_cfg,
            false,
            "hpool",
        )
        .unwrap();
        let fmt = commit_gpt_member(path, &lock, &plan).unwrap();
        members.push(MemberMeta::new_data(
            fmt.part_uuid,
            DataSlot::new(i as u8).unwrap(),
            MemberState::Ok,
            fmt.usable_bytes,
            fmt.meta_part_uuid,
        ));
    }
    let parity_cover = members[0].usable_bytes;
    let p_lock = open_exclusive_backing::<ReadWrite>(&p0).unwrap();
    let p_plan = plan_gpt_member(
        &p0,
        p_lock.as_backing_ref(),
        MemberRole::Parity,
        has_cfg,
        false,
        "hpool",
    )
    .unwrap();
    let p_fmt = commit_gpt_member(&p0, &p_lock, &p_plan).unwrap();
    drop(p_lock);
    format_host_intent_file(
        &pool_intent_path(&pools_dir, &array_guid.to_hex(), &p_fmt.part_uuid.to_hex()),
        &intent_params_with_epoch(
            *array_guid.as_bytes(),
            *p_fmt.part_uuid.as_bytes(),
            region_size,
            parity_cover,
            0,
        ),
    )
    .unwrap();
    members.push(MemberMeta::new_parity(
        p_fmt.part_uuid,
        ParityKind::P,
        MemberState::Ok,
        p_fmt.usable_bytes,
        0,
        p_fmt.meta_part_uuid,
        None,
    ));
    let d0_pu = members[0].part_uuid;

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::Host,
        array_guid: PoolGuid::try_from(array_guid).unwrap(),
        array_name: PoolName::new("hpool").unwrap(),
        region_size,
        io_align: DEFAULT_IO_ALIGN,
        members,
    };
    let cfg_img = pools_dir
        .join(array_guid.to_hex())
        .join(CONFIG_IMG_FILENAME);
    create_or_ensure_config_img(&cfg_img).unwrap();
    smol::block_on(ConfigMirror::format(
        vec![(FileDev::open_locked(&cfg_img).unwrap(), ReplicaId::Host(0))],
        meta,
    ))
    .unwrap();

    let mut opts = StartOptions::for_pool("hpool");
    opts.host_config_dir = Some(pools_dir);
    opts.scan = crate::disk::probe::ScanConfig::only_dir(dir.path());
    let mut doorbell_buf = Box::new(0u64);
    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let boot = assemble_core(&opts, &reactor, &exe, &channel, &mut doorbell_buf).unwrap();
    let (state, _) = CoordState::from_boot_assembly_for_test(
        boot,
        Rc::clone(&exe),
        reactor.clone(),
        channel.doorbell(),
        ArrayState::Healthy,
    );
    state.jobs.finish_job(
        &state.jobs.recovery,
        state.jobs.recovery.complete(
            JobOutcome::Resync {
                report: RecoveryReport {
                    progress: Progress {
                        kind: OpKind::Resync,
                        unit: OpUnit::Regions,
                        cursor: 0,
                        total: 0,
                        done: true,
                    },
                    bytes_rewritten: 0,
                    unrecoverable_bytes: 0,
                    total_bytes: 0,
                    was_clean: true,
                },
            },
            JobTerminalState::Succeeded,
        ),
    );

    state.core.fail_disk(DiskRef::Data(0));
    state.publish_snapshot();

    let drive_exec =
        |exe: &Rc<smol::LocalExecutor<'static>>,
         reactor: &UringReactor,
         channel: &Arc<DoorbellChannel<CoordMsg>>,
         doorbell_buf: &mut Box<u64>,
         rx: &mpsc::Receiver<Result<ExecuteOutcome, CoordRpcError>>| {
            let deadline = Instant::now() + Duration::from_secs(15);
            loop {
                assert!(Instant::now() < deadline, "on_execute timed out");
                while exe.try_tick() {}
                if let Ok(res) = rx.try_recv() {
                    return res;
                }
                if reactor.submit_and_drain().unwrap() {
                    reactor
                        .arm_doorbell(
                            channel.eventfd_raw(),
                            &mut **doorbell_buf as *mut u64 as *mut u8,
                        )
                        .unwrap();
                }
            }
        };

    // 1. Preview `DiskReplace` against `spare.img`, then swap `spare.img` -> `d0.img`
    //    (via hardlink/rename) before `on_execute`: held-fd probe MUST reject StalePlan.
    let swap_path = dir.path().join("swap_target.img");
    std::fs::hard_link(&spare, &swap_path).unwrap();
    let snap = state.peek.snapshot();
    let action_swap = PlanAction::DiskReplace {
        disk: "data-0".into(),
        new_dev: swap_path.display().to_string(),
    };
    let plan_spare = preview_online_plan(&snap, &action_swap).unwrap();
    std::fs::remove_file(&swap_path).unwrap();
    std::fs::hard_link(&d0, &swap_path).unwrap();
    let (tx, rx) = mpsc::channel();
    state.on_execute(
        action_swap.clone(),
        plan_spare.target_fingerprint,
        plan_spare.config_seqno,
        ConfirmFlags {
            force: true,
            ..ConfirmFlags::default()
        },
        tx,
    );
    let stale_res = drive_exec(&exe, &reactor, &channel, &mut doorbell_buf, &rx);
    assert!(
        matches!(stale_res, Err(CoordRpcError::Conflict(_))),
        "path swap to self-member after preview must fail StalePlan, got {stale_res:?}"
    );

    // 2. Preview against `swap_path` (now pointing to d0's exact inode) and execute via
    //    `on_execute`'s locked fast path: held fd MUST classify as SelfMember so
    //    `self_replace == true` preserves `d0_pu` instead of formatting a brand-new GPT UUID.
    let plan_self = preview_online_plan(&state.peek.snapshot(), &action_swap).unwrap();
    let (tx, rx) = mpsc::channel();
    state.on_execute(
        action_swap,
        plan_self.target_fingerprint,
        plan_self.config_seqno,
        ConfirmFlags {
            force: true,
            ..ConfirmFlags::default()
        },
        tx,
    );
    let exec_res = drive_exec(&exe, &reactor, &channel, &mut doorbell_buf, &rx);
    assert!(
        matches!(exec_res, Ok(ExecuteOutcome::Accepted { .. })),
        "self-replace via on_execute must succeed, got {exec_res:?}"
    );

    let finish_deadline = Instant::now() + Duration::from_secs(30);
    loop {
        assert!(Instant::now() < finish_deadline, "rebuild timed out");
        while exe.try_tick() {}
        if !state.jobs.rebuild.running() {
            break;
        }
        if reactor.submit_and_drain().unwrap() {
            reactor
                .arm_doorbell(
                    channel.eventfd_raw(),
                    &mut *doorbell_buf as *mut u64 as *mut u8,
                )
                .unwrap();
        }
    }
    while exe.try_tick() {}
    let (final_doc, _) = state.config.current();
    assert_eq!(
        final_doc.member(d0_pu).map(|m| m.state),
        Some(MemberState::Ok),
        "on_execute fast path must classify held fd as SelfMember and preserve d0_pu"
    );
    reactor.cancel_and_drain();
}

#[test]
fn admin_ops_reattach_drift_drain_inflight_zero_replicas_resumed_errors_and_sweep_abort() {
    use crate::coordinator::boot::StartOptions;
    use crate::coordinator::jobs::TestRebuildGate;
    use crate::coordinator::mailbox::{CoordMsg, DoorbellChannel};
    use crate::coordinator::replace::ReplaceParams;
    use crate::coordinator::tests::{
        build_inprocess_coord_state_full, create_gpt_fixture_sized, pump_inprocess_until,
    };
    use crate::disk::member_format::generate_guid;
    use crate::io::uring_dev::UringReactor;
    use crate::test_support::make_sparse;
    use ferraid_core::blockdev::MaybeFilled;
    use ferraid_core::config_store::ReplicaId;
    use ferraid_core::meta::{MetaPartUuid, PayloadPartUuid};
    use ferraid_proto::rpc::PlanAction;
    use ferraid_proto::status::JobTerminalState;

    let fx = create_gpt_fixture_sized("admin_edge", "admedge", 4 << 20, 64 << 10);
    let mut opts = StartOptions::for_pool("admedge");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();

    let reactor = UringReactor::new(64).unwrap();
    let exe = Rc::new(smol::LocalExecutor::new());
    let channel = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
    let mut doorbell_buf = Box::new(0u64);
    let (state, _) =
        build_inprocess_coord_state_full(&opts, &reactor, &exe, &channel, &mut doorbell_buf);

    // 1. `drain_failed_disk_inflight` waits cleanly across a 5 ms timer tick while
    //    an IO is in flight on `data-0`, then exits once the IO completes.
    {
        let state_io = Rc::clone(&state);
        let io_task = exe.spawn(async move {
            let mut buf = MaybeFilled::new_unfilled(4096);
            let _ = state_io.core.read(0, 0, &mut buf).await;
        });
        while exe.try_tick() {}
        let inflight_now = state
            .core
            .disk_metrics()
            .into_iter()
            .find(|&(d, _)| d == DiskRef::Data(0))
            .map_or(0, |(_, m)| m.inflight);
        assert!(
            inflight_now > 0,
            "expected active read IO to mark data-0 inflight"
        );
        let state_drain = Rc::clone(&state);
        let drain_task = exe.spawn(async move {
            state_drain
                .drain_failed_disk_inflight(DiskRef::Data(0))
                .await;
        });
        // Tick so `drain_failed_disk_inflight` sees `inflight > 0` and arms the 5 ms timer.
        while exe.try_tick() {}
        assert!(!drain_task.is_finished());
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "drain_failed_disk_inflight finishes after IO completes",
            || (io_task.is_finished() && drain_task.is_finished()).then_some(()),
        );
    }

    // 2. `drive_sweep_job` handles `StepJobOutcome::Failed` (disk fails mid-scrub)
    //    and `StepJobOutcome::Interrupted` (shutdown flag set mid-scrub).
    {
        let gate_fail = TestRebuildGate::new_with_steps(1);
        state
            .jobs
            .scrub
            .set_test_step_gate(Some((gate_fail.clone(), channel.doorbell())));
        let (tx, rx) = mpsc::channel();
        state.on_scrub(false, tx);
        let _handle = rx.recv().unwrap().expect("scrub starts");
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "scrub step 1 advances",
            || {
                state
                    .jobs
                    .scrub
                    .op_progress(state.boot.region_size)
                    .filter(|p| p.snapshot.progress().cursor > 0)
            },
        );
        // Fail data-1 in core so the next scrub step returns Err(Geometry(...)) -> Failed!
        state.core.fail_disk(DiskRef::Data(1));
        state.jobs.scrub.set_test_step_gate(None);
        gate_fail.release();
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "scrub fails after mid-sweep degradation",
            || (!state.jobs.scrub.running()).then_some(()),
        );
        let last_scrub = state
            .peek
            .snapshot()
            .status
            .last_job(OpKind::Scrub)
            .expect("failed scrub recorded")
            .clone();
        assert!(
            matches!(last_scrub.terminal, JobTerminalState::Failed { .. }),
            "expected Failed scrub terminal, got {last_scrub:?}"
        );
    }

    // 3. `reattach` `NeedsSelfRelease` inode-drift guard (`admin_ops.rs:534-541`):
    //    fail `data-0` (so its path/inode stay recorded), replace the path with a
    //    DIFFERENT file held exclusively, then invoke `DiskReattach`.
    {
        let (tx_fail, rx_fail) = mpsc::channel();
        state.dispatch_action(
            PlanAction::DiskFail {
                disk: "data-0".into(),
            },
            false,
            tx_fail,
        );
        let fail_res = pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "disk fail data-0",
            || rx_fail.try_recv().ok(),
        );
        assert!(fail_res.is_ok(), "disk fail failed: {fail_res:?}");

        // Swap `fx.d0` with a fresh file (different inode) and hold an exclusive lock.
        let orig_backup = fx._dir.path().join("d0_orig_backup.img");
        std::fs::rename(&fx.d0, &orig_backup).unwrap();
        make_sparse(&fx.d0, 4 << 20);
        let _foreign_lock = open_exclusive_backing::<ReadWrite>(&fx.d0).unwrap();

        let (tx_re, rx_re) = mpsc::channel();
        state.dispatch_action(
            PlanAction::DiskReattach {
                disk: "data-0".into(),
            },
            false,
            tx_re,
        );
        let re_res = pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "reattach detects inode drift",
            || rx_re.try_recv().ok(),
        );
        assert!(
            matches!(
                re_res,
                Err(CoordRpcError::Error { ref message, .. })
                    if message.contains("device/inode drift")
            ),
            "expected device/inode drift refusal, got {re_res:?}"
        );
        drop(_foreign_lock);
        std::fs::remove_file(&fx.d0).unwrap();
        std::fs::rename(&orig_backup, &fx.d0).unwrap();
    }

    // 4. `start_resumed_rebuild` error paths: (a) missing spare path aborts cleanly;
    //    (b) unresolvable member (`ReplaceJob::new` Err) aborts cleanly.
    {
        let bogus_pu = PayloadPartUuid::try_from(generate_guid().unwrap()).unwrap();
        let missing_plan = ReplaceParams {
            disk: "data-0".into(),
            resolved: (DiskRef::Data(0), generate_guid().unwrap(), MemberRole::Data),
            spare_path_buf: fx._dir.path().join("does_not_exist.img"),
            self_replace: false,
            start_bytes: 0,
            recompute_regions: Vec::new(),
            expected_payload_uuid: Some(bogus_pu),
            expected_meta_uuid: None,
            target_intent_part_uuid: None,
            resuming: true,
        };
        state.start_resumed_rebuild(missing_plan);
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "start_resumed_rebuild missing spare aborts",
            || (!state.jobs.rebuild.running()).then_some(()),
        );

        let real_spare = fx._dir.path().join("resume_bad_member_spare.img");
        make_sparse(&real_spare, 4 << 20);
        let bad_member_plan = ReplaceParams {
            disk: "data-99".into(),
            resolved: (
                DiskRef::Data(99),
                generate_guid().unwrap(),
                MemberRole::Data,
            ),
            spare_path_buf: real_spare,
            self_replace: false,
            start_bytes: 0,
            recompute_regions: Vec::new(),
            expected_payload_uuid: Some(bogus_pu),
            expected_meta_uuid: None,
            target_intent_part_uuid: None,
            resuming: true,
        };
        state.start_resumed_rebuild(bad_member_plan);
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "start_resumed_rebuild bad member aborts",
            || (!state.jobs.rebuild.running()).then_some(()),
        );
    }

    // 5. `drive_sweep_job` `StepJobOutcome::Interrupted` (shutdown mid-verify).
    {
        let gate_int = TestRebuildGate::new_with_steps(1);
        let fx_v = create_gpt_fixture_sized("verify_int", "vint", 4 << 20, 64 << 10);
        let mut opts_v = StartOptions::for_pool("vint");
        opts_v.host_config_dir = Some(fx_v.pools_dir.clone());
        opts_v.scan = fx_v.scan();
        let reactor_v = UringReactor::new(64).unwrap();
        let exe_v = Rc::new(smol::LocalExecutor::new());
        let channel_v = Arc::new(DoorbellChannel::<CoordMsg>::new().unwrap());
        let mut doorbell_buf_v = Box::new(0u64);
        let (state_v, _) = build_inprocess_coord_state_full(
            &opts_v,
            &reactor_v,
            &exe_v,
            &channel_v,
            &mut doorbell_buf_v,
        );
        state_v
            .jobs
            .verify
            .set_test_step_gate(Some((gate_int.clone(), channel_v.doorbell())));
        let (tx, rx) = mpsc::channel();
        state_v.on_scrub(true, tx);
        let _h = rx.recv().unwrap().expect("verify starts");
        pump_inprocess_until(
            &exe_v,
            &reactor_v,
            &channel_v,
            &mut doorbell_buf_v,
            "verify step 1 advances",
            || {
                state_v
                    .jobs
                    .verify
                    .op_progress(state_v.boot.region_size)
                    .filter(|p| p.snapshot.progress().cursor > 0)
            },
        );
        state_v.shutdown_flag.set(true);
        gate_int.release();
        state_v.jobs.wake_all_for_shutdown();
        pump_inprocess_until(
            &exe_v,
            &reactor_v,
            &channel_v,
            &mut doorbell_buf_v,
            "verify interrupted by shutdown",
            || (!state_v.jobs.verify.running()).then_some(()),
        );
        let last_v = state_v
            .peek
            .snapshot()
            .status
            .last_job(OpKind::Verify)
            .expect("interrupted verify recorded")
            .clone();
        assert_eq!(last_v.terminal, JobTerminalState::Interrupted);
        assert!(last_v.verify_report().unwrap().aborted);
        drop(state_v);
        reactor_v.cancel_and_drain();
    }

    // 6. `ensure_members_failed_persisted` with zero remaining config replicas
    //    logs warning and returns `Ok(())` (`admin_ops.rs:1247-1248`).
    {
        let (doc, _) = state.config.current();
        let p0_guid = doc
            .members_of(MemberRole::Parity)
            .next()
            .unwrap()
            .part_uuid
            .as_guid();
        let disk_ids: Vec<MetaPartUuid> = doc
            .members
            .iter()
            .filter_map(|m| m.meta_part_uuid)
            .collect();
        let state_c = Rc::clone(&state);
        let zero_task = exe.spawn(async move {
            {
                let mut guard = state_c.config.lock().await;
                guard.remove_replica_by_id(ReplicaId::Host(0));
                for mu in disk_ids {
                    guard.remove_replica_by_id(ReplicaId::Disk(mu));
                }
            }
            assert_eq!(state_c.config.total_replica_count(), 0);
            state_c
                .ensure_member_failed_persisted("parity-0", p0_guid)
                .await
        });
        pump_inprocess_until(
            &exe,
            &reactor,
            &channel,
            &mut doorbell_buf,
            "zero-replica ensure_member_failed_persisted",
            || zero_task.is_finished().then_some(()),
        );
        assert!(smol::block_on(zero_task).is_ok());
    }

    reactor.cancel_and_drain();
}
