use super::client::format_systemctl_start_error;
use super::ipc_handler::{PoolIpcHandler, check_vdev_holders_conflict, collect_vdev_mounts};
use super::signal::{SignalHandlerGuard, drain_signal_wake_fd, on_signal};
use super::watchdog::watchdog_probe_interval_from;
use super::*;
use crate::admin::pool_create::{self, CreateOptions, DataInitMode, FormatReport};
use crate::control::ipc::{self, HandlerAction, IpcHandler, SocketRole};
use crate::test_support::{
    make_disk, sample_array_status, sample_member_status, short_tempdir, tempdir,
    write_test_runtime_meta,
};
use ferraid_core::file_dev::FileDev;
use ferraid_core::meta::{ArrayMeta, ConfigPlacement, MemberState};
use ferraid_datapath::coordinator::{self, BootWaitEvent, PeekHandle, StartOptions};
use ferraid_datapath::disk::host_config::host_config_path_for_pool;
use ferraid_datapath::disk::mountinfo;
use ferraid_datapath::disk::pool_lock::PoolLockedError;
use ferraid_datapath::disk::pool_lock::{
    PoolLockGuard, RuntimeMeta, admin_sock_path, meta_json_path, mon_sock_path, pool_lock_path,
    ublk_json_path, write_runtime_meta,
};
use ferraid_datapath::disk::pool_lock::{
    UBLK_TABLE_SCHEMA_VERSION, UblkDeviceEntry, UblkRecoveryTable, write_ublk_table,
};
use ferraid_datapath::disk::probe::ScanConfig;
use ferraid_datapath::disk::select::PoolLocality;
use ferraid_proto::rpc::{ConfirmFlags, PlanAction};
use ferraid_proto::rpc::{PROTOCOL_VERSION, RpcErrorCode, RpcRequest, RpcResponse, StopPhaseKind};
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::path::Path;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// Serializes any test that installs process-global `SIGINT`/`SIGTERM` handlers.
static SIGNAL_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Format a fresh 1-data + 1-parity `ConfigPlacement::OnDisk` pool in `dir`
/// backed by `host_dir`.
fn format_two_disk_pool(
    dir: &Path,
    host_dir: &Path,
    name: &str,
    disk_len: u64,
) -> (PathBuf, PathBuf, FormatReport) {
    std::fs::create_dir_all(host_dir).unwrap();
    let d0 = dir.join("d0.img");
    let p0 = dir.join("p0.img");
    for p in [&d0, &p0] {
        make_disk(p, disk_len);
    }
    let rep = pool_create::format_pool_with_options(
        name,
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        64 << 10,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(host_dir.to_path_buf()),
            ..Default::default()
        },
    )
    .unwrap();
    (d0, p0, rep)
}

fn known(name: &str, guid_byte: u8, live: bool) -> KnownPool {
    let g = Guid([guid_byte; 16]);
    KnownPool {
        pool_guid: g,
        pool_name: name.into(),
        liveness: if live {
            PoolLiveness::Live
        } else {
            PoolLiveness::Stopped
        },
        runtime_meta: None,
        admin_sock: PathBuf::from(format!("/run/ferraid/pools/{}/admin.sock", g.to_hex())),
        mon_sock: PathBuf::from(format!("/run/ferraid/pools/{}/mon.sock", g.to_hex())),
        meta: None,
        config_seqno: 1,
        config_epoch: 0,
        locality: PoolLocality::Local,
        member_paths: BTreeMap::new(),
        config_replica_count: 0,
        config_redundancy_warning: None,
        rebuild_pending: false,
    }
}

#[test]
fn target_resolution_exact_prefix_ambiguous_and_auto_single() {
    let g1 = Guid([0xab; 16]);
    let mut g2_bytes = [0xab; 16];
    g2_bytes[15] = 0xcd;
    let g2 = Guid(g2_bytes);

    let p1 = KnownPool {
        pool_guid: g1,
        pool_name: "tank".into(),
        ..known("tank", 0xab, true)
    };
    let p2 = KnownPool {
        pool_guid: g2,
        pool_name: "backup".into(),
        ..known("backup", 0xcd, false)
    };

    // Single-pool auto-selection allowed only when allow_auto_single == true.
    let single = vec![p1.clone()];
    assert_eq!(
        match_pool_in_list(&single, None, true).unwrap().pool_name,
        "tank"
    );
    let req_err = match_pool_in_list(&single, None, false).unwrap_err();
    assert!(
        format!("{req_err:#}").contains("required"),
        "expected required-arg error, got: {req_err:#}"
    );

    // Exact name & unique prefix match.
    let pair = vec![p1.clone(), p2.clone()];
    assert_eq!(
        match_pool_in_list(&pair, Some("backup"), false)
            .unwrap()
            .pool_guid,
        g2
    );
    // Shared prefix "abababab" is ambiguous and lists both candidates.
    let err = match_pool_in_list(&pair, Some("abababab"), false).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("ambiguous"), "got: {msg}");
    assert!(msg.contains("tank") && msg.contains("backup"), "got: {msg}");

    // Full unique GUID resolves cleanly.
    assert_eq!(
        match_pool_in_list(&pair, Some(&g2.to_hex()), false)
            .unwrap()
            .pool_name,
        "backup"
    );

    // Auto-select refused when >1 pool exists.
    let multi_err = match_pool_in_list(&pair, None, true).unwrap_err();
    let multi_msg = format!("{multi_err:#}");
    assert!(
        multi_msg.contains("multiple pools")
            && multi_msg.contains("tank")
            && multi_msg.contains("backup"),
        "expected multiple-pools error listing both names, got: {multi_msg}"
    );

    // Duplicate exact pool names refuse and list both short_hex() GUIDs.
    let p2_dup = KnownPool {
        pool_name: "tank".into(),
        ..p2
    };
    let dup_pair = vec![p1, p2_dup];
    let dup_err = match_pool_in_list(&dup_pair, Some("tank"), false).unwrap_err();
    let dup_msg = format!("{dup_err:#}");
    let g1_short = g1.short_hex().to_string();
    let g2_short = g2.short_hex().to_string();
    assert!(
        dup_msg.contains("multiple pools named 'tank'")
            && dup_msg.contains(&g1_short)
            && dup_msg.contains(&g2_short),
        "duplicate pool-name refusal must list both short_hex() GUIDs, got: {dup_msg}"
    );
}

#[test]
fn udev_link_reads_ublk_and_meta_without_disk_io() {
    let dir = tempdir();
    let guid = Guid([0x42; 16]);
    write_test_runtime_meta(dir.path(), guid, "tank", 9999);
    let table = UblkRecoveryTable {
        schema_version: UBLK_TABLE_SCHEMA_VERSION,
        pool_guid: guid.to_hex(),
        config_hash: "aa".repeat(16),
        recovery_reissue: true,
        devices: vec![
            UblkDeviceEntry {
                label: "data-0".into(),
                dev_id: 3,
                size_bytes: 1 << 30,
            },
            UblkDeviceEntry {
                label: "data-1".into(),
                dev_id: 7,
                size_bytes: 1 << 30,
            },
        ],
    };
    write_ublk_table(&ublk_json_path(dir.path(), guid), &table).unwrap();

    assert_eq!(
        udev_link_lookup("ublkb3", dir.path()).unwrap(),
        Some(("tank".into(), "data-0".into()))
    );
    assert_eq!(
        udev_link_lookup("/dev/ublkb7", dir.path()).unwrap(),
        Some(("tank".into(), "data-1".into()))
    );
    assert_eq!(udev_link_lookup("ublkb99", dir.path()).unwrap(), None);
    assert_eq!(udev_link_lookup("sda1", dir.path()).unwrap(), None);
    assert_eq!(udev_link_lookup("ublkbabc", dir.path()).unwrap(), None);
    assert_eq!(udev_link_lookup("ublkb-1", dir.path()).unwrap(), None);

    // Unsafe pool name in meta.json is rejected and skipped.
    let bad_guid = Guid([0x73; 16]);
    write_test_runtime_meta(dir.path(), bad_guid, "../bad", std::process::id());
    write_ublk_table(
        &ublk_json_path(dir.path(), bad_guid),
        &UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: bad_guid.to_hex(),
            config_hash: "bb".repeat(16),
            recovery_reissue: true,
            devices: vec![UblkDeviceEntry {
                dev_id: 11,
                label: "data-0".into(),
                size_bytes: 4096,
            }],
        },
    )
    .unwrap();
    assert_eq!(udev_link_lookup("ublkb11", dir.path()).unwrap(), None);
}

#[test]
fn classify_exit_codes_for_locks_foreign_and_conflicts() {
    use ferraid_datapath::disk::assemble::AssembleError;
    use ferraid_datapath::disk::device::BackingOpenError;

    let locked_err: anyhow::Error = PoolLockedError {
        path: PathBuf::from("/tmp/pool.lock"),
        holder_pid: Some(42),
    }
    .into();
    assert_eq!(classify_error_exit(&locked_err), ExitClass::Conflict.code());

    let foreign_err: anyhow::Error = CliExitError::conflict(
        "foreign pool",
        Some(ConflictReason::ForeignPoolNotImported {
            pool_guid: Guid([0x11; 16]),
        }),
    )
    .into();
    assert_eq!(
        classify_error_exit(&foreign_err),
        ExitClass::Conflict.code()
    );

    let plain_err = anyhow::anyhow!("pool 'missing' not found");
    assert_eq!(classify_error_exit(&plain_err), ExitClass::Error.code());

    let flock_err: anyhow::Error = BackingOpenError::FlockContention {
        path: PathBuf::from("/dev/loop0"),
    }
    .into();
    assert_eq!(classify_error_exit(&flock_err), ExitClass::Conflict.code());

    let kernel_held_err: anyhow::Error =
        AssembleError::LockContention(BackingOpenError::KernelExclusiveBusy {
            path: PathBuf::from("/dev/sda"),
        })
        .into();
    assert_eq!(
        classify_error_exit(&kernel_held_err),
        ExitClass::Conflict.code()
    );

    let assemble_foreign_err: anyhow::Error = AssembleError::ForeignPool {
        pool_name: "nomad".into(),
        pool_guid: Guid([0x11; 16]),
        detail: "pool 'nomad' is foreign".into(),
    }
    .into();
    assert_eq!(
        classify_error_exit(&assemble_foreign_err),
        ExitClass::Conflict.code()
    );
}

#[test]
fn pool_service_refuses_foreign_pool_and_held_lock_with_exit_3() {
    let dir = tempdir();
    let run_dir = dir.path().join("run");
    let orig_host = dir.path().join("orig_host");
    let local_host = dir.path().join("local_host");
    std::fs::create_dir_all(&run_dir).unwrap();
    std::fs::create_dir_all(&local_host).unwrap();

    let (_d0, _p0, rep) = format_two_disk_pool(dir.path(), &orig_host, "guardpool", 20 << 20);
    let pool_scan = ScanConfig::only_dir(dir.path());

    // 1. Foreign pool (not registered in `local_host`) refused with exit 3.
    let mut foreign_cfg = PoolServiceConfig::for_pool("guardpool");
    foreign_cfg.run_dir = Some(run_dir.clone());
    foreign_cfg.host_config_dir = Some(local_host);
    foreign_cfg.scan = pool_scan.clone();
    let err = PoolService::run(foreign_cfg).unwrap_err();
    assert_eq!(
        classify_error_exit(&err),
        ExitClass::Conflict.code(),
        "err: {err:#}"
    );

    // 2. Local pool whose `pool.lock` is held refused with exit 3 BEFORE opening disks.
    let lock_path = pool_lock_path(&run_dir, rep.array_guid);
    let _held = PoolLockGuard::acquire(&lock_path).unwrap();
    let mut locked_cfg = PoolServiceConfig::for_pool("guardpool");
    locked_cfg.run_dir = Some(run_dir.clone());
    locked_cfg.host_config_dir = Some(orig_host.clone());
    locked_cfg.scan = pool_scan.clone();
    let err2 = PoolService::run(locked_cfg).unwrap_err();
    assert_eq!(
        classify_error_exit(&err2),
        ExitClass::Conflict.code(),
        "err: {err2:#}"
    );
    drop(_held);

    // 3. Scan-mode foreign pool refusal discovered via scan dir.
    let scan_dir = dir.path().join("scan_foreign");
    std::fs::create_dir_all(&scan_dir).unwrap();
    let (_fd0, _fp0, frep) =
        format_two_disk_pool(&scan_dir, &dir.path().join("f_orig"), "scanfor", 20 << 20);
    let mut scan_foreign_cfg = PoolServiceConfig::for_pool("scanfor");
    scan_foreign_cfg.run_dir = Some(run_dir.clone());
    scan_foreign_cfg.host_config_dir = Some(orig_host.clone());
    scan_foreign_cfg.scan = ScanConfig::only_dir(&scan_dir);
    let scan_err = PoolService::run(scan_foreign_cfg).unwrap_err();
    let scan_cls = classify_error(&scan_err);
    assert_eq!(
        scan_cls.exit_class,
        ExitClass::Conflict,
        "err: {scan_err:#}"
    );
    assert_eq!(
        scan_cls.error.conflict,
        Some(ConflictReason::ForeignPoolNotImported {
            pool_guid: frep.array_guid,
        })
    );

    // 4. Unknown pool selector under union scan refused before opening/locking pool.
    let mut mismatch_cfg = PoolServiceConfig::for_pool("wrongpool");
    mismatch_cfg.run_dir = Some(run_dir);
    mismatch_cfg.host_config_dir = Some(orig_host);
    mismatch_cfg.scan = pool_scan;
    let mismatch_err = PoolService::run(mismatch_cfg).unwrap_err();
    assert!(
        format!("{mismatch_err:#}").contains("not found"),
        "expected not found error for unknown selector, got: {mismatch_err:#}"
    );
}

#[test]
fn pool_ipc_handler_roles_actions_stopping_gate_and_dead_coord() {
    use ferraid_core::array::OpKind;
    use ferraid_proto::rpc::JobAction;
    use std::sync::atomic::Ordering;

    let dir = tempdir();
    let host_dir = dir.path().join("var");
    let (_d0, _p0, created) = format_two_disk_pool(dir.path(), &host_dir, "renpool", 16 << 20);

    let mut opts = StartOptions::for_pool("renpool");
    opts.host_config_dir = Some(host_dir);
    opts.scan = ScanConfig::only_dir(dir.path());
    let boot = coordinator::spawn_with_options(opts).unwrap();
    boot.waiter.wait().unwrap();
    assert_eq!(created.array_guid, boot.meta.array_guid.as_guid());

    let stop_req = Arc::new(AtomicBool::new(false));
    let stopping = Arc::new(AtomicBool::new(false));
    let handler = PoolIpcHandler {
        coord: boot.handle.clone(),
        peek: boot.peek.clone(),
        stop_requested: Arc::clone(&stop_req),
        stopping: Arc::clone(&stopping),
    };

    // 0. Ping/Status/Events route cleanly through PeekHandle; Observer blocks mutations.
    assert!(matches!(
        handler.handle(SocketRole::Observer, RpcRequest::Ping),
        HandlerAction::Reply(RpcResponse::Pong)
    ));
    match handler.handle(SocketRole::Observer, RpcRequest::Status) {
        HandlerAction::Reply(RpcResponse::Status(info)) => {
            assert_eq!(info.boot_id, boot.boot_id);
            assert_eq!(info.status.array_name, "renpool");
        }
        _ => panic!("expected Status reply"),
    }
    assert!(matches!(
        handler.handle(
            SocketRole::Observer,
            RpcRequest::Stop {
                force: false,
                timeout_ms: 5_000,
            }
        ),
        HandlerAction::Reply(RpcResponse::Error {
            code: RpcErrorCode::PermissionDenied,
            ..
        })
    ));
    match handler.handle(
        SocketRole::Observer,
        RpcRequest::Events {
            since_seq: None,
            limit: Some(5),
            wait_ms: Some(0),
        },
    ) {
        HandlerAction::Reply(RpcResponse::Events { boot_id, .. }) => {
            assert_eq!(boot_id, boot.boot_id);
        }
        _ => panic!("expected immediate Events reply"),
    }
    match handler.handle(
        SocketRole::Admin,
        RpcRequest::Events {
            since_seq: Some(0),
            limit: None,
            wait_ms: Some(1_000),
        },
    ) {
        HandlerAction::WaitEvents {
            since_seq,
            limit,
            wait,
            ..
        } => {
            assert_eq!(since_seq, Some(0));
            assert_eq!(limit, None);
            assert_eq!(wait, Duration::from_secs(1));
        }
        _ => panic!("expected WaitEvents for wait_ms > 0 with since_seq"),
    }

    // 1. Online wire schema strictly rejects offline-only actions.
    let offline_json = r#"{"protocol_version":1,"id":1,"op":"preview_plan","action":{"kind":"pool_rename","pool":"renpool","new_name":"beta"}}"#;
    assert!(serde_json::from_str::<ferraid_proto::rpc::WireRequest>(offline_json).is_err());

    // 2. Scrub/Verify + JobControl + online PreviewPlan -> Execute DiskFail.
    assert!(matches!(
        handler.handle(SocketRole::Admin, RpcRequest::Scrub { verify_only: true }),
        HandlerAction::Reply(RpcResponse::Accepted { job: Some(job) })
            if job.kind == OpKind::Verify && job.boot_id == boot.boot_id && job.job_id >= 1
    ));
    let jc_reply = handler.handle(
        SocketRole::Admin,
        RpcRequest::JobControl {
            op: OpKind::Verify,
            action: JobAction::Cancel,
        },
    );
    match jc_reply {
        HandlerAction::Reply(RpcResponse::Ok)
        | HandlerAction::Reply(RpcResponse::Error {
            code: RpcErrorCode::NotFound | RpcErrorCode::InvalidState,
            ..
        }) => {}
        HandlerAction::Reply(other) => {
            panic!("expected Ok or NotFound/InvalidState cancelling Verify, got {other:?}")
        }
        _ => panic!("expected Reply action cancelling Verify"),
    }
    let fail_action = PlanAction::DiskFail {
        disk: "data-0".into(),
    };
    let plan = match handler.handle(
        SocketRole::Admin,
        RpcRequest::PreviewPlan {
            action: fail_action.clone(),
        },
    ) {
        HandlerAction::Reply(RpcResponse::Plan(p)) => p,
        _ => panic!("expected Plan reply for DiskFail"),
    };
    assert!(matches!(
        handler.handle(
            SocketRole::Admin,
            RpcRequest::Execute {
                action: fail_action,
                expected_fingerprint: plan.target_fingerprint,
                expected_seqno: plan.config_seqno,
                confirm: ConfirmFlags::default(),
            },
        ),
        HandlerAction::Reply(RpcResponse::Ok)
    ));
    assert_eq!(
        boot.handle.status().unwrap().state,
        ferraid_proto::status::ArrayState::Degraded
    );

    // 3. Stop latches stopping & stop_requested; mutations fail with InvalidState
    //    while read-only Ping continues working.
    assert!(matches!(
        handler.handle(
            SocketRole::Admin,
            RpcRequest::Stop {
                force: false,
                timeout_ms: 5_000,
            }
        ),
        HandlerAction::Reply(RpcResponse::Accepted { job: None })
    ));
    assert!(stopping.load(Ordering::Acquire));
    assert!(stop_req.load(Ordering::Acquire));
    for req in [
        RpcRequest::Scrub { verify_only: false },
        RpcRequest::JobControl {
            op: OpKind::Scrub,
            action: JobAction::Pause,
        },
        RpcRequest::PreviewPlan {
            action: PlanAction::DiskFail {
                disk: "data-0".into(),
            },
        },
        RpcRequest::Execute {
            action: PlanAction::DiskFail {
                disk: "data-0".into(),
            },
            expected_fingerprint: "0".into(),
            expected_seqno: 1,
            confirm: ConfirmFlags::default(),
        },
    ] {
        assert!(matches!(
            handler.handle(SocketRole::Admin, req),
            HandlerAction::Reply(RpcResponse::Error {
                code: RpcErrorCode::InvalidState,
                ..
            })
        ));
    }
    assert!(matches!(
        handler.handle(SocketRole::Admin, RpcRequest::Ping),
        HandlerAction::Reply(RpcResponse::Pong)
    ));

    // 4. Clear stopping and shut down coordinator -> coordinator-gone error paths.
    stopping.store(false, Ordering::Release);
    boot.handle.settle().unwrap();
    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();
    for req in [
        RpcRequest::Scrub { verify_only: true },
        RpcRequest::JobControl {
            op: OpKind::Scrub,
            action: JobAction::Cancel,
        },
        RpcRequest::PreviewPlan {
            action: PlanAction::DiskFail {
                disk: "data-0".into(),
            },
        },
        RpcRequest::Execute {
            action: PlanAction::DiskFail {
                disk: "data-0".into(),
            },
            expected_fingerprint: "0".into(),
            expected_seqno: 1,
            confirm: ConfirmFlags::default(),
        },
    ] {
        assert!(
            matches!(
                handler.handle(SocketRole::Admin, req),
                HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
                    ..
                })
            ),
            "dead coordinator request must return RpcErrorCode::Internal"
        );
    }
}

#[test]
fn watchdog_probe_interval_requires_systemd_watchdog_env() {
    let sock = Some(OsStr::new("/run/systemd/notify"));
    // Missing NOTIFY_SOCKET -> disabled.
    assert_eq!(
        watchdog_probe_interval_from(None, Some("30000000"), None, 100),
        None
    );
    assert_eq!(
        watchdog_probe_interval_from(Some(OsStr::new("")), Some("30000000"), None, 100),
        None
    );
    // Missing / zero / invalid WATCHDOG_USEC -> disabled.
    assert_eq!(watchdog_probe_interval_from(sock, None, None, 100), None);
    assert_eq!(
        watchdog_probe_interval_from(sock, Some("0"), None, 100),
        None
    );
    assert_eq!(
        watchdog_probe_interval_from(sock, Some("notanumber"), None, 100),
        None
    );
    // Mismatched or invalid WATCHDOG_PID -> disabled.
    assert_eq!(
        watchdog_probe_interval_from(sock, Some("30000000"), Some("999"), 100),
        None
    );
    assert_eq!(
        watchdog_probe_interval_from(sock, Some("30000000"), Some("abc"), 100),
        None
    );
    // Valid env -> WATCHDOG_USEC / 3 clamped to 100ms..=10s.
    assert_eq!(
        watchdog_probe_interval_from(sock, Some("30000000"), None, 100),
        Some(Duration::from_secs(10))
    );
    assert_eq!(
        watchdog_probe_interval_from(sock, Some("9000000"), Some("100"), 100),
        Some(Duration::from_secs(3))
    );
    assert_eq!(
        watchdog_probe_interval_from(sock, Some("120000000"), Some("100"), 100),
        Some(Duration::from_secs(10))
    );
    assert_eq!(
        watchdog_probe_interval_from(sock, Some("900000"), Some("100"), 100),
        Some(Duration::from_millis(300))
    );
    // Lower clamp: usec < 300_000 -> 100ms; whitespace-padded values & empty WATCHDOG_PID.
    assert_eq!(
        watchdog_probe_interval_from(sock, Some("1"), None, 42),
        Some(Duration::from_millis(100))
    );
    assert_eq!(
        watchdog_probe_interval_from(sock, Some("  900000  "), Some("   "), 42),
        Some(Duration::from_millis(300))
    );
    assert_eq!(
        watchdog_probe_interval_from(sock, Some("900000"), Some("  42 "), 42),
        Some(Duration::from_millis(300))
    );
}

fn seed_external_host_pool(host_dir: &Path, name: &str, guid: Guid) {
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberState,
        PoolGuid, PoolName,
    };
    use ferraid_datapath::disk::host_config::create_or_ensure_config_img;

    let meta = ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::Host,
        array_guid: PoolGuid::try_from(guid).unwrap(),
        array_name: PoolName::new(name).unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                ferraid_core::meta::PayloadPartUuid::try_from(Guid(
                    [guid.0[0].wrapping_add(1); 16],
                ))
                .unwrap(),
                ferraid_core::parity::DataSlot::new(0).unwrap(),
                MemberState::Ok,
                1 << 20,
                None,
            ),
            MemberMeta::new_parity(
                ferraid_core::meta::PayloadPartUuid::try_from(Guid(
                    [guid.0[0].wrapping_add(2); 16],
                ))
                .unwrap(),
                ferraid_core::parity::ParityKind::P,
                MemberState::Ok,
                1 << 20,
                0,
                None,
                None,
            ),
        ],
    };
    let host_path = host_config_path_for_pool(Some(host_dir), guid);
    create_or_ensure_config_img(&host_path).unwrap();
    let dev = FileDev::open_locked(&host_path).unwrap();
    smol::block_on(ConfigMirror::<FileDev>::format(
        vec![(dev, ReplicaId::Host(0))],
        meta,
    ))
    .unwrap();
}

#[test]
fn cmd_up_with_outcome_refuses_foreign_live_unknown_and_overrides_before_systemctl() {
    let run_dir_guard = short_tempdir();
    let run_dir = run_dir_guard.path().to_path_buf();
    let dir = tempdir();
    let scan_dir = dir.path().join("scan");
    let orig_host = dir.path().join("orig_host");
    let local_host = dir.path().join("local_host");
    std::fs::create_dir_all(&scan_dir).unwrap();
    std::fs::create_dir_all(&local_host).unwrap();

    // 1. Foreign pool refused before systemctl with ForeignPoolNotImported.
    let (_d0, _p0, created) = format_two_disk_pool(&scan_dir, &orig_host, "foreignup", 20 << 20);
    let mut foreign_cfg = PoolServiceConfig::for_pool("foreignup");
    foreign_cfg.run_dir = Some(run_dir.clone());
    foreign_cfg.host_config_dir = Some(local_host.clone());
    foreign_cfg.scan = ScanConfig::only_dir(&scan_dir);
    let err = cmd_up_with_outcome(foreign_cfg, |_, _| panic!("systemctl must not be invoked"))
        .unwrap_err();
    let cli_err = err
        .downcast_ref::<CliExitError>()
        .expect("expected CliExitError");
    assert_eq!(cli_err.code, ExitClass::Conflict);
    assert_eq!(
        cli_err.conflict,
        Some(ConflictReason::ForeignPoolNotImported {
            pool_guid: created.array_guid,
        })
    );

    // 2. Already-live local pool refused before systemctl with PoolLocked.
    let live_guid = Guid([0x61; 16]);
    seed_external_host_pool(&local_host, "liveup", live_guid);
    let admin_sock = admin_sock_path(&run_dir, live_guid);
    let mon_sock = mon_sock_path(&run_dir, live_guid);
    assert!(
        admin_sock.as_os_str().len() < 107,
        "socket path too long: {}",
        admin_sock.display()
    );
    let pid = std::process::id();
    write_test_runtime_meta(&run_dir, live_guid, "liveup", pid);
    let server = ipc::serve_fn(&mon_sock, |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        _ => RpcResponse::Ok,
    })
    .unwrap();
    let mut live_cfg = PoolServiceConfig::for_pool("liveup");
    live_cfg.run_dir = Some(run_dir.clone());
    live_cfg.host_config_dir = Some(local_host.clone());
    live_cfg.scan = ScanConfig::only_dir(&scan_dir);
    let err =
        cmd_up_with_outcome(live_cfg, |_, _| panic!("systemctl must not be invoked")).unwrap_err();
    let cli_err = err
        .downcast_ref::<CliExitError>()
        .expect("expected CliExitError");
    assert_eq!(cli_err.code, ExitClass::Conflict);
    assert_eq!(
        cli_err.conflict,
        Some(ConflictReason::PoolLocked {
            holder_pid: Some(pid),
        })
    );
    server.shutdown().unwrap();

    // 3. Unknown pool -> NotFound.
    let up_guid = Guid([0x72; 16]);
    seed_external_host_pool(&local_host, "uppool", up_guid);
    let mut missing = PoolServiceConfig::for_pool("nope");
    missing.run_dir = Some(run_dir.clone());
    missing.host_config_dir = Some(local_host.clone());
    missing.scan = ScanConfig::only_dir(&scan_dir);
    let missing_err =
        cmd_up_with_outcome(missing, |_, _| panic!("systemctl must not be invoked")).unwrap_err();
    assert!(
        format!("{missing_err:#}").contains("not found"),
        "expected NotFound error for missing pool, got: {missing_err:#}"
    );

    // 4. Explicit CLI --scan-dir refused before systemctl with deduplicated FERRAID_SCAN_DIRS guidance.
    {
        let extra_env_dir = dir.path().join("env_scan");
        std::fs::create_dir_all(&extra_env_dir).unwrap();
        let mut cfg = PoolServiceConfig::for_pool("uppool");
        cfg.run_dir = Some(run_dir.clone());
        cfg.host_config_dir = Some(local_host.clone());
        cfg.scan = ScanConfig::with_extra_dirs_only([extra_env_dir.clone(), scan_dir.clone()]);
        cfg.cli_scan_dirs = vec![scan_dir.clone(), scan_dir.clone()];
        let err =
            cmd_up_with_outcome(cfg, |_, _| panic!("systemctl must not be invoked")).unwrap_err();
        let msg = format!("{err:#}");
        let expected_env = format!(
            "FERRAID_SCAN_DIRS={}:{}",
            extra_env_dir.display(),
            scan_dir.display()
        );
        assert!(
            msg.contains(&expected_env)
                && msg.contains("/etc/default/ferraid")
                && msg.contains("--foreground"),
            "CLI --scan-dir refusal must mention merged `{expected_env}`, /etc/default/ferraid, and --foreground, got: {msg}"
        );
    }

    // 5. Every non-systemd runtime override flag refused before systemctl.
    type ConfigMutator = Box<dyn FnOnce(&mut PoolServiceConfig)>;
    let cases: Vec<ConfigMutator> = vec![
        Box::new(|c| c.allow_missing_disks = true),
        Box::new(|c| c.read_only = true),
        Box::new(|c| c.intent_log_dir = Some(PathBuf::from("/tmp/i"))),
        Box::new(|c| c.by_ferraid_dir = Some(PathBuf::from("/tmp/b"))),
    ];
    for mutate in cases {
        let mut cfg = PoolServiceConfig::for_pool("uppool");
        cfg.run_dir = Some(run_dir.clone());
        cfg.host_config_dir = Some(local_host.clone());
        cfg.scan = ScanConfig::only_dir(&scan_dir);
        mutate(&mut cfg);
        let mut started = false;
        let err = cmd_up_with_outcome(cfg, |_, _| started = true).unwrap_err();
        assert!(
            format!("{err:#}").contains("--foreground"),
            "override refusal must mention --foreground, got: {err:#}"
        );
        assert!(!started, "on_starting must not run on refused override");
    }
}

#[test]
fn build_status_info_populates_telemetry_guest_hists_and_recent_events() {
    use ferraid_core::meta::MemberRole;
    use ferraid_datapath::coordinator::{AttachedVdevBinding, CoreSnapshot};
    use ferraid_datapath::io::metered_dev::{AtomicDiskTelemetry, AtomicIoClassHist};
    use ferraid_proto::status::{EventKind, Severity};
    use ferraid_proto::telemetry::IoClass;

    let started_at = Instant::now() - Duration::from_millis(250);
    let d_telem = Arc::new(AtomicDiskTelemetry::new(started_at));
    d_telem.record_read_us(IoClass::Data, 150);
    d_telem.record_write_us(IoClass::Data, 300);

    let p_telem = Arc::new(AtomicDiskTelemetry::new(started_at));
    p_telem.record_write_us(IoClass::Parity, 400);
    p_telem.record_write_us(IoClass::Intent, 90);
    p_telem.record_error(Instant::now());

    let guest_telem = Arc::new(AtomicIoClassHist::new());
    guest_telem.read.record_us(110);
    guest_telem.write.record_us(220);
    guest_telem.flush.record_us(50);

    let mut status = sample_array_status("peekpool", Guid([0x77; 16]));
    status.config_seqno = 4;
    status.parity_cover = 1 << 20;
    status.members = vec![
        sample_member_status(0x01, MemberRole::Data, 0, "/dev/null", 1 << 20),
        sample_member_status(0x02, MemberRole::Parity, 0, "/dev/null", 1 << 20),
    ];

    let snap = CoreSnapshot {
        snapshot_version: 3,
        boot_id: 987_654,
        started_at,
        status,
        disk_telemetry: vec![d_telem, p_telem],
        vdevs: vec![AttachedVdevBinding {
            dref: ferraid_core::disk_ref::DiskRef::Data(0),
            label: "data-0".into(),
            dev_id: 0,
            bdev_path: "/dev/null".into(),
            symlink_path: None,
            size_bytes: 1 << 20,
            guest_telemetry: guest_telem,
        }],
        user_recovery_unavailable: false,
        last_sweep: None,
    };
    let peek = PeekHandle::new(snap);
    for g in 1..=15u64 {
        peek.emit_event(
            Severity::Info,
            EventKind::StopPhase {
                phase: StopPhaseKind::DrainingUblk,
                detail: format!("phase-{g}"),
            },
        );
    }

    let info = build_status_info(&peek);
    assert_eq!(info.boot_id, 987_654);
    assert!(info.uptime_ms >= 200);
    assert_eq!(info.disk_os.len(), 2);
    assert_eq!(info.disk_os[0].lat.class(IoClass::Data).read.count, 1);
    assert_eq!(info.disk_os[0].lat.class(IoClass::Data).write.count, 1);
    assert_eq!(info.disk_os[0].last_error_age_ms, None);
    assert_eq!(info.disk_os[1].lat.class(IoClass::Parity).write.count, 1);
    assert_eq!(info.disk_os[1].lat.class(IoClass::Intent).write.count, 1);
    assert!(info.disk_os[1].last_error_age_ms.is_some());

    assert_eq!(info.vdevs.len(), 1);
    assert!(info.vdevs[0].mounts.is_empty());
    assert_eq!(info.vdevs[0].guest_read_lat.count, 1);
    assert_eq!(info.vdevs[0].guest_write_lat.count, 1);
    assert_eq!(info.vdevs[0].guest_lat.count, 3);

    assert_eq!(info.recent_events.len(), 10);
    assert_eq!(info.recent_events[0].seq, 6);
    assert_eq!(info.recent_events[9].seq, 15);
}

#[test]
fn down_force_refuses_orphan_cleanup_when_pool_lock_held() {
    let dir = tempdir();
    let run_dir = dir.path().join("run");
    let host_dir = dir.path().join("host");
    std::fs::create_dir_all(&run_dir).unwrap();
    std::fs::create_dir_all(&host_dir).unwrap();

    let guid = Guid([0x82; 16]);
    seed_external_host_pool(&host_dir, "booting", guid);

    // Seed runtime `meta.json` and `ublk.json`, with NO sockets bound (simulating
    // a worker currently in early boot/recovery while holding `pool.lock`).
    let pid = std::process::id();
    write_test_runtime_meta(&run_dir, guid, "booting", pid);
    let ublk_path = ublk_json_path(&run_dir, guid);
    write_ublk_table(
        &ublk_path,
        &UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: guid.to_hex(),
            config_hash: "cc".repeat(16),
            recovery_reissue: true,
            devices: vec![UblkDeviceEntry {
                label: "data-0".into(),
                dev_id: 99,
                size_bytes: 1 << 20,
            }],
        },
    )
    .unwrap();
    let meta_path = meta_json_path(&run_dir, guid);
    assert!(ublk_path.exists());
    assert!(meta_path.exists());

    // Hold `pool.lock` -> `down_pool(..., force: true)` MUST return Conflict(PoolLocked)
    // and leave runtime files completely untouched.
    let lock_path = pool_lock_path(&run_dir, guid);
    let _lock = PoolLockGuard::acquire(&lock_path).unwrap();

    let err = down_pool(
        "booting",
        true,
        5,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    let locked = err
        .downcast_ref::<PoolLockedError>()
        .unwrap_or_else(|| panic!("expected PoolLockedError, got: {err:#}"));
    assert_eq!(locked.holder_pid, Some(pid));
    assert!(
        ublk_path.exists(),
        "ublk.json must remain untouched while pool.lock is held"
    );
    assert!(
        meta_path.exists(),
        "meta.json must remain untouched while pool.lock is held"
    );
}

#[test]
fn signal_handler_guard_sequential_install_and_wakes_boot_waiter() {
    use ferraid_datapath::coordinator::test_boot_waiter_pair;

    fn current_sigaction(sig: libc::c_int) -> libc::sigaction {
        let mut cur: libc::sigaction = unsafe { std::mem::zeroed() };
        assert_eq!(
            unsafe { libc::sigaction(sig, std::ptr::null(), &mut cur) },
            0
        );
        cur
    }

    // glibc attaches internal `SA_RESTORER` (0x0400_0000) to `sa_flags` on
    // every `sigaction(2)` call; mask it when comparing logical flags.
    const SA_RESTORER: libc::c_int = 0x0400_0000;
    let logical_flags = |sa: &libc::sigaction| sa.sa_flags & !SA_RESTORER;

    let _serial = SIGNAL_TEST_LOCK.lock().unwrap();
    let prior_int = current_sigaction(libc::SIGINT);
    let prior_term = current_sigaction(libc::SIGTERM);
    let expected_handler = on_signal as *const () as libc::sighandler_t;

    // 1. Sequential install/drop cycles share the permanent eventfd (never closed)
    //    and cleanly install + restore exact prior signal dispositions on each drop.
    let first_fd = {
        let g1 = SignalHandlerGuard::install().unwrap();
        let fd = g1.wake_fd();
        assert!(fd >= 0);
        assert_eq!(
            current_sigaction(libc::SIGINT).sa_sigaction,
            expected_handler
        );
        assert_eq!(
            current_sigaction(libc::SIGTERM).sa_sigaction,
            expected_handler
        );
        drop(g1);
        let after_int = current_sigaction(libc::SIGINT);
        let after_term = current_sigaction(libc::SIGTERM);
        assert_eq!(after_int.sa_sigaction, prior_int.sa_sigaction);
        assert_eq!(logical_flags(&after_int), logical_flags(&prior_int));
        assert_eq!(after_term.sa_sigaction, prior_term.sa_sigaction);
        assert_eq!(logical_flags(&after_term), logical_flags(&prior_term));
        fd
    };
    {
        let g2 = SignalHandlerGuard::install().unwrap();
        assert_eq!(
            g2.wake_fd(),
            first_fd,
            "SIGNAL_WAKE_FD must be process-permanent and reused across guard lifetimes"
        );
        assert_eq!(
            current_sigaction(libc::SIGINT).sa_sigaction,
            expected_handler
        );
        assert_eq!(
            current_sigaction(libc::SIGTERM).sa_sigaction,
            expected_handler
        );
        drop(g2);
        assert_eq!(
            current_sigaction(libc::SIGINT).sa_sigaction,
            prior_int.sa_sigaction
        );
        assert_eq!(
            current_sigaction(libc::SIGTERM).sa_sigaction,
            prior_term.sa_sigaction
        );
    }

    // 2. Delivering SIGTERM while blocked in `BootWaiter::wait_timeout_or_wake`
    //    wakes immediately (< 2s vs 30s timeout) and sets `signalled()`.
    let guard = SignalHandlerGuard::install().unwrap();
    let wake_fd = guard.wake_fd();
    let (_ready_tx, waiter) = test_boot_waiter_pair().unwrap();

    let signal_thread = std::thread::spawn(|| {
        std::thread::sleep(Duration::from_millis(40));
        // Safety: `SignalHandlerGuard` is installed for `SIGTERM`; count=1
        // triggers `on_signal` -> `wake_signal_loop()` without `_exit`.
        unsafe {
            libc::raise(libc::SIGTERM);
        }
    });

    let t0 = Instant::now();
    let ev = waiter.wait_timeout_or_wake(Duration::from_secs(30), wake_fd);
    let elapsed = t0.elapsed();
    signal_thread.join().unwrap();

    assert!(
        matches!(ev, BootWaitEvent::Woken),
        "expected BootWaitEvent::Woken on SIGTERM, got non-Woken"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "SIGTERM must wake recovery wait promptly, took {elapsed:?}"
    );
    assert!(signalled());

    drop(guard);
    assert_eq!(
        current_sigaction(libc::SIGINT).sa_sigaction,
        prior_int.sa_sigaction
    );
    assert_eq!(
        current_sigaction(libc::SIGTERM).sa_sigaction,
        prior_term.sa_sigaction
    );
    drain_signal_wake_fd(first_fd);
    reset_signal_counter();
}

#[test]
fn resolve_live_pool_auto_picks_sole_live_with_stopped_peers() {
    let live = known("tank", 0xaa, true);
    let stopped_a = known("backup", 0xbb, false);
    let stopped_b = known("archive", 0xcc, false);

    // 1 live + 2 stopped -> auto-pick succeeds and picks the sole live pool.
    let mixed = vec![stopped_a.clone(), live.clone(), stopped_b.clone()];
    let picked = resolve_live_pool_from(&mixed, None, true).unwrap();
    assert_eq!(picked.pool_guid, live.pool_guid);
    assert_eq!(picked.pool_name, "tank");

    // 2 live + 1 stopped -> refuses auto-pick as ambiguous over live pools.
    let live2 = known("fast", 0xdd, true);
    let two_live = vec![live.clone(), stopped_a.clone(), live2];
    let err = resolve_live_pool_from(&two_live, None, true).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("tank") && msg.contains("fast") && !msg.contains("backup"),
        "ambiguity error should list only live pools, got: {msg}"
    );

    // 0 live + 1 stopped -> clear "not running" error.
    let only_stopped = vec![stopped_a];
    let err = resolve_live_pool_from(&only_stopped, None, true).unwrap_err();
    assert!(format!("{err:#}").contains("not running"), "got: {err:#}");

    // End-to-end with real run_dir + host_dir (1 live + 1 stopped).
    let run_dir_guard = short_tempdir();
    let dir = tempdir();
    let host_dir = dir.path().join("host");
    std::fs::create_dir_all(&host_dir).unwrap();
    let g_live = Guid([0x91; 16]);
    let g_stop = Guid([0x92; 16]);
    seed_external_host_pool(&host_dir, "livepool", g_live);
    seed_external_host_pool(&host_dir, "stoppool", g_stop);
    write_test_runtime_meta(run_dir_guard.path(), g_live, "livepool", std::process::id());
    let mon_sock = mon_sock_path(run_dir_guard.path(), g_live);
    let srv = ipc::serve_fn(&mon_sock, |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        _ => RpcResponse::Ok,
    })
    .unwrap();

    let auto = resolve_live_pool(None, true, run_dir_guard.path(), Some(&host_dir)).unwrap();
    assert_eq!(auto.pool_guid, g_live);
    assert_eq!(auto.pool_name, "livepool");
    srv.shutdown().unwrap();
}

#[test]
fn discover_pools_merges_by_seqno_and_epoch_and_preserves_is_live() {
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
    use ferraid_core::meta::{ARRAY_META_FORMAT_VERSION, DEFAULT_IO_ALIGN, MemberMeta, PoolName};
    use ferraid_datapath::disk::host_config::create_or_ensure_config_img;

    let run_dir_guard = short_tempdir();
    let dir = tempdir();
    let host_dir = dir.path().join("host");
    std::fs::create_dir_all(&host_dir).unwrap();

    let guid = Guid([0x95; 16]);
    let make_meta = |name: &str| ArrayMeta {
        format_version: ARRAY_META_FORMAT_VERSION,
        config_placement: ConfigPlacement::Host,
        array_guid: PoolGuid::try_from(guid).unwrap(),
        array_name: PoolName::new(name).unwrap(),
        region_size: 65536,
        io_align: DEFAULT_IO_ALIGN,
        members: vec![
            MemberMeta::new_data(
                ferraid_core::meta::PayloadPartUuid::try_from(Guid([0x96; 16])).unwrap(),
                ferraid_core::parity::DataSlot::new(0).unwrap(),
                MemberState::Ok,
                1 << 20,
                None,
            ),
            MemberMeta::new_parity(
                ferraid_core::meta::PayloadPartUuid::try_from(Guid([0x97; 16])).unwrap(),
                ferraid_core::parity::ParityKind::P,
                MemberState::Ok,
                1 << 20,
                0,
                None,
                None,
            ),
        ],
    };

    // Format seqno 1 and update to seqno 2 (`newname`) in host_dir.
    let path = host_config_path_for_pool(Some(&host_dir), guid);
    create_or_ensure_config_img(&path).unwrap();
    let dev = FileDev::open_locked(&path).unwrap();
    let mut mirror = smol::block_on(ConfigMirror::<FileDev>::format(
        vec![(dev, ReplicaId::Host(0))],
        make_meta("oldname"),
    ))
    .unwrap();
    smol::block_on(mirror.update(|m| {
        m.array_name = PoolName::new("newname").unwrap();
    }))
    .unwrap();
    drop(mirror);

    // Also seed a live runtime dir plus a second stale runtime dir with the same GUID.
    write_test_runtime_meta(run_dir_guard.path(), guid, "newname", std::process::id());
    let mon_sock = mon_sock_path(run_dir_guard.path(), guid);
    let srv = ipc::serve_fn(&mon_sock, |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        _ => RpcResponse::Ok,
    })
    .unwrap();
    let stale_dir = run_dir_guard.path().join("pools").join("zzzz_stale_dup");
    std::fs::create_dir_all(&stale_dir).unwrap();
    write_runtime_meta(
        &stale_dir.join("meta.json"),
        &RuntimeMeta {
            pool_guid: guid.to_hex(),
            pool_name: "stale_dup".into(),
            pid: 999_999,
            boot_id: 1,
            protocol_version: PROTOCOL_VERSION,
            started_at_unix: 1,
        },
    )
    .unwrap();

    let discovered = discover_local_pools(run_dir_guard.path(), Some(&host_dir));
    assert_eq!(discovered.len(), 1);
    assert_eq!(discovered[0].pool_guid, guid);
    assert_eq!(discovered[0].pool_name, "newname");
    assert_eq!(discovered[0].config_seqno, 2);
    assert!(discovered[0].config_epoch >= 2);
    assert!(
        discovered[0].is_live(),
        "stale duplicate runtime entry must NOT clobber is_live=true"
    );
    assert_eq!(discovered[0].mon_sock, mon_sock);
    srv.shutdown().unwrap();
}

#[test]
fn serve_acquires_pool_lock_as_step_one_before_host_or_disk_io() {
    let dir = tempdir();
    let run_dir = dir.path().join("run");
    let missing_host = dir.path().join("nonexistent_host_dir");
    std::fs::create_dir_all(&run_dir).unwrap();

    let guid = Guid([0x99; 16]);
    let pool_guid = PoolGuid::try_from(guid).unwrap();
    let lock_path = pool_lock_path(&run_dir, guid);
    let _lock = PoolLockGuard::acquire(&lock_path).unwrap();

    // Even with NO host configs and NO devices, `serve_with_progress` MUST fail
    // immediately on `PoolLockGuard` (exit 3) as Step 1.
    let mut cfg = PoolServiceConfig::for_pool(guid.to_hex());
    cfg.run_dir = Some(run_dir);
    cfg.host_config_dir = Some(missing_host);
    let err = PoolService::serve_with_progress(pool_guid, cfg, Duration::from_secs(1), |_| {})
        .unwrap_err();
    let c = classify_error(&err);
    assert_eq!(c.exit_class, ExitClass::Conflict);
    assert!(matches!(
        c.error.conflict,
        Some(ConflictReason::PoolLocked { .. })
    ));
}

#[test]
fn collect_vdev_mounts_single_pass_maps_multiple_devices() {
    // Empty paths short-circuit cleanly without reading mountinfo.
    let empty = collect_vdev_mounts(&["", "/nonexistent/dev/node"], Path::new("/nonexistent"));
    assert_eq!(empty.len(), 2);
    assert!(empty[0].is_empty());
    assert!(empty[1].is_empty());

    // Single-pass parse against a synthetic mountinfo fixture using `/dev/null`
    // (guaranteed real char device on Linux with known major:minor).
    let (maj, min) = mountinfo::stat_rdev(Path::new("/dev/null")).unwrap();
    let dir = tempdir();
    let mi = dir.path().join("mountinfo");
    std::fs::write(
        &mi,
        format!(
            "101 22 {maj}:{min} / /mnt/vol0 rw,noatime - xfs /dev/ublkb0 rw\n\
             102 22 {maj}:{min} /sub /mnt/vol0_bind ro - xfs /dev/ublkb0 ro\n"
        ),
    )
    .unwrap();

    let got = collect_vdev_mounts(&["/dev/null", "", "/dev/null"], &mi);
    assert_eq!(got.len(), 3);
    assert_eq!(got[0].len(), 2);
    assert_eq!(got[0][0].mountpoint, "/mnt/vol0");
    assert!(!got[0][0].read_only);
    assert_eq!(got[0][1].mountpoint, "/mnt/vol0_bind");
    assert!(got[0][1].read_only);
    assert!(got[1].is_empty());
    assert_eq!(got[2].len(), 2);
}

#[test]
fn watchdog_guard_emits_when_live_withholds_when_wedged_and_stops_promptly() {
    use super::watchdog::WatchdogGuard;
    use std::os::unix::net::UnixDatagram;

    let tmp = short_tempdir();
    let host_dir = tmp.path().join("var");
    let (_d0, _p0, _) = format_two_disk_pool(tmp.path(), &host_dir, "wdpool", 16 << 20);

    let notify_sock = tmp.path().join("notify.sock");
    let srv = UnixDatagram::bind(&notify_sock).unwrap();
    srv.set_read_timeout(Some(Duration::from_secs(2))).unwrap();

    let mut opts = StartOptions::for_pool("wdpool");
    opts.host_config_dir = Some(host_dir);
    opts.scan = ScanConfig::only_dir(tmp.path());
    let boot = coordinator::spawn_with_options(opts).unwrap();
    boot.waiter.wait().unwrap();
    let dead_handle = boot.handle.clone();

    // 1. Live coordinator replies to Heartbeat -> WATCHDOG=1 arrives.
    let guard = WatchdogGuard::spawn_with_notify_socket(
        boot.handle.clone(),
        Duration::from_millis(100),
        Some(notify_sock.as_os_str().to_os_string()),
    );
    let mut buf = [0u8; 64];
    let n = srv.recv(&mut buf).expect("expected WATCHDOG=1 datagram");
    assert_eq!(&buf[..n], b"WATCHDOG=1");
    let t0 = Instant::now();
    guard.stop();
    assert!(t0.elapsed() < Duration::from_secs(1));

    // 2. Bad socket path does not panic and Drop stops promptly.
    let bad_guard = WatchdogGuard::spawn_with_notify_socket(
        boot.handle.clone(),
        Duration::from_millis(100),
        Some(tmp.path().join("no_such_notify.sock").into_os_string()),
    );
    std::thread::sleep(Duration::from_millis(180));
    let t1 = Instant::now();
    drop(bad_guard);
    assert!(t1.elapsed() < Duration::from_secs(1));

    // 3. Stopped/wedged coordinator fails heartbeat -> WATCHDOG=1 withheld.
    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();
    srv.set_read_timeout(Some(Duration::from_millis(450)))
        .unwrap();
    let wedged_guard = WatchdogGuard::spawn_with_notify_socket(
        dead_handle,
        Duration::from_millis(100),
        Some(notify_sock.into_os_string()),
    );
    let res = srv.recv(&mut buf);
    assert!(
        matches!(
            res,
            Err(ref e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                )
        ),
        "WATCHDOG=1 must be withheld when coordinator is wedged, got {res:?}"
    );
    wedged_guard.stop();
}

#[test]
fn down_pool_covers_fake_uds_outcomes_and_not_running_paths() {
    use ferraid_proto::rpc::ArrayEvent;
    use ferraid_proto::status::{EventKind, Severity};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tmp = short_tempdir();
    let run_dir = tmp.path().join("run");
    let host_dir = tmp.path().join("pools");
    std::fs::create_dir_all(&run_dir).unwrap();
    let guid = Guid([0x71; 16]);
    seed_external_host_pool(&host_dir, "downpool", guid);

    // 1. Not live (force=false and force=true without ublk.json) -> NotRunning.
    for force in [false, true] {
        let err = down_pool(
            "downpool",
            force,
            1,
            Some(&run_dir),
            Some(&host_dir),
            None,
            |_, _| {},
        )
        .unwrap_err();
        assert!(
            matches!(
                err.downcast_ref::<crate::control::ipc::RpcClientError>(),
                Some(crate::control::ipc::RpcClientError::NotRunning { .. })
            ),
            "force={force} expected NotRunning, got {err:#}"
        );
    }

    write_test_runtime_meta(&run_dir, guid, "downpool", std::process::id());
    let admin_sock = admin_sock_path(&run_dir, guid);

    // 2. MountedVdevs conflict -> Ok(DownOutcome::MountedVdevs).
    let srv = ipc::serve_fn(&admin_sock, |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Stop { .. } => RpcResponse::Conflict(ConflictReason::MountedVdevs {
            vdevs: vec![("data-0".into(), Vec::new())],
        }),
        _ => RpcResponse::Pong,
    })
    .unwrap();
    let out = down_pool(
        "downpool",
        false,
        2,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap();
    match out {
        DownOutcome::MountedVdevs(refusal) => {
            assert_eq!(refusal.pool_name, "downpool");
            assert_eq!(refusal.vdevs.len(), 1);
            assert_eq!(refusal.vdevs[0].0, "data-0");
            assert!(refusal.vdevs[0].1.is_empty());
        }
        other => panic!("expected MountedVdevs, got {other:?}"),
    }
    srv.shutdown().unwrap();

    // 3. Other Conflict -> Conflict exit class.
    let srv = ipc::serve_fn(&admin_sock, |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Stop { .. } => RpcResponse::Conflict(ConflictReason::PoolLocked {
            holder_pid: Some(1234),
        }),
        _ => RpcResponse::Pong,
    })
    .unwrap();
    let err = down_pool(
        "downpool",
        false,
        2,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    assert_eq!(classify_error(&err).exit_class, ExitClass::Conflict);
    srv.shutdown().unwrap();

    // 3b. RpcResponse::Error { Conflict } (e.g. stacked block holders) -> Conflict exit class.
    let srv = ipc::serve_fn(&admin_sock, |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Stop { .. } => RpcResponse::Error {
            code: RpcErrorCode::Conflict,
            message: "refusing to stop: active block holders on data-0 (dm-0)".into(),
        },
        _ => RpcResponse::Pong,
    })
    .unwrap();
    let holder_err = down_pool(
        "downpool",
        false,
        2,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    assert_eq!(classify_error(&holder_err).exit_class, ExitClass::Conflict);
    srv.shutdown().unwrap();

    // 4. Error reply and unexpected Pong reply.
    let srv = ipc::serve_fn(&admin_sock, |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Stop { .. } => RpcResponse::Error {
            code: RpcErrorCode::Internal,
            message: "stop err".into(),
        },
        _ => RpcResponse::Pong,
    })
    .unwrap();
    let stop_err = down_pool(
        "downpool",
        false,
        2,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    assert!(
        matches!(
            stop_err.downcast_ref::<crate::control::ipc::RpcClientError>(),
            Some(crate::control::ipc::RpcClientError::Rpc {
                code: RpcErrorCode::Internal,
                message,
            }) if message == "stop err"
        ),
        "expected RpcClientError::Rpc(Internal), got: {stop_err:#}"
    );
    srv.shutdown().unwrap();

    let srv = ipc::serve_fn(&admin_sock, |_| RpcResponse::Pong).unwrap();
    let unexp_err = down_pool(
        "downpool",
        false,
        2,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    assert!(
        format!("{unexp_err:#}").contains("unexpected RPC response to Stop"),
        "expected unexpected-response error, got: {unexp_err:#}"
    );
    srv.shutdown().unwrap();

    // 5. Accepted -> StopPhase(DrainingUblk) -> StopPhase(Complete) -> Ok(Stopped).
    let step = Arc::new(AtomicUsize::new(0));
    let step_bg = Arc::clone(&step);
    let srv = ipc::serve_fn(&admin_sock, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Stop { .. } => RpcResponse::Accepted { job: None },
        RpcRequest::Events {
            since_seq: None, ..
        } => RpcResponse::Events {
            events: Vec::new(),
            latest_seq: 1,
            missed: 0,
            boot_id: 1,
        },
        RpcRequest::Events { .. } => {
            let n = step_bg.fetch_add(1, Ordering::AcqRel);
            let kind = if n == 0 {
                EventKind::StopPhase {
                    phase: StopPhaseKind::DrainingUblk,
                    detail: "drain".into(),
                }
            } else {
                EventKind::StopPhase {
                    phase: StopPhaseKind::Complete,
                    detail: "done".into(),
                }
            };
            RpcResponse::Events {
                events: vec![ArrayEvent {
                    seq: (n + 2) as u64,
                    boot_id: 1,
                    timestamp_unix_ms: 1_700_000_000_000,
                    uptime_ms: 100,
                    severity: Severity::Info,
                    kind,
                }],
                latest_seq: (n + 2) as u64,
                missed: 0,
                boot_id: 1,
            }
        }
        _ => RpcResponse::Pong,
    })
    .unwrap();
    let mut phases = Vec::new();
    let out = down_pool(
        "downpool",
        false,
        2,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |p, _| phases.push(p),
    )
    .unwrap();
    assert!(matches!(out, DownOutcome::Stopped { .. }));
    assert_eq!(
        phases,
        vec![StopPhaseKind::DrainingUblk, StopPhaseKind::Complete]
    );
    srv.shutdown().unwrap();

    // 6. Accepted -> StopFailed -> Err.
    let srv = ipc::serve_fn(&admin_sock, |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Stop { .. } => RpcResponse::Accepted { job: None },
        RpcRequest::Events {
            since_seq: None, ..
        } => RpcResponse::Events {
            events: Vec::new(),
            latest_seq: 1,
            missed: 0,
            boot_id: 1,
        },
        RpcRequest::Events { .. } => RpcResponse::Events {
            events: vec![ArrayEvent {
                seq: 2,
                boot_id: 1,
                timestamp_unix_ms: 1_700_000_000_000,
                uptime_ms: 100,
                severity: Severity::Error,
                kind: EventKind::StopFailed {
                    error: "boom".into(),
                },
            }],
            latest_seq: 2,
            missed: 0,
            boot_id: 1,
        },
        _ => RpcResponse::Pong,
    })
    .unwrap();
    let failed_err = down_pool(
        "downpool",
        false,
        2,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    assert!(
        format!("{failed_err:#}").contains("boom"),
        "expected StopFailed 'boom' error, got: {failed_err:#}"
    );
    srv.shutdown().unwrap();

    // 7. Accepted -> timeout (timeout_secs=0 clamps to 1s).
    let srv = ipc::serve_fn(&admin_sock, |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Stop { .. } => RpcResponse::Accepted { job: None },
        RpcRequest::Events { .. } => RpcResponse::Events {
            events: Vec::new(),
            latest_seq: 1,
            missed: 0,
            boot_id: 1,
        },
        _ => RpcResponse::Pong,
    })
    .unwrap();
    let timeout_err = down_pool(
        "downpool",
        false,
        0,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    assert!(
        format!("{timeout_err:#}").contains("timed out after 0s"),
        "expected 'timed out after 0s' error, got: {timeout_err:#}"
    );
    srv.shutdown().unwrap();
}

#[test]
fn cleanup_orphan_runtime_handles_corrupt_v2_and_stale_hash_ublk_json() {
    use ferraid_datapath::ublk::array_target::{
        MockUblkKernel, UblkCtrlBackend, UblkRecoveryContext, attach_or_recover_vdevs_with_backend,
    };

    let dir = tempdir();
    let run_dir = dir.path().join("run");
    let host_dir = dir.path().join("host");
    let by_ferraid = dir.path().join("by-ferraid");
    std::fs::create_dir_all(&run_dir).unwrap();
    std::fs::create_dir_all(&by_ferraid).unwrap();

    let (_d0, _p0, created) = format_two_disk_pool(dir.path(), &host_dir, "orphantest", 12 << 20);
    let guid = created.array_guid;
    let ublk_path = ublk_json_path(&run_dir, guid);
    let meta_path = meta_json_path(&run_dir, guid);
    let lock_path = pool_lock_path(&run_dir, guid);
    let mock = MockUblkKernel::new();

    let seed_quiesced = || -> i32 {
        let mut opts = StartOptions::for_pool("orphantest");
        opts.host_config_dir = Some(host_dir.clone());
        opts.scan = ScanConfig::only_dir(dir.path());
        let boot = coordinator::spawn_with_options(opts).unwrap();
        let outcome = boot.waiter.wait().unwrap();
        let handle = attach_or_recover_vdevs_with_backend(
            boot,
            outcome,
            Some(UblkRecoveryContext {
                ublk_json_path: Some(ublk_path.clone()),
                symlink_base_dir: Some(by_ferraid.clone()),
            }),
            Arc::clone(&mock) as Arc<dyn UblkCtrlBackend>,
        )
        .unwrap();
        let dev_id = handle.vdevs()[0].dev_id;
        write_test_runtime_meta(&run_dir, guid, "orphantest", std::process::id());
        handle.simulate_sigkill_for_test();
        mock.sigkill_pool();
        assert_eq!(mock.quiesced_count(), 1);
        assert!(ublk_path.exists());
        assert!(meta_path.exists());
        assert!(
            by_ferraid
                .join("orphantest")
                .join("data-0")
                .symlink_metadata()
                .is_ok()
        );
        dev_id
    };

    // (a) Syntax-corrupt ublk.json fails closed with operator hint while
    //     leaving ublk.json, meta.json, symlinks, and quiesced devices intact.
    let dev_a = seed_quiesced();
    std::fs::write(&ublk_path, b"{not valid json").unwrap();
    {
        let lock = PoolLockGuard::acquire(&lock_path).unwrap();
        let err = cleanup_orphan_runtime_with_backend(
            &run_dir,
            guid,
            "orphantest",
            Some(&by_ferraid),
            &lock,
            mock.as_ref(),
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("unreadable/corrupt")
                && msg.contains("ublk del -n <id>")
                && msg.contains("if no quiesced devices remain"),
            "expected corrupt ublk.json operator hint, got: {msg}"
        );
    }
    assert_eq!(mock.quiesced_count(), 1);
    assert!(mock.get(dev_a).is_some());
    assert!(ublk_path.exists());
    assert!(meta_path.exists());
    assert!(
        by_ferraid
            .join("orphantest")
            .join("data-0")
            .symlink_metadata()
            .is_ok()
    );

    // (b) Legacy v2 ublk.json (omitting `config_hash`) succeeds, deletes the
    //     quiesced device, and cleans up runtime files + symlinks.
    let v2_json = serde_json::json!({
        "schema_version": 2,
        "pool_guid": guid.to_hex(),
        "recovery_reissue": true,
        "devices": [{
            "label": "data-0",
            "dev_id": dev_a,
            "size_bytes": 1u64 << 20,
        }],
    });
    std::fs::write(&ublk_path, serde_json::to_vec_pretty(&v2_json).unwrap()).unwrap();
    {
        let lock = PoolLockGuard::acquire(&lock_path).unwrap();
        let deleted = cleanup_orphan_runtime_with_backend(
            &run_dir,
            guid,
            "orphantest",
            Some(&by_ferraid),
            &lock,
            mock.as_ref(),
        )
        .unwrap();
        assert_eq!(deleted, Some(1));
    }
    assert_eq!(mock.total_device_count(), 0);
    assert!(!ublk_path.exists());
    assert!(!meta_path.exists());
    assert!(!by_ferraid.join("orphantest").exists());

    // (c) Stale-config_hash v3 ublk.json succeeds, deletes the quiesced
    //     device, and cleans up runtime files + symlinks.
    let dev_c = seed_quiesced();
    write_ublk_table(
        &ublk_path,
        &UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: guid.to_hex(),
            config_hash: "de".repeat(16),
            recovery_reissue: true,
            devices: vec![UblkDeviceEntry {
                label: "data-0".into(),
                dev_id: dev_c,
                size_bytes: 1 << 20,
            }],
        },
    )
    .unwrap();
    {
        let lock = PoolLockGuard::acquire(&lock_path).unwrap();
        let deleted = cleanup_orphan_runtime_with_backend(
            &run_dir,
            guid,
            "orphantest",
            Some(&by_ferraid),
            &lock,
            mock.as_ref(),
        )
        .unwrap();
        assert_eq!(deleted, Some(1));
    }
    assert_eq!(mock.total_device_count(), 0);
    assert!(!ublk_path.exists());
    assert!(!meta_path.exists());
    assert!(!by_ferraid.join("orphantest").exists());

    // (d) Wave 1 follow-up: cleanup_orphan_runtime_with_backend uses
    //     `remove_pool_symlinks_for_pool` so cleaning up Pool A preserves
    //     active symlinks owned by a different pool sharing the same name.
    let dev_d = seed_quiesced();
    let other_guid = Guid([0xee; 16]);
    let other_dir = by_ferraid.join("orphantest");
    ferraid_datapath::disk::pool_lock::remove_pool_symlinks_for_pool(
        &by_ferraid,
        "orphantest",
        &guid.to_hex(),
    )
    .unwrap();
    std::fs::create_dir_all(&other_dir).unwrap();
    std::fs::write(
        other_dir.join(".pool_guid"),
        format!("{}\n", other_guid.to_hex()),
    )
    .unwrap();
    std::os::unix::fs::symlink("/dev/ublkb77", other_dir.join("data-0")).unwrap();
    {
        let lock = PoolLockGuard::acquire(&lock_path).unwrap();
        let deleted = cleanup_orphan_runtime_with_backend(
            &run_dir,
            guid,
            "orphantest",
            Some(&by_ferraid),
            &lock,
            mock.as_ref(),
        )
        .unwrap();
        assert_eq!(deleted, Some(1));
    }
    assert!(mock.get(dev_d).is_none());
    assert_eq!(
        std::fs::read_link(other_dir.join("data-0")).unwrap(),
        PathBuf::from("/dev/ublkb77"),
        "cleanup for Pool A must preserve Pool B's symlinks when .pool_guid differs"
    );
}

#[test]
fn down_pool_rejects_disconnect_without_complete_for_orphaned_locked_and_missed_stop_failed() {
    use ferraid_proto::rpc::{WireRequest, WireResponse};
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixListener;

    /// Spawn a deterministic raw UDS mock server handling:
    /// 1. `Ping` -> `Pong` (for `discover_local_pools`)
    /// 2. `Events(None, ..)` -> `Events { latest_seq: 1 }`
    /// 3. `Stop` -> `Accepted`
    ///
    /// Then either drops the socket before replying (`unlink_before_reply = true`,
    /// yielding `NotRunning`) or accepts the next `Events` connection and closes
    /// it with immediate EOF (`unlink_before_reply = false`, yielding `Disconnected`).
    fn spawn_disconnecting_stop_mock(
        sock_path: PathBuf,
        unlink_before_reply: bool,
    ) -> std::thread::JoinHandle<()> {
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();
        std::thread::spawn(move || {
            let handle_one = |stream: std::os::unix::net::UnixStream| {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let wire: WireRequest = serde_json::from_str(line.trim_end()).unwrap();
                let resp = match wire.req {
                    RpcRequest::Ping => RpcResponse::Pong,
                    RpcRequest::Events { .. } => RpcResponse::Events {
                        events: Vec::new(),
                        latest_seq: 1,
                        missed: 0,
                        boot_id: 1,
                    },
                    RpcRequest::Stop { .. } => {
                        if unlink_before_reply {
                            let _ = std::fs::remove_file(&sock_path);
                        }
                        RpcResponse::Accepted { job: None }
                    }
                    other => panic!("unexpected request: {other:?}"),
                };
                let mut out = serde_json::to_vec(&WireResponse::new(wire.id, resp)).unwrap();
                out.push(b'\n');
                let mut writer = stream;
                writer.write_all(&out).unwrap();
                writer.flush().unwrap();
            };

            // 1. Ping, 2. initial Events cursor, 3. Stop.
            for _ in 0..3 {
                let (stream, _) = listener.accept().unwrap();
                handle_one(stream);
            }
            if !unlink_before_reply {
                // 4. Accept the client's Stop-wait Events poll and close immediately (EOF)
                //    without emitting StopPhase::Complete (simulates StopFailed emitted into
                //    in-memory ring then socket closed before client poll).
                let (stream, _) = listener.accept().unwrap();
                drop(stream);
            }
            drop(listener);
            let _ = std::fs::remove_file(&sock_path);
        })
    }

    let tmp = short_tempdir();
    let run_dir = tmp.path().join("run");
    let host_dir = tmp.path().join("pools");
    std::fs::create_dir_all(&run_dir).unwrap();
    let guid = Guid([0x74; 16]);
    seed_external_host_pool(&host_dir, "dropstop", guid);
    write_test_runtime_meta(&run_dir, guid, "dropstop", std::process::id());
    let admin_sock = admin_sock_path(&run_dir, guid);
    let ublk_path = ublk_json_path(&run_dir, guid);
    let lock_path = pool_lock_path(&run_dir, guid);

    // 1. Socket drops without Complete while `ublk.json` exists -> OrphanedRuntime (non-zero).
    write_ublk_table(
        &ublk_path,
        &UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: guid.to_hex(),
            config_hash: "aa".repeat(16),
            recovery_reissue: true,
            devices: vec![UblkDeviceEntry {
                label: "data-0".into(),
                dev_id: 5,
                size_bytes: 1 << 20,
            }],
        },
    )
    .unwrap();
    let j1 = spawn_disconnecting_stop_mock(admin_sock.clone(), true);
    let err1 = down_pool(
        "dropstop",
        false,
        2,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    j1.join().unwrap();
    assert!(
        matches!(
            err1.downcast_ref::<StopOutcomeUnknown>(),
            Some(StopOutcomeUnknown::OrphanedRuntime { .. })
        ),
        "expected StopOutcomeUnknown::OrphanedRuntime, got: {err1:#}"
    );
    assert_eq!(classify_error(&err1).exit_class, ExitClass::Error);
    let _ = std::fs::remove_file(&ublk_path);

    // 2. Socket drops without Complete while `pool.lock` is still held -> WorkerStillRunning.
    let held_lock = PoolLockGuard::acquire(&lock_path).unwrap();
    let j2 = spawn_disconnecting_stop_mock(admin_sock.clone(), false);
    let err2 = down_pool(
        "dropstop",
        false,
        2,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    j2.join().unwrap();
    assert!(
        matches!(
            err2.downcast_ref::<StopOutcomeUnknown>(),
            Some(StopOutcomeUnknown::WorkerStillRunning { .. })
        ),
        "expected StopOutcomeUnknown::WorkerStillRunning, got: {err2:#}"
    );
    assert_eq!(classify_error(&err2).exit_class, ExitClass::Error);
    drop(held_lock);

    // 3. Server emits StopFailed and closes socket before client poll (even when
    //    `pool.lock` is released and `ublk.json` is absent) -> DisconnectedWithoutComplete
    //    (non-zero error, NEVER Ok(Stopped)).
    let j3 = spawn_disconnecting_stop_mock(admin_sock, false);
    let err3 = down_pool(
        "dropstop",
        false,
        2,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    j3.join().unwrap();
    assert!(
        matches!(
            err3.downcast_ref::<StopOutcomeUnknown>(),
            Some(StopOutcomeUnknown::DisconnectedWithoutComplete { .. })
        ),
        "expected StopOutcomeUnknown::DisconnectedWithoutComplete, got: {err3:#}"
    );
    assert_eq!(classify_error(&err3).exit_class, ExitClass::Error);
}

#[test]
fn probe_discovery_and_down_preserve_unreachable_liveness_for_stalled_protocol_and_perm_denied() {
    use crate::control::ipc::RpcClientError;
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;

    let tmp = short_tempdir();
    let run_dir = tmp.path().join("run");
    let host_dir = tmp.path().join("pools");
    std::fs::create_dir_all(&run_dir).unwrap();
    std::fs::create_dir_all(&host_dir).unwrap();

    // 1. Stalled socket (>500ms) -> PoolLiveness::Unreachable(Timeout), NOT Stopped,
    //    both for registered pools and unregistered pools, and `down_pool(force=false)`
    //    propagates Timeout while `down_pool(force=true)` stays safe via PoolLockGuard.
    let stalled_guid = Guid([0x85; 16]);
    seed_external_host_pool(&host_dir, "stalledpool", stalled_guid);
    write_test_runtime_meta(&run_dir, stalled_guid, "stalledpool", std::process::id());
    let stalled_admin = admin_sock_path(&run_dir, stalled_guid);
    let stalled_mon = mon_sock_path(&run_dir, stalled_guid);
    let stalled_listener = UnixListener::bind(&stalled_admin).unwrap();
    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    let stalled_thread = std::thread::spawn(move || {
        stalled_listener.set_nonblocking(true).unwrap();
        let mut held_streams = Vec::new();
        while stop_rx.try_recv().is_err() {
            if let Ok((stream, _)) = stalled_listener.accept() {
                held_streams.push(stream);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        drop(held_streams);
    });

    assert!(matches!(
        probe_pool_liveness(&stalled_admin, &stalled_mon),
        PoolLiveness::Unreachable(RpcClientError::Timeout)
    ));

    let discovered = discover_local_pools(&run_dir, Some(&host_dir));
    assert_eq!(discovered.len(), 1);
    assert!(
        matches!(
            discovered[0].liveness,
            PoolLiveness::Unreachable(RpcClientError::Timeout)
        ),
        "stalled pool must be Unreachable(Timeout), got: {:?}",
        discovered[0].liveness
    );

    // Unregistered stalled pool (no host config) MUST still be discovered as Unreachable.
    let empty_host = tmp.path().join("empty_host");
    std::fs::create_dir_all(&empty_host).unwrap();
    let unreg = discover_local_pools(&run_dir, Some(&empty_host));
    assert_eq!(unreg.len(), 1);
    assert!(matches!(
        unreg[0].liveness,
        PoolLiveness::Unreachable(RpcClientError::Timeout)
    ));

    // `down_pool(..., force=false)` propagates Timeout instead of NotRunning.
    let err_down = down_pool(
        "stalledpool",
        false,
        1,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    assert!(
        matches!(
            err_down.downcast_ref::<RpcClientError>(),
            Some(RpcClientError::Timeout)
        ),
        "expected Timeout, got: {err_down:#}"
    );
    assert_eq!(classify_error(&err_down).error.code, "timeout");

    // `down_pool(..., force=true)` acquires PoolLockGuard first so a live wedged worker
    // holding `pool.lock` is never clobbered.
    let lock_path = pool_lock_path(&run_dir, stalled_guid);
    let _held = PoolLockGuard::acquire(&lock_path).unwrap();
    let err_force = down_pool(
        "stalledpool",
        true,
        1,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    assert!(
        err_force.downcast_ref::<PoolLockedError>().is_some(),
        "down --force on locked unreachable pool must fail with PoolLockedError, got: {err_force:#}"
    );
    assert_eq!(classify_error(&err_force).exit_class, ExitClass::Conflict);
    drop(_held);

    let _ = stop_tx.send(());
    stalled_thread.join().unwrap();
    let _ = std::fs::remove_file(&stalled_admin);

    // 2. Malformed protocol response -> PoolLiveness::Unreachable(Protocol).
    let proto_guid = Guid([0x86; 16]);
    write_test_runtime_meta(&run_dir, proto_guid, "protopool", std::process::id());
    let proto_admin = admin_sock_path(&run_dir, proto_guid);
    let proto_mon = mon_sock_path(&run_dir, proto_guid);
    let proto_listener = UnixListener::bind(&proto_admin).unwrap();
    let proto_thread = std::thread::spawn(move || {
        let (mut stream, _) = proto_listener.accept().unwrap();
        let _ = stream.write_all(b"not-valid-json\n");
        let _ = stream.flush();
    });
    assert!(matches!(
        probe_pool_liveness(&proto_admin, &proto_mon),
        PoolLiveness::Unreachable(RpcClientError::Protocol(_))
    ));
    proto_thread.join().unwrap();
    let _ = std::fs::remove_file(&proto_admin);

    // 3. Inaccessible socket (non-root only, since euid == 0 bypasses socket perms) ->
    //    PoolLiveness::Unreachable(PermissionDenied) and `down_pool(force=false)` propagates it.
    if !is_root() {
        let denied_guid = Guid([0x87; 16]);
        seed_external_host_pool(&host_dir, "deniedpool", denied_guid);
        write_test_runtime_meta(&run_dir, denied_guid, "deniedpool", std::process::id());
        let denied_admin = admin_sock_path(&run_dir, denied_guid);
        let denied_mon = mon_sock_path(&run_dir, denied_guid);
        let _denied_listener = UnixListener::bind(&denied_admin).unwrap();

        struct RestoreMode(PathBuf);
        impl Drop for RestoreMode {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o600));
            }
        }
        let _restore = RestoreMode(denied_admin.clone());
        std::fs::set_permissions(&denied_admin, std::fs::Permissions::from_mode(0o000)).unwrap();

        assert!(matches!(
            probe_pool_liveness(&denied_admin, &denied_mon),
            PoolLiveness::Unreachable(RpcClientError::PermissionDenied { .. })
        ));
        let discovered = discover_local_pools(&run_dir, Some(&host_dir));
        let denied = discovered
            .iter()
            .find(|p| p.pool_guid == denied_guid)
            .expect("denied pool discovered");
        assert!(matches!(
            denied.liveness,
            PoolLiveness::Unreachable(RpcClientError::PermissionDenied { .. })
        ));

        let err_denied = down_pool(
            "deniedpool",
            false,
            1,
            Some(&run_dir),
            Some(&host_dir),
            None,
            |_, _| {},
        )
        .unwrap_err();
        assert!(
            matches!(
                err_denied.downcast_ref::<RpcClientError>(),
                Some(RpcClientError::PermissionDenied { .. })
            ),
            "expected PermissionDenied, got: {err_denied:#}"
        );
        assert_eq!(
            classify_error(&err_denied).rpc_code,
            RpcErrorCode::PermissionDenied
        );
    }
}

#[test]
fn recovery_banner_sd_status_and_dedup_byte_progress_tracker() {
    use super::worker::{
        RecoveryProgressTracker, format_recovery_sd_status, format_recovery_start,
    };
    use ferraid_core::array::RecoveryReport;
    use ferraid_core::array::status::{OpKind, OpUnit, Progress};
    use ferraid_proto::status::{LiveJobSnapshot, OpProgress, WindowedRate};

    let make_report = |cursor: u64, total: u64, rewritten: u64, total_bytes: u64| RecoveryReport {
        progress: Progress {
            kind: OpKind::Resync,
            unit: OpUnit::Regions,
            cursor,
            total,
            done: false,
        },
        bytes_rewritten: rewritten,
        unrecoverable_bytes: 0,
        total_bytes,
        was_clean: false,
    };

    // 1. Startup banner formats byte totals cleanly without misleading "0/1 regions".
    let single = make_report(0, 1, 0, 400 << 20);
    let (banner_single, sd_single) = format_recovery_start(&single, &WindowedRate::default());
    assert!(
        banner_single.contains("1 dirty region (400.0 MiB) to sync"),
        "unexpected single-region banner: {banner_single}"
    );
    assert!(
        !banner_single.contains("0/1 regions"),
        "banner must not print misleading 0/1 regions: {banner_single}"
    );
    assert_eq!(
        sd_single,
        "resyncing parity (0 B/400.0 MiB, 0%, 0/1 regions)"
    );

    let multi = make_report(0, 3, 0, 3 * (400 << 20));
    let (banner_multi, _) = format_recovery_start(&multi, &WindowedRate::default());
    assert!(
        banner_multi.contains("3 dirty regions (1.2 GiB) to sync"),
        "unexpected multi-region banner: {banner_multi}"
    );

    let sizing = make_report(0, 0, 0, 0);
    let (banner_sizing, sd_sizing) = format_recovery_start(&sizing, &WindowedRate::default());
    assert!(banner_sizing.contains("sizing the dirty-region work list"));
    assert_eq!(sd_sizing, "resyncing parity (sizing dirty regions)");

    // 2. Systemd status includes live byte progress, %, throughput, and ETA.
    let mid = make_report(0, 1, 200 << 20, 400 << 20);
    let rate = WindowedRate {
        bytes_per_sec: 120 << 20,
        eta_ms: Some(1_600),
    };
    let sd_mid = format_recovery_sd_status(&mid, &rate);
    assert_eq!(
        sd_mid,
        "resyncing parity (200.0 MiB/400.0 MiB, 50%, 0/1 regions, 120.0 MiB/s, ETA 2s)"
    );

    // 3. RecoveryProgressTracker emits byte-level ticks, skips 0/0 sizing,
    //    and suppresses identical repeated ticks.
    let mut tracker = RecoveryProgressTracker::default();
    let wrap = |r: RecoveryReport| OpProgress {
        boot_id: 1,
        job_id: 1,
        snapshot: LiveJobSnapshot::Resync(r),
        elapsed_ms: 1_000,
        rate: WindowedRate::default(),
        paused: false,
        cancellable: false,
    };

    assert_eq!(tracker.next_tick(&wrap(sizing), 1 << 30), None);

    let tick1 = tracker
        .next_tick(&wrap(make_report(0, 1, 8 << 20, 400 << 20)), 1 << 30)
        .expect("first non-empty byte tick must emit");
    assert_eq!(
        tick1,
        RecoveryProgressTick::Progress {
            unit_bytes: 1,
            progress: Progress {
                kind: OpKind::Resync,
                unit: OpUnit::Bytes,
                cursor: 8 << 20,
                total: 400 << 20,
                done: false,
            },
        }
    );

    // Identical progress must NOT emit a duplicate tick.
    assert_eq!(
        tracker.next_tick(&wrap(make_report(0, 1, 8 << 20, 400 << 20)), 1 << 30),
        None
    );

    // Advancing bytes emits the updated tick.
    let tick2 = tracker
        .next_tick(&wrap(make_report(0, 1, 16 << 20, 400 << 20)), 1 << 30)
        .expect("advanced byte tick must emit");
    assert_eq!(
        tick2,
        RecoveryProgressTick::Progress {
            unit_bytes: 1,
            progress: Progress {
                kind: OpKind::Resync,
                unit: OpUnit::Bytes,
                cursor: 16 << 20,
                total: 400 << 20,
                done: false,
            },
        }
    );

    // Legacy fallback when total_bytes == 0 still emits region progress, deduplicated.
    let mut legacy_tracker = RecoveryProgressTracker::default();
    let legacy_op = wrap(make_report(1, 4, 0, 0));
    let legacy_tick = legacy_tracker
        .next_tick(&legacy_op, 1 << 30)
        .expect("legacy region tick must emit");
    assert_eq!(
        legacy_tick,
        RecoveryProgressTick::Progress {
            unit_bytes: 1 << 30,
            progress: Progress {
                kind: OpKind::Resync,
                unit: OpUnit::Regions,
                cursor: 1,
                total: 4,
                done: false,
            },
        }
    );
    assert_eq!(legacy_tracker.next_tick(&legacy_op, 1 << 30), None);
}

#[test]
fn discover_local_pools_tracks_rebuild_pending_only_for_matching_failed_member() {
    use ferraid_core::checkpoints::{TaskCheckpoint, TaskCheckpoints, TaskKind};
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
    use ferraid_core::meta::{MemberRole, PoolGuid};
    use ferraid_datapath::disk::checkpoints::{checkpoints_path, write_checkpoints};
    use ferraid_datapath::disk::host_config::create_or_ensure_config_img;

    let run_dir_guard = short_tempdir();
    let dir = tempdir();
    let host_dir = dir.path().join("host");
    std::fs::create_dir_all(&host_dir).unwrap();

    let (d0, p0, rep) = format_two_disk_pool(dir.path(), &host_dir, "rpending", 16 << 20);
    let _ = (d0, p0);
    let guid = rep.array_guid;
    let pool_guid = PoolGuid::try_from(guid).unwrap();

    // Open host config and mark data-0 as Failed (seqno 2).
    let cfg_path = host_config_path_for_pool(Some(&host_dir), guid);
    create_or_ensure_config_img(&cfg_path).unwrap();
    let dev = FileDev::open_locked(&cfg_path).unwrap();
    let (mut mirror, _) = smol::block_on(ConfigMirror::<FileDev>::assemble(
        vec![(dev, ReplicaId::Host(0))],
        Some(&pool_guid),
    ))
    .unwrap();
    let d0_part = mirror.current().members[0].part_uuid;
    let p0_part = mirror.current().members[1].part_uuid;

    let rpath = checkpoints_path(&host_dir, &guid.to_hex());
    let mk_state = |array_guid: PoolGuid, member_role: MemberRole, old_part_uuid| {
        TaskCheckpoints::single(
            array_guid,
            TaskCheckpoint {
                task_kind: match member_role {
                    MemberRole::Data => TaskKind::RebuildData,
                    MemberRole::Parity => TaskKind::ReplaceParity,
                },
                clean_pause: false,
                phase: 0,
                old_part_uuid,
                new_part_uuid: old_part_uuid,
                new_meta_part_uuid: None,
                new_intent_part_uuid: None,
                cursor_bytes: 0,
                parity_epoch: 0,
            },
        )
    };

    // 1. TaskCheckpoints matching an Ok member -> rebuild_pending == false.
    write_checkpoints(&rpath, &mk_state(pool_guid, MemberRole::Data, d0_part)).unwrap();
    let pools = discover_local_pools(run_dir_guard.path(), Some(&host_dir));
    assert_eq!(pools.len(), 1);
    assert!(!pools[0].rebuild_pending);

    // 2. Mark data-0 Failed -> matching TaskCheckpoints sets rebuild_pending == true.
    smol::block_on(mirror.update(|m| {
        m.members[0].state = MemberState::Failed;
    }))
    .unwrap();
    let pools = discover_local_pools(run_dir_guard.path(), Some(&host_dir));
    assert!(pools[0].rebuild_pending);

    // 3. Mismatched array_guid -> rebuild_pending == false.
    let other_guid = PoolGuid::try_from(Guid([0xef; 16])).unwrap();
    write_checkpoints(&rpath, &mk_state(other_guid, MemberRole::Data, d0_part)).unwrap();
    let pools = discover_local_pools(run_dir_guard.path(), Some(&host_dir));
    assert!(!pools[0].rebuild_pending);

    // 4. Mismatched role/member (healthy parity-0) -> rebuild_pending == false.
    write_checkpoints(&rpath, &mk_state(pool_guid, MemberRole::Parity, p0_part)).unwrap();
    let pools = discover_local_pools(run_dir_guard.path(), Some(&host_dir));
    assert!(!pools[0].rebuild_pending);
}

#[test]
fn down_pool_waits_for_pool_lock_release_after_complete_and_times_out_if_held() {
    use ferraid_proto::rpc::ArrayEvent;
    use ferraid_proto::status::{EventKind, Severity};
    use std::sync::{Arc, mpsc};

    let tmp = short_tempdir();
    let run_dir = tmp.path().join("run");
    let host_dir = tmp.path().join("pools");
    std::fs::create_dir_all(&run_dir).unwrap();
    let guid = Guid([0x92; 16]);
    seed_external_host_pool(&host_dir, "lockwait", guid);
    write_test_runtime_meta(&run_dir, guid, "lockwait", std::process::id());
    let admin_sock = admin_sock_path(&run_dir, guid);
    let lock_path = pool_lock_path(&run_dir, guid);

    // 1. Hold pool.lock for 120ms past StopPhaseKind::Complete; down_pool must wait.
    let lock_holder = PoolLockGuard::acquire(&lock_path).unwrap();
    let (complete_tx, complete_rx) = mpsc::channel();
    let complete_tx = std::sync::Mutex::new(Some(complete_tx));
    let srv = ipc::serve_fn(&admin_sock, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Stop { .. } => RpcResponse::Accepted { job: None },
        RpcRequest::Events {
            since_seq: None, ..
        } => RpcResponse::Events {
            events: Vec::new(),
            latest_seq: 1,
            missed: 0,
            boot_id: 1,
        },
        RpcRequest::Events { .. } => {
            if let Some(tx) = complete_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            RpcResponse::Events {
                events: vec![ArrayEvent {
                    seq: 2,
                    boot_id: 1,
                    timestamp_unix_ms: 1_700_000_000_000,
                    uptime_ms: 100,
                    severity: Severity::Info,
                    kind: EventKind::StopPhase {
                        phase: StopPhaseKind::Complete,
                        detail: "done".into(),
                    },
                }],
                latest_seq: 2,
                missed: 0,
                boot_id: 1,
            }
        }
        _ => RpcResponse::Pong,
    })
    .unwrap();
    let released = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let released_bg = Arc::clone(&released);
    let dropper = std::thread::spawn(move || {
        complete_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(120));
        released_bg.store(true, std::sync::atomic::Ordering::Release);
        drop(lock_holder);
    });

    let t0 = Instant::now();
    let out = down_pool(
        "lockwait",
        false,
        5,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap();
    assert!(matches!(out, DownOutcome::Stopped { .. }));
    assert!(
        released.load(std::sync::atomic::Ordering::Acquire),
        "down_pool returned before pool.lock was released"
    );
    assert!(
        t0.elapsed() >= Duration::from_millis(100),
        "down_pool returned too early: {:?}",
        t0.elapsed()
    );
    dropper.join().unwrap();
    let reacquired = PoolLockGuard::acquire(&lock_path).unwrap();
    drop(reacquired);
    srv.shutdown().unwrap();

    // 2. If pool.lock stays held past timeout_secs, down_pool returns an error.
    let held_forever = PoolLockGuard::acquire(&lock_path).unwrap();
    let srv2 = ipc::serve_fn(&admin_sock, |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Stop { .. } => RpcResponse::Accepted { job: None },
        RpcRequest::Events {
            since_seq: None, ..
        } => RpcResponse::Events {
            events: Vec::new(),
            latest_seq: 1,
            missed: 0,
            boot_id: 1,
        },
        RpcRequest::Events { .. } => RpcResponse::Events {
            events: vec![ArrayEvent {
                seq: 2,
                boot_id: 1,
                timestamp_unix_ms: 1_700_000_000_000,
                uptime_ms: 100,
                severity: Severity::Info,
                kind: EventKind::StopPhase {
                    phase: StopPhaseKind::Complete,
                    detail: "done".into(),
                },
            }],
            latest_seq: 2,
            missed: 0,
            boot_id: 1,
        },
        _ => RpcResponse::Pong,
    })
    .unwrap();
    let timeout_err = down_pool(
        "lockwait",
        false,
        1,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    assert!(
        timeout_err
            .to_string()
            .contains("waiting for pool 'lockwait' worker to finish exiting"),
        "unexpected timeout error: {timeout_err:#}"
    );
    drop(held_forever);
    srv2.shutdown().unwrap();
}

#[test]
fn local_pool_access_denied_reports_ferraid_mon_hint_without_masking_ambiguity() {
    use std::os::unix::fs::PermissionsExt;

    if is_root() {
        return;
    }

    let tmp = tempdir();
    let run_dir = tmp.path().join("run");
    let host_dir = tmp.path().join("host");
    let guid = Guid([0x93; 16]);
    let run_pool_dir = run_dir.join("pools").join(guid.to_hex());
    std::fs::create_dir_all(&run_pool_dir).unwrap();
    std::fs::create_dir_all(&host_dir).unwrap();

    // 1. Unreadable host_config_dir triggers LocalPoolAccessDenied.
    let mut no_perm = std::fs::metadata(&host_dir).unwrap().permissions();
    no_perm.set_mode(0o000);
    std::fs::set_permissions(&host_dir, no_perm).unwrap();
    let detected = detect_local_pool_access_denied(&run_dir, Some(&host_dir));
    let missing_err =
        match_pool_in_list_or_access_denied(&[], Some("demo2"), false, &run_dir, Some(&host_dir))
            .unwrap_err();

    // Build two synthetic pools to verify ambiguous/multi-pool errors are NOT overwritten.
    let p1 = KnownPool {
        pool_guid: Guid([0xaa; 16]),
        pool_name: "dup".into(),
        liveness: PoolLiveness::Stopped,
        runtime_meta: None,
        admin_sock: run_dir.join("a"),
        mon_sock: run_dir.join("am"),
        meta: None,
        config_seqno: 1,
        config_epoch: 1,
        locality: PoolLocality::Local,
        member_paths: BTreeMap::new(),
        config_replica_count: 1,
        config_redundancy_warning: None,
        rebuild_pending: false,
    };
    let p2 = KnownPool {
        pool_guid: Guid([0xab; 16]),
        ..p1.clone()
    };
    let dup_err = match_pool_in_list_or_access_denied(
        &[p1, p2],
        Some("dup"),
        false,
        &run_dir,
        Some(&host_dir),
    )
    .unwrap_err();

    let mut restore = std::fs::metadata(&host_dir).unwrap().permissions();
    restore.set_mode(0o755);
    std::fs::set_permissions(&host_dir, restore).unwrap();

    assert_eq!(detected.as_deref(), Some(host_dir.as_path()));
    assert!(
        missing_err
            .downcast_ref::<LocalPoolAccessDenied>()
            .is_some()
    );
    let msg = missing_err.to_string();
    assert!(msg.contains("ferraid-mon"), "got: {msg}");
    assert!(msg.contains("usermod -aG ferraid-mon"), "got: {msg}");
    assert!(
        dup_err.downcast_ref::<LocalPoolAccessDenied>().is_none(),
        "ambiguous match must not be masked by access-denied: {dup_err:#}"
    );

    // 2. Unreadable <run_dir>/pools/<guid> subdir also triggers detection.
    let mut no_perm_run = std::fs::metadata(&run_pool_dir).unwrap().permissions();
    no_perm_run.set_mode(0o000);
    std::fs::set_permissions(&run_pool_dir, no_perm_run).unwrap();
    let detected_run = detect_local_pool_access_denied(&run_dir, Some(&host_dir));
    let mut restore_run = std::fs::metadata(&run_pool_dir).unwrap().permissions();
    restore_run.set_mode(0o755);
    std::fs::set_permissions(&run_pool_dir, restore_run).unwrap();

    assert_eq!(detected_run.as_deref(), Some(run_pool_dir.as_path()));
}

#[test]
fn serve_until_stop_with_late_attach_wakes_attaches_and_prioritizes_stop() {
    use crate::admin::pool_admin::{AddOptions, add_data_disks_with_options};
    use ferraid_datapath::coordinator::TestRebuildGate;
    use ferraid_datapath::ublk::array_target::{
        MockUblkKernel, UblkRecoveryContext, attach_or_recover_vdevs_with_backend,
    };
    use std::os::fd::AsRawFd;
    use std::os::unix::io::FromRawFd;
    use std::sync::atomic::Ordering;

    let dir = tempdir();
    let host_dir = dir.path().join("host");
    let run_dir = dir.path().join("run");
    let sym_dir = dir.path().join("by-ferraid");
    std::fs::create_dir_all(&run_dir).unwrap();

    let (_d0, _p0, rep) = format_two_disk_pool(dir.path(), &host_dir, "pollpool", 16 << 20);
    let d1 = dir.path().join("d1.img");
    make_disk(&d1, 16 << 20);
    let scan = ScanConfig::only_dir(dir.path());
    let add_rep = add_data_disks_with_options(
        "pollpool",
        &scan,
        std::slice::from_ref(&d1),
        &AddOptions {
            host_config_dir: Some(host_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(add_rep.clearing_disks, 1);

    let gate = TestRebuildGate::new_with_steps(1);
    let mut opts = StartOptions::for_pool("pollpool");
    opts.host_config_dir = Some(host_dir);
    opts.scan = scan;
    opts.test_rebuild_gate = Some(gate.clone());

    let mock = MockUblkKernel::new();
    let ublk_path = ublk_json_path(&run_dir, rep.array_guid);
    let boot = coordinator::spawn_with_options(opts).unwrap();
    let outcome = boot.waiter.wait().unwrap();
    gate.wait_parked(1);
    let mut handle = attach_or_recover_vdevs_with_backend(
        boot,
        outcome,
        Some(UblkRecoveryContext {
            ublk_json_path: Some(ublk_path.clone()),
            symlink_base_dir: Some(sym_dir.clone()),
        }),
        mock.clone(),
    )
    .unwrap();
    assert_eq!(handle.vdevs().len(), 1);
    let peek = handle.coord().peek().clone();

    // Dedicated non-blocking eventfd standing in for `wake_fd` (isolates this
    // test from process-global signal state).
    let wake_raw = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    assert!(wake_raw >= 0);
    let wake_owned = unsafe { std::os::unix::io::OwnedFd::from_raw_fd(wake_raw) };
    let wake_fd = wake_owned.as_raw_fd();

    let stop_requested = Arc::new(AtomicBool::new(false));
    let stopping = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop_requested);
    let stopping_bg = Arc::clone(&stopping);

    let poll_thread = std::thread::spawn(move || {
        super::worker::serve_until_stop_with_late_attach(
            &mut handle,
            &stop_bg,
            &stopping_bg,
            wake_fd,
        );
        handle
    });

    // Release gate: ClearJob promotes `data-1` -> pushes LateAttachRequest ->
    // 2-fd poll wakes on `late_attach_fd`, attaches `data-1`, creates symlink,
    // and notifies coordinator via `CoordMsg::AddVdev`!
    gate.release();
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for serve_until_stop_with_late_attach to late-attach data-1"
        );
        if peek.snapshot().vdevs.len() == 2 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(sym_dir.join("pollpool").join("data-1").is_symlink());
    assert_eq!(mock.live_count(), 2);

    // Signal stop on `wake_fd` -> poll loop exits promptly and stop cleans up cleanly.
    stop_requested.store(true, Ordering::Release);
    let one: u64 = 1;
    let rc = unsafe { libc::write(wake_fd, (&raw const one).cast::<libc::c_void>(), 8) };
    assert_eq!(rc, 8);

    let handle = poll_thread.join().unwrap();
    assert_eq!(handle.vdevs().len(), 2);
    handle.stop().unwrap();
    assert_eq!(mock.total_device_count(), 0);
    assert!(!ublk_path.exists());
}

#[test]
fn serve_until_stop_with_late_attach_emits_clear_error_event_when_attach_fails() {
    use crate::admin::pool_admin::{AddOptions, add_data_disks_with_options};
    use ferraid_core::array::OpKind;
    use ferraid_datapath::coordinator::TestRebuildGate;
    use ferraid_datapath::ublk::array_target::{
        KernelUblkBackend, UblkRecoveryContext, attach_or_recover_vdevs_with_backend,
    };
    use ferraid_proto::status::{EventKind, Severity};
    use std::os::fd::AsRawFd;
    use std::os::unix::io::FromRawFd;
    use std::sync::atomic::Ordering;

    // Uses KernelUblkBackend's unprivileged `/dev/ublk-control` failure so
    // `attach_late_vdev` returns Err without spawning a real kernel ublk device.
    if is_root()
        || std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/ublk-control")
            .is_ok()
    {
        return;
    }

    let dir = tempdir();
    let host_dir = dir.path().join("host");
    let run_dir = dir.path().join("run");
    std::fs::create_dir_all(&run_dir).unwrap();

    let (_d0, _p0, rep) = format_two_disk_pool(dir.path(), &host_dir, "failattach", 16 << 20);
    let d1 = dir.path().join("d1.img");
    make_disk(&d1, 16 << 20);
    let scan = ScanConfig::only_dir(dir.path());
    let add_rep = add_data_disks_with_options(
        "failattach",
        &scan,
        std::slice::from_ref(&d1),
        &AddOptions {
            host_config_dir: Some(host_dir.clone()),
            run_dir: Some(run_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(add_rep.clearing_disks, 1);

    let gate = TestRebuildGate::new_with_steps(1);
    let mut opts = StartOptions::for_pool("failattach");
    opts.host_config_dir = Some(host_dir);
    opts.scan = scan;
    opts.test_rebuild_gate = Some(gate.clone());

    let ublk_path = ublk_json_path(&run_dir, rep.array_guid);
    let mut boot = coordinator::spawn_with_options(opts).unwrap();
    let outcome = boot.waiter.wait().unwrap();
    gate.wait_parked(1);
    // Defer initial boot attachment so `attach_or_recover_vdevs_with_backend`
    // succeeds with 0 initial vdevs, then late-attach of promoted `data-1` hits
    // KernelUblkBackend and fails cleanly.
    for v in &mut boot.vdevs {
        v.expose_at_boot = false;
    }
    let mut handle = attach_or_recover_vdevs_with_backend(
        boot,
        outcome,
        Some(UblkRecoveryContext {
            ublk_json_path: Some(ublk_path.clone()),
            symlink_base_dir: None,
        }),
        Arc::new(KernelUblkBackend),
    )
    .unwrap();
    assert_eq!(handle.vdevs().len(), 0);
    let peek = handle.coord().peek().clone();

    let wake_raw = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    assert!(wake_raw >= 0);
    let wake_owned = unsafe { std::os::unix::io::OwnedFd::from_raw_fd(wake_raw) };
    let wake_fd = wake_owned.as_raw_fd();

    let stop_requested = Arc::new(AtomicBool::new(false));
    let stopping = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop_requested);
    let stopping_bg = Arc::clone(&stopping);

    let poll_thread = std::thread::spawn(move || {
        super::worker::serve_until_stop_with_late_attach(
            &mut handle,
            &stop_bg,
            &stopping_bg,
            wake_fd,
        );
        handle
    });

    gate.release();
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut found_err_event = false;
    while Instant::now() < deadline {
        let (events, _, _) = peek.events(None, None);
        if events.iter().any(|ev| {
            ev.severity == Severity::Error
                && matches!(
                    &ev.kind,
                    EventKind::JobFinished {
                        op: OpKind::Clear,
                        disk: Some(disk),
                        guid: None,
                        error: Some(err),
                        aborted: false,
                    } if disk == "data-1" && err.contains("ublk late-attach failed")
                )
        }) {
            found_err_event = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        found_err_event,
        "serve_until_stop_with_late_attach must emit Error JobFinished(Clear) when attach_late_vdev fails"
    );

    stop_requested.store(true, Ordering::Release);
    let one: u64 = 1;
    let rc = unsafe { libc::write(wake_fd, (&raw const one).cast::<libc::c_void>(), 8) };
    assert_eq!(rc, 8);

    let handle = poll_thread.join().unwrap();
    assert_eq!(handle.vdevs().len(), 0);
    handle.stop().unwrap();
    assert!(!ublk_path.exists());
}

#[test]
fn cmd_up_with_outcome_handles_systemctl_exit_zero_exit_five_and_spawn_error() {
    use super::client::cmd_up_with_outcome_and_runner;
    use std::os::unix::process::ExitStatusExt;
    use std::process::ExitStatus;

    let run_dir_guard = short_tempdir();
    let run_dir = run_dir_guard.path().to_path_buf();
    let dir = tempdir();
    let local_host = dir.path().join("local_host");
    std::fs::create_dir_all(&local_host).unwrap();

    let guid = Guid([0x7a; 16]);
    seed_external_host_pool(&local_host, "upunit", guid);
    let expected_unit = format!("ferraid@{}.service", guid.to_hex());

    let make_cfg = || {
        let mut cfg = PoolServiceConfig::for_pool("upunit");
        cfg.run_dir = Some(run_dir.clone());
        cfg.host_config_dir = Some(local_host.clone());
        cfg
    };

    // 1. Exit 0 -> invokes `on_starting` and returns structured UpOutcome.
    let mut seen_starting: Option<(String, String)> = None;
    let mut seen_unit: Option<String> = None;
    let outcome = cmd_up_with_outcome_and_runner(
        make_cfg(),
        |unit, pool| seen_starting = Some((unit.to_string(), pool.to_string())),
        |unit| {
            seen_unit = Some(unit.to_string());
            Ok(ExitStatus::from_raw(0))
        },
    )
    .unwrap();
    assert_eq!(
        seen_starting,
        Some((expected_unit.clone(), "upunit".into()))
    );
    assert_eq!(seen_unit.as_deref(), Some(expected_unit.as_str()));
    assert_eq!(
        outcome,
        UpOutcome {
            pool: "upunit".into(),
            array_guid: guid,
            unit: expected_unit.clone(),
        }
    );

    // 2. Exit 5 (UNIT_NOT_FOUND) -> actionable unit-not-installed remediation.
    let err_5 =
        cmd_up_with_outcome_and_runner(make_cfg(), |_, _| {}, |_| Ok(ExitStatus::from_raw(5 << 8)))
            .unwrap_err();
    let msg_5 = format!("{err_5:#}");
    assert!(
        msg_5.contains("exit code 5")
            && msg_5.contains("unit not installed")
            && msg_5.contains("packaging/systemd/ferraid@.service")
            && msg_5.contains("ferraid up --foreground upunit"),
        "unexpected exit-5 error: {msg_5}"
    );

    // 3. Non-5 non-zero exit -> reports systemctl start failure status.
    let err_1 =
        cmd_up_with_outcome_and_runner(make_cfg(), |_, _| {}, |_| Ok(ExitStatus::from_raw(1 << 8)))
            .unwrap_err();
    let msg_1 = format!("{err_1:#}");
    assert!(
        msg_1.contains(&expected_unit)
            && msg_1.contains("failed with")
            && !msg_1.contains("exit code 5"),
        "unexpected exit-1 error: {msg_1}"
    );

    // 4. Spawn error -> wraps with `--foreground` guidance.
    let err_spawn = cmd_up_with_outcome_and_runner(
        make_cfg(),
        |_, _| {},
        |_| {
            Err(anyhow::Error::from(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "systemctl not found",
            )))
        },
    )
    .unwrap_err();
    let msg_spawn = format!("{err_spawn:#}");
    assert!(
        msg_spawn.contains(&expected_unit)
            && msg_spawn.contains("use --foreground without systemd"),
        "unexpected spawn error: {msg_spawn}"
    );
}

#[test]
fn watchdog_guard_spawn_stops_cleanly_without_notify_socket() {
    use super::watchdog::WatchdogGuard;

    let tmp = short_tempdir();
    let host_dir = tmp.path().join("var");
    let (_d0, _p0, _) = format_two_disk_pool(tmp.path(), &host_dir, "wdspawn", 16 << 20);

    let mut opts = StartOptions::for_pool("wdspawn");
    opts.host_config_dir = Some(host_dir);
    opts.scan = ScanConfig::only_dir(tmp.path());
    let boot = coordinator::spawn_with_options(opts).unwrap();
    boot.waiter.wait().unwrap();

    let guard = WatchdogGuard::spawn(boot.handle.clone(), Duration::from_millis(40));
    std::thread::sleep(Duration::from_millis(90));
    let t0 = Instant::now();
    guard.stop();
    assert!(t0.elapsed() < Duration::from_secs(1));

    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();
}

#[test]
fn pool_ipc_handler_serves_telemetry_history_and_maps_coord_rpc_errors() {
    use ferraid_proto::telemetry::{ArrayLiveTotals, MetricsSample};

    let dir = tempdir();
    let host_dir = dir.path().join("var");
    let (_d0, _p0, _) = format_two_disk_pool(dir.path(), &host_dir, "thhandler", 16 << 20);

    let mut opts = StartOptions::for_pool("thhandler");
    opts.host_config_dir = Some(host_dir);
    opts.scan = ScanConfig::only_dir(dir.path());
    let boot = coordinator::spawn_with_options(opts).unwrap();
    boot.waiter.wait().unwrap();

    for i in 1..=3u64 {
        boot.peek.push_telemetry_sample(MetricsSample {
            uptime_ms: i * 1_000,
            dirty_regions: i,
            array_totals: ArrayLiveTotals {
                guest_read_iops: i * 5,
                ..Default::default()
            },
            disk_rates: Vec::new(),
            vdev_rates: Vec::new(),
        });
    }

    let handler = PoolIpcHandler {
        coord: boot.handle.clone(),
        peek: boot.peek.clone(),
        stop_requested: Arc::new(AtomicBool::new(false)),
        stopping: Arc::new(AtomicBool::new(false)),
    };

    // 1. TelemetryHistory served on both Observer and Admin sockets with filtering.
    for role in [SocketRole::Observer, SocketRole::Admin] {
        match handler.handle(
            role,
            RpcRequest::TelemetryHistory {
                since_uptime_ms: Some(1_000),
                limit: Some(2),
            },
        ) {
            HandlerAction::Reply(RpcResponse::TelemetryHistory { boot_id, samples }) => {
                assert_eq!(boot_id, boot.boot_id);
                assert_eq!(samples.len(), 2);
                assert_eq!(samples[0].uptime_ms, 2_000);
                assert_eq!(samples[1].uptime_ms, 3_000);
            }
            _ => panic!("expected TelemetryHistory reply for role {role:?}"),
        }
    }

    // 2. map_coord_rpc_err(CoordRpcError::Error) via unknown disk in PreviewPlan.
    match handler.handle(
        SocketRole::Admin,
        RpcRequest::PreviewPlan {
            action: PlanAction::DiskFail {
                disk: "no-such-disk".into(),
            },
        },
    ) {
        HandlerAction::Reply(RpcResponse::Error { code, message }) => {
            assert_eq!(code, RpcErrorCode::NotFound);
            assert!(message.contains("no-such-disk"), "got: {message}");
        }
        HandlerAction::Reply(other) => panic!("expected Error(NotFound), got {other:?}"),
        _ => panic!("expected Reply action"),
    }

    // 3. map_coord_rpc_err(CoordRpcError::Conflict) via stale Execute CAS.
    match handler.handle(
        SocketRole::Admin,
        RpcRequest::Execute {
            action: PlanAction::DiskFail {
                disk: "data-0".into(),
            },
            expected_fingerprint: "stale-fingerprint".into(),
            expected_seqno: 999,
            confirm: ConfirmFlags::default(),
        },
    ) {
        HandlerAction::Reply(RpcResponse::Conflict(ConflictReason::StalePlan { .. })) => {}
        HandlerAction::Reply(other) => panic!("expected Conflict(StalePlan), got {other:?}"),
        _ => panic!("expected Reply action"),
    }

    boot.handle.settle().unwrap();
    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();
}

#[test]
fn pool_service_handles_corrupt_local_config_ondisk_fallback_and_post_open_name_drift() {
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
    use ferraid_core::meta::{PoolGuid, PoolName};
    use ferraid_datapath::disk::member_format::find_member_gpt_layout;
    use ferraid_datapath::disk::select::PoolSelectError;

    let dir = tempdir();
    let run_dir = dir.path().join("run");
    let host_dir = dir.path().join("host");
    std::fs::create_dir_all(&run_dir).unwrap();
    std::fs::create_dir_all(&host_dir).unwrap();

    let (d0, p0, rep) = format_two_disk_pool(dir.path(), &host_dir, "oldname", 16 << 20);
    let scan = ScanConfig::only_dir(dir.path());
    let cfg_path = host_config_path_for_pool(Some(&host_dir), rep.array_guid);
    let orig_host_bytes = std::fs::read(&cfg_path).unwrap();

    // 1. Corrupt local config.img while on-disk P2 replicas remain intact ->
    //    check_local_pool_locality(PoolLocality::LocalCorrupt) fails with PoolSelectError::Corrupt.
    std::fs::write(&cfg_path, vec![0xFFu8; orig_host_bytes.len()]).unwrap();
    let mut corrupt_cfg = PoolServiceConfig::for_pool("oldname");
    corrupt_cfg.run_dir = Some(run_dir.clone());
    corrupt_cfg.host_config_dir = Some(host_dir.clone());
    corrupt_cfg.scan = scan.clone();
    let err_run = PoolService::run(corrupt_cfg.clone()).unwrap_err();
    assert!(
        matches!(
            err_run.downcast_ref::<PoolSelectError>(),
            Some(PoolSelectError::Corrupt(msg))
                if msg.contains("corrupt or empty local config.img")
                    && msg.contains("ferraid pool import --force oldname")
        ),
        "expected PoolSelectError::Corrupt from PoolService::run, got: {err_run:#}"
    );
    let err_up =
        cmd_up_with_outcome(corrupt_cfg, |_, _| panic!("systemctl must not run")).unwrap_err();
    assert!(
        matches!(
            err_up.downcast_ref::<PoolSelectError>(),
            Some(PoolSelectError::Corrupt(_))
        ),
        "expected PoolSelectError::Corrupt from cmd_up_with_outcome, got: {err_up:#}"
    );

    // Restore valid seqno-1 host config.img ("oldname"), then advance ONLY the
    // on-disk P2 replicas to seqno 2 ("newname").
    std::fs::write(&cfg_path, &orig_host_bytes).unwrap();
    {
        let open_p2 = |path: &Path| {
            let lay = find_member_gpt_layout(path).unwrap().unwrap();
            let dev = FileDev::open(path, true)
                .unwrap()
                .slice(lay.meta_start.unwrap(), lay.meta_len.unwrap())
                .unwrap();
            (dev, ReplicaId::Disk(lay.meta_part_uuid.unwrap()))
        };
        let pool_guid = PoolGuid::try_from(rep.array_guid).unwrap();
        let (mut mirror, _) = smol::block_on(ConfigMirror::<FileDev>::assemble(
            vec![open_p2(&d0), open_p2(&p0)],
            Some(&pool_guid),
        ))
        .unwrap();
        let seq = smol::block_on(mirror.update(|m| {
            m.array_name = PoolName::new("newname").unwrap();
        }))
        .unwrap();
        assert_eq!(seq, 2);
    }

    // 2. Querying "newname" misses stale host config.img and resolves through the
    //    on-disk fallback path (discover_all_pools -> PoolLocality::Local), then
    //    fails cleanly on our held PoolLockGuard before touching ublk.
    {
        let _held = PoolLockGuard::acquire(&pool_lock_path(&run_dir, rep.array_guid)).unwrap();
        let mut fallback_cfg = PoolServiceConfig::for_pool("newname");
        fallback_cfg.run_dir = Some(run_dir.clone());
        fallback_cfg.host_config_dir = Some(host_dir.clone());
        fallback_cfg.scan = scan.clone();
        let err_lock = PoolService::run(fallback_cfg).unwrap_err();
        assert!(
            err_lock.downcast_ref::<PoolLockedError>().is_some(),
            "expected PoolLockedError after on-disk fallback resolution, got: {err_lock:#}"
        );
    }

    // 3. Querying stale host name "oldname" passes pre-open host lookup, boots
    //    coordinator which wins with on-disk seqno-2 name "newname", and aborts
    //    cleanly in post-open selector verification (`abort_boot`).
    let mut drift_cfg = PoolServiceConfig::for_pool("oldname");
    drift_cfg.run_dir = Some(run_dir);
    drift_cfg.host_config_dir = Some(host_dir);
    drift_cfg.scan = scan;
    let err_drift = PoolService::run(drift_cfg).unwrap_err();
    assert!(
        format!("{err_drift:#}")
            .contains("the given devices belong to pool 'newname', not 'oldname'"),
        "expected post-open name drift abort, got: {err_drift:#}"
    );
}

#[test]
fn down_pool_reports_lock_probe_failed_and_lock_wait_io_error_when_lock_path_is_dir() {
    use ferraid_proto::rpc::{ArrayEvent, WireRequest, WireResponse};
    use ferraid_proto::status::{EventKind, Severity};
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixListener;

    let tmp = short_tempdir();
    let run_dir = tmp.path().join("run");
    let host_dir = tmp.path().join("pools");
    std::fs::create_dir_all(&run_dir).unwrap();
    let guid = Guid([0x7b; 16]);
    seed_external_host_pool(&host_dir, "lockdir", guid);
    write_test_runtime_meta(&run_dir, guid, "lockdir", std::process::id());
    let admin_sock = admin_sock_path(&run_dir, guid);
    let lock_path = pool_lock_path(&run_dir, guid);

    // Place a directory at `pool.lock` so `PoolLockGuard::acquire` fails with EISDIR
    // (non-PoolLockedError).
    std::fs::create_dir_all(&lock_path).unwrap();

    // 1. Socket disconnects before StopPhaseKind::Complete -> verify_stop_disconnect
    //    returns StopOutcomeUnknown::LockProbeFailed.
    let _ = std::fs::remove_file(&admin_sock);
    let listener = UnixListener::bind(&admin_sock).unwrap();
    let sock_bg = admin_sock.clone();
    let mock_disc = std::thread::spawn(move || {
        for _ in 0..3 {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let wire: WireRequest = serde_json::from_str(line.trim_end()).unwrap();
            let resp = match wire.req {
                RpcRequest::Ping => RpcResponse::Pong,
                RpcRequest::Events { .. } => RpcResponse::Events {
                    events: Vec::new(),
                    latest_seq: 1,
                    missed: 0,
                    boot_id: 1,
                },
                RpcRequest::Stop { .. } => RpcResponse::Accepted { job: None },
                other => panic!("unexpected req: {other:?}"),
            };
            let mut out = serde_json::to_vec(&WireResponse::new(wire.id, resp)).unwrap();
            out.push(b'\n');
            let mut writer = stream;
            writer.write_all(&out).unwrap();
            writer.flush().unwrap();
        }
        let (stream, _) = listener.accept().unwrap();
        drop(stream);
        drop(listener);
        let _ = std::fs::remove_file(&sock_bg);
    });

    let err_probe = down_pool(
        "lockdir",
        false,
        2,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    mock_disc.join().unwrap();
    assert!(
        matches!(
            err_probe.downcast_ref::<StopOutcomeUnknown>(),
            Some(StopOutcomeUnknown::LockProbeFailed { pool_name, .. }) if pool_name == "lockdir"
        ),
        "expected StopOutcomeUnknown::LockProbeFailed, got: {err_probe:#}"
    );

    // 2. StopPhaseKind::Complete witnessed while `pool.lock` is an unopenable directory ->
    //    wait_for_pool_lock_release propagates the non-PoolLockedError failure.
    let srv = ipc::serve_fn(&admin_sock, |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Stop { .. } => RpcResponse::Accepted { job: None },
        RpcRequest::Events {
            since_seq: None, ..
        } => RpcResponse::Events {
            events: Vec::new(),
            latest_seq: 1,
            missed: 0,
            boot_id: 1,
        },
        RpcRequest::Events { .. } => RpcResponse::Events {
            events: vec![ArrayEvent {
                seq: 2,
                boot_id: 1,
                timestamp_unix_ms: 1_700_000_000_000,
                uptime_ms: 100,
                severity: Severity::Info,
                kind: EventKind::StopPhase {
                    phase: StopPhaseKind::Complete,
                    detail: "done".into(),
                },
            }],
            latest_seq: 2,
            missed: 0,
            boot_id: 1,
        },
        _ => RpcResponse::Pong,
    })
    .unwrap();
    let err_wait = down_pool(
        "lockdir",
        false,
        2,
        Some(&run_dir),
        Some(&host_dir),
        None,
        |_, _| {},
    )
    .unwrap_err();
    srv.shutdown().unwrap();
    assert!(
        err_wait.downcast_ref::<PoolLockedError>().is_none(),
        "expected non-PoolLockedError I/O failure from wait_for_pool_lock_release, got: {err_wait:#}"
    );
}

#[test]
fn probe_pool_liveness_and_discovery_handle_unreachable_variants_sync_checkpoints_and_seqno_merge()
{
    use crate::control::ipc::RpcClientError;
    use ferraid_core::checkpoints::{TaskCheckpoint, TaskCheckpoints, TaskKind};
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, DEFAULT_IO_ALIGN, MemberMeta, PayloadPartUuid, PoolGuid,
        PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use ferraid_datapath::disk::checkpoints::{checkpoints_path, write_checkpoints};
    use ferraid_datapath::disk::host_config::{create_or_ensure_config_img, host_config_path};
    use std::os::unix::fs::PermissionsExt;

    let tmp = short_tempdir();
    let run_dir = tmp.path().join("run");
    let host_dir = tmp.path().join("host");
    std::fs::create_dir_all(&run_dir).unwrap();
    std::fs::create_dir_all(&host_dir).unwrap();

    // 1. probe_pool_liveness classifies Rpc Error, Conflict, and unexpected response variants
    //    as PoolLiveness::Unreachable (and PoolLiveness::clone preserves every variant).
    let admin = tmp.path().join("probe_admin.sock");
    let mon = tmp.path().join("probe_mon.sock");

    let srv_err = ipc::serve_fn(&admin, |_| RpcResponse::Error {
        code: RpcErrorCode::Internal,
        message: "ping boom".into(),
    })
    .unwrap();
    let live_err = probe_pool_liveness(&admin, &mon);
    assert!(live_err.is_unreachable());
    assert!(matches!(
        live_err.clone(),
        PoolLiveness::Unreachable(RpcClientError::Rpc {
            code: RpcErrorCode::Internal,
            message,
        }) if message == "ping boom"
    ));
    srv_err.shutdown().unwrap();

    let srv_conf = ipc::serve_fn(&admin, |_| {
        RpcResponse::Conflict(ConflictReason::PoolLocked {
            holder_pid: Some(77),
        })
    })
    .unwrap();
    let live_conf = probe_pool_liveness(&admin, &mon);
    assert!(live_conf.is_unreachable());
    assert!(matches!(
        live_conf.clone(),
        PoolLiveness::Unreachable(RpcClientError::Conflict(ConflictReason::PoolLocked {
            holder_pid: Some(77),
        }))
    ));
    srv_conf.shutdown().unwrap();

    let srv_other = ipc::serve_fn(&admin, |_| RpcResponse::Ok).unwrap();
    let live_other = probe_pool_liveness(&admin, &mon);
    assert!(live_other.is_unreachable());
    assert!(matches!(
        live_other.clone(),
        PoolLiveness::Unreachable(RpcClientError::Protocol(msg))
            if msg.contains("unexpected response to ping: ok")
    ));
    srv_other.shutdown().unwrap();

    // 2. require_live_pool(Unreachable) propagates unreachable error via resolve_live_pool_from.
    let unreach_pool = KnownPool {
        liveness: PoolLiveness::Unreachable(RpcClientError::Timeout),
        ..known("wedged", 0xaa, false)
    };
    for (q, auto) in [(Some("wedged"), false), (None, true)] {
        let err = resolve_live_pool_from(std::slice::from_ref(&unreach_pool), q, auto).unwrap_err();
        assert!(
            format!("{err:#}").contains("control socket is unreachable"),
            "got: {err:#}"
        );
        assert!(matches!(
            err.downcast_ref::<RpcClientError>(),
            Some(RpcClientError::Timeout)
        ));
    }

    // 3. discover_local_pools matches TaskKind::SyncParity -> MemberState::Syncing
    //    and TaskKind::ClearData -> MemberState::Clearing in checkpoints.state.
    let cp_host = tmp.path().join("cp_host");
    std::fs::create_dir_all(&cp_host).unwrap();
    let cp_guid = Guid([0x8a; 16]);
    let cp_pool_guid = PoolGuid::try_from(cp_guid).unwrap();
    seed_external_host_pool(&cp_host, "synccp", cp_guid);
    let cfg_path = host_config_path_for_pool(Some(&cp_host), cp_guid);
    let dev = FileDev::open_locked(&cfg_path).unwrap();
    let (mut mirror, _) = smol::block_on(ConfigMirror::<FileDev>::assemble(
        vec![(dev, ReplicaId::Host(0))],
        Some(&cp_pool_guid),
    ))
    .unwrap();
    let d0_pu = mirror.current().members[0].part_uuid;
    let p0_pu = mirror.current().members[1].part_uuid;
    let cp_file = checkpoints_path(&cp_host, &cp_guid.to_hex());

    // Stale SyncParity checkpoint when parity-0 is Ok -> rebuild_pending == false.
    write_checkpoints(
        &cp_file,
        &TaskCheckpoints::single(
            cp_pool_guid,
            TaskCheckpoint {
                task_kind: TaskKind::SyncParity,
                clean_pause: true,
                phase: 0,
                old_part_uuid: p0_pu,
                new_part_uuid: p0_pu,
                new_meta_part_uuid: None,
                new_intent_part_uuid: None,
                cursor_bytes: 0,
                parity_epoch: 0,
            },
        ),
    )
    .unwrap();
    let discovered = discover_local_pools(&run_dir, Some(&cp_host));
    assert_eq!(discovered.len(), 1);
    assert!(!discovered[0].rebuild_pending);

    // Matching SyncParity checkpoint with parity-0 in Syncing -> rebuild_pending == true.
    smol::block_on(mirror.update(|m| {
        m.members[1].state = MemberState::Syncing;
    }))
    .unwrap();
    let discovered = discover_local_pools(&run_dir, Some(&cp_host));
    assert!(discovered[0].rebuild_pending);

    // Stale ClearData checkpoint when data-1 is Ok (and parity-0 restored Ok) -> false;
    // matching ClearData checkpoint when data-1 is Clearing (while data-0 stays Ok) -> true.
    let d1_pu = PayloadPartUuid::try_from(Guid([0x9f; 16])).unwrap();
    smol::block_on(mirror.update(|m| {
        m.members[1].state = MemberState::Ok;
        m.members.push(MemberMeta::new_data(
            d1_pu,
            DataSlot::new(1).unwrap(),
            MemberState::Ok,
            1 << 20,
            None,
        ));
    }))
    .unwrap();
    let _ = d0_pu;
    write_checkpoints(
        &cp_file,
        &TaskCheckpoints::single(
            cp_pool_guid,
            TaskCheckpoint {
                task_kind: TaskKind::ClearData,
                clean_pause: false,
                phase: 0,
                old_part_uuid: d1_pu,
                new_part_uuid: d1_pu,
                new_meta_part_uuid: None,
                new_intent_part_uuid: None,
                cursor_bytes: 0,
                parity_epoch: 0,
            },
        ),
    )
    .unwrap();
    assert!(!discover_local_pools(&run_dir, Some(&cp_host))[0].rebuild_pending);
    smol::block_on(mirror.update(|m| {
        m.members[2].state = MemberState::Clearing;
    }))
    .unwrap();
    assert!(discover_local_pools(&run_dir, Some(&cp_host))[0].rebuild_pending);
    drop(mirror);

    // 4. Duplicate host_dir subdirs for the same pool GUID pick the higher (seqno, epoch)
    //    regardless of lexicographical directory order.
    let merge_host = tmp.path().join("merge_host");
    std::fs::create_dir_all(&merge_host).unwrap();
    let write_host_variant = |subdir: &str, guid: Guid, name: &str, bump_to_seq2: bool| {
        let cfg = host_config_path(&merge_host.join(subdir));
        create_or_ensure_config_img(&cfg).unwrap();
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::Host,
            array_guid: PoolGuid::try_from(guid).unwrap(),
            array_name: PoolName::new("initial").unwrap(),
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    PayloadPartUuid::try_from(Guid([guid.0[0].wrapping_add(1); 16])).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    None,
                ),
                MemberMeta::new_parity(
                    PayloadPartUuid::try_from(Guid([guid.0[0].wrapping_add(2); 16])).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    1 << 20,
                    0,
                    None,
                    None,
                ),
            ],
        };
        let dev = FileDev::open_locked(&cfg).unwrap();
        let mut m = smol::block_on(ConfigMirror::<FileDev>::format(
            vec![(dev, ReplicaId::Host(0))],
            meta,
        ))
        .unwrap();
        if bump_to_seq2 {
            smol::block_on(m.update(|doc| {
                doc.array_name = PoolName::new(name).unwrap();
            }))
            .unwrap();
        }
    };
    let g_asc = Guid([0x8b; 16]);
    write_host_variant("aaa_old", g_asc, "initial", false);
    write_host_variant("zzz_new", g_asc, "upgraded", true);
    let g_desc = Guid([0x8c; 16]);
    write_host_variant("baa_new", g_desc, "keptwinner", true);
    write_host_variant("bzz_old", g_desc, "initial", false);

    let merged = discover_local_pools(&run_dir, Some(&merge_host));
    let p_asc = merged.iter().find(|p| p.pool_guid == g_asc).unwrap();
    assert_eq!(p_asc.pool_name, "upgraded");
    assert_eq!(p_asc.config_seqno, 2);
    let p_desc = merged.iter().find(|p| p.pool_guid == g_desc).unwrap();
    assert_eq!(p_desc.pool_name, "keptwinner");
    assert_eq!(p_desc.config_seqno, 2);

    // 5. Execute-only (0o111) runtime subdir without meta.json triggers `fs::read_dir`
    //    PermissionDenied detection and surfaces `LocalPoolAccessDenied` from `resolve_live_pool`.
    if !is_root() {
        let perm_run = tmp.path().join("perm_run");
        let perm_host = tmp.path().join("perm_host");
        let perm_sub = perm_run.join("pools").join(Guid([0x8d; 16]).to_hex());
        std::fs::create_dir_all(&perm_sub).unwrap();
        std::fs::create_dir_all(&perm_host).unwrap();

        struct RestoreDirMode(PathBuf);
        impl Drop for RestoreDirMode {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
            }
        }
        let _restore = RestoreDirMode(perm_sub.clone());
        std::fs::set_permissions(&perm_sub, std::fs::Permissions::from_mode(0o111)).unwrap();

        assert_eq!(
            detect_local_pool_access_denied(&perm_run, Some(&perm_host)).as_deref(),
            Some(perm_sub.as_path())
        );
        let err_named =
            resolve_live_pool(Some("ghost"), false, &perm_run, Some(&perm_host)).unwrap_err();
        assert!(
            matches!(
                err_named.downcast_ref::<LocalPoolAccessDenied>(),
                Some(LocalPoolAccessDenied { path, query: Some(q) })
                    if path == &perm_sub && q == "ghost"
            ),
            "expected LocalPoolAccessDenied for named query, got: {err_named:#}"
        );
        let err_auto = resolve_live_pool(None, true, &perm_run, Some(&perm_host)).unwrap_err();
        assert!(
            matches!(
                err_auto.downcast_ref::<LocalPoolAccessDenied>(),
                Some(LocalPoolAccessDenied { path, query: None }) if path == &perm_sub
            ),
            "expected LocalPoolAccessDenied for auto query, got: {err_auto:#}"
        );
    }
}

#[test]
fn check_vdev_holders_conflict_formats_held_vdevs_and_skips_empty_paths() {
    let vdevs = [
        ("data-0", ""),
        ("data-1", "/dev/ublkb1"),
        ("data-2", "/dev/ublkb2"),
    ];

    assert!(check_vdev_holders_conflict(&vdevs, |_| Vec::new()).is_none());

    let msg = check_vdev_holders_conflict(&vdevs, |p| match p.to_str() {
        Some("/dev/ublkb1") => vec!["dm-0".into()],
        Some("/dev/ublkb2") => vec!["dm-1".into(), "md0".into()],
        _ => panic!("empty bdev_path must be skipped, got {}", p.display()),
    })
    .expect("held vdevs must produce conflict message");
    assert!(msg.contains("data-1 (dm-0)"), "got: {msg}");
    assert!(msg.contains("data-2 (dm-1, md0)"), "got: {msg}");
    assert!(msg.contains("LUKS/LVM"), "got: {msg}");
    assert!(msg.contains("--force"), "got: {msg}");
}

#[test]
fn format_systemctl_start_error_gives_actionable_hint_on_exit_code_5() {
    let pool_guid = PoolGuid::try_from(Guid([0x11; 16])).unwrap();
    let unit = format!("ferraid@{}.service", pool_guid.to_hex());
    let missing = format_systemctl_start_error(&unit, "tank", pool_guid, Some(5), "exit status: 5");
    assert!(missing.contains(&unit), "got: {missing}");
    assert!(missing.contains("exit code 5"), "got: {missing}");
    assert!(!missing.contains("sudo ferraid"), "got: {missing}");
    assert!(
        missing.contains("packaging/systemd/ferraid@.service"),
        "got: {missing}"
    );
    assert!(missing.contains("udev/tmpfiles"), "got: {missing}");
    assert!(
        missing.contains("ferraid up --foreground tank"),
        "got: {missing}"
    );
    assert!(
        missing.contains(&format!("ferraid serve {}", pool_guid.to_hex())),
        "got: {missing}"
    );

    let generic = format_systemctl_start_error(&unit, "tank", pool_guid, Some(1), "exit status: 1");
    assert_eq!(
        generic,
        format!("`systemctl start {unit}` failed with exit status: 1")
    );

    let signal = format_systemctl_start_error(&unit, "tank", pool_guid, None, "signal: 9");
    assert_eq!(
        signal,
        format!("`systemctl start {unit}` failed with signal: 9")
    );
}
