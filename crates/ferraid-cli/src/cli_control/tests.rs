use super::events::cmd_events_follow_with_polls;
use super::jobs::classify_completed_job;
use super::status::{
    WatchSample, build_pool_summary, cmd_top_with_io, ensure_scan_disks_root_with_flag,
    run_watch_plain_with_io, run_watch_plain_with_polls,
};
use super::*;
use crate::render::{ColorMode, PoolHealthBadge};
use crate::test_support::{
    MockUdsPool, make_disk, sample_status_info, sample_status_with_metrics, short_tempdir, tempdir,
    with_recent_jobs, write_test_runtime_meta,
};
use ferraid_control::admin::pool_create::{CreateOptions, DataInitMode, format_pool_with_options};
use ferraid_control::control::errors::ExitClass;
use ferraid_control::control::ipc::EventsReply;
use ferraid_control::control::pool_service::KnownPool;
use ferraid_core::array::OpKind;
use ferraid_core::meta::{ConfigPlacement, MemberState};
use ferraid_datapath::disk::select::PoolLocality;
use ferraid_proto::rpc::JobAction;
use ferraid_proto::rpc::{RpcRequest, RpcResponse};
use ferraid_proto::status::ArrayState;
use std::sync::{Arc, Mutex};

#[test]
fn offline_status_shows_foreign_gpt_and_local_external_warning() {
    let dir = tempdir();
    let scan_dir = dir.path().join("devs");
    let orig_host = dir.path().join("orig_host");
    let local_host = dir.path().join("local_host");
    let run_dir = dir.path().join("run");
    std::fs::create_dir_all(&scan_dir).unwrap();
    std::fs::create_dir_all(&local_host).unwrap();
    std::fs::create_dir_all(&run_dir).unwrap();

    let pm_d0 = scan_dir.join("pm_d0.img");
    let pm_p0 = scan_dir.join("pm_p0.img");
    make_disk(&pm_d0, 20 << 20);
    make_disk(&pm_p0, 20 << 20);
    format_pool_with_options(
        "foreign_pm",
        std::slice::from_ref(&pm_d0),
        std::slice::from_ref(&pm_p0),
        4096,
        64 << 10,
        &CreateOptions {
            config_placement: ConfigPlacement::All,
            data_init: DataInitMode::Fresh,
            host_config_dirs: vec![orig_host],
            ..Default::default()
        },
    )
    .unwrap();

    let off_d0 = dir.path().join("off_d0.img");
    let off_p0 = dir.path().join("off_p0.img");
    make_disk(&off_d0, 20 << 20);
    make_disk(&off_p0, 20 << 20);
    format_pool_with_options(
        "local_off",
        std::slice::from_ref(&off_d0),
        std::slice::from_ref(&off_p0),
        4096,
        64 << 10,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Fresh,
            host_config_dirs: vec![local_host.clone()],
            ..Default::default()
        },
    )
    .unwrap();

    let text = render_status_offline_for_test(
        Some(scan_dir),
        Some(run_dir),
        std::slice::from_ref(&local_host),
    )
    .unwrap();
    assert!(text.contains("pool foreign_pm"), "got:\n{text}");
    assert!(
        text.contains("placement: all   locality: FOREIGN (not imported)"),
        "got:\n{text}"
    );
    assert!(
        text.contains("ferraid pool import foreign_pm"),
        "got:\n{text}"
    );
    assert!(text.contains("pool local_off"), "got:\n{text}");
    assert!(
        text.contains("placement: host   locality: local"),
        "got:\n{text}"
    );
    assert!(text.contains("SingleConfigCopy"), "got:\n{text}");
    assert!(text.contains("epoch=0"), "got:\n{text}");
}

#[test]
fn status_json_and_down_mounted_vdevs_exit_codes_0_2_3() {
    use ferraid_core::meta::Guid;
    use ferraid_proto::rpc::{ConflictReason, VdevMount};
    use std::sync::{Arc, Mutex};

    let run_dir_guard = short_tempdir();
    let run_dir = run_dir_guard.path().to_path_buf();
    let dir = tempdir();
    let var_dir = dir.path().join("var");
    std::fs::create_dir_all(&var_dir).unwrap();

    let guid = Guid([0x77; 16]);
    let (sock, _) = write_test_runtime_meta(&run_dir, guid, "mockpool");

    let state_slot = Arc::new(Mutex::new(ArrayState::Healthy));
    let state_bg = Arc::clone(&state_slot);
    let server = ipc::serve_fn(&sock, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Status => {
            let mut info = sample_status_info("mockpool", guid);
            info.status.state = *state_bg.lock().unwrap();
            RpcResponse::Status(info)
        }
        RpcRequest::Stop { force: false, .. } => {
            RpcResponse::Conflict(ConflictReason::MountedVdevs {
                vdevs: vec![(
                    "data-0".into(),
                    vec![VdevMount {
                        mountpoint: "/mnt/my pool".into(),
                        fstype: "xfs".into(),
                        read_only: false,
                        source: "/dev/ublkb0".into(),
                    }],
                )],
            })
        }
        _ => RpcResponse::Ok,
    })
    .unwrap();

    // 1. Healthy -> exit 0 (using single-pool auto-selection + --json).
    let out0 = cmd_status(
        None,
        false,
        false,
        true,
        ColorMode::Never,
        None,
        Some(&run_dir),
        std::slice::from_ref(&var_dir),
    )
    .unwrap();
    assert_eq!(out0.exit_code(), 0);

    // 2. Degraded -> exit 2 (using >=4-char GUID prefix + --json).
    *state_slot.lock().unwrap() = ArrayState::Degraded;
    let out2 = cmd_status(
        Some("7777"),
        false,
        false,
        true,
        ColorMode::Never,
        None,
        Some(&run_dir),
        std::slice::from_ref(&var_dir),
    )
    .unwrap();
    assert_eq!(out2.exit_code(), 2);

    // 3. Mounted vdev on `down` without `--force` -> exit 3 (`CliExitError::conflict`).
    let down_err = cmd_down(
        "mockpool",
        false,
        30,
        Some(&run_dir),
        std::slice::from_ref(&var_dir),
        None,
        true,
        RenderStyle::PLAIN,
    )
    .unwrap_err();
    assert_eq!(
        ferraid_control::control::pool_service::classify_error_exit(&down_err),
        3
    );

    server.shutdown().unwrap();
}

#[test]
fn online_disk_fail_replace_reattach_json_execution() {
    use ferraid_core::meta::Guid;
    use ferraid_proto::rpc::ActionPlan;

    let run_dir_guard = short_tempdir();
    let run_dir = run_dir_guard.path().to_path_buf();
    let dir = tempdir();
    let var_dir = dir.path().join("var");
    std::fs::create_dir_all(&var_dir).unwrap();

    let guid = Guid([0x88; 16]);
    let (sock, _) = write_test_runtime_meta(&run_dir, guid, "jsonpool");

    let server = ipc::serve_fn(&sock, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::PreviewPlan { action } => RpcResponse::Plan(ActionPlan {
            summary: format!("plan {action:?}"),
            config_seqno: 1,
            target_fingerprint: "b".repeat(64),
            impacts: Vec::new(),
            required_confirmations: ConfirmFlags::default(),
        }),
        RpcRequest::Execute { .. } => RpcResponse::Ok,
        _ => RpcResponse::Ok,
    })
    .unwrap();

    let json_yes = PlanConfirmArgs {
        dry_run: false,
        yes: true,
        json: true,
        style: RenderStyle::PLAIN,
    };

    assert_eq!(
        cmd_disk_fail(
            "jsonpool",
            "data-0",
            json_yes,
            Some(&run_dir),
            std::slice::from_ref(&var_dir)
        )
        .unwrap()
        .exit_code(),
        ExitClass::Ok.code()
    );
    assert_eq!(
        cmd_disk_replace(
            "jsonpool",
            "data-0",
            Path::new("/dev/null"),
            true,
            false,
            json_yes,
            Some(&run_dir),
            std::slice::from_ref(&var_dir),
        )
        .unwrap()
        .exit_code(),
        ExitClass::Ok.code()
    );
    assert_eq!(
        cmd_disk_reattach(
            "jsonpool",
            "data-0",
            true,
            json_yes,
            Some(&run_dir),
            std::slice::from_ref(&var_dir),
        )
        .unwrap()
        .exit_code(),
        ExitClass::Ok.code()
    );

    assert_eq!(
        cmd_scrub(
            Some("jsonpool"),
            false,
            true,
            true,
            RenderStyle::PLAIN,
            Some(&run_dir),
            std::slice::from_ref(&var_dir),
        )
        .unwrap()
        .exit_code(),
        ExitClass::Ok.code()
    );
    assert_eq!(
        cmd_scrub(
            Some("jsonpool"),
            true,
            true,
            true,
            RenderStyle::PLAIN,
            Some(&run_dir),
            std::slice::from_ref(&var_dir),
        )
        .unwrap()
        .exit_code(),
        ExitClass::Ok.code()
    );
    assert_eq!(
        cmd_job_control(
            "jsonpool",
            OpKind::Scrub,
            JobAction::Cancel,
            RenderStyle::PLAIN,
            Some(&run_dir),
            std::slice::from_ref(&var_dir),
        )
        .unwrap()
        .exit_code(),
        ExitClass::Ok.code()
    );

    server.shutdown().unwrap();
}

#[test]
fn verify_json_wait_mode_preserves_exit_attention_on_mismatches() {
    use ferraid_core::array::{OpUnit, Progress, VerifyReport};
    use ferraid_core::meta::Guid;
    use ferraid_proto::status::{CompletedJob, JobOutcome, JobTerminalState};

    let run_dir_guard = short_tempdir();
    let run_dir = run_dir_guard.path().to_path_buf();
    let dir = tempdir();
    let var_dir = dir.path().join("var");
    std::fs::create_dir_all(&var_dir).unwrap();

    let guid = Guid([0x99; 16]);
    let (sock, _) = write_test_runtime_meta(&run_dir, guid, "vpool");

    let server = ipc::serve_fn(&sock, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Scrub { verify_only: true } => RpcResponse::Accepted {
            job: Some(OpKind::Verify),
        },
        RpcRequest::Status => RpcResponse::Status(with_recent_jobs(
            sample_status_info("vpool", guid),
            vec![CompletedJob {
                outcome: JobOutcome::Verify {
                    report: VerifyReport {
                        progress: Progress {
                            kind: OpKind::Verify,
                            unit: OpUnit::Granules,
                            cursor: 10,
                            total: 10,
                            done: true,
                        },
                        clean_granules: 8,
                        mismatched_granules: 2,
                        mismatches: Default::default(),
                        aborted: false,
                    },
                },
                terminal: JobTerminalState::Succeeded,
                duration_ms: 42,
                finished_at_unix_ms: 0,
            }],
        )),
        _ => RpcResponse::Ok,
    })
    .unwrap();

    let outcome = cmd_scrub(
        Some("vpool"),
        true,
        false,
        true,
        RenderStyle::PLAIN,
        Some(&run_dir),
        std::slice::from_ref(&var_dir),
    )
    .unwrap();
    assert_eq!(outcome.exit_code(), ExitClass::Attention.code());

    server.shutdown().unwrap();
}

#[test]
fn stopped_local_pool_exit_codes_and_scan_disks_root_gate() {
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, DEFAULT_IO_ALIGN, Guid, MemberMeta, PoolGuid,
        PoolName,
    };
    use std::collections::BTreeMap;

    // Root gating on `--scan-disks`.
    let non_root_err = ensure_scan_disks_root_with_flag(true, false).unwrap_err();
    assert!(format!("{non_root_err:#}").contains("--scan-disks requires root privileges"));
    assert!(ensure_scan_disks_root_with_flag(true, true).is_ok());
    assert!(ensure_scan_disks_root_with_flag(false, false).is_ok());

    let base_meta =
        |placement: ConfigPlacement, d0_st: MemberState, p0_st: MemberState| ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: placement,
            array_guid: PoolGuid::try_from(Guid([0x33; 16])).unwrap(),
            array_name: PoolName::new("tank").unwrap(),
            granule_size: 4096,
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    ferraid_core::meta::PayloadPartUuid::try_from(Guid([1; 16])).unwrap(),
                    ferraid_core::parity::DataSlot::new(0).unwrap(),
                    d0_st,
                    1 << 20,
                    (placement == ConfigPlacement::All).then(|| {
                        ferraid_core::meta::MetaPartUuid::try_from(Guid([11; 16])).unwrap()
                    }),
                ),
                MemberMeta::new_parity(
                    ferraid_core::meta::PayloadPartUuid::try_from(Guid([2; 16])).unwrap(),
                    ferraid_core::parity::ParityKind::P,
                    p0_st,
                    1 << 20,
                    0,
                    (placement != ConfigPlacement::Host).then(|| {
                        ferraid_core::meta::MetaPartUuid::try_from(Guid([22; 16])).unwrap()
                    }),
                    None,
                ),
            ],
            lineage: Vec::new(),
        };

    let make_kp = |meta: Option<ArrayMeta>, warn: Option<&str>, rebuild_pending: bool| KnownPool {
        pool_guid: Guid([0x33; 16]),
        pool_name: "tank".into(),
        is_live: false,
        runtime_meta: None,
        admin_sock: PathBuf::from("/run/ferraid/pools/33/admin.sock"),
        mon_sock: PathBuf::from("/run/ferraid/pools/33/mon.sock"),
        meta,
        config_seqno: 1,
        config_epoch: 0,
        locality: PoolLocality::Local,
        member_paths: BTreeMap::new(),
        config_replica_count: 0,
        config_redundancy_warning: warn.map(str::to_string),
        rebuild_pending,
    };

    // 1. Unreadable metadata -> ExitClass::Attention, Fail, "unreadable".
    let summary = build_pool_summary(&make_kp(None, None, false));
    assert_eq!(summary.exit_code, ExitClass::Attention);
    assert_eq!(summary.health_kind, PoolHealthBadge::Fail);
    assert_eq!(summary.health, "unreadable");

    // 2. Single failed member (failed <= parity) -> ExitClass::Attention, Warn, degraded.
    let summary = build_pool_summary(&make_kp(
        Some(base_meta(
            ConfigPlacement::All,
            MemberState::Failed,
            MemberState::Ok,
        )),
        None,
        false,
    ));
    assert_eq!(summary.exit_code, ExitClass::Attention);
    assert_eq!(summary.health_kind, PoolHealthBadge::Warn);
    assert_eq!(summary.health, "degraded (1 failed)");
    assert_eq!(summary.note, "ferraid up tank --allow-degraded");

    // 3. Two failed members (failed > parity) -> ExitClass::Attention, Fail, degraded.
    let summary = build_pool_summary(&make_kp(
        Some(base_meta(
            ConfigPlacement::All,
            MemberState::Failed,
            MemberState::Failed,
        )),
        None,
        false,
    ));
    assert_eq!(summary.exit_code, ExitClass::Attention);
    assert_eq!(summary.health_kind, PoolHealthBadge::Fail);
    assert_eq!(summary.health, "degraded (2 failed)");
    assert_eq!(summary.note, "ferraid up tank --allow-degraded");

    // 4. Pending replacement (failed member + rebuild.state) -> ExitClass::Attention, Warn, "rebuild pending".
    let m_repl = base_meta(ConfigPlacement::All, MemberState::Failed, MemberState::Ok);
    let summary = build_pool_summary(&make_kp(Some(m_repl), None, true));
    assert_eq!(summary.exit_code, ExitClass::Attention);
    assert_eq!(summary.health_kind, PoolHealthBadge::Warn);
    assert_eq!(summary.health, "rebuild pending");

    // 5. Host placement with config redundancy warning -> ExitClass::Attention, Warn, "stopped (warn)".
    let summary = build_pool_summary(&make_kp(
        Some(base_meta(
            ConfigPlacement::Host,
            MemberState::Ok,
            MemberState::Ok,
        )),
        Some("SingleConfigCopy"),
        false,
    ));
    assert_eq!(summary.exit_code, ExitClass::Attention);
    assert_eq!(summary.health_kind, PoolHealthBadge::Warn);
    assert_eq!(summary.health, "stopped (warn)");

    // 6. Clean stopped local pool -> ExitClass::Ok, Ok, "clean".
    let summary = build_pool_summary(&make_kp(
        Some(base_meta(
            ConfigPlacement::All,
            MemberState::Ok,
            MemberState::Ok,
        )),
        None,
        false,
    ));
    assert_eq!(summary.exit_code, ExitClass::Ok);
    assert_eq!(summary.health_kind, PoolHealthBadge::Ok);
    assert_eq!(summary.health, "clean");
}

fn sample_event(seq: u64, boot_id: u64, op: OpKind) -> ferraid_proto::rpc::ArrayEvent {
    use ferraid_proto::rpc::{ArrayEvent, EventKind, Severity};
    ArrayEvent {
        seq,
        boot_id,
        timestamp_unix_ms: 1_700_000_000_000 + seq,
        uptime_ms: seq * 1_000,
        severity: Severity::Info,
        kind: EventKind::JobStarted { op },
    }
}

#[test]
fn cmd_events_oneshot_plain_empty_nonempty_and_json() {
    use ferraid_core::meta::Guid;
    use std::sync::{Arc, Mutex};

    let run_dir = short_tempdir();
    let host_dir = tempdir();
    let guid = Guid([0x12; 16]);
    let (_, mon_sock) = write_test_runtime_meta(run_dir.path(), guid, "evpool");

    let state = Arc::new(Mutex::new((
        Vec::<ferraid_proto::rpc::ArrayEvent>::new(),
        5u64,
        Vec::<RpcRequest>::new(),
    )));
    let state_bg = Arc::clone(&state);
    let server = ipc::serve_fn(&mon_sock, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Events {
            since_seq,
            limit,
            wait_ms,
        } => {
            let mut guard = state_bg.lock().unwrap();
            guard.2.push(RpcRequest::Events {
                since_seq,
                limit,
                wait_ms,
            });
            let mut events: Vec<_> = match since_seq {
                Some(s) => guard.0.iter().filter(|e| e.seq > s).cloned().collect(),
                None => guard.0.clone(),
            };
            if let Some(lim) = limit
                && events.len() > lim
            {
                events.truncate(lim);
            }
            RpcResponse::Events {
                events,
                latest_seq: guard.1,
                missed: 0,
                boot_id: 1,
            }
        }
        _ => RpcResponse::Ok,
    })
    .unwrap();

    // 1. Plain mode with empty events.
    let outcome = cmd_events(
        Some("evpool"),
        false,
        None,
        None,
        false,
        RenderStyle::PLAIN,
        Some(run_dir.path()),
        &[host_dir.path().to_path_buf()],
    )
    .unwrap();
    let mut out = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&outcome, false, &mut out).unwrap(),
        ExitClass::Ok.code()
    );
    let out_s = String::from_utf8(out).unwrap();
    assert_eq!(out_s.trim(), "(no events; latest seq #5)");

    // 2. Plain mode with non-empty events + explicit since/limit.
    {
        let mut guard = state.lock().unwrap();
        guard.0 = vec![
            sample_event(6, 1, OpKind::Scrub),
            sample_event(7, 1, OpKind::Verify),
        ];
        guard.1 = 7;
    }
    let outcome = cmd_events(
        Some("evpool"),
        false,
        Some(5),
        Some(10),
        false,
        RenderStyle::PLAIN,
        Some(run_dir.path()),
        &[host_dir.path().to_path_buf()],
    )
    .unwrap();
    let mut out = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&outcome, false, &mut out).unwrap(),
        ExitClass::Ok.code()
    );
    let out_s = String::from_utf8(out).unwrap();
    assert!(
        out_s.contains("#6") && out_s.contains("#7"),
        "got:\n{out_s}"
    );
    assert!(
        out_s.contains("scrub") && out_s.contains("verify"),
        "got:\n{out_s}"
    );
    let reqs = std::mem::take(&mut state.lock().unwrap().2);
    assert!(matches!(
        reqs.last(),
        Some(RpcRequest::Events {
            since_seq: Some(5),
            limit: Some(10),
            wait_ms: None,
        })
    ));

    // 3. JSON mode one-shot emits nested CliJsonEnvelope.
    let outcome = cmd_events(
        Some("evpool"),
        false,
        Some(5),
        Some(2),
        true,
        RenderStyle::PLAIN,
        Some(run_dir.path()),
        &[host_dir.path().to_path_buf()],
    )
    .unwrap();
    let mut out = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&outcome, true, &mut out).unwrap(),
        ExitClass::Ok.code()
    );
    let env: serde_json::Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(env["status"], "ok");
    assert_eq!(env["exit_code"], 0);
    assert_eq!(env["data"]["latest_seq"], 7);
    assert_eq!(env["data"]["events"].as_array().unwrap().len(), 2);

    server.shutdown().unwrap();
}

#[test]
fn cmd_events_follow_long_poll_plain_json_boot_reset_and_eof() {
    use ferraid_core::meta::Guid;
    use ferraid_proto::rpc::ArrayEvent;

    let run_dir = short_tempdir();
    let host_dir = tempdir();
    let guid = Guid([0x23; 16]);
    let mock = MockUdsPool::start(run_dir.path(), guid, "evfollow");

    // 1. Plain long-poll follow with `missed > 0` warning and `boot_id` reset.
    mock.script_events(
        [
            EventsReply {
                events: vec![sample_event(10, 1, OpKind::Scrub)],
                latest_seq: 10,
                missed: 4,
                boot_id: 1,
            },
            EventsReply {
                // Daemon rebooted with boot_id=2; old since_seq=10 yields empty.
                events: Vec::new(),
                latest_seq: 2,
                missed: 0,
                boot_id: 2,
            },
            EventsReply {
                // Client resets cursor=None and fetches boot_id=2 events from start.
                events: vec![
                    sample_event(1, 2, OpKind::Recovery),
                    sample_event(2, 2, OpKind::Rebuild),
                ],
                latest_seq: 2,
                missed: 0,
                boot_id: 2,
            },
        ],
        false,
    );

    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = cmd_events_follow_with_polls(
        &mock.admin_sock,
        &mock.mon_sock,
        Some(9),
        false,
        RenderStyle::PLAIN,
        Some(3),
        &mut out,
        &mut err,
    )
    .unwrap();
    assert_eq!(code, ExitClass::Ok);
    let out_s = String::from_utf8(out).unwrap();
    let err_s = String::from_utf8(err).unwrap();
    assert!(
        out_s.contains("#10") && out_s.contains("#1") && out_s.contains("#2"),
        "got:\n{out_s}"
    );
    assert!(
        err_s.contains("warning: missed 4 event(s)"),
        "got:\n{err_s}"
    );
    let reqs = mock.take_recorded();
    assert!(matches!(
        reqs.as_slice(),
        [
            RpcRequest::Events {
                since_seq: Some(9),
                limit: None,
                wait_ms: Some(15_000),
            },
            RpcRequest::Events {
                since_seq: Some(10),
                limit: None,
                wait_ms: Some(15_000),
            },
            RpcRequest::Events {
                since_seq: None,
                limit: None,
                wait_ms: Some(15_000),
            },
        ]
    ));

    // 2. JSON follow suppresses missed warning on stderr and exits cleanly on socket EOF.
    mock.script_events(
        [
            EventsReply {
                events: vec![sample_event(10, 1, OpKind::Scrub)],
                latest_seq: 10,
                missed: 4,
                boot_id: 1,
            },
            EventsReply {
                events: vec![sample_event(15, 1, OpKind::Rebuild)],
                latest_seq: 15,
                missed: 0,
                boot_id: 1,
            },
        ],
        true,
    );

    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = cmd_events_follow_with_polls(
        &mock.admin_sock,
        &mock.mon_sock,
        Some(9),
        true,
        RenderStyle::PLAIN,
        None,
        &mut out,
        &mut err,
    )
    .unwrap();
    assert_eq!(code, ExitClass::Ok);
    assert!(err.is_empty());
    let out_s = String::from_utf8(out).unwrap();
    let lines: Vec<ArrayEvent> = out_s
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0].seq, 10);
    assert_eq!(lines[1].seq, 15);

    mock.script_events(
        [EventsReply {
            events: vec![sample_event(11, 1, OpKind::Verify)],
            latest_seq: 11,
            missed: 0,
            boot_id: 1,
        }],
        true,
    );
    assert_eq!(
        cmd_events(
            Some("evfollow"),
            true,
            Some(9),
            None,
            true,
            RenderStyle::PLAIN,
            Some(run_dir.path()),
            &[host_dir.path().to_path_buf()],
        )
        .unwrap()
        .exit_code(),
        ExitClass::Ok.code()
    );
}

#[test]
fn run_watch_plain_and_cmd_top_plain_poll_telemetry_and_json() {
    use ferraid_core::meta::Guid;

    let run_dir = short_tempdir();
    let host_dir = tempdir();
    let guid = Guid([0x34; 16]);
    let mock = MockUdsPool::start(run_dir.path(), guid, "watchpool");

    let s1 = sample_status_with_metrics(
        guid,
        "watchpool",
        ArrayState::Degraded,
        1,
        1_000,
        2,
        0,
        0,
        0,
        None,
    );
    let s2 = sample_status_with_metrics(
        guid,
        "watchpool",
        ArrayState::Degraded,
        1,
        2_000,
        5,
        16 << 20,
        8 << 20,
        16 << 20,
        Some(2_000),
    );

    // 1. `run_watch_plain_with_polls` human mode (sub-1000ms interval clamps to 1000ms),
    //    computes delta rates via TelemetrySampler, and polls Status directly.
    mock.script_statuses([s1.clone(), s2.clone()], false);

    let mut out = Vec::new();
    let code = run_watch_plain_with_polls(
        &mock.admin_sock,
        &mock.mon_sock,
        500,
        false,
        Some(2),
        &mut out,
    )
    .unwrap();
    assert_eq!(code, ExitClass::Ok);
    let out_s = String::from_utf8(out).unwrap();
    let lines: Vec<&str> = out_s.lines().collect();
    assert_eq!(lines.len(), 2, "got:\n{out_s}");
    assert!(lines[0].contains("state=degraded"), "got: {}", lines[0]);
    assert!(lines[0].contains("dirty=2"), "got: {}", lines[0]);
    assert!(lines[1].contains("dirty=5"), "got: {}", lines[1]);
    assert!(
        lines[1].contains("guest_rw_mib_s=16.0/8.0"),
        "got: {}",
        lines[1]
    );
    assert!(
        lines[1].contains("phys_rw_mib_s=16.0/16.0"),
        "got: {}",
        lines[1]
    );
    assert!(lines[1].contains("amp=2.00x"), "got: {}", lines[1]);
    let reqs = mock.take_recorded();
    assert!(matches!(
        reqs.as_slice(),
        [RpcRequest::Status, RpcRequest::Status]
    ));

    // 2. JSON mode emits NDJSON `WatchSample` snapshots with sampled `array_totals`.
    mock.script_statuses([s1.clone(), s2.clone()], false);
    let mut out = Vec::new();
    let code = run_watch_plain_with_polls(
        &mock.admin_sock,
        &mock.mon_sock,
        2_000,
        true,
        Some(2),
        &mut out,
    )
    .unwrap();
    assert_eq!(code, ExitClass::Ok);
    let out_s = String::from_utf8(out).unwrap();
    let samples: Vec<WatchSample> = out_s
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(samples.len(), 2);
    assert_eq!(samples[0].info.status.dirty_regions, 2);
    assert_eq!(samples[1].info.status.dirty_regions, 5);
    assert_eq!(samples[1].array_totals.guest_read_bps, 16 << 20);
    assert_eq!(samples[1].array_totals.guest_write_bps, 8 << 20);
    assert_eq!(samples[1].array_totals.write_amp_x100, Some(200));
    assert_eq!(samples[1].disk_rates.len(), 2);
    assert_eq!(samples[1].vdev_rates.len(), 1);
    let reqs = mock.take_recorded();
    assert!(matches!(
        reqs.as_slice(),
        [RpcRequest::Status, RpcRequest::Status]
    ));

    // 3. `boot_id` change resets sampler baseline and exits cleanly on socket close/EOF via
    //    `cmd_top_with_io` / `run_watch_plain` / `cmd_top`.
    let s_boot2 = sample_status_with_metrics(
        guid,
        "watchpool",
        ArrayState::Healthy,
        2,
        500,
        0,
        0,
        0,
        0,
        None,
    );
    mock.script_statuses([s1.clone(), s_boot2], true);
    let mut out = Vec::new();
    assert_eq!(
        cmd_top_with_io(
            Some("watchpool"),
            2_000,
            true,
            ColorMode::Never,
            false,
            Some(run_dir.path()),
            &[host_dir.path().to_path_buf()],
            &mut out,
        )
        .unwrap(),
        ExitClass::Ok
    );
    let top_human = String::from_utf8(out).unwrap();
    assert_eq!(top_human.lines().count(), 2);
    assert!(top_human.contains("state=degraded"));
    assert!(top_human.contains("state=healthy"));
    let boot_reqs = mock.take_recorded();
    assert!(matches!(
        boot_reqs.as_slice(),
        [RpcRequest::Status, RpcRequest::Status, RpcRequest::Status]
    ));

    mock.script_statuses([s1.clone(), s2], true);
    let mut out = Vec::new();
    assert_eq!(
        cmd_top_with_io(
            Some("watchpool"),
            2_000,
            true,
            ColorMode::Never,
            true,
            Some(run_dir.path()),
            &[host_dir.path().to_path_buf()],
            &mut out,
        )
        .unwrap(),
        ExitClass::Ok
    );
    let top_json = String::from_utf8(out).unwrap();
    assert_eq!(top_json.lines().count(), 2);

    mock.script_statuses([s1.clone()], true);
    assert_eq!(
        run_watch_plain_with_io(
            &mock.admin_sock,
            &mock.mon_sock,
            1_000,
            false,
            &mut std::io::stdout()
        )
        .unwrap(),
        ExitClass::Ok
    );

    mock.script_statuses([s1], true);
    assert_eq!(
        cmd_top(
            Some("watchpool"),
            1_000,
            true,
            ColorMode::Never,
            true,
            Some(run_dir.path()),
            &[host_dir.path().to_path_buf()],
        )
        .unwrap(),
        ExitClass::Ok
    );
}

#[test]
fn classify_completed_job_and_cancelled_failed_scrub_verify_rebuild() {
    use ferraid_core::array::{OpUnit, Progress, RebuildReport, ScrubReport, VerifyReport};
    use ferraid_core::disk_ref::DiskRef;
    use ferraid_core::meta::Guid;
    use ferraid_proto::rpc::ActionPlan;
    use ferraid_proto::status::{CompletedJob, JobOutcome, JobTerminalState};

    let mk_scrub = |terminal: JobTerminalState, aborted: bool| CompletedJob {
        outcome: JobOutcome::Scrub {
            report: ScrubReport {
                progress: Progress {
                    kind: OpKind::Scrub,
                    unit: OpUnit::Granules,
                    cursor: 5,
                    total: 10,
                    done: !aborted && terminal.is_ok(),
                },
                clean: 5,
                repaired_parity: 0,
                repairs: Default::default(),
                aborted,
            },
        },
        terminal,
        duration_ms: 10,
        finished_at_unix_ms: 0,
    };
    let mk_verify = |terminal: JobTerminalState, mismatches: u64, aborted: bool| CompletedJob {
        outcome: JobOutcome::Verify {
            report: VerifyReport {
                progress: Progress {
                    kind: OpKind::Verify,
                    unit: OpUnit::Granules,
                    cursor: 5,
                    total: 10,
                    done: !aborted && terminal.is_ok(),
                },
                clean_granules: 5,
                mismatched_granules: mismatches,
                mismatches: Default::default(),
                aborted,
            },
        },
        terminal,
        duration_ms: 12,
        finished_at_unix_ms: 0,
    };
    let mk_rebuild = |terminal: JobTerminalState, read_errors: u64| CompletedJob {
        outcome: JobOutcome::Rebuild {
            disk: "data-0".into(),
            dev_path: "/dev/null".into(),
            report: RebuildReport {
                target: DiskRef::Data(0),
                progress: Progress {
                    kind: OpKind::Rebuild,
                    unit: OpUnit::Granules,
                    cursor: 4,
                    total: 10,
                    done: terminal.is_ok(),
                },
                read_errors,
            },
        },
        terminal,
        duration_ms: 20,
        finished_at_unix_ms: 0,
    };

    // Direct classification matrix.
    assert_eq!(
        classify_completed_job(&mk_scrub(JobTerminalState::Succeeded, false)),
        ExitClass::Ok
    );
    assert_eq!(
        classify_completed_job(&mk_scrub(JobTerminalState::Cancelled, true)),
        ExitClass::Attention
    );
    assert_eq!(
        classify_completed_job(&mk_scrub(JobTerminalState::Interrupted, true)),
        ExitClass::Attention
    );
    assert_eq!(
        classify_completed_job(&mk_scrub(
            JobTerminalState::Failed {
                message: "disk io error".into()
            },
            false
        )),
        ExitClass::Error
    );
    assert_eq!(
        classify_completed_job(&mk_verify(JobTerminalState::Succeeded, 1, false)),
        ExitClass::Attention
    );
    assert_eq!(
        classify_completed_job(&mk_rebuild(JobTerminalState::Succeeded, 2)),
        ExitClass::Attention
    );

    let run_dir = short_tempdir();
    let host_dir = tempdir();
    let guid = Guid([0x51; 16]);
    let (sock, _) = write_test_runtime_meta(run_dir.path(), guid, "jobpool");
    let recent_slot: Arc<Mutex<Option<CompletedJob>>> = Arc::new(Mutex::new(None));
    let recent_bg = Arc::clone(&recent_slot);

    let server = ipc::serve_fn(&sock, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Scrub { verify_only } => RpcResponse::Accepted {
            job: Some(if verify_only {
                OpKind::Verify
            } else {
                OpKind::Scrub
            }),
        },
        RpcRequest::PreviewPlan { action } => RpcResponse::Plan(ActionPlan {
            summary: format!("plan for {action:?}"),
            config_seqno: 1,
            target_fingerprint: "fp".into(),
            impacts: Vec::new(),
            required_confirmations: ConfirmFlags::default(),
        }),
        RpcRequest::Execute { .. } => RpcResponse::Accepted {
            job: Some(OpKind::Rebuild),
        },
        RpcRequest::Status => {
            let jobs = recent_bg.lock().unwrap().clone().into_iter().collect();
            RpcResponse::Status(with_recent_jobs(sample_status_info("jobpool", guid), jobs))
        }
        _ => RpcResponse::Ok,
    })
    .unwrap();

    let check_cancelled =
        |job: CompletedJob, expected_heading: &str, run: &dyn Fn() -> Result<CommandOutcome>| {
            *recent_slot.lock().unwrap() = Some(job);
            let outcome = run().unwrap();
            assert_eq!(outcome.exit_code(), ExitClass::Attention.code());

            let mut human = Vec::new();
            assert_eq!(
                crate::output::emit_outcome(&outcome, false, &mut human).unwrap(),
                ExitClass::Attention.code()
            );
            let human_s = String::from_utf8(human).unwrap();
            assert!(
                human_s.contains(expected_heading),
                "expected {expected_heading:?} in:\n{human_s}"
            );

            let mut json = Vec::new();
            assert_eq!(
                crate::output::emit_outcome(&outcome, true, &mut json).unwrap(),
                ExitClass::Attention.code()
            );
            let env: serde_json::Value = serde_json::from_slice(&json).unwrap();
            assert_eq!(env["status"], "attention");
            assert_eq!(env["exit_code"], ExitClass::Attention.code());
            assert_eq!(env["data"]["terminal"]["state"], "cancelled");
        };

    let check_failed =
        |job: CompletedJob, expected_heading: &str, run: &dyn Fn() -> Result<CommandOutcome>| {
            *recent_slot.lock().unwrap() = Some(job);
            let err = run().unwrap_err();
            let mut out = Vec::new();
            let mut err_buf = Vec::new();
            let code = crate::output::emit_error(&err, true, &mut out, &mut err_buf);
            assert_eq!(code, ExitClass::Error.code());
            assert!(err_buf.is_empty());
            let env: serde_json::Value = serde_json::from_slice(&out).unwrap();
            assert_eq!(env["status"], "error");
            assert_eq!(env["exit_code"], ExitClass::Error.code());
            assert!(env.get("data").is_none());
            assert!(
                env["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains(expected_heading)),
                "expected {expected_heading:?} in error envelope: {env}"
            );
        };

    let json_yes = PlanConfirmArgs {
        dry_run: false,
        yes: true,
        json: true,
        style: RenderStyle::PLAIN,
    };
    let host_slice = [host_dir.path().to_path_buf()];

    check_cancelled(
        mk_scrub(JobTerminalState::Cancelled, true),
        "scrub cancelled:",
        &|| {
            cmd_scrub(
                Some("jobpool"),
                false,
                false,
                true,
                RenderStyle::PLAIN,
                Some(run_dir.path()),
                &host_slice,
            )
        },
    );
    check_cancelled(
        mk_verify(JobTerminalState::Cancelled, 0, true),
        "verify cancelled:",
        &|| {
            cmd_scrub(
                Some("jobpool"),
                true,
                false,
                true,
                RenderStyle::PLAIN,
                Some(run_dir.path()),
                &host_slice,
            )
        },
    );
    check_cancelled(
        mk_rebuild(JobTerminalState::Cancelled, 0),
        "rebuild cancelled:",
        &|| {
            cmd_disk_reattach(
                "jobpool",
                "data-0",
                false,
                json_yes,
                Some(run_dir.path()),
                &host_slice,
            )
        },
    );

    let failed = JobTerminalState::Failed {
        message: "boom".into(),
    };
    check_failed(
        mk_scrub(failed.clone(), false),
        "scrub failed: boom",
        &|| {
            cmd_scrub(
                Some("jobpool"),
                false,
                false,
                true,
                RenderStyle::PLAIN,
                Some(run_dir.path()),
                &host_slice,
            )
        },
    );
    check_failed(
        mk_verify(failed.clone(), 0, false),
        "verify failed: boom",
        &|| {
            cmd_scrub(
                Some("jobpool"),
                true,
                false,
                true,
                RenderStyle::PLAIN,
                Some(run_dir.path()),
                &host_slice,
            )
        },
    );
    check_failed(mk_rebuild(failed, 0), "rebuild failed: boom", &|| {
        cmd_disk_reattach(
            "jobpool",
            "data-0",
            false,
            json_yes,
            Some(run_dir.path()),
            &host_slice,
        )
    });

    server.shutdown().unwrap();
}

#[test]
fn build_pool_summary_reports_unreachable_live_pool_on_rpc_error() {
    use ferraid_core::meta::Guid;
    use ferraid_proto::rpc::RpcErrorCode;
    use std::collections::BTreeMap;

    let run_dir = short_tempdir();
    let guid = Guid([0x62; 16]);
    let (admin_sock, mon_sock) = write_test_runtime_meta(run_dir.path(), guid, "unreach");

    let server = ipc::serve_fn(&mon_sock, |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Status => RpcResponse::Error {
            code: RpcErrorCode::PermissionDenied,
            message: "permission denied".into(),
        },
        _ => RpcResponse::Ok,
    })
    .unwrap();

    let kp = KnownPool {
        pool_guid: guid,
        pool_name: "unreach".into(),
        is_live: true,
        runtime_meta: Some(ferraid_datapath::disk::pool_lock::RuntimeMeta {
            pool_guid: guid.to_hex(),
            pool_name: "unreach".into(),
            pid: 4242,
            boot_id: 1,
            protocol_version: ferraid_proto::rpc::PROTOCOL_VERSION,
            started_at_unix: 0,
        }),
        admin_sock: admin_sock.clone(),
        mon_sock: mon_sock.clone(),
        meta: None,
        config_seqno: 1,
        config_epoch: 0,
        locality: PoolLocality::Local,
        member_paths: BTreeMap::new(),
        config_replica_count: 0,
        config_redundancy_warning: None,
        rebuild_pending: false,
    };

    let summary = build_pool_summary(&kp);
    assert_eq!(summary.status, "unreachable");
    assert_ne!(summary.status, "stopped");
    assert_eq!(summary.health, "unreachable");
    assert_eq!(summary.health_kind, PoolHealthBadge::Fail);
    assert_eq!(summary.exit_code, ExitClass::Attention);
    assert!(summary.note.contains("4242"), "note: {}", summary.note);
    assert!(summary.live.is_none());
    server.shutdown().unwrap();

    // Closed/EOF socket on a pool marked `is_live` also reports unreachable.
    let _ = std::fs::remove_file(&mon_sock);
    let summary_eof = build_pool_summary(&kp);
    assert_eq!(summary_eof.status, "unreachable");
    assert_eq!(summary_eof.health_kind, PoolHealthBadge::Fail);
    assert_eq!(summary_eof.exit_code, ExitClass::Attention);
}
