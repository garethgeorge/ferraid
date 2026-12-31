use super::events::cmd_events_follow_with_polls;
use super::jobs::classify_completed_job;
use super::status::{
    WATCH_INTERVAL_MAX_MS, WATCH_INTERVAL_MIN_MS, WatchSample, build_pool_summary,
    clamp_watch_interval_ms, cmd_top_with_interval, run_watch_plain_with_interval,
};
use super::*;
use crate::cli::StatusFormat;
use crate::render::{ColorMode, PoolHealthBadge};
use crate::test_support::{
    MockUdsPool, make_disk, sample_status_info, sample_status_with_metrics, short_tempdir, tempdir,
    with_recent_jobs, write_test_runtime_meta,
};
use ferraid_control::admin::pool_create::{CreateOptions, DataInitMode, format_pool_with_options};
use ferraid_control::control::errors::ExitClass;
use ferraid_control::control::ipc::EventsReply;
use ferraid_control::control::pool_service::{KnownPool, PoolLiveness};
use ferraid_core::array::OpKind;
use ferraid_core::meta::{ConfigPlacement, MemberState};
use ferraid_datapath::disk::probe::ScanConfig;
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
        64 << 10,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(orig_host),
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
        64 << 10,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(local_host.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    let text = render_status_offline_for_test(
        &ScanConfig::only_dir(&scan_dir),
        Some(run_dir),
        Some(&local_host),
    )
    .unwrap();
    assert!(text.contains("pool foreign_pm"), "got:\n{text}");
    assert!(
        text.contains("placement: on_disk   locality: FOREIGN (not imported)"),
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
        true,
        ColorMode::Never,
        &ScanConfig::empty(),
        Some(&run_dir),
        Some(&var_dir),
    )
    .unwrap();
    assert_eq!(out0.exit_code(), 0);
    let mut buf0 = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&out0, true, &mut buf0).unwrap(),
        0
    );
    let env0: serde_json::Value = serde_json::from_slice(&buf0).unwrap();
    assert_eq!(env0["status"], "ok");
    assert_eq!(env0["exit_code"], 0);
    assert_eq!(env0["data"]["status"]["array_name"], "mockpool");
    assert_eq!(env0["data"]["status"]["state"], "healthy");

    // 2. Degraded -> exit 2 (using >=4-char GUID prefix + --json).
    *state_slot.lock().unwrap() = ArrayState::Degraded;
    let out2 = cmd_status(
        Some("7777"),
        false,
        true,
        ColorMode::Never,
        &ScanConfig::empty(),
        Some(&run_dir),
        Some(&var_dir),
    )
    .unwrap();
    assert_eq!(out2.exit_code(), 2);
    let mut buf2 = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&out2, true, &mut buf2).unwrap(),
        2
    );
    let env2: serde_json::Value = serde_json::from_slice(&buf2).unwrap();
    assert_eq!(env2["status"], "attention");
    assert_eq!(env2["exit_code"], 2);
    assert_eq!(env2["data"]["status"]["state"], "degraded");

    // 3. Mounted vdev on `down` without `--force` -> exit 3 (`CliExitError::conflict`).
    let down_err = cmd_down(
        "mockpool",
        false,
        30,
        Some(&run_dir),
        Some(&var_dir),
        None,
        true,
        RenderStyle::PLAIN,
    )
    .unwrap_err();
    let mut down_out = Vec::new();
    let mut down_stderr = Vec::new();
    let code = crate::output::emit_error(&down_err, true, &mut down_out, &mut down_stderr);
    assert_eq!(code, 3);
    assert!(down_stderr.is_empty());
    let env3: serde_json::Value = serde_json::from_slice(&down_out).unwrap();
    assert_eq!(env3["status"], "conflict");
    assert_eq!(env3["exit_code"], 3);
    assert_eq!(env3["error"]["conflict"]["reason"], "mounted_vdevs");
    assert_eq!(env3["error"]["conflict"]["vdevs"][0][0], "data-0");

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
        RpcRequest::Execute {
            action: PlanAction::DiskReplace { .. } | PlanAction::DiskReattach { .. },
            ..
        } => RpcResponse::Accepted {
            job: Some(JobHandle::new(OpKind::Rebuild, 1, 2)),
        },
        RpcRequest::Execute { .. } => RpcResponse::Ok,
        RpcRequest::Scrub { verify_only } => RpcResponse::Accepted {
            job: Some(JobHandle::new(
                if verify_only {
                    OpKind::Verify
                } else {
                    OpKind::Scrub
                },
                1,
                3,
            )),
        },
        _ => RpcResponse::Ok,
    })
    .unwrap();

    let json_yes = PlanConfirmArgs {
        dry_run: false,
        yes: true,
        json: true,
        style: RenderStyle::PLAIN,
    };

    let parse_json_ok = |outcome: CommandOutcome| -> serde_json::Value {
        assert_eq!(outcome.exit_code(), ExitClass::Ok.code());
        let mut buf = Vec::new();
        assert_eq!(
            crate::output::emit_outcome(&outcome, true, &mut buf).unwrap(),
            0
        );
        let env: serde_json::Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(env["status"], "ok");
        assert_eq!(env["exit_code"], 0);
        env
    };

    let fail_env = parse_json_ok(
        cmd_disk_fail(
            "jsonpool",
            "data-0",
            json_yes,
            Some(&run_dir),
            Some(&var_dir),
        )
        .unwrap(),
    );
    assert_eq!(fail_env["data"]["pool"], "jsonpool");
    assert_eq!(fail_env["data"]["disk"], "data-0");

    let replace_env = parse_json_ok(
        cmd_disk_replace(
            "jsonpool",
            "data-0",
            Path::new("/dev/null"),
            true,
            false,
            json_yes,
            Some(&run_dir),
            Some(&var_dir),
        )
        .unwrap(),
    );
    assert_eq!(replace_env["data"]["pool"], "jsonpool");
    assert_eq!(replace_env["data"]["disk"], "data-0");
    assert_eq!(replace_env["data"]["job"], "rebuild");
    assert_eq!(replace_env["data"]["waited"], false);

    let reattach_env = parse_json_ok(
        cmd_disk_reattach(
            "jsonpool",
            "data-0",
            true,
            json_yes,
            Some(&run_dir),
            Some(&var_dir),
        )
        .unwrap(),
    );
    assert_eq!(reattach_env["data"]["pool"], "jsonpool");
    assert_eq!(reattach_env["data"]["disk"], "data-0");
    assert_eq!(reattach_env["data"]["job"], "rebuild");
    assert_eq!(reattach_env["data"]["waited"], false);

    let scrub_env = parse_json_ok(
        cmd_scrub(
            Some("jsonpool"),
            false,
            true,
            true,
            RenderStyle::PLAIN,
            Some(&run_dir),
            Some(&var_dir),
        )
        .unwrap(),
    );
    assert_eq!(scrub_env["data"]["pool"], "jsonpool");
    assert_eq!(scrub_env["data"]["job"], "scrub");
    assert_eq!(scrub_env["data"]["waited"], false);

    let verify_env = parse_json_ok(
        cmd_scrub(
            Some("jsonpool"),
            true,
            true,
            true,
            RenderStyle::PLAIN,
            Some(&run_dir),
            Some(&var_dir),
        )
        .unwrap(),
    );
    assert_eq!(verify_env["data"]["pool"], "jsonpool");
    assert_eq!(verify_env["data"]["job"], "verify");
    assert_eq!(verify_env["data"]["waited"], false);

    let jc_env = parse_json_ok(
        cmd_job_control(
            "jsonpool",
            OpKind::Scrub,
            JobAction::Cancel,
            RenderStyle::PLAIN,
            Some(&run_dir),
            Some(&var_dir),
        )
        .unwrap(),
    );
    assert_eq!(jc_env["data"]["pool"], "jsonpool");
    assert_eq!(jc_env["data"]["job"], "scrub");
    assert_eq!(jc_env["data"]["action"], "cancel");

    server.shutdown().unwrap();
}

#[test]
fn clamp_watch_interval_ms_and_poll_interval_for_tty_defaults() {
    assert_eq!(clamp_watch_interval_ms(0), WATCH_INTERVAL_MIN_MS);
    assert_eq!(clamp_watch_interval_ms(1), WATCH_INTERVAL_MIN_MS);
    assert_eq!(clamp_watch_interval_ms(500), WATCH_INTERVAL_MIN_MS);
    assert_eq!(clamp_watch_interval_ms(999), WATCH_INTERVAL_MIN_MS);
    assert_eq!(clamp_watch_interval_ms(1_000), 1_000);
    assert_eq!(clamp_watch_interval_ms(2_000), 2_000);
    assert_eq!(clamp_watch_interval_ms(60_000), 60_000);
    assert_eq!(clamp_watch_interval_ms(60_001), WATCH_INTERVAL_MAX_MS);
    assert_eq!(clamp_watch_interval_ms(u64::MAX), WATCH_INTERVAL_MAX_MS);

    assert_eq!(poll_interval_for_tty(true), Duration::from_secs(1));
    assert_eq!(poll_interval_for_tty(false), Duration::from_secs(2));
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
            job: Some(JobHandle::new(OpKind::Verify, 1, 2)),
        },
        RpcRequest::Status => RpcResponse::Status(with_recent_jobs(
            sample_status_info("vpool", guid),
            vec![CompletedJob {
                boot_id: 1,
                job_id: 2,
                outcome: JobOutcome::Verify {
                    report: VerifyReport {
                        progress: Progress {
                            kind: OpKind::Verify,
                            unit: OpUnit::Bytes,
                            cursor: 10,
                            total: 10,
                            done: true,
                        },
                        clean_bytes: 8,
                        mismatched_bytes: 2,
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

    let outcome = cmd_scrub_with_interval(
        Some("vpool"),
        true,
        false,
        true,
        RenderStyle::PLAIN,
        Some(&run_dir),
        Some(&var_dir),
        Duration::ZERO,
    )
    .unwrap();
    assert_eq!(outcome.exit_code(), ExitClass::Attention.code());

    server.shutdown().unwrap();
}

#[test]
fn stopped_local_pool_exit_codes_and_degraded_hints() {
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, DEFAULT_IO_ALIGN, Guid, MemberMeta, PoolGuid,
        PoolName,
    };
    use std::collections::BTreeMap;

    let base_meta =
        |placement: ConfigPlacement, d0_st: MemberState, p0_st: MemberState| ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: placement,
            array_guid: PoolGuid::try_from(Guid([0x33; 16])).unwrap(),
            array_name: PoolName::new("tank").unwrap(),
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    ferraid_core::meta::PayloadPartUuid::try_from(Guid([1; 16])).unwrap(),
                    ferraid_core::parity::DataSlot::new(0).unwrap(),
                    d0_st,
                    1 << 20,
                    (placement == ConfigPlacement::OnDisk).then(|| {
                        ferraid_core::meta::MetaPartUuid::try_from(Guid([11; 16])).unwrap()
                    }),
                ),
                MemberMeta::new_parity(
                    ferraid_core::meta::PayloadPartUuid::try_from(Guid([2; 16])).unwrap(),
                    ferraid_core::parity::ParityKind::P,
                    p0_st,
                    1 << 20,
                    0,
                    (placement == ConfigPlacement::OnDisk).then(|| {
                        ferraid_core::meta::MetaPartUuid::try_from(Guid([22; 16])).unwrap()
                    }),
                    None,
                ),
            ],
        };

    let make_kp = |meta: Option<ArrayMeta>, warn: Option<&str>, rebuild_pending: bool| KnownPool {
        pool_guid: Guid([0x33; 16]),
        pool_name: "tank".into(),
        liveness: PoolLiveness::Stopped,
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
            ConfigPlacement::OnDisk,
            MemberState::Failed,
            MemberState::Ok,
        )),
        None,
        false,
    ));
    assert_eq!(summary.exit_code, ExitClass::Attention);
    assert_eq!(summary.health_kind, PoolHealthBadge::Warn);
    assert_eq!(summary.health, "degraded (1 failed)");
    assert_eq!(summary.note, "ferraid up tank --allow-missing-disks");

    // 3. Two failed members (failed > parity) -> ExitClass::Attention, Fail, degraded.
    let summary = build_pool_summary(&make_kp(
        Some(base_meta(
            ConfigPlacement::OnDisk,
            MemberState::Failed,
            MemberState::Failed,
        )),
        None,
        false,
    ));
    assert_eq!(summary.exit_code, ExitClass::Attention);
    assert_eq!(summary.health_kind, PoolHealthBadge::Fail);
    assert_eq!(summary.health, "degraded (2 failed)");
    assert_eq!(summary.note, "ferraid up tank --allow-missing-disks");

    // 4. Pending replacement (failed member + checkpoints.state) -> ExitClass::Attention, Warn, "rebuild pending".
    let m_repl = base_meta(
        ConfigPlacement::OnDisk,
        MemberState::Failed,
        MemberState::Ok,
    );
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
            ConfigPlacement::OnDisk,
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
        kind: EventKind::JobStarted {
            op,
            disk: None,
            guid: None,
        },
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
        Some(host_dir.path()),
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
        Some(host_dir.path()),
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
        Some(host_dir.path()),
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
                    sample_event(1, 2, OpKind::Resync),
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
            Some(host_dir.path()),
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

    // 1. `run_watch_plain_with_interval` human mode computes delta rates via
    //    TelemetrySampler and polls Status directly without real sleeps.
    mock.script_statuses([s1.clone(), s2.clone()], false);

    let mut out = Vec::new();
    let code = run_watch_plain_with_interval(
        &mock.admin_sock,
        &mock.mon_sock,
        Duration::ZERO,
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
        [
            RpcRequest::TelemetryHistory {
                since_uptime_ms: None,
                limit: Some(1),
            },
            RpcRequest::Status,
            RpcRequest::Status,
        ]
    ));

    // 2. JSON mode emits NDJSON `WatchSample` snapshots with sampled `array_totals`.
    mock.script_statuses([s1.clone(), s2.clone()], false);
    let mut out = Vec::new();
    let code = run_watch_plain_with_interval(
        &mock.admin_sock,
        &mock.mon_sock,
        Duration::ZERO,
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
    //    `cmd_top_with_interval` and unbounded `run_watch_plain_with_interval`.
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
        cmd_top_with_interval(
            Some("watchpool"),
            Duration::ZERO,
            true,
            ColorMode::Never,
            false,
            Some(run_dir.path()),
            Some(host_dir.path()),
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
        [
            RpcRequest::TelemetryHistory {
                since_uptime_ms: None,
                limit: Some(1),
            },
            RpcRequest::Status,
            RpcRequest::Status,
            RpcRequest::Status,
        ]
    ));

    mock.script_statuses([s1.clone(), s2], true);
    let mut out = Vec::new();
    assert_eq!(
        cmd_top_with_interval(
            Some("watchpool"),
            Duration::ZERO,
            true,
            ColorMode::Never,
            true,
            Some(run_dir.path()),
            Some(host_dir.path()),
            &mut out,
        )
        .unwrap(),
        ExitClass::Ok
    );
    let top_json = String::from_utf8(out).unwrap();
    assert_eq!(top_json.lines().count(), 2);

    mock.script_statuses([s1], true);
    let mut out = Vec::new();
    assert_eq!(
        run_watch_plain_with_interval(
            &mock.admin_sock,
            &mock.mon_sock,
            Duration::ZERO,
            false,
            None,
            &mut out,
        )
        .unwrap(),
        ExitClass::Ok
    );
    assert_eq!(String::from_utf8(out).unwrap().lines().count(), 1);

    // 4. Public `cmd_top` wrapper delegates through `cmd_top_with_io` and exits cleanly
    //    on socket EOF without sleeping.
    mock.script_statuses([], true);
    assert_eq!(
        cmd_top(
            Some("watchpool"),
            1_000,
            true,
            ColorMode::Never,
            true,
            Some(run_dir.path()),
            Some(host_dir.path()),
        )
        .unwrap(),
        ExitClass::Ok
    );
}

#[test]
fn classify_completed_job_and_cancelled_failed_scrub_verify_rebuild() {
    use ferraid_core::array::{DataRebuildReport, OpUnit, Progress, ScrubReport, VerifyReport};
    use ferraid_core::disk_ref::DiskRef;
    use ferraid_core::meta::Guid;
    use ferraid_proto::rpc::ActionPlan;
    use ferraid_proto::status::{CompletedJob, JobOutcome, JobTerminalState};

    let mk_scrub = |terminal: JobTerminalState, aborted: bool| CompletedJob {
        boot_id: 1,
        job_id: 2,
        outcome: JobOutcome::Scrub {
            report: ScrubReport {
                progress: Progress {
                    kind: OpKind::Scrub,
                    unit: OpUnit::Bytes,
                    cursor: 5,
                    total: 10,
                    done: !aborted && terminal.is_ok(),
                },
                clean_bytes: 5,
                repaired_parity: 0,
                repaired_bytes: 0,
                repairs: Default::default(),
                aborted,
            },
        },
        terminal,
        duration_ms: 10,
        finished_at_unix_ms: 0,
    };
    let mk_verify = |terminal: JobTerminalState, mismatches: u64, aborted: bool| CompletedJob {
        boot_id: 1,
        job_id: 3,
        outcome: JobOutcome::Verify {
            report: VerifyReport {
                progress: Progress {
                    kind: OpKind::Verify,
                    unit: OpUnit::Bytes,
                    cursor: 5,
                    total: 10,
                    done: !aborted && terminal.is_ok(),
                },
                clean_bytes: 5,
                mismatched_bytes: mismatches,
                mismatches: Default::default(),
                aborted,
            },
        },
        terminal,
        duration_ms: 12,
        finished_at_unix_ms: 0,
    };
    let mk_rebuild = |terminal: JobTerminalState, read_errors: u64| CompletedJob {
        boot_id: 1,
        job_id: 4,
        outcome: JobOutcome::Rebuild {
            disk: "data-0".into(),
            guid: None,
            dev_path: "/dev/null".into(),
            report: DataRebuildReport {
                target: DiskRef::Data(0),
                progress: Progress {
                    kind: OpKind::Rebuild,
                    unit: OpUnit::Bytes,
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

    let mk_recovery = |terminal: JobTerminalState, unrecoverable_bytes: u64| CompletedJob {
        boot_id: 1,
        job_id: 5,
        outcome: JobOutcome::Resync {
            report: ferraid_core::array::RecoveryReport {
                progress: Progress {
                    kind: OpKind::Resync,
                    unit: OpUnit::Regions,
                    cursor: 2,
                    total: 2,
                    done: terminal.is_ok(),
                },
                bytes_rewritten: 8,
                unrecoverable_bytes,
                total_bytes: 8 + unrecoverable_bytes,
                was_clean: false,
            },
        },
        terminal,
        duration_ms: 15,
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
    assert_eq!(
        classify_completed_job(&mk_recovery(JobTerminalState::Succeeded, 0)),
        ExitClass::Ok
    );
    assert_eq!(
        classify_completed_job(&mk_recovery(JobTerminalState::Succeeded, 3)),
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
            job: Some(JobHandle::new(
                if verify_only {
                    OpKind::Verify
                } else {
                    OpKind::Scrub
                },
                1,
                if verify_only { 3 } else { 2 },
            )),
        },
        RpcRequest::PreviewPlan { action } => RpcResponse::Plan(ActionPlan {
            summary: format!("plan for {action:?}"),
            config_seqno: 1,
            target_fingerprint: "fp".into(),
            impacts: Vec::new(),
            required_confirmations: ConfirmFlags::default(),
        }),
        RpcRequest::Execute { .. } => RpcResponse::Accepted {
            job: Some(JobHandle::new(OpKind::Rebuild, 1, 4)),
        },
        RpcRequest::Status => {
            let jobs = recent_bg.lock().unwrap().clone().into_iter().collect();
            RpcResponse::Status(with_recent_jobs(sample_status_info("jobpool", guid), jobs))
        }
        _ => RpcResponse::Ok,
    })
    .unwrap();

    let check_terminal = |job: CompletedJob,
                          expected_state: &str,
                          expected_heading: &str,
                          run: &dyn Fn() -> Result<CommandOutcome>| {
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
        assert_eq!(env["data"]["terminal"]["state"], expected_state);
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
    let host_opt = Some(host_dir.path());

    check_terminal(
        mk_scrub(JobTerminalState::Cancelled, true),
        "cancelled",
        "scrub cancelled:",
        &|| {
            cmd_scrub_with_interval(
                Some("jobpool"),
                false,
                false,
                true,
                RenderStyle::PLAIN,
                Some(run_dir.path()),
                host_opt,
                Duration::ZERO,
            )
        },
    );
    check_terminal(
        mk_verify(JobTerminalState::Cancelled, 0, true),
        "cancelled",
        "verify cancelled:",
        &|| {
            cmd_scrub_with_interval(
                Some("jobpool"),
                true,
                false,
                true,
                RenderStyle::PLAIN,
                Some(run_dir.path()),
                host_opt,
                Duration::ZERO,
            )
        },
    );
    check_terminal(
        mk_rebuild(JobTerminalState::Cancelled, 0),
        "cancelled",
        "rebuild cancelled:",
        &|| {
            cmd_disk_reattach_with_interval(
                "jobpool",
                "data-0",
                false,
                json_yes,
                Some(run_dir.path()),
                host_opt,
                Duration::ZERO,
            )
        },
    );
    check_terminal(
        mk_scrub(JobTerminalState::Interrupted, true),
        "interrupted",
        "scrub interrupted:",
        &|| {
            cmd_scrub_with_interval(
                Some("jobpool"),
                false,
                false,
                true,
                RenderStyle::PLAIN,
                Some(run_dir.path()),
                host_opt,
                Duration::ZERO,
            )
        },
    );
    check_terminal(
        mk_verify(JobTerminalState::Interrupted, 0, true),
        "interrupted",
        "verify interrupted:",
        &|| {
            cmd_scrub_with_interval(
                Some("jobpool"),
                true,
                false,
                true,
                RenderStyle::PLAIN,
                Some(run_dir.path()),
                host_opt,
                Duration::ZERO,
            )
        },
    );
    check_terminal(
        mk_rebuild(JobTerminalState::Interrupted, 0),
        "interrupted",
        "rebuild interrupted:",
        &|| {
            cmd_disk_reattach_with_interval(
                "jobpool",
                "data-0",
                false,
                json_yes,
                Some(run_dir.path()),
                host_opt,
                Duration::ZERO,
            )
        },
    );

    // Unexpected outcome kind (recovery returned for scrub) errors cleanly.
    *recent_slot.lock().unwrap() = Some(CompletedJob {
        boot_id: 1,
        job_id: 2,
        outcome: JobOutcome::Resync {
            report: ferraid_core::array::RecoveryReport {
                progress: Progress {
                    kind: OpKind::Resync,
                    unit: OpUnit::Regions,
                    cursor: 1,
                    total: 1,
                    done: true,
                },
                bytes_rewritten: 1,
                unrecoverable_bytes: 0,
                total_bytes: 1,
                was_clean: false,
            },
        },
        terminal: JobTerminalState::Succeeded,
        duration_ms: 5,
        finished_at_unix_ms: 0,
    });
    let mismatch_err = cmd_scrub_with_interval(
        Some("jobpool"),
        false,
        false,
        true,
        RenderStyle::PLAIN,
        Some(run_dir.path()),
        host_opt,
        Duration::ZERO,
    )
    .unwrap_err();
    assert!(
        format!("{mismatch_err:#}").contains("scrub job #2 ended without a matching summary"),
        "unexpected mismatch error: {mismatch_err:#}"
    );

    let failed = JobTerminalState::Failed {
        message: "boom".into(),
    };
    check_failed(
        mk_scrub(failed.clone(), false),
        "scrub failed: boom",
        &|| {
            cmd_scrub_with_interval(
                Some("jobpool"),
                false,
                false,
                true,
                RenderStyle::PLAIN,
                Some(run_dir.path()),
                host_opt,
                Duration::ZERO,
            )
        },
    );
    check_failed(
        mk_verify(failed.clone(), 0, false),
        "verify failed: boom",
        &|| {
            cmd_scrub_with_interval(
                Some("jobpool"),
                true,
                false,
                true,
                RenderStyle::PLAIN,
                Some(run_dir.path()),
                host_opt,
                Duration::ZERO,
            )
        },
    );
    check_failed(mk_rebuild(failed, 0), "rebuild failed: boom", &|| {
        cmd_disk_reattach_with_interval(
            "jobpool",
            "data-0",
            false,
            json_yes,
            Some(run_dir.path()),
            host_opt,
            Duration::ZERO,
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
        liveness: PoolLiveness::Live,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OnlineMockMode {
    Ok,
    Attention,
    Conflict,
    Error,
}

fn spawn_online_matrix_server(
    sock: &Path,
    pool_name: &'static str,
    guid: ferraid_core::meta::Guid,
    mode_slot: Arc<Mutex<OnlineMockMode>>,
    execute_calls: Arc<std::sync::atomic::AtomicUsize>,
    rebuild_terminal: ferraid_proto::status::JobTerminalState,
    rebuild_read_errors: u64,
) -> ipc::IpcServer {
    use ferraid_core::array::{DataRebuildReport, OpUnit, Progress, ScrubReport, VerifyReport};
    use ferraid_core::disk_ref::DiskRef;
    use ferraid_proto::rpc::{
        ActionPlan, ArrayEvent, ConflictReason, EventKind, RpcErrorCode, Severity, VdevMount,
    };
    use ferraid_proto::status::{CompletedJob, JobOutcome, JobTerminalState, StopPhaseKind};
    use std::sync::atomic::Ordering;

    ipc::serve_fn(sock, move |req| {
        let mode = *mode_slot.lock().unwrap();
        let locked = || {
            RpcResponse::Conflict(ConflictReason::PoolLocked {
                holder_pid: Some(4242),
            })
        };
        match req {
            RpcRequest::Ping => RpcResponse::Pong,
            RpcRequest::Status => match mode {
                OnlineMockMode::Ok => RpcResponse::Status(sample_status_info(pool_name, guid)),
                OnlineMockMode::Attention => {
                    let mut info = sample_status_info(pool_name, guid);
                    info.status.state = ArrayState::Degraded;
                    info.status.recent_jobs = vec![
                        CompletedJob {
                            boot_id: 1,
                            job_id: 2,
                            outcome: JobOutcome::Scrub {
                                report: ScrubReport {
                                    progress: Progress {
                                        kind: OpKind::Scrub,
                                        unit: OpUnit::Bytes,
                                        cursor: 4,
                                        total: 10,
                                        done: false,
                                    },
                                    clean_bytes: 4,
                                    repaired_parity: 0,
                                    repaired_bytes: 0,
                                    repairs: Default::default(),
                                    aborted: true,
                                },
                            },
                            terminal: JobTerminalState::Cancelled,
                            duration_ms: 15,
                            finished_at_unix_ms: 0,
                        },
                        CompletedJob {
                            boot_id: 1,
                            job_id: 3,
                            outcome: JobOutcome::Verify {
                                report: VerifyReport {
                                    progress: Progress {
                                        kind: OpKind::Verify,
                                        unit: OpUnit::Bytes,
                                        cursor: 10,
                                        total: 10,
                                        done: true,
                                    },
                                    clean_bytes: 8,
                                    mismatched_bytes: 2,
                                    mismatches: Default::default(),
                                    aborted: false,
                                },
                            },
                            terminal: JobTerminalState::Succeeded,
                            duration_ms: 25,
                            finished_at_unix_ms: 0,
                        },
                        CompletedJob {
                            boot_id: 1,
                            job_id: 4,
                            outcome: JobOutcome::Rebuild {
                                disk: "data-0".into(),
                                guid: None,
                                dev_path: "/dev/null".into(),
                                report: DataRebuildReport {
                                    target: DiskRef::Data(0),
                                    progress: Progress {
                                        kind: OpKind::Rebuild,
                                        unit: OpUnit::Bytes,
                                        cursor: 10,
                                        total: 10,
                                        done: rebuild_terminal.is_ok(),
                                    },
                                    read_errors: rebuild_read_errors,
                                },
                            },
                            terminal: rebuild_terminal.clone(),
                            duration_ms: 35,
                            finished_at_unix_ms: 0,
                        },
                    ];
                    RpcResponse::Status(info)
                }
                OnlineMockMode::Conflict => locked(),
                OnlineMockMode::Error => RpcResponse::Error {
                    code: RpcErrorCode::PermissionDenied,
                    message: "status denied".into(),
                },
            },
            RpcRequest::Events {
                since_seq,
                limit,
                wait_ms,
            } => {
                if limit == Some(0) {
                    return RpcResponse::Events {
                        events: Vec::new(),
                        latest_seq: 1,
                        missed: 0,
                        boot_id: 1,
                    };
                }
                match mode {
                    OnlineMockMode::Ok | OnlineMockMode::Attention if wait_ms.is_some() => {
                        let seq = since_seq.unwrap_or(1) + 1;
                        RpcResponse::Events {
                            events: vec![ArrayEvent {
                                seq,
                                boot_id: 1,
                                timestamp_unix_ms: 1_700_000_000_002,
                                uptime_ms: 2_000,
                                severity: Severity::Info,
                                kind: EventKind::StopPhase {
                                    phase: StopPhaseKind::Complete,
                                    detail: "stopped cleanly".into(),
                                },
                            }],
                            latest_seq: seq,
                            missed: 0,
                            boot_id: 1,
                        }
                    }
                    OnlineMockMode::Ok | OnlineMockMode::Attention => RpcResponse::Events {
                        events: vec![sample_event(6, 1, OpKind::Scrub)],
                        latest_seq: 6,
                        missed: 0,
                        boot_id: 1,
                    },
                    OnlineMockMode::Conflict => locked(),
                    OnlineMockMode::Error => RpcResponse::Error {
                        code: RpcErrorCode::PermissionDenied,
                        message: "events denied".into(),
                    },
                }
            }
            RpcRequest::TelemetryHistory { .. } => RpcResponse::TelemetryHistory {
                boot_id: 1,
                samples: Vec::new(),
            },
            RpcRequest::Stop { .. } => match mode {
                OnlineMockMode::Ok | OnlineMockMode::Attention => RpcResponse::Ok,
                OnlineMockMode::Conflict => RpcResponse::Conflict(ConflictReason::MountedVdevs {
                    vdevs: vec![(
                        "data-0".into(),
                        vec![VdevMount {
                            mountpoint: "/mnt/data0".into(),
                            fstype: "xfs".into(),
                            read_only: false,
                            source: "/dev/ublkb0".into(),
                        }],
                    )],
                }),
                OnlineMockMode::Error => RpcResponse::Error {
                    code: RpcErrorCode::PermissionDenied,
                    message: "stop denied".into(),
                },
            },
            RpcRequest::Scrub { verify_only } => match mode {
                OnlineMockMode::Ok | OnlineMockMode::Attention => RpcResponse::Accepted {
                    job: Some(JobHandle::new(
                        if verify_only {
                            OpKind::Verify
                        } else {
                            OpKind::Scrub
                        },
                        1,
                        if verify_only { 3 } else { 2 },
                    )),
                },
                OnlineMockMode::Conflict => locked(),
                OnlineMockMode::Error => RpcResponse::Error {
                    code: RpcErrorCode::InvalidState,
                    message: "scrub rejected".into(),
                },
            },
            RpcRequest::JobControl { .. } => match mode {
                OnlineMockMode::Ok | OnlineMockMode::Attention => RpcResponse::Ok,
                OnlineMockMode::Conflict => locked(),
                OnlineMockMode::Error => RpcResponse::Error {
                    code: RpcErrorCode::NotFound,
                    message: "no active job".into(),
                },
            },
            RpcRequest::PreviewPlan { action } => match mode {
                OnlineMockMode::Error => RpcResponse::Error {
                    code: RpcErrorCode::InvalidState,
                    message: "plan rejected".into(),
                },
                _ => RpcResponse::Plan(ActionPlan {
                    summary: format!("plan {action:?}"),
                    config_seqno: 1,
                    target_fingerprint: "a".repeat(32),
                    impacts: Vec::new(),
                    required_confirmations: ConfirmFlags::default(),
                }),
            },
            RpcRequest::Execute { .. } => {
                execute_calls.fetch_add(1, Ordering::Relaxed);
                match mode {
                    OnlineMockMode::Ok | OnlineMockMode::Attention => RpcResponse::Accepted {
                        job: Some(JobHandle::new(OpKind::Rebuild, 1, 4)),
                    },
                    OnlineMockMode::Conflict => RpcResponse::Conflict(ConflictReason::StalePlan {
                        expected: "a".repeat(32),
                        current: "b".repeat(32),
                    }),
                    OnlineMockMode::Error => RpcResponse::Error {
                        code: RpcErrorCode::InvalidState,
                        message: "execute rejected".into(),
                    },
                }
            }
        }
    })
    .unwrap()
}

#[test]
fn cli_online_envelope_and_exit_class_matrix() {
    use crate::cli_offline::cli_matrix_harness::{
        CellExpect, ConflictCheck, EmitMode, JsonCheck, assert_cli_cell,
        assert_cli_cell_with_poll_interval,
    };
    use ferraid_core::meta::Guid;
    use ferraid_proto::rpc::ConflictReason;
    use ferraid_proto::status::JobTerminalState;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let run_dir = short_tempdir();
    let host_dir = tempdir();
    let guid = Guid([0xa1; 16]);
    let (admin_sock, _) = write_test_runtime_meta(run_dir.path(), guid, "onlinepool");

    let mode_slot = Arc::new(Mutex::new(OnlineMockMode::Ok));
    let exec_calls = Arc::new(AtomicUsize::new(0));
    let server = spawn_online_matrix_server(
        &admin_sock,
        "onlinepool",
        guid,
        Arc::clone(&mode_slot),
        Arc::clone(&exec_calls),
        JobTerminalState::Succeeded,
        1,
    );

    let is_pool_locked: ConflictCheck = |c| {
        matches!(
            c,
            Some(ConflictReason::PoolLocked {
                holder_pid: Some(4242)
            })
        )
    };
    let is_mounted_vdevs: ConflictCheck = |c| {
        matches!(
            c,
            Some(ConflictReason::MountedVdevs { vdevs })
                if vdevs.len() == 1 && vdevs[0].0 == "data-0"
        )
    };
    let is_stale_plan: ConflictCheck = |c| matches!(c, Some(ConflictReason::StalePlan { .. }));

    struct SyncRow<'a> {
        verb: &'a str,
        sub_args: &'a [&'a str],
        attention_data_check: Option<JsonCheck>,
        conflict_check: ConflictCheck,
        ok_data_check: JsonCheck,
    }

    // 1. All 11 mock-UDS online verbs (explicitly excluding kernel/streaming verbs:
    //    `up`, `serve`, `top`, `events -f`, `internal`).
    let sync_rows: &[SyncRow<'_>] = &[
        SyncRow {
            verb: "status",
            sub_args: &["status", "onlinepool"],
            attention_data_check: Some(|d| {
                assert_eq!(d["status"]["array_name"], "onlinepool");
                assert_eq!(d["status"]["state"], "degraded");
            }),
            conflict_check: is_pool_locked,
            ok_data_check: |d| {
                // Inner `StatusInfo::status` nests under `data.status` without key collision.
                assert_eq!(d["status"]["array_name"], "onlinepool");
            },
        },
        SyncRow {
            verb: "events",
            sub_args: &["events", "onlinepool", "--since", "5", "--limit", "10"],
            attention_data_check: None,
            conflict_check: is_pool_locked,
            ok_data_check: |d| {
                assert_eq!(d["latest_seq"], 6);
                assert_eq!(d["events"].as_array().unwrap().len(), 1);
            },
        },
        SyncRow {
            verb: "down",
            sub_args: &["down", "onlinepool", "--timeout", "5"],
            attention_data_check: None,
            // Do NOT pin Bug #4's `"Error: error:"` prefix — assert exit 3,
            // JSON ConflictReason::MountedVdevs, and ANSI-free non-empty plain stderr.
            conflict_check: is_mounted_vdevs,
            ok_data_check: |d| assert_eq!(d["pool"], "onlinepool"),
        },
        SyncRow {
            verb: "scrub",
            sub_args: &["scrub", "onlinepool", "--no-wait"],
            attention_data_check: None,
            conflict_check: is_pool_locked,
            ok_data_check: |d| {
                assert_eq!(d["job"], "scrub");
                assert_eq!(d["waited"], false);
            },
        },
        SyncRow {
            verb: "scrub --verify-only",
            sub_args: &["scrub", "onlinepool", "--verify-only", "--no-wait"],
            attention_data_check: None,
            conflict_check: is_pool_locked,
            ok_data_check: |d| {
                assert_eq!(d["job"], "verify");
                assert_eq!(d["waited"], false);
            },
        },
        SyncRow {
            verb: "cancel",
            sub_args: &["cancel", "onlinepool", "scrub"],
            attention_data_check: None,
            conflict_check: is_pool_locked,
            ok_data_check: |d| {
                assert_eq!(d["action"], "cancel");
                assert_eq!(d["job"], "scrub");
            },
        },
        SyncRow {
            verb: "pause",
            sub_args: &["pause", "onlinepool", "scrub"],
            attention_data_check: None,
            conflict_check: is_pool_locked,
            ok_data_check: |d| {
                assert_eq!(d["action"], "pause");
                assert_eq!(d["job"], "scrub");
            },
        },
        SyncRow {
            verb: "resume",
            sub_args: &["resume", "onlinepool", "scrub"],
            attention_data_check: None,
            conflict_check: is_pool_locked,
            ok_data_check: |d| {
                assert_eq!(d["action"], "resume");
                assert_eq!(d["job"], "scrub");
            },
        },
        SyncRow {
            verb: "disk fail",
            sub_args: &["disk", "fail", "onlinepool", "data-0", "--yes"],
            attention_data_check: None,
            conflict_check: is_stale_plan,
            ok_data_check: |d| {
                assert_eq!(d["pool"], "onlinepool");
                assert_eq!(d["disk"], "data-0");
            },
        },
        SyncRow {
            verb: "disk replace",
            sub_args: &[
                "disk",
                "replace",
                "onlinepool",
                "data-0",
                "/dev/null",
                "--no-wait",
                "--yes",
            ],
            attention_data_check: None,
            conflict_check: is_stale_plan,
            ok_data_check: |d| {
                assert_eq!(d["job"], "rebuild");
                assert_eq!(d["waited"], false);
                assert_eq!(d["new_dev"], "/dev/null");
            },
        },
        SyncRow {
            verb: "disk reattach",
            sub_args: &[
                "disk",
                "reattach",
                "onlinepool",
                "data-0",
                "--no-wait",
                "--yes",
            ],
            attention_data_check: None,
            conflict_check: is_stale_plan,
            ok_data_check: |d| {
                assert_eq!(d["job"], "rebuild");
                assert_eq!(d["waited"], false);
            },
        },
    ];

    let mut total_cells = 0usize;
    for row in sync_rows {
        let mut outcomes = vec![
            (
                OnlineMockMode::Ok,
                CellExpect::ok(row.verb, row.ok_data_check),
            ),
            (
                OnlineMockMode::Conflict,
                CellExpect::conflict(row.verb, row.conflict_check),
            ),
            (OnlineMockMode::Error, CellExpect::error(row.verb)),
        ];
        if let Some(att_check) = row.attention_data_check {
            outcomes.insert(
                1,
                (
                    OnlineMockMode::Attention,
                    CellExpect::attention(row.verb, att_check),
                ),
            );
        }

        for (mock_mode, expect) in outcomes {
            *mode_slot.lock().unwrap() = mock_mode;
            for emit in EmitMode::ALL {
                assert_cli_cell(run_dir.path(), host_dir.path(), row.sub_args, emit, &expect);
                total_cells += 1;
            }
        }
    }

    // 2. Online mutating verbs `--dry-run` parity across {human, --plain, --json}.
    *mode_slot.lock().unwrap() = OnlineMockMode::Ok;
    exec_calls.store(0, Ordering::Relaxed);
    let online_dry_runs: &[(&str, &[&str])] = &[
        (
            "disk fail",
            &["disk", "fail", "onlinepool", "data-0", "--dry-run"],
        ),
        (
            "disk replace",
            &[
                "disk",
                "replace",
                "onlinepool",
                "data-0",
                "/dev/null",
                "--dry-run",
            ],
        ),
        (
            "disk reattach",
            &["disk", "reattach", "onlinepool", "data-0", "--dry-run"],
        ),
    ];
    for &(verb, sub_args) in online_dry_runs {
        let expect = CellExpect::dry_run(verb);
        for emit in EmitMode::ALL {
            assert_cli_cell(run_dir.path(), host_dir.path(), sub_args, emit, &expect);
            total_cells += 1;
        }
    }
    assert_eq!(
        exec_calls.load(Ordering::Relaxed),
        0,
        "online --dry-run must never send RpcRequest::Execute"
    );

    // 3. Concurrent wait-mode `Attention(2)` matrix for `scrub`, `scrub --verify-only`,
    //    `disk replace`, and `disk reattach` across {human, --plain, --json}.
    *mode_slot.lock().unwrap() = OnlineMockMode::Attention;
    let run_dir_reattach = short_tempdir();
    let guid_reattach = Guid([0xa2; 16]);
    let (sock_reattach, _) =
        write_test_runtime_meta(run_dir_reattach.path(), guid_reattach, "reattpool");
    let server_reattach = spawn_online_matrix_server(
        &sock_reattach,
        "reattpool",
        guid_reattach,
        Arc::new(Mutex::new(OnlineMockMode::Attention)),
        Arc::new(AtomicUsize::new(0)),
        JobTerminalState::Cancelled,
        0,
    );

    struct WaitAttentionRow<'a> {
        run_dir: &'a Path,
        verb: &'a str,
        sub_args: &'a [&'a str],
        data_check: JsonCheck,
    }

    let wait_attention_rows: &[WaitAttentionRow<'_>] = &[
        WaitAttentionRow {
            run_dir: run_dir.path(),
            verb: "scrub",
            sub_args: &["scrub", "onlinepool"],
            data_check: |d| {
                assert_eq!(d["job"], "scrub");
                assert_eq!(d["waited"], true);
                assert_eq!(d["terminal"]["state"], "cancelled");
            },
        },
        WaitAttentionRow {
            run_dir: run_dir.path(),
            verb: "scrub --verify-only",
            sub_args: &["scrub", "onlinepool", "--verify-only"],
            data_check: |d| {
                assert_eq!(d["job"], "verify");
                assert_eq!(d["waited"], true);
                assert_eq!(d["mismatched_bytes"], 2);
            },
        },
        WaitAttentionRow {
            run_dir: run_dir.path(),
            verb: "disk replace",
            sub_args: &[
                "disk",
                "replace",
                "onlinepool",
                "data-0",
                "/dev/null",
                "--yes",
            ],
            data_check: |d| {
                assert_eq!(d["job"], "rebuild");
                assert_eq!(d["waited"], true);
                assert_eq!(d["rebuild"]["read_errors"], 1);
            },
        },
        WaitAttentionRow {
            run_dir: run_dir_reattach.path(),
            verb: "disk reattach",
            sub_args: &["disk", "reattach", "reattpool", "data-0", "--yes"],
            data_check: |d| {
                assert_eq!(d["job"], "rebuild");
                assert_eq!(d["waited"], true);
                assert_eq!(d["terminal"]["state"], "cancelled");
            },
        },
    ];

    let host_path = host_dir.path();
    std::thread::scope(|s| {
        for row in wait_attention_rows {
            for emit in EmitMode::ALL {
                s.spawn(move || {
                    let expect = CellExpect::attention(row.verb, row.data_check);
                    assert_cli_cell_with_poll_interval(
                        row.run_dir,
                        host_path,
                        row.sub_args,
                        emit,
                        &expect,
                        Some(Duration::ZERO),
                    );
                });
                total_cells += 1;
            }
        }
    });

    assert_eq!(total_cells, 123, "expected 123 online matrix cells");

    server_reattach.shutdown().unwrap();
    server.shutdown().unwrap();
}

#[test]
fn finish_online_rebuild_prints_started_before_watching_and_leaves_human_summary_only() {
    use super::jobs::finish_online_rebuild_with_io_and_interval;
    use ferraid_core::array::{DataRebuildReport, OpUnit, Progress};
    use ferraid_core::disk_ref::DiskRef;
    use ferraid_core::meta::Guid;
    use ferraid_proto::status::{CompletedJob, JobOutcome, JobTerminalState};
    use std::collections::BTreeMap;

    let run_dir = short_tempdir();
    let guid = Guid([0x63; 16]);
    let (admin_sock, mon_sock) = write_test_runtime_meta(run_dir.path(), guid, "rbpool");

    let server = ipc::serve_fn(&admin_sock, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Status => RpcResponse::Status(with_recent_jobs(
            sample_status_info("rbpool", guid),
            vec![CompletedJob {
                boot_id: 1,
                job_id: 4,
                outcome: JobOutcome::Rebuild {
                    disk: "data-0".into(),
                    guid: None,
                    dev_path: "/dev/sdf".into(),
                    report: DataRebuildReport {
                        target: DiskRef::Data(0),
                        progress: Progress {
                            kind: OpKind::Rebuild,
                            unit: OpUnit::Bytes,
                            cursor: 8,
                            total: 8,
                            done: true,
                        },
                        read_errors: 0,
                    },
                },
                terminal: JobTerminalState::Succeeded,
                duration_ms: 250,
                finished_at_unix_ms: 0,
            }],
        )),
        _ => RpcResponse::Ok,
    })
    .unwrap();

    let target = KnownPool {
        pool_guid: guid,
        pool_name: "rbpool".into(),
        liveness: PoolLiveness::Live,
        runtime_meta: None,
        admin_sock,
        mon_sock,
        meta: None,
        config_seqno: 1,
        config_epoch: 0,
        locality: PoolLocality::Local,
        member_paths: BTreeMap::new(),
        config_replica_count: 0,
        config_redundancy_warning: None,
        rebuild_pending: false,
    };

    let human_yes = PlanConfirmArgs {
        dry_run: false,
        yes: true,
        json: false,
        style: RenderStyle::PLAIN,
    };

    let reb_handle = JobHandle::new(OpKind::Rebuild, 1, 4);

    // 1. Wait mode replace: prints started line BEFORE watching progress; `human` has summary ONLY.
    let mut pre_out = Vec::new();
    let outcome = finish_online_rebuild_with_io_and_interval(
        &target,
        "data-0",
        Some(Path::new("/dev/sdf")),
        reb_handle,
        false,
        human_yes,
        &mut pre_out,
        Duration::ZERO,
    )
    .unwrap();
    let pre_s = String::from_utf8(pre_out).unwrap();
    let started_pos = pre_s
        .find("rebuild of data-0 onto /dev/sdf started in pool 'rbpool'")
        .expect("started line must be printed before watching progress");
    let watch_pos = pre_s
        .find("watching progress")
        .expect("watching progress line must follow started line");
    assert!(
        started_pos < watch_pos,
        "started line must appear before watching progress:\n{pre_s}"
    );
    let mut final_out = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&outcome, false, &mut final_out).unwrap(),
        0
    );
    let final_s = String::from_utf8(final_out).unwrap();
    assert!(
        final_s.starts_with("rebuild complete:\n"),
        "post-wait human output must start with completion summary:\n{final_s}"
    );
    assert!(
        !final_s.contains("started in pool"),
        "post-wait human output must not repeat started line:\n{final_s}"
    );

    // 2. Wait mode reattach (`new_dev == None`): same ordering guarantee.
    let mut pre_reattach = Vec::new();
    let outcome_reattach = finish_online_rebuild_with_io_and_interval(
        &target,
        "data-0",
        None,
        reb_handle,
        false,
        human_yes,
        &mut pre_reattach,
        Duration::ZERO,
    )
    .unwrap();
    let pre_re_s = String::from_utf8(pre_reattach).unwrap();
    let re_started = pre_re_s
        .find("full rebuild of data-0 onto its recorded device started in pool 'rbpool'")
        .expect("reattach started line must be printed before watching progress");
    let re_watch = pre_re_s
        .find("watching progress")
        .expect("watching progress must follow reattach started line");
    assert!(re_started < re_watch, "got:\n{pre_re_s}");
    let mut final_re = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&outcome_reattach, false, &mut final_re).unwrap(),
        0
    );
    let final_re_s = String::from_utf8(final_re).unwrap();
    assert!(final_re_s.starts_with("rebuild complete:\n"));
    assert!(!final_re_s.contains("started in pool"));

    // 3. `--no-wait` mode: pre_out is empty and `human` contains started + poll guidance.
    let mut pre_nw = Vec::new();
    let outcome_nw = finish_online_rebuild_with_io_and_interval(
        &target,
        "data-0",
        Some(Path::new("/dev/sdf")),
        reb_handle,
        true,
        human_yes,
        &mut pre_nw,
        Duration::ZERO,
    )
    .unwrap();
    assert!(pre_nw.is_empty(), "no-wait must not pre-print to stdout");
    let mut nw_out = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&outcome_nw, false, &mut nw_out).unwrap(),
        0
    );
    let nw_s = String::from_utf8(nw_out).unwrap();
    assert!(nw_s.contains("rebuild of data-0 onto /dev/sdf started in pool 'rbpool'"));
    assert!(nw_s.contains("poll `ferraid status rbpool`"));

    // 4. `--json` wait mode: pre_out is empty so JSON envelope on stdout stays clean.
    let mut pre_json = Vec::new();
    let json_yes = PlanConfirmArgs {
        json: true,
        ..human_yes
    };
    let outcome_json = finish_online_rebuild_with_io_and_interval(
        &target,
        "data-0",
        Some(Path::new("/dev/sdf")),
        reb_handle,
        false,
        json_yes,
        &mut pre_json,
        Duration::ZERO,
    )
    .unwrap();
    assert!(pre_json.is_empty(), "json mode must not emit human lines");
    let mut json_buf = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&outcome_json, true, &mut json_buf).unwrap(),
        0
    );
    let env: serde_json::Value = serde_json::from_slice(&json_buf).unwrap();
    assert_eq!(env["status"], "ok");
    assert_eq!(env["data"]["waited"], true);
    assert_eq!(env["data"]["rebuild"]["rebuilt_bytes"], 8);

    server.shutdown().unwrap();
}

#[test]
fn finish_online_parity_sync_replacement_reports_sync_outcome_and_json() {
    use super::jobs::finish_online_rebuild_with_io_and_interval;
    use ferraid_core::array::{OpUnit, ParitySyncReport, Progress};
    use ferraid_core::meta::Guid;
    use ferraid_proto::status::{CompletedJob, JobOutcome, JobTerminalState};
    use std::collections::BTreeMap;

    let run_dir = short_tempdir();
    let guid = Guid([0x66; 16]);
    let disk_guid = Guid([0x77; 16]);
    let (admin_sock, mon_sock) = write_test_runtime_meta(run_dir.path(), guid, "pspool");

    let server = ipc::serve_fn(&admin_sock, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Status => RpcResponse::Status(with_recent_jobs(
            sample_status_info("pspool", guid),
            vec![CompletedJob {
                boot_id: 1,
                job_id: 8,
                outcome: JobOutcome::SyncParity {
                    disks: "parity-0".into(),
                    guid: Some(disk_guid),
                    dev_path: Some("/dev/sdg".into()),
                    report: ParitySyncReport {
                        progress: Progress {
                            kind: OpKind::SyncParity,
                            unit: OpUnit::Bytes,
                            cursor: 16,
                            total: 16,
                            done: true,
                        },
                        read_errors: 0,
                        active_disks: 0,
                        promoted_disks: 1,
                        failed_disks: 0,
                        active_slot_mask: 0,
                    },
                },
                terminal: JobTerminalState::Succeeded,
                duration_ms: 200,
                finished_at_unix_ms: 0,
            }],
        )),
        _ => RpcResponse::Ok,
    })
    .unwrap();

    let target = KnownPool {
        pool_guid: guid,
        pool_name: "pspool".into(),
        liveness: PoolLiveness::Live,
        runtime_meta: None,
        admin_sock,
        mon_sock,
        meta: None,
        config_seqno: 1,
        config_epoch: 0,
        locality: PoolLocality::Local,
        member_paths: BTreeMap::new(),
        config_replica_count: 0,
        config_redundancy_warning: None,
        rebuild_pending: false,
    };

    let sync_handle = JobHandle::new(OpKind::SyncParity, 1, 8);
    let mut pre_out = Vec::new();
    let human_yes = PlanConfirmArgs {
        dry_run: false,
        yes: true,
        json: false,
        style: RenderStyle::PLAIN,
    };
    let outcome = finish_online_rebuild_with_io_and_interval(
        &target,
        "parity-0",
        Some(Path::new("/dev/sdg")),
        sync_handle,
        false,
        human_yes,
        &mut pre_out,
        Duration::ZERO,
    )
    .unwrap();
    let pre_s = String::from_utf8(pre_out).unwrap();
    assert!(
        pre_s.contains("parity sync of parity-0 onto /dev/sdg started in pool 'pspool'"),
        "got:\n{pre_s}"
    );
    let mut final_out = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&outcome, false, &mut final_out).unwrap(),
        0
    );
    let final_s = String::from_utf8(final_out).unwrap();
    assert!(
        final_s.starts_with("parity sync complete:\n"),
        "got:\n{final_s}"
    );
    assert!(
        final_s.contains("parity-0 (777777777777) (now on /dev/sdg)"),
        "got:\n{final_s}"
    );

    let mut pre_json = Vec::new();
    let outcome_json = finish_online_rebuild_with_io_and_interval(
        &target,
        "parity-0",
        Some(Path::new("/dev/sdg")),
        sync_handle,
        false,
        PlanConfirmArgs {
            json: true,
            ..human_yes
        },
        &mut pre_json,
        Duration::ZERO,
    )
    .unwrap();
    assert!(pre_json.is_empty());
    let mut json_buf = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&outcome_json, true, &mut json_buf).unwrap(),
        0
    );
    let env: serde_json::Value = serde_json::from_slice(&json_buf).unwrap();
    assert_eq!(env["data"]["job"], "sync");
    assert_eq!(env["data"]["sync"]["synced_bytes"], 16);
    assert_eq!(env["data"]["sync"]["dev_path"], "/dev/sdg");
    assert_eq!(env["data"]["sync"]["promoted_disks"], 1);

    server.shutdown().unwrap();
}

#[test]
fn cmd_disk_fail_emits_data_degraded_rw_note_only_for_data_disks() {
    use ferraid_core::meta::Guid;
    use ferraid_proto::rpc::ActionPlan;

    let run_dir = short_tempdir();
    let host_dir = tempdir();
    let guid = Guid([0x64; 16]);
    let (sock, _) = write_test_runtime_meta(run_dir.path(), guid, "failpool");

    let server = ipc::serve_fn(&sock, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::PreviewPlan {
            action: PlanAction::DiskFail { ref disk },
        } => {
            // Simulate daemon resolving a GUID prefix to canonical `data-1` in plan.summary.
            let resolved = if disk == "deadbeef1234" {
                "data-1"
            } else {
                disk.as_str()
            };
            RpcResponse::Plan(ActionPlan {
                summary: format!("mark disk '{resolved}' failed in pool 'failpool'"),
                config_seqno: 2,
                target_fingerprint: "c".repeat(64),
                impacts: Vec::new(),
                required_confirmations: ConfirmFlags::default(),
            })
        }
        RpcRequest::Execute {
            action: PlanAction::DiskReplace { .. } | PlanAction::DiskReattach { .. },
            ..
        } => RpcResponse::Accepted {
            job: Some(JobHandle::new(OpKind::Rebuild, 1, 2)),
        },
        RpcRequest::Execute { .. } => RpcResponse::Ok,
        RpcRequest::Scrub { verify_only } => RpcResponse::Accepted {
            job: Some(JobHandle::new(
                if verify_only {
                    OpKind::Verify
                } else {
                    OpKind::Scrub
                },
                1,
                3,
            )),
        },
        _ => RpcResponse::Ok,
    })
    .unwrap();

    let human_yes = PlanConfirmArgs {
        dry_run: false,
        yes: true,
        json: false,
        style: RenderStyle::PLAIN,
    };

    // 1. Failing a data disk by label includes degraded R/W parity note.
    let out_data = cmd_disk_fail(
        "failpool",
        "data-0",
        human_yes,
        Some(run_dir.path()),
        Some(host_dir.path()),
    )
    .unwrap();
    let mut buf_data = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&out_data, false, &mut buf_data).unwrap(),
        0
    );
    let txt_data = String::from_utf8(buf_data).unwrap();
    assert!(txt_data.contains("disk data-0 marked failed in pool 'failpool'"));
    assert!(
        txt_data.contains("reads and writes on this data volume continue via parity"),
        "expected degraded R/W note:\n{txt_data}"
    );
    assert!(
        !txt_data.contains("-EIO") && !txt_data.contains("ro,norecovery"),
        "obsolete write -EIO / ro,norecovery warning must not appear:\n{txt_data}"
    );

    // 2. Failing a data disk addressed by GUID prefix still detects Data role via plan.summary.
    let out_guid = cmd_disk_fail(
        "failpool",
        "deadbeef1234",
        human_yes,
        Some(run_dir.path()),
        Some(host_dir.path()),
    )
    .unwrap();
    let mut buf_guid = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&out_guid, false, &mut buf_guid).unwrap(),
        0
    );
    let txt_guid = String::from_utf8(buf_guid).unwrap();
    assert!(txt_guid.contains("disk deadbeef1234 marked failed in pool 'failpool'"));
    assert!(
        txt_guid.contains("reads and writes on this data volume continue via parity"),
        "expected data note when resolved via plan.summary:\n{txt_guid}"
    );

    // 3. Failing a parity disk omits the data-volume degraded R/W note.
    let out_par = cmd_disk_fail(
        "failpool",
        "parity-0",
        human_yes,
        Some(run_dir.path()),
        Some(host_dir.path()),
    )
    .unwrap();
    let mut buf_par = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&out_par, false, &mut buf_par).unwrap(),
        0
    );
    let txt_par = String::from_utf8(buf_par).unwrap();
    assert!(txt_par.contains("disk parity-0 marked failed in pool 'failpool'"));
    assert!(
        !txt_par.contains("reads and writes on this data volume"),
        "parity fail must not emit data-volume -EIO/remount note:\n{txt_par}"
    );

    // 4. Direct unit coverage of `infer_failed_disk_role` across target.meta GUID prefix,
    //    plan.summary (e.g. device-path selector), and opaque fallback.
    {
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ArrayMeta, DEFAULT_IO_ALIGN, MemberMeta, MemberRole,
            PayloadPartUuid, PoolGuid, PoolName,
        };
        use ferraid_core::parity::{DataSlot, ParityKind};
        use std::collections::BTreeMap;

        let d0_guid = Guid([0x1a; 16]);
        let p0_guid = Guid([0x2b; 16]);
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::OnDisk,
            array_guid: PoolGuid::try_from(guid).unwrap(),
            array_name: PoolName::new("failpool").unwrap(),
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    PayloadPartUuid::try_from(d0_guid).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    None,
                ),
                MemberMeta::new_parity(
                    PayloadPartUuid::try_from(p0_guid).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    1 << 20,
                    0,
                    None,
                    None,
                ),
            ],
        };
        let kp_with_meta = KnownPool {
            pool_guid: guid,
            pool_name: "failpool".into(),
            liveness: PoolLiveness::Live,
            runtime_meta: None,
            admin_sock: PathBuf::new(),
            mon_sock: PathBuf::new(),
            meta: Some(meta),
            config_seqno: 1,
            config_epoch: 0,
            locality: PoolLocality::Local,
            member_paths: BTreeMap::new(),
            config_replica_count: 0,
            config_redundancy_warning: None,
            rebuild_pending: false,
        };
        assert_eq!(
            infer_failed_disk_role(&kp_with_meta, "1a1a1a1a", "generic summary"),
            Some(MemberRole::Data)
        );
        assert_eq!(
            infer_failed_disk_role(&kp_with_meta, "2b2b2b2b", "generic summary"),
            Some(MemberRole::Parity)
        );
        assert_eq!(
            infer_failed_disk_role(
                &kp_with_meta,
                "/dev/sdb",
                "mark disk 'data-0' failed in pool 'failpool'"
            ),
            Some(MemberRole::Data)
        );
        assert_eq!(
            infer_failed_disk_role(
                &kp_with_meta,
                "/dev/sdc",
                "mark disk 'parity-0' failed in pool 'failpool'"
            ),
            Some(MemberRole::Parity)
        );
        assert_eq!(
            infer_failed_disk_role(&kp_with_meta, "opaque-selector", "generic summary"),
            None
        );
    }

    server.shutdown().unwrap();
}

#[test]
fn top_plain_seeds_tick_one_from_fresh_history_and_falls_back_on_error_or_stale() {
    use ferraid_core::meta::Guid;
    use ferraid_proto::rpc::{ArrayLiveTotals, MetricsSample, RpcErrorCode};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let run_dir = short_tempdir();
    let guid = Guid([0x35; 16]);
    let (admin_sock, mon_sock) = write_test_runtime_meta(run_dir.path(), guid, "seedpool");

    let seed_sample = |uptime_ms: u64| MetricsSample {
        uptime_ms,
        dirty_regions: 1,
        array_totals: ArrayLiveTotals {
            guest_read_iops: 100,
            guest_write_iops: 50,
            guest_read_bps: 12 << 20,
            guest_write_bps: 4 << 20,
            dev_read_iops: 200,
            dev_write_iops: 150,
            dev_read_bps: 24 << 20,
            dev_write_bps: 12 << 20,
            intent_writes_per_sec: 10,
            intent_bps: 40 << 10,
            write_amp_x100: Some(300),
            guest_p50_us: Some(500),
            guest_p99_us: Some(2_500),
            dev_p50_us: Some(300),
            dev_p99_us: Some(1_200),
        },
        disk_rates: Vec::new(),
        vdev_rates: Vec::new(),
    };

    enum HistoryMode {
        Fresh,
        Stale,
        WrongBootId,
        InvalidRequest,
        Empty,
    }

    let mode = Arc::new(Mutex::new(HistoryMode::Fresh));
    let status_calls = Arc::new(AtomicUsize::new(0));
    let mode_bg = Arc::clone(&mode);
    let calls_bg = Arc::clone(&status_calls);

    let server = ipc::serve_fn(&mon_sock, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::TelemetryHistory {
            since_uptime_ms: None,
            limit: Some(1),
        } => match *mode_bg.lock().unwrap() {
            HistoryMode::Fresh => RpcResponse::TelemetryHistory {
                boot_id: 7,
                samples: vec![seed_sample(9_000)],
            },
            HistoryMode::Stale => RpcResponse::TelemetryHistory {
                boot_id: 7,
                samples: vec![seed_sample(4_000)],
            },
            HistoryMode::WrongBootId => RpcResponse::TelemetryHistory {
                boot_id: 6,
                samples: vec![seed_sample(9_500)],
            },
            HistoryMode::InvalidRequest => RpcResponse::Error {
                code: RpcErrorCode::InvalidRequest,
                message: "unknown rpc".into(),
            },
            HistoryMode::Empty => RpcResponse::TelemetryHistory {
                boot_id: 7,
                samples: Vec::new(),
            },
        },
        RpcRequest::Status => {
            let n = calls_bg.fetch_add(1, Ordering::Relaxed);
            if n == 0 {
                RpcResponse::Status(sample_status_with_metrics(
                    guid,
                    "seedpool",
                    ArrayState::Healthy,
                    7,
                    10_000,
                    1,
                    0,
                    0,
                    0,
                    None,
                ))
            } else {
                RpcResponse::Status(sample_status_with_metrics(
                    guid,
                    "seedpool",
                    ArrayState::Healthy,
                    7,
                    11_000,
                    2,
                    8 << 20,
                    4 << 20,
                    8 << 20,
                    Some(1_500),
                ))
            }
        }
        other => panic!("unexpected rpc: {other:?}"),
    })
    .unwrap();

    // 1. Fresh same-boot tick (age 1_000 ms <= 5_000 ms) seeds tick 1; tick 2 uses live delta.
    let mut out = Vec::new();
    let rc = run_watch_plain_with_interval(
        &admin_sock,
        &mon_sock,
        Duration::ZERO,
        false,
        Some(2),
        &mut out,
    )
    .unwrap();
    assert_eq!(rc, ExitClass::Ok);
    let txt = String::from_utf8(out).unwrap();
    assert!(txt.is_ascii() && !txt.contains('\x1b'));
    let lines: Vec<&str> = txt.lines().collect();
    assert_eq!(lines.len(), 2, "got:\n{txt}");
    assert!(
        lines[0].contains("guest_rw_mib_s=12.0/4.0")
            && lines[0].contains("phys_rw_mib_s=24.0/12.0")
            && lines[0].contains("amp=3.00x")
            && lines[0].contains("guest_p99_ms=2.5")
            && lines[0].contains("disk_p99_ms=1.2"),
        "tick 1 must render seeded daemon rates:\n{}",
        lines[0]
    );
    assert!(
        lines[1].contains("guest_rw_mib_s=8.0/4.0") && lines[1].contains("dirty=2"),
        "tick 2 must use normal live delta:\n{}",
        lines[1]
    );

    // 2. Stale (> 5_000 ms), mismatched boot_id, InvalidRequest, and empty history all fall back cleanly.
    for (label, m) in [
        ("stale", HistoryMode::Stale),
        ("wrong_boot", HistoryMode::WrongBootId),
        ("invalid_request", HistoryMode::InvalidRequest),
        ("empty", HistoryMode::Empty),
    ] {
        *mode.lock().unwrap() = m;
        status_calls.store(0, Ordering::Relaxed);
        let mut buf = Vec::new();
        let rc = run_watch_plain_with_interval(
            &admin_sock,
            &mon_sock,
            Duration::ZERO,
            false,
            Some(1),
            &mut buf,
        )
        .unwrap();
        assert_eq!(rc, ExitClass::Ok, "{label}");
        let line = String::from_utf8(buf).unwrap();
        assert!(
            line.contains("guest_rw_mib_s=0.0/0.0") && line.contains("phys_rw_mib_s=0.0/0.0"),
            "{label} must fall back to zero tick-1:\n{line}"
        );
    }

    server.shutdown().unwrap();
}

#[test]
fn online_status_json_and_pool_summary_matches_outcome() {
    use ferraid_core::meta::Guid;
    use std::collections::BTreeMap;

    let run_dir = short_tempdir();
    let host_dir = tempdir();
    let guid = Guid([0x66; 16]);
    let (admin_sock, mon_sock) = write_test_runtime_meta(run_dir.path(), guid, "livepool");

    let active_errs_slot = Arc::new(Mutex::new((0u64, 3u64))); // (active_read_errs, retired_read_errs)
    let active_bg = Arc::clone(&active_errs_slot);
    let server = ipc::serve_fn(&mon_sock, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Status => {
            let mut info = sample_status_info("livepool", guid);
            let (active, retired) = *active_bg.lock().unwrap();
            info.status.members[0].metrics.read_errors = active;
            info.status.stats.read_errors = active + retired;
            RpcResponse::Status(info)
        }
        _ => RpcResponse::Ok,
    })
    .unwrap();

    // 1. Online `status livepool` works without `--scan-disks` and keeps JSON stdout pure.
    let outcome = cmd_status(
        Some("livepool"),
        false,
        true,
        ColorMode::Never,
        &ScanConfig::empty(),
        Some(run_dir.path()),
        Some(host_dir.path()),
    )
    .unwrap();
    assert_eq!(outcome.exit_code(), 0);
    let mut json_stdout = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&outcome, true, &mut json_stdout).unwrap(),
        0
    );
    let parsed: serde_json::Value = serde_json::from_slice(&json_stdout).unwrap();
    assert_eq!(parsed["status"], "ok");
    assert_eq!(parsed["data"]["status"]["array_name"], "livepool");

    // 1b. Live-pool IPC fast-path: invalid explicit `--scan-dir` still fails loudly,
    //     while a valid scan dir containing a same-named foreign pool is bypassed
    //     without touching block devices or hitting Ambiguous.
    let bad_dir = host_dir.path().join("does-not-exist");
    let bad_err = cmd_status(
        Some("livepool"),
        false,
        true,
        ColorMode::Never,
        &ScanConfig::only_dir(&bad_dir),
        Some(run_dir.path()),
        Some(host_dir.path()),
    )
    .unwrap_err();
    assert!(
        format!("{bad_err:#}").contains("scan directory"),
        "invalid --scan-dir must fail loudly even for a live pool: {bad_err:#}"
    );

    let foreign_dir = tempdir();
    let foreign_host = tempdir();
    let fd0 = foreign_dir.path().join("fd0.img");
    let fp0 = foreign_dir.path().join("fp0.img");
    make_disk(&fd0, 20 << 20);
    make_disk(&fp0, 20 << 20);
    format_pool_with_options(
        "livepool",
        std::slice::from_ref(&fd0),
        std::slice::from_ref(&fp0),
        64 << 10,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(foreign_host.path().to_path_buf()),
            ..Default::default()
        },
    )
    .unwrap();
    // Named live `status livepool` short-circuits via `discover_local_pools`
    // (zero disk scan, so the same-named foreign pool in `foreign_dir` does not
    // trigger Ambiguous).
    let fast_outcome = cmd_status(
        Some("livepool"),
        false,
        true,
        ColorMode::Never,
        &ScanConfig::only_dir(foreign_dir.path()),
        Some(run_dir.path()),
        Some(host_dir.path()),
    )
    .unwrap();
    assert_eq!(fast_outcome.exit_code(), 0);

    // 2. `build_pool_summary` uses `outcome == NeedsAttention`:
    //    retired-only errors stay `healthy` (exit 0); active member errors become `healthy (warnings)` (exit 2).
    let kp = KnownPool {
        pool_guid: guid,
        pool_name: "livepool".into(),
        liveness: PoolLiveness::Live,
        runtime_meta: None,
        admin_sock,
        mon_sock,
        meta: None,
        config_seqno: 1,
        config_epoch: 0,
        locality: PoolLocality::Local,
        member_paths: BTreeMap::new(),
        config_replica_count: 0,
        config_redundancy_warning: None,
        rebuild_pending: false,
    };
    let retired_summary = build_pool_summary(&kp);
    assert_eq!(retired_summary.exit_code, ExitClass::Ok);
    assert_eq!(retired_summary.health_kind, PoolHealthBadge::Ok);
    assert_eq!(retired_summary.health, "healthy");

    *active_errs_slot.lock().unwrap() = (1, 3);
    let active_summary = build_pool_summary(&kp);
    assert_eq!(active_summary.exit_code, ExitClass::Attention);
    assert_eq!(active_summary.health_kind, PoolHealthBadge::Warn);
    assert_eq!(active_summary.health, "healthy (warnings)");

    server.shutdown().unwrap();
}

#[test]
fn pool_list_and_offline_status_work_with_always_scan_and_unprivileged_host_config() {
    let dir = tempdir();
    let scan_dir = dir.path().join("devs");
    let host_dir = dir.path().join("host");
    let run_dir = dir.path().join("run");
    std::fs::create_dir_all(&scan_dir).unwrap();
    std::fs::create_dir_all(&host_dir).unwrap();
    std::fs::create_dir_all(&run_dir).unwrap();

    let d0 = scan_dir.join("d0.img");
    let p0 = scan_dir.join("p0.img");
    make_disk(&d0, 20 << 20);
    make_disk(&p0, 20 << 20);
    let rep = format_pool_with_options(
        "stopped_demo",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        64 << 10,
        &CreateOptions {
            config_placement: ConfigPlacement::OnDisk,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(host_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    let short_guid = rep.array_guid.short_hex().to_string();

    // 1. `pool list` with default ScanConfig (no extra scan_dir, unprivileged /sys/block EACCES skipped)
    //    succeeds cleanly from host `config.img` and prints 12-hex GUID + `2 configured`.
    let list_default = cmd_pool_list(
        &ScanConfig::default(),
        Some(&run_dir),
        Some(&host_dir),
        RenderStyle::PLAIN,
    )
    .unwrap();
    let mut list_buf = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&list_default, false, &mut list_buf).unwrap(),
        0
    );
    let list_txt = String::from_utf8(list_buf).unwrap();
    assert!(list_txt.is_ascii() && !list_txt.contains('\x1b'));
    assert!(list_txt.contains(&short_guid), "got:\n{list_txt}");
    assert!(list_txt.contains("2 configured"), "got:\n{list_txt}");

    // 2. `pool list` with `scan_dir` probes devices -> `2/2 found`.
    let list_scanned = cmd_pool_list(
        &ScanConfig::only_dir(&scan_dir),
        Some(&run_dir),
        Some(&host_dir),
        RenderStyle::PLAIN,
    )
    .unwrap();
    let mut list_sc_buf = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&list_scanned, false, &mut list_sc_buf).unwrap(),
        0
    );
    let list_sc_txt = String::from_utf8(list_sc_buf).unwrap();
    assert!(list_sc_txt.contains("2/2 found"), "got:\n{list_sc_txt}");

    // 3. Offline `status stopped_demo` works with default ScanConfig (unprivileged fallback)
    //    and locates member paths automatically when `scan_dir` is included.
    let st_default = cmd_status(
        Some("stopped_demo"),
        false,
        true,
        ColorMode::Never,
        &ScanConfig::default(),
        Some(&run_dir),
        Some(&host_dir),
    )
    .unwrap();
    let mut st_buf = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&st_default, false, &mut st_buf).unwrap(),
        0
    );
    let st_txt = String::from_utf8(st_buf).unwrap();
    assert!(st_txt.is_ascii() && !st_txt.contains('\x1b'));
    assert!(
        st_txt.contains(&format!("pool stopped_demo (guid {short_guid},")),
        "got:\n{st_txt}"
    );
    assert!(st_txt.contains("(device not found)"), "got:\n{st_txt}");

    let st_scanned = cmd_status(
        Some("stopped_demo"),
        false,
        true,
        ColorMode::Never,
        &ScanConfig::only_dir(&scan_dir),
        Some(&run_dir),
        Some(&host_dir),
    )
    .unwrap();
    let mut st_sc_buf = Vec::new();
    assert_eq!(
        crate::output::emit_outcome(&st_scanned, false, &mut st_sc_buf).unwrap(),
        0
    );
    let st_sc_txt = String::from_utf8(st_sc_buf).unwrap();
    assert!(
        st_sc_txt.contains("d0.img") && st_sc_txt.contains("p0.img"),
        "got:\n{st_sc_txt}"
    );
}

#[test]
fn poll_socket_job_with_interval_rejects_boot_id_flip() {
    use super::jobs::poll_socket_job_with_interval;
    use ferraid_core::array::{OpUnit, Progress, ScrubReport};
    use ferraid_core::meta::Guid;
    use ferraid_proto::status::{
        CompletedJob, JobOutcome, JobTerminalState, LiveJobSnapshot, OpProgress, WindowedRate,
    };

    let run_dir = short_tempdir();
    let host_dir = tempdir();
    let guid = Guid([0x71; 16]);
    let mock = MockUdsPool::start(run_dir.path(), guid, "flippool");

    let mk_active = |boot_id: u64, job_id: u64, cursor: u64| {
        let mut info = sample_status_info("flippool", guid);
        info.boot_id = boot_id;
        info.status.ops = vec![OpProgress {
            boot_id,
            job_id,
            snapshot: LiveJobSnapshot::Scrub(ScrubReport {
                progress: Progress {
                    kind: OpKind::Scrub,
                    unit: OpUnit::Bytes,
                    cursor,
                    total: 10,
                    done: false,
                },
                clean_bytes: cursor,
                repaired_parity: 0,
                repaired_bytes: 0,
                repairs: Default::default(),
                aborted: false,
            }),
            elapsed_ms: 100,
            rate: WindowedRate::default(),
            paused: false,
            cancellable: true,
        }];
        info
    };
    let mk_done = |boot_id: u64, job_id: u64| {
        let mut info = with_recent_jobs(
            sample_status_info("flippool", guid),
            vec![CompletedJob {
                boot_id,
                job_id,
                outcome: JobOutcome::Scrub {
                    report: ScrubReport {
                        progress: Progress {
                            kind: OpKind::Scrub,
                            unit: OpUnit::Bytes,
                            cursor: 10,
                            total: 10,
                            done: true,
                        },
                        clean_bytes: 10,
                        repaired_parity: 0,
                        repaired_bytes: 0,
                        repairs: Default::default(),
                        aborted: false,
                    },
                },
                terminal: JobTerminalState::Succeeded,
                duration_ms: 50,
                finished_at_unix_ms: 0,
            }],
        );
        info.boot_id = boot_id;
        info
    };

    let target = JobHandle::new(OpKind::Scrub, 10, 5);

    // 1. Mid-poll boot_id flip (10 -> 11), even with a matching job_id=5 on the new boot,
    //    MUST fail explicitly rather than returning the wrong boot's CompletedJob.
    mock.script_statuses([mk_active(10, 5, 3), mk_done(11, 5)], false);
    let err = poll_socket_job_with_interval(
        &mock.admin_sock,
        &mock.mon_sock,
        target,
        RenderStyle::PLAIN,
        false,
        Duration::ZERO,
    )
    .expect_err("boot_id flip mid-poll must return Err");
    assert!(
        format!("{err:#}").contains("boot_id changed from 10 to 11"),
        "unexpected boot_id flip error: {err:#}"
    );

    // 2. Immediate boot_id flip before first poll rejects immediately.
    mock.script_statuses([mk_done(11, 5)], false);
    let err2 = poll_socket_job_with_interval(
        &mock.admin_sock,
        &mock.mon_sock,
        target,
        RenderStyle::PLAIN,
        false,
        Duration::ZERO,
    )
    .expect_err("boot_id flip on initial poll must return Err");
    assert!(
        format!("{err2:#}").contains("boot_id changed from 10 to 11"),
        "unexpected initial boot_id flip error: {err2:#}"
    );

    // 3. End-to-end `cmd_scrub_with_interval`: server accepts under boot_id=10, then
    //    Status replies with boot_id=11 -> must reject instead of returning Succeeded.
    let run_dir2 = short_tempdir();
    let guid2 = Guid([0x72; 16]);
    let (admin2, _) = write_test_runtime_meta(run_dir2.path(), guid2, "flipcmd");
    let done_new_boot = mk_done(11, 5);
    let srv = ipc::serve_fn(&admin2, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Scrub { verify_only: false } => RpcResponse::Accepted {
            job: Some(JobHandle::new(OpKind::Scrub, 10, 5)),
        },
        RpcRequest::Status => RpcResponse::Status(done_new_boot.clone()),
        _ => RpcResponse::Ok,
    })
    .unwrap();
    let cmd_err = cmd_scrub_with_interval(
        Some("flipcmd"),
        false,
        false,
        true,
        RenderStyle::PLAIN,
        Some(run_dir2.path()),
        Some(host_dir.path()),
        Duration::ZERO,
    )
    .expect_err("cmd_scrub across boot_id flip must fail");
    assert!(
        format!("{cmd_err:#}").contains("boot_id changed from 10 to 11"),
        "unexpected cmd_scrub boot_id flip error: {cmd_err:#}"
    );
    srv.shutdown().unwrap();
}

#[test]
fn poll_socket_job_with_interval_rejects_superseded_job_id_on_cancel_and_restart() {
    use super::jobs::poll_socket_job_with_interval;
    use ferraid_core::array::{OpUnit, Progress, ScrubReport};
    use ferraid_core::meta::Guid;
    use ferraid_proto::status::{
        CompletedJob, JobOutcome, JobTerminalState, LiveJobSnapshot, OpProgress, WindowedRate,
    };

    let run_dir = short_tempdir();
    let guid = Guid([0x73; 16]);
    let mock = MockUdsPool::start(run_dir.path(), guid, "superpool");

    let mk_op = |boot_id: u64, job_id: u64, cursor: u64| OpProgress {
        boot_id,
        job_id,
        snapshot: LiveJobSnapshot::Scrub(ScrubReport {
            progress: Progress {
                kind: OpKind::Scrub,
                unit: OpUnit::Bytes,
                cursor,
                total: 10,
                done: false,
            },
            clean_bytes: cursor,
            repaired_parity: 0,
            repaired_bytes: 0,
            repairs: Default::default(),
            aborted: false,
        }),
        elapsed_ms: 100,
        rate: WindowedRate::default(),
        paused: false,
        cancellable: true,
    };
    let mk_completed = |boot_id: u64, job_id: u64, terminal: JobTerminalState| CompletedJob {
        boot_id,
        job_id,
        outcome: JobOutcome::Scrub {
            report: ScrubReport {
                progress: Progress {
                    kind: OpKind::Scrub,
                    unit: OpUnit::Bytes,
                    cursor: if terminal.is_ok() { 10 } else { 4 },
                    total: 10,
                    done: terminal.is_ok(),
                },
                clean_bytes: if terminal.is_ok() { 10 } else { 4 },
                repaired_parity: 0,
                repaired_bytes: 0,
                repairs: Default::default(),
                aborted: terminal.is_aborted(),
            },
        },
        terminal,
        duration_ms: 40,
        finished_at_unix_ms: 0,
    };
    let mk_status = |boot_id: u64, ops: Vec<OpProgress>, recent: Vec<CompletedJob>| {
        let mut info = with_recent_jobs(sample_status_info("superpool", guid), recent);
        info.boot_id = boot_id;
        info.status.ops = ops;
        info
    };

    let target = JobHandle::new(OpKind::Scrub, 10, 5);

    // 1. Job #5 running, then concurrently cancelled & restarted as job #6 while only
    //    prior job #4 exists in `recent_jobs`: MUST reject instead of tracking job #6
    //    or returning stale prior job #4.
    mock.script_statuses(
        [
            mk_status(
                10,
                vec![mk_op(10, 5, 3)],
                vec![mk_completed(10, 4, JobTerminalState::Succeeded)],
            ),
            mk_status(
                10,
                vec![mk_op(10, 6, 1)],
                vec![mk_completed(10, 4, JobTerminalState::Succeeded)],
            ),
        ],
        false,
    );
    let err = poll_socket_job_with_interval(
        &mock.admin_sock,
        &mock.mon_sock,
        target,
        RenderStyle::PLAIN,
        false,
        Duration::ZERO,
    )
    .expect_err("superseded job_id without recorded summary must return Err");
    assert!(
        format!("{err:#}").contains("superseded by job #6"),
        "unexpected superseded error: {err:#}"
    );

    // 2. Job #5 absent and only restarted job #6 completed in `recent_jobs`:
    //    MUST reject instead of returning job #6's outcome.
    mock.script_statuses(
        [mk_status(
            10,
            vec![],
            vec![mk_completed(10, 6, JobTerminalState::Succeeded)],
        )],
        false,
    );
    let err2 = poll_socket_job_with_interval(
        &mock.admin_sock,
        &mock.mon_sock,
        target,
        RenderStyle::PLAIN,
        false,
        Duration::ZERO,
    )
    .expect_err("missing job_id with only restarted job in recent_jobs must return Err");
    assert!(
        format!("{err2:#}").contains("scrub job #5 ended without a matching summary"),
        "unexpected missing job_id error: {err2:#}"
    );

    // 3. Concurrent cancel + restart where job #5 (`Cancelled`) IS in `recent_jobs`
    //    while restarted job #6 is running in `ops`: MUST return exact job #5 (`Cancelled`)
    //    immediately without waiting for job #6.
    mock.script_statuses(
        [
            mk_status(10, vec![mk_op(10, 5, 4)], vec![]),
            mk_status(
                10,
                vec![mk_op(10, 6, 1)],
                vec![mk_completed(10, 5, JobTerminalState::Cancelled)],
            ),
        ],
        false,
    );
    let done = poll_socket_job_with_interval(
        &mock.admin_sock,
        &mock.mon_sock,
        target,
        RenderStyle::PLAIN,
        false,
        Duration::ZERO,
    )
    .unwrap();
    assert_eq!(done.handle(), target);
    assert_eq!(done.terminal, JobTerminalState::Cancelled);

    // 4. Both job #5 (`Cancelled`) and newer job #6 (`Succeeded`) completed in `recent_jobs`
    //    (newest-first): MUST match exact job #5 (`Cancelled`), NOT `last_job(Scrub)` (#6).
    mock.script_statuses(
        [mk_status(
            10,
            vec![],
            vec![
                mk_completed(10, 6, JobTerminalState::Succeeded),
                mk_completed(10, 5, JobTerminalState::Cancelled),
            ],
        )],
        false,
    );
    let done2 = poll_socket_job_with_interval(
        &mock.admin_sock,
        &mock.mon_sock,
        target,
        RenderStyle::PLAIN,
        false,
        Duration::ZERO,
    )
    .unwrap();
    assert_eq!(done2.handle(), target);
    assert_eq!(done2.terminal, JobTerminalState::Cancelled);

    // 5. Non-transient protocol error propagates immediately from poll_socket_job_with_interval.
    let bad_admin = run_dir.path().join("bad_proto_admin.sock");
    let bad_mon = run_dir.path().join("bad_proto_mon.sock");
    let _ = std::fs::remove_file(&bad_admin);
    let listener = std::os::unix::net::UnixListener::bind(&bad_admin).unwrap();
    let srv_thread = std::thread::spawn(move || {
        use std::io::Write;
        let (mut stream, _) = listener.accept().unwrap();
        let _ = stream.write_all(b"not-json\n");
        let _ = stream.flush();
    });
    let err_proto = poll_socket_job_with_interval(
        &bad_admin,
        &bad_mon,
        target,
        RenderStyle::PLAIN,
        false,
        Duration::ZERO,
    )
    .expect_err("protocol error must fail poll_socket_job_with_interval immediately");
    srv_thread.join().unwrap();
    let _ = std::fs::remove_file(&bad_admin);
    assert!(
        matches!(
            err_proto.downcast_ref::<ipc::RpcClientError>(),
            Some(ipc::RpcClientError::Protocol(_))
        ),
        "expected RpcClientError::Protocol, got: {err_proto:#}"
    );
}

#[test]
fn build_pool_summary_covers_foreign_and_online_degraded_and_active_op_note() {
    use ferraid_core::array::{OpUnit, Progress, ScrubReport};
    use ferraid_core::meta::Guid;
    use ferraid_proto::status::{LiveJobSnapshot, OpProgress};
    use std::collections::BTreeMap;

    // 1. Offline foreign pool summary.
    let foreign_kp = KnownPool {
        pool_guid: Guid([0x51; 16]),
        pool_name: "nomad".into(),
        liveness: PoolLiveness::Stopped,
        runtime_meta: None,
        admin_sock: PathBuf::from("/run/ferraid/pools/51/admin.sock"),
        mon_sock: PathBuf::from("/run/ferraid/pools/51/mon.sock"),
        meta: None,
        config_seqno: 1,
        config_epoch: 0,
        locality: PoolLocality::Foreign,
        member_paths: BTreeMap::new(),
        config_replica_count: 1,
        config_redundancy_warning: None,
        rebuild_pending: false,
    };
    let foreign_summary = build_pool_summary(&foreign_kp);
    assert_eq!(foreign_summary.status, "foreign");
    assert_eq!(foreign_summary.locality, "foreign");
    assert_eq!(foreign_summary.health_kind, PoolHealthBadge::Warn);
    assert_eq!(foreign_summary.health, "unimported");
    assert_eq!(foreign_summary.note, "ferraid pool import nomad");
    assert_eq!(foreign_summary.exit_code, ExitClass::Ok);

    // 2. Online Degraded + active scrub op note, Rebuilding, and Resyncing.
    let run_dir = short_tempdir();
    let guid = Guid([0x52; 16]);
    let (admin_sock, mon_sock) = write_test_runtime_meta(run_dir.path(), guid, "degpool");
    let state_slot = Arc::new(Mutex::new((ArrayState::Degraded, true)));
    let state_bg = Arc::clone(&state_slot);
    let server = ipc::serve_fn(&mon_sock, move |req| match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Status => {
            let (st, with_op) = *state_bg.lock().unwrap();
            let mut info = sample_status_info("degpool", guid);
            info.pid = 777;
            info.status.state = st;
            if with_op {
                info.status.ops.push(OpProgress {
                    boot_id: 1,
                    job_id: 1,
                    snapshot: LiveJobSnapshot::Scrub(ScrubReport {
                        progress: Progress {
                            kind: OpKind::Scrub,
                            unit: OpUnit::Bytes,
                            cursor: 5,
                            total: 10,
                            done: false,
                        },
                        clean_bytes: 5,
                        repaired_parity: 0,
                        repaired_bytes: 0,
                        repairs: Default::default(),
                        aborted: false,
                    }),
                    elapsed_ms: 1_000,
                    rate: Default::default(),
                    paused: false,
                    cancellable: true,
                });
            }
            RpcResponse::Status(info)
        }
        _ => RpcResponse::Ok,
    })
    .unwrap();

    let live_kp = KnownPool {
        pool_guid: guid,
        pool_name: "degpool".into(),
        liveness: PoolLiveness::Live,
        runtime_meta: None,
        admin_sock,
        mon_sock,
        meta: None,
        config_seqno: 1,
        config_epoch: 0,
        locality: PoolLocality::Local,
        member_paths: BTreeMap::new(),
        config_replica_count: 0,
        config_redundancy_warning: None,
        rebuild_pending: false,
    };

    let deg = build_pool_summary(&live_kp);
    assert_eq!(deg.health_kind, PoolHealthBadge::Warn);
    assert_eq!(deg.health, "degraded");
    assert_eq!(deg.note, "scrub parity 50% (pid 777)");
    assert_eq!(deg.exit_code, ExitClass::Attention);

    *state_slot.lock().unwrap() = (ArrayState::Rebuilding, false);
    let rb = build_pool_summary(&live_kp);
    assert_eq!(rb.health_kind, PoolHealthBadge::Run);
    assert_eq!(rb.health, "rebuilding");
    assert_eq!(rb.note, "pid 777");

    *state_slot.lock().unwrap() = (ArrayState::Resyncing, false);
    let rs = build_pool_summary(&live_kp);
    assert_eq!(rs.health_kind, PoolHealthBadge::Run);
    assert_eq!(rs.health, "resyncing");

    server.shutdown().unwrap();
}

#[test]
fn pool_list_top_and_status_surface_local_pool_access_denied() {
    use ferraid_control::control::pool_service::LocalPoolAccessDenied;
    use std::os::unix::fs::PermissionsExt;

    if ferraid_control::control::pool_service::is_root() {
        return;
    }

    let dir = short_tempdir();
    let run_dir = dir.path().join("run");
    let pools_dir = run_dir.join("pools");
    let host_dir = dir.path().join("host");
    std::fs::create_dir_all(&pools_dir).unwrap();
    std::fs::create_dir_all(&host_dir).unwrap();

    struct RestoreDirMode(PathBuf);
    impl Drop for RestoreDirMode {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
        }
    }
    let _restore = RestoreDirMode(pools_dir.clone());
    std::fs::set_permissions(&pools_dir, std::fs::Permissions::from_mode(0o000)).unwrap();

    let err_list = cmd_pool_list(
        &ScanConfig::empty(),
        Some(&run_dir),
        Some(&host_dir),
        RenderStyle::PLAIN,
    )
    .expect_err("pool list must report LocalPoolAccessDenied");
    assert!(
        err_list.downcast_ref::<LocalPoolAccessDenied>().is_some(),
        "expected LocalPoolAccessDenied, got: {err_list:#}"
    );

    let mut out = Vec::new();
    let err_top = cmd_top_with_interval(
        None,
        Duration::ZERO,
        true,
        ColorMode::Never,
        false,
        Some(&run_dir),
        Some(&host_dir),
        &mut out,
    )
    .expect_err("top must report LocalPoolAccessDenied");
    assert!(
        err_top.downcast_ref::<LocalPoolAccessDenied>().is_some(),
        "expected LocalPoolAccessDenied, got: {err_top:#}"
    );

    let err_status = cmd_status(
        None,
        false,
        true,
        ColorMode::Never,
        &ScanConfig::empty(),
        Some(&run_dir),
        Some(&host_dir),
    )
    .expect_err("status must report LocalPoolAccessDenied");
    assert!(
        err_status.downcast_ref::<LocalPoolAccessDenied>().is_some(),
        "expected LocalPoolAccessDenied, got: {err_status:#}"
    );
}

#[test]
fn status_prometheus_and_human_handle_unreachable_and_stopped_pools() {
    use ferraid_core::meta::Guid;

    let run_dir = short_tempdir();
    let host_dir = tempdir();

    // 1. Unreachable pool (unexpected response to Ping -> immediate Protocol error, zero sleep).
    let unreach_guid = Guid([0x61; 16]);
    let (admin_sock, _) = write_test_runtime_meta(run_dir.path(), unreach_guid, "unreach");
    let srv = ipc::serve_fn(&admin_sock, |_req| RpcResponse::Ok).unwrap();

    let prom_unreach = cmd_status_formatted(
        Some("unreach"),
        false,
        true,
        ColorMode::Never,
        StatusFormat::Prometheus,
        &ScanConfig::empty(),
        Some(run_dir.path()),
        Some(host_dir.path()),
    )
    .unwrap();
    assert_eq!(prom_unreach.exit_code(), ExitClass::Attention.code());
    let mut prom_buf = Vec::new();
    crate::output::emit_outcome(&prom_unreach, false, &mut prom_buf).unwrap();
    let prom_text = String::from_utf8(prom_buf).unwrap();
    assert!(
        prom_text.contains("ferraid_pool_online{pool=\"unreach\""),
        "got:\n{prom_text}"
    );
    assert!(prom_text.contains("} 0"), "got:\n{prom_text}");
    assert!(
        prom_text.contains("ferraid_pool_needs_attention{pool=\"unreach\""),
        "got:\n{prom_text}"
    );
    assert!(prom_text.contains("} 1"), "got:\n{prom_text}");

    let human_unreach = cmd_status_formatted(
        Some("unreach"),
        false,
        true,
        ColorMode::Never,
        StatusFormat::Human,
        &ScanConfig::empty(),
        Some(run_dir.path()),
        Some(host_dir.path()),
    )
    .unwrap();
    assert_eq!(human_unreach.exit_code(), ExitClass::Attention.code());
    let mut h_buf = Vec::new();
    crate::output::emit_outcome(&human_unreach, false, &mut h_buf).unwrap();
    let h_text = String::from_utf8(h_buf).unwrap();
    assert!(h_text.contains("unreachable"), "got:\n{h_text}");

    srv.shutdown().unwrap();

    // 2. Stopped local pool in Prometheus format (and note: a stopped pool discovered
    //    via `discover_local_pools` with an unreadable host `config.img` and no on-disk
    //    replicas is skipped rather than returning `meta: None`).
    let stopped_dir = short_tempdir();
    let stopped_host = tempdir();
    let d0 = stopped_dir.path().join("d0.img");
    let p0 = stopped_dir.path().join("p0.img");
    make_disk(&d0, 20 << 20);
    make_disk(&p0, 20 << 20);
    let created = format_pool_with_options(
        "stoppedprom",
        std::slice::from_ref(&d0),
        std::slice::from_ref(&p0),
        64 << 10,
        &CreateOptions {
            config_placement: ConfigPlacement::Host,
            data_init: DataInitMode::Fresh,
            host_config_dir: Some(stopped_host.path().to_path_buf()),
            ..Default::default()
        },
    )
    .unwrap();

    let prom_stopped = cmd_status_formatted(
        Some("stoppedprom"),
        false,
        true,
        ColorMode::Never,
        StatusFormat::Prometheus,
        &ScanConfig::empty(),
        Some(stopped_dir.path()),
        Some(stopped_host.path()),
    )
    .unwrap();
    let mut ps_buf = Vec::new();
    crate::output::emit_outcome(&prom_stopped, false, &mut ps_buf).unwrap();
    let ps_text = String::from_utf8(ps_buf).unwrap();
    assert!(
        ps_text.contains(&format!(
            "ferraid_pool_online{{pool=\"stoppedprom\",pool_guid=\"{}\"}} 0",
            created.array_guid.to_hex()
        )),
        "got:\n{ps_text}"
    );
    assert!(
        ps_text.contains("ferraid_pool_needs_attention{pool=\"stoppedprom\""),
        "got:\n{ps_text}"
    );
}
