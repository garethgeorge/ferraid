use super::reactor::{FnHandler, UnlinkOnDrop};
use super::*;
use ferraid_datapath::coordinator::PeekHandle;
use ferraid_proto::rpc::{
    ConfirmFlags, ConflictReason, PROTOCOL_VERSION, PlanAction, RpcErrorCode, RpcRequest,
    RpcResponse, WireRequest, WireResponse,
};
use std::io::Write;
use std::io::{BufRead, BufReader, ErrorKind};
use std::net::Shutdown;
use std::os::unix::fs::MetadataExt;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Barrier, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::test_support::{sample_array_status, sample_status_info};
use ferraid_core::array::OpKind;
use ferraid_core::meta::Guid;
use ferraid_datapath::coordinator::peek::{CoreSnapshot, EVENT_RING_CAP};
use ferraid_proto::rpc::{ActionPlan, EventKind, FailureReason, JobAction, Severity};

fn sock_path(tag: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let id = N.fetch_add(1, Ordering::Relaxed);
    let name = format!("ferraid_ipc_{}_{}_{tag}.sock", std::process::id(), id);
    let path = std::env::temp_dir().join(&name);
    if path.as_os_str().len() > 100 {
        PathBuf::from("/tmp").join(name)
    } else {
        path
    }
}

fn mode_bits(path: &Path) -> u32 {
    std::fs::metadata(path).unwrap().mode() & 0o777
}

fn sample_peek(boot_id: u64, array_name: &str) -> PeekHandle {
    PeekHandle::new(CoreSnapshot {
        snapshot_version: 1,
        boot_id,
        started_at: Instant::now(),
        status: sample_array_status(array_name, Guid([0xAA; 16])),
        disk_telemetry: Vec::new(),
        vdevs: Vec::new(),
        user_recovery_unavailable: false,
        last_sweep: None,
    })
}

struct PeekEventsTestHandler {
    peek: PeekHandle,
    wait_entered_tx: Option<mpsc::Sender<SocketRole>>,
}

impl PeekEventsTestHandler {
    fn new(peek: PeekHandle) -> Self {
        Self {
            peek,
            wait_entered_tx: None,
        }
    }
}

impl IpcHandler for PeekEventsTestHandler {
    fn handle(&self, role: SocketRole, req: RpcRequest) -> HandlerAction {
        match req {
            RpcRequest::Ping => HandlerAction::Reply(RpcResponse::Pong),
            RpcRequest::Status => {
                let mut info = sample_status_info();
                let snap = self.peek.snapshot();
                info.boot_id = snap.boot_id;
                info.status = snap.status.clone();
                info.recent_events = self.peek.recent_events(10);
                HandlerAction::Reply(RpcResponse::Status(info))
            }
            RpcRequest::Events {
                since_seq,
                limit,
                wait_ms,
            } => {
                if let Some(ms) = wait_ms.filter(|&ms| ms > 0)
                    && since_seq.is_some()
                {
                    if let Some(tx) = &self.wait_entered_tx {
                        let _ = tx.send(role);
                    }
                    HandlerAction::WaitEvents {
                        peek: self.peek.clone(),
                        since_seq,
                        limit,
                        wait: Duration::from_millis(ms),
                    }
                } else {
                    let (events, latest_seq, missed) = self.peek.events(since_seq, limit);
                    HandlerAction::Reply(RpcResponse::Events {
                        events,
                        latest_seq,
                        missed,
                        boot_id: self.peek.boot_id(),
                    })
                }
            }
            RpcRequest::TelemetryHistory {
                since_uptime_ms,
                limit,
            } => HandlerAction::Reply(RpcResponse::TelemetryHistory {
                boot_id: self.peek.boot_id(),
                samples: self.peek.telemetry_history(since_uptime_ms, limit),
            }),
            RpcRequest::Scrub { verify_only } => HandlerAction::Reply(RpcResponse::Accepted {
                job: Some(ferraid_proto::rpc::JobHandle::new(
                    if verify_only {
                        OpKind::Verify
                    } else {
                        OpKind::Scrub
                    },
                    self.peek.boot_id(),
                    2,
                )),
            }),
            other => HandlerAction::Reply(RpcResponse::Error {
                code: RpcErrorCode::InvalidRequest,
                message: format!("unexpected test op: {other:?}"),
            }),
        }
    }
}

fn test_handler(req: RpcRequest) -> RpcResponse {
    match req {
        RpcRequest::Ping => RpcResponse::Pong,
        RpcRequest::Status => RpcResponse::Status(sample_status_info()),
        RpcRequest::Events { .. } => RpcResponse::Events {
            events: Vec::new(),
            latest_seq: 0,
            missed: 0,
            boot_id: 1,
        },
        RpcRequest::TelemetryHistory { .. } => RpcResponse::TelemetryHistory {
            boot_id: 1,
            samples: Vec::new(),
        },
        RpcRequest::Scrub { verify_only } => RpcResponse::Accepted {
            job: Some(ferraid_proto::rpc::JobHandle::new(
                if verify_only {
                    OpKind::Verify
                } else {
                    OpKind::Scrub
                },
                1,
                if verify_only { 3 } else { 2 },
            )),
        },
        RpcRequest::JobControl { .. } | RpcRequest::Stop { .. } => RpcResponse::Ok,
        RpcRequest::PreviewPlan { action } => RpcResponse::Plan(ActionPlan {
            summary: format!("plan {action:?}"),
            config_seqno: 7,
            target_fingerprint: "fp-7".into(),
            impacts: Vec::new(),
            required_confirmations: ConfirmFlags::default(),
        }),
        RpcRequest::Execute {
            expected_fingerprint,
            expected_seqno,
            ..
        } => {
            if expected_fingerprint == "fp-7" && expected_seqno == 7 {
                RpcResponse::Ok
            } else {
                RpcResponse::Error {
                    code: RpcErrorCode::Conflict,
                    message: "stale plan".into(),
                }
            }
        }
    }
}

#[test]
fn ping_status_and_plan_and_execute_roundtrip() {
    let path = sock_path("roundtrip");
    let server = serve_fn(&path, test_handler).unwrap();

    match request(&path, &RpcRequest::Ping).unwrap() {
        RpcResponse::Pong => {}
        other => panic!("expected Pong, got {other:?}"),
    }
    match request(&path, &RpcRequest::Status).unwrap() {
        RpcResponse::Status(info) => {
            assert_eq!(info.status.array_name, "arr");
            assert_eq!(info.status.dirty_regions, 3);
            assert_eq!(info.status.stats.dev_reads, 10);
            assert_eq!(info.uptime_ms, 10_000);
            assert_eq!(info.vdevs.len(), 1);
            assert_eq!(info.vdevs[0].guest_read_lat.count, 1);
            assert_eq!(info.vdevs[0].guest_write_lat.count, 1);
            assert_eq!(info.vdevs[0].guest_lat.count, 2);
        }
        other => panic!("expected Status, got {other:?}"),
    }

    let exec_res = plan_and_execute(
        &path,
        PlanAction::DiskFail { disk: "d0".into() },
        ConfirmFlags::default(),
    )
    .unwrap();
    assert!(matches!(exec_res, RpcResponse::Ok));

    server.shutdown().unwrap();
    assert!(!path.exists());
}

#[test]
fn replaces_stale_socket_file() {
    let path = sock_path("stale");
    {
        let leaked = UnixListener::bind(&path).unwrap();
        drop(leaked);
    }
    assert!(path.exists());

    let server = serve_fn(&path, test_handler).unwrap();
    assert!(matches!(
        request(&path, &RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));
    server.shutdown().unwrap();
}

#[test]
fn refuses_to_bind_over_a_live_socket() {
    let path = sock_path("live");
    let server = serve_fn(&path, test_handler).unwrap();
    assert!(matches!(
        request(&path, &RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));

    let err = match serve_fn(&path, test_handler) {
        Ok(_) => panic!("second serve must refuse a live socket"),
        Err(e) => e,
    };
    assert!(
        format!("{err:#}").contains("already served by a live daemon"),
        "unexpected refusal message: {err:#}"
    );
    assert!(matches!(
        request(&path, &RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));
    server.shutdown().unwrap();
}

#[test]
fn connection_refused_when_no_server() {
    let path = sock_path("absent");
    assert!(!path.exists());
    let req_err = request(&path, &RpcRequest::Ping).unwrap_err();
    assert!(
        matches!(&req_err, RpcClientError::NotRunning { path: p, .. } if p == &path),
        "expected NotRunning for {path:?}, got {req_err:?}"
    );
    let conn_err = IpcClient::connect(&path).unwrap_err();
    assert!(
        matches!(&conn_err, RpcClientError::NotRunning { path: p, .. } if p == &path),
        "expected NotRunning for {path:?}, got {conn_err:?}"
    );
}

#[test]
fn malformed_request_and_frame_cap_rejected() {
    let path = sock_path("malformed");
    let server = serve_fn(&path, test_handler).unwrap();

    // Malformed JSON
    {
        let mut stream = UnixStream::connect(&path).unwrap();
        stream.write_all(b"{not json}\n").unwrap();
        stream.flush().unwrap();
        let mut line = String::new();
        BufReader::new(stream).read_line(&mut line).unwrap();
        let resp: WireResponse = serde_json::from_str(line.trim_end()).unwrap();
        assert!(matches!(
            resp.resp,
            RpcResponse::Error {
                code: RpcErrorCode::InvalidRequest,
                ..
            }
        ));
    }

    // Frame exceeding 1 MiB
    {
        let mut stream = UnixStream::connect(&path).unwrap();
        let huge = vec![b'a'; MAX_FRAME_BYTES + 128];
        let _ = stream.write_all(&huge);
        let _ = stream.write_all(b"\n");
        let _ = stream.flush();
        let mut line = String::new();
        BufReader::new(stream).read_line(&mut line).unwrap();
        let resp: WireResponse = serde_json::from_str(line.trim_end()).unwrap();
        assert!(matches!(
            resp.resp,
            RpcResponse::Error {
                code: RpcErrorCode::InvalidRequest,
                ..
            }
        ));
    }

    server.shutdown().unwrap();
}

#[test]
fn version_mismatch_returns_unsupported_version_before_payload_decode() {
    let path = sock_path("version");
    let server = serve_fn(&path, test_handler).unwrap();

    let mut stream = UnixStream::connect(&path).unwrap();
    // Unknown future `op` variant paired with mismatched `protocol_version`:
    // server MUST reject with UnsupportedVersion before decoding `op`!
    stream
        .write_all(b"{\"protocol_version\":99,\"id\":42,\"op\":\"future_op_v99\"}\n")
        .unwrap();
    stream.flush().unwrap();

    let mut line = String::new();
    BufReader::new(stream).read_line(&mut line).unwrap();
    let resp: WireResponse = serde_json::from_str(line.trim_end()).unwrap();
    assert_eq!(resp.protocol_version, PROTOCOL_VERSION);
    assert_eq!(resp.id, Some(42));
    assert!(matches!(
        resp.resp,
        RpcResponse::Error {
            code: RpcErrorCode::UnsupportedVersion,
            ..
        }
    ));

    server.shutdown().unwrap();

    // Client must also reject mismatched response `protocol_version: 99` as RpcClientError::Protocol.
    let fake_path = sock_path("resp_version");
    let _ = std::fs::remove_file(&fake_path);
    let listener = UnixListener::bind(&fake_path).unwrap();
    let srv_thread = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let mut wire = WireResponse::new(Some(1), RpcResponse::Pong);
        wire.protocol_version = 99;
        let mut payload = serde_json::to_vec(&wire).unwrap();
        payload.push(b'\n');
        let mut writer = stream;
        writer.write_all(&payload).unwrap();
        writer.flush().unwrap();
    });
    let client_err = request(&fake_path, &RpcRequest::Ping).unwrap_err();
    srv_thread.join().unwrap();
    let _ = std::fs::remove_file(&fake_path);
    assert!(
        matches!(
            &client_err,
            RpcClientError::Protocol(msg) if msg.contains("99") && msg.contains(&PROTOCOL_VERSION.to_string())
        ),
        "expected RpcClientError::Protocol mentioning version mismatch, got {client_err:?}"
    );
}

#[test]
fn two_socket_permissions_and_shutdown_cleanup() {
    // 1. mon_gid = None -> both admin.sock and mon.sock stay 0600, both unlink on shutdown.
    let admin_a = sock_path("perm_none_admin");
    let mon_a = sock_path("perm_none_mon");
    let srv_a = serve(&admin_a, Some((&mon_a, None)), FnHandler(test_handler)).unwrap();
    assert_eq!(mode_bits(&admin_a), 0o600);
    assert_eq!(mode_bits(&mon_a), 0o600);
    assert!(matches!(
        request(&admin_a, &RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));
    assert!(matches!(
        request(&mon_a, &RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));

    let own_meta = std::fs::metadata(&admin_a).unwrap();
    let own_uid = own_meta.uid();
    let own_gid = own_meta.gid();

    srv_a.shutdown().unwrap();
    assert!(!admin_a.exists());
    assert!(!mon_a.exists());

    // 2. mon_gid = Some(own_gid) -> chown succeeds, mon.sock upgrades to 0660.
    let admin_b = sock_path("perm_gid_admin");
    let mon_b = sock_path("perm_gid_mon");
    let srv_b = serve(
        &admin_b,
        Some((&mon_b, Some(own_gid))),
        FnHandler(test_handler),
    )
    .unwrap();
    assert_eq!(mode_bits(&admin_b), 0o600);
    assert_eq!(mode_bits(&mon_b), 0o660);
    assert_eq!(std::fs::metadata(&mon_b).unwrap().gid(), own_gid);
    srv_b.shutdown().unwrap();
    assert!(!admin_b.exists());
    assert!(!mon_b.exists());

    // 3. When non-root, an unowned mon_gid fails chown cleanly and keeps mon.sock at 0600.
    if own_uid != 0 {
        let admin_c = sock_path("perm_badgid_admin");
        let mon_c = sock_path("perm_badgid_mon");
        let srv_c = serve(
            &admin_c,
            Some((&mon_c, Some(4_000_000_000))),
            FnHandler(test_handler),
        )
        .unwrap();
        assert_eq!(mode_bits(&admin_c), 0o600);
        assert_eq!(mode_bits(&mon_c), 0o600);
        srv_c.shutdown().unwrap();
        assert!(!admin_c.exists());
        assert!(!mon_c.exists());
    }

    // 4. Rejects identical admin and mon socket paths.
    let dup_path = sock_path("dup");
    let dup_err = serve(&dup_path, Some((&dup_path, None)), FnHandler(test_handler))
        .err()
        .expect("identical admin and mon socket paths must fail");
    assert!(
        format!("{dup_err:#}").contains("must be distinct"),
        "unexpected duplicate-path error: {dup_err:#}"
    );

    // 5. Partial bind failure (mon_sock already live) rolls back newly bound admin_sock.
    let existing_mon = sock_path("existing_mon");
    let live_srv = serve_fn(&existing_mon, test_handler).unwrap();
    let rollback_admin = sock_path("rollback_admin");
    let rollback_err = serve(
        &rollback_admin,
        Some((&existing_mon, None)),
        FnHandler(test_handler),
    )
    .err()
    .expect("live mon_sock must fail partial bind");
    assert!(
        matches!(
            rollback_err.downcast_ref::<IpcBindError>(),
            Some(IpcBindError::AlreadyServed { path }) if path == &existing_mon
        ),
        "expected IpcBindError::AlreadyServed for {existing_mon:?}, got: {rollback_err:#}"
    );
    assert!(!rollback_admin.exists());
    live_srv.shutdown().unwrap();
}

#[test]
fn observer_socket_enforces_read_only_allowlist_and_role() {
    struct RecordingHandler {
        seen: Mutex<Vec<(SocketRole, &'static str)>>,
    }

    impl IpcHandler for RecordingHandler {
        fn handle(&self, role: SocketRole, req: RpcRequest) -> HandlerAction {
            let tag = match &req {
                RpcRequest::Ping => "ping",
                RpcRequest::Status => "status",
                RpcRequest::Events { .. } => "events",
                RpcRequest::TelemetryHistory { .. } => "telemetry_history",
                RpcRequest::Scrub { .. } => "scrub",
                RpcRequest::JobControl { .. } => "job_control",
                RpcRequest::Stop { .. } => "stop",
                RpcRequest::PreviewPlan { .. } => "preview_plan",
                RpcRequest::Execute { .. } => "execute",
            };
            self.seen.lock().unwrap().push((role, tag));
            HandlerAction::Reply(test_handler(req))
        }
    }

    let handler = Arc::new(RecordingHandler {
        seen: Mutex::new(Vec::new()),
    });

    let admin_sock = sock_path("role_admin");
    let mon_sock = sock_path("role_mon");
    let server = serve(&admin_sock, Some((&mon_sock, None)), Arc::clone(&handler)).unwrap();

    // Observer allows Ping, Status, Events with SocketRole::Observer.
    assert!(matches!(
        request(&mon_sock, &RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));
    assert!(matches!(
        request(&mon_sock, &RpcRequest::Status).unwrap(),
        RpcResponse::Status(_)
    ));
    assert!(matches!(
        request(
            &mon_sock,
            &RpcRequest::Events {
                since_seq: None,
                limit: None,
                wait_ms: None,
            }
        )
        .unwrap(),
        RpcResponse::Events { .. }
    ));
    assert!(matches!(
        request(
            &mon_sock,
            &RpcRequest::TelemetryHistory {
                since_uptime_ms: None,
                limit: Some(120),
            }
        )
        .unwrap(),
        RpcResponse::TelemetryHistory { .. }
    ));

    // Observer rejects ALL mutating/admin RPCs with PermissionDenied before reaching handler.
    let mutating_reqs = [
        RpcRequest::Scrub { verify_only: false },
        RpcRequest::JobControl {
            op: OpKind::Scrub,
            action: JobAction::Pause,
        },
        RpcRequest::Stop {
            force: true,
            timeout_ms: 1000,
        },
        RpcRequest::PreviewPlan {
            action: PlanAction::DiskFail { disk: "d0".into() },
        },
        RpcRequest::Execute {
            action: PlanAction::DiskFail { disk: "d0".into() },
            expected_fingerprint: "fp-7".into(),
            expected_seqno: 7,
            confirm: ConfirmFlags::default(),
        },
    ];
    for req in &mutating_reqs {
        match request(&mon_sock, req).unwrap() {
            RpcResponse::Error {
                code: RpcErrorCode::PermissionDenied,
                ..
            } => {}
            other => panic!("expected PermissionDenied for {req:?}, got {other:?}"),
        }
    }

    // Admin permits both read-only and mutating RPCs with SocketRole::Admin.
    assert!(matches!(
        request(&admin_sock, &RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));
    for req in &mutating_reqs {
        let resp = request(&admin_sock, req).unwrap();
        assert!(
            !matches!(
                resp,
                RpcResponse::Error {
                    code: RpcErrorCode::PermissionDenied,
                    ..
                }
            ),
            "admin socket unexpectedly denied {req:?}: {resp:?}"
        );
    }

    let recorded = handler.seen.lock().unwrap().clone();
    assert_eq!(
        recorded,
        vec![
            (SocketRole::Observer, "ping"),
            (SocketRole::Observer, "status"),
            (SocketRole::Observer, "events"),
            (SocketRole::Observer, "telemetry_history"),
            (SocketRole::Admin, "ping"),
            (SocketRole::Admin, "scrub"),
            (SocketRole::Admin, "job_control"),
            (SocketRole::Admin, "stop"),
            (SocketRole::Admin, "preview_plan"),
            (SocketRole::Admin, "execute"),
        ]
    );

    server.shutdown().unwrap();
}

#[test]
fn independent_connection_limits_for_admin_and_observer() {
    let admin_sock = sock_path("cap_admin");
    let mon_sock = sock_path("cap_mon");
    let peek = sample_peek(333, "caps-pool");
    let (entered_tx, entered_rx) = mpsc::channel();

    let server = serve(
        &admin_sock,
        Some((&mon_sock, None)),
        PeekEventsTestHandler {
            peek: peek.clone(),
            wait_entered_tx: Some(entered_tx),
        },
    )
    .unwrap();

    // 1. Saturate all MAX_MON_CONNS slots with parked observer long-polls.
    let mut mon_waiters = Vec::with_capacity(MAX_MON_CONNS);
    for _ in 0..MAX_MON_CONNS {
        let p = mon_sock.clone();
        mon_waiters.push(std::thread::spawn(move || {
            IpcClient::new(&p)
                .events(Some(0), None, Some(15_000))
                .unwrap()
        }));
    }
    for _ in 0..MAX_MON_CONNS {
        let role = entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(role, SocketRole::Observer);
    }

    // 49th observer connection receives Conflict, while admin remains unaffected.
    assert!(matches!(
        request(&mon_sock, &RpcRequest::Ping).unwrap(),
        RpcResponse::Error {
            code: RpcErrorCode::Conflict,
            ..
        }
    ));
    assert!(matches!(
        request(&admin_sock, &RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));
    assert!(matches!(
        request(&admin_sock, &RpcRequest::Scrub { verify_only: false }).unwrap(),
        RpcResponse::Accepted { job: Some(job) } if job.kind == OpKind::Scrub && job.job_id >= 1
    ));

    // Wake all 48 observer waiters and verify they drain cleanly.
    let ev1 = peek.emit_event(
        Severity::Info,
        EventKind::JobStarted {
            op: OpKind::Verify,
            disk: None,
            guid: None,
        },
    );
    for w in mon_waiters {
        let reply = w.join().unwrap();
        assert_eq!(reply.events, vec![ev1.clone()]);
    }

    // Brief spin-free wait for active_mon decrements to complete on reactor.
    let deadline = Instant::now() + Duration::from_secs(1);
    loop {
        match request(&mon_sock, &RpcRequest::Ping).unwrap() {
            RpcResponse::Pong => break,
            RpcResponse::Error {
                code: RpcErrorCode::Conflict,
                ..
            } if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(5));
            }
            other => panic!("expected mon.sock recovery after waiters drained, got {other:?}"),
        }
    }

    // 2. Saturate all MAX_ADMIN_CONNS slots with parked admin long-polls.
    let cur_seq = ev1.seq;
    let mut admin_waiters = Vec::with_capacity(MAX_ADMIN_CONNS);
    for _ in 0..MAX_ADMIN_CONNS {
        let p = admin_sock.clone();
        admin_waiters.push(std::thread::spawn(move || {
            IpcClient::new(&p)
                .events(Some(cur_seq), None, Some(15_000))
                .unwrap()
        }));
    }
    for _ in 0..MAX_ADMIN_CONNS {
        let role = entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(role, SocketRole::Admin);
    }

    // 17th admin connection receives Conflict, while observer remains unaffected.
    assert!(matches!(
        request(&admin_sock, &RpcRequest::Ping).unwrap(),
        RpcResponse::Error {
            code: RpcErrorCode::Conflict,
            ..
        }
    ));
    assert!(matches!(
        request(&mon_sock, &RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));

    let ev2 = peek.emit_event(
        Severity::Error,
        EventKind::DiskFailed {
            disk: "d0".into(),
            guid: None,
            reason: FailureReason::IoError,
            error: Some("eio".into()),
        },
    );
    for w in admin_waiters {
        let reply = w.join().unwrap();
        assert_eq!(reply.events, vec![ev2.clone()]);
    }

    server.shutdown().unwrap();
}

#[test]
fn connect_read_only_and_request_read_only_fallback() {
    let admin_sock = sock_path("ro_admin");
    let mon_sock = sock_path("ro_mon");
    let server = serve(
        &admin_sock,
        Some((&mon_sock, None)),
        FnHandler(test_handler),
    )
    .unwrap();

    // 1. Both sockets reachable -> chooses admin_sock.
    let client = IpcClient::connect_read_only(&admin_sock, &mon_sock).unwrap();
    assert_eq!(client.path(), admin_sock.as_path());
    assert!(matches!(
        client.call(&RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));
    assert!(matches!(
        request_read_only(&admin_sock, &mon_sock, &RpcRequest::Status).unwrap(),
        RpcResponse::Status(_)
    ));

    // 2. Missing admin_sock (NotFound) -> falls back to mon_sock.
    let missing_admin = sock_path("ro_missing_admin");
    let ro_client = IpcClient::connect_read_only(&missing_admin, &mon_sock).unwrap();
    assert_eq!(ro_client.path(), mon_sock.as_path());
    assert!(matches!(
        ro_client.call(&RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));
    assert!(matches!(
        request_read_only(&missing_admin, &mon_sock, &RpcRequest::Status).unwrap(),
        RpcResponse::Status(_)
    ));

    let missing_mon = sock_path("ro_missing_mon");

    // 3. When non-root, PermissionDenied on admin_sock falls back to mon_sock,
    //    and preserves PermissionDenied when mon_sock is missing.
    // Safety: `geteuid()` has no preconditions or side effects.
    if unsafe { libc::geteuid() } != 0 {
        let locked_dir =
            std::env::temp_dir().join(format!("ferraid_ro_locked_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&locked_dir);
        std::fs::create_dir_all(&locked_dir).unwrap();

        struct RestoreDir(PathBuf);
        impl Drop for RestoreDir {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _restore = RestoreDir(locked_dir.clone());

        let blocked_admin = locked_dir.join("admin.sock");
        std::fs::set_permissions(&locked_dir, std::fs::Permissions::from_mode(0o000)).unwrap();

        let ro_perm = IpcClient::connect_read_only(&blocked_admin, &mon_sock).unwrap();
        assert_eq!(ro_perm.path(), mon_sock.as_path());
        assert!(matches!(
            request_read_only(&blocked_admin, &mon_sock, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));

        let perm_err = IpcClient::connect_read_only(&blocked_admin, &missing_mon).unwrap_err();
        assert!(
            matches!(
                &perm_err,
                RpcClientError::PermissionDenied { path, .. } if path == &blocked_admin
            ),
            "expected PermissionDenied on {blocked_admin:?} when mon_sock is missing, got {perm_err:?}"
        );
        let req_perm_err =
            request_read_only(&blocked_admin, &missing_mon, &RpcRequest::Ping).unwrap_err();
        assert!(
            matches!(
                &req_perm_err,
                RpcClientError::PermissionDenied { path, .. } if path == &blocked_admin
            ),
            "expected PermissionDenied on {blocked_admin:?}, got {req_perm_err:?}"
        );
    }

    // 4. Both sockets missing -> NotRunning.
    let conn_missing = IpcClient::connect_read_only(&missing_admin, &missing_mon).unwrap_err();
    assert!(
        matches!(&conn_missing, RpcClientError::NotRunning { path, .. } if path == &missing_mon),
        "expected NotRunning for {missing_mon:?}, got {conn_missing:?}"
    );
    let req_missing =
        request_read_only(&missing_admin, &missing_mon, &RpcRequest::Ping).unwrap_err();
    assert!(
        matches!(&req_missing, RpcClientError::NotRunning { path, .. } if path == &missing_mon),
        "expected NotRunning for {missing_mon:?}, got {req_missing:?}"
    );

    server.shutdown().unwrap();
}

#[test]
fn events_long_poll_wakes_immediately_on_emit_event() {
    let path = sock_path("events_wake");
    let peek = sample_peek(77, "wake-pool");
    let server = serve(&path, None, PeekEventsTestHandler::new(peek.clone())).unwrap();

    let bg_peek = peek.clone();
    let emitter = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(40));
        bg_peek.emit_event(
            Severity::Info,
            EventKind::JobStarted {
                op: OpKind::Verify,
                disk: None,
                guid: None,
            },
        )
    });

    let t0 = Instant::now();
    let reply = IpcClient::new(&path)
        .events(Some(0), None, Some(10_000))
        .unwrap();
    let elapsed = t0.elapsed();
    let emitted = emitter.join().unwrap();

    assert!(
        elapsed < Duration::from_secs(2),
        "long-poll must wake promptly on emit_event, took {elapsed:?}"
    );
    assert_eq!(reply.boot_id, 77);
    assert_eq!(reply.latest_seq, 1);
    assert_eq!(reply.missed, 0);
    assert_eq!(reply.events, vec![emitted]);

    server.shutdown().unwrap();
}

#[test]
fn events_long_poll_returns_empty_on_idle_timeout() {
    let path = sock_path("events_idle");
    let peek = sample_peek(88, "idle-pool");
    let server = serve(&path, None, PeekEventsTestHandler::new(peek.clone())).unwrap();

    let t0 = Instant::now();
    let reply = IpcClient::new(&path)
        .events(Some(0), None, Some(120))
        .unwrap();
    let elapsed = t0.elapsed();

    assert!(
        elapsed >= Duration::from_millis(80) && elapsed < Duration::from_secs(2),
        "idle long-poll should return near 120ms, took {elapsed:?}"
    );
    assert_eq!(
        reply,
        EventsReply {
            events: Vec::new(),
            latest_seq: 0,
            missed: 0,
            boot_id: 88,
        }
    );

    server.shutdown().unwrap();
}

#[test]
fn events_reports_missed_on_ring_overflow() {
    let path = sock_path("events_missed");
    let peek = sample_peek(99, "overflow-pool");
    for i in 0..(EVENT_RING_CAP + 25) {
        peek.emit_event(
            Severity::Info,
            EventKind::DiskFailed {
                disk: format!("d{i}"),
                guid: None,
                reason: FailureReason::IoError,
                error: None,
            },
        );
    }

    let server = serve(&path, None, PeekEventsTestHandler::new(peek.clone())).unwrap();

    let t0 = Instant::now();
    let reply = IpcClient::new(&path)
        .events(Some(0), None, Some(10_000))
        .unwrap();
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "missed > 0 must reply immediately without waiting"
    );
    assert_eq!(reply.boot_id, 99);
    assert_eq!(reply.missed, 25);
    assert_eq!(reply.latest_seq, (EVENT_RING_CAP + 25) as u64);
    assert_eq!(reply.events.len(), EVENT_RING_CAP);
    assert_eq!(reply.events[0].seq, 26);

    let limited = IpcClient::new(&path)
        .events(Some(0), Some(5), Some(10_000))
        .unwrap();
    assert_eq!(limited.missed, 25);
    assert_eq!(limited.events.len(), 5);
    assert_eq!(limited.events[0].seq, 26);

    server.shutdown().unwrap();
}

#[test]
fn events_long_poll_wakes_cleanly_on_server_shutdown() {
    let path = sock_path("events_shutdown");
    let peek = sample_peek(111, "shutdown-pool");
    let server = serve(&path, None, PeekEventsTestHandler::new(peek.clone())).unwrap();

    let client_path = path.clone();
    let client_handle = std::thread::spawn(move || {
        let t0 = Instant::now();
        let reply = IpcClient::new(&client_path)
            .events(Some(0), None, Some(25_000))
            .unwrap();
        (reply, t0.elapsed())
    });

    std::thread::sleep(Duration::from_millis(50));
    let shut_t0 = Instant::now();
    server.shutdown().unwrap();
    let shut_elapsed = shut_t0.elapsed();

    let (reply, client_elapsed) = client_handle.join().unwrap();
    assert!(
        shut_elapsed < Duration::from_secs(2),
        "server.shutdown() must wake long-pollers promptly, took {shut_elapsed:?}"
    );
    assert!(
        client_elapsed < Duration::from_secs(2),
        "blocked client.events() must wake promptly on shutdown, took {client_elapsed:?}"
    );
    assert_eq!(
        reply,
        EventsReply {
            events: Vec::new(),
            latest_seq: 0,
            missed: 0,
            boot_id: 111,
        }
    );
}

#[derive(Debug)]
enum HostileOutcome {
    ErrorReply(RpcErrorCode, String),
    CleanClose,
}

fn send_hostile_raw(sock: &Path, payload: &[u8], half_close_write: bool) -> Result<HostileOutcome> {
    let mut stream = UnixStream::connect(sock)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;

    for chunk in payload.chunks(32 * 1024) {
        match stream.write_all(chunk) {
            Ok(()) => {}
            Err(e) if matches!(e.kind(), ErrorKind::BrokenPipe | ErrorKind::ConnectionReset) => {
                break;
            }
            Err(e) => return Err(e.into()),
        }
    }
    let _ = stream.flush();
    if half_close_write {
        let _ = stream.shutdown(Shutdown::Write);
    }

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    match reader.read_line(&mut line) {
        Ok(0) => Ok(HostileOutcome::CleanClose),
        Ok(_) => {
            let resp: WireResponse = serde_json::from_str(line.trim_end())
                .with_context(|| format!("hostile reply must be valid WireResponse: {line}"))?;
            assert_eq!(resp.protocol_version, PROTOCOL_VERSION);
            match resp.resp {
                RpcResponse::Error { code, message } => {
                    Ok(HostileOutcome::ErrorReply(code, message))
                }
                other => bail!("hostile input produced unexpected non-error reply: {other:?}"),
            }
        }
        Err(e) if e.kind() == ErrorKind::ConnectionReset => Ok(HostileOutcome::CleanClose),
        Err(e) => Err(e.into()),
    }
}

#[test]
fn hostile_ndjson_frames_return_bounded_errors_and_preserve_long_poll_events() {
    let admin_sock = sock_path("hostile_admin");
    let mon_sock = sock_path("hostile_mon");
    let peek = sample_peek(222, "hostile-pool");
    let server = serve(
        &admin_sock,
        Some((&mon_sock, None)),
        PeekEventsTestHandler::new(peek.clone()),
    )
    .unwrap();

    // Start a concurrent long-polling observer before unleashing hostile traffic.
    let waiter_path = mon_sock.clone();
    let waiter = std::thread::spawn(move || {
        IpcClient::new(&waiter_path)
            .events(Some(0), None, Some(15_000))
            .unwrap()
    });
    std::thread::sleep(Duration::from_millis(30));

    // 1. Oversized terminated line (> 1 MiB) -> InvalidRequest
    let mut oversized_nl = vec![b'x'; MAX_FRAME_BYTES + 4096];
    oversized_nl.push(b'\n');
    match send_hostile_raw(&mon_sock, &oversized_nl, false).unwrap() {
        HostileOutcome::ErrorReply(code, msg) => {
            assert_eq!(code, RpcErrorCode::InvalidRequest);
            assert!(msg.contains("exceeds"), "got: {msg}");
        }
        other => panic!("expected InvalidRequest for oversized frame, got {other:?}"),
    }

    // 2. Oversized unterminated line (> 1 MiB)
    let oversized_no_nl = vec![b'y'; MAX_FRAME_BYTES + 4096];
    match send_hostile_raw(&mon_sock, &oversized_no_nl, false).unwrap() {
        HostileOutcome::ErrorReply(code, _) => assert_eq!(code, RpcErrorCode::InvalidRequest),
        HostileOutcome::CleanClose => {}
    }

    // 3. Truncated JSON, bad syntax, empty/whitespace lines, wrong field types
    let trunc_req = format!("{{\"protocol_version\":{PROTOCOL_VERSION},\"op\":\"stat").into_bytes();
    let bad_field_req = format!(
        "{{\"protocol_version\":{PROTOCOL_VERSION},\"op\":\"events\",\"since_seq\":\"bad\"}}\n"
    )
    .into_bytes();
    for (payload, half_close) in [
        (trunc_req.as_slice(), true),
        (b"{not valid json}\n".as_slice(), false),
        (b"\n".as_slice(), false),
        (b"   \r\n".as_slice(), false),
        (bad_field_req.as_slice(), false),
    ] {
        match send_hostile_raw(&mon_sock, payload, half_close).unwrap() {
            HostileOutcome::ErrorReply(code, _) => {
                assert_eq!(code, RpcErrorCode::InvalidRequest)
            }
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
    }

    // 4. Unsupported protocol version -> UnsupportedVersion
    match send_hostile_raw(
        &mon_sock,
        b"{\"protocol_version\":999,\"op\":\"future_op\"}\n",
        false,
    )
    .unwrap()
    {
        HostileOutcome::ErrorReply(code, _) => {
            assert_eq!(code, RpcErrorCode::UnsupportedVersion)
        }
        other => panic!("expected UnsupportedVersion, got {other:?}"),
    }

    // 5. Invalid UTF-8 (both newline-terminated and EOF-terminated) MUST
    //    reply with explicit `RpcErrorCode::InvalidRequest` rather than
    //    silently dropping the socket; immediate empty EOF stays CleanClose.
    match send_hostile_raw(&mon_sock, b"\xff\xfe\x80\x81\n", false).unwrap() {
        HostileOutcome::ErrorReply(RpcErrorCode::InvalidRequest, msg) => {
            assert!(msg.contains("UTF-8"), "got: {msg}");
        }
        other => panic!("expected InvalidRequest for invalid UTF-8 line, got {other:?}"),
    }
    match send_hostile_raw(&mon_sock, b"\xff\xfe\x80\x81", true).unwrap() {
        HostileOutcome::ErrorReply(RpcErrorCode::InvalidRequest, msg) => {
            assert!(msg.contains("UTF-8"), "got: {msg}");
        }
        other => panic!("expected InvalidRequest for invalid UTF-8 EOF, got {other:?}"),
    }
    assert!(matches!(
        send_hostile_raw(&mon_sock, b"", true).unwrap(),
        HostileOutcome::CleanClose
    ));

    // 6. Concurrent hostile storm across 68 connections on mon_sock (> MAX_MON_CONNS).
    let oversized_shared = Arc::new(oversized_nl);
    let concurrency = 68usize;
    let barrier = Arc::new(Barrier::new(concurrency));
    let storm_trunc =
        Arc::new(format!("{{\"protocol_version\":{PROTOCOL_VERSION},\"op\":\"pi").into_bytes());
    let mut workers = Vec::with_capacity(concurrency);
    for tid in 0..concurrency {
        let sock = mon_sock.clone();
        let bar = Arc::clone(&barrier);
        let big = Arc::clone(&oversized_shared);
        let trunc = Arc::clone(&storm_trunc);
        workers.push(std::thread::spawn(move || {
            bar.wait();
            let outcome = match tid % 6 {
                0 => send_hostile_raw(&sock, &big, false),
                1 => send_hostile_raw(&sock, &trunc, true),
                2 => send_hostile_raw(&sock, b"{broken json\n", false),
                3 => send_hostile_raw(&sock, b"\n", false),
                4 => send_hostile_raw(&sock, b"", true),
                _ => send_hostile_raw(&sock, b"\xff\xfe\xfd\n", false),
            };
            match outcome {
                Ok(HostileOutcome::ErrorReply(code, _)) => assert!(matches!(
                    code,
                    RpcErrorCode::InvalidRequest
                        | RpcErrorCode::UnsupportedVersion
                        | RpcErrorCode::Conflict
                )),
                Ok(HostileOutcome::CleanClose) => {}
                Err(e) => panic!("hostile storm client {tid} failed: {e:#}"),
            }
        }));
    }
    for w in workers {
        w.join().unwrap();
    }

    // Wake the parked long-poller and verify normal RPCs on admin_sock still work.
    let ev = peek.emit_event(
        Severity::Error,
        EventKind::DiskFailed {
            disk: "d0".into(),
            guid: None,
            reason: FailureReason::IoError,
            error: None,
        },
    );
    let reply = waiter.join().unwrap();
    assert_eq!(reply.events, vec![ev]);
    assert!(matches!(
        request(&admin_sock, &RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));

    server.shutdown().unwrap();
}

#[test]
fn client_rejects_oversized_response_frame_without_oom() {
    let path = sock_path("client_frame_cap");
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path).unwrap();
    let _cleanup = UnlinkOnDrop(Some(path.clone()));

    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut req_line = String::new();
        let _ = BufReader::new(stream.try_clone().unwrap()).read_line(&mut req_line);
        // Stream > 2 MiB with NO newline; client must cap at MAX_FRAME_BYTES
        // and drop the connection without OOM.
        let chunk = vec![b'z'; 64 * 1024];
        for _ in 0..40 {
            if stream.write_all(&chunk).is_err() {
                break;
            }
        }
        let _ = stream.flush();
    });

    let err = IpcClient::new(&path).ping().unwrap_err();
    assert!(
        matches!(
            err,
            RpcClientError::FrameTooLarge {
                limit: MAX_FRAME_BYTES
            }
        ),
        "expected FrameTooLarge({MAX_FRAME_BYTES}), got: {err:?}"
    );
    server.join().unwrap();
}

#[test]
fn connect_and_connect_read_only_use_single_accept() {
    fn spawn_counting_server(
        path: &Path,
        expected_accepts: usize,
    ) -> (Arc<AtomicUsize>, JoinHandle<()>) {
        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path).unwrap();
        let accepts = Arc::new(AtomicUsize::new(0));
        let accepts_bg = Arc::clone(&accepts);
        let handle = std::thread::spawn(move || {
            for _ in 0..expected_accepts {
                let (mut stream, _) = listener.accept().unwrap();
                accepts_bg.fetch_add(1, Ordering::SeqCst);
                let mut req_line = String::new();
                let n = BufReader::new(stream.try_clone().unwrap())
                    .read_line(&mut req_line)
                    .unwrap();
                assert!(
                    n > 0,
                    "client must send a request on the accepted socket (no probe-drop)"
                );
                let wire_req: WireRequest = serde_json::from_str(req_line.trim_end()).unwrap();
                let wire_resp = WireResponse::new(wire_req.id, test_handler(wire_req.req));
                let mut bytes = serde_json::to_vec(&wire_resp).unwrap();
                bytes.push(b'\n');
                stream.write_all(&bytes).unwrap();
                stream.flush().unwrap();
            }
        });
        (accepts, handle)
    }

    // 1. IpcClient::connect(&path) + ping() -> exactly 1 accept(), then a second call -> 2nd accept().
    let admin = sock_path("single_conn_admin");
    let _cleanup_admin = UnlinkOnDrop(Some(admin.clone()));
    let (accepts, srv) = spawn_counting_server(&admin, 2);
    let client = IpcClient::connect(&admin).unwrap();
    client.ping().unwrap();
    assert_eq!(accepts.load(Ordering::SeqCst), 1);
    client.ping().unwrap();
    srv.join().unwrap();
    assert_eq!(accepts.load(Ordering::SeqCst), 2);

    // 2. IpcClient::connect_read_only(missing_admin, &mon) + status() -> exactly 1 accept().
    let missing_admin = sock_path("single_conn_missing_admin");
    let mon = sock_path("single_conn_mon");
    let _cleanup_mon = UnlinkOnDrop(Some(mon.clone()));
    let (mon_accepts, mon_srv) = spawn_counting_server(&mon, 1);
    let ro = IpcClient::connect_read_only(&missing_admin, &mon).unwrap();
    assert_eq!(ro.path(), mon.as_path());
    let info = ro.status().unwrap();
    assert_eq!(info.status.array_name, "arr");
    mon_srv.join().unwrap();
    assert_eq!(mon_accepts.load(Ordering::SeqCst), 1);
}

#[test]
fn prepare_socket_path_rejects_non_socket_path() {
    let dir = std::env::temp_dir().join(format!(
        "ferraid_nonsock_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Regular file at socket path -> IpcBindError::NotASocket, file untouched.
    let reg = dir.join("admin.sock");
    std::fs::write(&reg, b"do not delete").unwrap();
    let err = match serve_fn(&reg, test_handler) {
        Ok(_) => panic!("serve must refuse regular file at socket path"),
        Err(e) => e,
    };
    assert!(
        matches!(
            err.downcast_ref::<IpcBindError>(),
            Some(IpcBindError::NotASocket {
                file_type: "regular file",
                ..
            })
        ),
        "expected IpcBindError::NotASocket(regular file), got: {err:#}"
    );
    assert_eq!(std::fs::read(&reg).unwrap(), b"do not delete");

    // 2. Directory at socket path -> IpcBindError::NotASocket, dir untouched.
    let subdir = dir.join("dir.sock");
    std::fs::create_dir(&subdir).unwrap();
    let err = match serve_fn(&subdir, test_handler) {
        Ok(_) => panic!("serve must refuse directory at socket path"),
        Err(e) => e,
    };
    assert!(
        matches!(
            err.downcast_ref::<IpcBindError>(),
            Some(IpcBindError::NotASocket {
                file_type: "directory",
                ..
            })
        ),
        "expected IpcBindError::NotASocket(directory), got: {err:#}"
    );
    assert!(subdir.is_dir());

    // 3. Live socket -> IpcBindError::AlreadyServed.
    let live = sock_path("bind_live_typed");
    let srv = serve_fn(&live, test_handler).unwrap();
    let err = match serve_fn(&live, test_handler) {
        Ok(_) => panic!("second serve must fail"),
        Err(e) => e,
    };
    assert!(
        matches!(
            err.downcast_ref::<IpcBindError>(),
            Some(IpcBindError::AlreadyServed { .. })
        ),
        "expected IpcBindError::AlreadyServed, got: {err:#}"
    );
    srv.shutdown().unwrap();

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn typed_ipc_client_methods_and_error_variants() {
    let admin = sock_path("typed_admin");
    let mon = sock_path("typed_mon");
    let server = serve(&admin, Some((&mon, None)), FnHandler(test_handler)).unwrap();

    let client = IpcClient::new(&admin);
    client.ping().unwrap();
    let info = client.status().unwrap();
    assert_eq!(info.status.array_name, "arr");
    assert_eq!(
        client.scrub(false).unwrap(),
        ferraid_proto::rpc::JobHandle::new(OpKind::Scrub, 1, 2)
    );
    assert_eq!(
        client.scrub(true).unwrap(),
        ferraid_proto::rpc::JobHandle::new(OpKind::Verify, 1, 3)
    );
    client.job_control(OpKind::Scrub, JobAction::Pause).unwrap();
    client.stop(false, 1000).unwrap();

    let plan = client
        .preview_plan(PlanAction::DiskFail { disk: "d0".into() })
        .unwrap();
    assert_eq!(plan.config_seqno, 7);
    assert_eq!(plan.target_fingerprint, "fp-7");

    // Good execute -> Ok(None)
    assert_eq!(
        client
            .execute(
                PlanAction::DiskFail { disk: "d0".into() },
                "fp-7".into(),
                7,
                ConfirmFlags::default(),
            )
            .unwrap(),
        None
    );

    // Stale execute -> RpcClientError::Rpc { code: Conflict }
    let stale_err = client
        .execute(
            PlanAction::DiskFail { disk: "d0".into() },
            "wrong".into(),
            7,
            ConfirmFlags::default(),
        )
        .unwrap_err();
    assert!(matches!(
        stale_err,
        RpcClientError::Rpc {
            code: RpcErrorCode::Conflict,
            ..
        }
    ));

    // Observer socket rejects scrub with RpcClientError::Rpc { code: PermissionDenied }
    let obs = IpcClient::new(&mon);
    let perm_err = obs.scrub(false).unwrap_err();
    assert!(perm_err.is_permission_denied());
    assert!(matches!(
        perm_err,
        RpcClientError::Rpc {
            code: RpcErrorCode::PermissionDenied,
            ..
        }
    ));

    // Lazy IpcClient::read_only works without probing at construction
    let missing = sock_path("typed_missing_admin");
    let lazy_ro = IpcClient::read_only(&missing, &mon);
    lazy_ro.ping().unwrap();

    // Missing socket -> RpcClientError::NotRunning
    let not_running = IpcClient::new(&missing).ping().unwrap_err();
    assert!(matches!(not_running, RpcClientError::NotRunning { .. }));
    assert!(not_running.is_disconnected());
    assert!(!not_running.is_closed(false));
    assert!(not_running.is_closed(true));

    server.shutdown().unwrap();

    // Conflict variant returned directly from server -> RpcClientError::Conflict
    let conflict_sock = sock_path("typed_conflict");
    let conflict_srv = serve_fn(&conflict_sock, |_| {
        RpcResponse::Conflict(ConflictReason::PoolLocked {
            holder_pid: Some(99),
        })
    })
    .unwrap();
    let conf_err = IpcClient::new(&conflict_sock)
        .stop(false, 1000)
        .unwrap_err();
    assert!(matches!(
        conf_err,
        RpcClientError::Conflict(ConflictReason::PoolLocked {
            holder_pid: Some(99)
        })
    ));
    conflict_srv.shutdown().unwrap();

    // Immediate EOF from server -> RpcClientError::Disconnected
    let eof_sock = sock_path("typed_eof");
    let _cleanup_eof = UnlinkOnDrop(Some(eof_sock.clone()));
    let eof_listener = UnixListener::bind(&eof_sock).unwrap();
    let eof_srv = std::thread::spawn(move || {
        let (_stream, _) = eof_listener.accept().unwrap();
    });
    let disc_err = IpcClient::new(&eof_sock).ping().unwrap_err();
    assert!(matches!(disc_err, RpcClientError::Disconnected));
    assert!(disc_err.is_disconnected());
    assert!(disc_err.is_closed(false));
    eof_srv.join().unwrap();

    // Invalid UTF-8 response from server -> RpcClientError::Protocol
    let utf8_sock = sock_path("typed_bad_utf8");
    let _cleanup_utf8 = UnlinkOnDrop(Some(utf8_sock.clone()));
    let utf8_listener = UnixListener::bind(&utf8_sock).unwrap();
    let utf8_srv = std::thread::spawn(move || {
        let (mut stream, _) = utf8_listener.accept().unwrap();
        let mut req_line = String::new();
        let _ = BufReader::new(stream.try_clone().unwrap()).read_line(&mut req_line);
        let _ = stream.write_all(b"\xff\xfe\n");
        let _ = stream.flush();
    });
    let proto_err = IpcClient::new(&utf8_sock).ping().unwrap_err();
    assert!(matches!(proto_err, RpcClientError::Protocol(_)));
    utf8_srv.join().unwrap();

    // Stalled server -> RpcClientError::Timeout
    let timeout_sock = sock_path("typed_timeout");
    let _cleanup_timeout = UnlinkOnDrop(Some(timeout_sock.clone()));
    let timeout_listener = UnixListener::bind(&timeout_sock).unwrap();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let timeout_srv = std::thread::spawn(move || {
        let (_stream, _) = timeout_listener.accept().unwrap();
        let _ = done_rx.recv_timeout(Duration::from_secs(5));
    });
    let timeout_err = IpcClient::new(&timeout_sock)
        .call_timeout(&RpcRequest::Ping, Some(Duration::from_millis(50)))
        .unwrap_err();
    assert!(matches!(timeout_err, RpcClientError::Timeout));
    let _ = done_tx.send(());
    timeout_srv.join().unwrap();
}

mod multiclient_stress {
    use super::*;
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;
    use rand_chacha::rand_core::SeedableRng;
    use std::io::Read;
    use std::sync::atomic::AtomicBool;

    const BOOT_ID: u64 = 0x57E5_0004;
    const DEFAULT_SEED: u64 = 0x1FC0_57E5_2026_0004;
    const TRAILING_FORBIDDEN_DISK: &str = "trailing-must-not-run";
    const SHUTDOWN_WAIT_MS: u64 = 15_000;
    const OVERFLOW_EXTRA_EVENTS: usize = 48;

    fn stress_seed() -> u64 {
        ferraid_core::test_seed::env_seed("FERRAID_TEST_SEED").unwrap_or(DEFAULT_SEED)
    }

    fn derive_rng(master_seed: u64, stream_id: u64) -> ChaCha8Rng {
        ChaCha8Rng::seed_from_u64(ferraid_core::test_seed::splitmix64(
            master_seed ^ stream_id.wrapping_mul(0x9E37_79B9_7F4A_7C15),
        ))
    }

    struct InFlightGuard<'a>(&'a AtomicUsize);

    impl Drop for InFlightGuard<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }

    #[derive(Default)]
    struct HandlerCounters {
        ro_inline: AtomicUsize,
        ro_off_reactor: AtomicUsize,
        mut_calls: AtomicUsize,
        mut_on_reactor: AtomicUsize,
        mut_in_flight: AtomicUsize,
        mut_max_concurrent: AtomicUsize,
        observer_mut_seen: AtomicUsize,
        trailing_frame_seen: AtomicUsize,
        wait_events_admin: AtomicUsize,
        wait_events_mon: AtomicUsize,
    }

    struct StressHandler {
        peek: PeekHandle,
        config_seqno: AtomicU64,
        counters: HandlerCounters,
        final_event_seq: Arc<AtomicU64>,
        shutdown_parked_tx: Mutex<mpsc::Sender<SocketRole>>,
    }

    impl StressHandler {
        fn new(
            peek: PeekHandle,
            final_event_seq: Arc<AtomicU64>,
            shutdown_parked_tx: mpsc::Sender<SocketRole>,
        ) -> Self {
            Self {
                peek,
                config_seqno: AtomicU64::new(1),
                counters: HandlerCounters::default(),
                final_event_seq,
                shutdown_parked_tx: Mutex::new(shutdown_parked_tx),
            }
        }
    }

    impl IpcHandler for StressHandler {
        fn handle(&self, role: SocketRole, req: RpcRequest) -> HandlerAction {
            let on_reactor = std::thread::current().name() == Some("ferraid-ipc");
            let c = &self.counters;
            if req.is_read_only() {
                if on_reactor {
                    c.ro_inline.fetch_add(1, Ordering::Relaxed);
                } else {
                    c.ro_off_reactor.fetch_add(1, Ordering::Relaxed);
                }
                return match req {
                    RpcRequest::Ping => HandlerAction::Reply(RpcResponse::Pong),
                    RpcRequest::Status => {
                        let mut info = sample_status_info();
                        let snap = self.peek.snapshot();
                        info.boot_id = snap.boot_id;
                        info.status = snap.status.clone();
                        info.status.config_seqno = self.config_seqno.load(Ordering::Acquire);
                        info.recent_events = self.peek.recent_events(8);
                        HandlerAction::Reply(RpcResponse::Status(info))
                    }
                    RpcRequest::Events {
                        since_seq,
                        limit,
                        wait_ms,
                    } => {
                        if let Some(ms) = wait_ms.filter(|&ms| ms > 0)
                            && let Some(since) = since_seq
                        {
                            match role {
                                SocketRole::Admin => {
                                    c.wait_events_admin.fetch_add(1, Ordering::Relaxed);
                                }
                                SocketRole::Observer => {
                                    c.wait_events_mon.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            let final_seq = self.final_event_seq.load(Ordering::Acquire);
                            if ms == SHUTDOWN_WAIT_MS && final_seq > 0 && since == final_seq {
                                let _ = self.shutdown_parked_tx.lock().unwrap().send(role);
                            }
                            HandlerAction::WaitEvents {
                                peek: self.peek.clone(),
                                since_seq: Some(since),
                                limit,
                                wait: Duration::from_millis(ms),
                            }
                        } else {
                            let (events, latest_seq, missed) = self.peek.events(since_seq, limit);
                            HandlerAction::Reply(RpcResponse::Events {
                                events,
                                latest_seq,
                                missed,
                                boot_id: self.peek.boot_id(),
                            })
                        }
                    }
                    RpcRequest::TelemetryHistory {
                        since_uptime_ms,
                        limit,
                    } => HandlerAction::Reply(RpcResponse::TelemetryHistory {
                        boot_id: self.peek.boot_id(),
                        samples: self.peek.telemetry_history(since_uptime_ms, limit),
                    }),
                    _ => unreachable!("non-read-only variant in read-only branch"),
                };
            }

            if role == SocketRole::Observer {
                c.observer_mut_seen.fetch_add(1, Ordering::Relaxed);
            }
            if on_reactor {
                c.mut_on_reactor.fetch_add(1, Ordering::Relaxed);
            }

            let cur = c.mut_in_flight.fetch_add(1, Ordering::AcqRel) + 1;
            c.mut_max_concurrent.fetch_max(cur, Ordering::Relaxed);
            let _in_flight = InFlightGuard(&c.mut_in_flight);

            if let RpcRequest::PreviewPlan {
                action: PlanAction::DiskFail { disk },
            } = &req
                && disk == TRAILING_FORBIDDEN_DISK
            {
                c.trailing_frame_seen.fetch_add(1, Ordering::Relaxed);
            }

            // Simulate bounded blocking work offloaded on `smol::unblock` so
            // concurrent mutations genuinely overlap without delaying shutdown.
            std::thread::sleep(Duration::from_millis(15));
            c.mut_calls.fetch_add(1, Ordering::Relaxed);

            match req {
                RpcRequest::Scrub { verify_only } => HandlerAction::Reply(RpcResponse::Accepted {
                    job: Some(ferraid_proto::rpc::JobHandle::new(
                        if verify_only {
                            OpKind::Verify
                        } else {
                            OpKind::Scrub
                        },
                        BOOT_ID,
                        2,
                    )),
                }),
                RpcRequest::JobControl { .. } | RpcRequest::Stop { .. } => {
                    HandlerAction::Reply(RpcResponse::Ok)
                }
                RpcRequest::PreviewPlan { action } => {
                    let seqno = self.config_seqno.load(Ordering::Acquire);
                    HandlerAction::Reply(RpcResponse::Plan(ActionPlan {
                        summary: format!("plan {action:?}"),
                        config_seqno: seqno,
                        target_fingerprint: format!("fp-{seqno}"),
                        impacts: Vec::new(),
                        required_confirmations: ConfirmFlags::default(),
                    }))
                }
                RpcRequest::Execute {
                    expected_fingerprint,
                    expected_seqno,
                    ..
                } => {
                    let want_fp = format!("fp-{expected_seqno}");
                    if expected_fingerprint == want_fp
                        && self
                            .config_seqno
                            .compare_exchange(
                                expected_seqno,
                                expected_seqno + 1,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok()
                    {
                        HandlerAction::Reply(RpcResponse::Ok)
                    } else {
                        let cur_seqno = self.config_seqno.load(Ordering::Acquire);
                        HandlerAction::Reply(RpcResponse::Conflict(ConflictReason::StalePlan {
                            expected: expected_fingerprint,
                            current: format!("fp-{cur_seqno}"),
                        }))
                    }
                }
                _ => unreachable!("read-only variant in mutating branch"),
            }
        }
    }

    fn expect_matching_reply(req: &RpcRequest, resp: &RpcResponse) {
        match (req, resp) {
            (RpcRequest::Ping, RpcResponse::Pong) => {}
            (RpcRequest::Status, RpcResponse::Status(info)) => {
                assert_eq!(info.boot_id, BOOT_ID);
                assert_eq!(info.status.array_name, "stress-pool");
            }
            (RpcRequest::Events { .. }, RpcResponse::Events { boot_id, .. }) => {
                assert_eq!(*boot_id, BOOT_ID);
            }
            (RpcRequest::Scrub { verify_only }, RpcResponse::Accepted { job: Some(handle) }) => {
                let want = if *verify_only {
                    OpKind::Verify
                } else {
                    OpKind::Scrub
                };
                assert_eq!(handle.kind, want);
                assert_eq!(handle.boot_id, BOOT_ID);
                assert!(handle.job_id >= 1);
            }
            (RpcRequest::JobControl { .. }, RpcResponse::Ok) => {}
            (RpcRequest::PreviewPlan { .. }, RpcResponse::Plan(plan)) => {
                assert!(plan.config_seqno >= 1);
                assert!(plan.target_fingerprint.starts_with("fp-"));
            }
            other => panic!("unexpected response for request: {other:?}"),
        }
    }

    fn read_strict_single_reply(stream: UnixStream, expected_id: u64, req: &RpcRequest) {
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        let n = reader.read_line(&mut line).expect("read single reply line");
        assert!(n > 0, "expected reply line for id={expected_id}, got EOF");
        let wire: WireResponse = serde_json::from_str(line.trim_end())
            .unwrap_or_else(|e| panic!("invalid WireResponse JSON ({e}): {line:?}"));
        assert_eq!(wire.protocol_version, PROTOCOL_VERSION);
        assert_eq!(wire.id, Some(expected_id));
        expect_matching_reply(req, &wire.resp);

        let mut trailing = [0u8; 64];
        let extra = reader
            .read(&mut trailing)
            .expect("read post-reply EOF on single-reply socket");
        assert_eq!(
            extra,
            0,
            "single-reply contract violated: received {} trailing bytes: {:?}",
            extra,
            String::from_utf8_lossy(&trailing[..extra])
        );
    }

    fn pick_read_only_req(rng: &mut ChaCha8Rng) -> RpcRequest {
        match rng.random_range(0..3) {
            0 => RpcRequest::Ping,
            1 => RpcRequest::Status,
            _ => RpcRequest::Events {
                since_seq: None,
                limit: Some(rng.random_range(1..=8)),
                wait_ms: None,
            },
        }
    }

    fn pick_admin_req(rng: &mut ChaCha8Rng) -> RpcRequest {
        match rng.random_range(0..5) {
            0 => RpcRequest::Ping,
            1 => RpcRequest::Status,
            2 => RpcRequest::Scrub {
                verify_only: rng.random_bool(0.5),
            },
            3 => RpcRequest::JobControl {
                op: OpKind::Scrub,
                action: JobAction::Pause,
            },
            _ => RpcRequest::PreviewPlan {
                action: PlanAction::DiskFail { disk: "d0".into() },
            },
        }
    }

    fn send_fragmented_crlf(
        sock: &Path,
        req_id: u64,
        req: &RpcRequest,
        one_byte_mode: bool,
        rng: &mut ChaCha8Rng,
    ) {
        let wire = WireRequest {
            protocol_version: PROTOCOL_VERSION,
            id: Some(req_id),
            req: req.clone(),
        };
        let mut prefix = serde_json::to_vec(&wire).unwrap();
        prefix.extend(std::iter::repeat_n(b' ', rng.random_range(0..=3)));
        // End prefix on `\r` and deliver `\n` in a later write so `\r\n` splits
        // across separate `read()` calls through `CappedLineAcc`.
        prefix.push(b'\r');

        let mut stream = UnixStream::connect(sock).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(4)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(4)))
            .unwrap();

        let mut off = 0;
        while off < prefix.len() {
            let step = if one_byte_mode {
                1
            } else {
                rng.random_range(1..=17)
            }
            .min(prefix.len() - off);
            stream.write_all(&prefix[off..off + step]).unwrap();
            stream.flush().unwrap();
            off += step;
            if (one_byte_mode && off.is_multiple_of(11))
                || (!one_byte_mode && rng.random_bool(0.35))
            {
                std::thread::yield_now();
            }
        }

        std::thread::sleep(Duration::from_millis(2));
        stream.write_all(b"\n").unwrap();
        stream.flush().unwrap();

        read_strict_single_reply(stream, req_id, req);
    }

    /// Direct non-vacuous check on `CappedLineAcc`: `serde_json::from_str` ignores
    /// trailing `\r` whitespace on live UDS calls, so verify explicitly that split
    /// `\r` | `\n` chunks (1-byte, random-chunk + trailing frame, and EOF) strip `\r`.
    fn verify_capped_line_acc_split_crlf(rng: &mut ChaCha8Rng) {
        let payload =
            format!("{{\"protocol_version\":{PROTOCOL_VERSION},\"id\":77,\"op\":\"ping\"}}");
        let with_cr = format!("{payload}\r");

        // 1. 1-byte delivery with `\r` and `\n` in separate `push_chunk` calls.
        let mut acc1 = CappedLineAcc::new(MAX_FRAME_BYTES);
        for &b in with_cr.as_bytes() {
            assert!(acc1.push_chunk(&[b]).is_none());
        }
        match acc1.push_chunk(b"\n") {
            Some(LineRead::Line(line)) => {
                assert!(!line.ends_with('\r'));
                assert_eq!(line, payload);
            }
            _ => panic!("expected LineRead::Line after split 1-byte \\r|\\n"),
        }

        // 2. Random chunks splitting `\r` | `\n<trailing second frame>\n`.
        let mut acc2 = CappedLineAcc::new(MAX_FRAME_BYTES);
        let bytes = with_cr.as_bytes();
        let mut off = 0;
        while off < bytes.len() {
            let step = rng.random_range(1..=13).min(bytes.len() - off);
            assert!(acc2.push_chunk(&bytes[off..off + step]).is_none());
            off += step;
        }
        let tail = format!("\n{{\"protocol_version\":{PROTOCOL_VERSION},\"op\":\"status\"}}\n");
        match acc2.push_chunk(tail.as_bytes()) {
            Some(LineRead::Line(line)) => {
                assert!(!line.ends_with('\r'));
                assert_eq!(line, payload);
            }
            _ => {
                panic!("expected strictly first frame with \\r stripped on split \\r|\\n+trailing")
            }
        }

        // 3. Split `\r` immediately followed by EOF (`finish_eof`).
        let mut acc3 = CappedLineAcc::new(MAX_FRAME_BYTES);
        assert!(acc3.push_chunk(payload.as_bytes()).is_none());
        assert!(acc3.push_chunk(b"\r").is_none());
        match acc3.finish_eof() {
            LineRead::Line(line) => {
                assert!(!line.ends_with('\r'));
                assert_eq!(line, payload);
            }
            _ => panic!("expected LineRead::Line with \\r stripped on EOF"),
        }
    }

    fn send_double_frame_once(
        sock: &Path,
        id1: u64,
        req1: &RpcRequest,
        id2: u64,
        req2: &RpcRequest,
        iter: u64,
        rng: &mut ChaCha8Rng,
    ) {
        let w1 = WireRequest {
            protocol_version: PROTOCOL_VERSION,
            id: Some(id1),
            req: req1.clone(),
        };
        let w2 = WireRequest {
            protocol_version: PROTOCOL_VERSION,
            id: Some(id2),
            req: req2.clone(),
        };
        let delim1: &[u8] = match iter {
            0 => b"\n",
            1 => b"\r\n",
            _ if rng.random_bool(0.5) => b"\r\n",
            _ => b"\n",
        };
        let delim2: &[u8] = if rng.random_bool(0.5) { b"\r\n" } else { b"\n" };
        let mut payload = serde_json::to_vec(&w1).unwrap();
        payload.extend_from_slice(delim1);
        payload.extend_from_slice(&serde_json::to_vec(&w2).unwrap());
        payload.extend_from_slice(delim2);

        let mut stream = UnixStream::connect(sock).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(4)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(4)))
            .unwrap();
        stream.write_all(&payload).unwrap();
        stream.flush().unwrap();

        read_strict_single_reply(stream, id1, req1);
    }

    #[derive(Default)]
    struct PollerStats {
        cursor: u64,
        delivered: u64,
        total_missed: u64,
        polls: usize,
        woke_at: Option<Instant>,
    }

    fn verify_events_reply(reply: &EventsReply, stats: &mut PollerStats, limit: Option<usize>) {
        assert_eq!(reply.boot_id, BOOT_ID);
        assert!(
            reply.latest_seq >= stats.cursor,
            "latest_seq regressed: {} < {}",
            reply.latest_seq,
            stats.cursor
        );
        if !reply.events.is_empty() {
            if let Some(lim) = limit {
                assert!(
                    reply.events.len() <= lim,
                    "events reply exceeded limit {lim}: {}",
                    reply.events.len()
                );
            }
            let first_expected = stats.cursor + 1 + reply.missed;
            assert_eq!(
                reply.events[0].seq, first_expected,
                "first seq mismatch (cursor={}, missed={})",
                stats.cursor, reply.missed
            );
            for (idx, ev) in reply.events.iter().enumerate() {
                assert_eq!(ev.boot_id, BOOT_ID);
                assert_eq!(
                    ev.seq,
                    first_expected + idx as u64,
                    "non-contiguous event seq at index {idx}"
                );
            }
            let last_seq = reply.events.last().unwrap().seq;
            assert!(last_seq <= reply.latest_seq);
            if limit.is_none_or(|lim| reply.events.len() < lim) {
                assert_eq!(
                    last_seq, reply.latest_seq,
                    "non-truncated reply must reach latest_seq"
                );
            }
            stats.delivered += reply.events.len() as u64;
            stats.total_missed += reply.missed;
            stats.cursor = last_seq;
            assert_eq!(
                stats.delivered + stats.total_missed,
                stats.cursor,
                "exact delivered + missed == cursor accounting violated"
            );
        } else {
            assert_eq!(reply.missed, 0, "empty events reply must have missed == 0");
            assert_eq!(
                reply.latest_seq, stats.cursor,
                "empty events reply must not skip unseen events"
            );
        }
    }

    fn spawn_event_poller(
        sock: &Path,
        rng: ChaCha8Rng,
        final_event_seq: &Arc<AtomicU64>,
        shutting_down: &Arc<AtomicBool>,
        ready_tx: mpsc::Sender<()>,
        lag_resume_rx: Option<mpsc::Receiver<()>>,
    ) -> JoinHandle<PollerStats> {
        let sock = sock.to_path_buf();
        let final_event_seq = Arc::clone(final_event_seq);
        let shutting_down = Arc::clone(shutting_down);
        std::thread::spawn(move || {
            let mut rng = rng;
            let client = IpcClient::new(&sock);
            let mut stats = PollerStats::default();
            let mut ready_tx = Some(ready_tx);
            let mut lag_resume_rx = lag_resume_rx;

            loop {
                let final_seq = final_event_seq.load(Ordering::Acquire);
                if final_seq > 0 && stats.cursor == final_seq {
                    // Caught up to stream end: park in a long `WaitEvents` call so we
                    // are actively mid-flight when `server.shutdown()` fires.
                    match client.events(Some(stats.cursor), None, Some(SHUTDOWN_WAIT_MS)) {
                        Ok(reply) => verify_events_reply(&reply, &mut stats, None),
                        Err(e) if e.is_disconnected() && shutting_down.load(Ordering::Acquire) => {}
                        Err(e) => panic!("shutdown-parked poller failed unexpectedly: {e:?}"),
                    }
                    stats.woke_at = Some(Instant::now());
                    break;
                }

                let limit = if lag_resume_rx.is_some() {
                    Some(rng.random_range(1..=4))
                } else if rng.random_bool(0.35) {
                    None
                } else {
                    Some(rng.random_range(4..=48))
                };
                let wait_ms = rng.random_range(40..=120);

                match client.events(Some(stats.cursor), limit, Some(wait_ms)) {
                    Ok(reply) => {
                        stats.polls += 1;
                        verify_events_reply(&reply, &mut stats, limit);
                        if stats.cursor > 0
                            && let Some(tx) = ready_tx.take()
                        {
                            tx.send(()).unwrap();
                            if let Some(resume_rx) = lag_resume_rx.take() {
                                resume_rx
                                    .recv_timeout(Duration::from_secs(5))
                                    .expect("lagging poller resume signal");
                            }
                        }
                    }
                    Err(e) if e.is_disconnected() && shutting_down.load(Ordering::Acquire) => {
                        stats.woke_at = Some(Instant::now());
                        break;
                    }
                    Err(e) => panic!("event poller error on {}: {e:?}", sock.display()),
                }
            }

            stats
        })
    }

    struct MutationWorkerStats {
        completed: usize,
        exec_ok: usize,
        ro_probes: usize,
    }

    struct MutationWorkerCfg {
        worker_id: usize,
        check_observer_denial: bool,
        probe_inline_ro: bool,
    }

    fn spawn_mutation_worker(
        cfg: MutationWorkerCfg,
        admin: &Path,
        mon: &Path,
        mut rng: ChaCha8Rng,
        shutting_down: &Arc<AtomicBool>,
        ready_tx: mpsc::Sender<()>,
    ) -> JoinHandle<MutationWorkerStats> {
        let admin = admin.to_path_buf();
        let mon = mon.to_path_buf();
        let shut = Arc::clone(shutting_down);
        std::thread::spawn(move || {
            let admin_client = IpcClient::new(&admin);
            let mon_client = IpcClient::new(&mon);
            let mut stats = MutationWorkerStats {
                completed: 0,
                exec_ok: 0,
                ro_probes: 0,
            };
            let mut signaled = false;

            if cfg.check_observer_denial {
                let perm = mon_client.scrub(false).unwrap_err();
                assert!(matches!(
                    perm,
                    RpcClientError::Rpc {
                        code: RpcErrorCode::PermissionDenied,
                        ..
                    }
                ));
            }

            loop {
                let choice = if stats.completed < 3 {
                    stats.completed
                } else {
                    rng.random_range(0..4)
                };
                let res = match choice {
                    0 => admin_client.scrub(rng.random_bool(0.5)).map(|_| ()),
                    1 => {
                        let (op, act) = if cfg.worker_id.is_multiple_of(2) {
                            (OpKind::Scrub, JobAction::Resume)
                        } else {
                            (OpKind::Verify, JobAction::Pause)
                        };
                        admin_client.job_control(op, act)
                    }
                    _ => {
                        let action = if cfg.worker_id.is_multiple_of(2) {
                            PlanAction::DiskFail { disk: "d0".into() }
                        } else {
                            PlanAction::DiskReattach { disk: "d1".into() }
                        };
                        admin_client
                            .plan_and_execute(action, ConfirmFlags::default())
                            .map(|resp| match resp {
                                RpcResponse::Ok => stats.exec_ok += 1,
                                RpcResponse::Conflict(ConflictReason::StalePlan { .. }) => {}
                                other => panic!("unexpected plan_and_execute response: {other:?}"),
                            })
                    }
                };
                match res {
                    Ok(()) => {
                        stats.completed += 1;
                        if cfg.probe_inline_ro && !shut.load(Ordering::Acquire) {
                            let t0 = Instant::now();
                            let ro_res = if rng.random_bool(0.5) {
                                mon_client.ping()
                            } else {
                                admin_client.status().map(|_| ())
                            };
                            match ro_res {
                                Ok(()) => {
                                    assert!(
                                        t0.elapsed() < Duration::from_secs(1),
                                        "inline read-only RPC stalled while stalled writers & mutations active: {:?}",
                                        t0.elapsed()
                                    );
                                    stats.ro_probes += 1;
                                }
                                Err(e) if e.is_disconnected() && shut.load(Ordering::Acquire) => {
                                    break;
                                }
                                Err(e) => panic!("inline read-only probe failed: {e:?}"),
                            }
                        }
                        if stats.completed >= 6 && !signaled {
                            signaled = true;
                            ready_tx.send(()).unwrap();
                        }
                        if shut.load(Ordering::Acquire) {
                            break;
                        }
                    }
                    Err(e) if e.is_disconnected() && shut.load(Ordering::Acquire) => break,
                    Err(e) => panic!("mutation worker {} failed: {e:?}", cfg.worker_id),
                }
            }

            stats
        })
    }

    pub(super) fn run() {
        let seed = stress_seed();
        let _repro = ferraid_core::test_seed::SeedGuard::for_test(
            seed,
            "ferraid-control",
            "--lib control::ipc::tests::sim_ipc_concurrent_multiclient_stress",
        );

        let mut acc_rng = derive_rng(seed, 100);
        verify_capped_line_acc_split_crlf(&mut acc_rng);

        let admin_sock = sock_path("stress_admin");
        let mon_sock = sock_path("stress_mon");
        let peek = sample_peek(BOOT_ID, "stress-pool");
        let final_event_seq = Arc::new(AtomicU64::new(0));
        let shutting_down = Arc::new(AtomicBool::new(false));
        let (shutdown_parked_tx, shutdown_parked_rx) = mpsc::channel::<SocketRole>();

        let handler = Arc::new(StressHandler::new(
            peek.clone(),
            Arc::clone(&final_event_seq),
            shutdown_parked_tx,
        ));
        let server = serve(&admin_sock, Some((&mon_sock, None)), Arc::clone(&handler)).unwrap();

        let (stalled_ready_tx, stalled_ready_rx) = mpsc::channel::<()>();
        let (release_stalled_mon_tx, release_stalled_mon_rx) = mpsc::channel::<()>();
        let (poller_ready_tx, poller_ready_rx) = mpsc::channel::<()>();
        let (lag_resume_mon_tx, lag_resume_mon_rx) = mpsc::channel::<()>();
        let (lag_resume_admin_tx, lag_resume_admin_rx) = mpsc::channel::<()>();
        let (mut_ready_tx, mut_ready_rx) = mpsc::channel::<()>();

        // Clients 4 & 5: Stalled/unterminated writers (never send `\n`).
        let c4_mon = mon_sock.clone();
        let c4_ready = stalled_ready_tx.clone();
        let mut c4_rng = derive_rng(seed, 4);
        let client4 = std::thread::spawn(move || {
            let mut stream = UnixStream::connect(&c4_mon).unwrap();
            let prefix = format!(
                "{{\"protocol_version\":{PROTOCOL_VERSION},\"id\":{},\"op\":\"sta",
                c4_rng.random_range(1000..9999)
            );
            stream.write_all(prefix.as_bytes()).unwrap();
            stream.flush().unwrap();
            c4_ready.send(()).unwrap();
            release_stalled_mon_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("release stalled mon writer");
            drop(stream);
        });

        let c5_admin = admin_sock.clone();
        let mut c5_rng = derive_rng(seed, 5);
        let client5 = std::thread::spawn(move || {
            let mut stream = UnixStream::connect(&c5_admin).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(6)))
                .unwrap();
            let prefix = format!(
                "{{\"protocol_version\":{PROTOCOL_VERSION},\"id\":{},\"op\":\"pi",
                c5_rng.random_range(1000..9999)
            );
            stream.write_all(prefix.as_bytes()).unwrap();
            stream.flush().unwrap();
            stalled_ready_tx.send(()).unwrap();

            // Hold open across active workload AND into `server.shutdown()`.
            let mut buf = [0u8; 64];
            match stream.read(&mut buf) {
                Ok(0) => {}
                Err(e) if e.kind() == ErrorKind::ConnectionReset => {}
                other => panic!(
                    "stalled admin writer expected clean EOF/reset on shutdown, got {other:?}"
                ),
            }
        });

        for _ in 0..2 {
            stalled_ready_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("stalled writers must connect and send partial prefix");
        }
        // FIFO accept check: a prompt Pong on both sockets confirms both stalled
        // writers were already accepted without blocking the reactor.
        IpcClient::new(&mon_sock).ping().unwrap();
        IpcClient::new(&admin_sock).ping().unwrap();

        // Continuous `emit_event` driver: initial pulses -> guaranteed ring overflow
        // burst (`EVENT_RING_CAP + 48`) -> paced tail -> terminal event.
        let emitter_peek = peek.clone();
        let emitter_final_seq = Arc::clone(&final_event_seq);
        let mut emitter_rng = derive_rng(seed, 99);
        let emitter = std::thread::spawn(move || {
            let mut emitted = 0u64;
            let emit_one = |p: &PeekHandle, rng: &mut ChaCha8Rng, count: &mut u64| {
                let kind = match rng.random_range(0..3) {
                    0 => EventKind::JobStarted {
                        op: OpKind::Verify,
                        disk: None,
                        guid: None,
                    },
                    1 => EventKind::JobFinished {
                        op: OpKind::Scrub,
                        disk: None,
                        guid: None,
                        error: None,
                        aborted: false,
                    },
                    _ => EventKind::DiskFailed {
                        disk: format!("d{}", *count % 4),
                        guid: None,
                        reason: FailureReason::IoError,
                        error: None,
                    },
                };
                let ev = p.emit_event(Severity::Info, kind);
                *count += 1;
                assert_eq!(ev.seq, *count);
            };

            // Emit initial events until all 4 pollers (2 fast ready + 2 lagging paused)
            // have processed >= 1 event before triggering the burst + paced tail.
            emit_one(&emitter_peek, &mut emitter_rng, &mut emitted);
            let mut ready = 0usize;
            let ready_deadline = Instant::now() + Duration::from_secs(5);
            while ready < 4 {
                match poller_ready_rx.recv_timeout(Duration::from_millis(3)) {
                    Ok(()) => ready += 1,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        assert!(
                            Instant::now() < ready_deadline,
                            "timed out waiting for all 4 event pollers to become ready"
                        );
                        emit_one(&emitter_peek, &mut emitter_rng, &mut emitted);
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        panic!("event poller ready channel disconnected unexpectedly");
                    }
                }
            }

            for _ in 0..(EVENT_RING_CAP + OVERFLOW_EXTRA_EVENTS) {
                emit_one(&emitter_peek, &mut emitter_rng, &mut emitted);
            }
            lag_resume_mon_tx.send(()).unwrap();
            lag_resume_admin_tx.send(()).unwrap();

            for _ in 0..24 {
                std::thread::sleep(Duration::from_millis(2));
                emit_one(&emitter_peek, &mut emitter_rng, &mut emitted);
            }

            let terminal_seq = emitted + 1;
            emitter_final_seq.store(terminal_seq, Ordering::Release);
            emit_one(&emitter_peek, &mut emitter_rng, &mut emitted);
            assert_eq!(emitted, terminal_seq);
            emitted
        });

        // Client 0: 1-byte fragmented NDJSON writes splitting `\r\n` across `read()`.
        let c0_admin = admin_sock.clone();
        let c0_mon = mon_sock.clone();
        let mut c0_rng = derive_rng(seed, 0);
        let client0 = std::thread::spawn(move || {
            for i in 0..8u64 {
                let (sock, req) = if i % 2 == 0 {
                    (&c0_admin, pick_admin_req(&mut c0_rng))
                } else {
                    (&c0_mon, pick_read_only_req(&mut c0_rng))
                };
                send_fragmented_crlf(sock, 10_000 + i, &req, true, &mut c0_rng);
            }
        });

        // Client 1: Random-chunk fragmented NDJSON writes explicitly splitting `\r\n`.
        let c1_admin = admin_sock.clone();
        let c1_mon = mon_sock.clone();
        let mut c1_rng = derive_rng(seed, 1);
        let client1 = std::thread::spawn(move || {
            for i in 0..12u64 {
                let use_admin = match i {
                    0 => true,
                    1 => false,
                    _ => c1_rng.random_bool(0.5),
                };
                let (sock, req) = if use_admin {
                    (&c1_admin, pick_admin_req(&mut c1_rng))
                } else {
                    (&c1_mon, pick_read_only_req(&mut c1_rng))
                };
                send_fragmented_crlf(sock, 20_000 + i, &req, false, &mut c1_rng);
            }
        });

        // Client 2: Trailing second frame (`req1\nreq2\n` in one `write_all`) on `admin.sock`.
        let c2_admin = admin_sock.clone();
        let mut c2_rng = derive_rng(seed, 2);
        let client2 = std::thread::spawn(move || {
            for i in 0..10u64 {
                let req1 = pick_admin_req(&mut c2_rng);
                let req2 = RpcRequest::PreviewPlan {
                    action: PlanAction::DiskFail {
                        disk: TRAILING_FORBIDDEN_DISK.into(),
                    },
                };
                send_double_frame_once(
                    &c2_admin,
                    30_000 + i * 2,
                    &req1,
                    30_001 + i * 2,
                    &req2,
                    i,
                    &mut c2_rng,
                );
            }
        });

        // Client 3: Trailing second frame (`req1\nreq2\n` in one `write_all`) on `mon.sock`.
        let c3_mon = mon_sock.clone();
        let mut c3_rng = derive_rng(seed, 3);
        let client3 = std::thread::spawn(move || {
            for i in 0..10u64 {
                let req1 = pick_read_only_req(&mut c3_rng);
                let req2 = if i == 0 || c3_rng.random_bool(0.5) {
                    RpcRequest::Scrub { verify_only: false }
                } else {
                    pick_read_only_req(&mut c3_rng)
                };
                send_double_frame_once(
                    &c3_mon,
                    40_000 + i * 2,
                    &req1,
                    40_001 + i * 2,
                    &req2,
                    i,
                    &mut c3_rng,
                );
            }
        });

        // Clients 6 & 7: Fast `WaitEvents` long-pollers on `admin.sock` and `mon.sock`.
        let client6 = spawn_event_poller(
            &admin_sock,
            derive_rng(seed, 6),
            &final_event_seq,
            &shutting_down,
            poller_ready_tx.clone(),
            None,
        );
        let client7 = spawn_event_poller(
            &mon_sock,
            derive_rng(seed, 7),
            &final_event_seq,
            &shutting_down,
            poller_ready_tx.clone(),
            None,
        );

        // Clients 8 & 9: Lagging overflow `WaitEvents` pollers on `mon.sock` and `admin.sock`.
        let client8 = spawn_event_poller(
            &mon_sock,
            derive_rng(seed, 8),
            &final_event_seq,
            &shutting_down,
            poller_ready_tx.clone(),
            Some(lag_resume_mon_rx),
        );
        let client9 = spawn_event_poller(
            &admin_sock,
            derive_rng(seed, 9),
            &final_event_seq,
            &shutting_down,
            poller_ready_tx,
            Some(lag_resume_admin_rx),
        );

        // Clients 10 & 11: Concurrent offloaded `smol::unblock` mutations (+ observer
        // denial check on Client 10, inline read-only latency probe on Client 11).
        let client10 = spawn_mutation_worker(
            MutationWorkerCfg {
                worker_id: 10,
                check_observer_denial: true,
                probe_inline_ro: false,
            },
            &admin_sock,
            &mon_sock,
            derive_rng(seed, 10),
            &shutting_down,
            mut_ready_tx.clone(),
        );
        let client11 = spawn_mutation_worker(
            MutationWorkerCfg {
                worker_id: 11,
                check_observer_denial: false,
                probe_inline_ro: true,
            },
            &admin_sock,
            &mon_sock,
            derive_rng(seed, 11),
            &shutting_down,
            mut_ready_tx,
        );

        // Wait for active-phase clients, event emitter, mutation workers, and all
        // 4 `WaitEvents` pollers parked for mid-flight shutdown.
        client0.join().unwrap();
        client1.join().unwrap();
        client2.join().unwrap();
        client3.join().unwrap();
        let total_emitted = emitter.join().unwrap();

        for _ in 0..2 {
            mut_ready_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("mutation workers active phase");
        }

        let mut parked_admin = 0usize;
        let mut parked_mon = 0usize;
        for _ in 0..4 {
            match shutdown_parked_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("all 4 WaitEvents pollers must park for mid-flight shutdown")
            {
                SocketRole::Admin => parked_admin += 1,
                SocketRole::Observer => parked_mon += 1,
            }
        }
        assert_eq!(parked_admin, 2);
        assert_eq!(parked_mon, 2);

        // Cleanly drop the stalled monitor writer right before shutdown while keeping
        // the stalled admin writer, all 4 WaitEvents pollers, and both offloaded
        // mutation workers actively mid-flight across `server.shutdown()`.
        release_stalled_mon_tx.send(()).unwrap();
        client4.join().unwrap();

        shutting_down.store(true, Ordering::Release);
        let shut_t0 = Instant::now();
        server.shutdown().unwrap();
        let shut_elapsed = shut_t0.elapsed();

        assert!(
            shut_elapsed < Duration::from_secs(2),
            "mid-flight server.shutdown() must complete in < 2s, took {shut_elapsed:?}"
        );
        assert!(
            !admin_sock.exists(),
            "admin.sock must be unlinked after shutdown"
        );
        assert!(
            !mon_sock.exists(),
            "mon.sock must be unlinked after shutdown"
        );

        // Join every remaining thread (zero leaked threads/fds).
        client5.join().unwrap();
        let s6 = client6.join().unwrap();
        let s7 = client7.join().unwrap();
        let s8 = client8.join().unwrap();
        let s9 = client9.join().unwrap();
        let m10 = client10.join().unwrap();
        let m11 = client11.join().unwrap();

        for (label, stats) in [
            ("c6-admin", &s6),
            ("c7-mon", &s7),
            ("c8-mon-lag", &s8),
            ("c9-admin-lag", &s9),
        ] {
            assert_eq!(
                stats.cursor, total_emitted,
                "{label} did not reach final event seq {total_emitted}"
            );
            assert_eq!(
                stats.delivered + stats.total_missed,
                total_emitted,
                "{label} exact delivered + missed accounting mismatch"
            );
            assert!(stats.delivered > 0, "{label} must deliver live events");
            let woke_at = stats
                .woke_at
                .unwrap_or_else(|| panic!("{label} must wake on mid-flight shutdown"));
            let wake_lag = woke_at.saturating_duration_since(shut_t0);
            assert!(
                wake_lag < Duration::from_secs(2),
                "{label} shutdown wakeup exceeded 2s: {wake_lag:?}"
            );
        }
        assert!(
            s6.polls >= 2 && s7.polls >= 2,
            "fast pollers must observe multiple live WaitEvents wakeups: admin={}, mon={}",
            s6.polls,
            s7.polls
        );
        assert!(
            s8.total_missed >= OVERFLOW_EXTRA_EVENTS as u64,
            "lagging mon.sock poller must observe missed >= {OVERFLOW_EXTRA_EVENTS}, got {}",
            s8.total_missed
        );
        assert!(
            s9.total_missed >= OVERFLOW_EXTRA_EVENTS as u64,
            "lagging admin.sock poller must observe missed >= {OVERFLOW_EXTRA_EVENTS}, got {}",
            s9.total_missed
        );

        assert!(m10.completed >= 6 && m11.completed >= 6);
        assert!(
            m10.exec_ok + m11.exec_ok > 0,
            "at least one concurrent Execute CAS must succeed"
        );
        assert!(m11.ro_probes > 0, "inline read-only probes must succeed");

        let c = &handler.counters;
        assert!(c.ro_inline.load(Ordering::Relaxed) > 0);
        assert_eq!(
            c.ro_off_reactor.load(Ordering::Relaxed),
            0,
            "read-only RPCs must execute inline on ferraid-ipc reactor"
        );
        assert!(c.mut_calls.load(Ordering::Relaxed) >= 12);
        assert_eq!(
            c.mut_on_reactor.load(Ordering::Relaxed),
            0,
            "mutating RPCs must offload via smol::unblock off ferraid-ipc reactor"
        );
        assert!(
            c.mut_max_concurrent.load(Ordering::Relaxed) >= 2,
            "offloaded smol::unblock mutations must genuinely overlap concurrently, max={}",
            c.mut_max_concurrent.load(Ordering::Relaxed)
        );
        assert_eq!(
            c.observer_mut_seen.load(Ordering::Relaxed),
            0,
            "observer socket must never reach handler for mutating ops"
        );
        assert_eq!(
            c.trailing_frame_seen.load(Ordering::Relaxed),
            0,
            "trailing second frame after first NDJSON newline must never execute"
        );
        assert!(c.wait_events_admin.load(Ordering::Relaxed) > 0);
        assert!(c.wait_events_mon.load(Ordering::Relaxed) > 0);
    }
}

#[test]
fn sim_ipc_concurrent_multiclient_stress() {
    multiclient_stress::run();
}

#[test]
fn mon_sock_warning_wording_names_ferraid_mon_and_root_only_mode() {
    use super::reactor::{format_chgrp_mon_socket_warning, format_missing_mon_group_warning};

    let mon_path = Path::new("/run/ferraid/pools/deadbeef/mon.sock");
    let missing = format_missing_mon_group_warning(mon_path);
    assert!(
        missing.contains("ferraid-mon"),
        "warning must name ferraid-mon: {missing}"
    );
    assert!(
        missing.contains("/etc/group"),
        "warning must explain /etc/group lookup: {missing}"
    );
    assert!(
        missing.contains("root-only mode 0600"),
        "warning must state root-only mode 0600: {missing}"
    );
    assert!(
        missing.contains("0660") && missing.contains(&mon_path.display().to_string()),
        "warning must include 0660 hint and socket path: {missing}"
    );
    assert!(
        !missing.contains("FERRAID_MON_GROUP"),
        "warning must not cite a nonexistent env var: {missing}"
    );

    let err = std::io::Error::from_raw_os_error(libc::EPERM);
    let chgrp = format_chgrp_mon_socket_warning(mon_path, 997, &err);
    assert!(
        chgrp.contains("ferraid-mon")
            && chgrp.contains("gid 997")
            && chgrp.contains("root-only mode 0600")
            && chgrp.contains(&mon_path.display().to_string()),
        "unexpected chgrp warning: {chgrp}"
    );
}

#[test]
fn telemetry_history_roundtrips_over_observer_and_admin_sockets() {
    use ferraid_proto::telemetry::{ArrayLiveTotals, MetricsSample};

    let admin_sock = sock_path("th_admin");
    let mon_sock = sock_path("th_mon");
    let peek = sample_peek(4242, "th-pool");
    for i in 1..=5u64 {
        peek.push_telemetry_sample(MetricsSample {
            uptime_ms: i * 1_000,
            dirty_regions: i,
            array_totals: ArrayLiveTotals {
                guest_read_iops: i * 10,
                guest_p99_us: Some(i * 100),
                ..Default::default()
            },
            disk_rates: Vec::new(),
            vdev_rates: Vec::new(),
        });
    }

    let server = serve(
        &admin_sock,
        Some((&mon_sock, None)),
        PeekEventsTestHandler::new(peek),
    )
    .unwrap();

    // Observer socket (`mon.sock`) permits TelemetryHistory and filters cleanly.
    let ro = IpcClient::new(&mon_sock)
        .telemetry_history(Some(2_000), Some(2))
        .unwrap();
    assert_eq!(ro.boot_id, 4242);
    assert_eq!(ro.samples.len(), 2);
    assert_eq!(ro.samples[0].uptime_ms, 4_000);
    assert_eq!(ro.samples[1].uptime_ms, 5_000);
    assert_eq!(ro.samples[1].array_totals.guest_p99_us, Some(500));

    // Admin socket returns all 5 samples when unfiltered.
    let admin = IpcClient::new(&admin_sock)
        .telemetry_history(None, None)
        .unwrap();
    assert_eq!(admin.boot_id, 4242);
    assert_eq!(admin.samples.len(), 5);
    assert_eq!(admin.samples[0].uptime_ms, 1_000);

    server.shutdown().unwrap();
}

#[test]
fn ipc_client_rejects_unexpected_response_variants_and_short_circuits_plan_and_execute() {
    use ferraid_proto::rpc::JobHandle;
    use std::os::unix::io::FromRawFd;

    // 1. Server always replies with `RpcResponse::Pong` -> every typed helper
    //    except `ping()` rejects it as `RpcClientError::Protocol`, while
    //    `plan_and_execute` short-circuits on non-`Plan` PreviewPlan replies.
    let pong_sock = sock_path("unexpected_pong");
    let srv_pong = serve_fn(&pong_sock, |_| RpcResponse::Pong).unwrap();
    let client = IpcClient::new(&pong_sock);

    fn assert_proto<T>(res: std::result::Result<T, RpcClientError>, op: &str) {
        let err = res
            .err()
            .unwrap_or_else(|| panic!("{op} must reject unexpected Pong"));
        assert!(
            matches!(
                &err,
                RpcClientError::Protocol(msg)
                    if msg.contains(&format!("unexpected response to {op}: pong"))
            ),
            "{op}: expected Protocol mentioning unexpected Pong, got {err:?}"
        );
    }

    assert_proto(client.status(), "status");
    assert_proto(client.events(None, None, None), "events");
    assert_proto(client.telemetry_history(None, None), "telemetry_history");
    assert_proto(client.scrub(false), "scrub");
    assert_proto(
        client.job_control(OpKind::Scrub, JobAction::Pause),
        "job_control",
    );
    assert_proto(client.stop(false, 1_000), "stop");
    assert_proto(
        client.preview_plan(PlanAction::DiskFail { disk: "d0".into() }),
        "preview_plan",
    );
    assert_proto(
        client.execute(
            PlanAction::DiskFail { disk: "d0".into() },
            "fp".into(),
            1,
            ConfirmFlags::default(),
        ),
        "execute",
    );

    let short_circuit = client
        .plan_and_execute(
            PlanAction::DiskFail { disk: "d0".into() },
            ConfirmFlags::default(),
        )
        .unwrap();
    assert!(matches!(short_circuit, RpcResponse::Pong));
    srv_pong.shutdown().unwrap();

    // 2. Execute returning `Accepted { job: Some(handle) }` succeeds with `Ok(Some(handle))`,
    //    while `Accepted { job: None }` is rejected by both `scrub` and `execute`.
    let job_sock = sock_path("execute_accepted_job");
    let expected_job = JobHandle::new(OpKind::Rebuild, 55, 9);
    let srv_job = serve_fn(&job_sock, move |req| match req {
        RpcRequest::Execute { .. } => RpcResponse::Accepted {
            job: Some(expected_job),
        },
        RpcRequest::Scrub { .. } => RpcResponse::Accepted { job: None },
        _ => RpcResponse::Ok,
    })
    .unwrap();
    let job_client = IpcClient::new(&job_sock);
    assert_eq!(
        job_client
            .execute(
                PlanAction::DiskReattach { disk: "d0".into() },
                "fp".into(),
                1,
                ConfirmFlags::default(),
            )
            .unwrap(),
        Some(expected_job)
    );
    assert!(matches!(
        job_client.scrub(false).unwrap_err(),
        RpcClientError::Protocol(msg) if msg.contains("unexpected response to scrub: accepted")
    ));
    srv_job.shutdown().unwrap();

    // 3. Connect and stream non-standard I/O error classification -> RpcClientError::Io.
    let tmp = crate::test_support::tempdir();
    let reg_file = tmp.path().join("not_a_dir");
    std::fs::write(&reg_file, b"file").unwrap();
    let bad_connect_path = reg_file.join("admin.sock");
    let conn_io_err = IpcClient::connect(&bad_connect_path).unwrap_err();
    assert!(
        matches!(conn_io_err, RpcClientError::Io(_)),
        "ENOTDIR on connect must classify as RpcClientError::Io, got {conn_io_err:?}"
    );

    let raw_fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0) };
    assert!(raw_fd >= 0);
    let unconnected = unsafe { UnixStream::from_raw_fd(raw_fd) };
    let stream_io_err = super::client::send_wire(
        unconnected,
        &RpcRequest::Ping,
        Some(Duration::from_millis(50)),
        Some(Duration::from_millis(50)),
    )
    .unwrap_err();
    assert!(
        matches!(stream_io_err, RpcClientError::Io(_)),
        "ENOTCONN on unconnected stream must classify as RpcClientError::Io, got {stream_io_err:?}"
    );

    // 4. Verify `request_kind` variant names remain stable.
    assert_eq!(request_kind(&RpcRequest::Ping), "ping");
    assert_eq!(request_kind(&RpcRequest::Status), "status");
    assert_eq!(
        request_kind(&RpcRequest::Events {
            since_seq: None,
            limit: None,
            wait_ms: None,
        }),
        "events"
    );
    assert_eq!(
        request_kind(&RpcRequest::TelemetryHistory {
            since_uptime_ms: None,
            limit: None,
        }),
        "telemetry_history"
    );
    assert_eq!(
        request_kind(&RpcRequest::Scrub { verify_only: false }),
        "scrub"
    );
    assert_eq!(
        request_kind(&RpcRequest::JobControl {
            op: OpKind::Scrub,
            action: JobAction::Pause,
        }),
        "job_control"
    );
    assert_eq!(
        request_kind(&RpcRequest::Stop {
            force: false,
            timeout_ms: 1000,
        }),
        "stop"
    );
    assert_eq!(
        request_kind(&RpcRequest::PreviewPlan {
            action: PlanAction::DiskFail { disk: "d0".into() },
        }),
        "preview_plan"
    );
    assert_eq!(
        request_kind(&RpcRequest::Execute {
            action: PlanAction::DiskFail { disk: "d0".into() },
            expected_fingerprint: "fp".into(),
            expected_seqno: 1,
            confirm: ConfirmFlags::default(),
        }),
        "execute"
    );
}

#[test]
fn write_json_line_timeout_fails_when_socket_send_buffer_is_saturated() {
    let (mut writer, reader) = UnixStream::pair().unwrap();
    writer.set_nonblocking(true).unwrap();
    let filler = [b'x'; 4096];
    let mut filled = 0usize;
    loop {
        match writer.write(&filler) {
            Ok(0) => break,
            Ok(n) => {
                filled += n;
                assert!(
                    filled < 64 << 20,
                    "unexpectedly wrote >64 MiB into UnixStream::pair without WouldBlock"
                );
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => break,
            Err(e) => panic!("unexpected write error while saturating send buffer: {e}"),
        }
    }

    let mut async_writer = smol::Async::new(writer).unwrap();
    let resp = WireResponse::new(
        Some(1),
        RpcResponse::Error {
            code: RpcErrorCode::Internal,
            message: "z".repeat(8192),
        },
    );
    let t0 = Instant::now();
    let err = smol::block_on(write_json_line_timeout(
        &mut async_writer,
        &resp,
        Duration::from_millis(30),
    ))
    .unwrap_err();
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "write_json_line_timeout must abort promptly after 30ms, took {:?}",
        t0.elapsed()
    );
    assert!(
        format!("{err:#}").contains("timed out writing ipc frame"),
        "expected write timeout error, got: {err:#}"
    );

    // Dropping peer causes write_json_line_timeout to report the underlying write error.
    drop(reader);
    let pipe_err = smol::block_on(write_json_line_timeout(
        &mut async_writer,
        &resp,
        Duration::from_secs(1),
    ))
    .unwrap_err();
    assert!(
        format!("{pipe_err:#}").contains("write ipc frame"),
        "expected write ipc frame error after peer close, got: {pipe_err:#}"
    );
}

#[test]
fn server_idle_request_read_timeout_returns_invalid_request() {
    let path = sock_path("idle_read_timeout");
    let server = serve_fn(&path, test_handler).unwrap();

    let mut stream = UnixStream::connect(&path).unwrap();
    stream
        .set_read_timeout(Some(IO_TIMEOUT + Duration::from_secs(4)))
        .unwrap();
    // Send a partial frame with no trailing newline and leave the socket open
    // past the server's `IO_TIMEOUT` so `handle_connection` times out reading.
    stream.write_all(b"{\"protocol_version\":2").unwrap();
    stream.flush().unwrap();

    let mut line = String::new();
    let n = BufReader::new(stream).read_line(&mut line).unwrap();
    assert!(n > 0, "server must emit timeout error reply before closing");
    let resp: WireResponse = serde_json::from_str(line.trim_end()).unwrap();
    assert_eq!(resp.protocol_version, PROTOCOL_VERSION);
    assert_eq!(resp.id, None);
    assert!(
        matches!(
            &resp.resp,
            RpcResponse::Error {
                code: RpcErrorCode::InvalidRequest,
                message,
            } if message.contains("timed out reading request")
        ),
        "expected InvalidRequest read timeout error, got: {:?}",
        resp.resp
    );

    server.shutdown().unwrap();
}
