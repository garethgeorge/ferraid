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
            RpcRequest::Scrub { verify_only } => HandlerAction::Reply(RpcResponse::Accepted {
                job: Some(if verify_only {
                    OpKind::Verify
                } else {
                    OpKind::Scrub
                }),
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
        RpcRequest::Scrub { verify_only } => RpcResponse::Accepted {
            job: Some(if verify_only {
                OpKind::Verify
            } else {
                OpKind::Scrub
            }),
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
    assert!(request(&path, &RpcRequest::Ping).is_err());
    assert!(IpcClient::connect(&path).is_err());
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
    assert!(serve(&dup_path, Some((&dup_path, None)), FnHandler(test_handler)).is_err());

    // 5. Partial bind failure (mon_sock already live) rolls back newly bound admin_sock.
    let existing_mon = sock_path("existing_mon");
    let live_srv = serve_fn(&existing_mon, test_handler).unwrap();
    let rollback_admin = sock_path("rollback_admin");
    assert!(
        serve(
            &rollback_admin,
            Some((&existing_mon, None)),
            FnHandler(test_handler)
        )
        .is_err()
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
        RpcResponse::Accepted {
            job: Some(OpKind::Scrub)
        }
    ));

    // Wake all 48 observer waiters and verify they drain cleanly.
    let ev1 = peek.emit_event(Severity::Info, EventKind::JobStarted { op: OpKind::Verify });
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

    // 3. When non-root, PermissionDenied on admin_sock falls back to mon_sock.
    if std::fs::metadata(&mon_sock).unwrap().uid() != 0 {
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
    }

    // 4. Both sockets missing -> error.
    let missing_mon = sock_path("ro_missing_mon");
    assert!(IpcClient::connect_read_only(&missing_admin, &missing_mon).is_err());
    assert!(request_read_only(&missing_admin, &missing_mon, &RpcRequest::Ping).is_err());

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
        bg_peek.emit_event(Severity::Info, EventKind::JobStarted { op: OpKind::Verify })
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
    assert_eq!(client.scrub(false).unwrap(), Some(OpKind::Scrub));
    assert_eq!(client.scrub(true).unwrap(), Some(OpKind::Verify));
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
