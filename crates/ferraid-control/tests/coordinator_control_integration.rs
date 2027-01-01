//! Cross-layer integration tests exercising `ferraid-datapath`'s coordinator
//! (`ferraid-coord`) together with `ferraid-control`'s [`build_status_info`],
//! [`PeekHandle`] events, live [`IpcServer`] / [`IpcClient::events`]
//! long-polling, and pool creation (`format_pool_with_options`).

use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ferraid_control::admin::pool_create::{CreateOptions, format_pool_with_options};
use ferraid_control::control::ipc::{self, HandlerAction, IpcClient, IpcHandler, SocketRole};
use ferraid_control::control::pool_service::build_status_info;
use ferraid_core::array::OpKind;
use ferraid_core::blockdev::{AlignedBuf, UnfilledBuf};
use ferraid_datapath::coordinator::{
    CoordHandle, CoordMsg, CoordinatorBoot, IoReply, PeekHandle, QueueBridge, StartOptions, VdevOp,
    spawn_with_options,
};
use ferraid_datapath::disk::probe::ScanConfig;
use ferraid_proto::rpc::{RpcErrorCode, RpcRequest, RpcResponse};
use ferraid_proto::status::{CompletedJob, EventKind, JobTerminalState};
use ferraid_proto::telemetry::IoClass;
use tempfile::TempDir;

struct PoolFixture {
    _dir: TempDir,
    pools_dir: PathBuf,
}

impl PoolFixture {
    fn scan(&self) -> ScanConfig {
        ScanConfig::only_dir(self._dir.path())
    }
}

struct ShortSockDir {
    _dir: TempDir,
    sock: PathBuf,
}

impl ShortSockDir {
    fn new(name: &str) -> Self {
        let dir = tempfile::Builder::new()
            .prefix("fr-ctl-")
            .tempdir_in("/tmp")
            .expect("create short socket tempdir in /tmp");
        let sock = dir.path().join(format!("{name}.sock"));
        assert!(
            sock.as_os_str().len() < 100,
            "socket path {} exceeds safe SUN_LEN bound",
            sock.display()
        );
        Self { _dir: dir, sock }
    }

    fn sock(&self) -> &Path {
        &self.sock
    }
}

struct PeekCoordIpcHandler {
    peek: PeekHandle,
}

impl IpcHandler for PeekCoordIpcHandler {
    fn handle(&self, _role: SocketRole, req: RpcRequest) -> HandlerAction {
        match req {
            RpcRequest::Ping => HandlerAction::Reply(RpcResponse::Pong),
            RpcRequest::Status => {
                HandlerAction::Reply(RpcResponse::Status(build_status_info(&self.peek)))
            }
            RpcRequest::Events {
                since_seq,
                limit,
                wait_ms,
            } => {
                if let Some(ms) = wait_ms.filter(|&ms| ms > 0)
                    && since_seq.is_some()
                {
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
            other => HandlerAction::Reply(RpcResponse::Error {
                code: RpcErrorCode::InvalidRequest,
                message: format!("unsupported test op: {other:?}"),
            }),
        }
    }
}

fn make_sparse(path: &Path, len: u64) {
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .unwrap();
    f.set_len(len).unwrap();
}

fn create_gpt_fixture(name: &str) -> PoolFixture {
    let dir = TempDir::new().unwrap();
    let pools_dir = dir.path().join("pools");
    let d0 = dir.path().join("d0.img");
    let d1 = dir.path().join("d1.img");
    let p0 = dir.path().join("p0.img");
    let disk_len: u64 = 20 << 20;

    for p in [&d0, &d1, &p0] {
        make_sparse(p, disk_len);
    }

    format_pool_with_options(
        name,
        &[d0.clone(), d1.clone()],
        std::slice::from_ref(&p0),
        64 << 10,
        &CreateOptions {
            host_config_dir: Some(pools_dir.clone()),
            ..Default::default()
        },
    )
    .unwrap();

    PoolFixture {
        _dir: dir,
        pools_dir,
    }
}

fn send_io(handle: &CoordHandle, vdev: usize, op: VdevOp) -> IoReply {
    let bridge = QueueBridge::new().unwrap();
    handle.send(CoordMsg::Io {
        vdev,
        tag: 0,
        op,
        reply: bridge.clone(),
    });
    let mut counter = 0u64;
    let rc = unsafe {
        libc::read(
            bridge.eventfd_raw(),
            &mut counter as *mut u64 as *mut libc::c_void,
            8,
        )
    };
    assert_eq!(rc, 8, "QueueBridge eventfd read");
    bridge.drain().pop().expect("one IoReply")
}

fn write_vdev(handle: &CoordHandle, vdev: usize, off: u64, fill: u8, len: usize) -> i32 {
    let mut buf = AlignedBuf::new(len);
    buf.as_mut_slice().fill(fill);
    send_io(handle, vdev, VdevOp::Write { off, data: buf }).result
}

fn read_vdev(handle: &CoordHandle, vdev: usize, off: u64, len: u32) -> (i32, Option<Vec<u8>>) {
    let reply = send_io(
        handle,
        vdev,
        VdevOp::Read {
            off,
            buf: UnfilledBuf::new(len as usize),
        },
    );
    let bytes = (reply.result >= 0)
        .then(|| {
            reply
                .data
                .and_then(|b| b.as_filled().map(|a| a.as_slice().to_vec()))
        })
        .flatten();
    (reply.result, bytes)
}

fn flush_vdev(handle: &CoordHandle, vdev: usize) -> i32 {
    send_io(handle, vdev, VdevOp::Flush).result
}

fn stop_clean(boot: CoordinatorBoot) {
    boot.handle.settle().unwrap();
    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();
}

fn wait_job_done(handle: &CoordHandle, kind: OpKind) -> CompletedJob {
    for _ in 0..1500 {
        let st = handle.status().unwrap();
        if st.op(kind).is_none()
            && let Some(last) = st.last_job(kind)
        {
            return last.clone();
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("{} did not finish in time", kind.name());
}

#[test]
fn verify_scrub_telemetry_events_and_heartbeat() {
    let fx = create_gpt_fixture("vpool");
    let mut opts = StartOptions::for_pool("vpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    let boot = spawn_with_options(opts).unwrap();
    boot.waiter.wait().unwrap();

    // Heartbeat responds promptly.
    boot.handle.heartbeat(Duration::from_secs(2)).unwrap();

    // Write + read populates MeteredUringDev AtomicDiskTelemetry visible lock-free via build_status_info(&boot.peek).
    assert_eq!(write_vdev(&boot.handle, 0, 0, 0x42, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    let (r, b) = read_vdev(&boot.handle, 0, 0, 8192);
    assert_eq!(r, 8192);
    assert_eq!(b.unwrap(), vec![0x42; 8192]);

    let info = build_status_info(&boot.peek);
    assert_eq!(info.boot_id, boot.boot_id);
    assert_eq!(info.disk_os.len(), 3);
    assert!(
        info.disk_os[0].lat.class(IoClass::Data).write.count > 0,
        "d0 must record Data write OS latency"
    );
    assert!(
        info.disk_os[2].lat.class(IoClass::Parity).write.count > 0,
        "p0 must record Parity write OS latency"
    );
    assert!(
        info.disk_os[2].lat.class(IoClass::Intent).write.count > 0,
        "p0 must record Intent write OS latency"
    );

    // Run read-only verify sweep and check CompletedJob + events via boot.peek.
    let op = boot.handle.scrub_or_verify(true).unwrap();
    assert_eq!(op.kind, OpKind::Verify);
    assert_eq!(op.boot_id, boot.boot_id);
    assert!(op.job_id >= 2);
    let vs = wait_job_done(&boot.handle, OpKind::Verify);
    assert_eq!(vs.handle(), op);
    assert_eq!(vs.terminal, JobTerminalState::Succeeded);
    let vrep = vs.verify_report().unwrap();
    assert!(!vrep.aborted);
    assert_eq!(vrep.mismatched_bytes, 0);
    assert!(vrep.clean_bytes > 0);

    // Run full scrub sweep too.
    let sop = boot.handle.scrub_or_verify(false).unwrap();
    assert_eq!(sop.kind, OpKind::Scrub);
    assert_eq!(sop.boot_id, boot.boot_id);
    assert!(sop.job_id > op.job_id);
    let ss = wait_job_done(&boot.handle, OpKind::Scrub);
    assert_eq!(ss.handle(), sop);
    assert_eq!(ss.terminal, JobTerminalState::Succeeded);
    assert!(!ss.scrub_report().unwrap().aborted);

    let (evs, latest_seq, missed) = boot.peek.events(None, None);
    assert_eq!(missed, 0);
    assert!(latest_seq >= 4);
    assert!(evs.iter().any(|e| matches!(
        e.kind,
        EventKind::JobFinished {
            op: OpKind::Verify,
            ..
        }
    )));
    assert!(evs.iter().any(|e| matches!(
        e.kind,
        EventKind::JobFinished {
            op: OpKind::Scrub,
            ..
        }
    )));

    let post = build_status_info(&boot.peek);
    assert!(post.recent_events.iter().any(|e| matches!(
        e.kind,
        EventKind::JobFinished {
            op: OpKind::Scrub,
            ..
        }
    )));

    stop_clean(boot);
}

#[test]
fn events_long_poll_over_ipc_wakes_immediately_when_verify_and_scrub_finish() {
    let fx = create_gpt_fixture("evpoll");
    let mut opts = StartOptions::for_pool("evpoll");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    let boot = spawn_with_options(opts).unwrap();
    boot.waiter.wait().unwrap();
    let _ = wait_job_done(&boot.handle, OpKind::Resync);

    let sock_dir = ShortSockDir::new("evpoll");
    let server = ipc::serve(
        sock_dir.sock(),
        None,
        PeekCoordIpcHandler {
            peek: boot.peek.clone(),
        },
    )
    .unwrap();
    let client = IpcClient::new(sock_dir.sock());

    // Live Status over IPC matches build_status_info(&boot.peek).
    match client.call(&RpcRequest::Status).unwrap() {
        RpcResponse::Status(info) => {
            assert_eq!(info.boot_id, boot.boot_id);
            assert_eq!(info.status.array_name, "evpoll");
        }
        other => panic!("expected Status response, got {other:?}"),
    }

    let initial = client.events(None, None, None).unwrap();
    assert_eq!(initial.boot_id, boot.boot_id);
    assert_eq!(initial.missed, 0);
    let mut cursor = initial.latest_seq;

    // 1. Park a long-poll, start Verify, and assert immediate wakeup through JobFinished.
    let poll_sock = sock_dir.sock().to_path_buf();
    let verify_poller = std::thread::spawn(move || {
        let c = IpcClient::new(&poll_sock);
        let mut cur = cursor;
        loop {
            let t0 = Instant::now();
            let reply = c.events(Some(cur), None, Some(15_000)).unwrap();
            assert!(
                t0.elapsed() < Duration::from_secs(3),
                "Verify long-poll stalled instead of waking immediately: {:?}",
                t0.elapsed()
            );
            assert_eq!(reply.missed, 0);
            cur = reply.latest_seq;
            if reply.events.iter().any(|e| {
                matches!(
                    e.kind,
                    EventKind::JobFinished {
                        op: OpKind::Verify,
                        error: None,
                        aborted: false,
                        ..
                    }
                )
            }) {
                return cur;
            }
        }
    });
    std::thread::sleep(Duration::from_millis(30));
    let verify_handle = boot.handle.scrub_or_verify_rpc(true).unwrap().unwrap();
    assert_eq!(verify_handle.kind, OpKind::Verify);
    assert_eq!(verify_handle.boot_id, boot.boot_id);
    assert!(verify_handle.job_id >= 2);
    cursor = verify_poller.join().unwrap();

    // Publish-before-emit invariant: build_status_info immediately reflects finished Verify.
    let after_verify = build_status_info(&boot.peek);
    assert!(after_verify.status.ops.is_empty());
    assert!(after_verify.status.last_job(OpKind::Verify).is_some());

    // 2. Park a long-poll, start Scrub, and assert immediate wakeup through JobFinished.
    let poll_sock = sock_dir.sock().to_path_buf();
    let scrub_poller = std::thread::spawn(move || {
        let c = IpcClient::new(&poll_sock);
        let mut cur = cursor;
        loop {
            let t0 = Instant::now();
            let reply = c.events(Some(cur), None, Some(15_000)).unwrap();
            assert!(
                t0.elapsed() < Duration::from_secs(3),
                "Scrub long-poll stalled instead of waking immediately: {:?}",
                t0.elapsed()
            );
            assert_eq!(reply.missed, 0);
            cur = reply.latest_seq;
            if reply.events.iter().any(|e| {
                matches!(
                    e.kind,
                    EventKind::JobFinished {
                        op: OpKind::Scrub,
                        error: None,
                        aborted: false,
                        ..
                    }
                )
            }) {
                return cur;
            }
        }
    });
    std::thread::sleep(Duration::from_millis(30));
    let scrub_handle = boot.handle.scrub_or_verify_rpc(false).unwrap().unwrap();
    assert_eq!(scrub_handle.kind, OpKind::Scrub);
    assert_eq!(scrub_handle.boot_id, boot.boot_id);
    assert!(scrub_handle.job_id > verify_handle.job_id);
    let _final_cursor = scrub_poller.join().unwrap();

    let after_scrub = build_status_info(&boot.peek);
    assert!(after_scrub.status.ops.is_empty());
    assert!(after_scrub.status.last_job(OpKind::Scrub).is_some());

    server.shutdown().unwrap();
    stop_clean(boot);
}

#[test]
fn daemon_housekeeping_populates_telemetry_history_over_ipc() {
    let fx = create_gpt_fixture("thpool");
    let mut opts = StartOptions::for_pool("thpool");
    opts.host_config_dir = Some(fx.pools_dir.clone());
    opts.scan = fx.scan();
    let boot = spawn_with_options(opts).unwrap();
    boot.waiter.wait().unwrap();

    let sock_dir = ShortSockDir::new("thpool");
    let server = ipc::serve(
        sock_dir.sock(),
        None,
        PeekCoordIpcHandler {
            peek: boot.peek.clone(),
        },
    )
    .unwrap();
    let client = IpcClient::new(sock_dir.sock());

    // Drive real writes so the next 1 s housekeeping tick records non-zero rates.
    for i in 0..8u64 {
        assert_eq!(write_vdev(&boot.handle, 0, i * 4096, 0x5A, 4096), 4096);
    }
    assert_eq!(flush_vdev(&boot.handle, 0), 0);

    // Wait up to 4 s for at least one housekeeping-driven sample to appear.
    let deadline = Instant::now() + Duration::from_secs(4);
    let reply = loop {
        let rep = client.telemetry_history(None, Some(120)).unwrap();
        if !rep.samples.is_empty() {
            break rep;
        }
        assert!(
            Instant::now() < deadline,
            "expected coordinator housekeeping tick to populate telemetry_history"
        );
        std::thread::sleep(Duration::from_millis(50));
    };

    assert_eq!(reply.boot_id, boot.boot_id);
    let sample = reply.samples.last().unwrap();
    assert!(sample.uptime_ms > 0);
    assert_eq!(sample.disk_rates.len(), 3);
    assert!(
        sample.vdev_rates.is_empty(),
        "daemon history samples must omit per-vdev rates"
    );
    assert!(
        reply
            .samples
            .iter()
            .any(|s| s.array_totals.dev_write_bps > 0),
        "expected non-zero dev_write_bps in daemon history: {:?}",
        reply.samples
    );

    // `since_uptime_ms` strictly filters out already-seen ticks.
    let empty = client
        .telemetry_history(Some(sample.uptime_ms), None)
        .unwrap();
    assert!(empty.samples.is_empty());

    server.shutdown().unwrap();
    stop_clean(boot);
}
