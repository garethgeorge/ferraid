//! Protocol v2 `StreamFrame` chaos and backpressure tests exercising
//! [`Observer`], [`SubscriberQueue`], [`PeekHandle`], and real Unix-domain
//! socket streaming (`ipc::serve_v2` with explicit [`GroupPolicy`]):
//!
//! 1. **Slow-subscriber ring overflow & fast-sibling isolation:** One slow
//!    stalled UDS `Subscribe` client, one actively drained sibling UDS client,
//!    and one unconsumed direct `Observer` `SubscriberQueue`, bursting more
//!    than `SUBSCRIBER_QUEUE_CAP` events through `PeekHandle` (`EventBus`)
//!    while verifying `StreamFrame::Lagged { skipped_events }`, exact
//!    event/skip conservation, unsent-`Snapshot` preservation, zero drops on
//!    the fast sibling, and responsive `CoordHandle::heartbeat` + `Ping`.
//! 2. **Abrupt subscriber UDS disconnect mid-stream:** Dropping streaming UDS
//!    clients abruptly after `Snapshot` + first event while `Observer` keeps
//!    emitting events and 1 s ticks; verifies clean broken-pipe handling,
//!    unregistration without panicking or wedging, and continued service for
//!    subsequent `Ping`/`Status`/`Subscribe` clients.
//! 3. **Hostile NDJSON frames on `ipc` UDS:** Sending `> MAX_FRAME_BYTES`
//!    (1 MiB) lines (terminated & unterminated), truncated/unterminated JSON,
//!    invalid JSON syntax, empty lines, invalid UTF-8, unsupported protocol
//!    versions, and concurrent hostile connection storms while a live
//!    `Subscribe` sibling receives continuous events cleanly.
//! 4. **Bursty concurrent `Subscribe`/unsubscribe churn under live `Observer`
//!    ticks:** Rapidly connecting, subscribing, reading initial `Snapshot`,
//!    and dropping concurrent UDS subscribers across live events and 1 s ticks;
//!    verifies zero leaked registrations (both in `IpcHandler` and inside
//!    `Observer`'s `EventBus`) and clean `observer.shutdown()` +
//!    `server.shutdown()`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::OpenOptions;
use std::io::{self, BufRead, BufReader, ErrorKind, Write};
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use ferraid_control::admin::pool_create::{CreateOptions, format_pool_with_options};
use ferraid_control::control::ipc::{self, HandlerAction, IpcHandler, IpcServer, MAX_FRAME_BYTES};
use ferraid_control::control::observer::{
    Observer, ObserverHandle, SUBSCRIBER_QUEUE_CAP, SubscriberQueue, SubscriberRegistration,
};
use ferraid_control::control::peer_auth::{GroupPolicy, PeerAuth};
use ferraid_core::array::{ArrayStats, DiskHealth, OpKind};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{Guid, MemberRole, MemberState, MetadataMode, ParityScheme};
use ferraid_datapath::coordinator::{
    AttachedVdevBinding, CoordinatorBoot, CoreStateSnapshot, PeekHandle, StartOptions,
    spawn_with_options,
};
use ferraid_datapath::io::metered_dev::{AtomicDiskTelemetry, GuestVdevTelemetry};
use ferraid_proto::rpc::{
    PROTOCOL_VERSION, RpcErrorCode, RpcRequest, RpcResponse, StatusInfo, StreamFrame, WireRequest,
    WireResponse,
};
use ferraid_proto::status::{ArrayState, EventKind, MemberStatus, MetadataStatus, Severity};
use tempfile::TempDir;

// ---- Shared Chaos Harness --------------------------------------------------

/// Short `/tmp/fr-ch-XXXXXX` tempdir guaranteeing `pool.sock` stays well under
/// Linux's 108-byte `sockaddr_un.sun_path` limit regardless of `$TMPDIR`.
struct ShortSockDir {
    _dir: TempDir,
    sock: PathBuf,
}

impl ShortSockDir {
    fn new(name: &str) -> Self {
        let dir = tempfile::Builder::new()
            .prefix("fr-ch-")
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

fn admin_policy_for_self() -> GroupPolicy {
    // Safety: `geteuid` is always safe and side-effect-free.
    GroupPolicy::for_test_admin_uid(unsafe { libc::geteuid() })
}

struct ChaosHandlerState {
    obs: ObserverHandle,
    next_sub_id: AtomicU64,
    registered: AtomicUsize,
    unsubscribed: AtomicUsize,
    active_subs: Mutex<BTreeSet<u64>>,
    unsubscribed_ids: Mutex<Vec<u64>>,
    sub_queues: Mutex<BTreeMap<u64, Arc<SubscriberQueue>>>,
}

impl ChaosHandlerState {
    fn new(obs: ObserverHandle) -> Arc<Self> {
        Arc::new(Self {
            obs,
            next_sub_id: AtomicU64::new(0),
            registered: AtomicUsize::new(0),
            unsubscribed: AtomicUsize::new(0),
            active_subs: Mutex::new(BTreeSet::new()),
            unsubscribed_ids: Mutex::new(Vec::new()),
            sub_queues: Mutex::new(BTreeMap::new()),
        })
    }

    fn registered_count(&self) -> usize {
        self.registered.load(Ordering::Acquire)
    }

    fn unsubscribed_count(&self) -> usize {
        self.unsubscribed.load(Ordering::Acquire)
    }

    fn active_sub_count(&self) -> usize {
        self.active_subs.lock().unwrap().len()
    }

    fn queue_for(&self, sub_id: u64) -> Option<Arc<SubscriberQueue>> {
        self.sub_queues.lock().unwrap().get(&sub_id).cloned()
    }

    fn was_unsubscribed(&self, sub_id: u64) -> bool {
        self.unsubscribed_ids.lock().unwrap().contains(&sub_id)
    }
}

struct ChaosIpcHandler(Arc<ChaosHandlerState>);

impl IpcHandler for ChaosIpcHandler {
    fn handle(&self, _peer: PeerAuth, req: RpcRequest) -> HandlerAction {
        match req {
            RpcRequest::Ping => HandlerAction::Reply(RpcResponse::Pong),
            RpcRequest::Status => match self.0.obs.status_info() {
                Ok(info) => HandlerAction::Reply(RpcResponse::Status(info)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
                    message: format!("{e:#}"),
                }),
            },
            RpcRequest::Events { since_seq, limit } => match self.0.obs.events(since_seq, limit) {
                Ok((events, latest_seq)) => {
                    HandlerAction::Reply(RpcResponse::Events { events, latest_seq })
                }
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
                    message: format!("{e:#}"),
                }),
            },
            RpcRequest::Subscribe {
                since_event_seq,
                metrics_interval_ms,
                status_interval_ms,
            } => {
                let sub_id = self.0.next_sub_id.fetch_add(1, Ordering::Relaxed) + 1;
                let queue = SubscriberQueue::new();
                self.0.active_subs.lock().unwrap().insert(sub_id);
                self.0
                    .sub_queues
                    .lock()
                    .unwrap()
                    .insert(sub_id, Arc::clone(&queue));
                self.0.registered.fetch_add(1, Ordering::Release);
                self.0.obs.register_subscriber(SubscriberRegistration {
                    id: sub_id,
                    since_event_seq,
                    metrics_interval_ms,
                    status_interval_ms,
                    queue: Arc::clone(&queue),
                });
                HandlerAction::Stream { sub_id, queue }
            }
            other => HandlerAction::Reply(RpcResponse::Error {
                code: RpcErrorCode::InvalidRequest,
                message: format!("unsupported chaos test op: {other:?}"),
            }),
        }
    }

    fn on_unsubscribe(&self, sub_id: u64) {
        self.0.active_subs.lock().unwrap().remove(&sub_id);
        self.0.unsubscribed_ids.lock().unwrap().push(sub_id);
        self.0.unsubscribed.fetch_add(1, Ordering::Release);
        self.0.obs.unregister_subscriber(sub_id);
    }
}

fn spawn_chaos_server(sock: &Path, obs: &Observer) -> (IpcServer, Arc<ChaosHandlerState>) {
    let state = ChaosHandlerState::new(obs.handle());
    let server = ipc::serve_v2(
        sock,
        admin_policy_for_self(),
        ChaosIpcHandler(Arc::clone(&state)),
    )
    .expect("serve_v2 chaos IPC server");
    (server, state)
}

fn sample_peek(array_name: &str, with_vdev: bool) -> PeekHandle {
    let started_at = Instant::now();
    let members = vec![
        MemberStatus {
            name: "d0".into(),
            guid: Guid([0x11; 32]),
            role: MemberRole::Data,
            state: MemberState::Ok,
            dref: DiskRef::Data(0),
            dev_path: "/dev/null".into(),
            health: DiskHealth::Healthy,
            size_bytes: 16 << 20,
            metrics: DiskMetrics::default(),
            slot: None,
            io_offset: 0,
            failure_reason: None,
        },
        MemberStatus {
            name: "p0".into(),
            guid: Guid([0x22; 32]),
            role: MemberRole::Parity,
            state: MemberState::Ok,
            dref: DiskRef::Parity(0),
            dev_path: "/dev/null".into(),
            health: DiskHealth::Healthy,
            size_bytes: 16 << 20,
            metrics: DiskMetrics::default(),
            slot: None,
            io_offset: 0,
            failure_reason: None,
        },
    ];
    let disk_telemetry = vec![
        Arc::new(AtomicDiskTelemetry::new(started_at)),
        Arc::new(AtomicDiskTelemetry::new(started_at)),
    ];
    let vdevs = if with_vdev {
        vec![AttachedVdevBinding {
            name: "d0".into(),
            dev_id: 0,
            bdev_path: "/dev/null".into(),
            symlink_path: None,
            size_bytes: 16 << 20,
            guest_telemetry: Arc::new(GuestVdevTelemetry::new()),
        }]
    } else {
        Vec::new()
    };

    PeekHandle::new(CoreStateSnapshot {
        snapshot_version: 1,
        boot_id: 777,
        started_at,
        array_name: array_name.into(),
        array_guid: Guid([0xAA; 32]),
        config_seqno: 1,
        state: ArrayState::Healthy,
        stats: ArrayStats::default(),
        dirty_regions: 0,
        members,
        disk_telemetry,
        active_jobs: Vec::new(),
        recent_jobs: Vec::new(),
        granule_size: 4096,
        region_size: 65536,
        parity_cover: 16 << 20,
        metadata_mode: MetadataMode::Gpt,
        metadata: MetadataStatus::default(),
        parity_scheme: ParityScheme::Native,
        read_only: false,
        intent_degraded: false,
        intent_degraded_members: Vec::new(),
        warnings: Vec::new(),
        config_redundancy_warning: None,
        vdevs,
        user_recovery_unavailable: false,
    })
}

struct PoolFixture {
    _dir: TempDir,
    pools_dir: PathBuf,
    d0: PathBuf,
    d1: PathBuf,
    p0: PathBuf,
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
        4096,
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
        d0,
        d1,
        p0,
    }
}

fn stop_clean(boot: CoordinatorBoot) {
    boot.handle.settle().unwrap();
    boot.handle.shutdown();
    boot.join.join().unwrap().unwrap();
}

// ---- UDS Subscribe Client Helper -------------------------------------------

struct SubClient {
    reader: BufReader<UnixStream>,
    line: String,
}

impl SubClient {
    fn connect(
        sock: &Path,
        since_event_seq: Option<u64>,
        metrics_interval_ms: Option<u64>,
        status_interval_ms: Option<u64>,
        read_timeout: Duration,
    ) -> Result<Self> {
        let mut stream =
            UnixStream::connect(sock).with_context(|| format!("connect UDS {}", sock.display()))?;
        stream.set_read_timeout(Some(read_timeout))?;
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;

        let mut payload = serde_json::to_vec(&WireRequest::new(RpcRequest::Subscribe {
            since_event_seq,
            metrics_interval_ms,
            status_interval_ms,
        }))?;
        payload.push(b'\n');
        stream.write_all(&payload)?;
        stream.flush()?;

        Ok(Self {
            reader: BufReader::new(stream),
            line: String::new(),
        })
    }

    fn set_read_timeout(&self, timeout: Duration) -> io::Result<()> {
        self.reader.get_ref().set_read_timeout(Some(timeout))
    }

    fn read_frame(&mut self) -> Result<Option<StreamFrame>> {
        self.line.clear();
        let n = self.reader.read_line(&mut self.line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = self.line.trim_end();
        if let Ok(wire_resp) = serde_json::from_str::<WireResponse>(trimmed) {
            bail!("unexpected WireResponse on Subscribe stream: {wire_resp:?}");
        }
        let frame: StreamFrame = serde_json::from_str(trimmed)
            .with_context(|| format!("parse StreamFrame: {trimmed}"))?;
        Ok(Some(frame))
    }

    fn expect_initial_snapshot(&mut self) -> Result<StatusInfo> {
        match self.read_frame()? {
            Some(StreamFrame::Snapshot(info)) => Ok(*info),
            other => bail!("expected initial StreamFrame::Snapshot, got {other:?}"),
        }
    }
}

fn wait_until(timeout: Duration, mut pred: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred() {
            return true;
        }
        thread::sleep(Duration::from_millis(10));
    }
    pred()
}

// ============================================================================
// 1. Slow-subscriber ring overflow (`Lagged`) & fast-sibling + heartbeat isolation
// ============================================================================

#[test]
fn slow_subscriber_ring_overflow_emits_lagged_and_isolates_fast_sibling_and_heartbeat() {
    const WAVES: usize = 24;
    const EVENTS_PER_WAVE: usize = 12;
    const BURST_EVENTS: usize = WAVES * EVENTS_PER_WAVE; // 288 >> SUBSCRIBER_QUEUE_CAP (64)
    const TOTAL_EVENTS: usize = BURST_EVENTS + 1; // +1 sentinel
    const SENTINEL_GRANULE: u64 = 999_999;
    // 16 KiB per event -> ~4.6 MiB total burst, guaranteeing kernel UDS send buffer
    // exhaustion AND `SubscriberQueue` overflow on any Linux host without approaching
    // `MAX_FRAME_BYTES` (1 MiB).
    const DETAIL_PAD_BYTES: usize = 16 * 1024;

    let fx = create_gpt_fixture("chaosslow");
    let opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        ..Default::default()
    };
    let boot = spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], opts).unwrap();
    let obs = Observer::spawn(boot.peek.clone()).unwrap();
    boot.waiter.wait().unwrap();

    // Wait until startup recovery finishes and `ferraid-obs` has drained all
    // boot transitions before attaching our subscribers so event counts are exact.
    assert!(wait_until(Duration::from_secs(5), || {
        boot.handle
            .status()
            .map(|st| st.ops.is_empty() && st.last_job(OpKind::Recovery).is_some())
            .unwrap_or(false)
    }));
    let _ = obs.status_info().unwrap();

    let sock_dir = ShortSockDir::new("slow");
    let (server, handler_state) = spawn_chaos_server(sock_dir.sock(), &obs);

    // 1. Attach slow UDS subscriber (will read Snapshot, then STOP reading).
    let mut slow_uds =
        SubClient::connect(sock_dir.sock(), None, None, None, Duration::from_secs(10)).unwrap();
    let slow_snap = slow_uds.expect_initial_snapshot().unwrap();
    assert_eq!(slow_snap.status.array_name, "chaosslow");

    // 2. Attach fast sibling UDS subscriber (will actively drain every wave).
    let mut fast_uds =
        SubClient::connect(sock_dir.sock(), None, None, None, Duration::from_secs(5)).unwrap();
    let fast_snap = fast_uds.expect_initial_snapshot().unwrap();
    assert_eq!(fast_snap.status.array_name, "chaosslow");

    // 3. Also attach an unconsumed direct Observer SubscriberQueue (not even
    //    popping its initial Snapshot until after the burst) to verify exact
    //    Snapshot-preservation and exact skipped_events accounting.
    let direct_unconsumed = SubscriberQueue::new();
    const DIRECT_SUB_ID: u64 = 10_000;
    obs.register_subscriber(SubscriberRegistration {
        id: DIRECT_SUB_ID,
        since_event_seq: None,
        metrics_interval_ms: None,
        status_interval_ms: None,
        queue: Arc::clone(&direct_unconsumed),
    });
    // Barrier: `status_info()` runs strictly after `RegisterSubscriber` on `ferraid-obs`.
    let _ = obs.status_info().unwrap();

    let pad = "p".repeat(DETAIL_PAD_BYTES);
    let mut fast_received = 0usize;
    let mut fast_last_seq: Option<u64> = None;

    for wave in 0..WAVES {
        for j in 0..EVENTS_PER_WAVE {
            let idx = wave * EVENTS_PER_WAVE + j;
            boot.peek.record_transition(
                Severity::Warn,
                EventKind::ConfigMirrorDegraded {
                    detail: format!("burst-{idx:04}-{pad}"),
                },
                false,
            );
        }

        // Fast sibling actively drains every event in this wave with ZERO drops.
        for j in 0..EVENTS_PER_WAVE {
            let expected_idx = wave * EVENTS_PER_WAVE + j;
            let expected_prefix = format!("burst-{expected_idx:04}-");
            let frame = fast_uds
                .read_frame()
                .expect("fast sibling UDS read")
                .expect("fast sibling must not hit EOF");
            match frame {
                StreamFrame::Event(ev) => {
                    if let Some(prev) = fast_last_seq {
                        assert_eq!(
                            ev.seq,
                            prev + 1,
                            "fast sibling must see strictly contiguous event seqs"
                        );
                    }
                    fast_last_seq = Some(ev.seq);
                    match &ev.kind {
                        EventKind::ConfigMirrorDegraded { detail } => {
                            assert!(
                                detail.starts_with(&expected_prefix),
                                "fast sibling event mismatch at idx {expected_idx}"
                            );
                        }
                        other => panic!("unexpected event kind on fast sibling: {other:?}"),
                    }
                    fast_received += 1;
                }
                StreamFrame::Lagged { skipped_events } => {
                    panic!("fast sibling must never lag, got Lagged({skipped_events})");
                }
                other => panic!("unexpected frame on fast sibling: {other:?}"),
            }
        }

        // Periodically verify both `CoordHandle::heartbeat` AND IPC `Ping` stay
        // fast and unblocked while `slow_uds` is completely stalled.
        if wave % 4 == 3 {
            let hb_t0 = Instant::now();
            boot.handle
                .heartbeat(Duration::from_secs(1))
                .expect("CoordHandle::heartbeat must stay responsive under slow subscriber");
            assert!(
                hb_t0.elapsed() < Duration::from_millis(500),
                "CoordHandle::heartbeat stalled: {:?}",
                hb_t0.elapsed()
            );

            let ping_t0 = Instant::now();
            assert!(matches!(
                ipc::request(sock_dir.sock(), &RpcRequest::Ping).unwrap(),
                RpcResponse::Pong
            ));
            assert!(
                ping_t0.elapsed() < Duration::from_millis(500),
                "IPC Ping stalled on slow subscriber: {:?}",
                ping_t0.elapsed()
            );
        }
    }

    // Emit final sentinel event and verify fast sibling receives it cleanly.
    boot.peek.record_transition(
        Severity::Info,
        EventKind::ScrubRepaired {
            granule: SENTINEL_GRANULE,
        },
        false,
    );
    match fast_uds.read_frame().unwrap().unwrap() {
        StreamFrame::Event(ev) => {
            assert_eq!(ev.seq, fast_last_seq.unwrap() + 1);
            assert_eq!(
                ev.kind,
                EventKind::ScrubRepaired {
                    granule: SENTINEL_GRANULE
                }
            );
            fast_received += 1;
        }
        other => panic!("expected sentinel Event on fast sibling, got {other:?}"),
    }
    assert_eq!(fast_received, TOTAL_EVENTS);

    // Final heartbeat probe at peak slow-subscriber backlog before resuming slow reader.
    boot.handle
        .heartbeat(Duration::from_secs(1))
        .expect("heartbeat at peak backlog");

    // Now resume reading from `slow_uds` until it catches up to the sentinel event.
    let mut slow_received_events = 0u64;
    let mut slow_skipped_events = 0u64;
    let mut slow_lagged_frames = 0u64;
    let mut slow_last_seq: Option<u64> = None;
    let mut saw_sentinel = false;

    while !saw_sentinel {
        let frame = slow_uds
            .read_frame()
            .expect("slow subscriber UDS read")
            .expect("slow subscriber must not hit EOF before sentinel");
        match frame {
            StreamFrame::Lagged { skipped_events } => {
                assert!(skipped_events > 0, "Lagged must report skipped_events > 0");
                slow_lagged_frames += 1;
                slow_skipped_events += skipped_events;
            }
            StreamFrame::Event(ev) => {
                if let Some(prev) = slow_last_seq {
                    assert!(
                        ev.seq > prev,
                        "slow subscriber event seq must strictly increase ({} <= {prev})",
                        ev.seq
                    );
                }
                slow_last_seq = Some(ev.seq);
                slow_received_events += 1;
                if ev.kind
                    == (EventKind::ScrubRepaired {
                        granule: SENTINEL_GRANULE,
                    })
                {
                    saw_sentinel = true;
                }
            }
            other => panic!("unexpected frame on slow UDS subscriber: {other:?}"),
        }
    }

    assert!(
        slow_lagged_frames >= 1 && slow_skipped_events > 0,
        "slow UDS subscriber must observe StreamFrame::Lagged (frames={slow_lagged_frames}, skipped={slow_skipped_events})"
    );
    assert_eq!(
        slow_received_events + slow_skipped_events,
        TOTAL_EVENTS as u64,
        "every burst event must be either delivered or accounted in skipped_events"
    );

    // Verify direct unconsumed `SubscriberQueue` preserved its unsent initial
    // Snapshot, emitted exact `Lagged`, and retained the newest `CAP - 1` events.
    let _ = obs.status_info().unwrap();
    assert!(
        matches!(direct_unconsumed.try_pop(), Some(StreamFrame::Snapshot(_))),
        "unsent initial Snapshot must be preserved across ring overflow"
    );
    let expected_direct_skipped = (TOTAL_EVENTS - (SUBSCRIBER_QUEUE_CAP - 1)) as u64;
    match direct_unconsumed.try_pop() {
        Some(StreamFrame::Lagged { skipped_events }) => {
            assert_eq!(
                skipped_events, expected_direct_skipped,
                "unconsumed SubscriberQueue must report exact skipped_events"
            );
        }
        other => panic!("expected Lagged({expected_direct_skipped}) after Snapshot, got {other:?}"),
    }
    let mut direct_tail_events = 0usize;
    let mut direct_last_kind = None;
    while let Some(frame) = direct_unconsumed.try_pop() {
        match frame {
            StreamFrame::Event(ev) => {
                direct_tail_events += 1;
                direct_last_kind = Some(ev.kind);
            }
            other => panic!("unexpected trailing frame on direct queue: {other:?}"),
        }
    }
    assert_eq!(direct_tail_events, SUBSCRIBER_QUEUE_CAP - 1);
    assert_eq!(
        direct_last_kind,
        Some(EventKind::ScrubRepaired {
            granule: SENTINEL_GRANULE
        })
    );

    obs.unregister_subscriber(DIRECT_SUB_ID);
    drop(slow_uds);
    drop(fast_uds);
    obs.shutdown();
    server.shutdown().unwrap();
    assert_eq!(handler_state.active_sub_count(), 0);
    assert_eq!(
        handler_state.registered_count(),
        handler_state.unsubscribed_count()
    );
    stop_clean(boot);
}

// ============================================================================
// 2. Abrupt subscriber UDS disconnect mid-stream
// ============================================================================

#[test]
fn abrupt_subscriber_disconnect_mid_stream_cleans_up_without_wedging_server() {
    let peek = sample_peek("disconnect-pool", true);
    let obs = Observer::spawn(peek.clone()).unwrap();
    let sock_dir = ShortSockDir::new("disc");
    let (server, handler_state) = spawn_chaos_server(sock_dir.sock(), &obs);

    // Part A: Connect, consume initial Snapshot + first event, then drop UDS abruptly
    // while Observer keeps emitting events.
    let mut sub1 = SubClient::connect(
        sock_dir.sock(),
        None,
        Some(1_000),
        None,
        Duration::from_secs(5),
    )
    .unwrap();
    let snap1 = sub1.expect_initial_snapshot().unwrap();
    assert_eq!(snap1.status.array_name, "disconnect-pool");
    assert_eq!(handler_state.registered_count(), 1);
    let sub1_queue = handler_state.queue_for(1).expect("sub 1 queue registered");

    peek.record_transition(
        Severity::Info,
        EventKind::ScrubRepaired { granule: 1 },
        false,
    );
    match sub1.read_frame().unwrap().unwrap() {
        StreamFrame::Event(ev) => assert_eq!(ev.kind, EventKind::ScrubRepaired { granule: 1 }),
        other => panic!("expected first Event on sub1, got {other:?}"),
    }

    // Abrupt disconnect mid-stream (close fd immediately without draining).
    drop(sub1);

    // Keep emitting events; server loop must hit EPIPE cleanly and unregister sub1.
    for g in 2..=10u64 {
        peek.record_transition(
            Severity::Info,
            EventKind::ScrubRepaired { granule: g },
            false,
        );
        thread::sleep(Duration::from_millis(10));
    }

    assert!(
        wait_until(Duration::from_secs(2), || {
            handler_state.was_unsubscribed(1)
                && handler_state.active_sub_count() == 0
                && sub1_queue.is_closed()
        }),
        "abruptly dropped sub1 must be cleanly unregistered and its queue closed"
    );

    // Part B: Verify a pure 1 s Observer MetricsTick (with zero extra events)
    // also detects broken pipe on an abruptly dropped subscriber and unregisters it.
    let mut sub2 = SubClient::connect(
        sock_dir.sock(),
        None,
        Some(1_000),
        None,
        Duration::from_secs(5),
    )
    .unwrap();
    let _ = sub2.expect_initial_snapshot().unwrap();
    let sub2_queue = handler_state.queue_for(2).expect("sub 2 queue registered");
    peek.record_transition(
        Severity::Info,
        EventKind::ScrubRepaired { granule: 11 },
        false,
    );
    match sub2.read_frame().unwrap().unwrap() {
        StreamFrame::Event(ev) => assert_eq!(ev.kind, EventKind::ScrubRepaired { granule: 11 }),
        other => panic!("expected Event 11 on sub2, got {other:?}"),
    }
    drop(sub2);

    assert!(
        wait_until(Duration::from_secs(4), || {
            handler_state.was_unsubscribed(2)
                && handler_state.active_sub_count() == 0
                && sub2_queue.is_closed()
        }),
        "1 s MetricsTick must detect broken pipe on dropped sub2 and unregister it"
    );

    // Part C: Subsequent Ping, Status, and fresh Subscribe clients continue working cleanly.
    assert!(matches!(
        ipc::request(sock_dir.sock(), &RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));
    match ipc::request(sock_dir.sock(), &RpcRequest::Status).unwrap() {
        RpcResponse::Status(info) => {
            assert_eq!(info.status.array_name, "disconnect-pool");
            assert!(
                info.recent_events
                    .iter()
                    .any(|e| { e.kind == (EventKind::ScrubRepaired { granule: 11 }) })
            );
        }
        other => panic!("expected Status after disconnects, got {other:?}"),
    }

    let mut sub3 = SubClient::connect(
        sock_dir.sock(),
        None,
        Some(1_000),
        None,
        Duration::from_secs(5),
    )
    .unwrap();
    let snap3 = sub3.expect_initial_snapshot().unwrap();
    assert_eq!(snap3.status.array_name, "disconnect-pool");
    peek.record_transition(
        Severity::Info,
        EventKind::ScrubRepaired { granule: 12 },
        false,
    );
    let mut saw_event_12 = false;
    for _ in 0..5 {
        match sub3.read_frame().unwrap().unwrap() {
            StreamFrame::Event(ev) if ev.kind == (EventKind::ScrubRepaired { granule: 12 }) => {
                saw_event_12 = true;
                break;
            }
            StreamFrame::MetricsTick(_) => continue,
            other => panic!("unexpected frame on sub3: {other:?}"),
        }
    }
    assert!(
        saw_event_12,
        "sub3 must receive live events after prior abrupt disconnects"
    );

    drop(sub3);
    server.shutdown().unwrap();
    obs.shutdown();
    assert_eq!(handler_state.active_sub_count(), 0);
    assert_eq!(handler_state.registered_count(), 3);
    assert_eq!(handler_state.unsubscribed_count(), 3);
}

// ============================================================================
// 3. Hostile NDJSON frames on `ipc` UDS while healthy sibling streams
// ============================================================================

#[derive(Debug)]
enum HostileOutcome {
    ErrorReply(RpcErrorCode, String),
    CleanClose,
}

fn send_hostile_raw(sock: &Path, payload: &[u8], half_close_write: bool) -> Result<HostileOutcome> {
    let mut stream = UnixStream::connect(sock)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;

    // Write in chunks so an early server reject + close (e.g. > MAX_FRAME_BYTES)
    // does not abort before we read the server's bounded error reply.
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
                other => bail!("hostile input unexpectedly produced non-error response: {other:?}"),
            }
        }
        Err(e) if e.kind() == ErrorKind::ConnectionReset => Ok(HostileOutcome::CleanClose),
        Err(e) => Err(e.into()),
    }
}

#[test]
fn hostile_ndjson_frames_return_bounded_errors_and_preserve_healthy_streams() {
    const LIVE_EVENTS: u64 = 40;
    const SENTINEL_GRANULE: u64 = 777_777;

    let peek = sample_peek("hostile-pool", false);
    let obs = Observer::spawn(peek.clone()).unwrap();
    let sock_dir = ShortSockDir::new("hostile");
    let (server, handler_state) = spawn_chaos_server(sock_dir.sock(), &obs);

    // Attach a live healthy Subscribe sibling before starting any hostile traffic.
    let mut healthy =
        SubClient::connect(sock_dir.sock(), None, None, None, Duration::from_secs(10)).unwrap();
    let snap = healthy.expect_initial_snapshot().unwrap();
    assert_eq!(snap.status.array_name, "hostile-pool");

    let healthy_thread = thread::spawn(move || -> Vec<u64> {
        let mut seen_granules = Vec::new();
        let mut last_seq: Option<u64> = None;
        loop {
            let frame = healthy
                .read_frame()
                .expect("healthy sibling must never hit IO/parse error during hostile storm")
                .expect("healthy sibling must not hit EOF before sentinel");
            match frame {
                StreamFrame::Event(ev) => {
                    if let Some(prev) = last_seq {
                        assert_eq!(
                            ev.seq,
                            prev + 1,
                            "healthy sibling must never drop events during hostile storm"
                        );
                    }
                    last_seq = Some(ev.seq);
                    match ev.kind {
                        EventKind::ScrubRepaired { granule } if granule == SENTINEL_GRANULE => {
                            break;
                        }
                        EventKind::ScrubRepaired { granule } => seen_granules.push(granule),
                        other => panic!("unexpected event on healthy sibling: {other:?}"),
                    }
                }
                StreamFrame::Lagged { skipped_events } => {
                    panic!("healthy sibling must never lag: skipped={skipped_events}");
                }
                other => panic!("unexpected frame on healthy sibling: {other:?}"),
            }
        }
        seen_granules
    });

    // 1. Deterministic targeted hostile frame verification.
    // (a) > 1 MiB (MAX_FRAME_BYTES) terminated line -> InvalidRequest.
    let mut oversized_newline = vec![b'x'; MAX_FRAME_BYTES + 4096];
    oversized_newline.push(b'\n');
    match send_hostile_raw(sock_dir.sock(), &oversized_newline, false).unwrap() {
        HostileOutcome::ErrorReply(code, msg) => {
            assert_eq!(code, RpcErrorCode::InvalidRequest);
            assert!(
                msg.contains("exceeds"),
                "expected frame-cap error message, got: {msg}"
            );
        }
        other => panic!("expected InvalidRequest for >1MiB terminated line, got {other:?}"),
    }

    // (b) > 1 MiB unterminated line (no `\n`) -> rejected immediately on cap breach.
    let oversized_no_nl = vec![b'y'; MAX_FRAME_BYTES + 4096];
    match send_hostile_raw(sock_dir.sock(), &oversized_no_nl, false).unwrap() {
        HostileOutcome::ErrorReply(code, _) => assert_eq!(code, RpcErrorCode::InvalidRequest),
        HostileOutcome::CleanClose => {}
    }

    // (c) Truncated / unterminated JSON (half-closed write without `\n`) -> InvalidRequest.
    match send_hostile_raw(
        sock_dir.sock(),
        b"{\"protocol_version\":2,\"op\":\"stat",
        true,
    )
    .unwrap()
    {
        HostileOutcome::ErrorReply(code, _) => assert_eq!(code, RpcErrorCode::InvalidRequest),
        other => panic!("expected InvalidRequest for truncated JSON, got {other:?}"),
    }

    // (d) Invalid JSON syntax, empty line, and malformed payload -> InvalidRequest.
    for bad_line in [
        b"{not valid json}\n".as_slice(),
        b"[[[{{{}}}\n".as_slice(),
        b"\n".as_slice(),
        b"   \r\n".as_slice(),
        b"{\"protocol_version\":2,\"op\":\"subscribe\",\"since_event_seq\":\"not_a_u64\"}\n"
            .as_slice(),
    ] {
        match send_hostile_raw(sock_dir.sock(), bad_line, false).unwrap() {
            HostileOutcome::ErrorReply(code, _) => assert_eq!(code, RpcErrorCode::InvalidRequest),
            other => panic!(
                "expected InvalidRequest for hostile line {:?}, got {other:?}",
                String::from_utf8_lossy(bad_line)
            ),
        }
    }

    // (e) Unsupported protocol version -> UnsupportedVersion.
    match send_hostile_raw(
        sock_dir.sock(),
        b"{\"protocol_version\":999,\"op\":\"future_op\"}\n",
        false,
    )
    .unwrap()
    {
        HostileOutcome::ErrorReply(code, _) => assert_eq!(code, RpcErrorCode::UnsupportedVersion),
        other => panic!("expected UnsupportedVersion, got {other:?}"),
    }

    // (f) Invalid UTF-8 bytes -> clean socket close without server panic.
    match send_hostile_raw(sock_dir.sock(), b"\xff\xfe\x80\x81\n", false).unwrap() {
        HostileOutcome::CleanClose
        | HostileOutcome::ErrorReply(RpcErrorCode::InvalidRequest, _) => {}
        other => panic!("unexpected outcome for invalid UTF-8: {other:?}"),
    }

    // (g) Empty immediate EOF -> clean socket close.
    match send_hostile_raw(sock_dir.sock(), b"", true).unwrap() {
        HostileOutcome::CleanClose => {}
        other => panic!("expected CleanClose for empty EOF, got {other:?}"),
    }

    // 2. Concurrent hostile storm across multiple waves while live events stream
    //    continuously to `healthy`.
    let oversized_shared = Arc::new(oversized_newline);
    for wave in 0..2usize {
        let concurrency = if wave == 0 { 48usize } else { 68usize };
        let barrier = Arc::new(Barrier::new(concurrency + 1));
        let mut workers = Vec::with_capacity(concurrency);

        for tid in 0..concurrency {
            let sock_path = sock_dir.sock().to_path_buf();
            let bar = Arc::clone(&barrier);
            let big = Arc::clone(&oversized_shared);
            workers.push(thread::spawn(move || {
                bar.wait();
                let outcome = match (wave * 7 + tid) % 7 {
                    0 => send_hostile_raw(&sock_path, &big, false),
                    1 => send_hostile_raw(&sock_path, b"{\"protocol_version\":2,\"op\":\"pi", true),
                    2 => send_hostile_raw(&sock_path, b"{broken json syntax\n", false),
                    3 => send_hostile_raw(&sock_path, b"\n", false),
                    4 => send_hostile_raw(&sock_path, b"", true),
                    5 => send_hostile_raw(&sock_path, b"\xff\xfe\xfd\n", false),
                    _ => send_hostile_raw(
                        &sock_path,
                        b"{\"protocol_version\":2,\"op\":\"unknown_hostile_op\"}\n",
                        false,
                    ),
                };
                match outcome {
                    Ok(HostileOutcome::ErrorReply(code, _)) => {
                        assert!(
                            matches!(
                                code,
                                RpcErrorCode::InvalidRequest
                                    | RpcErrorCode::UnsupportedVersion
                                    | RpcErrorCode::Conflict
                            ),
                            "unexpected error code during hostile burst: {code:?}"
                        );
                    }
                    Ok(HostileOutcome::CleanClose) => {}
                    Err(e) => panic!("hostile burst client {tid} failed unexpectedly: {e:#}"),
                }
            }));
        }

        // Release all hostile connections simultaneously and emit live events right
        // through the middle of the burst.
        barrier.wait();
        let start = (wave as u64) * (LIVE_EVENTS / 2) + 1;
        let end = start + (LIVE_EVENTS / 2) - 1;
        for g in start..=end {
            peek.record_transition(
                Severity::Info,
                EventKind::ScrubRepaired { granule: g },
                false,
            );
            thread::sleep(Duration::from_millis(2));
        }

        for w in workers {
            w.join().expect("hostile burst worker panicked");
        }
    }

    // 3. Emit sentinel and verify healthy sibling saw every event cleanly with zero drops.
    peek.record_transition(
        Severity::Info,
        EventKind::ScrubRepaired {
            granule: SENTINEL_GRANULE,
        },
        false,
    );
    let received = healthy_thread.join().expect("healthy sibling panicked");
    let expected: Vec<u64> = (1..=LIVE_EVENTS).collect();
    assert_eq!(
        received, expected,
        "healthy sibling must receive all live events in exact order despite hostile traffic"
    );

    // 4. Server must remain fully responsive (no leaked `active_conns` slots).
    assert!(matches!(
        ipc::request(sock_dir.sock(), &RpcRequest::Ping).unwrap(),
        RpcResponse::Pong
    ));
    assert!(matches!(
        ipc::request(sock_dir.sock(), &RpcRequest::Status).unwrap(),
        RpcResponse::Status(_)
    ));

    obs.shutdown();
    server.shutdown().unwrap();
    assert_eq!(handler_state.active_sub_count(), 0);
    assert_eq!(
        handler_state.registered_count(),
        handler_state.unsubscribed_count()
    );
}

// ============================================================================
// 4. Bursty concurrent Subscribe/unsubscribe churn under live Observer ticks
// ============================================================================

#[test]
fn bursty_concurrent_subscribe_unsubscribe_churn_shuts_down_cleanly() {
    const CHURN_THREADS: usize = 8;
    const ITERS_PER_THREAD: usize = 12; // 96 rapid connect/subscribe/drop cycles
    const TOTAL_CHURN_SUBS: usize = CHURN_THREADS * ITERS_PER_THREAD;

    let peek = sample_peek("churn-pool", true);
    let obs = Observer::spawn(peek.clone()).unwrap();
    let sock_dir = ShortSockDir::new("churn");
    let (server, handler_state) = spawn_chaos_server(sock_dir.sock(), &obs);

    // 1. Long-lived canary subscriber stays attached throughout the churn and
    //    verifies live Events + >= 1 real 1 s MetricsTick arrive cleanly.
    let mut canary = SubClient::connect(
        sock_dir.sock(),
        None,
        Some(1_000),
        None,
        Duration::from_secs(5),
    )
    .unwrap();
    let canary_snap = canary.expect_initial_snapshot().unwrap();
    assert_eq!(canary_snap.status.array_name, "churn-pool");
    canary.set_read_timeout(Duration::from_millis(100)).unwrap();

    let canary_stop = Arc::new(AtomicBool::new(false));
    let canary_stop_bg = Arc::clone(&canary_stop);
    let canary_ticks_live = Arc::new(AtomicUsize::new(0));
    let canary_ticks_bg = Arc::clone(&canary_ticks_live);
    let canary_thread = thread::spawn(move || -> (usize, usize) {
        let mut events = 0usize;
        let mut ticks = 0usize;
        while !canary_stop_bg.load(Ordering::Acquire) {
            match canary.read_frame() {
                Ok(Some(StreamFrame::Event(_))) => events += 1,
                Ok(Some(StreamFrame::MetricsTick(t))) => {
                    assert_eq!(t.disks.len(), 2);
                    ticks += 1;
                    canary_ticks_bg.fetch_add(1, Ordering::Release);
                }
                Ok(Some(StreamFrame::Snapshot(_))) => {}
                Ok(Some(StreamFrame::Lagged { .. })) => {
                    // Canary drains actively; should not lag.
                    panic!("canary subscriber lagged unexpectedly during churn");
                }
                Ok(Some(other)) => panic!("unexpected frame on canary: {other:?}"),
                Ok(None) => break,
                Err(e) => {
                    let is_timeout = e.downcast_ref::<io::Error>().is_some_and(|ioe| {
                        matches!(ioe.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut)
                    });
                    if !is_timeout {
                        panic!("canary UDS read failed during churn: {e:#}");
                    }
                }
            }
        }
        (events, ticks)
    });

    // 2. Background event emitter runs continuously across >= 1 full 1 s Observer tick.
    let emit_stop = Arc::new(AtomicBool::new(false));
    let emit_stop_bg = Arc::clone(&emit_stop);
    let emit_peek = peek.clone();
    let emitter = thread::spawn(move || -> u64 {
        let mut n = 0u64;
        while !emit_stop_bg.load(Ordering::Acquire) {
            n += 1;
            emit_peek.record_transition(
                Severity::Info,
                EventKind::ScrubRepaired { granule: n },
                false,
            );
            thread::sleep(Duration::from_millis(15));
        }
        n
    });

    // 3. Bursty concurrent Subscribe/Snapshot/drop churn across 8 threads.
    let barrier = Arc::new(Barrier::new(CHURN_THREADS));
    let mut churn_workers = Vec::with_capacity(CHURN_THREADS);
    for tid in 0..CHURN_THREADS {
        let sock_path = sock_dir.sock().to_path_buf();
        let bar = Arc::clone(&barrier);
        churn_workers.push(thread::spawn(move || {
            bar.wait();
            for iter in 0..ITERS_PER_THREAD {
                // Alternate live-only and replay (`since_event_seq: Some(0)`)
                // subscriptions to exercise both registration code paths.
                let since = ((tid + iter) % 2 == 0).then_some(0);
                let mut client = SubClient::connect(
                    &sock_path,
                    since,
                    Some(1_000),
                    None,
                    Duration::from_secs(5),
                )
                .expect("churn client Subscribe connect");
                let snap = client
                    .expect_initial_snapshot()
                    .expect("churn client must receive initial Snapshot");
                assert_eq!(snap.status.array_name, "churn-pool");

                // On every 3rd cycle, consume one post-Snapshot frame before dropping;
                // otherwise drop immediately after Snapshot.
                if (tid + iter) % 3 == 0 {
                    let frame = client
                        .read_frame()
                        .expect("churn client second frame read")
                        .expect("churn client must not hit EOF while live");
                    assert!(matches!(
                        frame,
                        StreamFrame::Event(_)
                            | StreamFrame::MetricsTick(_)
                            | StreamFrame::Lagged { .. }
                            | StreamFrame::Snapshot(_)
                    ));
                }
                drop(client);
            }
        }));
    }

    for w in churn_workers {
        w.join().expect("churn worker panicked");
    }

    // Wait until canary has observed at least one live 1 s Observer MetricsTick
    // (remember `Observer` aligns ticks to its 1 s cadence, so the first tick
    // satisfying `now_ms - last_metrics_ms >= 1000` can occur up to ~2 s in).
    assert!(
        wait_until(Duration::from_secs(4), || {
            canary_ticks_live.load(Ordering::Acquire) >= 1
        }),
        "canary must observe >= 1 live 1 s Observer MetricsTick"
    );

    emit_stop.store(true, Ordering::Release);
    let emitted_during_churn = emitter.join().expect("emitter panicked");
    assert!(emitted_during_churn >= 20);

    // Emit a short flush burst so every dropped churn socket immediately hits EPIPE
    // and runs `UnsubGuard` -> `on_unsubscribe`.
    for i in 1..=5u64 {
        peek.record_transition(
            Severity::Info,
            EventKind::ScrubRepaired {
                granule: 500_000 + i,
            },
            false,
        );
        thread::sleep(Duration::from_millis(15));
    }

    // Only the 1 canary subscriber should remain registered!
    assert!(
        wait_until(Duration::from_secs(3), || {
            handler_state.active_sub_count() == 1
                && handler_state.unsubscribed_count() == TOTAL_CHURN_SUBS
        }),
        "all {TOTAL_CHURN_SUBS} churn subscribers must unregister cleanly (active={}, reg={}, unsub={})",
        handler_state.active_sub_count(),
        handler_state.registered_count(),
        handler_state.unsubscribed_count()
    );

    // Stop canary and verify all 97 subscribers unregister completely.
    canary_stop.store(true, Ordering::Release);
    let (canary_events, canary_ticks) = canary_thread.join().expect("canary panicked");
    assert!(
        canary_events >= 20,
        "canary must receive live events during churn (got {canary_events})"
    );
    assert!(
        canary_ticks >= 1,
        "canary must receive >= 1 live 1 s MetricsTick during churn (got {canary_ticks})"
    );

    for i in 1..=3u64 {
        peek.record_transition(
            Severity::Info,
            EventKind::ScrubRepaired {
                granule: 600_000 + i,
            },
            false,
        );
        thread::sleep(Duration::from_millis(15));
    }

    assert!(
        wait_until(Duration::from_secs(2), || {
            handler_state.active_sub_count() == 0
                && handler_state.registered_count() == handler_state.unsubscribed_count()
        }),
        "canary must unregister cleanly (active={}, reg={}, unsub={})",
        handler_state.active_sub_count(),
        handler_state.registered_count(),
        handler_state.unsubscribed_count()
    );

    // Synchronization barrier on `ferraid-obs`: after all `UnregisterSubscriber`
    // commands drain, `EventBus::subscriber_count()` must be 0 so idle 1 s ticks
    // perform ZERO `/proc/self/mountinfo` polls (proving zero leaked registrations
    // inside `Observer` itself).
    let _ = obs.status_info().unwrap();
    let polls_after_drain = obs.mountinfo_poll_count();
    thread::sleep(Duration::from_millis(1200));
    assert_eq!(
        obs.mountinfo_poll_count(),
        polls_after_drain,
        "Observer must have 0 leaked subscribers after churn (mountinfo poll count increased while idle)"
    );

    // 4. Attach 2 fresh subscribers and leave them open right across
    //    `obs.shutdown()` + `server.shutdown()` to prove clean shutdown with
    //    active streams never hangs or leaks registrations.
    let mut live_a = SubClient::connect(
        sock_dir.sock(),
        None,
        Some(1_000),
        None,
        Duration::from_secs(5),
    )
    .unwrap();
    let mut live_b = SubClient::connect(
        sock_dir.sock(),
        None,
        Some(1_000),
        None,
        Duration::from_secs(5),
    )
    .unwrap();
    let _ = live_a.expect_initial_snapshot().unwrap();
    let _ = live_b.expect_initial_snapshot().unwrap();
    assert_eq!(handler_state.active_sub_count(), 2);

    let sub_a_id = (TOTAL_CHURN_SUBS + 2) as u64;
    let sub_b_id = (TOTAL_CHURN_SUBS + 3) as u64;
    let q_a = handler_state.queue_for(sub_a_id).expect("live_a queue");
    let q_b = handler_state.queue_for(sub_b_id).expect("live_b queue");

    let shutdown_t0 = Instant::now();
    obs.shutdown();
    server.shutdown().unwrap();
    assert!(
        shutdown_t0.elapsed() < Duration::from_secs(2),
        "observer.shutdown() + server.shutdown() took too long: {:?}",
        shutdown_t0.elapsed()
    );

    assert_eq!(handler_state.active_sub_count(), 0);
    assert_eq!(
        handler_state.registered_count(),
        TOTAL_CHURN_SUBS + 3,
        "expected canary + churn + 2 final subscribers"
    );
    assert_eq!(
        handler_state.unsubscribed_count(),
        handler_state.registered_count(),
        "zero leaked subscriber registrations after shutdown"
    );
    assert!(q_a.is_closed() && q_b.is_closed());
    assert!(
        !sock_dir.sock().exists(),
        "control socket must be unlinked on server.shutdown()"
    );
    drop(live_a);
    drop(live_b);
}
