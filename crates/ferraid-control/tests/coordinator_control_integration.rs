//! Cross-layer integration tests exercising `ferraid-datapath`'s coordinator
//! (`ferraid-coord`) together with `ferraid-control`'s `Observer`
//! (`ferraid-obs`) and pool creation (`format_pool_with_options`).

use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ferraid_control::admin::pool_create::{CreateOptions, format_pool_with_options};
use ferraid_control::control::observer::{Observer, SubscriberQueue, SubscriberRegistration};
use ferraid_core::array::OpKind;
use ferraid_core::blockdev::AlignedBuf;
use ferraid_datapath::coordinator::{
    CoordHandle, CoordMsg, CoordinatorBoot, IoReply, QueueBridge, StartOptions, VdevOp,
    spawn_with_options,
};
use ferraid_proto::rpc::StreamFrame;
use ferraid_proto::status::{EventKind, ScrubSummary, VerifySummary};
use ferraid_proto::telemetry::IoClass;
use tempfile::TempDir;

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
            buf: AlignedBuf::new(len as usize),
        },
    );
    let bytes = (reply.result >= 0)
        .then(|| reply.data.map(|b| b.as_slice().to_vec()))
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

fn wait_verify_done(handle: &CoordHandle) -> VerifySummary {
    for _ in 0..1500 {
        let st = handle.status().unwrap();
        if st.op(OpKind::Verify).is_none()
            && let Some(last) = st.last_verify
        {
            return last;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("verify did not finish in time");
}

fn wait_scrub_done(handle: &CoordHandle) -> ScrubSummary {
    for _ in 0..1500 {
        let st = handle.status().unwrap();
        if st.op(OpKind::Scrub).is_none()
            && let Some(last) = st.last_scrub
        {
            return last;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("scrub did not finish in time");
}

#[test]
fn verify_scrub_telemetry_events_and_heartbeat() {
    let fx = create_gpt_fixture("vpool");
    let opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        ..Default::default()
    };
    let boot = spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], opts).unwrap();
    let obs = Observer::spawn(boot.peek.clone()).unwrap();
    boot.waiter.wait().unwrap();

    // Heartbeat responds promptly.
    boot.handle.heartbeat(Duration::from_secs(2)).unwrap();

    // Write + read populates MeteredUringDev AtomicDiskTelemetry visible lock-free via ferraid-obs.
    assert_eq!(write_vdev(&boot.handle, 0, 0, 0x42, 8192), 8192);
    assert_eq!(flush_vdev(&boot.handle, 0), 0);
    let (r, b) = read_vdev(&boot.handle, 0, 0, 8192);
    assert_eq!(r, 8192);
    assert_eq!(b.unwrap(), vec![0x42; 8192]);

    let info = obs.status_info().unwrap();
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

    // Run read-only verify sweep and check VerifySummary + events via ferraid-obs.
    let op = boot.handle.scrub_or_verify(true).unwrap();
    assert_eq!(op, OpKind::Verify);
    let vs = wait_verify_done(&boot.handle);
    assert_eq!(vs.error, None);
    assert!(!vs.report.aborted);
    assert_eq!(vs.report.mismatched_granules, 0);
    assert!(vs.report.clean_granules > 0);

    // Run full scrub sweep too.
    let sop = boot.handle.scrub_or_verify(false).unwrap();
    assert_eq!(sop, OpKind::Scrub);
    let ss = wait_scrub_done(&boot.handle);
    assert_eq!(ss.error, None);
    assert!(!ss.report.aborted);

    let (evs, latest_seq) = obs.events(None, None).unwrap();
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
    obs.shutdown();
    stop_clean(boot);
}

#[test]
fn subscriber_registration_via_observer_delivers_snapshot_and_metrics_ticks() {
    let fx = create_gpt_fixture("subpool");
    let opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        ..Default::default()
    };
    let boot = spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], opts).unwrap();
    let obs = Observer::spawn(boot.peek.clone()).unwrap();
    boot.waiter.wait().unwrap();

    let queue = SubscriberQueue::new();
    // Requesting 250ms is clamped to the >= 1 s observer floor.
    obs.register_subscriber(SubscriberRegistration {
        id: 1,
        since_event_seq: Some(0),
        metrics_interval_ms: Some(250),
        status_interval_ms: None,
        queue: queue.clone(),
    });

    // Initial Snapshot arrives immediately, followed by replayed events and
    // a 1 s-floor MetricsTick.
    let mut saw_snapshot = false;
    let mut saw_tick = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline && (!saw_snapshot || !saw_tick) {
        if let Some(frame) = queue.try_pop() {
            match frame {
                StreamFrame::Snapshot(_) => saw_snapshot = true,
                StreamFrame::MetricsTick(t) => {
                    assert_eq!(t.disks.len(), 3);
                    saw_tick = true;
                }
                _ => {}
            }
        } else {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    assert!(saw_snapshot, "subscriber must receive initial Snapshot");
    assert!(
        saw_tick,
        "subscriber must receive MetricsTick at >= 1 s floor"
    );

    obs.unregister_subscriber(1);
    obs.shutdown();
    stop_clean(boot);
}

#[test]
fn subscriber_receives_immediate_snapshot_when_background_job_finishes() {
    let fx = create_gpt_fixture("jfsnap");
    let opts = StartOptions {
        host_config_dir: Some(fx.pools_dir.clone()),
        ..Default::default()
    };
    let boot = spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], opts).unwrap();
    let obs = Observer::spawn(boot.peek.clone()).unwrap();
    boot.waiter.wait().unwrap();

    // Register a subscriber with NO periodic metrics/status intervals so any
    // Snapshot after the initial one must come from an explicit transition push!
    let queue = SubscriberQueue::new();
    obs.register_subscriber(SubscriberRegistration {
        id: 77,
        since_event_seq: None,
        metrics_interval_ms: None,
        status_interval_ms: None,
        queue: queue.clone(),
    });

    let next_with_timeout = |q: &Arc<SubscriberQueue>| -> Option<StreamFrame> {
        smol::block_on(smol::future::race(async { q.next_frame().await }, async {
            smol::Timer::after(Duration::from_secs(3)).await;
            None
        }))
    };

    // Drain initial Snapshot.
    assert!(matches!(
        next_with_timeout(&queue),
        Some(StreamFrame::Snapshot(_))
    ));

    // 1. Run Verify -> ferraid-obs must broadcast an immediate Snapshot with ops == [] and last_verify == Some.
    boot.handle.scrub_or_verify_rpc(true).unwrap().unwrap();
    let _ = wait_verify_done(&boot.handle);
    let mut saw_verify_snap = false;
    for _ in 0..10 {
        let Some(frame) = next_with_timeout(&queue) else {
            break;
        };
        if let StreamFrame::Snapshot(info) = frame
            && info.status.ops.is_empty()
            && info.status.last_verify.is_some()
        {
            saw_verify_snap = true;
            break;
        }
    }
    assert!(
        saw_verify_snap,
        "subscriber must receive an immediate Snapshot after verify finishes"
    );

    // 2. Run Scrub -> ferraid-obs must broadcast an immediate Snapshot with ops == [] and last_scrub == Some.
    boot.handle.scrub_or_verify_rpc(false).unwrap().unwrap();
    let _ = wait_scrub_done(&boot.handle);
    let mut saw_scrub_snap = false;
    for _ in 0..10 {
        let Some(frame) = next_with_timeout(&queue) else {
            break;
        };
        if let StreamFrame::Snapshot(info) = frame
            && info.status.ops.is_empty()
            && info.status.last_scrub.is_some()
        {
            saw_scrub_snap = true;
            break;
        }
    }
    assert!(
        saw_scrub_snap,
        "subscriber must receive an immediate Snapshot after scrub finishes"
    );

    obs.unregister_subscriber(77);
    obs.shutdown();
    stop_clean(boot);
}
