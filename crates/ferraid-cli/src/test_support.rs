use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use tempfile::TempDir;

use ferraid_control::control::ipc::EventsReply;
use ferraid_core::array::{ArrayStats, DiskHealth};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{ConfigPlacement, Guid, MemberRole, MemberState};
use ferraid_datapath::disk::gpt::{generate_gpt_uuid, plan_member_gpt, write_gpt_layout};
use ferraid_datapath::disk::pool_lock::{
    RuntimeMeta, admin_sock_path, meta_json_path, mon_sock_path, write_runtime_meta,
};
use ferraid_proto::rpc::{
    PROTOCOL_VERSION, RpcErrorCode, RpcRequest, RpcResponse, StatusInfo, VdevMount, VdevStatus,
    WireRequest, WireResponse,
};
use ferraid_proto::status::{ArrayState, ArrayStatus, CompletedJob, MemberStatus, MetadataStatus};
use ferraid_proto::telemetry::{DevIoClassHist, DiskOsSnapshot, IoClass, LatencyHist};

pub(crate) fn tempdir() -> TempDir {
    tempfile::tempdir().unwrap()
}

/// Short directory under `/tmp` so `<run_dir>/pools/<32-hex-guid>/admin.sock`
/// stays strictly under Linux's 108-byte `SUN_LEN` limit.
pub(crate) fn short_tempdir() -> TempDir {
    tempfile::Builder::new()
        .prefix("fr-")
        .tempdir_in("/tmp")
        .unwrap()
}

pub(crate) fn make_disk(path: &Path, len: u64) {
    let f = File::create(path).unwrap();
    f.set_len(len).unwrap();
}

pub(crate) fn make_gpt_disk(path: &Path, len: u64, label: &str) {
    make_disk(path, len);
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    let parts = plan_member_gpt(len, 512, MemberRole::Data, label, label, false, 0)
        .unwrap()
        .partitions();
    write_gpt_layout(&f, len, 512, generate_gpt_uuid().unwrap(), &parts).unwrap();
}

pub(crate) fn write_test_runtime_meta(
    run_dir: &Path,
    guid: Guid,
    pool_name: &str,
) -> (PathBuf, PathBuf) {
    let admin_sock = admin_sock_path(run_dir, guid);
    let mon_sock = mon_sock_path(run_dir, guid);
    assert!(
        admin_sock.as_os_str().len() < 100,
        "socket path too long for SUN_LEN: {}",
        admin_sock.display()
    );
    write_runtime_meta(
        &meta_json_path(run_dir, guid),
        &RuntimeMeta {
            pool_guid: guid.to_hex(),
            pool_name: pool_name.into(),
            pid: std::process::id(),
            boot_id: 1,
            protocol_version: PROTOCOL_VERSION,
            started_at_unix: 1_700_000_000,
        },
    )
    .unwrap();
    (admin_sock, mon_sock)
}

pub(crate) fn sample_member_status(
    _label: &str,
    guid_byte: u8,
    role: MemberRole,
    idx: u32,
    dev_path: &str,
    size_bytes: u64,
) -> MemberStatus {
    let dref = match role {
        MemberRole::Data => DiskRef::Data(idx),
        MemberRole::Parity => DiskRef::Parity(idx),
    };
    MemberStatus {
        guid: Guid([guid_byte; 16]),
        role,
        state: MemberState::Ok,
        dref,
        dev_path: dev_path.into(),
        health: DiskHealth::Healthy,
        size_bytes,
        metrics: DiskMetrics::default(),
        slot: idx as u8,
        failure_reason: None,
    }
}

pub(crate) fn sample_vdev_status(idx: usize, size_bytes: u64) -> VdevStatus {
    VdevStatus {
        label: format!("data-{idx}"),
        dev_id: idx as i32,
        bdev_path: format!("/dev/ublkb{idx}"),
        symlink_path: None,
        size_bytes,
        mounts: Vec::new(),
        guest_lat: LatencyHist::default(),
        guest_read_lat: LatencyHist::default(),
        guest_write_lat: LatencyHist::default(),
    }
}

pub(crate) fn sample_mounted_vdev(
    label: &str,
    pool_name: &str,
    size_bytes: u64,
    mountpoint: &str,
) -> VdevStatus {
    let mut vdev = sample_vdev_status(0, size_bytes);
    vdev.label = label.into();
    vdev.symlink_path = Some(format!("/dev/disk/by-ferraid/{pool_name}/{label}"));
    vdev.mounts = vec![VdevMount {
        mountpoint: mountpoint.into(),
        fstype: "xfs".into(),
        read_only: false,
        source: "/dev/ublkb0".into(),
    }];
    vdev
}

pub(crate) fn sample_array_status(name: &str, guid: Guid) -> ArrayStatus {
    ArrayStatus {
        array_name: name.into(),
        array_guid: guid,
        config_seqno: 1,
        state: ArrayState::Healthy,
        stats: ArrayStats::default(),
        dirty_regions: 0,
        members: vec![
            sample_member_status("d0", 1, MemberRole::Data, 0, "/dev/sda", 1 << 30),
            sample_member_status("p0", 2, MemberRole::Parity, 0, "/dev/sdb", 1 << 30),
        ],
        ops: Vec::new(),
        recent_jobs: Vec::new(),
        granule_size: 4096,
        region_size: 65536,
        parity_cover: 1 << 20,
        config_placement: ConfigPlacement::All,
        metadata: MetadataStatus {
            config_placement: ConfigPlacement::All,
            disk_copies: 2,
            host_config_paths: Vec::new(),
            intent_dir: None,
        },
        read_only: false,
        intent_degraded: false,
        intent_degraded_members: Vec::new(),
        warnings: Vec::new(),
    }
}

pub(crate) fn status_info_from_array(status: ArrayStatus) -> StatusInfo {
    StatusInfo {
        version: "0.1.0".into(),
        pid: 4120,
        boot_id: 1,
        uptime_secs: 10,
        uptime_ms: 10_000,
        status,
        disk_os: Vec::new(),
        vdevs: Vec::new(),
        recent_events: Vec::new(),
    }
}

pub(crate) fn sample_status_info(name: &str, guid: Guid) -> StatusInfo {
    status_info_from_array(sample_array_status(name, guid))
}

pub(crate) fn with_boot_uptime(mut info: StatusInfo, boot_id: u64, uptime_ms: u64) -> StatusInfo {
    info.boot_id = boot_id;
    info.uptime_ms = uptime_ms;
    info.uptime_secs = uptime_ms / 1000;
    info
}

pub(crate) fn with_vdev_count(
    mut info: StatusInfo,
    vdev_count: usize,
    size_bytes: u64,
) -> StatusInfo {
    info.disk_os = vec![DiskOsSnapshot::default(); info.status.members.len()];
    info.vdevs = (0..vdev_count)
        .map(|i| sample_vdev_status(i, size_bytes))
        .collect();
    info
}

pub(crate) fn with_recent_jobs(mut info: StatusInfo, jobs: Vec<CompletedJob>) -> StatusInfo {
    info.status.recent_jobs = jobs;
    info
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_status_with_metrics(
    guid: Guid,
    name: &str,
    state: ArrayState,
    boot_id: u64,
    uptime_ms: u64,
    dirty_regions: u64,
    guest_read_bytes: u64,
    guest_write_bytes: u64,
    dev_write_bytes: u64,
    sample_lat_us: Option<u64>,
) -> StatusInfo {
    let mut info = with_vdev_count(
        with_boot_uptime(sample_status_info(name, guid), boot_id, uptime_ms),
        1,
        1 << 30,
    );
    info.pid = std::process::id();
    info.status.config_seqno = 3;
    info.status.state = state;
    info.status.dirty_regions = dirty_regions;
    info.status.stats = ArrayStats {
        guest_reads: guest_read_bytes / 4096,
        guest_writes: guest_write_bytes / 4096,
        guest_read_bytes,
        guest_write_bytes,
        dev_reads: guest_read_bytes / 4096,
        dev_writes: dev_write_bytes / 4096,
        dev_read_bytes: guest_read_bytes,
        dev_write_bytes,
        ..Default::default()
    };
    info.status.members[0].metrics = DiskMetrics {
        guest_reads: guest_read_bytes / 4096,
        guest_writes: guest_write_bytes / 4096,
        guest_read_bytes,
        guest_write_bytes,
        dev_reads: guest_read_bytes / 4096,
        dev_writes: guest_write_bytes / 4096,
        dev_read_bytes: guest_read_bytes,
        dev_write_bytes: guest_write_bytes,
        ..Default::default()
    };
    info.status.members[1].metrics = DiskMetrics {
        dev_writes: dev_write_bytes.saturating_sub(guest_write_bytes) / 4096,
        dev_write_bytes: dev_write_bytes.saturating_sub(guest_write_bytes),
        ..Default::default()
    };

    if let Some(us) = sample_lat_us {
        let mut d0_hist = DevIoClassHist::default();
        d0_hist.record_write_us(IoClass::Data, us);
        info.disk_os[0].lat = d0_hist;
        info.vdevs[0].guest_write_lat.record_us(us);
        info.vdevs[0].guest_lat.record_us(us);
    }

    info
}

// ---- Scripted EOF-capable monitor UDS mock ----------------------------------

enum MockAction<T> {
    Reply(T),
    Eof,
}

struct MockUdsState {
    events_queue: VecDeque<MockAction<EventsReply>>,
    close_on_empty_events: bool,
    status_queue: VecDeque<MockAction<StatusInfo>>,
    close_on_empty_status: bool,
    recorded: Vec<RpcRequest>,
}

fn send_wire_response(stream: &mut UnixStream, id: Option<u64>, resp: RpcResponse) {
    let mut bytes = serde_json::to_vec(&WireResponse::new(id, resp)).unwrap();
    bytes.push(b'\n');
    let _ = stream.write_all(&bytes);
    let _ = stream.flush();
}

pub(crate) struct MockUdsPool {
    pub(crate) admin_sock: PathBuf,
    pub(crate) mon_sock: PathBuf,
    state: Arc<Mutex<MockUdsState>>,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl MockUdsPool {
    pub(crate) fn start(run_dir: &Path, guid: Guid, pool_name: &str) -> Self {
        let (admin_sock, mon_sock) = write_test_runtime_meta(run_dir, guid, pool_name);

        let _ = std::fs::remove_file(&mon_sock);
        std::fs::create_dir_all(mon_sock.parent().unwrap()).unwrap();
        let listener = UnixListener::bind(&mon_sock).unwrap();

        let state = Arc::new(Mutex::new(MockUdsState {
            events_queue: VecDeque::new(),
            close_on_empty_events: false,
            status_queue: VecDeque::new(),
            close_on_empty_status: false,
            recorded: Vec::new(),
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let state_bg = Arc::clone(&state);
        let stop_bg = Arc::clone(&stop);

        let join = std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                if stop_bg.load(Ordering::Acquire) {
                    break;
                }
                let mut line = String::new();
                let n = BufReader::new(&stream).read_line(&mut line).unwrap_or(0);
                if n == 0 {
                    continue;
                }
                let wire: WireRequest = serde_json::from_str(line.trim_end()).unwrap();
                match wire.req {
                    RpcRequest::Ping => send_wire_response(&mut stream, wire.id, RpcResponse::Pong),
                    RpcRequest::Status => {
                        let action = {
                            let mut st = state_bg.lock().unwrap();
                            st.recorded.push(RpcRequest::Status);
                            st.status_queue
                                .pop_front()
                                .or_else(|| st.close_on_empty_status.then_some(MockAction::Eof))
                        };
                        match action {
                            Some(MockAction::Reply(info)) => {
                                send_wire_response(&mut stream, wire.id, RpcResponse::Status(info));
                            }
                            Some(MockAction::Eof) => {}
                            None => send_wire_response(
                                &mut stream,
                                wire.id,
                                RpcResponse::Error {
                                    code: RpcErrorCode::Internal,
                                    message: "no status configured in MockUdsPool".into(),
                                },
                            ),
                        }
                    }
                    RpcRequest::Events {
                        since_seq,
                        limit,
                        wait_ms,
                    } => {
                        let action = {
                            let mut st = state_bg.lock().unwrap();
                            st.recorded.push(RpcRequest::Events {
                                since_seq,
                                limit,
                                wait_ms,
                            });
                            st.events_queue.pop_front().unwrap_or_else(|| {
                                if st.close_on_empty_events {
                                    MockAction::Eof
                                } else {
                                    MockAction::Reply(EventsReply {
                                        events: Vec::new(),
                                        latest_seq: 0,
                                        missed: 0,
                                        boot_id: 1,
                                    })
                                }
                            })
                        };
                        if let MockAction::Reply(reply) = action {
                            send_wire_response(
                                &mut stream,
                                wire.id,
                                RpcResponse::Events {
                                    events: reply.events,
                                    latest_seq: reply.latest_seq,
                                    missed: reply.missed,
                                    boot_id: reply.boot_id,
                                },
                            );
                        }
                    }
                    other => {
                        state_bg.lock().unwrap().recorded.push(other);
                        send_wire_response(&mut stream, wire.id, RpcResponse::Ok);
                    }
                }
            }
        });

        Self {
            admin_sock,
            mon_sock,
            state,
            stop,
            join: Some(join),
        }
    }

    pub(crate) fn script_events(
        &self,
        replies: impl IntoIterator<Item = EventsReply>,
        close_after: bool,
    ) {
        let mut st = self.state.lock().unwrap();
        st.events_queue.clear();
        for r in replies {
            st.events_queue.push_back(MockAction::Reply(r));
        }
        st.close_on_empty_events = close_after;
    }

    pub(crate) fn script_statuses(
        &self,
        statuses: impl IntoIterator<Item = StatusInfo>,
        close_after: bool,
    ) {
        let mut st = self.state.lock().unwrap();
        st.status_queue.clear();
        for s in statuses {
            st.status_queue.push_back(MockAction::Reply(s));
        }
        st.close_on_empty_status = close_after;
    }

    pub(crate) fn take_recorded(&self) -> Vec<RpcRequest> {
        std::mem::take(&mut self.state.lock().unwrap().recorded)
    }
}

impl Drop for MockUdsPool {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = UnixStream::connect(&self.mon_sock);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
        let _ = std::fs::remove_file(&self.mon_sock);
    }
}
