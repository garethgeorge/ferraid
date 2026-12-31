//! Control-socket IPC handler (`PoolIpcHandler`), lock-free [`StatusInfo`]
//! assembly, mountinfo lookup, and stacked block-holder conflict checking.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use ferraid_proto::rpc::{
    ConflictReason, RpcErrorCode, RpcRequest, RpcResponse, StatusInfo, VdevMount, VdevStatus,
};
use ferraid_proto::telemetry::DiskOsSnapshot;

use crate::control::errors;
use crate::control::ipc::{HandlerAction, IpcHandler, SocketRole};
use ferraid_datapath::coordinator::{CoordHandle, CoordRpcError, ExecuteOutcome, PeekHandle};
use ferraid_datapath::disk::device::sysfs_holders;
use ferraid_datapath::disk::mountinfo;

use super::signal::wake_signal_loop;

const RECENT_EVENTS_COUNT: usize = 10;

/// Single-pass `/proc/self/mountinfo` lookup across all `bdev_paths` (`P2-K3`).
/// Parses `mountinfo_path` at most once regardless of vdev count.
pub(super) fn collect_vdev_mounts(
    bdev_paths: &[&str],
    mountinfo_path: &Path,
) -> Vec<Vec<VdevMount>> {
    let rdevs: Vec<Option<(u32, u32)>> = bdev_paths
        .iter()
        .map(|p| {
            (!p.is_empty())
                .then(|| mountinfo::stat_rdev(Path::new(p)).ok())
                .flatten()
        })
        .collect();
    let target_devs: BTreeSet<(u32, u32)> = rdevs.iter().copied().flatten().collect();
    if target_devs.is_empty() {
        return vec![Vec::new(); bdev_paths.len()];
    }
    let matches = mountinfo::find_mounts_for_devs(mountinfo_path, &target_devs).unwrap_or_default();
    let mut by_dev: BTreeMap<(u32, u32), Vec<VdevMount>> = BTreeMap::new();
    for m in matches {
        by_dev.entry(m.dev).or_default().push(VdevMount {
            mountpoint: m.entry.mountpoint,
            fstype: m.entry.fstype,
            read_only: m.entry.read_only,
            source: m.entry.source,
        });
    }
    rdevs
        .into_iter()
        .map(|rdev| {
            rdev.and_then(|d| by_dev.get(&d).cloned())
                .unwrap_or_default()
        })
        .collect()
}

/// Assemble a full [`StatusInfo`] directly from [`PeekHandle`],
/// lock-free [`ferraid_datapath::io::metered_dev::AtomicDiskTelemetry`] /
/// [`ferraid_datapath::io::metered_dev::AtomicIoClassHist`], and a single-pass
/// `/proc/self/mountinfo` lookup.
pub fn build_status_info(peek: &PeekHandle) -> StatusInfo {
    let now = Instant::now();
    let snap = peek.snapshot();
    let uptime = now.saturating_duration_since(snap.started_at);
    let uptime_ms = u64::try_from(uptime.as_millis()).unwrap_or(u64::MAX);

    let disk_os: Vec<DiskOsSnapshot> = snap
        .disk_telemetry
        .iter()
        .map(|telem| telem.snapshot(now))
        .collect();

    let bdev_paths: Vec<&str> = snap.vdevs.iter().map(|v| v.bdev_path.as_str()).collect();
    let mounts_per_vdev =
        collect_vdev_mounts(&bdev_paths, Path::new(mountinfo::PROC_MOUNTINFO_PATH));

    let vdevs: Vec<VdevStatus> = snap
        .vdevs
        .iter()
        .zip(mounts_per_vdev)
        .map(|(v, mounts)| {
            let hists = v.guest_telemetry.snapshot();
            VdevStatus {
                dref: v.dref,
                label: v.label.clone(),
                dev_id: v.dev_id,
                bdev_path: v.bdev_path.clone(),
                symlink_path: v.symlink_path.clone(),
                size_bytes: v.size_bytes,
                mounts,
                guest_lat: hists.combined(),
                guest_read_lat: hists.read,
                guest_write_lat: hists.write,
            }
        })
        .collect();

    StatusInfo {
        version: env!("CARGO_PKG_VERSION").to_string(),
        pid: std::process::id(),
        boot_id: snap.boot_id,
        uptime_ms,
        status: snap.status.clone(),
        disk_os,
        vdevs,
        recent_events: peek.recent_events(RECENT_EVENTS_COUNT),
        last_sweep: snap.last_sweep.clone(),
    }
}

/// Check vdevs for active stacked block holders (e.g. dm-crypt/LUKS, LVM, md)
/// and format an actionable conflict message if any are held.
pub(super) fn check_vdev_holders_conflict<F>(
    vdevs: &[(&str, &str)],
    mut lookup_holders: F,
) -> Option<String>
where
    F: FnMut(&Path) -> Vec<String>,
{
    let held: Vec<String> = vdevs
        .iter()
        .filter_map(|&(label, bdev_path)| {
            if bdev_path.is_empty() {
                return None;
            }
            let holders = lookup_holders(Path::new(bdev_path));
            (!holders.is_empty()).then(|| format!("{label} ({})", holders.join(", ")))
        })
        .collect();
    if held.is_empty() {
        return None;
    }
    Some(format!(
        "refusing to stop: active block holders on {} — close stacked layers \
         (e.g. LUKS/LVM/dm/md) or pass --force",
        held.join("; ")
    ))
}

fn map_coord_rpc_err(err: CoordRpcError) -> RpcResponse {
    match err {
        CoordRpcError::Conflict(reason) => RpcResponse::Conflict(reason),
        CoordRpcError::Error { code, message } => RpcResponse::Error { code, message },
    }
}

fn map_coord_result<T>(
    res: Result<std::result::Result<T, CoordRpcError>>,
    on_ok: impl FnOnce(T) -> RpcResponse,
) -> HandlerAction {
    let resp = match res {
        Ok(Ok(val)) => on_ok(val),
        Ok(Err(e)) => map_coord_rpc_err(e),
        Err(e) => RpcResponse::Error {
            code: errors::classify_error_code(&e),
            message: format!("{e:#}"),
        },
    };
    HandlerAction::Reply(resp)
}

/// Control-socket RPC dispatcher serving read-only `Status`/`Events` directly
/// from [`PeekHandle`] and routing mutations to `ferraid-coord`.
pub(super) struct PoolIpcHandler {
    pub(super) coord: CoordHandle,
    pub(super) peek: PeekHandle,
    pub(super) stop_requested: Arc<AtomicBool>,
    pub(super) stopping: Arc<AtomicBool>,
}

impl IpcHandler for PoolIpcHandler {
    fn handle(&self, role: SocketRole, req: RpcRequest) -> HandlerAction {
        if !role.allows(&req) {
            return HandlerAction::Reply(RpcResponse::Error {
                code: RpcErrorCode::PermissionDenied,
                message: "operation requires admin socket access".into(),
            });
        }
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
            RpcRequest::Stop { force, .. } => {
                if !force && !self.stopping.load(Ordering::Acquire) {
                    let snap = self.peek.snapshot();
                    let bdev_paths: Vec<&str> =
                        snap.vdevs.iter().map(|v| v.bdev_path.as_str()).collect();
                    let mounts_per_vdev =
                        collect_vdev_mounts(&bdev_paths, Path::new(mountinfo::PROC_MOUNTINFO_PATH));
                    let mounted: Vec<(String, Vec<VdevMount>)> = snap
                        .vdevs
                        .iter()
                        .zip(mounts_per_vdev)
                        .filter_map(|(v, mounts)| {
                            (!mounts.is_empty()).then(|| (v.label.clone(), mounts))
                        })
                        .collect();
                    if !mounted.is_empty() {
                        return HandlerAction::Reply(RpcResponse::Conflict(
                            ConflictReason::MountedVdevs { vdevs: mounted },
                        ));
                    }
                    let vdev_refs: Vec<(&str, &str)> = snap
                        .vdevs
                        .iter()
                        .map(|v| (v.label.as_str(), v.bdev_path.as_str()))
                        .collect();
                    if let Some(message) = check_vdev_holders_conflict(&vdev_refs, sysfs_holders) {
                        return HandlerAction::Reply(RpcResponse::Error {
                            code: RpcErrorCode::Conflict,
                            message,
                        });
                    }
                }
                self.stopping.store(true, Ordering::Release);
                self.stop_requested.store(true, Ordering::Release);
                wake_signal_loop();
                HandlerAction::Reply(RpcResponse::Accepted { job: None })
            }
            _ if self.stopping.load(Ordering::Acquire) => {
                HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::InvalidState,
                    message: "daemon is stopping".into(),
                })
            }
            RpcRequest::Scrub { verify_only } => {
                map_coord_result(self.coord.scrub_or_verify_rpc(verify_only), |job| {
                    RpcResponse::Accepted { job: Some(job) }
                })
            }
            RpcRequest::JobControl { op, action } => {
                map_coord_result(self.coord.job_control_rpc(op, action), |()| RpcResponse::Ok)
            }
            RpcRequest::PreviewPlan { action } => {
                map_coord_result(self.coord.preview_plan_rpc(action), RpcResponse::Plan)
            }
            RpcRequest::Execute {
                action,
                expected_fingerprint,
                expected_seqno,
                confirm,
            } => map_coord_result(
                self.coord
                    .execute_rpc(action, expected_fingerprint, expected_seqno, confirm),
                |outcome| match outcome {
                    ExecuteOutcome::Ok => RpcResponse::Ok,
                    ExecuteOutcome::Accepted { job } => RpcResponse::Accepted { job: Some(job) },
                },
            ),
        }
    }
}
