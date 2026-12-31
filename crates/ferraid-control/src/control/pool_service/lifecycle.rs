use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::array::status::{OpUnit, Progress};
use ferraid_core::array::{DiskHealth, ExternalIntentErrorPolicy, OpKind, RecoveryReport};
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, MemberState, PoolGuid, PoolName};
use ferraid_proto::rpc::{
    ConflictReason, PROTOCOL_VERSION, RpcErrorCode, RpcRequest, RpcResponse, StatusInfo,
    StopPhaseKind, VdevMount, VdevStatus,
};
use ferraid_proto::status::{EventKind, LiveJobSnapshot, OpProgress, Severity, WindowedRate};
use ferraid_proto::telemetry::DiskOsSnapshot;

use crate::control::errors;
use crate::control::ipc::{self, HandlerAction, IpcHandler, RpcClientError, SocketRole};
use crate::control::systemd::{
    missing_service_unit_remediation, sd_notify_ready, sd_notify_status, sd_notify_stopping,
};
use ferraid_datapath::coordinator::{
    self, BootWaitEvent, CoordHandle, CoordRpcError, ExecuteOutcome, PeekHandle, StartOptions,
};
use ferraid_datapath::disk::device::sysfs_holders;
use ferraid_datapath::disk::fs_atomic::mon_group_gid;
use ferraid_datapath::disk::host_config::{
    lookup_host_pool, matches_pool_selector, resolve_host_config_dir,
};
use ferraid_datapath::disk::mountinfo;
use ferraid_datapath::disk::pool_lock::{
    DEFAULT_BY_FERRAID_DIR, PoolLockGuard, PoolLockedError, RuntimeMeta, admin_sock_path,
    meta_json_path, mon_sock_path, pool_lock_path, read_ublk_table, remove_pool_symlinks_for_pool,
    remove_runtime_meta, remove_ublk_table, resolve_run_dir, scan_runtime_pools, ublk_json_path,
    write_runtime_meta,
};
use ferraid_datapath::disk::select::{PoolLocality, PoolSelectError, classify_pool_locality};
use ferraid_datapath::ublk::array_target::{self, UblkRecoveryContext};

use super::discovery::{
    PoolLiveness, discover_all_pools, discover_local_pools, match_pool_in_list,
    match_pool_in_list_or_access_denied,
};
use super::signal::{SignalHandlerGuard, drain_signal_wake_fd, signalled, wake_signal_loop};
use super::watchdog::{WatchdogGuard, watchdog_probe_interval};
use super::{
    CliExitError, DownOutcome, MountedVdevsRefusal, PoolService, PoolServiceConfig,
    RecoveryProgressTick, UpOutcome, foreign_pool_error,
};

const RECENT_EVENTS_COUNT: usize = 10;

/// `1536 → "1.5 KiB"`; whole bytes below 1 KiB. Promotes at `1023.95` so
/// values like `1_048_575` render as `"1.0 MiB"` rather than `"1024.0 KiB"`.
pub fn human_bytes(b: u64) -> String {
    const UNITS: [&str; 6] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
    if b < 1024 {
        return format!("{b} B");
    }
    let mut v = b as f64 / 1024.0;
    let mut u = 1;
    while v >= 1023.95 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    format!("{v:.1} {}", UNITS[u])
}

fn format_eta_ms(eta_ms: u64) -> String {
    let secs = eta_ms.div_ceil(1000);
    if secs >= 3600 {
        format!("{}h{}m", secs / 3600, (secs % 3600) / 60)
    } else if secs >= 60 {
        format!("{}m{}s", secs / 60, secs % 60)
    } else {
        format!("{secs}s")
    }
}

/// Format a systemd `STATUS=` line describing live boot resync progress at
/// byte granularity (including `%`, throughput, and ETA when available).
pub(super) fn format_recovery_sd_status(report: &RecoveryReport, rate: &WindowedRate) -> String {
    if report.total_bytes > 0 {
        let snap = LiveJobSnapshot::Resync(*report);
        let (done, total) = snap.byte_progress(0);
        let pct = snap.pct();
        let mut s = format!(
            "resyncing parity ({}/{}, {pct}%, {}/{} regions",
            human_bytes(done),
            human_bytes(total),
            report.progress.cursor,
            report.progress.total
        );
        if rate.bytes_per_sec > 0 {
            s.push_str(&format!(", {}/s", human_bytes(rate.bytes_per_sec)));
            if let Some(eta_ms) = rate.eta_ms {
                s.push_str(&format!(", ETA {}", format_eta_ms(eta_ms)));
            }
        }
        s.push(')');
        s
    } else if report.progress.total > 0 {
        format!(
            "resyncing dirty regions ({}/{})",
            report.progress.cursor, report.progress.total
        )
    } else {
        "resyncing parity (sizing dirty regions)".to_string()
    }
}

/// Format the one-shot startup banner and initial systemd `STATUS=` string for
/// an active boot resync job.
pub(super) fn format_recovery_start(
    report: &RecoveryReport,
    rate: &WindowedRate,
) -> (String, String) {
    let total_regions = report.progress.total;
    let total_bytes = report.total_bytes;
    let extent = if total_regions > 0 {
        let reg_word = if total_regions == 1 {
            "region"
        } else {
            "regions"
        };
        if total_bytes > 0 {
            format!(
                "{total_regions} dirty {reg_word} ({}) to sync",
                human_bytes(total_bytes)
            )
        } else {
            format!("{total_regions} dirty {reg_word} to sync")
        }
    } else {
        "sizing the dirty-region work list".to_string()
    };
    let banner = format!(
        "resync started: {extent} — reporting progress \
         (Ctrl-C stops cleanly; resync resumes on the next start)"
    );
    (banner, format_recovery_sd_status(report, rate))
}

/// Converts live recovery snapshots into deduplicated byte-level
/// [`RecoveryProgressTick::Progress`] events so callers (`ferraid serve`,
/// `ferraid up --foreground`) report live byte progress, percentage,
/// throughput, and ETA without repeating identical lines.
#[derive(Default)]
pub(super) struct RecoveryProgressTracker {
    last_tick: Option<RecoveryProgressTick>,
}

impl RecoveryProgressTracker {
    pub(super) fn next_tick(
        &mut self,
        op: &OpProgress,
        region_size: u64,
    ) -> Option<RecoveryProgressTick> {
        let tick = match &op.snapshot {
            LiveJobSnapshot::Resync(r) if r.total_bytes > 0 => {
                let (done, total) = op.byte_progress(region_size);
                RecoveryProgressTick::Progress {
                    unit_bytes: 1,
                    progress: Progress {
                        kind: OpKind::Resync,
                        unit: OpUnit::Bytes,
                        cursor: done,
                        total,
                        done: r.progress.done,
                    },
                }
            }
            LiveJobSnapshot::Resync(r) if r.progress.total > 0 => RecoveryProgressTick::Progress {
                unit_bytes: region_size,
                progress: r.progress,
            },
            _ => return None,
        };
        if self.last_tick == Some(tick) {
            return None;
        }
        self.last_tick = Some(tick);
        Some(tick)
    }
}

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
/// lock-free [`ferraid_datapath::io::metered_dev::AtomicDiskTelemetry`] / [`ferraid_datapath::io::metered_dev::AtomicIoClassHist`], and a single-pass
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
fn check_vdev_holders_conflict<F>(vdevs: &[(&str, &str)], mut lookup_holders: F) -> Option<String>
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
                match self.coord.scrub_or_verify_rpc(verify_only) {
                    Ok(Ok(job)) => HandlerAction::Reply(RpcResponse::Accepted { job: Some(job) }),
                    Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                    Err(e) => HandlerAction::Reply(RpcResponse::Error {
                        code: errors::classify_error_code(&e),
                        message: format!("{e:#}"),
                    }),
                }
            }
            RpcRequest::JobControl { op, action } => match self.coord.job_control_rpc(op, action) {
                Ok(Ok(())) => HandlerAction::Reply(RpcResponse::Ok),
                Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: errors::classify_error_code(&e),
                    message: format!("{e:#}"),
                }),
            },
            RpcRequest::PreviewPlan { action } => match self.coord.preview_plan_rpc(action) {
                Ok(Ok(plan)) => HandlerAction::Reply(RpcResponse::Plan(plan)),
                Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: errors::classify_error_code(&e),
                    message: format!("{e:#}"),
                }),
            },
            RpcRequest::Execute {
                action,
                expected_fingerprint,
                expected_seqno,
                confirm,
            } => match self
                .coord
                .execute_rpc(action, expected_fingerprint, expected_seqno, confirm)
            {
                Ok(Ok(ExecuteOutcome::Ok)) => HandlerAction::Reply(RpcResponse::Ok),
                Ok(Ok(ExecuteOutcome::Accepted { job })) => {
                    HandlerAction::Reply(RpcResponse::Accepted { job: Some(job) })
                }
                Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: errors::classify_error_code(&e),
                    message: format!("{e:#}"),
                }),
            },
        }
    }
}

struct RuntimeLifecycleGuard {
    stopping: Arc<AtomicBool>,
    watchdog: Option<WatchdogGuard>,
    server: Option<ipc::IpcServer>,
    meta_path: Option<PathBuf>,
    pool_lock: Option<PoolLockGuard>,
    signal_guard: Option<SignalHandlerGuard>,
}

impl RuntimeLifecycleGuard {
    fn new(stopping: Arc<AtomicBool>) -> Self {
        Self {
            stopping,
            watchdog: None,
            server: None,
            meta_path: None,
            pool_lock: None,
            signal_guard: None,
        }
    }

    fn teardown(&mut self) -> Result<()> {
        self.stopping.store(true, Ordering::Release);
        if let Some(w) = self.watchdog.take() {
            w.stop();
        }
        let srv_res = match self.server.take() {
            Some(srv) => srv.shutdown(),
            None => Ok(()),
        };
        if let Some(meta_path) = self.meta_path.take() {
            let _ = remove_runtime_meta(&meta_path);
        }
        drop(self.pool_lock.take());
        drop(self.signal_guard.take());
        srv_res
    }

    fn disarm_and_finish(mut self) -> Result<()> {
        self.teardown()
    }
}

impl Drop for RuntimeLifecycleGuard {
    fn drop(&mut self) {
        let _ = self.teardown();
    }
}

/// True when the current process runs with effective UID `0`.
pub fn is_root() -> bool {
    unsafe { libc::geteuid() == 0 }
}

fn default_by_ferraid_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    // Only use `/dev/disk/by-ferraid` when we are root (euid == 0).
    if is_root() {
        Some(PathBuf::from(DEFAULT_BY_FERRAID_DIR))
    } else {
        None
    }
}

fn check_local_pool_locality(
    locality: PoolLocality,
    pool_name: &str,
    pool_guid: Guid,
) -> Result<()> {
    match locality {
        PoolLocality::Local => Ok(()),
        PoolLocality::Foreign => Err(foreign_pool_error(pool_name, pool_guid)),
        PoolLocality::LocalCorrupt => Err(PoolSelectError::Corrupt(format!(
            "pool '{}' ({}) has a corrupt or empty local config.img (zero valid host replicas); \
             inspect with `ferraid inspect-config` or re-import with `ferraid pool import --force {}`",
            pool_name,
            pool_guid.short_hex(),
            pool_name
        ))
        .into()),
    }
}

fn abort_boot(boot: coordinator::CoordinatorBoot) {
    boot.handle.shutdown();
    match boot.join.join() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => log::error!("coordinator exited with error: {e:#}"),
        Err(_) => log::error!("coordinator panicked"),
    }
}

fn stop_during_boot<F>(
    boot: coordinator::CoordinatorBoot,
    stopping: &AtomicBool,
    lifecycle: RuntimeLifecycleGuard,
    on_progress: &mut F,
) -> Result<()>
where
    F: FnMut(RecoveryProgressTick),
{
    on_progress(RecoveryProgressTick::Finished);
    println!("stopping during recovery...");
    let _ = sd_notify_stopping("stopping");
    stopping.store(true, Ordering::Release);
    let peek = boot.peek.clone();
    peek.emit_event(
        Severity::Info,
        EventKind::StopPhase {
            phase: StopPhaseKind::SyncingMetadata,
            detail: "stopping coordinator during recovery".into(),
        },
    );
    abort_boot(boot);
    peek.emit_event(
        Severity::Info,
        EventKind::StopPhase {
            phase: StopPhaseKind::Complete,
            detail: "stopped cleanly during recovery".into(),
        },
    );
    // Give WaitEvents pollers a brief window to receive Complete before unlinking sockets.
    std::thread::sleep(Duration::from_millis(100));
    lifecycle.disarm_and_finish()?;
    println!("stopped cleanly (recovery resumes on the next start)");
    Ok(())
}

impl PoolService {
    pub fn run(cfg: PoolServiceConfig) -> Result<()> {
        Self::run_with_progress(cfg, Duration::from_secs(2), |_| {})
    }

    /// Systemd template worker entrypoint (`ferraid serve <pool_guid>`):
    /// acquires [`PoolLockGuard`] strictly as Step 1 before any host-config or
    /// member-disk I/O (`P2-K6`).
    pub fn serve_with_progress<F>(
        pool_guid: PoolGuid,
        mut cfg: PoolServiceConfig,
        poll_interval: Duration,
        on_progress: F,
    ) -> Result<()>
    where
        F: FnMut(RecoveryProgressTick),
    {
        cfg.pool = pool_guid.to_hex();
        cfg.required_guid = Some(pool_guid);
        Self::run_with_progress(cfg, poll_interval, on_progress)
    }

    pub fn run_with_progress<F>(
        cfg: PoolServiceConfig,
        poll_interval: Duration,
        mut on_progress: F,
    ) -> Result<()>
    where
        F: FnMut(RecoveryProgressTick),
    {
        let run_dir = resolve_run_dir(cfg.run_dir.as_deref());
        let host_dir = resolve_host_config_dir(cfg.host_config_dir.as_deref());
        let stopping = Arc::new(AtomicBool::new(false));
        let mut lifecycle = RuntimeLifecycleGuard::new(Arc::clone(&stopping));

        // 0. For `ferraid serve <pool_guid>`, acquire `PoolLockGuard` as Step 1
        //    BEFORE touching any host config directory or member disk (`P2-K6`).
        let required_guid = cfg.required_guid.map(|g| g.as_guid());
        if let Some(guid) = required_guid {
            lifecycle.pool_lock = Some(PoolLockGuard::acquire(&pool_lock_path(&run_dir, guid))?);
        }

        let query = required_guid
            .map(|g| g.to_hex())
            .unwrap_or_else(|| cfg.pool.trim().to_string());
        ensure!(
            !query.is_empty(),
            "pool name or GUID prefix must not be empty"
        );

        // 1. Pre-boot read-only resolution (exact name or unique >=4-char hex
        //    GUID prefix) from host config dir or scanned devices.
        let matched_host = lookup_host_pool(&query, Some(&host_dir))?;

        let (probed_meta, discovered_guid) = if let Some(ref env) = matched_host {
            let guid = env.meta.array_guid.as_guid();
            (Some((guid, env.meta.clone())), Some(guid))
        } else {
            // Single read-only union scan across host config dir and `cfg.scan`
            // (`/sys/block` UNION `extra_dirs`).
            let all_on_disk = discover_all_pools(&run_dir, Some(&host_dir), &cfg.scan)?;
            let found = match_pool_in_list(&all_on_disk, Some(&query), false)?;
            check_local_pool_locality(found.locality, &found.pool_name, found.pool_guid)?;
            let probed = found.meta.clone().map(|m| (found.pool_guid, m));
            (probed, Some(found.pool_guid))
        };

        // 2. Pre-flight safety gates BEFORE opening/modifying any disk:
        //    - Validate pool name (`PoolName::parse`)
        //    - Refuse `PoolLocality::Foreign` (exit 3)
        let pre_meta: Option<&ArrayMeta> = matched_host
            .as_ref()
            .map(|e| &e.meta)
            .or_else(|| probed_meta.as_ref().map(|(_, m)| m));

        if let Some(meta) = pre_meta {
            if !matches_pool_selector(&query, &meta.array_name, &meta.array_guid.as_guid()) {
                bail!(
                    "discovered pool '{}' ({}) does not match selector '{query}'",
                    meta.array_name,
                    meta.array_guid.short_hex()
                );
            }
            PoolName::parse(&meta.array_name).context("invalid pool name in config")?;
            check_local_pool_locality(
                classify_pool_locality(meta.array_guid.as_guid(), Some(&host_dir)),
                &meta.array_name,
                meta.array_guid.as_guid(),
            )?;
        }

        // 3. Acquire `PoolLockGuard` ALWAYS BEFORE opening/modifying any disk
        //    (strict global lock order: `PoolLockGuard` -> `ExclusiveBacking` ->
        //    host files; `EWOULDBLOCK` -> exit 3).
        let locked_guid = required_guid
            .or_else(|| pre_meta.map(|m| m.array_guid.as_guid()))
            .or(discovered_guid)
            .or_else(|| Guid::parse(&query).ok())
            .ok_or_else(|| {
                PoolSelectError::NotFound(format!(
                    "pool '{query}' not found in host config directory or scanned devices"
                ))
            })?;
        if lifecycle.pool_lock.is_none() {
            lifecycle.pool_lock = Some(PoolLockGuard::acquire(&pool_lock_path(
                &run_dir,
                locked_guid,
            ))?);
        }

        let effective_by_ferraid = default_by_ferraid_dir(cfg.by_ferraid_dir.as_deref());
        let mut start_opts = StartOptions::for_pool(locked_guid.to_hex());
        start_opts.allow_missing_disks = cfg.allow_missing_disks;
        start_opts.read_only = cfg.read_only;
        start_opts.allow_foreign = false;
        start_opts.host_config_dir = Some(host_dir.clone());
        start_opts.intent_log_dir = cfg.intent_log_dir.clone();
        start_opts.scan = cfg.scan;
        start_opts.external_intent_policy = cfg.external_intent_policy;

        // 4. Boot coordinator (opens member devices exclusively and begins
        //    crash/initial parity recovery asynchronously).
        let boot = coordinator::spawn_with_options(start_opts)?;
        // Post-open verification under `pool.lock` + `UringDev` exclusive `flock`s:
        // reject any GUID drift or foreign-pool substitution.
        if boot.meta.array_guid.as_guid() != locked_guid {
            let got = boot.meta.array_guid.as_guid();
            abort_boot(boot);
            bail!(
                "assembled pool GUID {} does not match pre-locked pool GUID {}; \
                 aborting after device change",
                got.short_hex(),
                locked_guid.short_hex()
            );
        }
        if let Err(e) = check_local_pool_locality(
            classify_pool_locality(boot.meta.array_guid.as_guid(), Some(&host_dir)),
            &boot.meta.array_name,
            boot.meta.array_guid.as_guid(),
        ) {
            abort_boot(boot);
            return Err(e);
        }
        if !matches_pool_selector(
            &query,
            &boot.meta.array_name,
            &boot.meta.array_guid.as_guid(),
        ) {
            let found = boot.meta.array_name.to_string();
            abort_boot(boot);
            bail!("the given devices belong to pool '{found}', not '{query}'");
        }
        if let Err(e) = PoolName::parse(&boot.meta.array_name) {
            abort_boot(boot);
            return Err(anyhow::Error::new(e).context("invalid pool name in assembled config"));
        }

        let array_name = boot.meta.array_name.to_string();
        let array_guid = boot.meta.array_guid.as_guid();
        let boot_id = boot.boot_id;

        // 5. Write atomic `meta.json` and bind `admin.sock` + `mon.sock`
        //    immediately so `status`/`Ping`/`Events`/`Stop` work during
        //    recovery directly via `PeekHandle` without touching `ferraid-coord`.
        let admin_sock = admin_sock_path(&run_dir, array_guid);
        let mon_sock = mon_sock_path(&run_dir, array_guid);
        let meta_path = meta_json_path(&run_dir, array_guid);
        let ublk_path = ublk_json_path(&run_dir, array_guid);
        let started_at_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let rmeta = RuntimeMeta {
            pool_guid: array_guid.to_hex(),
            pool_name: array_name.clone(),
            pid: std::process::id(),
            boot_id,
            protocol_version: PROTOCOL_VERSION,
            started_at_unix,
        };
        if let Err(e) = write_runtime_meta(&meta_path, &rmeta) {
            abort_boot(boot);
            return Err(e);
        }
        lifecycle.meta_path = Some(meta_path);

        let signal_guard = match SignalHandlerGuard::install() {
            Ok(g) => g,
            Err(e) => {
                abort_boot(boot);
                return Err(e);
            }
        };
        let wake_fd = signal_guard.wake_fd();
        lifecycle.signal_guard = Some(signal_guard);

        let stop_requested = Arc::new(AtomicBool::new(false));
        let server = match ipc::serve(
            &admin_sock,
            Some((&mon_sock, mon_group_gid())),
            PoolIpcHandler {
                coord: boot.handle.clone(),
                peek: boot.peek.clone(),
                stop_requested: Arc::clone(&stop_requested),
                stopping: Arc::clone(&stopping),
            },
        ) {
            Ok(s) => s,
            Err(e) => {
                abort_boot(boot);
                return Err(e);
            }
        };
        lifecycle.server = Some(server);

        // 6. Start the coordinator-probing systemd watchdog thread (`ferraid-watchdog`).
        lifecycle.watchdog = watchdog_probe_interval()
            .map(|interval| WatchdogGuard::spawn(boot.handle.clone(), interval));
        let _ = sd_notify_status(&format!("resyncing pool '{array_name}'"));

        println!("control socket: {}", admin_sock.display());
        println!("monitor socket: {}", mon_sock.display());
        let mut last_sd_status: Option<String> = None;
        {
            let snap = boot.peek.snapshot();
            if let Some(op) = snap.status.op(OpKind::Resync)
                && let LiveJobSnapshot::Resync(ref r) = op.snapshot
                && !r.progress.done
            {
                let (banner, sd_status) = format_recovery_start(r, &op.rate);
                let _ = sd_notify_status(&sd_status);
                last_sd_status = Some(sd_status);
                println!("{banner}");
            }
        }

        // 7. Drive crash/initial parity resync to completion BEFORE touching ublk,
        //    waking immediately on `SIGINT`/`SIGTERM` or IPC `Stop` (`P2-K4`).
        let mut progress_tracker = RecoveryProgressTracker::default();
        let outcome = loop {
            if signalled() || stop_requested.load(Ordering::Acquire) {
                return stop_during_boot(boot, &stopping, lifecycle, &mut on_progress);
            }
            match boot.waiter.wait_timeout_or_wake(poll_interval, wake_fd) {
                BootWaitEvent::Ready(Ok(outcome)) => break outcome,
                BootWaitEvent::Ready(Err(e)) => {
                    abort_boot(boot);
                    return Err(e);
                }
                BootWaitEvent::Woken => {
                    drain_signal_wake_fd(wake_fd);
                    continue;
                }
                BootWaitEvent::Timeout => {
                    let snap = boot.peek.snapshot();
                    if let Some(op) = snap.status.op(OpKind::Resync) {
                        if let LiveJobSnapshot::Resync(ref r) = op.snapshot {
                            let sd_status = format_recovery_sd_status(r, &op.rate);
                            if last_sd_status.as_deref() != Some(sd_status.as_str()) {
                                let _ = sd_notify_status(&sd_status);
                                last_sd_status = Some(sd_status);
                            }
                        }
                        if let Some(tick) = progress_tracker.next_tick(op, snap.status.region_size)
                        {
                            on_progress(tick);
                        }
                    }
                }
            }
        };

        // Re-check stop/signal BEFORE attaching ublk vdevs or signalling `READY=1`
        // so a stop racing with recovery completion never leaks newly attached vdevs (`P2-K4`).
        if signalled() || stop_requested.load(Ordering::Acquire) {
            return stop_during_boot(boot, &stopping, lifecycle, &mut on_progress);
        }

        on_progress(RecoveryProgressTick::Finished);

        // 8. STRICTLY AFTER recovery completes: attach or seamlessly recover
        //    (`UBLK_F_USER_RECOVERY`) ublk vdevs, persist atomic `ublk.json`,
        //    and create `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
        let recovery_ctx = UblkRecoveryContext {
            ublk_json_path: Some(ublk_path),
            symlink_base_dir: effective_by_ferraid,
        };
        let mut handle = array_target::attach_or_recover_vdevs(boot, outcome, Some(recovery_ctx))?;

        // 9. Notify systemd `READY=1` STRICTLY AFTER recovery + vdevs + symlinks.
        let ready_msg = format!(
            "serving pool '{}' ({} vdev(s), reattached={})",
            array_name,
            handle.vdevs().len(),
            handle.reattached_vdevs
        );
        if let Err(e) = sd_notify_ready(&ready_msg) {
            log::warn!("sd_notify READY=1 failed: {e:#}");
        }

        let ro_tag = if handle.read_only { " [READ-ONLY]" } else { "" };
        println!(
            "array '{}' online{ro_tag} (guid {}, config seqno {}, recovery: clean={} regions={})",
            array_name, array_guid, handle.seqno, handle.was_clean, handle.recovered_regions
        );
        for v in handle.vdevs() {
            if let Some(ref sym) = v.symlink_path {
                println!(
                    "  {} -> {} ({}, {} bytes)",
                    v.label,
                    v.bdev_path.display(),
                    sym.display(),
                    v.size_bytes
                );
            } else {
                println!(
                    "  {} -> {} ({} bytes)",
                    v.label,
                    v.bdev_path.display(),
                    v.size_bytes
                );
            }
        }
        {
            let snap = handle.coord().peek().snapshot();
            for m in &snap.status.members {
                if m.role == MemberRole::Data
                    && (m.state == MemberState::Clearing
                        || matches!(m.health, DiskHealth::Clearing | DiskHealth::ClearingFailed))
                {
                    let detail = if m.health == DiskHealth::ClearingFailed {
                        "(clearing failed; withheld from ublk — run offline `ferraid disk remove`)"
                    } else {
                        "(clearing online; ublk device withheld until clearing completes)"
                    };
                    let at = if m.dev_path.is_empty() {
                        String::new()
                    } else {
                        format!(" at {}", m.dev_path)
                    };
                    println!("  {} -> {detail}{at}", m.label());
                } else if m.role == MemberRole::Parity {
                    let at = if m.dev_path.is_empty() {
                        String::new()
                    } else {
                        format!(" at {}", m.dev_path)
                    };
                    println!("  {} -> (parity, daemon-internal){at}", m.label());
                }
            }
            for w in &snap.status.warnings {
                println!("WARNING: {w}");
            }
        }

        // 10. Serve until graceful `Stop` or SIGINT/SIGTERM via 2-fd poll on
        //     `[wake_fd, late_attach_fd]`, prioritizing stop/signal on every wakeup.
        serve_until_stop_with_late_attach(&mut handle, &stop_requested, &stopping, wake_fd);

        println!("stopping... (draining in-flight IO; press Ctrl-C again to force-quit)");
        let _ = sd_notify_stopping("draining");
        stopping.store(true, Ordering::Release);
        if let Some(w) = lifecycle.watchdog.take() {
            w.stop();
        }

        // 11. Graceful phased teardown: keep sockets open until
        //     `ArrayHandle::stop_with_phases()` finishes draining ublk,
        //     settling parity, syncing metadata, and removing symlinks + ublk.json.
        let peek = handle.coord().peek().clone();
        let stop_res = handle.stop_with_phases(|phase, detail| {
            peek.emit_event(
                Severity::Info,
                EventKind::StopPhase {
                    phase,
                    detail: detail.to_string(),
                },
            );
        });
        if let Err(ref e) = stop_res {
            peek.emit_event(
                Severity::Error,
                EventKind::StopFailed {
                    error: format!("{e:#}"),
                },
            );
        }
        // Allow polling `WaitEvents` clients to observe Complete / StopFailed before unlinking sockets.
        std::thread::sleep(Duration::from_millis(100));

        // STRICTLY AFTER `ArrayHandle::stop()` finishes: shutdown IPC reactor
        // (unlinking sockets), unlink `meta.json`, and release `PoolLockGuard`.
        let srv_res = lifecycle.disarm_and_finish();
        stop_res?;
        srv_res?;
        println!("stopped cleanly");
        Ok(())
    }
}

/// Post-`READY=1` service wait loop polling `[wake_fd, late_attach_fd]`,
/// prioritizing `signalled() || stop_requested` on every wakeup so shutdown is
/// never delayed behind late-attach work, and delegating late-attach requests
/// through [`array_target::ArrayHandle::attach_late_vdev`] with stop-race
/// teardown protection.
pub(super) fn serve_until_stop_with_late_attach(
    handle: &mut array_target::ArrayHandle,
    stop_requested: &AtomicBool,
    stopping: &AtomicBool,
    wake_fd: i32,
) {
    let late_attach_fd = handle.late_attach_fd();
    loop {
        if signalled() || stop_requested.load(Ordering::Acquire) {
            break;
        }
        for req in handle.drain_late_attach_requests() {
            if signalled() || stop_requested.load(Ordering::Acquire) {
                return;
            }
            let label = req.vdev.label.clone();
            match handle.attach_late_vdev(req, stopping) {
                Ok(Some(idx)) => {
                    let v = &handle.vdevs()[idx];
                    if let Some(ref sym) = v.symlink_path {
                        println!(
                            "  {} -> {} ({}, {} bytes) [late-attached]",
                            v.label,
                            v.bdev_path.display(),
                            sym.display(),
                            v.size_bytes
                        );
                    } else {
                        println!(
                            "  {} -> {} ({} bytes) [late-attached]",
                            v.label,
                            v.bdev_path.display(),
                            v.size_bytes
                        );
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    log::error!("late-attach of {label} failed: {e:#}");
                    handle.coord().peek().emit_event(
                        Severity::Error,
                        EventKind::JobFinished {
                            op: OpKind::Clear,
                            disk: Some(label),
                            guid: None,
                            error: Some(format!("ublk late-attach failed: {e:#}")),
                            aborted: false,
                        },
                    );
                }
            }
        }
        if signalled() || stop_requested.load(Ordering::Acquire) {
            break;
        }
        let mut pfds = [
            libc::pollfd {
                fd: wake_fd,
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: late_attach_fd,
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        // Safety: stack-allocated 2-element `pollfd` slice, infinite wait until
        // stop/signal wakeup, late-attach doorbell, or interrupted by signal.
        let rc = unsafe { libc::poll(pfds.as_mut_ptr(), pfds.len() as libc::nfds_t, -1) };
        if rc > 0 && (pfds[0].revents & libc::POLLIN) != 0 {
            drain_signal_wake_fd(wake_fd);
        }
    }
}

// ---- `ferraid up` & `ferraid down` entrypoints ------------------------------

/// Format an actionable error message when `systemctl start <unit>` fails.
///
/// Systemd exit code `5` indicates `UNIT_NOT_FOUND` (the `ferraid@.service`
/// template unit is not installed on the host).
pub(super) fn format_systemctl_start_error(
    unit: &str,
    pool: &str,
    pool_guid: PoolGuid,
    code: Option<i32>,
    status: &str,
) -> String {
    if code == Some(5) {
        format!(
            "`systemctl start {unit}` failed with exit code 5 (unit not installed); {}",
            missing_service_unit_remediation(pool, pool_guid)
        )
    } else {
        format!("`systemctl start {unit}` failed with {status}")
    }
}

/// Validate a local pool and start `ferraid@<pool_guid>.service` via
/// `systemctl start`, returning a structured [`UpOutcome`] without writing
/// directly to stdout.
pub fn cmd_up_with_outcome<F>(cfg: PoolServiceConfig, on_starting: F) -> Result<UpOutcome>
where
    F: FnOnce(&str, &str),
{
    cmd_up_with_outcome_and_runner(cfg, on_starting, |unit| {
        Ok(Command::new("systemctl").args(["start", unit]).status()?)
    })
}

pub(super) fn cmd_up_with_outcome_and_runner<F, R>(
    cfg: PoolServiceConfig,
    on_starting: F,
    run_systemctl: R,
) -> Result<UpOutcome>
where
    F: FnOnce(&str, &str),
    R: FnOnce(&str) -> Result<std::process::ExitStatus>,
{
    let run_dir = resolve_run_dir(cfg.run_dir.as_deref());

    // Fast-path already running/unreachable local pools without scanning
    // `/sys/block`, then fall back to `discover_all_pools` to resolve stopped
    // local or foreign pools (refusing foreign pools before touching systemd).
    let locals = discover_local_pools(&run_dir, cfg.host_config_dir.as_deref());
    let target = if let Ok(kp) = match_pool_in_list(&locals, Some(&cfg.pool), false)
        && !kp.liveness.is_stopped()
    {
        kp.clone()
    } else {
        let all = discover_all_pools(&run_dir, cfg.host_config_dir.as_deref(), &cfg.scan)?;
        match_pool_in_list_or_access_denied(
            &all,
            Some(&cfg.pool),
            false,
            &run_dir,
            cfg.host_config_dir.as_deref(),
        )?
        .clone()
    };
    check_local_pool_locality(target.locality, &target.pool_name, target.pool_guid)?;
    match &target.liveness {
        PoolLiveness::Live => {
            return Err(CliExitError::conflict(
                format!(
                    "pool '{}' is already running (socket {})",
                    target.pool_name,
                    target.admin_sock.display()
                ),
                Some(ConflictReason::PoolLocked {
                    holder_pid: target.runtime_meta.as_ref().map(|m| m.pid),
                }),
            )
            .into());
        }
        PoolLiveness::Unreachable(err) => {
            return Err(CliExitError::conflict(
                format!(
                    "pool '{}' appears to be running but its control socket {} is unreachable ({err})",
                    target.pool_name,
                    target.admin_sock.display()
                ),
                Some(ConflictReason::PoolLocked {
                    holder_pid: target.runtime_meta.as_ref().map(|m| m.pid),
                }),
            )
            .into());
        }
        PoolLiveness::Stopped => {}
    }

    if !cfg.cli_scan_dirs.is_empty() {
        let hint_dirs = if !cfg.scan.extra_dirs.is_empty() {
            &cfg.scan.extra_dirs
        } else {
            &cfg.cli_scan_dirs
        };
        let joined = hint_dirs
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(":");
        bail!(
            "`--scan-dir` cannot be forwarded to systemd (`ferraid@{}.service`); \
             set `FERRAID_SCAN_DIRS={joined}` in /etc/default/ferraid or pass --foreground",
            target.pool_guid.to_hex()
        );
    }

    if cfg.allow_missing_disks
        || cfg.read_only
        || cfg.intent_log_dir.is_some()
        || cfg.by_ferraid_dir.is_some()
        || cfg.external_intent_policy != ExternalIntentErrorPolicy::DegradeIntent
    {
        bail!(
            "runtime override flags (--allow-missing-disks/--read-only/--intent-log-dir/\
             --by-ferraid-dir/--intent-error-policy) cannot be forwarded to systemd; pass \
             --foreground or configure a ferraid@{}.service drop-in",
            target.pool_guid.to_hex()
        );
    }

    let unit = format!("ferraid@{}.service", target.pool_guid.to_hex());
    on_starting(&unit, &target.pool_name);
    let status = run_systemctl(&unit).with_context(|| {
        format!("invoke `systemctl start {unit}` (use --foreground without systemd)")
    })?;
    if !status.success() {
        let pool_guid = PoolGuid::try_from(target.pool_guid)
            .context("pool GUID must be non-zero for systemd start error")?;
        bail!(
            "{}",
            format_systemctl_start_error(
                &unit,
                &target.pool_name,
                pool_guid,
                status.code(),
                &status.to_string(),
            )
        );
    }
    Ok(UpOutcome {
        pool: target.pool_name.clone(),
        array_guid: target.pool_guid,
        unit,
    })
}

/// Clean up orphaned runtime state (`ublk.json`, `meta.json`, stale sockets,
/// and `/dev/disk/by-ferraid` symlinks) strictly under a held [`PoolLockGuard`]
/// (`P0-6`). Returns `Ok(Some(deleted))` if `ublk.json` existed under the lock.
fn cleanup_orphan_runtime(
    run_dir: &Path,
    pool_guid: Guid,
    pool_name: &str,
    by_ferraid_dir: Option<&Path>,
    lock: &PoolLockGuard,
) -> Result<Option<usize>> {
    cleanup_orphan_runtime_with_backend(
        run_dir,
        pool_guid,
        pool_name,
        by_ferraid_dir,
        lock,
        &array_target::KernelUblkBackend,
    )
}

/// Backend-parameterized implementation of `cleanup_orphan_runtime` so
/// host-tier tests execute the exact same `down --force` orphan cleanup path
/// with [`array_target::MockUblkKernel`].
pub fn cleanup_orphan_runtime_with_backend(
    run_dir: &Path,
    pool_guid: Guid,
    pool_name: &str,
    by_ferraid_dir: Option<&Path>,
    lock: &PoolLockGuard,
    backend: &dyn array_target::UblkCtrlBackend,
) -> Result<Option<usize>> {
    let ublk_path = ublk_json_path(run_dir, pool_guid);
    let Some(table) = read_ublk_table(&ublk_path).with_context(|| {
        format!(
            "ublk.json at {} is unreadable/corrupt; inspect quiesced devices via \
             /dev/disk/by-ferraid/{pool_name} or `ublk list` and delete them \
             (`ublk del -n <id>`) before removing {} (if no quiesced devices remain, \
             `ferraid up` also clears the corrupt file and creates fresh vdevs)",
            ublk_path.display(),
            ublk_path.display()
        )
    })?
    else {
        return Ok(None);
    };
    let deleted =
        array_target::force_delete_quiesced_vdevs_checked_with_backend(&table, lock, backend)?;
    let _ = remove_ublk_table(&ublk_path);
    let _ = remove_runtime_meta(&meta_json_path(run_dir, pool_guid));
    let _ = std::fs::remove_file(admin_sock_path(run_dir, pool_guid));
    let _ = std::fs::remove_file(mon_sock_path(run_dir, pool_guid));
    if let Some(base) = default_by_ferraid_dir(by_ferraid_dir) {
        let _ = remove_pool_symlinks_for_pool(&base, pool_name, &pool_guid.to_hex());
    }
    Ok(Some(deleted))
}

/// Typed error returned by [`down_pool`] when the daemon's IPC socket
/// disconnects before [`StopPhaseKind::Complete`] is witnessed.
#[derive(Debug, thiserror::Error)]
pub enum StopOutcomeUnknown {
    /// The daemon still holds `pool.lock` after disconnecting its IPC socket.
    #[error(
        "stop outcome unknown for pool '{pool_name}': daemon disconnected before reporting \
         stop completion and still holds pool.lock{}",
        holder_pid.map(|p| format!(" (pid {p})")).unwrap_or_default()
    )]
    WorkerStillRunning {
        pool_name: String,
        holder_pid: Option<u32>,
    },
    /// `pool.lock` could not be probed non-blocking after the daemon disconnected.
    #[error(
        "stop outcome unknown for pool '{pool_name}': daemon disconnected before reporting \
         stop completion and pool.lock could not be verified ({detail})"
    )]
    LockProbeFailed { pool_name: String, detail: String },
    /// The daemon released `pool.lock`, but `ublk.json` is still present (or
    /// could not be verified absent), indicating orphaned quiesced ublk state.
    #[error(
        "stop outcome unknown for pool '{pool_name}': daemon disconnected before reporting \
         stop completion and orphaned runtime state remains at {} \
         (run `ferraid down {pool_name} --force` to clean up)",
        ublk_path.display()
    )]
    OrphanedRuntime {
        pool_name: String,
        ublk_path: PathBuf,
    },
    /// `pool.lock` is released and `ublk.json` is absent, but
    /// `StopPhaseKind::Complete` was never witnessed (e.g. worker crashed or
    /// emitted `StopFailed` and exited before the client polled).
    #[error(
        "stop outcome unknown for pool '{pool_name}': daemon disconnected before reporting \
         stop completion (pool.lock is released and ublk.json is absent, but clean shutdown \
         was not confirmed; check daemon logs or `ferraid status {pool_name}`)"
    )]
    DisconnectedWithoutComplete { pool_name: String },
}

fn verify_stop_disconnect(run_dir: &Path, pool_guid: Guid, pool_name: &str) -> StopOutcomeUnknown {
    let lock_path = pool_lock_path(run_dir, pool_guid);
    let _lock = match PoolLockGuard::acquire(&lock_path) {
        Ok(guard) => guard,
        Err(err) => {
            if let Some(locked) = err.downcast_ref::<PoolLockedError>() {
                return StopOutcomeUnknown::WorkerStillRunning {
                    pool_name: pool_name.to_string(),
                    holder_pid: locked.holder_pid,
                };
            }
            return StopOutcomeUnknown::LockProbeFailed {
                pool_name: pool_name.to_string(),
                detail: format!("{err:#}"),
            };
        }
    };

    let ublk_path = ublk_json_path(run_dir, pool_guid);
    match std::fs::symlink_metadata(&ublk_path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            StopOutcomeUnknown::DisconnectedWithoutComplete {
                pool_name: pool_name.to_string(),
            }
        }
        Ok(_) | Err(_) => StopOutcomeUnknown::OrphanedRuntime {
            pool_name: pool_name.to_string(),
            ublk_path,
        },
    }
}

fn wait_for_pool_lock_release(lock_path: &Path, pool_name: &str, deadline: Instant) -> Result<()> {
    if !lock_path.exists() {
        return Ok(());
    }
    loop {
        match PoolLockGuard::acquire(lock_path) {
            Ok(guard) => {
                drop(guard);
                return Ok(());
            }
            Err(err) if err.downcast_ref::<PoolLockedError>().is_some() => {
                let now = Instant::now();
                if now >= deadline {
                    return Err(CliExitError::error(format!(
                        "timed out waiting for pool '{pool_name}' worker to finish exiting"
                    ))
                    .into());
                }
                std::thread::sleep(Duration::from_millis(15).min(deadline - now));
            }
            Err(err)
                if err
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|ioe| ioe.kind() == std::io::ErrorKind::NotFound) =>
            {
                return Ok(());
            }
            Err(err) => return Err(err),
        }
    }
}

/// Mount-aware phased stop of a running pool, plus `--force` cleanup of
/// orphaned quiesced `ublk.json` devices after a crash loop when no worker is
/// running.
#[allow(clippy::too_many_arguments)]
pub fn down_pool<F>(
    pool: &str,
    force: bool,
    timeout_secs: u64,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    by_ferraid_dir: Option<&Path>,
    mut on_phase: F,
) -> Result<DownOutcome>
where
    F: FnMut(StopPhaseKind, &str),
{
    let run_dir = resolve_run_dir(run_dir);
    let pools = discover_local_pools(&run_dir, host_config_dir);
    let target =
        match_pool_in_list_or_access_denied(&pools, Some(pool), false, &run_dir, host_config_dir)?
            .clone();

    let non_live_err = match target.liveness {
        PoolLiveness::Live => None,
        PoolLiveness::Unreachable(err) => Some(anyhow::Error::from(err).context(format!(
            "pool '{}' control socket is unreachable",
            target.pool_name
        ))),
        PoolLiveness::Stopped => Some(
            anyhow::Error::from(RpcClientError::NotRunning {
                path: target.admin_sock.clone(),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "socket not live"),
            })
            .context(format!("pool '{}' is not running", target.pool_name)),
        ),
    };
    if let Some(err) = non_live_err {
        // Crash-loop cleanup path: acquire `PoolLockGuard` FIRST so a live or
        // booting worker holding `pool.lock` is never clobbered, then re-read
        // `ublk.json` under the lock (`P0-6`).
        if force {
            let lock_path = pool_lock_path(&run_dir, target.pool_guid);
            let lock = PoolLockGuard::acquire(&lock_path)?;
            if let Some(deleted) = cleanup_orphan_runtime(
                &run_dir,
                target.pool_guid,
                &target.pool_name,
                by_ferraid_dir,
                &lock,
            )? {
                return Ok(DownOutcome::ForceCleanedQuiesced {
                    pool_name: target.pool_name,
                    deleted_quiesced_vdevs: deleted,
                });
            }
        }
        return Err(err);
    }

    let timeout_ms = timeout_secs.saturating_mul(1000);
    let client = ipc::IpcClient::connect(&target.admin_sock)
        .with_context(|| format!("connect to pool '{}'", target.pool_name))?;
    let mut cursor = client
        .events(None, Some(0), None)
        .ok()
        .map(|e| e.latest_seq);

    match client.call(&RpcRequest::Stop { force, timeout_ms })? {
        RpcResponse::Accepted { .. } | RpcResponse::Ok => {}
        RpcResponse::Conflict(ConflictReason::MountedVdevs { vdevs }) => {
            return Ok(DownOutcome::MountedVdevs(MountedVdevsRefusal {
                pool_name: target.pool_name,
                vdevs,
            }));
        }
        RpcResponse::Conflict(other) => {
            return Err(
                CliExitError::conflict(format!("stop conflict: {other}"), Some(other)).into(),
            );
        }
        RpcResponse::Error { code, message } => {
            return Err(RpcClientError::Rpc { code, message }.into());
        }
        other => bail!(
            "unexpected RPC response to Stop: {}",
            ipc::response_kind(&other)
        ),
    }

    let wait_dur = Duration::from_millis(timeout_ms.max(1000));
    let deadline = Instant::now() + wait_dur;
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(CliExitError::error(format!(
                "timed out after {timeout_secs}s waiting for pool '{}' to stop",
                target.pool_name
            ))
            .into());
        }
        let step_ms = (deadline - now).as_millis().clamp(1, 250) as u64;
        let reply = match client.events(cursor, None, Some(step_ms)) {
            Ok(r) => r,
            Err(e) if e.is_disconnected() => {
                return Err(
                    verify_stop_disconnect(&run_dir, target.pool_guid, &target.pool_name).into(),
                );
            }
            Err(e) => return Err(e.into()),
        };
        cursor = Some(reply.latest_seq);
        for ev in reply.events {
            match ev.kind {
                EventKind::StopPhase { phase, detail } => {
                    on_phase(phase, &detail);
                    if phase == StopPhaseKind::Complete {
                        drop(client);
                        wait_for_pool_lock_release(
                            &pool_lock_path(&run_dir, target.pool_guid),
                            &target.pool_name,
                            deadline,
                        )?;
                        return Ok(DownOutcome::Stopped {
                            pool_name: target.pool_name,
                        });
                    }
                }
                EventKind::StopFailed { error } => {
                    return Err(CliExitError::error(error).into());
                }
                _ => {}
            }
        }
    }
}

// ---- `ferraid internal udev-link` ------------------------------------------

/// Pure read-only lookup (zero block-device IO): inspect
/// `<run_dir>/pools/*/ublk.json` and `meta.json` to map `ublkbN` (or
/// `/dev/ublkbN`) to `(pool_name, member_name)`.
pub fn udev_link_lookup(devname: &str, run_dir: &Path) -> Result<Option<(String, String)>> {
    let base = devname.strip_prefix("/dev/").unwrap_or(devname).trim();
    let Some(num_str) = base.strip_prefix("ublkb") else {
        return Ok(None);
    };
    let Ok(dev_id) = num_str.parse::<i32>() else {
        return Ok(None);
    };
    if dev_id < 0 {
        return Ok(None);
    }

    let live_entries = scan_runtime_pools(run_dir)?;
    for (dir, rmeta) in live_entries {
        let ublk_path = dir.join(ferraid_datapath::disk::pool_lock::UBLK_JSON_FILENAME);
        let Ok(Some(table)) = read_ublk_table(&ublk_path) else {
            continue;
        };
        if let Some(entry) = table.devices.iter().find(|d| d.dev_id == dev_id)
            && PoolName::parse(&rmeta.pool_name).is_ok()
            && PoolName::parse(&entry.label).is_ok()
        {
            return Ok(Some((rmeta.pool_name, entry.label.clone())));
        }
    }
    Ok(None)
}

/// CLI entrypoint for `ferraid internal udev-link <ublkbN>`.
pub fn cmd_udev_link(devname: &str, run_dir: Option<&Path>) -> Result<()> {
    let run_dir = resolve_run_dir(run_dir);
    if let Some((pool, member)) = udev_link_lookup(devname, &run_dir)? {
        println!("ID_FERRAID_POOL={pool}");
        println!("ID_FERRAID_MEMBER={member}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{check_vdev_holders_conflict, format_systemctl_start_error};
    use ferraid_core::meta::{Guid, PoolGuid};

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
        let missing =
            format_systemctl_start_error(&unit, "tank", pool_guid, Some(5), "exit status: 5");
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

        let generic =
            format_systemctl_start_error(&unit, "tank", pool_guid, Some(1), "exit status: 1");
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
}
