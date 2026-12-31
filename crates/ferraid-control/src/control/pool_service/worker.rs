//! Per-pool daemon worker runtime (`PoolService`), boot recovery progress
//! formatting, RAII lifecycle guards, and post-ready `ublk` late-attach loop.

use std::ops::Deref;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::array::status::{OpUnit, Progress};
use ferraid_core::array::{DiskHealth, OpKind, RecoveryReport};
use ferraid_core::meta::{ArrayMeta, Guid, MemberRole, MemberState, PoolGuid, PoolName};
use ferraid_proto::rpc::{PROTOCOL_VERSION, StopPhaseKind};
use ferraid_proto::status::{EventKind, LiveJobSnapshot, OpProgress, Severity, WindowedRate};

use crate::control::ipc;
use crate::control::systemd::{sd_notify_ready, sd_notify_status, sd_notify_stopping};
use ferraid_datapath::coordinator::{self, BootWaitEvent, StartOptions};
use ferraid_datapath::disk::fs_atomic::mon_group_gid;
use ferraid_datapath::disk::host_config::{
    lookup_host_pool, matches_pool_selector, resolve_host_config_dir,
};
use ferraid_datapath::disk::pool_lock::{
    PoolLockGuard, RuntimeMeta, admin_sock_path, meta_json_path, mon_sock_path, pool_lock_path,
    remove_runtime_meta, resolve_run_dir, ublk_json_path, write_runtime_meta,
};
use ferraid_datapath::disk::select::{PoolSelectError, classify_pool_locality};
use ferraid_datapath::ublk::array_target::{self, UblkRecoveryContext};

use super::discovery::{discover_all_pools, match_pool_in_list};
use super::ipc_handler::PoolIpcHandler;
use super::signal::{SignalHandlerGuard, drain_signal_wake_fd, signalled};
use super::watchdog::{WatchdogGuard, watchdog_probe_interval};
use super::{
    PoolService, PoolServiceConfig, RecoveryProgressTick, check_local_pool_locality,
    default_by_ferraid_dir,
};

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

fn format_attached_vdev_line(v: &array_target::VdevInfo, suffix: &str) -> String {
    match &v.symlink_path {
        Some(sym) => format!(
            "  {} -> {} ({}, {} bytes){suffix}",
            v.label,
            v.bdev_path.display(),
            sym.display(),
            v.size_bytes
        ),
        None => format!(
            "  {} -> {} ({} bytes){suffix}",
            v.label,
            v.bdev_path.display(),
            v.size_bytes
        ),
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

fn abort_boot(boot: coordinator::CoordinatorBoot) {
    boot.handle.shutdown();
    match boot.join.join() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => log::error!("coordinator exited with error: {e:#}"),
        Err(_) => log::error!("coordinator panicked"),
    }
}

/// RAII guard ensuring a spawned [`coordinator::CoordinatorBoot`] is shut down
/// and joined on any early error return before handing off ownership to
/// `attach_or_recover_vdevs` or `stop_during_boot`.
struct BootAbortGuard(Option<coordinator::CoordinatorBoot>);

impl BootAbortGuard {
    fn new(boot: coordinator::CoordinatorBoot) -> Self {
        Self(Some(boot))
    }

    fn into_inner(mut self) -> coordinator::CoordinatorBoot {
        self.0.take().expect("BootAbortGuard already disarmed")
    }
}

impl Deref for BootAbortGuard {
    type Target = coordinator::CoordinatorBoot;

    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("BootAbortGuard already disarmed")
    }
}

impl Drop for BootAbortGuard {
    fn drop(&mut self) {
        if let Some(boot) = self.0.take() {
            abort_boot(boot);
        }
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

        // 4. Boot coordinator (opens member devices exclusively and begins
        //    crash/initial parity recovery asynchronously). Declared after
        //    `lifecycle` so any early `?` / `bail!` shuts down and joins the
        //    coordinator thread strictly before `lifecycle` tears down.
        let boot = BootAbortGuard::new(coordinator::spawn_with_options(start_opts)?);

        // Post-open verification under `pool.lock` + `UringDev` exclusive `flock`s:
        // reject any GUID drift or foreign-pool substitution.
        if boot.meta.array_guid.as_guid() != locked_guid {
            bail!(
                "assembled pool GUID {} does not match pre-locked pool GUID {}; \
                 aborting after device change",
                boot.meta.array_guid.short_hex(),
                locked_guid.short_hex()
            );
        }
        check_local_pool_locality(
            classify_pool_locality(boot.meta.array_guid.as_guid(), Some(&host_dir)),
            &boot.meta.array_name,
            boot.meta.array_guid.as_guid(),
        )?;
        if !matches_pool_selector(
            &query,
            &boot.meta.array_name,
            &boot.meta.array_guid.as_guid(),
        ) {
            bail!(
                "the given devices belong to pool '{}', not '{query}'",
                boot.meta.array_name
            );
        }
        PoolName::parse(&boot.meta.array_name).context("invalid pool name in assembled config")?;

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
        write_runtime_meta(&meta_path, &rmeta)?;
        lifecycle.meta_path = Some(meta_path);

        let signal_guard = SignalHandlerGuard::install()?;
        let wake_fd = signal_guard.wake_fd();
        lifecycle.signal_guard = Some(signal_guard);

        let stop_requested = Arc::new(AtomicBool::new(false));
        let server = ipc::serve(
            &admin_sock,
            Some((&mon_sock, mon_group_gid())),
            PoolIpcHandler {
                coord: boot.handle.clone(),
                peek: boot.peek.clone(),
                stop_requested: Arc::clone(&stop_requested),
                stopping: Arc::clone(&stopping),
            },
        )?;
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
                return stop_during_boot(boot.into_inner(), &stopping, lifecycle, &mut on_progress);
            }
            match boot.waiter.wait_timeout_or_wake(poll_interval, wake_fd) {
                BootWaitEvent::Ready(Ok(outcome)) => break outcome,
                BootWaitEvent::Ready(Err(e)) => return Err(e),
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
            return stop_during_boot(boot.into_inner(), &stopping, lifecycle, &mut on_progress);
        }

        on_progress(RecoveryProgressTick::Finished);

        // 8. STRICTLY AFTER recovery completes: attach or seamlessly recover
        //    (`UBLK_F_USER_RECOVERY`) ublk vdevs, persist atomic `ublk.json`,
        //    and create `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
        let recovery_ctx = UblkRecoveryContext {
            ublk_json_path: Some(ublk_path),
            symlink_base_dir: effective_by_ferraid,
        };
        let mut handle =
            array_target::attach_or_recover_vdevs(boot.into_inner(), outcome, Some(recovery_ctx))?;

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
            println!("{}", format_attached_vdev_line(v, ""));
        }
        {
            let snap = handle.coord().peek().snapshot();
            for m in &snap.status.members {
                let detail = match m.role {
                    MemberRole::Data
                        if m.state == MemberState::Clearing
                            || matches!(
                                m.health,
                                DiskHealth::Clearing | DiskHealth::ClearingFailed
                            ) =>
                    {
                        if m.health == DiskHealth::ClearingFailed {
                            "(clearing failed; withheld from ublk — run offline `ferraid disk remove`)"
                        } else {
                            "(clearing online; ublk device withheld until clearing completes)"
                        }
                    }
                    MemberRole::Parity => "(parity, daemon-internal)",
                    MemberRole::Data => continue,
                };
                let at = if m.dev_path.is_empty() {
                    String::new()
                } else {
                    format!(" at {}", m.dev_path)
                };
                println!("  {} -> {detail}{at}", m.label());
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
                    println!(
                        "{}",
                        format_attached_vdev_line(&handle.vdevs()[idx], " [late-attached]")
                    );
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
