//! Per-pool worker lifecycle (`PoolService`), `udev-link` helper, unified pool
//! target resolution, and structured CLI exit-code classification.
//!
//! Runtime isolation & crash-survival contracts:
//! - **Storage vs. observability split:** `ferraid-coord` (single-threaded
//!   `io_uring` storage engine) publishes immutable [`CoreSnapshot`]s,
//!   lock-free `AtomicDiskTelemetry` / `AtomicIoClassHist` handles, and a
//!   bounded event ring (`CAP = 256`) into [`PeekHandle`]. `PoolIpcHandler`
//!   answers read-only observability RPCs (`Status`, stateless long-poll
//!   `Events`) directly from [`PeekHandle`] + on-demand `/proc/self/mountinfo`
//!   reads while routing mutations and watchdog liveness probes to
//!   `ferraid-coord`.
//! - **Meaningful systemd watchdog (`ferraid-watchdog`):** When systemd
//!   supervision is active (`$NOTIFY_SOCKET` + `$WATCHDOG_USEC > 0`),
//!   `WatchdogGuard` sends a lightweight `CoordMsg::Heartbeat` through
//!   `ferraid-coord`'s mailbox every `WATCHDOG_USEC / 3` and emits `WATCHDOG=1`
//!   ONLY on a clean reply. If the storage loop wedges, `WATCHDOG=1` is
//!   withheld so systemd aborts and restarts the worker.
//! - **Crash-surviving ublk reattach (`UBLK_F_USER_RECOVERY`):** On worker
//!   restart, dirty-region crash recovery ALWAYS runs to completion BEFORE
//!   reattaching quiesced `/dev/ublkb*` devices recorded in `ublk.json`
//!   (`UBLK_F_USER_RECOVERY | UBLK_F_USER_RECOVERY_REISSUE`), so mounted
//!   guest filesystems survive worker crashes without losing consistency.
//!   `READY=1` is sent strictly after recovery, vdev attach, and symlinks
//!   succeed.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::array::status::Progress;
use ferraid_core::array::{ExternalIntentErrorPolicy, OpKind};
use ferraid_core::meta::{ArrayMeta, Guid, MetadataMode, ParityScheme};
use ferraid_proto::rpc::{
    ArrayLiveTotals, ConflictReason, DiskLiveRates, DiskOsSnapshot, PROTOCOL_VERSION, RpcErrorCode,
    RpcRequest, RpcResponse, StatusInfo, StopPhaseKind, VdevMount, VdevStatus,
};
use ferraid_proto::status::{EventKind, Severity};

use crate::admin::pool_create::build_mirror_list;
use crate::control::ipc::{self, HandlerAction, IpcHandler, SocketRole};
use crate::control::systemd::{
    NOTIFY_SOCKET_ENV, sd_notify, sd_notify_ready, sd_notify_status, sd_notify_watchdog,
};
use ferraid_datapath::coordinator::{
    self, CoordHandle, CoordRpcError, ExecuteOutcome, PeekHandle, StartOptions,
};
use ferraid_datapath::disk::discovery::identity_bind::BindPolicy;
use ferraid_datapath::disk::discovery::{self, PoolLocality, ScanDirs, classify_pool_locality};
use ferraid_datapath::disk::fs_atomic::mon_group_gid;
use ferraid_datapath::disk::host_config::{
    find_host_pool, host_pools_dir, matches_pool_selector, scan_host_configs, store_for_pool,
};
use ferraid_datapath::disk::mountinfo;
use ferraid_datapath::disk::pool_lock::{
    ADMIN_SOCK_FILENAME, BootStartHints, DEFAULT_BY_FERRAID_DIR, MON_SOCK_FILENAME, PoolLockGuard,
    PoolLockedError, RuntimeMeta, admin_sock_path, consume_boot_start_hints, meta_json_path,
    mon_sock_path, pool_lock_path, pool_run_dir, read_ublk_table, remove_boot_start_hints,
    remove_pool_symlinks, remove_runtime_meta, remove_ublk_table, resolve_run_dir,
    scan_runtime_pools, start_opts_json_path, ublk_json_path, validate_safe_name,
    write_boot_start_hints, write_runtime_meta,
};
use ferraid_datapath::ublk::array_target::{self, UblkRecoveryContext};

// ---- Structured CLI exit codes ---------------------------------------------

/// Exit code `0`: healthy / success.
pub const EXIT_OK: u8 = 0;
/// Exit code `1`: error / usage / permission denied / not found.
pub const EXIT_ERR: u8 = 1;
/// Exit code `2`: needs operator attention (`status`).
pub const EXIT_ATTENTION: u8 = 2;
/// Exit code `3`: busy / conflict (mounted vdevs, flock held, stale plan,
/// unimported foreign pool, unverified nonraid R/W).
pub const EXIT_CONFLICT: u8 = 3;

/// Typed CLI error carrying an exact exit code and optional structured
/// [`ConflictReason`].
#[derive(Debug, Clone)]
pub struct CliExitError {
    pub code: u8,
    pub message: String,
    pub already_printed: bool,
    pub conflict: Option<ConflictReason>,
}

impl CliExitError {
    pub fn conflict(message: impl Into<String>, reason: Option<ConflictReason>) -> Self {
        Self {
            code: EXIT_CONFLICT,
            message: message.into(),
            already_printed: false,
            conflict: reason,
        }
    }

    pub fn conflict_printed(message: impl Into<String>, reason: Option<ConflictReason>) -> Self {
        Self {
            code: EXIT_CONFLICT,
            message: message.into(),
            already_printed: true,
            conflict: reason,
        }
    }

    pub fn error(message: impl Into<String>) -> Self {
        Self {
            code: EXIT_ERR,
            message: message.into(),
            already_printed: false,
            conflict: None,
        }
    }

    pub fn error_printed(message: impl Into<String>) -> Self {
        Self {
            code: EXIT_ERR,
            message: message.into(),
            already_printed: true,
            conflict: None,
        }
    }
}

impl fmt::Display for CliExitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CliExitError {}

/// Classify any [`anyhow::Error`] into `(exit_code, already_printed)` (`3` for
/// `PoolLockedError`, flock contention, mounted vdevs, stale plans, unimported
/// foreign pools, and unverified nonraid R/W).
pub fn classify_error_exit(err: &anyhow::Error) -> (u8, bool) {
    if let Some(exit) = err.downcast_ref::<CliExitError>() {
        return (exit.code, exit.already_printed);
    }
    if err.downcast_ref::<PoolLockedError>().is_some() {
        return (EXIT_CONFLICT, false);
    }
    let full = format!("{err:#}");
    let lower = full.to_ascii_lowercase();
    if lower.contains("flock contention")
        || lower.contains("already locked")
        || lower.contains("locked by another running ferraid")
        || lower.contains("already being served by a running daemon")
        || lower.contains("is currently running")
        || lower.contains("foreign pool")
        || lower.contains("foreign (not imported)")
        || lower.contains("unverified nonraid")
        || lower.contains("stale plan")
    {
        return (EXIT_CONFLICT, false);
    }
    (EXIT_ERR, false)
}

// ---- Signal handling -------------------------------------------------------

static SIGNAL_COUNT: AtomicUsize = AtomicUsize::new(0);
static SIGNAL_WAKE_FD: AtomicI32 = AtomicI32::new(-1);
const FORCE_QUIT_AFTER: usize = 3;

pub fn reset_signal_counter() {
    SIGNAL_COUNT.store(0, Ordering::SeqCst);
}

pub fn signalled() -> bool {
    SIGNAL_COUNT.load(Ordering::Relaxed) > 0
}

fn wake_signal_loop() {
    let fd = SIGNAL_WAKE_FD.load(Ordering::Acquire);
    if fd >= 0 {
        let val: u64 = 1;
        // Safety: `fd` is a live `EFD_NONBLOCK` eventfd owned by `WakeFdGuard`;
        // 8-byte `write` on eventfd is async-signal-safe on Linux.
        unsafe {
            let _ = libc::write(fd, (&raw const val).cast::<libc::c_void>(), 8);
        }
    }
}

struct WakeFdGuard(i32);

impl WakeFdGuard {
    fn new() -> Result<Self> {
        // Safety: standard Linux `eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)`.
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        ensure!(
            fd >= 0,
            "create signal wake eventfd: {}",
            std::io::Error::last_os_error()
        );
        SIGNAL_WAKE_FD.store(fd, Ordering::Release);
        Ok(Self(fd))
    }

    fn fd(&self) -> i32 {
        self.0
    }
}

impl Drop for WakeFdGuard {
    fn drop(&mut self) {
        SIGNAL_WAKE_FD.store(-1, Ordering::Release);
        // Safety: `self.0` was created by `eventfd` and not yet closed.
        unsafe {
            let _ = libc::close(self.0);
        }
    }
}

fn wait_for_stop_signal(stop_requested: &AtomicBool, wake_fd: &WakeFdGuard) {
    while !signalled() && !stop_requested.load(Ordering::Acquire) {
        let mut pfd = libc::pollfd {
            fd: wake_fd.fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // Safety: single stack `pollfd`, infinite wait until eventfd readable or signal.
        let rc = unsafe { libc::poll(&mut pfd, 1, -1) };
        if rc > 0 && (pfd.revents & libc::POLLIN) != 0 {
            let mut buf = 0u64;
            // Safety: `wake_fd` is non-blocking; drain counter before checking predicates.
            unsafe {
                let _ = libc::read(wake_fd.fd(), (&raw mut buf).cast::<libc::c_void>(), 8);
            }
        }
    }
}

extern "C" fn on_signal(_sig: libc::c_int) {
    let n = SIGNAL_COUNT.fetch_add(1, Ordering::SeqCst) + 1;
    let msg: &[u8] = if n == 1 {
        b"\nreceived signal; stopping cleanly (press Ctrl-C again to force-quit)...\n"
    } else if n < FORCE_QUIT_AFTER {
        b"\nstill stopping; press Ctrl-C again to force-quit (dirty regions recover on the next start)...\n"
    } else {
        b"\nforce-quitting (recovery resumes on the next start)\n"
    };
    unsafe {
        libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len());
    }
    wake_signal_loop();
    if n >= FORCE_QUIT_AFTER {
        unsafe {
            libc::_exit(130);
        }
    }
}

fn install_signal_handlers() {
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }
}

// ---- Unified Pool Discovery & Target Resolution ----------------------------

/// Combined live / stopped / foreign pool descriptor used by CLI target
/// resolution, `status --all`, `pool list`, and `tui`.
#[derive(Debug, Clone)]
pub struct KnownPool {
    pub pool_guid: Guid,
    pub pool_name: String,
    pub is_live: bool,
    pub runtime_meta: Option<RuntimeMeta>,
    pub admin_sock: PathBuf,
    pub mon_sock: PathBuf,
    pub meta: Option<ArrayMeta>,
    pub config_seqno: u64,
    pub locality: PoolLocality,
    pub member_paths: BTreeMap<Guid, String>,
    pub raw_anchor_count: usize,
    pub config_redundancy_warning: Option<String>,
}

/// Check if a pool socket answers `RpcRequest::Ping` with `RpcResponse::Pong`.
pub fn socket_answers_ping(sock: &Path) -> bool {
    matches!(
        ipc::request_timeout(sock, &RpcRequest::Ping, Some(Duration::from_millis(500))),
        Ok(RpcResponse::Pong)
    )
}

/// Check if a pool answers `RpcRequest::Ping` via either `admin.sock` or
/// `mon.sock` (`IpcClient::connect_read_only`).
pub fn socket_answers_ping_read_only(admin_sock: &Path, mon_sock: &Path) -> bool {
    matches!(
        ipc::request_read_only_timeout(
            admin_sock,
            mon_sock,
            &RpcRequest::Ping,
            Some(Duration::from_millis(500)),
        ),
        Ok(RpcResponse::Pong)
    )
}

/// Discover all local pools (live `<run_dir>/pools/*/meta.json` + local stopped
/// `<var_dir>/pools/*/config.json`), merged by `pool_guid`. Strictly read-only
/// (zero block-device IO).
pub fn discover_local_pools(run_dir: &Path, host_config_dir: Option<&Path>) -> Vec<KnownPool> {
    let mut by_guid: BTreeMap<Guid, KnownPool> = BTreeMap::new();
    let host_base = host_pools_dir(host_config_dir);

    // 1. Local stopped / registered host configs (`/var/lib/ferraid/pools/*/config.json`).
    for (_path, env) in scan_host_configs(&host_base) {
        let guid = env.meta.array_guid;
        let redundancy_warning = if env.meta.metadata_mode == MetadataMode::External {
            store_for_pool(host_config_dir, guid, &[])
                .ok()
                .and_then(|s| s.check_external_redundancy())
        } else {
            None
        };
        let admin_sock = admin_sock_path(run_dir, guid);
        let mon_sock = mon_sock_path(run_dir, guid);
        by_guid.insert(
            guid,
            KnownPool {
                pool_guid: guid,
                pool_name: env.meta.array_name.clone(),
                is_live: false,
                runtime_meta: None,
                admin_sock,
                mon_sock,
                meta: Some(env.meta),
                config_seqno: env.seqno,
                locality: PoolLocality::Local,
                member_paths: BTreeMap::new(),
                raw_anchor_count: 0,
                config_redundancy_warning: redundancy_warning,
            },
        );
    }

    // 2. Runtime pool directories (`/run/ferraid/pools/*/meta.json`).
    if let Ok(live_entries) = scan_runtime_pools(run_dir) {
        for (dir, rmeta) in live_entries {
            let Ok(guid) = Guid::parse(&rmeta.pool_guid) else {
                continue;
            };
            let admin_sock = dir.join(ADMIN_SOCK_FILENAME);
            let mon_sock = dir.join(MON_SOCK_FILENAME);
            let is_live = socket_answers_ping_read_only(&admin_sock, &mon_sock);
            if let Some(existing) = by_guid.get_mut(&guid) {
                existing.is_live = is_live;
                existing.admin_sock = admin_sock;
                existing.mon_sock = mon_sock;
                if is_live {
                    existing.pool_name = rmeta.pool_name.clone();
                }
                existing.runtime_meta = Some(rmeta);
            } else if is_live {
                // Live unregistered pool running in this run_dir.
                by_guid.insert(
                    guid,
                    KnownPool {
                        pool_guid: guid,
                        pool_name: rmeta.pool_name.clone(),
                        is_live: true,
                        runtime_meta: Some(rmeta),
                        admin_sock,
                        mon_sock,
                        meta: None,
                        config_seqno: 0,
                        locality: PoolLocality::Local,
                        member_paths: BTreeMap::new(),
                        raw_anchor_count: 0,
                        config_redundancy_warning: None,
                    },
                );
            }
        }
    }

    let mut list: Vec<KnownPool> = by_guid.into_values().collect();
    list.sort_by(|a, b| {
        a.pool_name
            .cmp(&b.pool_name)
            .then_with(|| a.pool_guid.0.cmp(&b.pool_guid.0))
    });
    list
}

/// Discover live, stopped local, and (when `scan_dir` is provided or readable as
/// root) on-disk foreign pools. Strictly read-only.
pub fn discover_all_pools(
    run_dir: &Path,
    host_config_dir: Option<&Path>,
    scan_dir: Option<&Path>,
    include_device_scan: bool,
) -> Result<Vec<KnownPool>> {
    let host_base = host_pools_dir(host_config_dir);
    let mut pools: BTreeMap<Guid, KnownPool> = BTreeMap::new();

    for kp in discover_local_pools(run_dir, host_config_dir) {
        pools.insert(kp.pool_guid, kp);
    }

    let explicit_scan = scan_dir.is_some();
    let dir = scan_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(discovery::DEFAULT_SCAN_DIR));

    if (include_device_scan || explicit_scan) && dir.is_dir() {
        let groups = match discovery::scan_groups(&dir) {
            Ok(g) => g,
            Err(_) if !explicit_scan => BTreeMap::new(),
            Err(e) => return Err(e),
        };
        for (guid, group) in groups {
            let entry = pools.entry(guid).or_insert_with(|| KnownPool {
                pool_guid: guid,
                pool_name: String::new(),
                is_live: false,
                runtime_meta: None,
                admin_sock: admin_sock_path(run_dir, guid),
                mon_sock: mon_sock_path(run_dir, guid),
                meta: None,
                config_seqno: 0,
                locality: classify_pool_locality(guid, &host_base),
                member_paths: BTreeMap::new(),
                raw_anchor_count: 0,
                config_redundancy_warning: None,
            });
            entry.raw_anchor_count += group.members.len();
            for (p, a) in group.members {
                entry
                    .member_paths
                    .insert(a.disk_guid, p.display().to_string());
            }
            if let Some(meta) = group.meta
                && (entry.meta.is_none() || group.seqno > entry.config_seqno)
            {
                entry.config_seqno = group.seqno;
                if entry.pool_name.is_empty() || !entry.is_live {
                    entry.pool_name = meta.array_name.clone();
                }
                entry.meta = Some(meta);
            }
        }
    }

    let mut list: Vec<KnownPool> = pools.into_values().collect();
    list.sort_by(|a, b| {
        a.pool_name
            .cmp(&b.pool_name)
            .then_with(|| a.pool_guid.0.cmp(&b.pool_guid.0))
    });
    Ok(list)
}

/// Pure pool target matcher:
/// - Exact `pool_name` match OR exact full GUID hex OR unique `>= 4`-char hex
///   GUID prefix.
/// - Single-pool auto-selection when `query.is_none()` ONLY if
///   `allow_auto_single == true`.
/// - Ambiguous prefixes fail with a clear candidate listing.
pub fn match_pool_in_list<'a>(
    pools: &'a [KnownPool],
    query: Option<&str>,
    allow_auto_single: bool,
) -> Result<&'a KnownPool> {
    match query {
        None => {
            if !allow_auto_single {
                bail!("pool name or GUID prefix is required for this command");
            }
            match pools.len() {
                0 => bail!("no local ferraid pools found"),
                1 => Ok(&pools[0]),
                _ => {
                    let names: Vec<String> = pools
                        .iter()
                        .map(|p| {
                            format!(
                                "{} ({})",
                                p.pool_name,
                                &p.pool_guid.to_hex()[..8.min(p.pool_guid.to_hex().len())]
                            )
                        })
                        .collect();
                    bail!(
                        "multiple pools found ({}); specify <pool> explicitly",
                        names.join(", ")
                    );
                }
            }
        }
        Some(q) => {
            let trimmed = q.trim();
            ensure!(
                !trimmed.is_empty(),
                "pool name or GUID prefix must not be empty"
            );

            // 1. Exact pool name match.
            let exact_name: Vec<&KnownPool> =
                pools.iter().filter(|p| p.pool_name == trimmed).collect();
            if exact_name.len() == 1 {
                return Ok(exact_name[0]);
            }
            if exact_name.len() > 1 {
                let cands: Vec<String> = exact_name
                    .iter()
                    .map(|p| format!("{} ({})", p.pool_name, &p.pool_guid.to_hex()[..12]))
                    .collect();
                bail!(
                    "multiple pools named '{trimmed}': {}; disambiguate by GUID prefix",
                    cands.join(", ")
                );
            }

            // 2. Exact full GUID or unique >=4-char hex GUID prefix match.
            let selector_matches: Vec<&KnownPool> = pools
                .iter()
                .filter(|p| matches_pool_selector(trimmed, "", &p.pool_guid))
                .collect();
            match selector_matches.len() {
                1 => return Ok(selector_matches[0]),
                n if n > 1 => {
                    let cands: Vec<String> = selector_matches
                        .iter()
                        .map(|p| format!("{} ({})", p.pool_name, &p.pool_guid.to_hex()[..12]))
                        .collect();
                    bail!(
                        "ambiguous pool GUID prefix '{trimmed}' matches {n} pools: {}",
                        cands.join(", ")
                    );
                }
                _ => {}
            }

            bail!("pool '{trimmed}' not found");
        }
    }
}

/// Resolve a local pool target (live or stopped) from `run_dir` +
/// `host_config_dir`.
pub fn resolve_local_pool(
    query: Option<&str>,
    allow_auto_single: bool,
    run_dir: &Path,
    host_config_dir: Option<&Path>,
) -> Result<KnownPool> {
    let pools = discover_local_pools(run_dir, host_config_dir);
    Ok(match_pool_in_list(&pools, query, allow_auto_single)?.clone())
}

/// Resolve a live running pool's control sockets (`<run_dir>/pools/<guid>/{admin,mon}.sock`).
pub fn resolve_live_pool(
    query: Option<&str>,
    allow_auto_single: bool,
    run_dir: &Path,
    host_config_dir: Option<&Path>,
) -> Result<KnownPool> {
    let pools = discover_local_pools(run_dir, host_config_dir);
    let live_only: Vec<KnownPool> = pools.iter().filter(|p| p.is_live).cloned().collect();
    if query.is_none() && allow_auto_single {
        if live_only.len() == 1 && pools.len() == 1 {
            return Ok(live_only.into_iter().next().unwrap());
        }
        let target = match_pool_in_list(&pools, None, true)?.clone();
        ensure!(
            target.is_live,
            "pool '{}' is not running (run `ferraid up {}` first)",
            target.pool_name,
            target.pool_name
        );
        return Ok(target);
    }

    let target = match_pool_in_list(&pools, query, allow_auto_single)?.clone();
    ensure!(
        target.is_live,
        "pool '{}' is not running (run `ferraid up {}` first)",
        target.pool_name,
        target.pool_name
    );
    Ok(target)
}

// ---- PoolService (shared by `ferraid serve` and `ferraid up --foreground`) --

/// Configuration for [`PoolService::run`].
#[derive(Debug, Clone)]
pub struct PoolServiceConfig {
    pub pool: String,
    pub run_dir: Option<PathBuf>,
    pub host_config_dir: Option<PathBuf>,
    pub by_ferraid_dir: Option<PathBuf>,
    pub devices: Vec<PathBuf>,
    pub scan_dir: Option<PathBuf>,
    pub intent_log_dir: Option<PathBuf>,
    pub allow_degraded: bool,
    pub read_only: bool,
    pub allow_grown_disk: bool,
    pub config_backups: Vec<PathBuf>,
    pub external_intent_policy: ExternalIntentErrorPolicy,
}

impl PoolServiceConfig {
    pub fn for_pool(pool: impl Into<String>) -> Self {
        Self {
            pool: pool.into(),
            run_dir: None,
            host_config_dir: None,
            by_ferraid_dir: None,
            devices: Vec::new(),
            scan_dir: None,
            intent_log_dir: None,
            allow_degraded: false,
            read_only: false,
            allow_grown_disk: false,
            config_backups: Vec::new(),
            external_intent_policy: ExternalIntentErrorPolicy::DegradeIntent,
        }
    }

    /// Snapshot all forwarded `up -> serve` options into a [`BootStartHints`]
    /// payload for `start_opts.json`.
    pub fn boot_start_hints(&self) -> BootStartHints {
        BootStartHints {
            allow_degraded: self.allow_degraded,
            read_only: self.read_only,
            devices: self.devices.clone(),
            scan_dir: self.scan_dir.clone(),
            intent_log_dir: self.intent_log_dir.clone(),
            intent_error_policy: match self.external_intent_policy {
                ExternalIntentErrorPolicy::DegradeIntent => None,
                ExternalIntentErrorPolicy::FailClosed => {
                    Some(ExternalIntentErrorPolicy::FailClosed)
                }
            },
            config_backups: self.config_backups.clone(),
            by_ferraid_dir: self.by_ferraid_dir.clone(),
            allow_grown_disk: self.allow_grown_disk,
        }
    }
}

const RECENT_EVENTS_COUNT: usize = 10;

fn live_mounts_for_bdev(bdev_path: &str) -> Vec<VdevMount> {
    if bdev_path.is_empty() {
        return Vec::new();
    }
    mountinfo::mounts_for_bdev(Path::new(bdev_path))
        .unwrap_or_default()
        .into_iter()
        .map(|m| VdevMount {
            mountpoint: m.mountpoint,
            fstype: m.fstype,
            read_only: m.read_only,
            source: m.source,
        })
        .collect()
}

/// Assemble a full Protocol v2 [`StatusInfo`] directly from [`PeekHandle`],
/// lock-free [`AtomicDiskTelemetry`] / [`AtomicIoClassHist`], and on-demand
/// `/proc/self/mountinfo` lookups.
pub fn build_status_info(peek: &PeekHandle) -> StatusInfo {
    let now = Instant::now();
    let snap = peek.snapshot();
    let uptime = now.saturating_duration_since(snap.started_at);
    let uptime_secs = uptime.as_secs();
    let uptime_ms = u64::try_from(uptime.as_millis()).unwrap_or(u64::MAX);

    let disk_os: Vec<DiskOsSnapshot> = snap
        .disk_telemetry
        .iter()
        .map(|telem| telem.snapshot(now))
        .collect();

    let vdevs: Vec<VdevStatus> = snap
        .vdevs
        .iter()
        .map(|v| {
            let hists = v.guest_telemetry.snapshot();
            VdevStatus {
                name: v.name.clone(),
                dev_id: v.dev_id,
                bdev_path: v.bdev_path.clone(),
                symlink_path: v.symlink_path.clone(),
                size_bytes: v.size_bytes,
                mounts: live_mounts_for_bdev(&v.bdev_path),
                guest_lat: hists.combined(),
                guest_read_lat: hists.read,
                guest_write_lat: hists.write,
                guest_rates: DiskLiveRates::default(),
            }
        })
        .collect();

    StatusInfo {
        version: env!("CARGO_PKG_VERSION").to_string(),
        pid: std::process::id(),
        boot_id: snap.boot_id,
        uptime_secs,
        uptime_ms,
        status: snap.status.clone(),
        array_totals: ArrayLiveTotals::default(),
        disk_os,
        vdevs,
        recent_events: peek.recent_events(RECENT_EVENTS_COUNT),
    }
}

fn map_coord_rpc_err(err: CoordRpcError) -> RpcResponse {
    match err {
        CoordRpcError::Conflict(reason) => RpcResponse::Conflict(reason),
        CoordRpcError::Error { code, message } => RpcResponse::Error { code, message },
    }
}

/// Control-socket RPC dispatcher serving read-only `Status`/`Events` directly
/// from [`PeekHandle`] and routing mutations to `ferraid-coord`.
struct PoolIpcHandler {
    coord: CoordHandle,
    peek: PeekHandle,
    stop_requested: Arc<AtomicBool>,
    stopping: Arc<AtomicBool>,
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
            RpcRequest::Stop { force, .. } => {
                if !force && !self.stopping.load(Ordering::Acquire) {
                    let snap = self.peek.snapshot();
                    let mounted: Vec<(String, Vec<VdevMount>)> = snap
                        .vdevs
                        .iter()
                        .filter_map(|v| {
                            let mounts = live_mounts_for_bdev(&v.bdev_path);
                            (!mounts.is_empty()).then(|| (v.name.clone(), mounts))
                        })
                        .collect();
                    if !mounted.is_empty() {
                        return HandlerAction::Reply(RpcResponse::Conflict(
                            ConflictReason::MountedVdevs { vdevs: mounted },
                        ));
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
                    Ok(Ok(op)) => HandlerAction::Reply(RpcResponse::Accepted { job: Some(op) }),
                    Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                    Err(e) => HandlerAction::Reply(RpcResponse::Error {
                        code: RpcErrorCode::Internal,
                        message: format!("{e:#}"),
                    }),
                }
            }
            RpcRequest::JobControl { op, action } => match self.coord.job_control_rpc(op, action) {
                Ok(Ok(())) => HandlerAction::Reply(RpcResponse::Ok),
                Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
                    message: format!("{e:#}"),
                }),
            },
            RpcRequest::PreviewPlan { action } => match self.coord.preview_plan_rpc(action) {
                Ok(Ok(plan)) => HandlerAction::Reply(RpcResponse::Plan(plan)),
                Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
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
                    HandlerAction::Reply(RpcResponse::Accepted { job })
                }
                Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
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
    wake_fd: Option<WakeFdGuard>,
}

impl RuntimeLifecycleGuard {
    fn new(stopping: Arc<AtomicBool>) -> Self {
        Self {
            stopping,
            watchdog: None,
            server: None,
            meta_path: None,
            pool_lock: None,
            wake_fd: None,
        }
    }

    fn disarm_and_finish(mut self) -> Result<()> {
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
        drop(self.wake_fd.take());
        srv_res
    }
}

impl Drop for RuntimeLifecycleGuard {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Release);
        if let Some(w) = self.watchdog.take() {
            w.stop();
        }
        if let Some(srv) = self.server.take() {
            let _ = srv.shutdown();
        }
        if let Some(meta_path) = self.meta_path.take() {
            let _ = remove_runtime_meta(&meta_path);
        }
        drop(self.pool_lock.take());
        drop(self.wake_fd.take());
    }
}

/// Meaningful systemd watchdog thread (`ferraid-watchdog`).
///
/// Rather than blindly ticking, this thread wakes every `interval`
/// (`$WATCHDOG_USEC / 3`, clamped to `100ms..=10s`), submits a lightweight
/// `CoordMsg::Heartbeat` probe through the coordinator mailbox
/// (`CoordHandle::heartbeat`), and sends `WATCHDOG=1` (`sd_notify_watchdog()`)
/// ONLY when the coordinator replies cleanly within the probe timeout.
///
/// If the coordinator thread wedges or stops draining its mailbox, the probe
/// fails and `WATCHDOG=1` is withheld so systemd delivers `SIGABRT` and
/// triggers clean `UBLK_F_USER_RECOVERY` restart. Spawned only when systemd
/// watchdog supervision is enabled (`NOTIFY_SOCKET` + `WATCHDOG_USEC > 0` +
/// matching/unset `WATCHDOG_PID`).
struct WatchdogGuard {
    stop: Arc<(Mutex<bool>, Condvar)>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl WatchdogGuard {
    fn spawn(coord: CoordHandle, interval: Duration) -> Self {
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let stop_bg = Arc::clone(&stop);
        let probe_timeout = interval.min(Duration::from_secs(5));
        let join = std::thread::Builder::new()
            .name("ferraid-watchdog".into())
            .spawn(move || {
                let (lock, cv) = &*stop_bg;
                loop {
                    {
                        let guard = lock.lock().unwrap();
                        if *guard {
                            break;
                        }
                        let (guard, _) = cv.wait_timeout(guard, interval).unwrap();
                        if *guard {
                            break;
                        }
                    }
                    match coord.heartbeat(probe_timeout) {
                        Ok(()) => {
                            if let Err(e) = sd_notify_watchdog() {
                                log::warn!("sd_notify WATCHDOG=1 failed: {e:#}");
                            }
                        }
                        Err(e) => {
                            log::error!(
                                "coordinator heartbeat probe failed (withholding WATCHDOG=1): {e:#}"
                            );
                        }
                    }
                }
            })
            .ok();
        Self { stop, join }
    }

    fn stop(mut self) {
        self.do_stop();
    }

    fn do_stop(&mut self) {
        let (lock, cv) = &*self.stop;
        {
            let mut stopped = lock.lock().unwrap();
            *stopped = true;
            cv.notify_all();
        }
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for WatchdogGuard {
    fn drop(&mut self) {
        self.do_stop();
    }
}

/// Pure `sd_watchdog_enabled(3)` cadence resolver:
/// returns `Some(interval)` (`WATCHDOG_USEC / 3`, clamped to `100ms..=10s`)
/// ONLY when `$NOTIFY_SOCKET` is non-empty, `$WATCHDOG_USEC` parses to a
/// positive microsecond value, and `$WATCHDOG_PID` (if set) matches
/// `current_pid`. Returns `None` outside systemd watchdog supervision.
fn watchdog_probe_interval_from(
    notify_socket: Option<&OsStr>,
    watchdog_usec: Option<&str>,
    watchdog_pid: Option<&str>,
    current_pid: u32,
) -> Option<Duration> {
    if notify_socket.is_none_or(|s| s.is_empty()) {
        return None;
    }
    if let Some(pid_raw) = watchdog_pid.map(str::trim).filter(|s| !s.is_empty()) {
        let Ok(pid) = pid_raw.parse::<u32>() else {
            return None;
        };
        if pid != current_pid {
            return None;
        }
    }
    let usec = watchdog_usec?.trim().parse::<u64>().ok()?;
    if usec == 0 {
        return None;
    }
    let third_ms = (usec / 3000).clamp(100, 10_000);
    Some(Duration::from_millis(third_ms))
}

/// Determine watchdog probe cadence from `$NOTIFY_SOCKET`, `$WATCHDOG_USEC`,
/// and `$WATCHDOG_PID`. Returns `None` when systemd watchdog supervision is
/// not configured for this process.
fn watchdog_probe_interval() -> Option<Duration> {
    let notify_socket = std::env::var_os(NOTIFY_SOCKET_ENV);
    let watchdog_usec = std::env::var("WATCHDOG_USEC").ok();
    let watchdog_pid = std::env::var("WATCHDOG_PID").ok();
    watchdog_probe_interval_from(
        notify_socket.as_deref(),
        watchdog_usec.as_deref(),
        watchdog_pid.as_deref(),
        std::process::id(),
    )
}

fn default_by_ferraid_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    // Only use `/dev/disk/by-ferraid` when we are root (euid == 0).
    let is_root = unsafe { libc::geteuid() == 0 };
    if is_root {
        Some(PathBuf::from(DEFAULT_BY_FERRAID_DIR))
    } else {
        None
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

/// Merge one-shot `start_opts.json` boot hints (written by non-foreground
/// `ferraid up`) into `cfg`, removing the hint file atomically.
fn apply_boot_start_hints(run_dir: &Path, guid: Guid, cfg: &mut PoolServiceConfig) -> Result<bool> {
    let hint_path = start_opts_json_path(run_dir, guid);
    let Some(hint) = consume_boot_start_hints(&hint_path)? else {
        return Ok(false);
    };
    log::info!(
        "applied one-shot boot hints from {} (allow_degraded={}, read_only={})",
        hint_path.display(),
        hint.allow_degraded,
        hint.read_only,
    );
    cfg.allow_degraded |= hint.allow_degraded;
    cfg.read_only |= hint.read_only;
    if cfg.devices.is_empty() && !hint.devices.is_empty() {
        cfg.devices = hint.devices;
    }
    if cfg.scan_dir.is_none() {
        cfg.scan_dir = hint.scan_dir;
    }
    if cfg.intent_log_dir.is_none() {
        cfg.intent_log_dir = hint.intent_log_dir;
    }
    if let Some(policy) = hint.intent_error_policy
        && cfg.external_intent_policy == ExternalIntentErrorPolicy::DegradeIntent
    {
        cfg.external_intent_policy = policy;
    }
    for backup in hint.config_backups {
        if !cfg.config_backups.contains(&backup) {
            cfg.config_backups.push(backup);
        }
    }
    if cfg.by_ferraid_dir.is_none() {
        cfg.by_ferraid_dir = hint.by_ferraid_dir;
    }
    cfg.allow_grown_disk |= hint.allow_grown_disk;
    Ok(true)
}

/// Write `start_opts.json` whenever any forwarded start option is non-default,
/// or remove any stale `start_opts.json` otherwise, before invoking
/// `systemctl start ferraid@<guid>.service`.
fn sync_boot_start_hints(run_dir: &Path, guid: Guid, hints: &BootStartHints) -> Result<PathBuf> {
    let path = start_opts_json_path(run_dir, guid);
    if !hints.is_default() {
        write_boot_start_hints(&path, hints)?;
    } else {
        remove_boot_start_hints(&path)?;
    }
    Ok(path)
}

/// Recovery progress event emitted by [`PoolService::run_with_progress`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryProgressTick {
    /// Periodic recovery progress update (`region_size` in bytes + [`Progress`]).
    Progress {
        region_size: u64,
        progress: Progress,
    },
    /// Recovery finished or stopped cleanly; flush any terminal progress line.
    Finished,
}

/// Shared runtime runner powering both `ferraid serve <pool>` and
/// `ferraid up <pool> --foreground`.
pub struct PoolService;

impl PoolService {
    pub fn run(cfg: PoolServiceConfig) -> Result<()> {
        Self::run_with_progress(cfg, Duration::from_secs(2), |_| {})
    }

    pub fn run_with_progress<F>(
        mut cfg: PoolServiceConfig,
        poll_interval: Duration,
        mut on_progress: F,
    ) -> Result<()>
    where
        F: FnMut(RecoveryProgressTick),
    {
        let run_dir = resolve_run_dir(cfg.run_dir.as_deref());
        let host_base = host_pools_dir(cfg.host_config_dir.as_deref());
        let query = cfg.pool.trim().to_string();
        ensure!(
            !query.is_empty(),
            "pool name or GUID prefix must not be empty"
        );

        // 1. Pre-boot read-only resolution (exact name or unique >=4-char hex
        //    GUID prefix) from host configs or explicit/scanned devices.
        let host_envs = scan_host_configs(&host_base);
        let matched_host = find_host_pool(&host_envs, &query)?.cloned();

        let (mut devices, mut scan_dirs, probed_meta) = if !cfg.devices.is_empty() {
            let probed = discovery::probe_device_anchors(&cfg.devices);
            (cfg.devices.clone(), None, probed)
        } else if let Some(ref env) = matched_host {
            let sdirs = cfg.scan_dir.clone().map(|d| ScanDirs {
                by_id: Some(d),
                by_partuuid: None,
                by_parttypeuuid: None,
            });
            (
                Vec::new(),
                sdirs,
                Some((env.meta.array_guid, env.meta.clone())),
            )
        } else {
            // Try scanning explicit `--scan-dir` (or default) read-only.
            let dir = discovery::scan_dir_or_default(cfg.scan_dir.clone());
            let all_on_disk =
                discover_all_pools(&run_dir, cfg.host_config_dir.as_deref(), Some(&dir), true)?;
            if let Ok(found) = match_pool_in_list(&all_on_disk, Some(&query), false) {
                if found.locality == PoolLocality::Foreign {
                    let g = found.pool_guid;
                    return Err(CliExitError::conflict(
                        format!(
                            "pool '{}' ({}) is a foreign pool (not imported on this host); \
                             run `ferraid pool import {}` first",
                            found.pool_name,
                            &g.to_hex()[..12],
                            found.pool_name
                        ),
                        Some(ConflictReason::ForeignPoolNotImported { pool_guid: g }),
                    )
                    .into());
                }
                let located: Vec<PathBuf> =
                    found.member_paths.values().map(PathBuf::from).collect();
                let sdirs = cfg.scan_dir.clone().map(|d| ScanDirs {
                    by_id: Some(d),
                    by_partuuid: None,
                    by_parttypeuuid: None,
                });
                let probed = found.meta.clone().map(|m| (found.pool_guid, m));
                (located, sdirs, probed)
            } else {
                let located = discovery::locate_pool_devices(&query, &[], cfg.scan_dir.clone())?;
                let sdirs = cfg.scan_dir.clone().map(|d| ScanDirs {
                    by_id: Some(d),
                    by_partuuid: None,
                    by_parttypeuuid: None,
                });
                let probed = discovery::probe_device_anchors(&located);
                (located, sdirs, probed)
            }
        };

        // 2. Pre-flight safety gates BEFORE opening/modifying any disk:
        //    - Validate pool & member names (`validate_safe_name`)
        //    - Refuse `PoolLocality::Foreign` (exit 3)
        //    - Refuse unverified R/W `NonraidPq` pools (exit 3)
        let pre_meta: Option<&ArrayMeta> = matched_host
            .as_ref()
            .map(|e| &e.meta)
            .or_else(|| probed_meta.as_ref().map(|(_, m)| m));

        let known_guid: Option<Guid> = pre_meta
            .map(|m| m.array_guid)
            .or_else(|| Guid::parse(&query).ok());

        if let Some(meta) = pre_meta {
            if !matches_pool_selector(&query, &meta.array_name, &meta.array_guid) {
                bail!(
                    "the given devices belong to pool '{}' ({}), not '{query}'",
                    meta.array_name,
                    &meta.array_guid.to_hex()[..12]
                );
            }
            validate_safe_name(&meta.array_name).context("invalid pool name in config")?;
            for m in &meta.members {
                validate_safe_name(&m.name)
                    .with_context(|| format!("invalid member name '{}' in config", m.name))?;
            }
            if classify_pool_locality(meta.array_guid, &host_base) == PoolLocality::Foreign {
                let g = meta.array_guid;
                return Err(CliExitError::conflict(
                    format!(
                        "pool '{}' ({}) is a foreign pool (not imported on this host); \
                         run `ferraid pool import {}` first",
                        meta.array_name,
                        &g.to_hex()[..12],
                        meta.array_name
                    ),
                    Some(ConflictReason::ForeignPoolNotImported { pool_guid: g }),
                )
                .into());
            }
        }

        let stopping = Arc::new(AtomicBool::new(false));
        let mut lifecycle = RuntimeLifecycleGuard::new(Arc::clone(&stopping));

        // 3. Acquire `pool.lock` BEFORE opening/modifying disks (`EWOULDBLOCK`
        //    -> exit 3). Backing member devices hold their own long-lived
        //    exclusive `flock`s directly on the fds opened inside
        //    `coordinator::spawn_with_options`.
        if let Some(guid) = known_guid {
            let lock_path = pool_lock_path(&run_dir, guid);
            let pool_lock = PoolLockGuard::acquire(&lock_path).map_err(|e| {
                if let Some(locked) = e.downcast_ref::<PoolLockedError>() {
                    anyhow::Error::new(CliExitError::conflict(
                        locked.to_string(),
                        Some(ConflictReason::PoolLocked {
                            holder_pid: locked.holder_pid,
                        }),
                    ))
                } else {
                    e
                }
            })?;
            lifecycle.pool_lock = Some(pool_lock);
        }

        // Consume one-shot `start_opts.json` hints ONLY after owning `pool.lock`
        // (and BEFORE checking `NonraidPq && !cfg.read_only` or assembling!).
        if let Some(guid) = known_guid {
            apply_boot_start_hints(&run_dir, guid, &mut cfg)?;
            if devices.is_empty() && !cfg.devices.is_empty() {
                devices = cfg.devices.clone();
                scan_dirs = None;
            } else if scan_dirs.is_none()
                && let Some(ref d) = cfg.scan_dir
            {
                scan_dirs = Some(ScanDirs {
                    by_id: Some(d.clone()),
                    by_partuuid: None,
                    by_parttypeuuid: None,
                });
            }
        }

        if let Some(meta) = pre_meta
            && meta.parity_scheme == ParityScheme::NonraidPq
            && !cfg.read_only
        {
            return Err(CliExitError::conflict(
                format!(
                    "pool '{}' uses nonraid-compat parity and is unverified; start with `--read-only` \
                     until parity verification support is available",
                    meta.array_name
                ),
                Some(ConflictReason::UnverifiedNonraidPool),
            )
            .into());
        }

        let extra_config_mirrors: Vec<PathBuf> = match known_guid {
            Some(guid) => build_mirror_list(guid, &cfg.config_backups),
            None => cfg.config_backups.clone(),
        };

        let effective_by_ferraid = default_by_ferraid_dir(cfg.by_ferraid_dir.as_deref());
        let pool_hint = matched_host
            .as_ref()
            .map(|e| e.meta.array_guid.to_hex())
            .or_else(|| Some(query.clone()));

        let start_opts = StartOptions {
            allow_degraded: cfg.allow_degraded,
            read_only: cfg.read_only,
            allow_foreign: false,
            pool_hint,
            host_config_dir: cfg.host_config_dir.clone(),
            extra_config_mirrors,
            intent_log_dir: cfg.intent_log_dir.clone(),
            bind_policy: BindPolicy {
                allow_grown: cfg.allow_grown_disk,
            },
            scan_dirs,
            external_intent_policy: cfg.external_intent_policy,
            ..Default::default()
        };

        // 4. Boot coordinator (opens member devices exclusively and begins
        //    crash/initial parity recovery asynchronously).
        let boot = coordinator::spawn_with_options(devices, start_opts).map_err(|e| {
            let msg = format!("{e:#}");
            let lower = msg.to_ascii_lowercase();
            if lower.contains("locked by another running ferraid")
                || lower.contains("flock contention")
            {
                anyhow::Error::new(CliExitError::conflict(
                    msg,
                    Some(ConflictReason::PoolLocked { holder_pid: None }),
                ))
            } else {
                e
            }
        })?;
        // Post-open verification under `pool.lock` + `UringDev` exclusive `flock`s:
        // reject any GUID drift or foreign-pool substitution.
        if let Some(expected_guid) = known_guid
            && boot.meta.array_guid != expected_guid
        {
            let got = boot.meta.array_guid;
            abort_boot(boot);
            bail!(
                "assembled pool GUID {} does not match pre-locked pool GUID {}; \
                 aborting after device change",
                &got.to_hex()[..12],
                &expected_guid.to_hex()[..12]
            );
        }
        if classify_pool_locality(boot.meta.array_guid, &host_base) == PoolLocality::Foreign {
            let g = boot.meta.array_guid;
            let name = boot.meta.array_name.clone();
            abort_boot(boot);
            return Err(CliExitError::conflict(
                format!(
                    "pool '{}' ({}) is a foreign pool (not imported on this host); \
                     run `ferraid pool import {}` first",
                    name,
                    &g.to_hex()[..12],
                    name
                ),
                Some(ConflictReason::ForeignPoolNotImported { pool_guid: g }),
            )
            .into());
        }
        if !matches_pool_selector(&query, &boot.meta.array_name, &boot.meta.array_guid) {
            let found = boot.meta.array_name.clone();
            abort_boot(boot);
            bail!("the given devices belong to pool '{found}', not '{query}'");
        }
        if let Err(e) = validate_safe_name(&boot.meta.array_name) {
            abort_boot(boot);
            return Err(e.context("invalid pool name in assembled config"));
        }
        for m_name in boot
            .meta
            .members
            .iter()
            .map(|m| m.name.clone())
            .collect::<Vec<_>>()
        {
            if let Err(e) = validate_safe_name(&m_name) {
                abort_boot(boot);
                return Err(e.context(format!(
                    "invalid member name '{m_name}' in assembled config"
                )));
            }
        }
        if boot.meta.parity_scheme == ParityScheme::NonraidPq && !cfg.read_only {
            let name = boot.meta.array_name.clone();
            abort_boot(boot);
            return Err(CliExitError::conflict(
                format!(
                    "pool '{name}' uses nonraid-compat parity and is unverified; start with `--read-only` \
                     until parity verification support is available"
                ),
                Some(ConflictReason::UnverifiedNonraidPool),
            )
            .into());
        }

        let array_name = boot.meta.array_name.clone();
        let array_guid = boot.meta.array_guid;
        let boot_id = boot.boot_id;

        if known_guid.is_none() {
            let lock_path = pool_lock_path(&run_dir, array_guid);
            match PoolLockGuard::acquire(&lock_path) {
                Ok(guard) => {
                    lifecycle.pool_lock = Some(guard);
                }
                Err(e) => {
                    abort_boot(boot);
                    if let Some(locked) = e.downcast_ref::<PoolLockedError>() {
                        return Err(CliExitError::conflict(
                            locked.to_string(),
                            Some(ConflictReason::PoolLocked {
                                holder_pid: locked.holder_pid,
                            }),
                        )
                        .into());
                    }
                    return Err(e);
                }
            }
        }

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

        reset_signal_counter();
        let wake_fd = match WakeFdGuard::new() {
            Ok(w) => w,
            Err(e) => {
                abort_boot(boot);
                return Err(e);
            }
        };
        lifecycle.wake_fd = Some(wake_fd);
        install_signal_handlers();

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
        let _ = sd_notify_status(&format!("recovering pool '{array_name}'"));

        println!("control socket: {}", admin_sock.display());
        println!("monitor socket: {}", mon_sock.display());
        if let Ok(snap) = boot.handle.status()
            && let Some(op) = snap.op(OpKind::Recovery)
        {
            let p = op.progress();
            let extent = if p.total > 0 {
                format!("{}/{} regions to sync", p.cursor, p.total)
            } else {
                "sizing the dirty-region work list".to_string()
            };
            let _ = sd_notify_status(&format!(
                "recovering dirty regions ({}/{})",
                p.cursor, p.total
            ));
            println!(
                "recovery started: {extent} — reporting progress \
                 (Ctrl-C stops cleanly; recovery resumes on the next start)"
            );
        }

        // 7. Drive crash/initial parity recovery to completion BEFORE touching ublk!
        let outcome = loop {
            match boot.waiter.wait_timeout(poll_interval) {
                Some(Ok(outcome)) => break outcome,
                Some(Err(e)) => {
                    abort_boot(boot);
                    return Err(e);
                }
                None => {
                    if signalled() || stop_requested.load(Ordering::Acquire) {
                        on_progress(RecoveryProgressTick::Finished);
                        println!("stopping during recovery...");
                        let _ = sd_notify("STOPPING=1");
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
                        return Ok(());
                    }
                    if let Ok(snap) = boot.handle.status()
                        && let Some(op) = snap.op(OpKind::Recovery)
                    {
                        let p = op.progress();
                        let _ = sd_notify_status(&format!(
                            "recovering dirty regions ({}/{})",
                            p.cursor, p.total
                        ));
                        on_progress(RecoveryProgressTick::Progress {
                            region_size: snap.region_size,
                            progress: p,
                        });
                    }
                }
            }
        };

        on_progress(RecoveryProgressTick::Finished);

        // 8. STRICTLY AFTER recovery completes: attach or seamlessly recover
        //    (`UBLK_F_USER_RECOVERY`) ublk vdevs, persist atomic `ublk.json`,
        //    and create `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
        let recovery_ctx = UblkRecoveryContext {
            ublk_json_path: Some(ublk_path),
            symlink_base_dir: effective_by_ferraid,
        };
        let handle = array_target::attach_or_recover_vdevs(boot, outcome, Some(recovery_ctx))?;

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
                    v.name,
                    v.bdev_path.display(),
                    sym.display(),
                    v.size_bytes
                );
            } else {
                println!(
                    "  {} -> {} ({} bytes)",
                    v.name,
                    v.bdev_path.display(),
                    v.size_bytes
                );
            }
        }
        if let Ok(snap) = handle.status() {
            for m in &snap.members {
                if m.role == ferraid_core::meta::MemberRole::Parity {
                    let at = if m.dev_path.is_empty() {
                        String::new()
                    } else {
                        format!(" at {}", m.dev_path)
                    };
                    println!("  {} -> (parity, daemon-internal){at}", m.name);
                }
            }
            for w in &snap.warnings {
                if let ferraid_proto::status::PoolWarning::SingleConfigCopy { parity_count } = w {
                    println!(
                        "WARNING: SingleConfigCopy: external metadata with P={parity_count} parity has only 1 config.json copy (configure --config-backup)"
                    );
                }
            }
        }

        // 10. Serve until graceful `Stop` or SIGINT/SIGTERM via async-signal-safe eventfd poll.
        wait_for_stop_signal(
            &stop_requested,
            lifecycle.wake_fd.as_ref().expect("wake_fd initialized"),
        );

        println!("stopping... (draining in-flight IO; press Ctrl-C again to force-quit)");
        let _ = sd_notify("STOPPING=1");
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

// ---- `ferraid up` & `ferraid down` entrypoints ------------------------------

/// Structured outcome returned by [`cmd_up_with_outcome`] when starting a
/// pool via systemd (`ferraid@<guid>.service`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpOutcome {
    pub pool: String,
    pub array_guid: Guid,
    pub unit: String,
}

/// Validate a local pool, persist one-shot `start_opts.json` boot hints, and
/// start `ferraid@<pool_guid>.service` via `systemctl start`, returning a
/// structured [`UpOutcome`] without writing directly to stdout.
pub fn cmd_up_with_outcome<F>(cfg: PoolServiceConfig, on_starting: F) -> Result<UpOutcome>
where
    F: FnOnce(&str, &str),
{
    let run_dir = resolve_run_dir(cfg.run_dir.as_deref());

    // Refuse foreign pools & unverified nonraid R/W before touching systemd.
    let all = discover_all_pools(
        &run_dir,
        cfg.host_config_dir.as_deref(),
        cfg.scan_dir.as_deref(),
        true,
    )?;
    let target = match_pool_in_list(&all, Some(&cfg.pool), false)?;
    if target.locality == PoolLocality::Foreign {
        let g = target.pool_guid;
        return Err(CliExitError::conflict(
            format!(
                "pool '{}' ({}) is a foreign pool (not imported on this host); \
                 run `ferraid pool import {}` first",
                target.pool_name,
                &g.to_hex()[..12],
                target.pool_name
            ),
            Some(ConflictReason::ForeignPoolNotImported { pool_guid: g }),
        )
        .into());
    }
    if target
        .meta
        .as_ref()
        .is_some_and(|m| m.parity_scheme == ParityScheme::NonraidPq)
        && !cfg.read_only
    {
        return Err(CliExitError::conflict(
            format!(
                "pool '{}' uses nonraid-compat parity and is unverified; start with `--read-only` \
                 until parity verification support is available",
                target.pool_name
            ),
            Some(ConflictReason::UnverifiedNonraidPool),
        )
        .into());
    }
    if target.is_live {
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

    let hints = cfg.boot_start_hints();
    let hints_path = sync_boot_start_hints(&run_dir, target.pool_guid, &hints)?;
    let unit = format!("ferraid@{}.service", target.pool_guid.to_hex());
    on_starting(&unit, &target.pool_name);
    let status = match Command::new("systemctl").args(["start", &unit]).status() {
        Ok(s) => s,
        Err(e) => {
            let _ = remove_boot_start_hints(&hints_path);
            return Err(e).with_context(|| {
                format!("invoke `systemctl start {unit}` (use --foreground without systemd)")
            });
        }
    };
    if !status.success() {
        let _ = remove_boot_start_hints(&hints_path);
        bail!("`systemctl start {unit}` failed with {status}");
    }
    Ok(UpOutcome {
        pool: target.pool_name.clone(),
        array_guid: target.pool_guid,
        unit,
    })
}

/// `ferraid up <pool>`: in `--foreground` mode invokes `PoolService::run`
/// directly; otherwise validates the local pool and starts
/// `ferraid@<pool_guid>.service` via `systemctl start`.
pub fn cmd_up(cfg: PoolServiceConfig, foreground: bool) -> Result<()> {
    if foreground {
        return PoolService::run(cfg);
    }
    let outcome = cmd_up_with_outcome(cfg, |unit, pool| {
        println!("starting systemd unit {unit} for pool '{pool}'...");
    })?;
    println!("pool '{}' is online ({})", outcome.pool, outcome.unit);
    Ok(())
}

/// Structured mounted-vdev refusal payload returned by [`down_pool`] when
/// stopping a pool is refused because data vdevs are still mounted and
/// `--force` was not passed.
#[derive(Debug, Clone)]
pub struct MountedVdevsRefusal {
    pub pool_name: String,
    pub vdevs: Vec<(String, Vec<VdevMount>)>,
}

/// Engine-level outcome of [`down_pool`] (UI/terminal-free).
#[derive(Debug, Clone)]
pub enum DownOutcome {
    /// Clean phased stop completed with exit code 0.
    Stopped { pool_name: String },
    /// Force-cleaned orphaned quiesced ublk devices for a non-running pool.
    ForceCleanedQuiesced {
        pool_name: String,
        deleted_quiesced_vdevs: usize,
    },
    /// Stop finished with a non-zero daemon exit code.
    Failed { exit_code: u8, message: String },
    /// Refused because data vdevs are currently mounted (`--force` not set).
    MountedVdevs(MountedVdevsRefusal),
    /// Refused for another structured conflict reason.
    Conflict(ConflictReason),
    /// Daemon returned a structured RPC error.
    RpcError { code: RpcErrorCode, message: String },
}

fn is_peer_closed_error(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause.downcast_ref::<std::io::Error>().is_some_and(|ioe| {
            matches!(
                ioe.kind(),
                std::io::ErrorKind::ConnectionRefused
                    | std::io::ErrorKind::NotFound
                    | std::io::ErrorKind::BrokenPipe
                    | std::io::ErrorKind::UnexpectedEof
                    | std::io::ErrorKind::ConnectionReset
            )
        })
    })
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
    let target = match_pool_in_list(&pools, Some(pool), false)?.clone();

    if !target.is_live {
        // Crash-loop cleanup path: tear down orphaned quiesced ublk devices
        // recorded in `ublk.json` when `--force` is given.
        let ublk_path = ublk_json_path(&run_dir, target.pool_guid);
        if force && let Ok(Some(table)) = read_ublk_table(&ublk_path) {
            let deleted = array_target::force_delete_quiesced_vdevs(&table);
            let _ = remove_ublk_table(&ublk_path);
            let _ = remove_runtime_meta(&meta_json_path(&run_dir, target.pool_guid));
            let _ = std::fs::remove_file(admin_sock_path(&run_dir, target.pool_guid));
            let _ = std::fs::remove_file(mon_sock_path(&run_dir, target.pool_guid));
            if let Some(base) = default_by_ferraid_dir(by_ferraid_dir) {
                let _ = remove_pool_symlinks(&base, &target.pool_name);
            }
            return Ok(DownOutcome::ForceCleanedQuiesced {
                pool_name: target.pool_name,
                deleted_quiesced_vdevs: deleted,
            });
        }
        bail!(
            "pool '{}' is not running (socket {} not live)",
            target.pool_name,
            target.admin_sock.display()
        );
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
        RpcResponse::Conflict(other) => return Ok(DownOutcome::Conflict(other)),
        RpcResponse::Error { code, message } => return Ok(DownOutcome::RpcError { code, message }),
        other => bail!("unexpected RPC response to Stop: {other:?}"),
    }

    let wait_dur = Duration::from_millis(timeout_ms.max(1000));
    let deadline = Instant::now() + wait_dur;
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Ok(DownOutcome::Failed {
                exit_code: 1,
                message: format!(
                    "timed out after {timeout_secs}s waiting for pool '{}' to stop",
                    target.pool_name
                ),
            });
        }
        let step_ms = (deadline - now).as_millis().clamp(1, 250) as u64;
        let reply = match client.events(cursor, None, Some(step_ms)) {
            Ok(r) => r,
            Err(e) if is_peer_closed_error(&e) => {
                return Ok(DownOutcome::Stopped {
                    pool_name: target.pool_name,
                });
            }
            Err(e) => return Err(e),
        };
        cursor = Some(reply.latest_seq);
        for ev in reply.events {
            match ev.kind {
                EventKind::StopPhase { phase, detail } => {
                    on_phase(phase, &detail);
                    if phase == StopPhaseKind::Complete {
                        return Ok(DownOutcome::Stopped {
                            pool_name: target.pool_name,
                        });
                    }
                }
                EventKind::StopFailed { error } => {
                    return Ok(DownOutcome::Failed {
                        exit_code: 1,
                        message: error,
                    });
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
            && validate_safe_name(&rmeta.pool_name).is_ok()
            && validate_safe_name(&entry.name).is_ok()
        {
            return Ok(Some((rmeta.pool_name, entry.name.clone())));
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

/// Helper for unit tests and CLI: return `<run_dir>/pools/<guid>` path.
pub fn pool_runtime_dir_for(run_dir: &Path, guid: Guid) -> PathBuf {
    pool_run_dir(run_dir, guid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admin::pool_admin;
    use crate::admin::pool_create::{self, CreateOptions, DataInitMode};
    use ferraid_core::dev_adapters::WindowedDev;
    use ferraid_core::file_dev::FileDev;
    use ferraid_datapath::disk::pool_lock::{
        UBLK_TABLE_SCHEMA_VERSION, UblkDeviceEntry, UblkRecoveryTable, write_ublk_table,
    };
    use ferraid_proto::rpc::{ConfirmFlags, PlanAction};
    use std::fs::File;
    use std::sync::atomic::AtomicU64;

    struct TmpDir(PathBuf);
    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "ferraid_svc_{}_{}_{tag}",
                std::process::id(),
                id
            ));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn known(name: &str, guid_byte: u8, live: bool) -> KnownPool {
        let g = Guid([guid_byte; 32]);
        KnownPool {
            pool_guid: g,
            pool_name: name.into(),
            is_live: live,
            runtime_meta: None,
            admin_sock: PathBuf::from(format!("/run/ferraid/pools/{}/admin.sock", g.to_hex())),
            mon_sock: PathBuf::from(format!("/run/ferraid/pools/{}/mon.sock", g.to_hex())),
            meta: None,
            config_seqno: 1,
            locality: PoolLocality::Local,
            member_paths: BTreeMap::new(),
            raw_anchor_count: 0,
            config_redundancy_warning: None,
        }
    }

    #[test]
    fn target_resolution_exact_prefix_ambiguous_and_auto_single() {
        let g1 = Guid([0xab; 32]);
        let mut g2_bytes = [0xab; 32];
        g2_bytes[31] = 0xcd;
        let g2 = Guid(g2_bytes);

        let p1 = KnownPool {
            pool_guid: g1,
            pool_name: "tank".into(),
            ..known("tank", 0xab, true)
        };
        let p2 = KnownPool {
            pool_guid: g2,
            pool_name: "backup".into(),
            ..known("backup", 0xcd, false)
        };

        // Single-pool auto-selection allowed only when allow_auto_single == true.
        let single = vec![p1.clone()];
        assert_eq!(
            match_pool_in_list(&single, None, true).unwrap().pool_name,
            "tank"
        );
        assert!(match_pool_in_list(&single, None, false).is_err());

        // Exact name & unique prefix match.
        let pair = vec![p1.clone(), p2.clone()];
        assert_eq!(
            match_pool_in_list(&pair, Some("backup"), false)
                .unwrap()
                .pool_guid,
            g2
        );
        // Shared prefix "abababab" is ambiguous and lists both candidates.
        let err = match_pool_in_list(&pair, Some("abababab"), false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("ambiguous"), "got: {msg}");
        assert!(msg.contains("tank") && msg.contains("backup"), "got: {msg}");

        // Full unique GUID resolves cleanly.
        assert_eq!(
            match_pool_in_list(&pair, Some(&g2.to_hex()), false)
                .unwrap()
                .pool_name,
            "backup"
        );

        // Auto-select refused when >1 pool exists.
        assert!(match_pool_in_list(&pair, None, true).is_err());
    }

    #[test]
    fn udev_link_reads_ublk_and_meta_without_disk_io() {
        let dir = TmpDir::new("udev_link");
        let guid = Guid([0x42; 32]);
        let rmeta = RuntimeMeta {
            pool_guid: guid.to_hex(),
            pool_name: "tank".into(),
            pid: 9999,
            boot_id: 1,
            protocol_version: PROTOCOL_VERSION,
            started_at_unix: 1_700_000_000,
        };
        write_runtime_meta(&meta_json_path(dir.path(), guid), &rmeta).unwrap();
        let table = UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: guid.to_hex(),
            recovery_reissue: true,
            devices: vec![
                UblkDeviceEntry {
                    member_guid: Guid([0x01; 32]).to_hex(),
                    name: "d0".into(),
                    dev_id: 3,
                    size_bytes: 1 << 30,
                },
                UblkDeviceEntry {
                    member_guid: Guid([0x02; 32]).to_hex(),
                    name: "d1".into(),
                    dev_id: 7,
                    size_bytes: 1 << 30,
                },
            ],
        };
        write_ublk_table(&ublk_json_path(dir.path(), guid), &table).unwrap();

        assert_eq!(
            udev_link_lookup("ublkb3", dir.path()).unwrap(),
            Some(("tank".into(), "d0".into()))
        );
        assert_eq!(
            udev_link_lookup("/dev/ublkb7", dir.path()).unwrap(),
            Some(("tank".into(), "d1".into()))
        );
        assert_eq!(udev_link_lookup("ublkb99", dir.path()).unwrap(), None);
        assert_eq!(udev_link_lookup("sda1", dir.path()).unwrap(), None);
    }

    #[test]
    fn classify_exit_codes_for_locks_foreign_and_conflicts() {
        let locked_err: anyhow::Error = PoolLockedError {
            path: PathBuf::from("/tmp/pool.lock"),
            holder_pid: Some(42),
        }
        .into();
        assert_eq!(classify_error_exit(&locked_err), (EXIT_CONFLICT, false));

        let foreign_err: anyhow::Error = CliExitError::conflict(
            "foreign pool",
            Some(ConflictReason::ForeignPoolNotImported {
                pool_guid: Guid([0x11; 32]),
            }),
        )
        .into();
        assert_eq!(classify_error_exit(&foreign_err), (EXIT_CONFLICT, false));

        let plain_err = anyhow::anyhow!("pool 'missing' not found");
        assert_eq!(classify_error_exit(&plain_err), (EXIT_ERR, false));
    }

    #[test]
    fn pool_service_refuses_foreign_pool_and_held_lock_with_exit_3() {
        let dir = TmpDir::new("svc_guards");
        let run_dir = dir.path().join("run");
        let orig_host = dir.path().join("orig_host");
        let local_host = dir.path().join("local_host");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&orig_host).unwrap();
        std::fs::create_dir_all(&local_host).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        for p in [&d0, &p0] {
            let f = File::create(p).unwrap();
            f.set_len(20 << 20).unwrap();
        }
        let rep = pool_create::format_pool_with_options(
            "guardpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(orig_host.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        // 1. Foreign pool (not registered in `local_host`) refused with exit 3.
        let mut foreign_cfg = PoolServiceConfig::for_pool("guardpool");
        foreign_cfg.run_dir = Some(run_dir.clone());
        foreign_cfg.host_config_dir = Some(local_host);
        foreign_cfg.devices = vec![d0.clone(), p0.clone()];
        let err = PoolService::run(foreign_cfg).unwrap_err();
        assert_eq!(classify_error_exit(&err).0, EXIT_CONFLICT, "err: {err:#}");

        // 2. Local pool whose `pool.lock` is held refused with exit 3 BEFORE opening disks.
        let lock_path = pool_lock_path(&run_dir, rep.array_guid);
        let _held = PoolLockGuard::acquire(&lock_path).unwrap();
        let mut locked_cfg = PoolServiceConfig::for_pool("guardpool");
        locked_cfg.run_dir = Some(run_dir.clone());
        locked_cfg.host_config_dir = Some(orig_host);
        locked_cfg.devices = vec![d0, p0];
        let err2 = PoolService::run(locked_cfg).unwrap_err();
        assert_eq!(classify_error_exit(&err2).0, EXIT_CONFLICT, "err: {err2:#}");
    }

    #[test]
    fn offline_rename_recover_and_wipe_end_to_end() {
        let dir = TmpDir::new("offline_ops");
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("var");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        for p in [&d0, &p0] {
            let f = File::create(p).unwrap();
            f.set_len(20 << 20).unwrap();
        }
        let created = pool_create::format_pool_with_options(
            "alpha",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let devs = vec![d0.clone(), p0.clone()];
        let rr = pool_admin::rename_pool_offline(
            "alpha",
            "beta",
            &devs,
            Some(&host_dir),
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(rr.old_name, "alpha");
        assert_eq!(rr.new_name, "beta");

        let dr = pool_admin::rename_disk_offline(
            "beta",
            "d0",
            "data0",
            &devs,
            Some(&host_dir),
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(dr.old_name, "d0");
        assert_eq!(dr.new_name, "data0");

        let rec = pool_admin::recover_pool_offline("beta", &devs, Some(&host_dir), Some(&run_dir))
            .unwrap();
        assert!(rec.new_seqno > rec.prev_seqno);

        // Wrong --confirm-pool must refuse wipe.
        assert!(
            pool_admin::wipe_devices_for_pool(
                std::slice::from_ref(&p0),
                "wrongpool",
                Some(&host_dir),
                Some(&run_dir)
            )
            .is_err()
        );

        // Matching GUID prefix wipes parity P2 anchor cleanly.
        let prefix = &created.array_guid.to_hex()[..8];
        let wiped = pool_admin::wipe_devices_for_pool(
            std::slice::from_ref(&p0),
            prefix,
            Some(&host_dir),
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(wiped.wiped_devices.len(), 1);
    }

    #[test]
    fn boot_start_hints_sync_and_merge_into_pool_service_config() {
        let dir = TmpDir::new("boot_hints");
        let run_dir = dir.path().join("run");
        let guid = Guid([0x55; 32]);

        let mut src = PoolServiceConfig::for_pool(guid.to_hex());
        src.allow_degraded = true;
        src.read_only = true;
        src.devices = vec![PathBuf::from("/dev/sda"), PathBuf::from("/dev/sdb")];
        src.scan_dir = Some(PathBuf::from("/tmp/devs"));
        src.intent_log_dir = Some(PathBuf::from("/mnt/nvme/intents"));
        src.external_intent_policy = ExternalIntentErrorPolicy::FailClosed;
        src.config_backups = vec![
            PathBuf::from("/mnt/usb"),
            PathBuf::from("/mnt/nas/backup.json"),
        ];
        src.by_ferraid_dir = Some(PathBuf::from("/tmp/by-ferraid"));
        src.allow_grown_disk = true;

        // Writing non-default hints creates start_opts.json; consuming merges
        // EVERY forwarded start option and unlinks the file.
        let path = sync_boot_start_hints(&run_dir, guid, &src.boot_start_hints()).unwrap();
        assert!(path.exists());

        let mut dst = PoolServiceConfig::for_pool(guid.to_hex());
        assert!(apply_boot_start_hints(&run_dir, guid, &mut dst).unwrap());
        assert!(dst.allow_degraded);
        assert!(dst.read_only);
        assert_eq!(dst.devices, src.devices);
        assert_eq!(dst.scan_dir, src.scan_dir);
        assert_eq!(dst.intent_log_dir, src.intent_log_dir);
        assert_eq!(
            dst.external_intent_policy,
            ExternalIntentErrorPolicy::FailClosed
        );
        assert_eq!(dst.config_backups, src.config_backups);
        assert_eq!(dst.by_ferraid_dir, src.by_ferraid_dir);
        assert!(dst.allow_grown_disk);
        assert!(!path.exists());

        // Second call is a clean no-op.
        assert!(!apply_boot_start_hints(&run_dir, guid, &mut dst).unwrap());

        // Resolving config_backups expands directories and keeps explicit .json paths.
        let resolved = build_mirror_list(guid, &dst.config_backups);
        assert_eq!(
            resolved,
            vec![
                PathBuf::from(format!("/mnt/usb/.ferraid-{}.config.json", guid.to_hex())),
                PathBuf::from("/mnt/nas/backup.json"),
            ]
        );

        // Writing default hints clears any stale start_opts.json cleanly.
        let non_default = BootStartHints {
            allow_degraded: true,
            ..Default::default()
        };
        sync_boot_start_hints(&run_dir, guid, &non_default).unwrap();
        assert!(path.exists());
        sync_boot_start_hints(&run_dir, guid, &BootStartHints::default()).unwrap();
        assert!(!path.exists());
    }

    #[test]
    fn online_rpc_rejects_disk_rename_and_executes_disk_fail() {
        let dir = TmpDir::new("rpc_disk_rename_offline");
        let host_dir = dir.path().join("var");
        std::fs::create_dir_all(&host_dir).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        for p in [&d0, &p0] {
            let f = File::create(p).unwrap();
            f.set_len(20 << 20).unwrap();
        }
        let created = pool_create::format_pool_with_options(
            "renpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let opts = StartOptions {
            host_config_dir: Some(host_dir),
            ..Default::default()
        };
        let boot = coordinator::spawn_with_options(vec![d0, p0], opts).unwrap();
        boot.waiter.wait().unwrap();
        assert_eq!(created.array_guid, boot.meta.array_guid);

        let handler = PoolIpcHandler {
            coord: boot.handle.clone(),
            peek: boot.peek.clone(),
            stop_requested: Arc::new(AtomicBool::new(false)),
            stopping: Arc::new(AtomicBool::new(false)),
        };

        // 0. Status and Events route cleanly through PeekHandle; Observer blocks mutations.
        match handler.handle(SocketRole::Observer, RpcRequest::Status) {
            HandlerAction::Reply(RpcResponse::Status(info)) => {
                assert_eq!(info.boot_id, boot.boot_id);
                assert_eq!(info.status.array_name, "renpool");
            }
            _ => panic!("expected Status reply"),
        }
        assert!(matches!(
            handler.handle(
                SocketRole::Observer,
                RpcRequest::Stop {
                    force: false,
                    timeout_ms: 5_000,
                }
            ),
            HandlerAction::Reply(RpcResponse::Error {
                code: RpcErrorCode::PermissionDenied,
                ..
            })
        ));
        match handler.handle(
            SocketRole::Observer,
            RpcRequest::Events {
                since_seq: None,
                limit: None,
                wait_ms: None,
            },
        ) {
            HandlerAction::Reply(RpcResponse::Events { boot_id, .. }) => {
                assert_eq!(boot_id, boot.boot_id);
            }
            _ => panic!("expected immediate Events reply"),
        }
        match handler.handle(
            SocketRole::Admin,
            RpcRequest::Events {
                since_seq: Some(0),
                limit: None,
                wait_ms: Some(1_000),
            },
        ) {
            HandlerAction::WaitEvents {
                since_seq,
                limit,
                wait,
                ..
            } => {
                assert_eq!(since_seq, Some(0));
                assert_eq!(limit, None);
                assert_eq!(wait, Duration::from_secs(1));
            }
            _ => panic!("expected WaitEvents for wait_ms > 0 with since_seq"),
        }

        // 1. PreviewPlan and Execute strictly reject offline-only DiskRename.
        let rename_action = PlanAction::DiskRename {
            disk: "d0".into(),
            new_name: "media0".into(),
        };
        match handler.handle(
            SocketRole::Admin,
            RpcRequest::PreviewPlan {
                action: rename_action.clone(),
            },
        ) {
            HandlerAction::Reply(RpcResponse::Error { code, message }) => {
                assert_eq!(code, RpcErrorCode::InvalidRequest);
                assert!(
                    message.contains("offline actions cannot"),
                    "unexpected message: {message}"
                );
            }
            _ => panic!("expected InvalidRequest for PreviewPlan DiskRename"),
        }
        match handler.handle(
            SocketRole::Admin,
            RpcRequest::Execute {
                action: rename_action,
                expected_fingerprint: "0".repeat(64),
                expected_seqno: boot.seqno,
                confirm: ConfirmFlags::default(),
            },
        ) {
            HandlerAction::Reply(RpcResponse::Error { code, message }) => {
                assert_eq!(code, RpcErrorCode::InvalidRequest);
                assert!(
                    message.contains("offline actions cannot"),
                    "unexpected message: {message}"
                );
            }
            _ => panic!("expected InvalidRequest for Execute DiskRename"),
        }

        // 2. Online PreviewPlan -> Execute DiskFail continues to succeed cleanly.
        let fail_action = PlanAction::DiskFail { disk: "d0".into() };
        let plan = match handler.handle(
            SocketRole::Admin,
            RpcRequest::PreviewPlan {
                action: fail_action.clone(),
            },
        ) {
            HandlerAction::Reply(RpcResponse::Plan(p)) => p,
            _ => panic!("expected Plan reply for DiskFail"),
        };
        assert!(matches!(
            handler.handle(
                SocketRole::Admin,
                RpcRequest::Execute {
                    action: fail_action,
                    expected_fingerprint: plan.target_fingerprint,
                    expected_seqno: plan.config_seqno,
                    confirm: ConfirmFlags::default(),
                },
            ),
            HandlerAction::Reply(RpcResponse::Ok)
        ));
        let st = boot.handle.status().unwrap();
        assert_eq!(st.state, ferraid_proto::status::ArrayState::Degraded);

        boot.handle.settle().unwrap();
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();
    }

    #[test]
    fn watchdog_probe_interval_requires_systemd_watchdog_env() {
        let sock = Some(OsStr::new("/run/systemd/notify"));
        // Missing NOTIFY_SOCKET -> disabled.
        assert_eq!(
            watchdog_probe_interval_from(None, Some("30000000"), None, 100),
            None
        );
        assert_eq!(
            watchdog_probe_interval_from(Some(OsStr::new("")), Some("30000000"), None, 100),
            None
        );
        // Missing / zero / invalid WATCHDOG_USEC -> disabled.
        assert_eq!(watchdog_probe_interval_from(sock, None, None, 100), None);
        assert_eq!(
            watchdog_probe_interval_from(sock, Some("0"), None, 100),
            None
        );
        assert_eq!(
            watchdog_probe_interval_from(sock, Some("notanumber"), None, 100),
            None
        );
        // Mismatched or invalid WATCHDOG_PID -> disabled.
        assert_eq!(
            watchdog_probe_interval_from(sock, Some("30000000"), Some("999"), 100),
            None
        );
        assert_eq!(
            watchdog_probe_interval_from(sock, Some("30000000"), Some("abc"), 100),
            None
        );
        // Valid env -> WATCHDOG_USEC / 3 clamped to 100ms..=10s.
        assert_eq!(
            watchdog_probe_interval_from(sock, Some("30000000"), None, 100),
            Some(Duration::from_secs(10))
        );
        assert_eq!(
            watchdog_probe_interval_from(sock, Some("9000000"), Some("100"), 100),
            Some(Duration::from_secs(3))
        );
        assert_eq!(
            watchdog_probe_interval_from(sock, Some("120000000"), Some("100"), 100),
            Some(Duration::from_secs(10))
        );
        assert_eq!(
            watchdog_probe_interval_from(sock, Some("900000"), Some("100"), 100),
            Some(Duration::from_millis(300))
        );
    }

    struct ShortRunDir(PathBuf);
    impl ShortRunDir {
        fn new() -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            // Keep run_dir short enough for `<run_dir>/pools/<64-hex-guid>/admin.sock`
            // to stay strictly under Linux's 108-byte `SUN_LEN` limit.
            let p = PathBuf::from(format!("/tmp/fp{}_{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for ShortRunDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn seed_external_host_pool(host_dir: &Path, name: &str, guid: Guid, scheme: ParityScheme) {
        use ferraid_core::config_store::ConfigMirror;
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, DataDiskIdentity, MemberMeta, MemberRole, MemberState,
        };
        use ferraid_datapath::disk::host_config::PosixHostConfigStore;

        let (d_slot, p_slot) = match scheme {
            ParityScheme::Native => (None, None),
            ParityScheme::NonraidPq => (Some(1), Some(0)),
        };
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::External,
            parity_scheme: scheme,
            array_guid: guid,
            array_name: name.into(),
            granule_size: 4096,
            region_size: 65536,
            members: vec![
                MemberMeta {
                    guid: Guid([guid.0[0].wrapping_add(1); 32]),
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: 1 << 20,
                    io_offset: 0,
                    slot: d_slot,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: 1 << 20,
                        part_uuid: None,
                        gpt_disk_guid: None,
                        hw_ids: Vec::new(),
                        file_hint: Some("/tmp/fake_d0.img".into()),
                    }),
                },
                MemberMeta {
                    guid: Guid([guid.0[0].wrapping_add(2); 32]),
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: 1 << 20,
                    io_offset: 0,
                    slot: p_slot,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: 1 << 20,
                        part_uuid: None,
                        gpt_disk_guid: None,
                        hw_ids: Vec::new(),
                        file_hint: Some("/tmp/fake_p0.img".into()),
                    }),
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        let host_store = store_for_pool(Some(host_dir), guid, &[]).unwrap();
        smol::block_on(
            ConfigMirror::<WindowedDev<FileDev>, PosixHostConfigStore>::format(
                Vec::new(),
                Some(host_store),
                meta,
            ),
        )
        .unwrap();
    }

    #[test]
    fn cmd_up_with_outcome_refuses_foreign_pool_before_systemctl() {
        let dir = TmpDir::new("up_foreign");
        let scan_dir = dir.path().join("scan");
        let orig_host = dir.path().join("orig_host");
        let local_host = dir.path().join("local_host");
        let run_dir = dir.path().join("run");
        std::fs::create_dir_all(&scan_dir).unwrap();
        std::fs::create_dir_all(&orig_host).unwrap();
        std::fs::create_dir_all(&local_host).unwrap();
        std::fs::create_dir_all(&run_dir).unwrap();

        let d0 = scan_dir.join("d0.img");
        let p0 = scan_dir.join("p0.img");
        for p in [&d0, &p0] {
            let f = File::create(p).unwrap();
            f.set_len(20 << 20).unwrap();
        }
        let created = pool_create::format_pool_with_options(
            "foreignup",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(orig_host),
                ..Default::default()
            },
        )
        .unwrap();

        let mut cfg = PoolServiceConfig::for_pool("foreignup");
        cfg.run_dir = Some(run_dir);
        cfg.host_config_dir = Some(local_host);
        cfg.scan_dir = Some(scan_dir);

        let err =
            cmd_up_with_outcome(cfg, |_, _| panic!("systemctl must not be invoked")).unwrap_err();
        let cli_err = err
            .downcast_ref::<CliExitError>()
            .expect("expected CliExitError");
        assert_eq!(cli_err.code, EXIT_CONFLICT);
        assert_eq!(
            cli_err.conflict,
            Some(ConflictReason::ForeignPoolNotImported {
                pool_guid: created.array_guid,
            })
        );
    }

    #[test]
    fn cmd_up_with_outcome_refuses_unverified_nonraid_rw_before_systemctl() {
        let dir = TmpDir::new("up_nonraid");
        let host_dir = dir.path().join("host");
        let scan_dir = dir.path().join("scan");
        let run_dir = dir.path().join("run");
        std::fs::create_dir_all(&host_dir).unwrap();
        std::fs::create_dir_all(&scan_dir).unwrap();
        std::fs::create_dir_all(&run_dir).unwrap();

        let guid = Guid([0x41; 32]);
        seed_external_host_pool(&host_dir, "nonraidup", guid, ParityScheme::NonraidPq);

        let mut cfg = PoolServiceConfig::for_pool("nonraidup");
        cfg.read_only = false;
        cfg.run_dir = Some(run_dir);
        cfg.host_config_dir = Some(host_dir);
        cfg.scan_dir = Some(scan_dir);

        let err =
            cmd_up_with_outcome(cfg, |_, _| panic!("systemctl must not be invoked")).unwrap_err();
        let cli_err = err
            .downcast_ref::<CliExitError>()
            .expect("expected CliExitError");
        assert_eq!(cli_err.code, EXIT_CONFLICT);
        assert_eq!(
            cli_err.conflict,
            Some(ConflictReason::UnverifiedNonraidPool)
        );
    }

    #[test]
    fn cmd_up_with_outcome_refuses_already_live_pool_before_systemctl() {
        let run_dir_guard = ShortRunDir::new();
        let dir = TmpDir::new("up_live");
        let host_dir = dir.path().join("host");
        let scan_dir = dir.path().join("scan");
        std::fs::create_dir_all(&host_dir).unwrap();
        std::fs::create_dir_all(&scan_dir).unwrap();

        let guid = Guid([0x61; 32]);
        seed_external_host_pool(&host_dir, "liveup", guid, ParityScheme::Native);

        let admin_sock = admin_sock_path(run_dir_guard.path(), guid);
        let mon_sock = mon_sock_path(run_dir_guard.path(), guid);
        assert!(
            admin_sock.as_os_str().len() < 107,
            "socket path too long: {}",
            admin_sock.display()
        );
        let pid = std::process::id();
        write_runtime_meta(
            &meta_json_path(run_dir_guard.path(), guid),
            &RuntimeMeta {
                pool_guid: guid.to_hex(),
                pool_name: "liveup".into(),
                pid,
                boot_id: 1,
                protocol_version: PROTOCOL_VERSION,
                started_at_unix: 1_700_000_000,
            },
        )
        .unwrap();

        let server = ipc::serve_fn(&mon_sock, |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            _ => RpcResponse::Ok,
        })
        .unwrap();
        let _ = &admin_sock;

        let mut cfg = PoolServiceConfig::for_pool("liveup");
        cfg.run_dir = Some(run_dir_guard.path().to_path_buf());
        cfg.host_config_dir = Some(host_dir);
        cfg.scan_dir = Some(scan_dir);

        let err =
            cmd_up_with_outcome(cfg, |_, _| panic!("systemctl must not be invoked")).unwrap_err();
        let cli_err = err
            .downcast_ref::<CliExitError>()
            .expect("expected CliExitError");
        assert_eq!(cli_err.code, EXIT_CONFLICT);
        assert_eq!(
            cli_err.conflict,
            Some(ConflictReason::PoolLocked {
                holder_pid: Some(pid),
            })
        );

        server.shutdown().unwrap();
    }

    #[test]
    fn build_status_info_populates_telemetry_guest_hists_and_recent_events() {
        use ferraid_core::array::{ArrayStats, DiskHealth};
        use ferraid_core::disk::DiskMetrics;
        use ferraid_core::disk_ref::DiskRef;
        use ferraid_core::meta::{MemberRole, MemberState};
        use ferraid_datapath::coordinator::{AttachedVdevBinding, CoreSnapshot};
        use ferraid_datapath::io::metered_dev::{AtomicDiskTelemetry, AtomicIoClassHist};
        use ferraid_proto::status::{
            ArrayState, ArrayStatus, EventKind, MemberStatus, MetadataStatus, Severity,
        };
        use ferraid_proto::telemetry::IoClass;

        let started_at = Instant::now() - Duration::from_millis(250);
        let d_telem = Arc::new(AtomicDiskTelemetry::new(started_at));
        d_telem.record_read_us(IoClass::Data, 150);
        d_telem.record_write_us(IoClass::Data, 300);

        let p_telem = Arc::new(AtomicDiskTelemetry::new(started_at));
        p_telem.record_write_us(IoClass::Parity, 400);
        p_telem.record_write_us(IoClass::Intent, 90);
        p_telem.record_error(Instant::now());

        let guest_telem = Arc::new(AtomicIoClassHist::new());
        guest_telem.read.record_us(110);
        guest_telem.write.record_us(220);
        guest_telem.flush.record_us(50);

        let snap = CoreSnapshot {
            snapshot_version: 3,
            boot_id: 987_654,
            started_at,
            status: ArrayStatus {
                array_name: "peekpool".into(),
                array_guid: Guid([0x77; 32]),
                config_seqno: 4,
                state: ArrayState::Healthy,
                stats: ArrayStats::default(),
                dirty_regions: 0,
                members: vec![
                    MemberStatus {
                        name: "d0".into(),
                        guid: Guid([0x01; 32]),
                        role: MemberRole::Data,
                        state: MemberState::Ok,
                        dref: DiskRef::Data(0),
                        dev_path: "/dev/null".into(),
                        health: DiskHealth::Healthy,
                        size_bytes: 1 << 20,
                        metrics: DiskMetrics::default(),
                        slot: None,
                        io_offset: 0,
                        failure_reason: None,
                    },
                    MemberStatus {
                        name: "p0".into(),
                        guid: Guid([0x02; 32]),
                        role: MemberRole::Parity,
                        state: MemberState::Ok,
                        dref: DiskRef::Parity(0),
                        dev_path: "/dev/null".into(),
                        health: DiskHealth::Healthy,
                        size_bytes: 1 << 20,
                        metrics: DiskMetrics::default(),
                        slot: None,
                        io_offset: 0,
                        failure_reason: None,
                    },
                ],
                ops: Vec::new(),
                recent_jobs: Vec::new(),
                granule_size: 4096,
                region_size: 65536,
                parity_cover: 1 << 20,
                metadata_mode: MetadataMode::Gpt,
                metadata: MetadataStatus::default(),
                parity_scheme: ParityScheme::Native,
                read_only: false,
                intent_degraded: false,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
            },
            disk_telemetry: vec![d_telem, p_telem],
            vdevs: vec![AttachedVdevBinding {
                name: "d0".into(),
                dev_id: 0,
                bdev_path: "/dev/null".into(),
                symlink_path: None,
                size_bytes: 1 << 20,
                guest_telemetry: guest_telem,
            }],
            user_recovery_unavailable: false,
        };
        let peek = PeekHandle::new(snap);
        for g in 1..=15u64 {
            peek.emit_event(
                Severity::Info,
                EventKind::StopPhase {
                    phase: StopPhaseKind::DrainingUblk,
                    detail: format!("phase-{g}"),
                },
            );
        }

        let info = build_status_info(&peek);
        assert_eq!(info.boot_id, 987_654);
        assert!(info.uptime_ms >= 200);
        assert!(info.uptime_secs <= info.uptime_ms / 1000 + 1);
        assert_eq!(info.array_totals, ArrayLiveTotals::default());
        assert_eq!(info.disk_os.len(), 2);
        assert_eq!(info.disk_os[0].lat.class(IoClass::Data).read.count, 1);
        assert_eq!(info.disk_os[0].lat.class(IoClass::Data).write.count, 1);
        assert_eq!(info.disk_os[0].last_error_age_ms, None);
        assert_eq!(info.disk_os[1].lat.class(IoClass::Parity).write.count, 1);
        assert_eq!(info.disk_os[1].lat.class(IoClass::Intent).write.count, 1);
        assert!(info.disk_os[1].last_error_age_ms.is_some());

        assert_eq!(info.vdevs.len(), 1);
        assert!(info.vdevs[0].mounts.is_empty());
        assert_eq!(info.vdevs[0].guest_read_lat.count, 1);
        assert_eq!(info.vdevs[0].guest_write_lat.count, 1);
        assert_eq!(info.vdevs[0].guest_lat.count, 3);
        assert_eq!(info.vdevs[0].guest_rates, DiskLiveRates::default());

        assert_eq!(info.recent_events.len(), 10);
        assert_eq!(info.recent_events[0].seq, 6);
        assert_eq!(info.recent_events[9].seq, 15);
    }
}
