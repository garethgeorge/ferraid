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

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::array::status::Progress;
use ferraid_core::array::{ExternalIntentErrorPolicy, OpKind};
use ferraid_core::meta::{ArrayMeta, ConfigPlacement, Guid, MemberRole, MemberState, PoolGuid};
use ferraid_proto::rpc::{
    ConflictReason, PROTOCOL_VERSION, RpcErrorCode, RpcRequest, RpcResponse, StatusInfo,
    StopPhaseKind, VdevMount, VdevStatus,
};
use ferraid_proto::status::{EventKind, Severity};
use ferraid_proto::telemetry::DiskOsSnapshot;

use crate::control::errors;
pub use crate::control::errors::{
    ClassifiedError, ExitClass, StructuredError, classify_error, classify_error_code,
    classify_error_exit, exit_class_for_rpc_code,
};
use crate::control::ipc::{self, HandlerAction, IpcHandler, RpcClientError, SocketRole};
use crate::control::systemd::{
    NOTIFY_SOCKET_ENV, sd_notify, sd_notify_ready, sd_notify_status, sd_notify_watchdog,
};
use ferraid_datapath::coordinator::{
    self, BootWaitEvent, CoordHandle, CoordRpcError, ExecuteOutcome, PeekHandle, StartOptions,
};
use ferraid_datapath::disk::fs_atomic::mon_group_gid;
use ferraid_datapath::disk::host_config::{
    effective_intent_dir, host_config_paths_for_pool, lookup_host_pool, matches_pool_selector,
    resolve_host_config_dirs, scan_host_configs_in_dirs,
};
use ferraid_datapath::disk::mountinfo;
use ferraid_datapath::disk::pool_lock::{
    ADMIN_SOCK_FILENAME, DEFAULT_BY_FERRAID_DIR, MON_SOCK_FILENAME, PoolLockGuard, PoolLockedError,
    RuntimeMeta, admin_sock_path, meta_json_path, mon_sock_path, pool_lock_path, read_ublk_table,
    remove_pool_symlinks, remove_runtime_meta, remove_ublk_table, resolve_run_dir,
    scan_runtime_pools, ublk_json_path, validate_safe_name, write_runtime_meta,
};
use ferraid_datapath::disk::probe::{probe_device_configs, probe_pools_in};
use ferraid_datapath::disk::rebuild_state::{read_rebuild_state, rebuild_state_path};
use ferraid_datapath::disk::select::{PoolLocality, PoolSelectError, classify_pool_locality};
use ferraid_datapath::ublk::array_target::{self, UblkRecoveryContext};

// ---- Structured CLI exit codes ---------------------------------------------

/// Exit code `0`: healthy / success.
pub const EXIT_OK: u8 = 0;
/// Exit code `1`: error / usage / permission denied / not found.
pub const EXIT_ERR: u8 = 1;
/// Exit code `2`: needs operator attention (`status`).
pub const EXIT_ATTENTION: u8 = 2;
/// Exit code `3`: busy / conflict (mounted vdevs, flock held, stale plan,
/// unimported foreign pool).
pub const EXIT_CONFLICT: u8 = 3;

/// Typed CLI error carrying an exact exit code and optional structured
/// [`ConflictReason`].
#[derive(Debug, Clone)]
pub struct CliExitError {
    pub code: u8,
    pub message: String,
    pub conflict: Option<ConflictReason>,
}

impl CliExitError {
    pub fn conflict(message: impl Into<String>, reason: Option<ConflictReason>) -> Self {
        Self {
            code: EXIT_CONFLICT,
            message: message.into(),
            conflict: reason,
        }
    }

    pub fn error(message: impl Into<String>) -> Self {
        Self {
            code: EXIT_ERR,
            message: message.into(),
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

// ---- Signal handling -------------------------------------------------------

static SIGNAL_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Process-permanent non-blocking `eventfd` used by signal handlers and IPC
/// `Stop` to wake both boot recovery (`BootWaiter::wait_timeout_or_wake`) and
/// the main serve loop (`wait_for_stop_signal`). Never closed once created so
/// async-signal writes can never race with `close(2)` / fd reuse (`P1-9`).
static SIGNAL_WAKE_FD: OnceLock<i32> = OnceLock::new();
const FORCE_QUIT_AFTER: usize = 3;

pub fn reset_signal_counter() {
    SIGNAL_COUNT.store(0, Ordering::SeqCst);
}

pub fn signalled() -> bool {
    SIGNAL_COUNT.load(Ordering::Relaxed) > 0
}

fn ensure_signal_wake_fd() -> Result<i32> {
    if let Some(&fd) = SIGNAL_WAKE_FD.get() {
        return Ok(fd);
    }
    // Safety: standard Linux `eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)`.
    let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    ensure!(
        fd >= 0,
        "create signal wake eventfd: {}",
        std::io::Error::last_os_error()
    );
    match SIGNAL_WAKE_FD.set(fd) {
        Ok(()) => Ok(fd),
        Err(_) => {
            // Another thread won initialization; close our unused fd immediately.
            // Safety: `fd` was never published to `SIGNAL_WAKE_FD`.
            unsafe {
                let _ = libc::close(fd);
            }
            Ok(*SIGNAL_WAKE_FD.get().expect("SIGNAL_WAKE_FD initialized"))
        }
    }
}

fn wake_signal_loop() {
    if let Some(&fd) = SIGNAL_WAKE_FD.get() {
        let val: u64 = 1;
        // Safety: `fd` is a process-permanent `EFD_NONBLOCK` eventfd (never closed);
        // 8-byte `write` on eventfd is async-signal-safe on Linux.
        unsafe {
            let _ = libc::write(fd, (&raw const val).cast::<libc::c_void>(), 8);
        }
    }
}

fn drain_signal_wake_fd(fd: i32) {
    let mut buf = 0u64;
    // Safety: `fd` is a process-permanent `EFD_NONBLOCK` eventfd.
    unsafe {
        let _ = libc::read(fd, (&raw mut buf).cast::<libc::c_void>(), 8);
    }
}

/// RAII guard installing async-signal-safe `sigaction(2)` handlers for
/// `SIGINT`/`SIGTERM` backed by the process-permanent [`SIGNAL_WAKE_FD`], and
/// restoring the previous signal dispositions on [`Drop`].
struct SignalHandlerGuard {
    wake_fd: i32,
    prev_sigint: libc::sigaction,
    prev_sigterm: libc::sigaction,
}

impl SignalHandlerGuard {
    fn install() -> Result<Self> {
        let wake_fd = ensure_signal_wake_fd()?;
        drain_signal_wake_fd(wake_fd);
        reset_signal_counter();

        // Safety: zeroed `sigaction` populated with `on_signal` and empty mask
        // (`SA_RESTART` intentionally omitted so `poll(2)` wakes promptly).
        let mut sa: libc::sigaction = unsafe { std::mem::zeroed() };
        sa.sa_sigaction = on_signal as *const () as libc::sighandler_t;
        unsafe {
            libc::sigemptyset(&mut sa.sa_mask);
        }
        sa.sa_flags = 0;

        let mut prev_sigint: libc::sigaction = unsafe { std::mem::zeroed() };
        let mut prev_sigterm: libc::sigaction = unsafe { std::mem::zeroed() };

        // Safety: valid `sigaction` pointers for `SIGINT` and `SIGTERM`.
        if unsafe { libc::sigaction(libc::SIGINT, &sa, &mut prev_sigint) } != 0 {
            return Err(std::io::Error::last_os_error()).context("install SIGINT handler");
        }
        if unsafe { libc::sigaction(libc::SIGTERM, &sa, &mut prev_sigterm) } != 0 {
            let err = std::io::Error::last_os_error();
            // Roll back SIGINT disposition on partial install failure.
            unsafe {
                let _ = libc::sigaction(libc::SIGINT, &prev_sigint, std::ptr::null_mut());
            }
            return Err(err).context("install SIGTERM handler");
        }

        Ok(Self {
            wake_fd,
            prev_sigint,
            prev_sigterm,
        })
    }

    fn wake_fd(&self) -> i32 {
        self.wake_fd
    }
}

impl Drop for SignalHandlerGuard {
    fn drop(&mut self) {
        // Safety: restore previous signal dispositions saved by `install()`.
        // `self.wake_fd` is process-permanent and intentionally NEVER closed.
        unsafe {
            let _ = libc::sigaction(libc::SIGINT, &self.prev_sigint, std::ptr::null_mut());
            let _ = libc::sigaction(libc::SIGTERM, &self.prev_sigterm, std::ptr::null_mut());
        }
    }
}

fn wait_for_stop_signal(stop_requested: &AtomicBool, wake_fd: i32) {
    while !signalled() && !stop_requested.load(Ordering::Acquire) {
        let mut pfd = libc::pollfd {
            fd: wake_fd,
            events: libc::POLLIN,
            revents: 0,
        };
        // Safety: single stack `pollfd`, infinite wait until eventfd readable or signal.
        let rc = unsafe { libc::poll(&mut pfd, 1, -1) };
        if rc > 0 && (pfd.revents & libc::POLLIN) != 0 {
            drain_signal_wake_fd(wake_fd);
        }
    }
}

extern "C" fn on_signal(_sig: libc::c_int) {
    // Safety: `__errno_location()` is async-signal-safe on Linux; preserve
    // thread-local `errno` across `libc::write` / `wake_signal_loop`.
    let saved_errno = unsafe { *libc::__errno_location() };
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
    unsafe {
        *libc::__errno_location() = saved_errno;
    }
}

/// Shared structured conflict refusal for foreign (unimported) pools (exit 3).
fn foreign_pool_error(pool_name: &str, pool_guid: Guid) -> anyhow::Error {
    CliExitError::conflict(
        format!(
            "pool '{}' ({}) is a foreign pool (not imported on this host); \
             run `ferraid pool import {}` first",
            pool_name,
            &pool_guid.to_hex()[..12],
            pool_name
        ),
        Some(ConflictReason::ForeignPoolNotImported { pool_guid }),
    )
    .into()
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
    pub config_epoch: u64,
    pub locality: PoolLocality,
    pub member_paths: BTreeMap<Guid, String>,
    pub config_replica_count: usize,
    pub config_redundancy_warning: Option<String>,
    /// True when `<pools_base>/<pool_guid>/rebuild.state` exists and targets a
    /// currently failed member (interrupted disk rebuild pending resume).
    pub rebuild_pending: bool,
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
/// `<dir>/*/config.img` across equal `host_config_dirs`), merged by `pool_guid`.
/// Strictly read-only (zero member block-device IO).
pub fn discover_local_pools(run_dir: &Path, host_config_dirs: &[PathBuf]) -> Vec<KnownPool> {
    let mut by_guid: BTreeMap<Guid, KnownPool> = BTreeMap::new();
    let host_dirs = resolve_host_config_dirs(host_config_dirs);
    let intent_base = effective_intent_dir(None, &host_dirs);

    // 1. Local stopped / registered host configs (`<dir>/*/config.img`).
    for (_path, env) in scan_host_configs_in_dirs(&host_dirs) {
        let guid = env.meta.array_guid.as_guid();
        let redundancy_warning = if env.meta.config_placement == ConfigPlacement::Host {
            let paths = host_config_paths_for_pool(&host_dirs, guid);
            let copies = paths.iter().filter(|p| p.is_file()).count();
            if copies <= 1 {
                let parity_count = env.meta.members_of(MemberRole::Parity).count();
                Some(format!(
                    "SingleConfigCopy: host-only config placement with P={parity_count} parity has only {copies} config.img copy (pass repeatable --host-config-dir <DIR>)"
                ))
            } else {
                None
            }
        } else {
            None
        };
        let admin_sock = admin_sock_path(run_dir, guid);
        let mon_sock = mon_sock_path(run_dir, guid);
        let rebuild_pending = read_rebuild_state(&rebuild_state_path(&intent_base, &guid.to_hex()))
            .ok()
            .flatten()
            .is_some_and(|st| {
                st.array_guid.as_guid() == guid
                    && env.meta.members.iter().any(|m| {
                        m.state == MemberState::Failed
                            && m.role() == st.member_role
                            && m.part_uuid == st.old_part_uuid
                    })
            });
        let candidate = KnownPool {
            pool_guid: guid,
            pool_name: env.meta.array_name.to_string(),
            is_live: false,
            runtime_meta: None,
            admin_sock,
            mon_sock,
            meta: Some(env.meta),
            config_seqno: env.seqno,
            config_epoch: env.epoch,
            locality: PoolLocality::Local,
            member_paths: BTreeMap::new(),
            config_replica_count: 0,
            config_redundancy_warning: redundancy_warning,
            rebuild_pending,
        };
        match by_guid.get_mut(&guid) {
            Some(existing)
                if existing.meta.is_some()
                    && (existing.config_seqno, existing.config_epoch)
                        >= (candidate.config_seqno, candidate.config_epoch) => {}
            Some(existing) => {
                let was_live = existing.is_live;
                *existing = candidate;
                existing.is_live |= was_live;
            }
            None => {
                by_guid.insert(guid, candidate);
            }
        }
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
                existing.is_live |= is_live;
                if is_live {
                    existing.admin_sock = admin_sock;
                    existing.mon_sock = mon_sock;
                    existing.pool_name = rmeta.pool_name.clone();
                    existing.runtime_meta = Some(rmeta);
                } else if existing.runtime_meta.is_none() {
                    existing.admin_sock = admin_sock;
                    existing.mon_sock = mon_sock;
                    existing.runtime_meta = Some(rmeta);
                }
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
                        config_epoch: 0,
                        locality: PoolLocality::Local,
                        member_paths: BTreeMap::new(),
                        config_replica_count: 0,
                        config_redundancy_warning: None,
                        rebuild_pending: false,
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
    host_config_dirs: &[PathBuf],
    scan_dir: Option<&Path>,
    include_device_scan: bool,
) -> Result<Vec<KnownPool>> {
    let host_dirs = resolve_host_config_dirs(host_config_dirs);
    let mut pools: BTreeMap<Guid, KnownPool> = BTreeMap::new();

    for kp in discover_local_pools(run_dir, &host_dirs) {
        pools.insert(kp.pool_guid, kp);
    }

    let explicit_scan = scan_dir.is_some();

    if include_device_scan || explicit_scan {
        let groups = match probe_pools_in(scan_dir) {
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
                config_epoch: 0,
                locality: classify_pool_locality(guid, &host_dirs),
                member_paths: BTreeMap::new(),
                config_replica_count: 0,
                config_redundancy_warning: None,
                rebuild_pending: false,
            });
            if entry.meta.is_none()
                || (group.seqno, group.epoch) > (entry.config_seqno, entry.config_epoch)
            {
                entry.config_seqno = group.seqno;
                entry.config_epoch = group.epoch;
                if entry.pool_name.is_empty() || !entry.is_live {
                    entry.pool_name = group.meta.array_name.to_string();
                }
                entry.meta = Some(group.meta);
            }
            entry.config_replica_count += group.member_paths.len();
            if let Some(ref meta) = entry.meta {
                for (p, meta_part_uuid_opt) in group.member_paths {
                    if let Some(mpu) = meta_part_uuid_opt
                        && let Some(m) = meta
                            .members
                            .iter()
                            .find(|m| m.meta_part_uuid.map(|u| u.as_guid()) == Some(mpu))
                    {
                        entry
                            .member_paths
                            .insert(m.part_uuid.as_guid(), p.display().to_string());
                    }
                }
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

/// Resolve a live running pool from a pre-discovered pool slice.
///
/// When `query.is_none() && allow_auto_single`, auto-picks the sole live pool
/// even if one or more stopped pools are also registered on this host (`P2-K1`).
pub fn resolve_live_pool_from(
    pools: &[KnownPool],
    query: Option<&str>,
    allow_auto_single: bool,
) -> Result<KnownPool> {
    if query.is_none() && allow_auto_single {
        let live_only: Vec<KnownPool> = pools.iter().filter(|p| p.is_live).cloned().collect();
        if live_only.len() == 1 {
            return Ok(live_only.into_iter().next().unwrap());
        }
        if live_only.len() > 1 {
            return Ok(match_pool_in_list(&live_only, None, true)?.clone());
        }
        let target = match_pool_in_list(pools, None, true)?.clone();
        ensure!(
            target.is_live,
            "pool '{}' is not running (run `ferraid up {}` first)",
            target.pool_name,
            target.pool_name
        );
        return Ok(target);
    }

    let target = match_pool_in_list(pools, query, allow_auto_single)?.clone();
    ensure!(
        target.is_live,
        "pool '{}' is not running (run `ferraid up {}` first)",
        target.pool_name,
        target.pool_name
    );
    Ok(target)
}

/// Resolve a live running pool's control sockets (`<run_dir>/pools/<guid>/{admin,mon}.sock`).
pub fn resolve_live_pool(
    query: Option<&str>,
    allow_auto_single: bool,
    run_dir: &Path,
    host_config_dirs: &[PathBuf],
) -> Result<KnownPool> {
    let pools = discover_local_pools(run_dir, host_config_dirs);
    resolve_live_pool_from(&pools, query, allow_auto_single)
}

// ---- PoolService (shared by `ferraid serve` and `ferraid up --foreground`) --

/// Configuration for [`PoolService::run`] / [`PoolService::serve_with_progress`].
#[derive(Debug, Clone)]
pub struct PoolServiceConfig {
    pub pool: String,
    /// When set (`ferraid serve <pool_guid>`), [`PoolLockGuard`] is acquired
    /// strictly as Step 1 BEFORE any host-config scan or disk I/O (`P2-K6`).
    pub required_guid: Option<PoolGuid>,
    pub run_dir: Option<PathBuf>,
    pub host_config_dirs: Vec<PathBuf>,
    pub by_ferraid_dir: Option<PathBuf>,
    pub devices: Vec<PathBuf>,
    pub scan_dir: Option<PathBuf>,
    pub intent_log_dir: Option<PathBuf>,
    pub allow_degraded: bool,
    pub read_only: bool,
    pub external_intent_policy: ExternalIntentErrorPolicy,
}

impl PoolServiceConfig {
    #[cfg(test)]
    pub fn for_pool(pool: impl Into<String>) -> Self {
        Self {
            pool: pool.into(),
            required_guid: None,
            run_dir: None,
            host_config_dirs: Vec::new(),
            by_ferraid_dir: None,
            devices: Vec::new(),
            scan_dir: None,
            intent_log_dir: None,
            allow_degraded: false,
            read_only: false,
            external_intent_policy: ExternalIntentErrorPolicy::DegradeIntent,
        }
    }
}

const RECENT_EVENTS_COUNT: usize = 10;

/// Single-pass `/proc/self/mountinfo` lookup across all `bdev_paths` (`P2-K3`).
/// Parses `mountinfo_path` at most once regardless of vdev count.
fn collect_vdev_mounts(bdev_paths: &[&str], mountinfo_path: &Path) -> Vec<Vec<VdevMount>> {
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
/// lock-free [`AtomicDiskTelemetry`] / [`AtomicIoClassHist`], and a single-pass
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
                    HandlerAction::Reply(RpcResponse::Accepted { job })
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
    Ok(())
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

/// Shared runtime runner powering both `ferraid serve <pool_guid>` and
/// `ferraid up <pool> --foreground`.
pub struct PoolService;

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
        let host_dirs = resolve_host_config_dirs(&cfg.host_config_dirs);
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
        //    GUID prefix) from equal host configs or explicit/scanned devices.
        let matched_host = lookup_host_pool(&query, &host_dirs)?;

        let (devices, scan_dir, probed_meta, discovered_guid) = if !cfg.devices.is_empty() {
            let probed = probe_device_configs(&cfg.devices);
            let guid = probed.as_ref().map(|(g, _)| *g);
            (cfg.devices.clone(), None, probed, guid)
        } else if let Some(ref env) = matched_host {
            let guid = env.meta.array_guid.as_guid();
            (
                Vec::new(),
                cfg.scan_dir.clone(),
                Some((guid, env.meta.clone())),
                Some(guid),
            )
        } else {
            // Single read-only scan across host configs and explicit `--scan-dir`
            // (or `/sys/block`).
            let all_on_disk =
                discover_all_pools(&run_dir, &host_dirs, cfg.scan_dir.as_deref(), true)?;
            let found = match_pool_in_list(&all_on_disk, Some(&query), false)?;
            if found.locality == PoolLocality::Foreign {
                return Err(foreign_pool_error(&found.pool_name, found.pool_guid));
            }
            let probed = found.meta.clone().map(|m| (found.pool_guid, m));
            (
                Vec::new(),
                cfg.scan_dir.clone(),
                probed,
                Some(found.pool_guid),
            )
        };

        // 2. Pre-flight safety gates BEFORE opening/modifying any disk:
        //    - Validate pool name (`validate_safe_name`)
        //    - Refuse `PoolLocality::Foreign` (exit 3)
        let pre_meta: Option<&ArrayMeta> = matched_host
            .as_ref()
            .map(|e| &e.meta)
            .or_else(|| probed_meta.as_ref().map(|(_, m)| m));

        if let Some(meta) = pre_meta {
            if !matches_pool_selector(&query, &meta.array_name, &meta.array_guid.as_guid()) {
                bail!(
                    "the given devices belong to pool '{}' ({}), not '{query}'",
                    meta.array_name,
                    &meta.array_guid.to_hex()[..12]
                );
            }
            validate_safe_name(&meta.array_name).context("invalid pool name in config")?;
            if classify_pool_locality(meta.array_guid.as_guid(), &host_dirs)
                == PoolLocality::Foreign
            {
                return Err(foreign_pool_error(
                    &meta.array_name,
                    meta.array_guid.as_guid(),
                ));
            }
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
                    "pool '{query}' not found in host config directories or provided devices"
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
        start_opts.allow_degraded = cfg.allow_degraded;
        start_opts.read_only = cfg.read_only;
        start_opts.allow_foreign = false;
        start_opts.host_config_dirs = host_dirs.clone();
        start_opts.intent_log_dir = cfg.intent_log_dir.clone();
        start_opts.scan_dir = scan_dir;
        start_opts.external_intent_policy = cfg.external_intent_policy;

        // 4. Boot coordinator (opens member devices exclusively and begins
        //    crash/initial parity recovery asynchronously).
        let boot = coordinator::spawn_with_options(devices, start_opts)?;
        // Post-open verification under `pool.lock` + `UringDev` exclusive `flock`s:
        // reject any GUID drift or foreign-pool substitution.
        if boot.meta.array_guid.as_guid() != locked_guid {
            let got = boot.meta.array_guid.as_guid();
            abort_boot(boot);
            bail!(
                "assembled pool GUID {} does not match pre-locked pool GUID {}; \
                 aborting after device change",
                &got.to_hex()[..12],
                &locked_guid.to_hex()[..12]
            );
        }
        if classify_pool_locality(boot.meta.array_guid.as_guid(), &host_dirs)
            == PoolLocality::Foreign
        {
            let g = boot.meta.array_guid.as_guid();
            let name = boot.meta.array_name.to_string();
            abort_boot(boot);
            return Err(foreign_pool_error(&name, g));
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
        if let Err(e) = validate_safe_name(&boot.meta.array_name) {
            abort_boot(boot);
            return Err(e.context("invalid pool name in assembled config"));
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
        let _ = sd_notify_status(&format!("recovering pool '{array_name}'"));

        println!("control socket: {}", admin_sock.display());
        println!("monitor socket: {}", mon_sock.display());
        {
            let snap = boot.peek.snapshot();
            if let Some(op) = snap.status.op(OpKind::Recovery) {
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
        }

        // 7. Drive crash/initial parity recovery to completion BEFORE touching ublk,
        //    waking immediately on `SIGINT`/`SIGTERM` or IPC `Stop` (`P2-K4`).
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
                    if let Some(op) = snap.status.op(OpKind::Recovery) {
                        let p = op.progress();
                        let _ = sd_notify_status(&format!(
                            "recovering dirty regions ({}/{})",
                            p.cursor, p.total
                        ));
                        on_progress(RecoveryProgressTick::Progress {
                            region_size: snap.status.region_size,
                            progress: p,
                        });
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
                if m.role == ferraid_core::meta::MemberRole::Parity {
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

        // 10. Serve until graceful `Stop` or SIGINT/SIGTERM via async-signal-safe eventfd poll.
        wait_for_stop_signal(&stop_requested, wake_fd);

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

/// Validate a local pool and start `ferraid@<pool_guid>.service` via
/// `systemctl start`, returning a structured [`UpOutcome`] without writing
/// directly to stdout.
pub fn cmd_up_with_outcome<F>(cfg: PoolServiceConfig, on_starting: F) -> Result<UpOutcome>
where
    F: FnOnce(&str, &str),
{
    let run_dir = resolve_run_dir(cfg.run_dir.as_deref());

    // Refuse foreign pools before touching systemd.
    let all = discover_all_pools(
        &run_dir,
        &cfg.host_config_dirs,
        cfg.scan_dir.as_deref(),
        true,
    )?;
    let target = match_pool_in_list(&all, Some(&cfg.pool), false)?;
    if target.locality == PoolLocality::Foreign {
        return Err(foreign_pool_error(&target.pool_name, target.pool_guid));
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

    if cfg.allow_degraded
        || cfg.read_only
        || !cfg.devices.is_empty()
        || cfg.intent_log_dir.is_some()
        || cfg.by_ferraid_dir.is_some()
        || cfg.external_intent_policy != ExternalIntentErrorPolicy::DegradeIntent
    {
        bail!(
            "runtime override flags (--allow-degraded/--read-only/--device/--intent-log-dir/\
             --by-ferraid-dir/--intent-error-policy) cannot be forwarded to systemd; pass \
             --foreground or configure a ferraid@{}.service drop-in",
            target.pool_guid.to_hex()
        );
    }

    let unit = format!("ferraid@{}.service", target.pool_guid.to_hex());
    on_starting(&unit, &target.pool_name);
    let status = Command::new("systemctl")
        .args(["start", &unit])
        .status()
        .with_context(|| {
            format!("invoke `systemctl start {unit}` (use --foreground without systemd)")
        })?;
    if !status.success() {
        bail!("`systemctl start {unit}` failed with {status}");
    }
    Ok(UpOutcome {
        pool: target.pool_name.clone(),
        array_guid: target.pool_guid,
        unit,
    })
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
    let ublk_path = ublk_json_path(run_dir, pool_guid);
    let Some(table) = read_ublk_table(&ublk_path)? else {
        return Ok(None);
    };
    let deleted = array_target::force_delete_quiesced_vdevs_checked(&table, lock)?;
    let _ = remove_ublk_table(&ublk_path);
    let _ = remove_runtime_meta(&meta_json_path(run_dir, pool_guid));
    let _ = std::fs::remove_file(admin_sock_path(run_dir, pool_guid));
    let _ = std::fs::remove_file(mon_sock_path(run_dir, pool_guid));
    if let Some(base) = default_by_ferraid_dir(by_ferraid_dir) {
        let _ = remove_pool_symlinks(&base, pool_name);
    }
    Ok(Some(deleted))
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
    host_config_dirs: &[PathBuf],
    by_ferraid_dir: Option<&Path>,
    mut on_phase: F,
) -> Result<DownOutcome>
where
    F: FnMut(StopPhaseKind, &str),
{
    let run_dir = resolve_run_dir(run_dir);
    let pools = discover_local_pools(&run_dir, host_config_dirs);
    let target = match_pool_in_list(&pools, Some(pool), false)?.clone();

    if !target.is_live {
        // Crash-loop cleanup path: acquire `PoolLockGuard` FIRST so a worker
        // starting up (holding `pool.lock` before binding `admin.sock`) is
        // never clobbered, then re-read `ublk.json` under the lock (`P0-6`).
        if force {
            let lock_path = pool_lock_path(&run_dir, target.pool_guid);
            let lock = match PoolLockGuard::acquire(&lock_path) {
                Ok(g) => g,
                Err(e) => {
                    if let Some(locked) = e.downcast_ref::<PoolLockedError>() {
                        return Ok(DownOutcome::Conflict(ConflictReason::PoolLocked {
                            holder_pid: locked.holder_pid,
                        }));
                    }
                    return Err(e);
                }
            };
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
        return Err(anyhow::Error::from(RpcClientError::NotRunning {
            path: target.admin_sock,
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "socket not live"),
        })
        .context(format!("pool '{}' is not running", target.pool_name)));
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
            Err(e) if e.is_disconnected() => {
                return Ok(DownOutcome::Stopped {
                    pool_name: target.pool_name,
                });
            }
            Err(e) => return Err(e.into()),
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
            && validate_safe_name(&entry.label).is_ok()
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
    use super::*;
    use crate::admin::pool_admin;
    use crate::admin::pool_create::{self, CreateOptions, DataInitMode};
    use crate::test_support::{
        make_disk, sample_array_status, sample_member_status, short_tempdir, tempdir,
        write_test_runtime_meta,
    };
    use ferraid_core::file_dev::FileDev;
    use ferraid_datapath::disk::pool_lock::{
        UBLK_TABLE_SCHEMA_VERSION, UblkDeviceEntry, UblkRecoveryTable, write_ublk_table,
    };
    use ferraid_proto::rpc::{ConfirmFlags, PlanAction};

    /// Serializes any test that installs process-global `SIGINT`/`SIGTERM` handlers.
    static SIGNAL_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn known(name: &str, guid_byte: u8, live: bool) -> KnownPool {
        let g = Guid([guid_byte; 16]);
        KnownPool {
            pool_guid: g,
            pool_name: name.into(),
            is_live: live,
            runtime_meta: None,
            admin_sock: PathBuf::from(format!("/run/ferraid/pools/{}/admin.sock", g.to_hex())),
            mon_sock: PathBuf::from(format!("/run/ferraid/pools/{}/mon.sock", g.to_hex())),
            meta: None,
            config_seqno: 1,
            config_epoch: 0,
            locality: PoolLocality::Local,
            member_paths: BTreeMap::new(),
            config_replica_count: 0,
            config_redundancy_warning: None,
            rebuild_pending: false,
        }
    }

    #[test]
    fn target_resolution_exact_prefix_ambiguous_and_auto_single() {
        let g1 = Guid([0xab; 16]);
        let mut g2_bytes = [0xab; 16];
        g2_bytes[15] = 0xcd;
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
        let dir = tempdir();
        let guid = Guid([0x42; 16]);
        write_test_runtime_meta(dir.path(), guid, "tank", 9999);
        let table = UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: guid.to_hex(),
            recovery_reissue: true,
            devices: vec![
                UblkDeviceEntry {
                    member_guid: Guid([0x01; 16]).to_hex(),
                    label: "data-0".into(),
                    dev_id: 3,
                    size_bytes: 1 << 30,
                },
                UblkDeviceEntry {
                    member_guid: Guid([0x02; 16]).to_hex(),
                    label: "data-1".into(),
                    dev_id: 7,
                    size_bytes: 1 << 30,
                },
            ],
        };
        write_ublk_table(&ublk_json_path(dir.path(), guid), &table).unwrap();

        assert_eq!(
            udev_link_lookup("ublkb3", dir.path()).unwrap(),
            Some(("tank".into(), "data-0".into()))
        );
        assert_eq!(
            udev_link_lookup("/dev/ublkb7", dir.path()).unwrap(),
            Some(("tank".into(), "data-1".into()))
        );
        assert_eq!(udev_link_lookup("ublkb99", dir.path()).unwrap(), None);
        assert_eq!(udev_link_lookup("sda1", dir.path()).unwrap(), None);
    }

    #[test]
    fn classify_exit_codes_for_locks_foreign_and_conflicts() {
        use ferraid_datapath::disk::assemble::AssembleError;
        use ferraid_datapath::disk::device::BackingOpenError;

        let locked_err: anyhow::Error = PoolLockedError {
            path: PathBuf::from("/tmp/pool.lock"),
            holder_pid: Some(42),
        }
        .into();
        assert_eq!(classify_error_exit(&locked_err), EXIT_CONFLICT);

        let foreign_err: anyhow::Error = CliExitError::conflict(
            "foreign pool",
            Some(ConflictReason::ForeignPoolNotImported {
                pool_guid: Guid([0x11; 16]),
            }),
        )
        .into();
        assert_eq!(classify_error_exit(&foreign_err), EXIT_CONFLICT);

        let plain_err = anyhow::anyhow!("pool 'missing' not found");
        assert_eq!(classify_error_exit(&plain_err), EXIT_ERR);

        let flock_err: anyhow::Error = BackingOpenError::FlockContention {
            path: PathBuf::from("/dev/loop0"),
        }
        .into();
        assert_eq!(classify_error_exit(&flock_err), EXIT_CONFLICT);

        let kernel_held_err: anyhow::Error =
            AssembleError::LockContention(BackingOpenError::KernelExclusiveBusy {
                path: PathBuf::from("/dev/sda"),
            })
            .into();
        assert_eq!(classify_error_exit(&kernel_held_err), EXIT_CONFLICT);

        let assemble_foreign_err: anyhow::Error = AssembleError::ForeignPool {
            pool_name: "nomad".into(),
            pool_guid: Guid([0x11; 16]),
            detail: "pool 'nomad' is foreign".into(),
        }
        .into();
        assert_eq!(classify_error_exit(&assemble_foreign_err), EXIT_CONFLICT);
    }

    #[test]
    fn pool_service_refuses_foreign_pool_and_held_lock_with_exit_3() {
        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let orig_host = dir.path().join("orig_host");
        let local_host = dir.path().join("local_host");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&orig_host).unwrap();
        std::fs::create_dir_all(&local_host).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        for p in [&d0, &p0] {
            make_disk(p, 20 << 20);
        }
        let rep = pool_create::format_pool_with_options(
            "guardpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![orig_host.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        // 1. Foreign pool (not registered in `local_host`) refused with exit 3.
        let mut foreign_cfg = PoolServiceConfig::for_pool("guardpool");
        foreign_cfg.run_dir = Some(run_dir.clone());
        foreign_cfg.host_config_dirs = vec![local_host];
        foreign_cfg.devices = vec![d0.clone(), p0.clone()];
        let err = PoolService::run(foreign_cfg).unwrap_err();
        assert_eq!(classify_error_exit(&err), EXIT_CONFLICT, "err: {err:#}");

        // 2. Local pool whose `pool.lock` is held refused with exit 3 BEFORE opening disks.
        let lock_path = pool_lock_path(&run_dir, rep.array_guid);
        let _held = PoolLockGuard::acquire(&lock_path).unwrap();
        let mut locked_cfg = PoolServiceConfig::for_pool("guardpool");
        locked_cfg.run_dir = Some(run_dir.clone());
        locked_cfg.host_config_dirs = vec![orig_host];
        locked_cfg.devices = vec![d0, p0];
        let err2 = PoolService::run(locked_cfg).unwrap_err();
        assert_eq!(classify_error_exit(&err2), EXIT_CONFLICT, "err: {err2:#}");
    }

    #[test]
    fn offline_rename_recover_and_wipe_end_to_end() {
        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("var");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        for p in [&d0, &p0] {
            make_disk(p, 20 << 20);
        }
        let created = pool_create::format_pool_with_options(
            "alpha",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![host_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let devs = vec![d0.clone(), p0.clone()];
        let rr = pool_admin::rename_pool_offline(
            "alpha",
            "beta",
            &devs,
            std::slice::from_ref(&host_dir),
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(rr.old_name, "alpha");
        assert_eq!(rr.new_name, "beta");

        let rec = pool_admin::recover_pool_offline(
            "beta",
            &devs,
            std::slice::from_ref(&host_dir),
            Some(&run_dir),
        )
        .unwrap();
        assert!(rec.new_seqno > rec.prev_seqno);

        // Wrong --confirm-pool must refuse wipe.
        assert!(
            pool_admin::wipe_devices_for_pool(
                std::slice::from_ref(&p0),
                "wrongpool",
                std::slice::from_ref(&host_dir),
                Some(&run_dir)
            )
            .is_err()
        );

        // Matching GUID prefix wipes parity GPT cleanly.
        let prefix = &created.array_guid.to_hex()[..8];
        let wiped = pool_admin::wipe_devices_for_pool(
            std::slice::from_ref(&p0),
            prefix,
            std::slice::from_ref(&host_dir),
            Some(&run_dir),
        )
        .unwrap();
        assert_eq!(wiped.wiped_devices.len(), 1);
    }

    #[test]
    fn online_rpc_rejects_offline_action_and_executes_disk_fail() {
        let dir = tempdir();
        let host_dir = dir.path().join("var");
        std::fs::create_dir_all(&host_dir).unwrap();

        let d0 = dir.path().join("d0.img");
        let p0 = dir.path().join("p0.img");
        for p in [&d0, &p0] {
            make_disk(p, 20 << 20);
        }
        let created = pool_create::format_pool_with_options(
            "renpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![host_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();

        let mut opts = StartOptions::for_pool("renpool");
        opts.host_config_dirs = vec![host_dir];
        let boot = coordinator::spawn_with_options(vec![d0, p0], opts).unwrap();
        boot.waiter.wait().unwrap();
        assert_eq!(created.array_guid, boot.meta.array_guid.as_guid());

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

        // 1. PreviewPlan and Execute strictly reject offline-only actions.
        let rename_action = PlanAction::PoolRename {
            pool: "renpool".into(),
            new_name: "beta".into(),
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
            _ => panic!("expected InvalidRequest for PreviewPlan PoolRename"),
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
            _ => panic!("expected InvalidRequest for Execute PoolRename"),
        }

        // 2. Online PreviewPlan -> Execute DiskFail continues to succeed cleanly.
        let fail_action = PlanAction::DiskFail {
            disk: "data-0".into(),
        };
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

    fn seed_external_host_pool(host_dir: &Path, name: &str, guid: Guid) {
        use ferraid_core::config_store::{ConfigMirror, ReplicaId};
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberState,
            PoolGuid, PoolName,
        };
        use ferraid_datapath::disk::host_config::create_or_ensure_config_img;

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::Host,
            array_guid: PoolGuid::try_from(guid).unwrap(),
            array_name: PoolName::new(name).unwrap(),
            granule_size: 4096,
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    ferraid_core::meta::PayloadPartUuid::try_from(Guid(
                        [guid.0[0].wrapping_add(1); 16],
                    ))
                    .unwrap(),
                    ferraid_core::parity::DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    None,
                ),
                MemberMeta::new_parity(
                    ferraid_core::meta::PayloadPartUuid::try_from(Guid(
                        [guid.0[0].wrapping_add(2); 16],
                    ))
                    .unwrap(),
                    ferraid_core::parity::ParityKind::P,
                    MemberState::Ok,
                    1 << 20,
                    0,
                    None,
                    None,
                ),
            ],
            lineage: Vec::new(),
        };
        let host_paths = host_config_paths_for_pool(&[host_dir.to_path_buf()], guid);
        let mut replicas = Vec::with_capacity(host_paths.len());
        for (host_idx, p) in host_paths.into_iter().enumerate() {
            create_or_ensure_config_img(&p).unwrap();
            let dev = FileDev::open_locked(&p).unwrap();
            replicas.push((dev, ReplicaId::Host(host_idx)));
        }
        smol::block_on(ConfigMirror::<FileDev>::format(replicas, meta)).unwrap();
    }

    #[test]
    fn cmd_up_with_outcome_refuses_foreign_pool_before_systemctl() {
        let dir = tempdir();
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
            make_disk(p, 20 << 20);
        }
        let created = pool_create::format_pool_with_options(
            "foreignup",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &CreateOptions {
                config_placement: ConfigPlacement::All,
                data_init: DataInitMode::Fresh,
                host_config_dirs: vec![orig_host],
                ..Default::default()
            },
        )
        .unwrap();

        let mut cfg = PoolServiceConfig::for_pool("foreignup");
        cfg.run_dir = Some(run_dir);
        cfg.host_config_dirs = vec![local_host];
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
    fn cmd_up_with_outcome_refuses_already_live_pool_before_systemctl() {
        let run_dir_guard = short_tempdir();
        let dir = tempdir();
        let host_dir = dir.path().join("host");
        let scan_dir = dir.path().join("scan");
        std::fs::create_dir_all(&host_dir).unwrap();
        std::fs::create_dir_all(&scan_dir).unwrap();

        let guid = Guid([0x61; 16]);
        seed_external_host_pool(&host_dir, "liveup", guid);

        let admin_sock = admin_sock_path(run_dir_guard.path(), guid);
        let mon_sock = mon_sock_path(run_dir_guard.path(), guid);
        assert!(
            admin_sock.as_os_str().len() < 107,
            "socket path too long: {}",
            admin_sock.display()
        );
        let pid = std::process::id();
        write_test_runtime_meta(run_dir_guard.path(), guid, "liveup", pid);

        let server = ipc::serve_fn(&mon_sock, |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            _ => RpcResponse::Ok,
        })
        .unwrap();
        let _ = &admin_sock;

        let mut cfg = PoolServiceConfig::for_pool("liveup");
        cfg.run_dir = Some(run_dir_guard.path().to_path_buf());
        cfg.host_config_dirs = vec![host_dir];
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
        use ferraid_core::meta::MemberRole;
        use ferraid_datapath::coordinator::{AttachedVdevBinding, CoreSnapshot};
        use ferraid_datapath::io::metered_dev::{AtomicDiskTelemetry, AtomicIoClassHist};
        use ferraid_proto::status::{EventKind, Severity};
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

        let mut status = sample_array_status("peekpool", Guid([0x77; 16]));
        status.config_seqno = 4;
        status.parity_cover = 1 << 20;
        status.members = vec![
            sample_member_status(0x01, MemberRole::Data, 0, "/dev/null", 1 << 20),
            sample_member_status(0x02, MemberRole::Parity, 0, "/dev/null", 1 << 20),
        ];

        let snap = CoreSnapshot {
            snapshot_version: 3,
            boot_id: 987_654,
            started_at,
            status,
            disk_telemetry: vec![d_telem, p_telem],
            vdevs: vec![AttachedVdevBinding {
                dref: ferraid_core::disk_ref::DiskRef::Data(0),
                label: "data-0".into(),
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

        assert_eq!(info.recent_events.len(), 10);
        assert_eq!(info.recent_events[0].seq, 6);
        assert_eq!(info.recent_events[9].seq, 15);
    }

    #[test]
    fn down_force_refuses_orphan_cleanup_when_pool_lock_held() {
        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("host");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&host_dir).unwrap();

        let guid = Guid([0x82; 16]);
        seed_external_host_pool(&host_dir, "booting", guid);

        // Seed runtime `meta.json` and `ublk.json`, with NO sockets bound (simulating
        // a worker currently in early boot/recovery while holding `pool.lock`).
        let pid = std::process::id();
        write_test_runtime_meta(&run_dir, guid, "booting", pid);
        let ublk_path = ublk_json_path(&run_dir, guid);
        write_ublk_table(
            &ublk_path,
            &UblkRecoveryTable {
                schema_version: UBLK_TABLE_SCHEMA_VERSION,
                pool_guid: guid.to_hex(),
                recovery_reissue: true,
                devices: vec![UblkDeviceEntry {
                    member_guid: Guid([0x83; 16]).to_hex(),
                    label: "data-0".into(),
                    dev_id: 99,
                    size_bytes: 1 << 20,
                }],
            },
        )
        .unwrap();
        let meta_path = meta_json_path(&run_dir, guid);
        assert!(ublk_path.exists());
        assert!(meta_path.exists());

        // Hold `pool.lock` -> `down_pool(..., force: true)` MUST return Conflict(PoolLocked)
        // and leave runtime files completely untouched.
        let lock_path = pool_lock_path(&run_dir, guid);
        let _lock = PoolLockGuard::acquire(&lock_path).unwrap();

        let outcome = down_pool(
            "booting",
            true,
            5,
            Some(&run_dir),
            std::slice::from_ref(&host_dir),
            None,
            |_, _| {},
        )
        .unwrap();
        assert!(
            matches!(
                outcome,
                DownOutcome::Conflict(ConflictReason::PoolLocked { holder_pid: Some(p) }) if p == pid
            ),
            "expected Conflict(PoolLocked), got: {outcome:?}"
        );
        assert!(
            ublk_path.exists(),
            "ublk.json must remain untouched while pool.lock is held"
        );
        assert!(
            meta_path.exists(),
            "meta.json must remain untouched while pool.lock is held"
        );
    }

    #[test]
    fn signal_handler_guard_sequential_install_and_wakes_boot_waiter() {
        use ferraid_datapath::coordinator::test_boot_waiter_pair;

        fn current_sigaction(sig: libc::c_int) -> libc::sigaction {
            let mut cur: libc::sigaction = unsafe { std::mem::zeroed() };
            assert_eq!(
                unsafe { libc::sigaction(sig, std::ptr::null(), &mut cur) },
                0
            );
            cur
        }

        // glibc attaches internal `SA_RESTORER` (0x0400_0000) to `sa_flags` on
        // every `sigaction(2)` call; mask it when comparing logical flags.
        const SA_RESTORER: libc::c_int = 0x0400_0000;
        let logical_flags = |sa: &libc::sigaction| sa.sa_flags & !SA_RESTORER;

        let _serial = SIGNAL_TEST_LOCK.lock().unwrap();
        let prior_int = current_sigaction(libc::SIGINT);
        let prior_term = current_sigaction(libc::SIGTERM);
        let expected_handler = on_signal as *const () as libc::sighandler_t;

        // 1. Sequential install/drop cycles share the permanent eventfd (never closed)
        //    and cleanly install + restore exact prior signal dispositions on each drop.
        let first_fd = {
            let g1 = SignalHandlerGuard::install().unwrap();
            let fd = g1.wake_fd();
            assert!(fd >= 0);
            assert_eq!(
                current_sigaction(libc::SIGINT).sa_sigaction,
                expected_handler
            );
            assert_eq!(
                current_sigaction(libc::SIGTERM).sa_sigaction,
                expected_handler
            );
            drop(g1);
            let after_int = current_sigaction(libc::SIGINT);
            let after_term = current_sigaction(libc::SIGTERM);
            assert_eq!(after_int.sa_sigaction, prior_int.sa_sigaction);
            assert_eq!(logical_flags(&after_int), logical_flags(&prior_int));
            assert_eq!(after_term.sa_sigaction, prior_term.sa_sigaction);
            assert_eq!(logical_flags(&after_term), logical_flags(&prior_term));
            fd
        };
        {
            let g2 = SignalHandlerGuard::install().unwrap();
            assert_eq!(
                g2.wake_fd(),
                first_fd,
                "SIGNAL_WAKE_FD must be process-permanent and reused across guard lifetimes"
            );
            assert_eq!(
                current_sigaction(libc::SIGINT).sa_sigaction,
                expected_handler
            );
            assert_eq!(
                current_sigaction(libc::SIGTERM).sa_sigaction,
                expected_handler
            );
            drop(g2);
            assert_eq!(
                current_sigaction(libc::SIGINT).sa_sigaction,
                prior_int.sa_sigaction
            );
            assert_eq!(
                current_sigaction(libc::SIGTERM).sa_sigaction,
                prior_term.sa_sigaction
            );
        }

        // 2. Delivering SIGTERM while blocked in `BootWaiter::wait_timeout_or_wake`
        //    wakes immediately (< 2s vs 30s timeout) and sets `signalled()`.
        let guard = SignalHandlerGuard::install().unwrap();
        let wake_fd = guard.wake_fd();
        let (_ready_tx, waiter) = test_boot_waiter_pair().unwrap();

        let signal_thread = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(40));
            // Safety: `SignalHandlerGuard` is installed for `SIGTERM`; count=1
            // triggers `on_signal` -> `wake_signal_loop()` without `_exit`.
            unsafe {
                libc::raise(libc::SIGTERM);
            }
        });

        let t0 = Instant::now();
        let ev = waiter.wait_timeout_or_wake(Duration::from_secs(30), wake_fd);
        let elapsed = t0.elapsed();
        signal_thread.join().unwrap();

        assert!(
            matches!(ev, BootWaitEvent::Woken),
            "expected BootWaitEvent::Woken on SIGTERM, got non-Woken"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "SIGTERM must wake recovery wait promptly, took {elapsed:?}"
        );
        assert!(signalled());

        drop(guard);
        assert_eq!(
            current_sigaction(libc::SIGINT).sa_sigaction,
            prior_int.sa_sigaction
        );
        assert_eq!(
            current_sigaction(libc::SIGTERM).sa_sigaction,
            prior_term.sa_sigaction
        );
        drain_signal_wake_fd(first_fd);
        reset_signal_counter();
    }

    #[test]
    fn resolve_live_pool_auto_picks_sole_live_with_stopped_peers() {
        let live = known("tank", 0xaa, true);
        let stopped_a = known("backup", 0xbb, false);
        let stopped_b = known("archive", 0xcc, false);

        // 1 live + 2 stopped -> auto-pick succeeds and picks the sole live pool.
        let mixed = vec![stopped_a.clone(), live.clone(), stopped_b.clone()];
        let picked = resolve_live_pool_from(&mixed, None, true).unwrap();
        assert_eq!(picked.pool_guid, live.pool_guid);
        assert_eq!(picked.pool_name, "tank");

        // 2 live + 1 stopped -> refuses auto-pick as ambiguous over live pools.
        let live2 = known("fast", 0xdd, true);
        let two_live = vec![live.clone(), stopped_a.clone(), live2];
        let err = resolve_live_pool_from(&two_live, None, true).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("tank") && msg.contains("fast") && !msg.contains("backup"),
            "ambiguity error should list only live pools, got: {msg}"
        );

        // 0 live + 1 stopped -> clear "not running" error.
        let only_stopped = vec![stopped_a];
        let err = resolve_live_pool_from(&only_stopped, None, true).unwrap_err();
        assert!(format!("{err:#}").contains("not running"), "got: {err:#}");

        // End-to-end with real run_dir + host_dir (1 live + 1 stopped).
        let run_dir_guard = short_tempdir();
        let dir = tempdir();
        let host_dir = dir.path().join("host");
        std::fs::create_dir_all(&host_dir).unwrap();
        let g_live = Guid([0x91; 16]);
        let g_stop = Guid([0x92; 16]);
        seed_external_host_pool(&host_dir, "livepool", g_live);
        seed_external_host_pool(&host_dir, "stoppool", g_stop);
        write_test_runtime_meta(run_dir_guard.path(), g_live, "livepool", std::process::id());
        let mon_sock = mon_sock_path(run_dir_guard.path(), g_live);
        let srv = ipc::serve_fn(&mon_sock, |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            _ => RpcResponse::Ok,
        })
        .unwrap();

        let auto = resolve_live_pool(
            None,
            true,
            run_dir_guard.path(),
            std::slice::from_ref(&host_dir),
        )
        .unwrap();
        assert_eq!(auto.pool_guid, g_live);
        assert_eq!(auto.pool_name, "livepool");
        srv.shutdown().unwrap();
    }

    #[test]
    fn discover_pools_merges_by_seqno_and_epoch_and_preserves_is_live() {
        use ferraid_core::config_store::{ConfigMirror, ReplicaId};
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, DEFAULT_IO_ALIGN, MemberMeta, PoolName,
        };
        use ferraid_datapath::disk::host_config::create_or_ensure_config_img;

        let run_dir_guard = short_tempdir();
        let dir = tempdir();
        let host_dir_a = dir.path().join("host_a");
        let host_dir_b = dir.path().join("host_b");
        std::fs::create_dir_all(&host_dir_a).unwrap();
        std::fs::create_dir_all(&host_dir_b).unwrap();

        let guid = Guid([0x95; 16]);
        let make_meta = |name: &str| ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::Host,
            array_guid: PoolGuid::try_from(guid).unwrap(),
            array_name: PoolName::new(name).unwrap(),
            granule_size: 4096,
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    ferraid_core::meta::PayloadPartUuid::try_from(Guid([0x96; 16])).unwrap(),
                    ferraid_core::parity::DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    None,
                ),
                MemberMeta::new_parity(
                    ferraid_core::meta::PayloadPartUuid::try_from(Guid([0x97; 16])).unwrap(),
                    ferraid_core::parity::ParityKind::P,
                    MemberState::Ok,
                    1 << 20,
                    0,
                    None,
                    None,
                ),
            ],
            lineage: Vec::new(),
        };

        // Write seqno 1 (epoch 1) to host_a, and commit seqno 2 (epoch 2) to host_b.
        let path_a = host_config_paths_for_pool(std::slice::from_ref(&host_dir_a), guid)[0].clone();
        create_or_ensure_config_img(&path_a).unwrap();
        let dev_a = FileDev::open_locked(&path_a).unwrap();
        smol::block_on(ConfigMirror::<FileDev>::format(
            vec![(dev_a, ReplicaId::Host(0))],
            make_meta("oldname"),
        ))
        .unwrap();

        let path_b = host_config_paths_for_pool(std::slice::from_ref(&host_dir_b), guid)[0].clone();
        create_or_ensure_config_img(&path_b).unwrap();
        let dev_b = FileDev::open_locked(&path_b).unwrap();
        let mut mirror_b = smol::block_on(ConfigMirror::<FileDev>::format(
            vec![(dev_b, ReplicaId::Host(0))],
            make_meta("oldname"),
        ))
        .unwrap();
        smol::block_on(mirror_b.update(|m| {
            m.array_name = PoolName::new("newname").unwrap();
        }))
        .unwrap();
        drop(mirror_b);

        // Also seed a live runtime dir plus a second stale runtime dir with the same GUID.
        write_test_runtime_meta(run_dir_guard.path(), guid, "newname", std::process::id());
        let mon_sock = mon_sock_path(run_dir_guard.path(), guid);
        let srv = ipc::serve_fn(&mon_sock, |req| match req {
            RpcRequest::Ping => RpcResponse::Pong,
            _ => RpcResponse::Ok,
        })
        .unwrap();
        let stale_dir = run_dir_guard.path().join("pools").join("zzzz_stale_dup");
        std::fs::create_dir_all(&stale_dir).unwrap();
        write_runtime_meta(
            &stale_dir.join("meta.json"),
            &RuntimeMeta {
                pool_guid: guid.to_hex(),
                pool_name: "stale_dup".into(),
                pid: 999_999,
                boot_id: 1,
                protocol_version: PROTOCOL_VERSION,
                started_at_unix: 1,
            },
        )
        .unwrap();

        let discovered = discover_local_pools(run_dir_guard.path(), &[host_dir_a, host_dir_b]);
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].pool_guid, guid);
        assert_eq!(discovered[0].pool_name, "newname");
        assert_eq!(discovered[0].config_seqno, 2);
        assert!(discovered[0].config_epoch >= 2);
        assert!(
            discovered[0].is_live,
            "stale duplicate runtime entry must NOT clobber is_live=true"
        );
        assert_eq!(discovered[0].mon_sock, mon_sock);
        srv.shutdown().unwrap();
    }

    #[test]
    fn serve_acquires_pool_lock_as_step_one_before_host_or_disk_io() {
        let dir = tempdir();
        let run_dir = dir.path().join("run");
        let missing_host = dir.path().join("nonexistent_host_dir");
        std::fs::create_dir_all(&run_dir).unwrap();

        let guid = Guid([0x99; 16]);
        let pool_guid = PoolGuid::try_from(guid).unwrap();
        let lock_path = pool_lock_path(&run_dir, guid);
        let _lock = PoolLockGuard::acquire(&lock_path).unwrap();

        // Even with NO host configs and NO devices, `serve_with_progress` MUST fail
        // immediately on `PoolLockGuard` (exit 3) as Step 1.
        let mut cfg = PoolServiceConfig::for_pool(guid.to_hex());
        cfg.run_dir = Some(run_dir);
        cfg.host_config_dirs = vec![missing_host];
        let err = PoolService::serve_with_progress(pool_guid, cfg, Duration::from_secs(1), |_| {})
            .unwrap_err();
        let c = classify_error(&err);
        assert_eq!(c.exit_class, ExitClass::Conflict);
        assert!(matches!(
            c.error.conflict,
            Some(ConflictReason::PoolLocked { .. })
        ));
    }

    #[test]
    fn collect_vdev_mounts_single_pass_maps_multiple_devices() {
        // Empty paths short-circuit cleanly without reading mountinfo.
        let empty = collect_vdev_mounts(&["", "/nonexistent/dev/node"], Path::new("/nonexistent"));
        assert_eq!(empty.len(), 2);
        assert!(empty[0].is_empty());
        assert!(empty[1].is_empty());

        // Single-pass parse against a synthetic mountinfo fixture using `/dev/null`
        // (guaranteed real char device on Linux with known major:minor).
        let (maj, min) = mountinfo::stat_rdev(Path::new("/dev/null")).unwrap();
        let dir = tempdir();
        let mi = dir.path().join("mountinfo");
        std::fs::write(
            &mi,
            format!(
                "101 22 {maj}:{min} / /mnt/vol0 rw,noatime - xfs /dev/ublkb0 rw\n\
                 102 22 {maj}:{min} /sub /mnt/vol0_bind ro - xfs /dev/ublkb0 ro\n"
            ),
        )
        .unwrap();

        let got = collect_vdev_mounts(&["/dev/null", "", "/dev/null"], &mi);
        assert_eq!(got.len(), 3);
        assert_eq!(got[0].len(), 2);
        assert_eq!(got[0][0].mountpoint, "/mnt/vol0");
        assert!(!got[0][0].read_only);
        assert_eq!(got[0][1].mountpoint, "/mnt/vol0_bind");
        assert!(got[0][1].read_only);
        assert!(got[1].is_empty());
        assert_eq!(got[2].len(), 2);
    }
}
