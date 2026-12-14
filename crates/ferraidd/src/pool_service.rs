//! Production per-pool worker lifecycle (`PoolService`), Ring-3 socket-activated
//! `admin-helper`, `udev-link` helper, unified pool target resolution, and
//! exit-code classification (Design 02 §2.1–§2.5, §3.2, §7.2).

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt;
use std::fs::File;
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::io::{FromRawFd, RawFd};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use ferraid_common::array::{OffArrayIntentErrorPolicy, OpKind};
use ferraid_common::blockdev::BlockDev;
use ferraid_common::config_store::{ConfigEnvelope, read_best};
use ferraid_common::dev_adapters::WindowedDev;
use ferraid_common::file_dev::FileDev;
use ferraid_common::layout::{DEFAULT_GRANULE_SIZE, DEFAULT_REGION_SIZE};
use ferraid_common::meta::{ArrayMeta, Guid, MetadataMode, ParityScheme};
use ferraid_common::meta_region::{FERRAID_META_TYPE_GUID_BYTES, probe_anchor};
use ferraid_common::rpc::{
    ConfirmFlags, ConflictReason, PROTOCOL_VERSION, PlanAction, RpcErrorCode, RpcRequest,
    RpcResponse, ScannedDevice, ScannedPool, StopPhaseKind, StreamFrame, SystemScanResult,
};

use crate::array_target::{self, UblkRecoveryContext};
use crate::coordinator::{
    self, CoordHandle, CoordRpcError, ExecuteOutcome, StartOptions, SubscriberQueue,
    SubscriberRegistration,
};
use crate::discovery::identity_bind::BindPolicy;
use crate::discovery::{self, PoolLocality, ScanDirs, classify_pool_locality};
use crate::host_config::{host_pools_dir, scan_host_configs, store_for_pool};
use crate::ipc::{self, HandlerAction, IpcHandler};
use crate::member_format::geometry_from_anchor;
use crate::passthrough::backing_geometry;
use crate::peer_auth::{GroupPolicy, PeerAuth, PeerRole};
use crate::planner::{
    PlanCache, PlanValidationError, derive_offline_plan, fingerprint_paths, probe_device,
};
use crate::pool_admin::{self, AddOptions, RemoveOptions};
use crate::pool_create::{
    self, CreateOptions, DataInitMode, resolve_mirror_on_data_path, try_read_gpt_any_lbs,
};
use crate::pool_lock::{
    BootStartHints, DEFAULT_BY_FERRAID_DIR, MemberDevIdentity, NOTIFY_SOCKET_ENV,
    POOL_SOCK_FILENAME, PoolLockGuard, PoolLockedError, RuntimeMeta, admin_sock_path,
    consume_boot_start_hints, meta_json_path, pool_lock_path, pool_run_dir, pool_sock_path,
    read_ublk_table, remove_boot_start_hints, remove_pool_symlinks, remove_runtime_meta,
    remove_ublk_table, resolve_run_dir, scan_runtime_pools, sd_notify, sd_notify_ready,
    sd_notify_status, sd_notify_watchdog, start_opts_json_path, stat_dev_identity, ublk_json_path,
    validate_safe_name, write_boot_start_hints, write_runtime_meta, write_ublk_table,
};

// ---- Structured CLI exit codes (Design 02 §7.2) -----------------------------

/// Exit code `0`: healthy / success.
pub const EXIT_OK: u8 = 0;
/// Exit code `1`: error / usage / permission denied / not found.
pub const EXIT_ERR: u8 = 1;
/// Exit code `2`: needs operator attention (`status`).
pub const EXIT_ATTENTION: u8 = 2;
/// Exit code `3`: busy / conflict (mounted vdevs, flock held, stale/expired
/// plan, unimported foreign pool, unverified nonraid R/W).
pub const EXIT_CONFLICT: u8 = 3;

/// Typed CLI error carrying an exact Doc 2 §7.2 exit code and optional
/// structured [`ConflictReason`].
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

/// Classify any [`anyhow::Error`] into `(exit_code, already_printed)` honoring
/// Doc 2 §7.2 (`3` for `PoolLockedError`, flock contention, mounted vdevs,
/// stale/expired plans, unimported foreign pools, and unverified nonraid R/W).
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
        || lower.contains("plan has expired")
        || lower.contains("stale plan")
    {
        return (EXIT_CONFLICT, false);
    }
    (EXIT_ERR, false)
}

// ---- Signal handling (shared by PoolService and admin-helper) ---------------

static SIGNAL_COUNT: AtomicUsize = AtomicUsize::new(0);
const FORCE_QUIT_AFTER: usize = 3;

pub fn reset_signal_counter() {
    SIGNAL_COUNT.store(0, Ordering::SeqCst);
}

pub fn signalled() -> bool {
    SIGNAL_COUNT.load(Ordering::Relaxed) > 0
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
        if n >= FORCE_QUIT_AFTER {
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

// ---- Unified Pool Discovery & Target Resolution (Design 02 §2.2, §7) --------

/// Combined live / stopped / foreign pool descriptor used by CLI target
/// resolution, `status --all`, `pool list`, `tui`, and `admin-helper`.
#[derive(Debug, Clone)]
pub struct KnownPool {
    pub pool_guid: Guid,
    pub pool_name: String,
    pub is_live: bool,
    pub runtime_meta: Option<RuntimeMeta>,
    pub pool_sock: PathBuf,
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

/// Discover all local pools (live `<run_dir>/pools/*/meta.json` + local stopped
/// `<var_dir>/pools/*/config.json`), merged by `pool_guid`. Strictly Ring-1
/// read-only (zero block-device IO).
pub fn discover_local_pools(run_dir: &Path, host_config_dir: Option<&Path>) -> Vec<KnownPool> {
    let mut by_guid: BTreeMap<Guid, KnownPool> = BTreeMap::new();
    let host_base = host_pools_dir(host_config_dir);

    // 1. Local stopped / registered host configs (`/var/lib/ferraid/pools/*/config.json`).
    for (_path, env) in scan_host_configs(&host_base) {
        let guid = env.meta.array_guid;
        let redundancy_warning = if env.meta.metadata_mode == MetadataMode::OffArray {
            store_for_pool(host_config_dir, guid, &[])
                .ok()
                .and_then(|s| s.check_offarray_redundancy())
        } else {
            None
        };
        let sock = pool_sock_path(run_dir, guid);
        by_guid.insert(
            guid,
            KnownPool {
                pool_guid: guid,
                pool_name: env.meta.array_name.clone(),
                is_live: false,
                runtime_meta: None,
                pool_sock: sock,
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
            let sock = dir.join(POOL_SOCK_FILENAME);
            let is_live = socket_answers_ping(&sock);
            if let Some(existing) = by_guid.get_mut(&guid) {
                existing.is_live = is_live;
                existing.pool_sock = sock;
                if is_live {
                    existing.pool_name = rmeta.pool_name.clone();
                }
                existing.runtime_meta = Some(rmeta);
            } else if is_live {
                // Live TailAll or unregistered pool running in this run_dir.
                by_guid.insert(
                    guid,
                    KnownPool {
                        pool_guid: guid,
                        pool_name: rmeta.pool_name.clone(),
                        is_live: true,
                        runtime_meta: Some(rmeta),
                        pool_sock: sock,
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

/// Supplement a pool map with read-only scanning of GPT `FERRAID_META_TYPE_GUID`
/// Partition 2 anchors inside whole-disk / regular `.img` files under `dir`.
pub fn scan_gpt_meta_partitions_into(
    dir: &Path,
    run_dir: &Path,
    host_base: &Path,
    pools: &mut BTreeMap<Guid, KnownPool>,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(canon) = std::fs::canonicalize(entry.path()) else {
            continue;
        };
        let Ok(file) = File::open(&canon) else {
            continue;
        };
        let Ok(md) = file.metadata() else {
            continue;
        };
        let is_block = md.file_type().is_block_device();
        if !is_block && !md.file_type().is_file() {
            continue;
        }
        let Ok(geo) = backing_geometry(&file) else {
            continue;
        };
        let lbs = 1u64 << geo.logical_bs_shift;
        let Some(gpt) = try_read_gpt_any_lbs(&file, geo.size_bytes, lbs, is_block) else {
            continue;
        };
        let Ok(fdev) = FileDev::open(&canon, false) else {
            continue;
        };
        for p2 in gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES) {
            let p2_start = p2.start_bytes(gpt.logical_bs);
            let p2_len = p2.len_bytes(gpt.logical_bs);
            if p2_start.saturating_add(p2_len) > fdev.len_bytes() {
                continue;
            }
            let Ok(p2_win) = WindowedDev::new(&fdev, p2_start, p2_len) else {
                continue;
            };
            let Ok(Some(anchor)) = smol::block_on(probe_anchor(&p2_win)) else {
                continue;
            };
            if !anchor.is_dedicated_partition() {
                continue;
            }
            let Ok(geom) = geometry_from_anchor(p2_len, &anchor) else {
                continue;
            };
            let guid = anchor.array_guid;
            let entry = pools.entry(guid).or_insert_with(|| KnownPool {
                pool_guid: guid,
                pool_name: String::new(),
                is_live: false,
                runtime_meta: None,
                pool_sock: pool_sock_path(run_dir, guid),
                meta: None,
                config_seqno: 0,
                locality: classify_pool_locality(guid, host_base),
                member_paths: BTreeMap::new(),
                raw_anchor_count: 0,
                config_redundancy_warning: None,
            });
            entry.raw_anchor_count += 1;
            entry
                .member_paths
                .entry(anchor.disk_guid)
                .or_insert_with(|| canon.display().to_string());
            if let Ok(Some(doc)) =
                smol::block_on(read_best(&p2_win, &geom, Some(&anchor.array_guid)))
                && (entry.meta.is_none() || doc.seqno > entry.config_seqno)
            {
                entry.config_seqno = doc.seqno;
                if entry.pool_name.is_empty() || !entry.is_live {
                    entry.pool_name = doc.meta.array_name.clone();
                }
                if doc.meta.metadata_mode == MetadataMode::TailAll {
                    entry.locality = PoolLocality::Local;
                }
                entry.meta = Some(doc.meta);
            }
        }
    }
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
                pool_sock: pool_sock_path(run_dir, guid),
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
                if meta.metadata_mode == MetadataMode::TailAll {
                    entry.locality = PoolLocality::Local;
                }
                entry.meta = Some(meta);
            }
        }
        scan_gpt_meta_partitions_into(&dir, run_dir, &host_base, &mut pools);
    }

    let mut list: Vec<KnownPool> = pools.into_values().collect();
    list.sort_by(|a, b| {
        a.pool_name
            .cmp(&b.pool_name)
            .then_with(|| a.pool_guid.0.cmp(&b.pool_guid.0))
    });
    Ok(list)
}

/// Pure target matcher (Doc 2 §7):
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

            // 2. Exact full GUID match (case-insensitive).
            let q_lower = trimmed.to_ascii_lowercase();
            if let Some(hit) = pools.iter().find(|p| p.pool_guid.to_hex() == q_lower) {
                return Ok(hit);
            }

            // 3. Unique >=4-char hex GUID prefix match.
            if trimmed.len() >= 4 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
                let prefix_matches: Vec<&KnownPool> = pools
                    .iter()
                    .filter(|p| p.pool_guid.to_hex().starts_with(&q_lower))
                    .collect();
                match prefix_matches.len() {
                    1 => return Ok(prefix_matches[0]),
                    n if n > 1 => {
                        let cands: Vec<String> = prefix_matches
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

/// Resolve a live running pool's control socket (`<run_dir>/pools/<guid>/pool.sock`).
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

/// Read-only probe of explicit device paths to extract `(pool_guid, array_meta)`
/// BEFORE acquiring `PoolLockGuard` or spawning the coordinator.
fn probe_devices_readonly(devices: &[PathBuf]) -> Option<(Guid, ArrayMeta)> {
    let mut best: Option<(Guid, u64, ArrayMeta)> = None;
    for path in devices {
        let Ok(canon) = std::fs::canonicalize(path) else {
            continue;
        };
        let Ok(file) = File::open(&canon) else {
            continue;
        };
        let Ok(md) = file.metadata() else {
            continue;
        };
        let is_block = md.file_type().is_block_device();
        if !is_block && !md.file_type().is_file() {
            continue;
        }
        let Ok(geo) = backing_geometry(&file) else {
            continue;
        };
        let Ok(fdev) = FileDev::open(&canon, false) else {
            continue;
        };
        // Direct anchor (v1 TailAll or v2 dedicated Partition 2).
        if let Ok(Some(anchor)) = smol::block_on(probe_anchor(&fdev))
            && let Ok(geom) = geometry_from_anchor(geo.size_bytes, &anchor)
            && let Ok(Some(doc)) = smol::block_on(read_best(&fdev, &geom, Some(&anchor.array_guid)))
            && best.as_ref().is_none_or(|(_, s, _)| doc.seqno > *s)
        {
            best = Some((anchor.array_guid, doc.seqno, doc.meta));
            continue;
        }
        // Whole-disk GPT containing Partition 2.
        let lbs = 1u64 << geo.logical_bs_shift;
        if let Some(gpt) = try_read_gpt_any_lbs(&file, geo.size_bytes, lbs, is_block) {
            for p2 in gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES) {
                let p2_start = p2.start_bytes(gpt.logical_bs);
                let p2_len = p2.len_bytes(gpt.logical_bs);
                if p2_start.saturating_add(p2_len) > fdev.len_bytes() {
                    continue;
                }
                if let Ok(win) = WindowedDev::new(&fdev, p2_start, p2_len)
                    && let Ok(Some(anchor)) = smol::block_on(probe_anchor(&win))
                    && let Ok(geom) = geometry_from_anchor(p2_len, &anchor)
                    && let Ok(Some(doc)) =
                        smol::block_on(read_best(&win, &geom, Some(&anchor.array_guid)))
                    && best.as_ref().is_none_or(|(_, s, _)| doc.seqno > *s)
                {
                    best = Some((anchor.array_guid, doc.seqno, doc.meta));
                }
            }
        }
    }
    best.map(|(g, _, m)| (g, m))
}

/// Strictly read-only anchor/config probe for Ring-3 `PlanAction::DiskWipe`:
/// returns `(seqno, Some(pool_guid), 0)` when every anchored target device
/// belongs to a single pool, or `(0, None, 0)` if no ferraid anchors exist or
/// multiple pools are mixed.
fn probe_wipe_pool_context(
    devices: &[String],
    host_config_dir: Option<&Path>,
) -> (u64, Option<Guid>, u64) {
    let mut matched_guid: Option<Guid> = None;
    let mut best_seqno: u64 = 0;

    let mut record = |guid: Guid, seqno: u64| -> bool {
        if let Some(prev) = matched_guid {
            if prev != guid {
                return false;
            }
        } else {
            matched_guid = Some(guid);
        }
        best_seqno = best_seqno.max(seqno);
        true
    };

    for raw in devices {
        let Ok(canon) = std::fs::canonicalize(raw) else {
            continue;
        };
        let Ok(file) = File::open(&canon) else {
            continue;
        };
        let Ok(md) = file.metadata() else {
            continue;
        };
        let is_block = md.file_type().is_block_device();
        if !is_block && !md.file_type().is_file() {
            continue;
        }
        let Ok(geo) = backing_geometry(&file) else {
            continue;
        };
        let Ok(fdev) = FileDev::open(&canon, false) else {
            continue;
        };

        // Direct anchor (v1 TailAll or v2 dedicated Partition 2).
        if let Ok(Some(anchor)) = smol::block_on(probe_anchor(&fdev)) {
            let seq = geometry_from_anchor(geo.size_bytes, &anchor)
                .ok()
                .and_then(|geom| {
                    smol::block_on(read_best(&fdev, &geom, Some(&anchor.array_guid)))
                        .ok()
                        .flatten()
                })
                .map(|doc| doc.seqno)
                .unwrap_or(0);
            if !record(anchor.array_guid, seq) {
                return (0, None, 0);
            }
            continue;
        }

        // Whole-disk GPT containing Partition 2.
        let lbs = 1u64 << geo.logical_bs_shift;
        if let Some(gpt) = try_read_gpt_any_lbs(&file, geo.size_bytes, lbs, is_block) {
            for p2 in gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES) {
                let p2_start = p2.start_bytes(gpt.logical_bs);
                let p2_len = p2.len_bytes(gpt.logical_bs);
                if p2_start.saturating_add(p2_len) > fdev.len_bytes() {
                    continue;
                }
                if let Ok(win) = WindowedDev::new(&fdev, p2_start, p2_len)
                    && let Ok(Some(anchor)) = smol::block_on(probe_anchor(&win))
                {
                    let seq = geometry_from_anchor(p2_len, &anchor)
                        .ok()
                        .and_then(|geom| {
                            smol::block_on(read_best(&win, &geom, Some(&anchor.array_guid)))
                                .ok()
                                .flatten()
                        })
                        .map(|doc| doc.seqno)
                        .unwrap_or(0);
                    if !record(anchor.array_guid, seq) {
                        return (0, None, 0);
                    }
                }
            }
        }
    }

    let Some(guid) = matched_guid else {
        return (0, None, 0);
    };
    if best_seqno == 0 {
        let host_base = host_pools_dir(host_config_dir);
        if let Some((_, env)) = scan_host_configs(&host_base)
            .into_iter()
            .find(|(_, env)| env.meta.array_guid == guid)
        {
            best_seqno = env.seqno;
        }
    }
    (best_seqno, Some(guid), 0)
}

/// Verify that every probed member path still resolves to the exact
/// `(is_block, st_rdev, st_dev, st_ino)` captured under `member_probe`
/// immediately before `coordinator::spawn_with_options`.
fn verify_probed_member_identities(probed: &[(PathBuf, MemberDevIdentity)]) -> Result<()> {
    for (path, expected) in probed {
        let actual = stat_dev_identity(path).with_context(|| {
            format!(
                "post-open identity check failed for member path {}",
                path.display()
            )
        })?;
        ensure!(
            actual.same_target(expected),
            "member path {} changed device identity during lock handoff \
             (before: {:?}, after: {:?})",
            path.display(),
            expected,
            actual
        );
    }
    Ok(())
}

fn match_pool_query_against_meta(query: &str, meta: &ArrayMeta) -> bool {
    if meta.array_name == query {
        return true;
    }
    let hex = meta.array_guid.to_hex();
    let q_lower = query.to_ascii_lowercase();
    if hex == q_lower {
        return true;
    }
    query.len() >= 4 && query.bytes().all(|b| b.is_ascii_hexdigit()) && hex.starts_with(&q_lower)
}

fn match_host_config(host_base: &Path, query: &str) -> Result<Option<ConfigEnvelope>> {
    let envs = scan_host_configs(host_base);
    // Exact name match first.
    let by_name: Vec<&ConfigEnvelope> = envs
        .iter()
        .map(|(_, e)| e)
        .filter(|e| e.meta.array_name == query)
        .collect();
    if by_name.len() == 1 {
        return Ok(Some(by_name[0].clone()));
    }
    if by_name.len() > 1 {
        bail!("multiple host-registered pools named '{query}'; disambiguate by GUID prefix");
    }
    let q_lower = query.to_ascii_lowercase();
    if let Some((_, env)) = envs
        .iter()
        .find(|(_, e)| e.meta.array_guid.to_hex() == q_lower)
    {
        return Ok(Some(env.clone()));
    }
    if query.len() >= 4 && query.bytes().all(|b| b.is_ascii_hexdigit()) {
        let hits: Vec<&ConfigEnvelope> = envs
            .iter()
            .map(|(_, e)| e)
            .filter(|e| e.meta.array_guid.to_hex().starts_with(&q_lower))
            .collect();
        match hits.len() {
            1 => return Ok(Some(hits[0].clone())),
            n if n > 1 => {
                let cands: Vec<String> = hits
                    .iter()
                    .map(|e| {
                        format!(
                            "{} ({})",
                            e.meta.array_name,
                            &e.meta.array_guid.to_hex()[..12]
                        )
                    })
                    .collect();
                bail!(
                    "ambiguous pool GUID prefix '{query}' matches {n} pools: {}",
                    cands.join(", ")
                );
            }
            _ => {}
        }
    }
    Ok(None)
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
    pub meta_dir: Option<PathBuf>,
    pub allow_degraded: bool,
    pub read_only: bool,
    pub allow_grown: bool,
    pub accept_fs_change: bool,
    pub allow_cloned_disk: bool,
    pub clean_flag_only: bool,
    pub config_mirror_on_data: Option<PathBuf>,
    pub offarray_policy: OffArrayIntentErrorPolicy,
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
            meta_dir: None,
            allow_degraded: false,
            read_only: false,
            allow_grown: false,
            accept_fs_change: false,
            allow_cloned_disk: false,
            clean_flag_only: false,
            config_mirror_on_data: None,
            offarray_policy: OffArrayIntentErrorPolicy::DegradeIntent,
        }
    }
}

fn map_coord_rpc_err(err: CoordRpcError) -> RpcResponse {
    match err {
        CoordRpcError::Conflict(reason) => RpcResponse::Conflict(reason),
        CoordRpcError::Error { code, message } => RpcResponse::Error { code, message },
    }
}

/// Process-local lock serializing [`PoolIpcHandler::refresh_runtime_files`]
/// across concurrent `smol::unblock` IPC worker threads so read-modify-write
/// updates to `meta.json` and `ublk.json` never interleave or clobber a newer
/// online rename with a stale snapshot.
static RUNTIME_FILES_LOCK: Mutex<()> = Mutex::new(());

struct PoolIpcHandler {
    coord: CoordHandle,
    stop_requested: Arc<AtomicBool>,
    stopping: Arc<AtomicBool>,
    stop_streams: Arc<Mutex<Vec<smol::channel::Sender<StreamFrame>>>>,
    next_sub_id: AtomicU64,
    meta_path: PathBuf,
    ublk_path: PathBuf,
    runtime_meta: Arc<Mutex<RuntimeMeta>>,
}

impl PoolIpcHandler {
    fn broadcast_stop_frame(
        streams: &Mutex<Vec<smol::channel::Sender<StreamFrame>>>,
        frame: StreamFrame,
    ) {
        let mut guard = streams.lock().unwrap();
        guard.retain(|tx| tx.send_blocking(frame.clone()).is_ok());
    }

    fn close_stop_streams(streams: &Mutex<Vec<smol::channel::Sender<StreamFrame>>>) {
        streams.lock().unwrap().clear();
    }

    /// Synchronize atomic runtime files (`meta.json` pool name + `ublk.json`
    /// member names) after any online `Execute` mutation so
    /// `ferraid internal udev-link` and discovery reflect online renames
    /// immediately.
    ///
    /// Serialized by [`RUNTIME_FILES_LOCK`] acquired BEFORE querying
    /// `self.coord.status_info()` so concurrent online mutations always write
    /// monotonically fresh `meta.json` and `ublk.json` contents.
    fn refresh_runtime_files(&self) {
        let _serial = RUNTIME_FILES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(info) = self.coord.status_info() else {
            return;
        };
        {
            let mut guard = self.runtime_meta.lock().unwrap_or_else(|e| e.into_inner());
            if guard.pool_name != info.status.array_name {
                guard.pool_name = info.status.array_name.clone();
                if let Err(e) = write_runtime_meta(&self.meta_path, &guard) {
                    log::warn!(
                        "failed to update {} after online pool rename: {e:#}",
                        self.meta_path.display()
                    );
                }
            }
        }
        if let Ok(Some(mut table)) = read_ublk_table(&self.ublk_path) {
            let mut changed = false;
            for entry in &mut table.devices {
                let new_name = info
                    .vdevs
                    .iter()
                    .find(|v| v.dev_id == entry.dev_id)
                    .map(|v| v.name.as_str())
                    .or_else(|| {
                        info.status
                            .members
                            .iter()
                            .find(|m| m.guid.to_hex() == entry.member_guid)
                            .map(|m| m.name.as_str())
                    });
                if let Some(name) = new_name
                    && entry.name != name
                {
                    entry.name = name.to_string();
                    changed = true;
                }
            }
            if changed && let Err(e) = write_ublk_table(&self.ublk_path, &table) {
                log::warn!(
                    "failed to update {} after online disk rename: {e:#}",
                    self.ublk_path.display()
                );
            }
        }
    }
}

impl IpcHandler for PoolIpcHandler {
    fn handle(&self, _peer: PeerAuth, req: RpcRequest) -> HandlerAction {
        match req {
            RpcRequest::Ping => HandlerAction::Reply(RpcResponse::Pong),
            RpcRequest::Stop { force, .. } => {
                if !force && let Ok(info) = self.coord.status_info() {
                    let mounted: Vec<_> = info
                        .vdevs
                        .into_iter()
                        .filter(|v| !v.mounts.is_empty())
                        .map(|v| (v.name, v.mounts))
                        .collect();
                    if !mounted.is_empty() {
                        return HandlerAction::Reply(RpcResponse::Conflict(
                            ConflictReason::MountedVdevs { vdevs: mounted },
                        ));
                    }
                }
                let (tx, rx) = smol::channel::bounded(16);
                self.stop_streams.lock().unwrap().push(tx);
                self.stop_requested.store(true, Ordering::Release);
                self.stopping.store(true, Ordering::Release);
                HandlerAction::StopStream { rx }
            }
            _ if self.stopping.load(Ordering::Acquire) => {
                HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::InvalidState,
                    message: "daemon is stopping".into(),
                })
            }
            RpcRequest::Status => match self.coord.status_info() {
                Ok(info) => HandlerAction::Reply(RpcResponse::Status(info)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
                    message: format!("{e:#}"),
                }),
            },
            RpcRequest::Events { since_seq, limit } => match self.coord.events(since_seq, limit) {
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
                let sub_id = self.next_sub_id.fetch_add(1, Ordering::Relaxed) + 1;
                let queue = SubscriberQueue::new();
                self.coord.register_subscriber(SubscriberRegistration {
                    id: sub_id,
                    since_event_seq,
                    metrics_interval_ms,
                    status_interval_ms,
                    queue: queue.clone(),
                });
                HandlerAction::Stream { sub_id, queue }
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
            RpcRequest::Plan { action } => match self.coord.plan_rpc(action) {
                Ok(Ok(plan)) => HandlerAction::Reply(RpcResponse::Plan(plan)),
                Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
                    message: format!("{e:#}"),
                }),
            },
            RpcRequest::Execute {
                plan_token,
                confirm,
            } => match self.coord.execute_rpc(plan_token, confirm) {
                Ok(Ok(ExecuteOutcome::Ok)) => {
                    self.refresh_runtime_files();
                    HandlerAction::Reply(RpcResponse::Ok)
                }
                Ok(Ok(ExecuteOutcome::Accepted { job })) => {
                    self.refresh_runtime_files();
                    HandlerAction::Reply(RpcResponse::Accepted { job })
                }
                Ok(Err(e)) => HandlerAction::Reply(map_coord_rpc_err(e)),
                Err(e) => HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::Internal,
                    message: format!("{e:#}"),
                }),
            },
            RpcRequest::ScanSystem | RpcRequest::StartPool { .. } => {
                HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::InvalidRequest,
                    message: "Ring-3 host operations are only supported on admin.sock".into(),
                })
            }
        }
    }

    fn on_unsubscribe(&self, sub_id: u64) {
        self.coord.unregister_subscriber(sub_id);
    }
}

/// Meaningful systemd watchdog thread (`ferraid-watchdog`, Design 02 §2.3).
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
    if !notify_socket.is_some_and(|s| !s.is_empty()) {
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
/// `ferraid up` or Ring-3 `StartPool`) into `cfg`, removing the hint file
/// atomically.
fn apply_boot_start_hints(run_dir: &Path, guid: Guid, cfg: &mut PoolServiceConfig) -> Result<bool> {
    let hint_path = start_opts_json_path(run_dir, guid);
    let Some(hint) = consume_boot_start_hints(&hint_path)? else {
        return Ok(false);
    };
    log::info!(
        "applied one-shot boot hints from {} (allow_degraded={}, read_only={})",
        hint_path.display(),
        hint.allow_degraded,
        hint.read_only
    );
    cfg.allow_degraded |= hint.allow_degraded;
    cfg.read_only |= hint.read_only;
    Ok(true)
}

/// Write `start_opts.json` when `allow_degraded || read_only` is set, or remove
/// any stale `start_opts.json` otherwise, before invoking
/// `systemctl start ferraid@<guid>.service`.
fn sync_boot_start_hints(run_dir: &Path, guid: Guid, hints: BootStartHints) -> Result<PathBuf> {
    let path = start_opts_json_path(run_dir, guid);
    if hints.allow_degraded || hints.read_only {
        write_boot_start_hints(&path, &hints)?;
    } else {
        remove_boot_start_hints(&path)?;
    }
    Ok(path)
}

/// Shared runtime runner powering both `ferraid serve <pool>` and
/// `ferraid up <pool> --foreground` (Design 02 §2.1–§2.5).
pub struct PoolService;

impl PoolService {
    pub fn run(mut cfg: PoolServiceConfig) -> Result<()> {
        let run_dir = resolve_run_dir(cfg.run_dir.as_deref());
        let host_base = host_pools_dir(cfg.host_config_dir.as_deref());
        let query = cfg.pool.trim().to_string();
        ensure!(
            !query.is_empty(),
            "pool name or GUID prefix must not be empty"
        );

        // 1. Pre-boot read-only resolution (exact name or unique >=4-char hex
        //    GUID prefix) from host configs or explicit/scanned devices.
        let matched_host = match_host_config(&host_base, &query)?;

        let (devices, scan_dirs, probed_meta) = if !cfg.devices.is_empty() {
            let probed = probe_devices_readonly(&cfg.devices);
            (cfg.devices.clone(), None, probed)
        } else if let Some(ref env) = matched_host {
            let sdirs = cfg.scan_dir.clone().map(|d| ScanDirs {
                by_id: Some(d),
                by_partuuid: None,
                by_parttypeuuid: None,
            });
            if env.meta.metadata_mode == MetadataMode::TailAll {
                let located = crate::cli::locate_pool_devices(
                    &env.meta.array_name,
                    &[],
                    cfg.scan_dir.clone(),
                )?;
                let probed = probe_devices_readonly(&located);
                (located, sdirs, probed)
            } else {
                (
                    Vec::new(),
                    sdirs,
                    Some((env.meta.array_guid, env.meta.clone())),
                )
            }
        } else {
            // Try scanning explicit `--scan-dir` (or default) read-only.
            let dir = crate::cli::scan_dir_or_default(cfg.scan_dir.clone());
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
                let located = crate::cli::locate_pool_devices(&query, &[], cfg.scan_dir.clone())?;
                let sdirs = cfg.scan_dir.clone().map(|d| ScanDirs {
                    by_id: Some(d),
                    by_partuuid: None,
                    by_parttypeuuid: None,
                });
                let probed = probe_devices_readonly(&located);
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
            if !match_pool_query_against_meta(&query, meta) {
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
            if meta.metadata_mode != MetadataMode::TailAll
                && classify_pool_locality(meta.array_guid, &host_base) == PoolLocality::Foreign
            {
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

        // 3. Acquire `PoolLockGuard` (`pool.lock` + sorted member fds by
        //    ascending `st_rdev`) BEFORE opening/modifying disks (`EWOULDBLOCK`
        //    -> exit 3).
        //
        //    Lock handoff contract: Linux BSD `flock(2)` is scoped to each open
        //    file description (not PID), and `UringDev::open` inside
        //    `coordinator::spawn_with_options` opens fresh fds and takes
        //    `flock(LOCK_EX | LOCK_NB)`. Holding `member_probe` across
        //    `spawn_with_options` would therefore self-contend (`EWOULDBLOCK`).
        //    Instead we:
        //    (a) hold `pool.lock` continuously across the entire worker lifetime;
        //    (b) snapshot each member's `(is_block, st_rdev, st_dev, st_ino)`
        //        from `member_probe`'s locked fds before releasing `member_probe`;
        //    (c) let `UringDev::open` immediately take long-lived exclusive
        //        `flock`s on the opened member fds; and
        //    (d) immediately post-open verify `boot.meta.array_guid == known_guid`,
        //        non-foreign locality, safe names, NonraidPq gate, and unchanged
        //        member device identities before serving or writing runtime state.
        let mut pool_lock_guard: Option<PoolLockGuard> = if let Some(guid) = known_guid {
            let lock_path = pool_lock_path(&run_dir, guid);
            let pool_lock = PoolLockGuard::acquire(Some(&lock_path), &[]).map_err(|e| {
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
            Some(pool_lock)
        } else {
            None
        };

        // Consume one-shot `start_opts.json` hints ONLY after owning `pool.lock`
        // (and BEFORE checking `NonraidPq && !cfg.read_only` or assembling!).
        if let Some(guid) = known_guid {
            apply_boot_start_hints(&run_dir, guid, &mut cfg)?;
        }

        if let Some(meta) = pre_meta
            && meta.parity_scheme == ParityScheme::NonraidPq
            && !cfg.read_only
        {
            return Err(CliExitError::conflict(
                format!(
                    "pool '{}' uses nonraid-compat parity and is unverified; run \
                     `ferraid nonraid verify {}` or start with `--read-only`",
                    meta.array_name, meta.array_name
                ),
                Some(ConflictReason::UnverifiedNonraidPool),
            )
            .into());
        }

        let probed_identities: Vec<(PathBuf, MemberDevIdentity)> = if !devices.is_empty() {
            let member_probe = PoolLockGuard::acquire(None, &devices).map_err(|e| {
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
            let ids = member_probe.locked_member_identities().to_vec();
            // Must drop before `UringDev::open` takes its own exclusive `flock`s
            // (see lock handoff contract above).
            drop(member_probe);
            ids
        } else {
            Vec::new()
        };

        let extra_config_mirrors: Vec<PathBuf> = match (&cfg.config_mirror_on_data, &matched_host) {
            (Some(target), Some(env)) => {
                vec![resolve_mirror_on_data_path(target, env.meta.array_guid)]
            }
            (Some(target), None) => vec![target.clone()],
            (None, _) => Vec::new(),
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
            trust_host_config: false,
            pool_hint,
            host_config_dir: cfg.host_config_dir.clone(),
            extra_config_mirrors,
            offarray_meta_dir: cfg.meta_dir.clone(),
            bind_policy: BindPolicy {
                allow_grown: cfg.allow_grown,
                accept_fs_change: cfg.accept_fs_change,
                allow_cloned_disk: cfg.allow_cloned_disk,
            },
            scan_dirs,
            offarray_policy: cfg.offarray_policy,
            clean_flag_only: cfg.clean_flag_only,
            symlink_base_dir: effective_by_ferraid.clone(),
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
        // reject any identity swap, GUID drift, or foreign-pool substitution across
        // the `member_probe` -> `UringDev::open` handoff window.
        if let Some(expected_guid) = known_guid
            && boot.meta.array_guid != expected_guid
        {
            let got = boot.meta.array_guid;
            abort_boot(boot);
            bail!(
                "assembled pool GUID {} does not match pre-locked pool GUID {}; \
                 aborting after device change during lock handoff",
                &got.to_hex()[..12],
                &expected_guid.to_hex()[..12]
            );
        }
        if let Err(e) = verify_probed_member_identities(&probed_identities) {
            abort_boot(boot);
            return Err(e);
        }
        if boot.meta.metadata_mode != MetadataMode::TailAll
            && classify_pool_locality(boot.meta.array_guid, &host_base) == PoolLocality::Foreign
        {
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
        if !match_pool_query_against_meta(&query, &boot.meta) {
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
                    "pool '{name}' uses nonraid-compat parity and is unverified; run \
                     `ferraid nonraid verify {name}` or start with `--read-only`"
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
            match PoolLockGuard::acquire(Some(&lock_path), &[]) {
                Ok(guard) => {
                    pool_lock_guard = Some(guard);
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

        // 5. Write atomic `meta.json` and bind `pool.sock` immediately so
        //    `status`/`Ping`/`Events`/`Subscribe`/`Stop` work during recovery.
        let sock_path = pool_sock_path(&run_dir, array_guid);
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

        reset_signal_counter();
        install_signal_handlers();
        let stop_requested = Arc::new(AtomicBool::new(false));
        let stopping = Arc::new(AtomicBool::new(false));
        let stop_streams: Arc<Mutex<Vec<smol::channel::Sender<StreamFrame>>>> =
            Arc::new(Mutex::new(Vec::new()));
        let shared_rmeta = Arc::new(Mutex::new(rmeta));

        let server = match ipc::serve_v2(
            &sock_path,
            GroupPolicy::from_system(),
            PoolIpcHandler {
                coord: boot.handle.clone(),
                stop_requested: stop_requested.clone(),
                stopping: stopping.clone(),
                stop_streams: stop_streams.clone(),
                next_sub_id: AtomicU64::new(0),
                meta_path: meta_path.clone(),
                ublk_path: ublk_path.clone(),
                runtime_meta: shared_rmeta.clone(),
            },
        ) {
            Ok(s) => s,
            Err(e) => {
                abort_boot(boot);
                let _ = remove_runtime_meta(&meta_path);
                return Err(e);
            }
        };

        // 6. Start the coordinator-probing systemd watchdog thread
        //    (`ferraid-watchdog`) ONLY when systemd watchdog supervision is
        //    configured (`$NOTIFY_SOCKET` + `$WATCHDOG_USEC > 0`, honoring
        //    `$WATCHDOG_PID`). It issues `CoordMsg::Heartbeat` every
        //    `WATCHDOG_USEC / 3` and emits `WATCHDOG=1` via `sd_notify_watchdog`
        //    strictly when the coordinator replies cleanly.
        let mut watchdog = watchdog_probe_interval()
            .map(|interval| WatchdogGuard::spawn(boot.handle.clone(), interval));
        let _ = sd_notify_status(&format!("recovering pool '{array_name}'"));

        println!("control socket: {}", sock_path.display());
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
        let mut reporter: Option<crate::render::ProgressReporter> = None;
        let outcome = loop {
            let poll = if crate::render::stdout_is_tty() {
                Duration::from_secs(1)
            } else {
                Duration::from_secs(2)
            };
            match boot.waiter.wait_timeout(poll) {
                Some(Ok(outcome)) => break outcome,
                Some(Err(e)) => {
                    stopping.store(true, Ordering::Release);
                    if let Some(w) = watchdog.take() {
                        w.stop();
                    }
                    abort_boot(boot);
                    let _ = server.shutdown();
                    let _ = remove_runtime_meta(&meta_path);
                    drop(pool_lock_guard);
                    return Err(e);
                }
                None => {
                    if signalled() || stop_requested.load(Ordering::Relaxed) {
                        if let Some(r) = reporter.as_mut() {
                            r.finish();
                        }
                        println!("stopping during recovery...");
                        let _ = sd_notify("STOPPING=1");
                        stopping.store(true, Ordering::Release);
                        if let Some(w) = watchdog.take() {
                            w.stop();
                        }
                        PoolIpcHandler::broadcast_stop_frame(
                            &stop_streams,
                            StreamFrame::StopPhase {
                                phase: StopPhaseKind::SyncingMetadata,
                                detail: "stopping coordinator during recovery".into(),
                            },
                        );
                        abort_boot(boot);
                        PoolIpcHandler::broadcast_stop_frame(
                            &stop_streams,
                            StreamFrame::StopPhase {
                                phase: StopPhaseKind::Complete,
                                detail: "stopped cleanly during recovery".into(),
                            },
                        );
                        PoolIpcHandler::broadcast_stop_frame(
                            &stop_streams,
                            StreamFrame::Done {
                                exit_code: 0,
                                message: Some(
                                    "stopped cleanly (recovery resumes on next start)".into(),
                                ),
                            },
                        );
                        PoolIpcHandler::close_stop_streams(&stop_streams);
                        let _ = server.shutdown();
                        let _ = remove_runtime_meta(&meta_path);
                        drop(pool_lock_guard);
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
                        reporter
                            .get_or_insert_with(|| {
                                crate::render::ProgressReporter::new("recovering", snap.region_size)
                            })
                            .update(p);
                    }
                }
            }
        };

        if let Some(r) = reporter.as_mut() {
            r.finish();
        }

        // 8. STRICTLY AFTER recovery completes: attach or seamlessly recover
        //    (`UBLK_F_USER_RECOVERY`) ublk vdevs, persist atomic `ublk.json`,
        //    and create `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
        let recovery_ctx = UblkRecoveryContext {
            ublk_json_path: Some(ublk_path),
            symlink_base_dir: effective_by_ferraid,
        };
        let handle = match array_target::attach_or_recover_vdevs(boot, outcome, Some(recovery_ctx))
        {
            Ok(h) => h,
            Err(e) => {
                stopping.store(true, Ordering::Release);
                if let Some(w) = watchdog.take() {
                    w.stop();
                }
                let _ = server.shutdown();
                let _ = remove_runtime_meta(&meta_path);
                drop(pool_lock_guard);
                return Err(e);
            }
        };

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
                if m.role == ferraid_common::meta::MemberRole::Parity {
                    let at = if m.dev_path.is_empty() {
                        String::new()
                    } else {
                        format!(" at {}", m.dev_path)
                    };
                    println!("  {} -> (parity, daemon-internal){at}", m.name);
                }
            }
            if let Some(ref warn) = snap.config_redundancy_warning {
                println!("WARNING: {warn}");
            }
        }

        // 10. Serve until graceful `Stop` or SIGINT/SIGTERM.
        while !signalled() && !stop_requested.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(200));
        }

        println!("stopping... (draining in-flight IO; press Ctrl-C again to force-quit)");
        let _ = sd_notify("STOPPING=1");
        stopping.store(true, Ordering::Release);
        if let Some(w) = watchdog.take() {
            w.stop();
        }

        // 11. Graceful phased teardown: keep `pool.sock` open until
        //     `ArrayHandle::stop_with_phases()` finishes draining ublk,
        //     settling parity, syncing metadata, and removing symlinks + ublk.json.
        let stop_res = handle.stop_with_phases(|phase, detail| {
            PoolIpcHandler::broadcast_stop_frame(
                &stop_streams,
                StreamFrame::StopPhase {
                    phase,
                    detail: detail.to_string(),
                },
            );
        });
        match &stop_res {
            Ok(()) => {
                PoolIpcHandler::broadcast_stop_frame(
                    &stop_streams,
                    StreamFrame::Done {
                        exit_code: 0,
                        message: Some("stopped cleanly".into()),
                    },
                );
            }
            Err(e) => {
                PoolIpcHandler::broadcast_stop_frame(
                    &stop_streams,
                    StreamFrame::Done {
                        exit_code: 1,
                        message: Some(format!("{e:#}")),
                    },
                );
            }
        }
        PoolIpcHandler::close_stop_streams(&stop_streams);

        // STRICTLY AFTER `ArrayHandle::stop()` finishes: shutdown IPC reactor
        // (unlinking `pool.sock`), unlink `meta.json`, and release `PoolLockGuard`.
        let srv_res = server.shutdown();
        let _ = remove_runtime_meta(&meta_path);
        drop(pool_lock_guard);
        stop_res?;
        srv_res?;
        println!("stopped cleanly");
        Ok(())
    }
}

// ---- `ferraid up` & `ferraid down` entrypoints ------------------------------

/// `ferraid up <pool>`: in `--foreground` mode invokes `PoolService::run`
/// directly; otherwise validates the local pool and starts
/// `ferraid@<pool_guid>.service` via `systemctl start`.
pub fn cmd_up(cfg: PoolServiceConfig, foreground: bool) -> Result<()> {
    if foreground {
        return PoolService::run(cfg);
    }

    let run_dir = resolve_run_dir(cfg.run_dir.as_deref());
    let host_base = host_pools_dir(cfg.host_config_dir.as_deref());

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
                "pool '{}' uses nonraid-compat parity and is unverified; run \
                 `ferraid nonraid verify {}` or start with `--read-only`",
                target.pool_name, target.pool_name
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
                target.pool_sock.display()
            ),
            Some(ConflictReason::PoolLocked {
                holder_pid: target.runtime_meta.as_ref().map(|m| m.pid),
            }),
        )
        .into());
    }

    let _ = host_base;
    let hints_path = sync_boot_start_hints(
        &run_dir,
        target.pool_guid,
        BootStartHints {
            allow_degraded: cfg.allow_degraded,
            read_only: cfg.read_only,
        },
    )?;
    let unit = format!("ferraid@{}.service", target.pool_guid.to_hex());
    println!(
        "starting systemd unit {unit} for pool '{}'...",
        target.pool_name
    );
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
    println!("pool '{}' is online ({unit})", target.pool_name);
    Ok(())
}

/// `ferraid down <pool> [--force] [--timeout SECS]`: mount-aware phased stop,
/// plus `--force` cleanup of orphaned quiesced `ublk.json` devices after a
/// crash loop when no worker is running (Design 02 §2.4–§2.5).
#[allow(clippy::too_many_arguments)]
pub fn cmd_down(
    pool: &str,
    force: bool,
    timeout_secs: u64,
    run_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
    by_ferraid_dir: Option<&Path>,
    json: bool,
    style: crate::render::RenderStyle,
) -> Result<u8> {
    let run_dir = resolve_run_dir(run_dir);
    let pools = discover_local_pools(&run_dir, host_config_dir);
    let target = match_pool_in_list(&pools, Some(pool), false)?.clone();

    if !target.is_live {
        // Crash-loop cleanup path (Design 02 §2.4): tear down orphaned quiesced
        // ublk devices recorded in `ublk.json` when `--force` is given.
        let ublk_path = ublk_json_path(&run_dir, target.pool_guid);
        if force && let Ok(Some(table)) = read_ublk_table(&ublk_path) {
            let deleted = array_target::force_delete_quiesced_vdevs(&table);
            let _ = remove_ublk_table(&ublk_path);
            let _ = remove_runtime_meta(&meta_json_path(&run_dir, target.pool_guid));
            let _ = std::fs::remove_file(pool_sock_path(&run_dir, target.pool_guid));
            if let Some(base) = default_by_ferraid_dir(by_ferraid_dir) {
                let _ = remove_pool_symlinks(&base, &target.pool_name);
            }
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "ok",
                        "pool": target.pool_name,
                        "deleted_quiesced_vdevs": deleted,
                    }))?
                );
            } else {
                println!(
                    "pool '{}': force-cleaned {} orphaned quiesced ublk device(s)",
                    target.pool_name, deleted
                );
            }
            return Ok(EXIT_OK);
        }
        bail!(
            "pool '{}' is not running (socket {} not live)",
            target.pool_name,
            target.pool_sock.display()
        );
    }

    let timeout_ms = timeout_secs.saturating_mul(1000);
    let outcome = ipc::stop_stream(&target.pool_sock, force, timeout_ms, |frame| {
        if !json && let StreamFrame::StopPhase { phase, detail } = frame {
            println!("  [{phase:?}] {detail}");
        }
    })?;

    match outcome {
        ipc::StopClientOutcome::Done { exit_code: 0, .. } => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "ok",
                        "pool": target.pool_name,
                        "exit_code": 0,
                    }))?
                );
            } else {
                println!("pool '{}' stopped", target.pool_name);
            }
            Ok(EXIT_OK)
        }
        ipc::StopClientOutcome::Done { exit_code, message } => {
            let msg = message.unwrap_or_else(|| format!("stop failed with exit code {exit_code}"));
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "error",
                        "message": msg,
                        "exit_code": exit_code,
                    }))?
                );
                return Err(CliExitError::error_printed(msg).into());
            }
            bail!("{msg}");
        }
        ipc::StopClientOutcome::Conflict(ConflictReason::MountedVdevs { vdevs }) => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "conflict",
                        "reason": "mounted_vdevs",
                        "pool": target.pool_name,
                        "vdevs": vdevs,
                        "exit_code": EXIT_CONFLICT,
                    }))?
                );
            } else {
                let text =
                    crate::render::format_mounted_vdevs_refusal(&target.pool_name, &vdevs, style);
                eprint!("{text}");
            }
            Err(CliExitError::conflict_printed(
                format!("pool '{}' has mounted volumes", target.pool_name),
                Some(ConflictReason::MountedVdevs { vdevs }),
            )
            .into())
        }
        ipc::StopClientOutcome::Conflict(other) => {
            let msg = format!("stop conflict: {other:?}");
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "conflict",
                        "conflict": other,
                        "exit_code": EXIT_CONFLICT,
                    }))?
                );
                return Err(CliExitError::conflict_printed(msg, Some(other)).into());
            }
            Err(CliExitError::conflict(msg, Some(other)).into())
        }
        ipc::StopClientOutcome::Error { code, message } => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "error",
                        "code": code,
                        "message": message,
                        "exit_code": EXIT_ERR,
                    }))?
                );
                return Err(CliExitError::error_printed(message).into());
            }
            bail!("{message}");
        }
    }
}

// ---- `ferraid internal udev-link` (Design 02 §2.5) --------------------------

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
        let ublk_path = dir.join(crate::pool_lock::UBLK_JSON_FILENAME);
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

// ---- `ferraid internal admin-helper` (Design 02 §3.2) -----------------------

/// Configuration for [`run_admin_helper`].
#[derive(Debug, Clone)]
pub struct AdminHelperConfig {
    pub idle_timeout: Duration,
    pub run_dir: Option<PathBuf>,
    pub host_config_dir: Option<PathBuf>,
    pub scan_dir: Option<PathBuf>,
    pub policy: Option<GroupPolicy>,
}

impl Default for AdminHelperConfig {
    fn default() -> Self {
        Self {
            idle_timeout: Duration::from_secs(30),
            run_dir: None,
            host_config_dir: None,
            scan_dir: None,
            policy: None,
        }
    }
}

struct InFlightGuard(Arc<AtomicUsize>);
impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct AdminHelperHandler {
    run_dir: PathBuf,
    host_config_dir: Option<PathBuf>,
    scan_dir: Option<PathBuf>,
    plan_cache: Arc<Mutex<PlanCache>>,
    last_activity: Arc<Mutex<Instant>>,
    in_flight: Arc<AtomicUsize>,
}

impl AdminHelperHandler {
    fn touch(&self) {
        *self.last_activity.lock().unwrap() = Instant::now();
    }

    fn resolve_plan_context(&self, action: &PlanAction) -> (u64, Option<Guid>, u64) {
        if let PlanAction::DiskWipe { devices } = action {
            // Probe target device anchors read-only so `derive_offline_plan`
            // binds `required_confirmations.confirm_pool` to the real owning
            // pool GUID (matching `execute_offline_action` and `ferraid-web`).
            return probe_wipe_pool_context(devices, self.host_config_dir.as_deref());
        }
        let pool_ref = match action {
            PlanAction::PoolImport { pool_or_guid, .. } => Some(pool_or_guid.as_str()),
            PlanAction::PoolRecover { pool }
            | PlanAction::DiskAdd { pool, .. }
            | PlanAction::DiskRemove { pool, .. }
            | PlanAction::DiskRebind { pool, .. }
            | PlanAction::NonraidConvert { pool } => Some(pool.as_str()),
            _ => None,
        };
        let Some(q) = pool_ref else {
            return (0, None, 0);
        };
        let pools = discover_all_pools(
            &self.run_dir,
            self.host_config_dir.as_deref(),
            self.scan_dir.as_deref(),
            true,
        )
        .unwrap_or_default();
        if let Ok(found) = match_pool_in_list(&pools, Some(q), false) {
            let pcover = found
                .meta
                .as_ref()
                .map(|m| {
                    m.members
                        .iter()
                        .filter(|mm| mm.role == ferraid_common::meta::MemberRole::Data)
                        .map(|mm| mm.effective_usable())
                        .max()
                        .unwrap_or(0)
                })
                .unwrap_or(0);
            (found.config_seqno, Some(found.pool_guid), pcover)
        } else {
            (0, None, 0)
        }
    }

    /// Refuse offline Ring-3 mutations if `pool` is currently running, acquire
    /// `pool.lock` when the pool GUID is known, and resolve member paths when
    /// an explicit `scan_dir` is configured.
    fn guard_stopped_pool(
        &self,
        pool: &str,
    ) -> Result<(Option<PoolLockGuard>, Vec<PathBuf>), Box<RpcResponse>> {
        if pool_admin::pool_daemon_running_in(pool, &self.run_dir, &[]).is_some() {
            return Err(Box::new(RpcResponse::Conflict(
                ConflictReason::PoolLocked { holder_pid: None },
            )));
        }
        let pools = discover_all_pools(
            &self.run_dir,
            self.host_config_dir.as_deref(),
            self.scan_dir.as_deref(),
            true,
        )
        .unwrap_or_default();
        let Ok(found) = match_pool_in_list(&pools, Some(pool), false) else {
            return Ok((None, Vec::new()));
        };
        if found.is_live {
            return Err(Box::new(RpcResponse::Conflict(
                ConflictReason::PoolLocked {
                    holder_pid: found.runtime_meta.as_ref().map(|m| m.pid),
                },
            )));
        }
        let lock_path = pool_lock_path(&self.run_dir, found.pool_guid);
        let lock = PoolLockGuard::acquire(Some(&lock_path), &[])
            .map_err(|e| Box::new(map_offline_err(e)))?;
        let member_paths = if self.scan_dir.is_some()
            && found
                .meta
                .as_ref()
                .is_none_or(|m| m.metadata_mode != MetadataMode::OffArray)
        {
            found.member_paths.values().map(PathBuf::from).collect()
        } else {
            Vec::new()
        };
        Ok((Some(lock), member_paths))
    }

    fn execute_offline_action(&self, action: PlanAction, confirm: ConfirmFlags) -> RpcResponse {
        match action {
            PlanAction::PoolCreate(spec) => {
                let data: Vec<PathBuf> = spec.data.iter().map(PathBuf::from).collect();
                let parity: Vec<PathBuf> = spec.parity.iter().map(PathBuf::from).collect();
                let data_init = if confirm.adopt {
                    DataInitMode::Adopt
                } else if spec.raw {
                    DataInitMode::Raw
                } else {
                    DataInitMode::Fresh
                };
                let opts = CreateOptions {
                    metadata_mode: spec.metadata_mode,
                    data_init,
                    force: confirm.force,
                    host_config_dir: self.host_config_dir.clone(),
                    meta_dir: spec.meta_dir.map(PathBuf::from),
                    config_mirrors: spec.config_backups.into_iter().map(PathBuf::from).collect(),
                    ..Default::default()
                };
                let granule = spec.granule_size.unwrap_or(DEFAULT_GRANULE_SIZE);
                let region = spec.region_size.unwrap_or(DEFAULT_REGION_SIZE);
                match pool_create::format_pool_with_options(
                    &spec.pool, &data, &parity, granule, region, &opts,
                ) {
                    Ok(_) => RpcResponse::Ok,
                    Err(e) => map_offline_err(e),
                }
            }
            PlanAction::PoolImport {
                pool_or_guid,
                assume_clean,
            } => match pool_admin::import_pool(
                &pool_or_guid,
                &[],
                assume_clean,
                self.host_config_dir.as_deref(),
                &[],
            ) {
                Ok(_) => RpcResponse::Ok,
                Err(e) => map_offline_err(e),
            },
            PlanAction::PoolRecover { pool } => {
                let (_lock, members) = match self.guard_stopped_pool(&pool) {
                    Ok(g) => g,
                    Err(resp) => return *resp,
                };
                match pool_admin::recover_pool_offline(
                    &pool,
                    &members,
                    self.host_config_dir.as_deref(),
                ) {
                    Ok(_) => RpcResponse::Ok,
                    Err(e) => map_offline_err(e),
                }
            }
            PlanAction::DiskAdd {
                pool,
                devices,
                zeroed_slot,
            } => {
                if zeroed_slot.is_some() {
                    return RpcResponse::Error {
                        code: RpcErrorCode::InvalidState,
                        message: "nonraid-compat --zeroed --slot implementation pending Doc 3"
                            .into(),
                    };
                }
                let (_lock, members) = match self.guard_stopped_pool(&pool) {
                    Ok(g) => g,
                    Err(resp) => return *resp,
                };
                let data: Vec<PathBuf> = devices.into_iter().map(PathBuf::from).collect();
                let opts = AddOptions {
                    data_init: if confirm.adopt {
                        DataInitMode::Adopt
                    } else {
                        DataInitMode::Fresh
                    },
                    force: confirm.force,
                    host_config_dir: self.host_config_dir.clone(),
                    meta_dir: None,
                };
                match pool_admin::add_data_disks_with_options(&pool, &members, &data, &opts) {
                    Ok(_) => RpcResponse::Ok,
                    Err(e) => map_offline_err(e),
                }
            }
            PlanAction::DiskRemove { pool, disk, wipe } => {
                let (_lock, members) = match self.guard_stopped_pool(&pool) {
                    Ok(g) => g,
                    Err(resp) => return *resp,
                };
                let opts = RemoveOptions {
                    host_config_dir: self.host_config_dir.clone(),
                    meta_dir: None,
                };
                match pool_admin::remove_disk_with_wipe(&pool, &members, &disk, wipe, &opts) {
                    Ok(_) => RpcResponse::Ok,
                    Err(e) => map_offline_err(e),
                }
            }
            PlanAction::DiskWipe { devices } => {
                let Some(ref confirm_pool) = confirm.confirm_pool else {
                    return RpcResponse::Error {
                        code: RpcErrorCode::InvalidRequest,
                        message:
                            "confirmation required: pass --confirm-pool <pool-or-guid> for disk wipe"
                                .into(),
                    };
                };
                let paths: Vec<PathBuf> = devices.into_iter().map(PathBuf::from).collect();
                match pool_admin::wipe_devices_for_pool(
                    &paths,
                    confirm_pool,
                    self.host_config_dir.as_deref(),
                    Some(&self.run_dir),
                ) {
                    Ok(_) => RpcResponse::Ok,
                    Err(e) => map_offline_err(e),
                }
            }
            PlanAction::DiskRebind { pool, disk, dev } => {
                let (_lock, members) = match self.guard_stopped_pool(&pool) {
                    Ok(g) => g,
                    Err(resp) => return *resp,
                };
                let maps = vec![(disk, PathBuf::from(dev))];
                match pool_admin::rebind_disks_with_devices(
                    &pool,
                    &members,
                    &maps,
                    self.host_config_dir.as_deref(),
                    confirm.force,
                ) {
                    Ok(_) => RpcResponse::Ok,
                    Err(e) => map_offline_err(e),
                }
            }
            PlanAction::NonraidImport(_) | PlanAction::NonraidConvert { .. } => {
                RpcResponse::Error {
                    code: RpcErrorCode::InvalidState,
                    message: "nonraid-compat runtime implementation pending Doc 3".into(),
                }
            }
            _ => RpcResponse::Error {
                code: RpcErrorCode::InvalidRequest,
                message: "online Ring-2 actions must execute on pool.sock".into(),
            },
        }
    }

    fn scan_system(&self) -> SystemScanResult {
        let pools = discover_all_pools(
            &self.run_dir,
            self.host_config_dir.as_deref(),
            self.scan_dir.as_deref(),
            true,
        )
        .unwrap_or_default();

        let scanned_pools: Vec<ScannedPool> = pools
            .iter()
            .map(|p| {
                let (metadata_mode, parity_scheme, member_count) = p
                    .meta
                    .as_ref()
                    .map(|m| (m.metadata_mode, m.parity_scheme, m.members.len()))
                    .unwrap_or((
                        MetadataMode::ParityMeta,
                        ParityScheme::Native,
                        p.raw_anchor_count,
                    ));
                ScannedPool {
                    pool_name: p.pool_name.clone(),
                    pool_guid: p.pool_guid,
                    config_seqno: p.config_seqno,
                    metadata_mode,
                    parity_scheme,
                    local: p.locality == PoolLocality::Local,
                    member_count,
                    found_members: p.member_paths.len().max(p.raw_anchor_count),
                }
            })
            .collect();

        let mut scanned_devices = Vec::new();
        let dev_dir = self
            .scan_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from(discovery::DEFAULT_SCAN_DIR));
        if let Ok(rd) = std::fs::read_dir(&dev_dir) {
            let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
            entries.sort();
            for p in entries {
                let probed = probe_device(&p);
                if probed.exists && probed.len_bytes > 0 {
                    let in_use = !probed.mounts.is_empty() || !probed.holders.is_empty();
                    scanned_devices.push(ScannedDevice {
                        path: probed.display_path,
                        size_bytes: probed.len_bytes,
                        model: None,
                        serial: None,
                        signatures: probed.signatures,
                        in_use,
                    });
                }
            }
        }

        SystemScanResult {
            pools: scanned_pools,
            devices: scanned_devices,
        }
    }
}

fn map_offline_err(err: anyhow::Error) -> RpcResponse {
    if let Some(locked) = err.downcast_ref::<PoolLockedError>() {
        return RpcResponse::Conflict(ConflictReason::PoolLocked {
            holder_pid: locked.holder_pid,
        });
    }
    let (code, _) = classify_error_exit(&err);
    if code == EXIT_CONFLICT {
        return RpcResponse::Conflict(ConflictReason::PoolLocked { holder_pid: None });
    }
    RpcResponse::Error {
        code: RpcErrorCode::InvalidState,
        message: format!("{err:#}"),
    }
}

impl IpcHandler for AdminHelperHandler {
    fn handle(&self, peer: PeerAuth, req: RpcRequest) -> HandlerAction {
        let _guard = InFlightGuard(Arc::clone(&self.in_flight));
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        self.touch();

        if peer.role != PeerRole::Admin {
            return HandlerAction::Reply(RpcResponse::Error {
                code: RpcErrorCode::PermissionDenied,
                message: "admin.sock requires Ring-3 Admin privileges (root or ferraid group)"
                    .into(),
            });
        }

        match req {
            RpcRequest::Ping => HandlerAction::Reply(RpcResponse::Pong),
            RpcRequest::ScanSystem => {
                HandlerAction::Reply(RpcResponse::SystemScan(self.scan_system()))
            }
            RpcRequest::Plan { action } => {
                if action.is_online() {
                    return HandlerAction::Reply(RpcResponse::Error {
                        code: RpcErrorCode::InvalidRequest,
                        message: "online Ring-2 actions must be planned on pool.sock".into(),
                    });
                }
                let (seqno, guid, pcover) = self.resolve_plan_context(&action);
                match derive_offline_plan(&action, seqno, guid, pcover) {
                    Ok(derived) => {
                        let plan = self.plan_cache.lock().unwrap().insert(
                            action,
                            derived,
                            seqno,
                            Instant::now(),
                        );
                        HandlerAction::Reply(RpcResponse::Plan(plan))
                    }
                    Err(msg) => HandlerAction::Reply(RpcResponse::Error {
                        code: RpcErrorCode::InvalidRequest,
                        message: msg,
                    }),
                }
            }
            RpcRequest::Execute {
                plan_token,
                confirm,
            } => {
                let peeked = {
                    let cache = self.plan_cache.lock().unwrap();
                    cache
                        .peek(&plan_token)
                        .map(|p| (p.action.clone(), p.target_paths.clone()))
                };
                let Some((action_preview, target_paths)) = peeked else {
                    return HandlerAction::Reply(RpcResponse::Error {
                        code: RpcErrorCode::NotFound,
                        message: "unknown or already-consumed plan_token".into(),
                    });
                };
                let (seqno, guid, _) = self.resolve_plan_context(&action_preview);
                let (_probed, current_fp) = fingerprint_paths(&target_paths, seqno, guid);
                let validated = self.plan_cache.lock().unwrap().validate_and_take(
                    &plan_token,
                    &current_fp,
                    &confirm,
                    Instant::now(),
                );
                match validated {
                    Ok(pending) => {
                        HandlerAction::Reply(self.execute_offline_action(pending.action, confirm))
                    }
                    Err(PlanValidationError::NotFound) => {
                        HandlerAction::Reply(RpcResponse::Error {
                            code: RpcErrorCode::NotFound,
                            message: "unknown or already-consumed plan_token".into(),
                        })
                    }
                    Err(PlanValidationError::Conflict(reason)) => {
                        HandlerAction::Reply(RpcResponse::Conflict(reason))
                    }
                    Err(PlanValidationError::MissingConfirmation(msg)) => {
                        HandlerAction::Reply(RpcResponse::Error {
                            code: RpcErrorCode::InvalidRequest,
                            message: msg,
                        })
                    }
                }
            }
            RpcRequest::StartPool {
                pool,
                allow_degraded,
                read_only,
            } => {
                let all = discover_all_pools(
                    &self.run_dir,
                    self.host_config_dir.as_deref(),
                    self.scan_dir.as_deref(),
                    true,
                )
                .unwrap_or_default();
                let target = match match_pool_in_list(&all, Some(&pool), false) {
                    Ok(p) => p,
                    Err(e) => {
                        return HandlerAction::Reply(RpcResponse::Error {
                            code: RpcErrorCode::NotFound,
                            message: format!("{e:#}"),
                        });
                    }
                };
                if target.locality == PoolLocality::Foreign {
                    return HandlerAction::Reply(RpcResponse::Conflict(
                        ConflictReason::ForeignPoolNotImported {
                            pool_guid: target.pool_guid,
                        },
                    ));
                }
                if target
                    .meta
                    .as_ref()
                    .is_some_and(|m| m.parity_scheme == ParityScheme::NonraidPq)
                    && !read_only
                {
                    return HandlerAction::Reply(RpcResponse::Conflict(
                        ConflictReason::UnverifiedNonraidPool,
                    ));
                }
                if target.is_live {
                    return HandlerAction::Reply(RpcResponse::Conflict(
                        ConflictReason::PoolLocked {
                            holder_pid: target.runtime_meta.as_ref().map(|m| m.pid),
                        },
                    ));
                }
                let hints_path = match sync_boot_start_hints(
                    &self.run_dir,
                    target.pool_guid,
                    BootStartHints {
                        allow_degraded,
                        read_only,
                    },
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        return HandlerAction::Reply(RpcResponse::Error {
                            code: RpcErrorCode::Internal,
                            message: format!("write boot start hints: {e:#}"),
                        });
                    }
                };
                let unit = format!("ferraid@{}.service", target.pool_guid.to_hex());
                match Command::new("systemctl").args(["start", &unit]).status() {
                    Ok(s) if s.success() => HandlerAction::Reply(RpcResponse::Ok),
                    Ok(s) => {
                        let _ = remove_boot_start_hints(&hints_path);
                        HandlerAction::Reply(RpcResponse::Error {
                            code: RpcErrorCode::Internal,
                            message: format!("systemctl start {unit} failed with {s}"),
                        })
                    }
                    Err(e) => {
                        let _ = remove_boot_start_hints(&hints_path);
                        HandlerAction::Reply(RpcResponse::Error {
                            code: RpcErrorCode::Internal,
                            message: format!("failed to run systemctl start {unit}: {e}"),
                        })
                    }
                }
            }
            _ => HandlerAction::Reply(RpcResponse::Error {
                code: RpcErrorCode::InvalidRequest,
                message: "operation not supported on admin.sock (use pool.sock for live pools)"
                    .into(),
            }),
        }
    }
}

const SD_LISTEN_FDS_START: RawFd = 3;
const LISTEN_PID_ENV: &str = "LISTEN_PID";
const LISTEN_FDS_ENV: &str = "LISTEN_FDS";
const LISTEN_FDNAMES_ENV: &str = "LISTEN_FDNAMES";

/// Verify that `fd` is an open listening `AF_UNIX` `SOCK_STREAM` socket and
/// mark it `FD_CLOEXEC` so child processes (`systemctl start`) never inherit
/// systemd's listening descriptor.
fn validate_unix_stream_listener_fd(fd: RawFd) -> Result<()> {
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if flags < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("fcntl(F_GETFD) on systemd activation fd {fd}"));
    }
    if unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) } < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("fcntl(F_SETFD, FD_CLOEXEC) on fd {fd}"));
    }

    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("fstat systemd activation fd {fd}"));
    }
    ensure!(
        (st.st_mode & libc::S_IFMT) == libc::S_IFSOCK,
        "systemd activation fd {fd} is not a socket"
    );

    let mut domain: libc::c_int = 0;
    let mut optlen = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    if unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_DOMAIN,
            (&mut domain as *mut libc::c_int).cast(),
            &mut optlen,
        )
    } < 0
    {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("getsockopt(SO_DOMAIN) on fd {fd}"));
    }
    ensure!(
        domain == libc::AF_UNIX,
        "systemd activation fd {fd} domain {domain} != AF_UNIX"
    );

    let mut sock_type: libc::c_int = 0;
    optlen = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    if unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_TYPE,
            (&mut sock_type as *mut libc::c_int).cast(),
            &mut optlen,
        )
    } < 0
    {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("getsockopt(SO_TYPE) on fd {fd}"));
    }
    ensure!(
        sock_type == libc::SOCK_STREAM,
        "systemd activation fd {fd} type {sock_type} != SOCK_STREAM"
    );

    let mut accepting: libc::c_int = 0;
    optlen = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    if unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_ACCEPTCONN,
            (&mut accepting as *mut libc::c_int).cast(),
            &mut optlen,
        )
    } < 0
    {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("getsockopt(SO_ACCEPTCONN) on fd {fd}"));
    }
    ensure!(
        accepting != 0,
        "systemd activation fd {fd} is not a listening socket"
    );
    Ok(())
}

fn adopt_systemd_listener_from(
    listen_pid: Option<&str>,
    listen_fds: Option<&str>,
    current_pid: u32,
    start_fd: RawFd,
) -> Result<Option<UnixListener>> {
    let Some(pid_str) = listen_pid.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let Ok(pid) = pid_str.parse::<u32>() else {
        return Ok(None);
    };
    if pid != current_pid {
        return Ok(None);
    }
    let Some(fds_str) = listen_fds.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let fds = fds_str
        .parse::<usize>()
        .with_context(|| format!("invalid {LISTEN_FDS_ENV} value {fds_str:?}"))?;
    if fds < 1 {
        return Ok(None);
    }

    validate_unix_stream_listener_fd(start_fd)?;
    for extra in 1..fds {
        let efd = start_fd + extra as RawFd;
        let flags = unsafe { libc::fcntl(efd, libc::F_GETFD) };
        if flags >= 0 {
            let _ = unsafe { libc::fcntl(efd, libc::F_SETFD, flags | libc::FD_CLOEXEC) };
        }
    }
    // Safety: `start_fd` was handed off to this exact PID by systemd and
    // verified as a listening AF_UNIX SOCK_STREAM socket.
    Ok(Some(unsafe { UnixListener::from_raw_fd(start_fd) }))
}

fn adopt_systemd_admin_listener() -> Result<Option<UnixListener>> {
    let listen_pid = std::env::var(LISTEN_PID_ENV).ok();
    let listen_fds = std::env::var(LISTEN_FDS_ENV).ok();
    let adopted = adopt_systemd_listener_from(
        listen_pid.as_deref(),
        listen_fds.as_deref(),
        std::process::id(),
        SD_LISTEN_FDS_START,
    )?;
    if adopted.is_some() {
        // Clear systemd socket-activation variables before spawning reactor
        // threads or child processes (`systemctl start`).
        // Safety: invoked during single-threaded `admin-helper` startup before
        // any threads are spawned.
        unsafe {
            std::env::remove_var(LISTEN_PID_ENV);
            std::env::remove_var(LISTEN_FDS_ENV);
            std::env::remove_var(LISTEN_FDNAMES_ENV);
        }
    }
    Ok(adopted)
}

/// Run the optional stateless Ring-3 `admin-helper` socket server on
/// `<run_dir>/admin.sock` (or an inherited systemd `LISTEN_FDS` socket fd 3
/// without re-binding or unlinking it on exit), exiting cleanly after
/// `cfg.idle_timeout` with zero active clients and zero unexpired plans
/// (Design 02 §3.2).
pub fn run_admin_helper(cfg: AdminHelperConfig) -> Result<()> {
    let activated = adopt_systemd_admin_listener()?;
    run_admin_helper_inner(cfg, activated)
}

fn run_admin_helper_inner(
    cfg: AdminHelperConfig,
    activated_listener: Option<UnixListener>,
) -> Result<()> {
    let run_dir = resolve_run_dir(cfg.run_dir.as_deref());
    let sock_path = admin_sock_path(&run_dir);
    let policy = cfg.policy.unwrap_or_else(GroupPolicy::from_system);
    let plan_cache = Arc::new(Mutex::new(PlanCache::new()));
    let last_activity = Arc::new(Mutex::new(Instant::now()));
    let in_flight = Arc::new(AtomicUsize::new(0));

    let handler = AdminHelperHandler {
        run_dir,
        host_config_dir: cfg.host_config_dir,
        scan_dir: cfg.scan_dir,
        plan_cache: Arc::clone(&plan_cache),
        last_activity: Arc::clone(&last_activity),
        in_flight: Arc::clone(&in_flight),
    };

    let server = if let Some(listener) = activated_listener {
        log::info!("admin-helper adopted systemd socket-activation listener");
        ipc::serve_v2_listener(listener, policy, false, handler)?
    } else {
        let srv = ipc::serve_v2(&sock_path, policy, handler)?;
        // Tighten admin.sock permissions to 0660 per Design 02 §2.2 & §3.2.
        if let Err(e) = std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o660))
        {
            log::warn!("could not chmod 0660 {}: {e}", sock_path.display());
        }
        srv
    };

    reset_signal_counter();
    install_signal_handlers();

    loop {
        if signalled() {
            break;
        }
        let active = in_flight.load(Ordering::Acquire);
        let has_plans = !plan_cache.lock().unwrap().is_empty();
        let idle = last_activity.lock().unwrap().elapsed();
        let plans_all_expired = idle >= Duration::from_secs(crate::planner::DEFAULT_PLAN_TTL_SECS);
        if active == 0 && (!has_plans || plans_all_expired) && idle >= cfg.idle_timeout {
            log::info!(
                "admin-helper idle timeout ({:?}) reached with 0 active clients & 0 active plans; exiting",
                cfg.idle_timeout
            );
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    server.shutdown()?;
    Ok(())
}

/// Helper for unit tests and CLI: return `<run_dir>/pools/<guid>` path.
pub fn pool_runtime_dir_for(run_dir: &Path, guid: Guid) -> PathBuf {
    pool_run_dir(run_dir, guid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool_lock::{
        UBLK_TABLE_SCHEMA_VERSION, UblkDeviceEntry, UblkRecoveryTable, write_ublk_table,
    };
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
            pool_sock: PathBuf::from(format!("/run/ferraid/pools/{}/pool.sock", g.to_hex())),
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
    fn admin_helper_handles_ping_scan_plan_and_exits_on_idle_timeout() {
        let dir = TmpDir::new("admin_helper");
        let run_dir = dir.path().join("run");
        let var_dir = dir.path().join("var");
        let scan_dir = dir.path().join("scan");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&var_dir).unwrap();
        std::fs::create_dir_all(&scan_dir).unwrap();

        // Use a custom GroupPolicy that authorizes current uid/gid as Admin.
        let cur_gid = unsafe { libc::getegid() };
        let policy = GroupPolicy {
            admin_gid: Some(cur_gid),
            mon_gid: None,
        };
        let cfg = AdminHelperConfig {
            idle_timeout: Duration::from_millis(300),
            run_dir: Some(run_dir.clone()),
            host_config_dir: Some(var_dir),
            scan_dir: Some(scan_dir),
            policy: Some(policy),
        };
        let sock = admin_sock_path(&run_dir);
        let handle = std::thread::spawn(move || run_admin_helper(cfg));

        // Wait for admin.sock to appear.
        let deadline = Instant::now() + Duration::from_secs(3);
        while !sock.exists() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(sock.exists(), "admin.sock should bind");

        // Ping works.
        assert!(matches!(
            ipc::request(&sock, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        // ScanSystem works.
        assert!(matches!(
            ipc::request(&sock, &RpcRequest::ScanSystem).unwrap(),
            RpcResponse::SystemScan(_)
        ));
        // Online action rejected on admin.sock.
        assert!(matches!(
            ipc::request(
                &sock,
                &RpcRequest::Plan {
                    action: PlanAction::PoolRename {
                        new_name: "renamed".into(),
                    }
                }
            )
            .unwrap(),
            RpcResponse::Error {
                code: RpcErrorCode::InvalidRequest,
                ..
            }
        ));

        // Server exits cleanly once idle_timeout elapses with 0 plans & 0 clients.
        handle.join().unwrap().unwrap();
        assert!(!sock.exists(), "admin.sock must be unlinked on idle exit");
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
                metadata_mode: MetadataMode::ParityMeta,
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
        let _held = PoolLockGuard::acquire(Some(&lock_path), &[]).unwrap();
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
                metadata_mode: MetadataMode::ParityMeta,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let devs = vec![d0.clone(), p0.clone()];
        let rr = pool_admin::rename_pool_offline("alpha", "beta", &devs, Some(&host_dir)).unwrap();
        assert_eq!(rr.old_name, "alpha");
        assert_eq!(rr.new_name, "beta");

        let dr =
            pool_admin::rename_disk_offline("beta", "d0", "data0", &devs, Some(&host_dir)).unwrap();
        assert_eq!(dr.old_name, "d0");
        assert_eq!(dr.new_name, "data0");

        let rec = pool_admin::recover_pool_offline("beta", &devs, Some(&host_dir)).unwrap();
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
    fn systemd_socket_activation_validation_and_admin_helper_lifecycle() {
        use std::os::unix::io::{AsRawFd, IntoRawFd};
        use std::os::unix::net::UnixDatagram;

        let dir = TmpDir::new("admin_sd_activate");
        let run_dir = dir.path().join("run");
        let var_dir = dir.path().join("var");
        let scan_dir = dir.path().join("scan");
        std::fs::create_dir_all(&run_dir).unwrap();
        std::fs::create_dir_all(&var_dir).unwrap();
        std::fs::create_dir_all(&scan_dir).unwrap();

        // 1. Regular file and SOCK_DGRAM sockets are rejected by validator.
        let reg_path = dir.path().join("not_a_sock");
        let reg_file = File::create(&reg_path).unwrap();
        assert!(validate_unix_stream_listener_fd(reg_file.as_raw_fd()).is_err());

        let dgram_path = dir.path().join("dgram.sock");
        let dgram = UnixDatagram::bind(&dgram_path).unwrap();
        assert!(validate_unix_stream_listener_fd(dgram.as_raw_fd()).is_err());

        // 2. Pre-bound AF_UNIX SOCK_STREAM listener validates, sets FD_CLOEXEC,
        //    and respects PID / LISTEN_FDS gating.
        let sock = admin_sock_path(&run_dir);
        let systemd_listener = UnixListener::bind(&sock).unwrap();
        let pid = std::process::id();
        let pid_str = pid.to_string();

        // Wrong LISTEN_PID returns Ok(None) without taking ownership.
        assert!(
            adopt_systemd_listener_from(
                Some("999999"),
                Some("1"),
                pid,
                systemd_listener.as_raw_fd()
            )
            .unwrap()
            .is_none()
        );
        // LISTEN_FDS=0 returns Ok(None).
        assert!(
            adopt_systemd_listener_from(
                Some(&pid_str),
                Some("0"),
                pid,
                systemd_listener.as_raw_fd()
            )
            .unwrap()
            .is_none()
        );

        // Matching PID + LISTEN_FDS=1 adopts a cloned fd and sets FD_CLOEXEC.
        let handoff_fd = systemd_listener.try_clone().unwrap().into_raw_fd();
        let adopted = adopt_systemd_listener_from(Some(&pid_str), Some("1"), pid, handoff_fd)
            .unwrap()
            .expect("should adopt pre-bound listening socket");
        let fd_flags = unsafe { libc::fcntl(adopted.as_raw_fd(), libc::F_GETFD) };
        assert_ne!(fd_flags & libc::FD_CLOEXEC, 0, "FD_CLOEXEC must be set");

        // 3. Running admin-helper with the adopted listener serves Ping/ScanSystem
        //    and exits on idle timeout WITHOUT unlinking systemd's admin.sock!
        let cur_gid = unsafe { libc::getegid() };
        let cfg = AdminHelperConfig {
            idle_timeout: Duration::from_millis(250),
            run_dir: Some(run_dir),
            host_config_dir: Some(var_dir),
            scan_dir: Some(scan_dir),
            policy: Some(GroupPolicy {
                admin_gid: Some(cur_gid),
                mon_gid: None,
            }),
        };
        let handle = std::thread::spawn(move || run_admin_helper_inner(cfg, Some(adopted)));
        assert!(matches!(
            ipc::request(&sock, &RpcRequest::Ping).unwrap(),
            RpcResponse::Pong
        ));
        assert!(matches!(
            ipc::request(&sock, &RpcRequest::ScanSystem).unwrap(),
            RpcResponse::SystemScan(_)
        ));
        handle.join().unwrap().unwrap();
        assert!(
            sock.exists(),
            "socket-activated admin-helper must NOT unlink systemd's admin.sock on idle exit"
        );
        drop(systemd_listener);
    }

    #[test]
    fn boot_start_hints_sync_and_merge_into_pool_service_config() {
        let dir = TmpDir::new("boot_hints");
        let run_dir = dir.path().join("run");
        let guid = Guid([0x55; 32]);

        // Writing non-default hints creates start_opts.json; consuming merges
        // both flags and unlinks the file.
        let path = sync_boot_start_hints(
            &run_dir,
            guid,
            BootStartHints {
                allow_degraded: true,
                read_only: true,
            },
        )
        .unwrap();
        assert!(path.exists());

        let mut cfg = PoolServiceConfig::for_pool(guid.to_hex());
        assert!(!cfg.allow_degraded && !cfg.read_only);
        assert!(apply_boot_start_hints(&run_dir, guid, &mut cfg).unwrap());
        assert!(cfg.allow_degraded);
        assert!(cfg.read_only);
        assert!(!path.exists());
        // Second call is a clean no-op.
        assert!(!apply_boot_start_hints(&run_dir, guid, &mut cfg).unwrap());

        // Writing default (false, false) hints clears any stale file cleanly.
        sync_boot_start_hints(
            &run_dir,
            guid,
            BootStartHints {
                allow_degraded: true,
                read_only: false,
            },
        )
        .unwrap();
        assert!(path.exists());
        sync_boot_start_hints(&run_dir, guid, BootStartHints::default()).unwrap();
        assert!(!path.exists());
    }

    #[test]
    fn online_disk_rename_refreshes_ublk_json_for_udev_link() {
        let dir = TmpDir::new("rename_ublk");
        let run_dir = dir.path().join("run");
        let host_dir = dir.path().join("var");
        let by_ferraid = dir.path().join("by-ferraid");
        std::fs::create_dir_all(&run_dir).unwrap();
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
                metadata_mode: MetadataMode::ParityMeta,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let opts = StartOptions {
            host_config_dir: Some(host_dir),
            symlink_base_dir: Some(by_ferraid.clone()),
            ..Default::default()
        };
        let boot = coordinator::spawn_with_options(vec![d0, p0], opts).unwrap();
        boot.waiter.wait().unwrap();

        let guid = boot.meta.array_guid;
        let d0_guid = boot.vdev_guids[0];
        let meta_path = meta_json_path(&run_dir, guid);
        let ublk_path = ublk_json_path(&run_dir, guid);
        let rmeta = RuntimeMeta {
            pool_guid: guid.to_hex(),
            pool_name: "renpool".into(),
            pid: std::process::id(),
            boot_id: boot.boot_id,
            protocol_version: PROTOCOL_VERSION,
            started_at_unix: 1_700_000_000,
        };
        write_runtime_meta(&meta_path, &rmeta).unwrap();
        write_ublk_table(
            &ublk_path,
            &UblkRecoveryTable {
                schema_version: UBLK_TABLE_SCHEMA_VERSION,
                pool_guid: guid.to_hex(),
                recovery_reissue: true,
                devices: vec![UblkDeviceEntry {
                    member_guid: d0_guid.to_hex(),
                    name: "d0".into(),
                    dev_id: 5,
                    size_bytes: boot.vdev_sizes[0],
                }],
            },
        )
        .unwrap();
        let initial_link = crate::pool_lock::ensure_member_symlink(
            &by_ferraid,
            "renpool",
            "d0",
            Path::new("/dev/ublkb5"),
        )
        .unwrap();
        assert!(std::fs::symlink_metadata(&initial_link).is_ok());
        boot.handle.set_vdevs(
            vec![coordinator::AttachedVdevBinding {
                name: "d0".into(),
                dev_id: 5,
                bdev_path: "/dev/ublkb5".into(),
                symlink_path: Some(initial_link.display().to_string()),
                size_bytes: boot.vdev_sizes[0],
                guest_telemetry: Arc::new(crate::metered_dev::GuestVdevTelemetry::new()),
            }],
            false,
            0,
        );

        let handler = Arc::new(PoolIpcHandler {
            coord: boot.handle.clone(),
            stop_requested: Arc::new(AtomicBool::new(false)),
            stopping: Arc::new(AtomicBool::new(false)),
            stop_streams: Arc::new(Mutex::new(Vec::new())),
            next_sub_id: AtomicU64::new(0),
            meta_path,
            ublk_path: ublk_path.clone(),
            runtime_meta: Arc::new(Mutex::new(rmeta)),
        });
        let admin_peer = PeerAuth {
            pid: std::process::id() as i32,
            uid: 0,
            gid: 0,
            role: PeerRole::Admin,
        };

        // Two-step Plan -> Execute online DiskRename through PoolIpcHandler.
        let plan = match handler.handle(
            admin_peer,
            RpcRequest::Plan {
                action: PlanAction::DiskRename {
                    disk: "d0".into(),
                    new_name: "media0".into(),
                },
            },
        ) {
            HandlerAction::Reply(RpcResponse::Plan(p)) => p,
            _ => panic!("expected Plan reply"),
        };
        assert!(matches!(
            handler.handle(
                admin_peer,
                RpcRequest::Execute {
                    plan_token: plan.plan_token,
                    confirm: ConfirmFlags::default(),
                },
            ),
            HandlerAction::Reply(RpcResponse::Ok)
        ));

        // 1. Symlink rotated from d0 -> media0.
        assert!(std::fs::symlink_metadata(by_ferraid.join("renpool/d0")).is_err());
        assert_eq!(
            std::fs::read_link(by_ferraid.join("renpool/media0")).unwrap(),
            PathBuf::from("/dev/ublkb5")
        );
        // 2. ublk.json updated atomically & udev-link immediately sees media0!
        let updated = read_ublk_table(&ublk_path).unwrap().unwrap();
        assert_eq!(updated.devices[0].name, "media0");
        assert_eq!(
            udev_link_lookup("ublkb5", &run_dir).unwrap(),
            Some(("renpool".into(), "media0".into()))
        );
        assert_eq!(created.array_guid, guid);

        // 3. Concurrent `refresh_runtime_files` calls stay serialized and consistent.
        let mut threads = Vec::new();
        for _ in 0..4 {
            let h = Arc::clone(&handler);
            threads.push(std::thread::spawn(move || {
                for _ in 0..10 {
                    h.refresh_runtime_files();
                }
            }));
        }
        for th in threads {
            th.join().unwrap();
        }
        let after_concurrent = read_ublk_table(&ublk_path).unwrap().unwrap();
        assert_eq!(after_concurrent.devices[0].name, "media0");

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

    #[test]
    fn verify_probed_member_identities_detects_swapped_device() {
        let dir = TmpDir::new("member_id_check");
        let p = dir.path().join("d0.img");
        std::fs::write(&p, b"orig").unwrap();

        let guard = PoolLockGuard::acquire(None, std::slice::from_ref(&p)).unwrap();
        let ids = guard.locked_member_identities().to_vec();
        guard.release();

        // Unchanged path passes.
        verify_probed_member_identities(&ids).unwrap();

        // Atomic swap to a different inode is detected and rejected.
        let p_new = dir.path().join("d0_swap.img");
        std::fs::write(&p_new, b"swapped").unwrap();
        std::fs::rename(&p_new, &p).unwrap();
        let err = verify_probed_member_identities(&ids).unwrap_err();
        assert!(
            format!("{err:#}").contains("changed device identity"),
            "got: {err:#}"
        );
    }

    #[test]
    fn admin_helper_disk_wipe_plan_and_execute_end_to_end() {
        let dir = TmpDir::new("admin_wipe_e2e");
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
            "wipepool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            4096,
            64 << 10,
            &CreateOptions {
                metadata_mode: MetadataMode::ParityMeta,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(host_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let handler = AdminHelperHandler {
            run_dir,
            host_config_dir: Some(host_dir),
            scan_dir: None,
            plan_cache: Arc::new(Mutex::new(PlanCache::new())),
            last_activity: Arc::new(Mutex::new(Instant::now())),
            in_flight: Arc::new(AtomicUsize::new(0)),
        };
        let admin_peer = PeerAuth {
            pid: std::process::id() as i32,
            uid: 0,
            gid: 0,
            role: PeerRole::Admin,
        };

        // 1. Plan resolves owning pool GUID from p0's anchor and demands confirm_pool.
        let plan = match handler.handle(
            admin_peer,
            RpcRequest::Plan {
                action: PlanAction::DiskWipe {
                    devices: vec![p0.display().to_string()],
                },
            },
        ) {
            HandlerAction::Reply(RpcResponse::Plan(p)) => p,
            HandlerAction::Reply(other) => panic!("expected Plan reply, got {other:?}"),
            _ => panic!("expected Reply action"),
        };
        assert_eq!(
            plan.required_confirmations.confirm_pool.as_deref(),
            Some(created.array_guid.to_hex().as_str())
        );
        assert!(!plan.required_confirmations.force);

        // 2. Execute without confirm_pool is rejected with confirmation error.
        match handler.handle(
            admin_peer,
            RpcRequest::Execute {
                plan_token: plan.plan_token.clone(),
                confirm: ConfirmFlags::default(),
            },
        ) {
            HandlerAction::Reply(RpcResponse::Error {
                code: RpcErrorCode::InvalidRequest,
                message,
            }) => {
                assert!(
                    message.contains("--confirm-pool"),
                    "expected --confirm-pool message, got: {message}"
                );
            }
            HandlerAction::Reply(other) => {
                panic!("expected InvalidRequest confirmation error, got {other:?}")
            }
            _ => panic!("expected Reply action"),
        }

        // 3. Plan + Execute with matching confirm_pool succeeds cleanly and wipes p0.
        let plan2 = match handler.handle(
            admin_peer,
            RpcRequest::Plan {
                action: PlanAction::DiskWipe {
                    devices: vec![p0.display().to_string()],
                },
            },
        ) {
            HandlerAction::Reply(RpcResponse::Plan(p)) => p,
            HandlerAction::Reply(other) => panic!("expected Plan reply, got {other:?}"),
            _ => panic!("expected Reply action"),
        };
        assert!(matches!(
            handler.handle(
                admin_peer,
                RpcRequest::Execute {
                    plan_token: plan2.plan_token,
                    confirm: ConfirmFlags {
                        confirm_pool: Some(created.array_guid.to_hex()),
                        ..Default::default()
                    },
                },
            ),
            HandlerAction::Reply(RpcResponse::Ok)
        ));
    }
}
