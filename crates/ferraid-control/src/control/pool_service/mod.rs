//! Per-pool worker lifecycle (`PoolService`), `udev-link` helper, unified pool
//! target resolution, and structured CLI exit-code classification.
//!
//! Runtime isolation & crash-survival contracts:
//! - **Storage vs. observability split:** `ferraid-coord` (single-threaded
//!   `io_uring` storage engine) publishes immutable [`ferraid_datapath::coordinator::peek::CoreSnapshot`]s,
//!   lock-free `AtomicDiskTelemetry` / `AtomicIoClassHist` handles, and a
//!   bounded event ring (`CAP = 256`) into [`ferraid_datapath::coordinator::peek::PeekHandle`]. `PoolIpcHandler`
//!   answers read-only observability RPCs (`Status`, stateless long-poll
//!   `Events`) directly from [`ferraid_datapath::coordinator::peek::PeekHandle`] + on-demand `/proc/self/mountinfo`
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

mod discovery;
mod lifecycle;
mod signal;
#[cfg(test)]
mod tests;
mod watchdog;

pub use crate::control::errors::{
    ClassifiedError, CliExitError, ExitClass, StructuredError, classify_error, classify_error_exit,
};
pub use discovery::{
    KnownPool, LocalPoolAccessDenied, PoolLiveness, detect_local_pool_access_denied,
    discover_all_pools, discover_local_pools, match_pool_in_list,
    match_pool_in_list_or_access_denied, probe_pool_liveness, resolve_live_pool,
    resolve_live_pool_from,
};
pub use lifecycle::{
    StopOutcomeUnknown, build_status_info, cmd_udev_link, cmd_up_with_outcome, down_pool,
    human_bytes, is_root,
};
#[cfg(any(test, feature = "test-utils"))]
pub use lifecycle::{cleanup_orphan_runtime_with_backend, udev_link_lookup};
#[cfg(test)]
pub(super) use signal::{reset_signal_counter, signalled};

use std::path::PathBuf;

use ferraid_core::array::ExternalIntentErrorPolicy;
use ferraid_core::array::status::Progress;
use ferraid_core::meta::{Guid, PoolGuid};
use ferraid_datapath::disk::probe::ScanConfig;
use ferraid_proto::rpc::{ConflictReason, VdevMount};

/// Shared structured conflict refusal for foreign (unimported) pools (exit 3).
pub(super) fn foreign_pool_error(pool_name: &str, pool_guid: Guid) -> anyhow::Error {
    CliExitError::conflict(
        format!(
            "pool '{}' ({}) is a foreign pool (not imported on this host); \
             run `ferraid pool import {}` first",
            pool_name,
            pool_guid.short_hex(),
            pool_name
        ),
        Some(ConflictReason::ForeignPoolNotImported { pool_guid }),
    )
    .into()
}

/// Configuration for [`PoolService::run`] / [`PoolService::serve_with_progress`].
#[derive(Debug, Clone)]
pub struct PoolServiceConfig {
    pub pool: String,
    /// When set (`ferraid serve <pool_guid>`), [`ferraid_datapath::disk::pool_lock::PoolLockGuard`] is acquired
    /// strictly as Step 1 BEFORE any host-config scan or disk I/O (`P2-K6`).
    pub required_guid: Option<PoolGuid>,
    pub run_dir: Option<PathBuf>,
    pub host_config_dir: Option<PathBuf>,
    pub by_ferraid_dir: Option<PathBuf>,
    /// Unified disk discovery configuration (`/sys/block` UNION `extra_dirs`).
    pub scan: ScanConfig,
    /// Explicit CLI `--scan-dir` flags supplied to `ferraid up` (non-empty
    /// triggers a loud refusal under systemd without `--foreground`, directing
    /// the operator to set `FERRAID_SCAN_DIRS` in `/etc/default/ferraid`).
    pub cli_scan_dirs: Vec<PathBuf>,
    pub intent_log_dir: Option<PathBuf>,
    pub allow_missing_disks: bool,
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
            host_config_dir: None,
            by_ferraid_dir: None,
            scan: ScanConfig::empty(),
            cli_scan_dirs: Vec::new(),
            intent_log_dir: None,
            allow_missing_disks: false,
            read_only: false,
            external_intent_policy: ExternalIntentErrorPolicy::DegradeIntent,
        }
    }
}

/// Recovery progress event emitted by [`PoolService::run_with_progress`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryProgressTick {
    /// Periodic recovery progress update (`unit_bytes` carries the byte size
    /// of one unit in `progress` — `1` when reporting byte-level recovery
    /// progress, or region size fallback).
    Progress { unit_bytes: u64, progress: Progress },
    /// Recovery finished or stopped cleanly; flush any terminal progress line.
    Finished,
}

/// Shared runtime runner powering both `ferraid serve <pool_guid>` and
/// `ferraid up <pool> --foreground`.
pub struct PoolService;

/// Structured outcome returned by [`cmd_up_with_outcome`] when starting a
/// pool via systemd (`ferraid@<guid>.service`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpOutcome {
    pub pool: String,
    pub array_guid: Guid,
    pub unit: String,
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
    /// Refused because data vdevs are currently mounted (`--force` not set).
    MountedVdevs(MountedVdevsRefusal),
}
