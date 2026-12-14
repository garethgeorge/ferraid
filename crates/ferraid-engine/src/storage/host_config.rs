//! POSIX [`HostConfigStore`] implementation (`PosixHostConfigStore`), host-local
//! secondary mirror fan-out (`mirrors.conf`), and unprivileged pool config scanning.
//!
//! Layout and durability contract:
//! - Default per-pool directory: `/var/lib/ferraid/pools/<pool_guid_hex>/` (`0750 root:ferraid-mon`)
//! - Atomic crash-safe files (`0640 root:ferraid-mon`):
//!   - `config.json` (`CommitPhase::Committed`)
//!   - `config.tentative.json` (`CommitPhase::Tentative`, present only during 2PC Phase 1)
//!   - `mirrors.conf` (host-local secondary mirror targets, never stored in portable `ArrayMeta`)
//! - Synchronous mode (offline CLI and tests): performs POSIX writes directly and
//!   fans out to configured secondary mirrors inline during `commit()`.
//! - Offloaded mode ([`PosixHostConfigStore::with_offload`]): runs primary local
//!   config reads/writes and parallel secondary mirror fan-out on a bounded
//!   [`OffloadPool`] with short TTLs while reserving at least 1 worker headroom
//!   for primary commits when a secondary mirror target is wedged.

use std::collections::HashSet;
use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::io::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::DevError;
use ferraid_core::config_store::{
    CommitPhase, ConfigEnvelope, HostConfigStore, canonical_meta_hash,
};
use ferraid_core::meta::{Guid, MetadataMode};

use crate::offload::{OffloadError, OffloadPool};

/// Production base directory for host-side pool config replicas.
pub const DEFAULT_POOLS_DIR: &str = "/var/lib/ferraid/pools";

/// Unprivileged monitoring group granted read access (`0640` / `0750`).
pub const FERRAID_MON_GROUP: &str = "ferraid-mon";

/// Committed `ConfigEnvelope` filename inside a pool directory.
pub const CONFIG_FILENAME: &str = "config.json";

/// Phase-1 tentative `ConfigEnvelope` filename inside a pool directory.
pub const TENTATIVE_FILENAME: &str = "config.tentative.json";

/// Host-local secondary mirror target list inside a pool directory.
pub const MIRRORS_CONF_FILENAME: &str = "mirrors.conf";

/// Durable clean-shutdown state file for `--no-intent-bitmap` (`clean_flag_only`) mode.
pub const CLEAN_STATE_FILENAME: &str = "clean_state.json";

/// Optional pointer file inside `<pool_dir>` naming an operator-configured
/// `--intent-log-dir` for external intent logs / `clean_state.json` (supported
/// uniformly in both [`MetadataMode::Gpt`] and [`MetadataMode::External`]).
pub const META_DIR_LINK_FILENAME: &str = "meta_dir.link";

/// Environment variable overriding the `/var/lib/ferraid` base directory
/// (`$FERRAID_VAR_DIR/pools`).
pub const FERRAID_VAR_DIR_ENV: &str = "FERRAID_VAR_DIR";

/// Default bounded TTL for offloaded primary local host config operations.
pub const DEFAULT_PRIMARY_TTL: Duration = Duration::from_secs(5);

/// Default bounded TTL for each offloaded secondary mirror target write.
pub const DEFAULT_MIRROR_TTL: Duration = Duration::from_secs(5);

const DIR_MODE: u32 = 0o750;
const FILE_MODE: u32 = 0o640;

/// Maximum scratch buffer size for `getgrnam_r` `ERANGE` retries (1 MiB).
const MAX_GETGRNAM_BUF: usize = 1 << 20;

/// Durable clean-shutdown flag persisted in `clean_state.json` for pools
/// running with `--no-intent-bitmap` (`clean_flag_only`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CleanState {
    pub seqno: u64,
    pub clean: bool,
}

/// Outcome of the most recent secondary-mirror fan-out performed by
/// [`PosixHostConfigStore::commit`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MirrorReport {
    /// Total secondary mirror targets configured.
    pub configured: usize,
    /// Number of secondary mirror targets updated successfully.
    pub reachable: usize,
    /// Targets that failed to update, with human-readable error strings.
    /// Secondary mirror failures are non-fatal to the primary commit.
    pub failed: Vec<(PathBuf, String)>,
}

/// POSIX filesystem-backed [`HostConfigStore`] for one pool.
///
/// Stores pretty-printed, self-verifying [`ConfigEnvelope`] JSON files under
/// `<base_dir>/<pool_guid_hex>/` using atomic `tmp -> fchmod -> sync_data ->
/// rename -> fsync(dir)` updates and optional best-effort fan-out to
/// secondary mirror paths.
///
/// By default, operations execute synchronously (suitable for offline CLI
/// commands and direct tests). Calling [`Self::with_offload`] moves primary
/// reads/writes and parallel timeout-bounded secondary mirror fan-out onto a
/// bounded [`OffloadPool`].
#[derive(Debug, Clone)]
pub struct PosixHostConfigStore {
    enabled: bool,
    pool_dir: PathBuf,
    secondary_mirrors: Vec<PathBuf>,
    last_mirror_report: Arc<Mutex<MirrorReport>>,
    primary_ttl: Duration,
    mirror_ttl: Duration,
    offload: Option<OffloadPool>,
    active_mirror_targets: Arc<Mutex<HashSet<PathBuf>>>,
    stalled_mirror_workers: Arc<AtomicUsize>,
    #[cfg(test)]
    test_mirror_hook: Option<TestMirrorHook>,
}

const MIRROR_JOB_RUNNING: u8 = 0;
const MIRROR_JOB_DONE: u8 = 1;
const MIRROR_JOB_STALLED: u8 = 2;

struct MirrorJobLease {
    target: PathBuf,
    active_targets: Arc<Mutex<HashSet<PathBuf>>>,
    stalled_workers: Arc<AtomicUsize>,
    state: Arc<AtomicU8>,
    permit_tx: smol::channel::Sender<()>,
}

impl Drop for MirrorJobLease {
    fn drop(&mut self) {
        lock_unpoisoned(&self.active_targets).remove(&self.target);
        if self.state.swap(MIRROR_JOB_DONE, Ordering::AcqRel) == MIRROR_JOB_STALLED {
            self.stalled_workers.fetch_sub(1, Ordering::AcqRel);
        }
        let _ = self.permit_tx.try_send(());
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
#[derive(Clone, Debug)]
struct TestMirrorHook {
    started: Arc<(Mutex<usize>, std::sync::Condvar)>,
    release: Arc<(Mutex<bool>, std::sync::Condvar)>,
    block_target: Option<PathBuf>,
}

#[cfg(test)]
impl TestMirrorHook {
    fn new(block_target: Option<PathBuf>) -> Self {
        Self {
            started: Arc::new((Mutex::new(0), std::sync::Condvar::new())),
            release: Arc::new((Mutex::new(false), std::sync::Condvar::new())),
            block_target,
        }
    }

    fn before_write(&self, target: &Path) {
        if self.block_target.as_ref().is_none_or(|only| only == target) {
            {
                let mut count = lock_unpoisoned(&self.started.0);
                *count += 1;
                self.started.1.notify_all();
            }
            let mut open = lock_unpoisoned(&self.release.0);
            while !*open {
                open = self.release.1.wait(open).unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    fn started_count(&self) -> usize {
        *lock_unpoisoned(&self.started.0)
    }

    fn release_all(&self) {
        *lock_unpoisoned(&self.release.0) = true;
        self.release.1.notify_all();
    }

    /// Returns a RAII guard that calls [`Self::release_all`] on drop so panic
    /// unwinding never blocks `OffloadPool::drop`. Declare this guard *after*
    /// `store` and `pool` so it drops before them.
    fn release_guard(&self) -> ReleaseHookGuard {
        ReleaseHookGuard(self.clone())
    }
}

#[cfg(test)]
struct ReleaseHookGuard(TestMirrorHook);

#[cfg(test)]
impl Drop for ReleaseHookGuard {
    fn drop(&mut self) {
        self.0.release_all();
    }
}

impl PosixHostConfigStore {
    /// Construct a disabled no-op host store (`is_enabled() == false`) so
    /// foreign read-only probes share the exact monomorphized
    /// `ConfigMirror<WindowedDev<D>, PosixHostConfigStore>` type with
    /// zero `dyn Trait`.
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            pool_dir: PathBuf::new(),
            secondary_mirrors: Vec::new(),
            last_mirror_report: Arc::new(Mutex::new(MirrorReport::default())),
            primary_ttl: DEFAULT_PRIMARY_TTL,
            mirror_ttl: DEFAULT_MIRROR_TTL,
            offload: None,
            active_mirror_targets: Arc::new(Mutex::new(HashSet::new())),
            stalled_mirror_workers: Arc::new(AtomicUsize::new(0)),
            #[cfg(test)]
            test_mirror_hook: None,
        }
    }

    /// True if this store is active (`false` for [`Self::disabled`]).
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Construct a store at the default production path
    /// `/var/lib/ferraid/pools/<pool_guid_hex>/`.
    pub fn new(pool_guid: Guid) -> Self {
        Self::in_base_dir(DEFAULT_POOLS_DIR, pool_guid)
    }

    /// Construct a store under a custom base directory (`<base_dir>/<pool_guid_hex>/`).
    pub fn in_base_dir(base_dir: impl AsRef<Path>, pool_guid: Guid) -> Self {
        let pool_dir = base_dir.as_ref().join(pool_guid.to_hex());
        Self::from_pool_dir(pool_dir)
    }

    /// Construct a store directly from a pool directory path.
    pub fn from_pool_dir(pool_dir: impl Into<PathBuf>) -> Self {
        Self {
            enabled: true,
            pool_dir: pool_dir.into(),
            secondary_mirrors: Vec::new(),
            last_mirror_report: Arc::new(Mutex::new(MirrorReport::default())),
            primary_ttl: DEFAULT_PRIMARY_TTL,
            mirror_ttl: DEFAULT_MIRROR_TTL,
            offload: None,
            active_mirror_targets: Arc::new(Mutex::new(HashSet::new())),
            stalled_mirror_workers: Arc::new(AtomicUsize::new(0)),
            #[cfg(test)]
            test_mirror_hook: None,
        }
    }

    /// Attach a bounded [`OffloadPool`] so primary host config operations and
    /// parallel secondary mirror fan-out execute off the coordinator event loop
    /// with bounded TTLs.
    pub fn with_offload(mut self, pool: OffloadPool) -> Self {
        self.offload = Some(pool);
        self
    }

    /// True if an [`OffloadPool`] is attached for non-blocking offloaded
    /// primary and parallel secondary mirror execution.
    pub fn has_offload(&self) -> bool {
        self.offload.is_some()
    }

    /// Override the bounded TTL used for offloaded primary local config
    /// operations (default: [`DEFAULT_PRIMARY_TTL`]).
    pub fn with_primary_ttl(mut self, ttl: Duration) -> Self {
        self.primary_ttl = ttl;
        self
    }

    /// Override the bounded TTL used for each offloaded secondary mirror target
    /// write (default: [`DEFAULT_MIRROR_TTL`]).
    pub fn with_mirror_ttl(mut self, ttl: Duration) -> Self {
        self.mirror_ttl = ttl;
        self
    }

    #[cfg(test)]
    fn with_test_mirror_hook(mut self, hook: TestMirrorHook) -> Self {
        self.test_mirror_hook = Some(hook);
        self
    }

    #[cfg(test)]
    fn active_mirror_count(&self) -> usize {
        lock_unpoisoned(&self.active_mirror_targets).len()
    }

    #[cfg(test)]
    fn stalled_mirror_worker_count(&self) -> usize {
        self.stalled_mirror_workers.load(Ordering::Acquire)
    }

    /// Configure explicit secondary mirror targets for atomic best-effort fan-out
    /// on every `commit()`.
    pub fn with_secondary_mirrors(mut self, mirrors: Vec<PathBuf>) -> Self {
        self.secondary_mirrors = mirrors;
        self
    }

    /// Load secondary mirror targets from `<pool_dir>/mirrors.conf` if present.
    pub fn with_mirrors_from_conf(mut self) -> Result<Self> {
        self.secondary_mirrors = read_mirrors_conf(&self.pool_dir)?;
        Ok(self)
    }

    /// Directory holding this pool's `config.json` and `config.tentative.json`.
    pub fn pool_dir(&self) -> &Path {
        &self.pool_dir
    }

    /// Full path to `config.json`.
    pub fn config_path(&self) -> PathBuf {
        self.pool_dir.join(CONFIG_FILENAME)
    }

    /// Full path to `config.tentative.json`.
    pub fn tentative_path(&self) -> PathBuf {
        self.pool_dir.join(TENTATIVE_FILENAME)
    }

    /// Configured secondary mirror targets.
    pub fn secondary_mirrors(&self) -> &[PathBuf] {
        &self.secondary_mirrors
    }

    /// Replace the configured secondary mirror targets in memory.
    pub fn set_secondary_mirrors(&mut self, mirrors: Vec<PathBuf>) {
        self.secondary_mirrors = mirrors;
    }

    /// Shared handle to the latest secondary-mirror [`MirrorReport`].
    pub fn mirror_report_handle(&self) -> Arc<Mutex<MirrorReport>> {
        Arc::clone(&self.last_mirror_report)
    }

    /// Report from the most recent completed secondary-mirror fan-out.
    pub fn last_mirror_report(&self) -> MirrorReport {
        lock_unpoisoned(&self.last_mirror_report).clone()
    }

    /// Check secondary-mirror redundancy for [`MetadataMode::External`] pools:
    /// emits an actionable `SingleConfigCopy` warning if 0 secondary mirror
    /// targets are configured or reachable.
    ///
    /// When an [`OffloadPool`] is attached, this method never performs
    /// synchronous filesystem probes on secondary mirror paths; it reports
    /// from the shared [`MirrorReport`] updated inline by `commit()`.
    pub fn check_external_redundancy(&self) -> Option<String> {
        if !self.enabled {
            return None;
        }
        if self.secondary_mirrors.is_empty() {
            return Some(
                "SingleConfigCopy: External pool config has no secondary mirror targets \
                 configured (only 1 copy exists on the host); configure a backup mirror via \
                 --config-backup <path> or mirrors.conf"
                    .to_string(),
            );
        }
        let report = self.last_mirror_report();
        if report.configured > 0 {
            if report.reachable == 0 {
                return Some(format!(
                    "SingleConfigCopy: 0 of {} configured secondary config mirror target(s) \
                     were reachable on the last commit; check target availability or add another \
                     mirror via --config-backup <path>",
                    report.configured
                ));
            }
            return None;
        }
        if self.offload.is_some() {
            return None;
        }
        let reachable = self
            .secondary_mirrors
            .iter()
            .filter(|p| secondary_mirror_is_reachable(p))
            .count();
        if reachable == 0 {
            return Some(format!(
                "SingleConfigCopy: 0 of {} configured secondary config mirror target(s) \
                 are currently reachable; ensure a mirror target is mounted or add one via \
                 --config-backup <path>",
                self.secondary_mirrors.len()
            ));
        }
        None
    }

    /// Full path to `clean_state.json` inside this pool's directory.
    pub fn clean_state_path(&self) -> PathBuf {
        self.pool_dir.join(CLEAN_STATE_FILENAME)
    }

    /// Read `clean_state.json` from this pool's directory.
    pub fn read_clean_state(&self) -> Result<Option<CleanState>> {
        if !self.enabled {
            return Ok(None);
        }
        read_clean_state(&self.pool_dir)
    }

    /// Atomically mark `clean_state.json` dirty (`clean = false`) before
    /// serving writable IO in `MetadataMode::External --no-intent-bitmap` mode.
    pub fn mark_dirty_for_boot(&self, seqno: u64) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        mark_dirty_for_boot(&self.pool_dir, seqno)
    }

    /// Atomically mark `clean_state.json` clean (`clean = true`) on clean
    /// shutdown after all disks have flushed in `MetadataMode::External --no-intent-bitmap` mode.
    pub fn mark_clean_on_shutdown(&self, seqno: u64) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        mark_clean_on_shutdown(&self.pool_dir, seqno)
    }

    fn fan_out_mirrors(&self, env: &ConfigEnvelope, pretty_bytes: &[u8]) {
        let mut report = MirrorReport {
            configured: self.secondary_mirrors.len(),
            reachable: 0,
            failed: Vec::new(),
        };
        let pool_hex = env.meta.array_guid.to_hex();

        for target in &self.secondary_mirrors {
            match write_secondary_mirror(target, &pool_hex, pretty_bytes) {
                Ok(()) => {
                    report.reachable += 1;
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    log::warn!(
                        "secondary config mirror {} failed (non-fatal): {msg}",
                        target.display()
                    );
                    report.failed.push((target.clone(), msg));
                }
            }
        }

        if let Ok(mut guard) = self.last_mirror_report.lock() {
            *guard = report;
        }
    }
}

impl HostConfigStore for PosixHostConfigStore {
    fn is_enabled(&self) -> bool {
        self.enabled
    }

    async fn read_committed(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        if !self.enabled {
            return Ok(None);
        }
        let path = self.config_path();
        if let Some(ref pool) = self.offload {
            return pool
                .run_with_timeout(self.primary_ttl, move || {
                    read_envelope_file(&path, CommitPhase::Committed)
                })
                .await
                .map_err(map_offload_err)?;
        }
        read_envelope_file(&path, CommitPhase::Committed)
    }

    async fn read_tentative(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        if !self.enabled {
            return Ok(None);
        }
        let path = self.tentative_path();
        if let Some(ref pool) = self.offload {
            return pool
                .run_with_timeout(self.primary_ttl, move || {
                    read_envelope_file(&path, CommitPhase::Tentative)
                })
                .await
                .map_err(map_offload_err)?;
        }
        read_envelope_file(&path, CommitPhase::Tentative)
    }

    async fn write_tentative(&self, env: &ConfigEnvelope) -> Result<(), DevError> {
        if !self.enabled {
            return Ok(());
        }
        let bytes = serialize_envelope_pretty(env)?;
        if let Some(ref pool) = self.offload {
            let pool_dir = self.pool_dir.clone();
            return pool
                .run_with_timeout(self.primary_ttl, move || {
                    write_tentative_sync(&pool_dir, &bytes)
                })
                .await
                .map_err(map_offload_err)?;
        }
        write_tentative_sync(&self.pool_dir, &bytes)
    }

    async fn commit(&self, env: &ConfigEnvelope) -> Result<(), DevError> {
        if !self.enabled {
            return Ok(());
        }
        let bytes = serialize_envelope_pretty(env)?;
        if let Some(ref pool) = self.offload {
            let pool_dir = self.pool_dir.clone();
            let tent = self.tentative_path();
            let primary_bytes = bytes.clone();
            let primary_fut = pool.run_with_timeout(self.primary_ttl, move || {
                write_primary_commit_sync(&pool_dir, &tent, &primary_bytes)
            });

            let mirrors_fut = async {
                let targets = &self.secondary_mirrors;
                if targets.is_empty() {
                    return MirrorReport::default();
                }

                // Always reserve at least 1 worker headroom for primary host
                // config and coordinator operations when stalled targets are
                // wedged in kernel syscalls.
                let max_mirror_workers = pool.worker_count().saturating_sub(1);
                let stalled = self.stalled_mirror_workers.load(Ordering::Acquire);
                let headroom = max_mirror_workers.saturating_sub(stalled);
                let (permit_tx, permit_rx) = smol::channel::bounded::<()>(headroom.max(1));
                for _ in 0..headroom {
                    let _ = permit_tx.try_send(());
                }

                let pool_hex = env.meta.array_guid.to_hex();
                let deadline = Instant::now() + self.mirror_ttl;
                let mirror_ttl = self.mirror_ttl;

                let futs: Vec<_> = targets
                    .iter()
                    .map(|target| {
                        let target = target.clone();
                        let pool = pool.clone();
                        let pool_hex = pool_hex.clone();
                        let bytes = bytes.clone();
                        let active_targets = Arc::clone(&self.active_mirror_targets);
                        let stalled_workers = Arc::clone(&self.stalled_mirror_workers);
                        let permit_tx = permit_tx.clone();
                        let permit_rx = permit_rx.clone();
                        #[cfg(test)]
                        let hook = self.test_mirror_hook.clone();

                        async move {
                            if lock_unpoisoned(&active_targets).contains(&target) {
                                let msg =
                                    "previous secondary mirror write still in flight (timed out)"
                                        .to_string();
                                log::warn!(
                                    "secondary config mirror {} skipped (non-fatal): {msg}",
                                    target.display()
                                );
                                return Err((target, msg));
                            }
                            if headroom == 0 {
                                let msg = "secondary mirror offload capacity busy \
                                           (previous mirror stalled)"
                                    .to_string();
                                log::warn!(
                                    "secondary config mirror {} skipped (non-fatal): {msg}",
                                    target.display()
                                );
                                return Err((target, msg));
                            }

                            let acquired =
                                smol::future::or(async { permit_rx.recv().await.is_ok() }, async {
                                    smol::Timer::at(deadline).await;
                                    false
                                })
                                .await;
                            if !acquired {
                                let msg = format!(
                                    "secondary mirror offload timed out after {mirror_ttl:?} \
                                     waiting for worker capacity (previous mirror stalled)"
                                );
                                log::warn!(
                                    "secondary config mirror {} skipped (non-fatal): {msg}",
                                    target.display()
                                );
                                return Err((target, msg));
                            }

                            {
                                let mut active = lock_unpoisoned(&active_targets);
                                if !active.insert(target.clone()) {
                                    drop(active);
                                    let _ = permit_tx.try_send(());
                                    let msg = "previous secondary mirror write still in flight \
                                               (timed out)"
                                        .to_string();
                                    log::warn!(
                                        "secondary config mirror {} skipped (non-fatal): {msg}",
                                        target.display()
                                    );
                                    return Err((target, msg));
                                }
                            }

                            let remaining = deadline.saturating_duration_since(Instant::now());
                            if remaining.is_zero() {
                                lock_unpoisoned(&active_targets).remove(&target);
                                let _ = permit_tx.try_send(());
                                let msg = OffloadError::TimedOut(mirror_ttl).to_string();
                                log::warn!(
                                    "secondary config mirror {} failed (non-fatal): {msg}",
                                    target.display()
                                );
                                return Err((target, msg));
                            }

                            let state = Arc::new(AtomicU8::new(MIRROR_JOB_RUNNING));
                            let lease = MirrorJobLease {
                                target: target.clone(),
                                active_targets: Arc::clone(&active_targets),
                                stalled_workers: Arc::clone(&stalled_workers),
                                state: Arc::clone(&state),
                                permit_tx,
                            };
                            let target_for_job = target.clone();
                            let res = pool
                                .run_with_timeout(remaining, move || {
                                    let _lease = lease;
                                    #[cfg(test)]
                                    if let Some(ref h) = hook {
                                        h.before_write(&target_for_job);
                                    }
                                    write_secondary_mirror(&target_for_job, &pool_hex, &bytes)
                                })
                                .await;

                            match res {
                                Ok(Ok(())) => Ok(()),
                                Ok(Err(e)) => {
                                    let msg = format!("{e:#}");
                                    log::warn!(
                                        "secondary config mirror {} failed (non-fatal): {msg}",
                                        target.display()
                                    );
                                    Err((target, msg))
                                }
                                Err(err) => {
                                    if matches!(err, OffloadError::TimedOut(_)) {
                                        stalled_workers.fetch_add(1, Ordering::AcqRel);
                                        if state
                                            .compare_exchange(
                                                MIRROR_JOB_RUNNING,
                                                MIRROR_JOB_STALLED,
                                                Ordering::AcqRel,
                                                Ordering::Acquire,
                                            )
                                            .is_err()
                                        {
                                            stalled_workers.fetch_sub(1, Ordering::AcqRel);
                                        }
                                    }
                                    let msg = err.to_string();
                                    log::warn!(
                                        "secondary config mirror {} failed (non-fatal): {msg}",
                                        target.display()
                                    );
                                    Err((target, msg))
                                }
                            }
                        }
                    })
                    .collect();

                let outcomes = ferraid_core::config_store::join_all_vec(futs).await;
                let mut report = MirrorReport {
                    configured: targets.len(),
                    reachable: 0,
                    failed: Vec::new(),
                };
                for outcome in outcomes {
                    match outcome {
                        Ok(()) => report.reachable += 1,
                        Err(failure) => report.failed.push(failure),
                    }
                }
                report
            };

            let (primary_res, mirror_report) = smol::future::zip(primary_fut, mirrors_fut).await;
            *lock_unpoisoned(&self.last_mirror_report) = mirror_report;
            return primary_res.map_err(map_offload_err)?;
        }

        write_primary_commit_sync(&self.pool_dir, &self.tentative_path(), &bytes)?;
        // Best-effort atomic fan-out to configured secondary mirrors.
        self.fan_out_mirrors(env, &bytes);
        Ok(())
    }

    async fn discard_tentative(&self) -> Result<(), DevError> {
        if !self.enabled {
            return Ok(());
        }
        if let Some(ref pool) = self.offload {
            let pool_dir = self.pool_dir.clone();
            let tent = self.tentative_path();
            return pool
                .run_with_timeout(self.primary_ttl, move || {
                    discard_tentative_sync(&pool_dir, &tent)
                })
                .await
                .map_err(map_offload_err)?;
        }
        discard_tentative_sync(&self.pool_dir, &self.tentative_path())
    }
}

fn write_tentative_sync(pool_dir: &Path, bytes: &[u8]) -> Result<(), DevError> {
    ensure_dir_mode(pool_dir, DIR_MODE).map_err(map_io_err)?;
    atomic_write_in_dir(pool_dir, TENTATIVE_FILENAME, bytes).map_err(map_io_err)
}

fn write_primary_commit_sync(
    pool_dir: &Path,
    tentative_path: &Path,
    bytes: &[u8],
) -> Result<(), DevError> {
    ensure_dir_mode(pool_dir, DIR_MODE).map_err(map_io_err)?;
    atomic_write_in_dir(pool_dir, CONFIG_FILENAME, bytes).map_err(map_io_err)?;

    // Remove staged tentative file (ignore ENOENT) and durably sync directory.
    match fs::remove_file(tentative_path) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(map_io_err(e)),
    }
    fsync_dir(pool_dir).map_err(map_io_err)
}

fn discard_tentative_sync(pool_dir: &Path, tentative_path: &Path) -> Result<(), DevError> {
    match fs::remove_file(tentative_path) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(map_io_err(e)),
    }
    fsync_dir(pool_dir).map_err(map_io_err)
}

fn map_offload_err(err: OffloadError) -> DevError {
    match err {
        OffloadError::TimedOut(_) => DevError::Io {
            errno: libc::ETIMEDOUT,
            transient: true,
        },
        OffloadError::QueueFull => DevError::Io {
            errno: libc::EAGAIN,
            transient: true,
        },
        OffloadError::Closed | OffloadError::Panicked => DevError::Io {
            errno: libc::EIO,
            transient: false,
        },
    }
}

// ---- Host directory, pool store construction, and clean-flag helpers -----

fn host_pools_dir_inner(
    override_dir: Option<&Path>,
    var_dir_env: Option<std::ffi::OsString>,
) -> PathBuf {
    if let Some(dir) = override_dir {
        return dir.to_path_buf();
    }
    if let Some(var_dir) = var_dir_env
        && !var_dir.is_empty()
    {
        return PathBuf::from(var_dir).join("pools");
    }
    PathBuf::from(DEFAULT_POOLS_DIR)
}

/// Resolve the host pools base directory with precedence:
/// `override_dir` -> `$FERRAID_VAR_DIR/pools` -> [`DEFAULT_POOLS_DIR`].
pub fn host_pools_dir(override_dir: Option<&Path>) -> PathBuf {
    host_pools_dir_inner(override_dir, std::env::var_os(FERRAID_VAR_DIR_ENV))
}

/// Construct a [`PosixHostConfigStore`] for `pool_guid` under
/// `host_pools_dir(base_dir)`, loading secondary targets from `mirrors.conf`
/// and appending deduplicated `extra_mirrors`.
pub fn store_for_pool(
    base_dir: Option<&Path>,
    pool_guid: Guid,
    extra_mirrors: &[PathBuf],
) -> Result<PosixHostConfigStore> {
    let pools_base = host_pools_dir(base_dir);
    let mut store =
        PosixHostConfigStore::in_base_dir(pools_base, pool_guid).with_mirrors_from_conf()?;
    if !extra_mirrors.is_empty() {
        let mut mirrors = store.secondary_mirrors().to_vec();
        for m in extra_mirrors {
            if !mirrors.contains(m) {
                mirrors.push(m.clone());
            }
        }
        store.set_secondary_mirrors(mirrors);
    }
    Ok(store)
}

/// Read `<pool_dir>/meta_dir.link` if present and non-empty (supported
/// uniformly in both [`MetadataMode::Gpt`] and [`MetadataMode::External`]).
pub fn read_meta_dir_link(pool_dir: &Path) -> Result<Option<PathBuf>> {
    let link_file = pool_dir.join(META_DIR_LINK_FILENAME);
    match fs::read_to_string(&link_file) {
        Ok(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(PathBuf::from(trimmed)))
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("read {}", link_file.display())),
    }
}

/// Atomically persist `<pool_dir>/meta_dir.link` naming an operator-configured
/// `--intent-log-dir` (uniformly for both [`MetadataMode::Gpt`] and
/// [`MetadataMode::External`]).
pub fn write_meta_dir_link(pool_dir: &Path, meta_dir: &Path) -> Result<()> {
    ensure_dir_mode(pool_dir, DIR_MODE)
        .with_context(|| format!("create pool dir {}", pool_dir.display()))?;
    let s = meta_dir.to_str().ok_or_else(|| {
        anyhow::anyhow!("intent-log-dir is not valid UTF-8: {}", meta_dir.display())
    })?;
    let trimmed = s.trim();
    ensure!(
        !trimmed.is_empty() && !trimmed.contains('\n') && !trimmed.contains('\r'),
        "invalid intent-log-dir path: {s:?}"
    );
    let content = format!("{trimmed}\n");
    atomic_write_in_dir(pool_dir, META_DIR_LINK_FILENAME, content.as_bytes())
        .with_context(|| format!("write {}", pool_dir.join(META_DIR_LINK_FILENAME).display()))
}

/// Resolve the external intent-log directory for `mode`:
/// - `override_meta_dir` (`Some`) -> `Some(override)` in BOTH `Gpt` and `External`
/// - `<pool_dir>/meta_dir.link` (`Some`) -> `Some(linked)` in BOTH `Gpt` and `External`
/// - Otherwise: `None` in `MetadataMode::Gpt` (intent logs live on Parity Partition 2),
///   `Some(pool_dir)` in `MetadataMode::External`.
pub fn resolve_intent_log_dir(
    mode: MetadataMode,
    pool_dir: &Path,
    override_meta_dir: Option<&Path>,
) -> Result<Option<PathBuf>> {
    if let Some(dir) = override_meta_dir {
        return Ok(Some(dir.to_path_buf()));
    }
    if let Some(linked) = read_meta_dir_link(pool_dir)? {
        return Ok(Some(linked));
    }
    match mode {
        MetadataMode::Gpt => Ok(None),
        MetadataMode::External => Ok(Some(pool_dir.to_path_buf())),
    }
}

/// Resolve the external metadata directory for intent files and
/// `clean_state.json`: `override_meta_dir` -> `<pool_dir>/meta_dir.link` ->
/// `pool_dir`.
pub fn resolve_external_meta_dir(
    pool_dir: &Path,
    override_meta_dir: Option<&Path>,
) -> Result<PathBuf> {
    if let Some(dir) = override_meta_dir {
        return Ok(dir.to_path_buf());
    }
    Ok(read_meta_dir_link(pool_dir)?.unwrap_or_else(|| pool_dir.to_path_buf()))
}

/// Read `clean_state.json` from the external metadata dir for `MetadataMode::External --no-intent-bitmap`.
/// Missing or corrupt JSON returns `Ok(None)` (callers treat `None` as dirty).
pub fn read_clean_state(meta_dir: &Path) -> Result<Option<CleanState>> {
    let path = meta_dir.join(CLEAN_STATE_FILENAME);
    let data = match fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    match serde_json::from_slice::<CleanState>(&data) {
        Ok(st) => Ok(Some(st)),
        Err(e) => {
            log::warn!(
                "corrupt clean_state.json at {}: {e}; treating pool as dirty",
                path.display()
            );
            Ok(None)
        }
    }
}

/// Crash-safe atomic write of `<meta_dir>/clean_state.json`
/// (`tmp -> fchmod -> sync_data -> rename -> fsync(dir)`).
pub fn write_clean_state(meta_dir: &Path, state: &CleanState) -> Result<()> {
    ensure_dir_mode(meta_dir, DIR_MODE)
        .with_context(|| format!("create meta dir {}", meta_dir.display()))?;
    let mut bytes = serde_json::to_vec_pretty(state).context("serialize clean_state.json")?;
    bytes.push(b'\n');
    atomic_write_in_dir(meta_dir, CLEAN_STATE_FILENAME, &bytes)
        .with_context(|| format!("write {}", meta_dir.join(CLEAN_STATE_FILENAME).display()))
}

/// Atomically persist `CleanState { seqno, clean: false }` before serving
/// writable guest IO in `MetadataMode::External --no-intent-bitmap` mode.
pub fn mark_dirty_for_boot(meta_dir: &Path, seqno: u64) -> Result<()> {
    write_clean_state(
        meta_dir,
        &CleanState {
            seqno,
            clean: false,
        },
    )
}

/// Atomically persist `CleanState { seqno, clean: true }` on clean shutdown
/// after all array devices have been flushed in `MetadataMode::External --no-intent-bitmap` mode.
pub fn mark_clean_on_shutdown(meta_dir: &Path, seqno: u64) -> Result<()> {
    write_clean_state(meta_dir, &CleanState { seqno, clean: true })
}

fn secondary_mirror_is_reachable(target: &Path) -> bool {
    if target.is_dir() {
        return true;
    }
    let is_json_file = target
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        || target.is_file();
    is_json_file
        && target
            .parent()
            .is_some_and(|p| !p.as_os_str().is_empty() && p.is_dir())
}

// ---- Pool config discovery scan & mirrors.conf helpers ------------------

/// Read and verify a single `ConfigEnvelope` file (`CommitPhase::Committed`).
/// Returns `None` (with `log::error!`) if missing, unreadable, or corrupt.
pub fn read_verified_config_file(path: &Path) -> Option<ConfigEnvelope> {
    match read_envelope_file(path, CommitPhase::Committed) {
        Ok(opt) => opt,
        Err(e) => {
            log::error!("failed to read host config {}: {e}", path.display());
            None
        }
    }
}

/// Scan `<base_dir>/*/config.json` and return every valid committed
/// `(config_json_path, ConfigEnvelope)` sorted deterministically by path.
///
/// Corrupt or unreadable pool configs are logged and skipped so one damaged
/// entry never blocks listing other pools (used by unprivileged `status` / discovery).
pub fn scan_host_configs(base_dir: &Path) -> Vec<(PathBuf, ConfigEnvelope)> {
    let Ok(entries) = fs::read_dir(base_dir) else {
        return Vec::new();
    };
    let mut subdirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| p.is_dir())
        .collect();
    subdirs.sort();

    let mut out = Vec::new();
    for dir in subdirs {
        let cfg_path = dir.join(CONFIG_FILENAME);
        if !cfg_path.is_file() {
            continue;
        }
        if let Some(env) = read_verified_config_file(&cfg_path) {
            out.push((cfg_path, env));
        }
    }
    out
}

/// True if `query` matches a pool's exact name, exact full 64-hex GUID
/// (case-insensitive), or a `>= 4`-character hex GUID prefix.
pub fn matches_pool_selector(query: &str, pool_name: &str, pool_guid: &Guid) -> bool {
    matches_pool_selector_hex(query, pool_name, &pool_guid.to_hex())
}

/// Like [`matches_pool_selector`], taking a pre-formatted 64-hex GUID string
/// (useful for `RuntimeMeta` where `pool_guid` is stored as hex).
pub fn matches_pool_selector_hex(query: &str, pool_name: &str, pool_guid_hex: &str) -> bool {
    if pool_name == query || pool_guid_hex.eq_ignore_ascii_case(query) {
        return true;
    }
    if query.len() >= 4 && query.len() <= 64 && query.bytes().all(|b| b.is_ascii_hexdigit()) {
        let q_lower = query.to_ascii_lowercase();
        return pool_guid_hex.to_ascii_lowercase().starts_with(&q_lower);
    }
    false
}

/// Resolve a single host pool config matching `query` with precedence:
/// exact pool name -> exact full GUID -> unique `>= 4`-char hex GUID prefix.
///
/// Returns `Ok(None)` when no config matches, and `Err` on ambiguity.
pub fn find_host_pool<'a>(
    configs: &'a [(PathBuf, ConfigEnvelope)],
    query: &str,
) -> Result<Option<&'a ConfigEnvelope>> {
    let by_name: Vec<&ConfigEnvelope> = configs
        .iter()
        .map(|(_, e)| e)
        .filter(|e| e.meta.array_name == query)
        .collect();
    if by_name.len() == 1 {
        return Ok(Some(by_name[0]));
    }
    if by_name.len() > 1 {
        bail!("multiple host-registered pools named '{query}'; disambiguate by GUID prefix");
    }

    let q_lower = query.to_ascii_lowercase();
    if let Some((_, env)) = configs
        .iter()
        .find(|(_, e)| e.meta.array_guid.to_hex() == q_lower)
    {
        return Ok(Some(env));
    }

    if query.len() >= 4 && query.len() <= 64 && query.bytes().all(|b| b.is_ascii_hexdigit()) {
        let hits: Vec<&ConfigEnvelope> = configs
            .iter()
            .map(|(_, e)| e)
            .filter(|e| e.meta.array_guid.to_hex().starts_with(&q_lower))
            .collect();
        match hits.len() {
            1 => return Ok(Some(hits[0])),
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

/// Read host-local secondary mirror targets from `<pool_dir>/mirrors.conf`.
///
/// Returns `Ok(Vec::new())` if `mirrors.conf` does not exist. Blank lines and
/// `#`-prefixed comment lines are ignored; duplicate paths are deduplicated
/// preserving order.
pub fn read_mirrors_conf(pool_dir: &Path) -> Result<Vec<PathBuf>> {
    let path = pool_dir.join(MIRRORS_CONF_FILENAME);
    let content = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    let mut out = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let pb = PathBuf::from(trimmed);
        if !out.contains(&pb) {
            out.push(pb);
        }
    }
    Ok(out)
}

/// Atomically persist host-local secondary mirror targets into
/// `<pool_dir>/mirrors.conf` (`0640`).
pub fn write_mirrors_conf(pool_dir: &Path, mirrors: &[PathBuf]) -> Result<()> {
    ensure_dir_mode(pool_dir, DIR_MODE)
        .with_context(|| format!("create pool dir {}", pool_dir.display()))?;
    let mut buf = String::from("# Ferraid host-local secondary config mirror targets\n");
    for m in mirrors {
        let s = m
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("mirror path is not valid UTF-8: {}", m.display()))?;
        let trimmed = s.trim();
        ensure!(
            !trimmed.is_empty() && !trimmed.contains('\n') && !trimmed.contains('\r'),
            "invalid mirror path in mirrors.conf: {s:?}"
        );
        buf.push_str(trimmed);
        buf.push('\n');
    }
    atomic_write_in_dir(pool_dir, MIRRORS_CONF_FILENAME, buf.as_bytes())
        .with_context(|| format!("write {}", pool_dir.join(MIRRORS_CONF_FILENAME).display()))
}

// ---- Low-level POSIX durability & verification helpers -------------------

fn map_io_err(e: io::Error) -> DevError {
    DevError::Io {
        errno: e.raw_os_error().unwrap_or(libc::EIO),
        transient: false,
    }
}

fn serialize_envelope_pretty(env: &ConfigEnvelope) -> Result<Vec<u8>, DevError> {
    let mut bytes = serde_json::to_vec_pretty(env).map_err(|_| DevError::Io {
        errno: libc::EINVAL,
        transient: false,
    })?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn read_envelope_file(
    path: &Path,
    expected_phase: CommitPhase,
) -> Result<Option<ConfigEnvelope>, DevError> {
    let data = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(map_io_err(e)),
    };

    let env: ConfigEnvelope = match serde_json::from_slice(&data) {
        Ok(v) => v,
        Err(e) => {
            log::error!(
                "corrupt host config JSON at {}: {e}; ignoring",
                path.display()
            );
            return Ok(None);
        }
    };

    if env.phase != expected_phase {
        log::error!(
            "host config {} has phase {:?}, expected {:?}; ignoring",
            path.display(),
            env.phase,
            expected_phase
        );
        return Ok(None);
    }

    let expected_env_hash = ConfigEnvelope::compute_envelope_hash(
        env.format_version,
        env.seqno,
        env.epoch,
        env.phase,
        env.parent_hash,
        env.blob_hash,
    );
    if env.envelope_hash != expected_env_hash {
        log::error!(
            "host config {} failed envelope_hash check (stored {}, computed {}); ignoring",
            path.display(),
            env.envelope_hash,
            expected_env_hash
        );
        return Ok(None);
    }

    if env.format_version != env.meta.format_version {
        log::error!(
            "host config {} format_version mismatch (envelope {}, meta {}); ignoring",
            path.display(),
            env.format_version,
            env.meta.format_version
        );
        return Ok(None);
    }

    match canonical_meta_hash(&env.meta) {
        Ok(computed) if computed == env.blob_hash => {}
        Ok(computed) => {
            log::error!(
                "host config {} failed canonical blob_hash check (stored {}, computed {}); ignoring",
                path.display(),
                env.blob_hash,
                computed
            );
            return Ok(None);
        }
        Err(e) => {
            log::error!(
                "host config {} failed canonical meta hashing: {e}; ignoring",
                path.display()
            );
            return Ok(None);
        }
    }

    if let Err(e) = env.meta.validate() {
        log::error!(
            "host config {} failed ArrayMeta::validate(): {e}; ignoring",
            path.display()
        );
        return Ok(None);
    }

    Ok(Some(env))
}

fn ensure_dir_mode(dir: &Path, mode: u32) -> io::Result<()> {
    let existed = dir.exists();
    fs::create_dir_all(dir)?;
    fs::set_permissions(dir, fs::Permissions::from_mode(mode))?;
    if let Ok(dir_fd) = File::open(dir) {
        try_fchown_mon_group(dir_fd.as_raw_fd());
        if !existed {
            let _ = dir_fd.sync_all();
        }
    }
    if !existed
        && let Some(parent) = dir.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = fsync_dir(parent);
    }
    Ok(())
}

fn atomic_write_in_dir(dir: &Path, final_name: &str, bytes: &[u8]) -> io::Result<()> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(".{final_name}.tmp.{}.{seq}", std::process::id()));
    let final_path = dir.join(final_name);

    let write_res: io::Result<()> = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(FILE_MODE)
            .custom_flags(libc::O_CLOEXEC)
            .open(&tmp_path)?;

        let fd = file.as_raw_fd();
        // Explicit fchmod overrides any restrictive process umask.
        // Safety: valid open fd.
        if unsafe { libc::fchmod(fd, FILE_MODE as libc::mode_t) } != 0 {
            return Err(io::Error::last_os_error());
        }
        try_fchown_mon_group(fd);

        file.write_all(bytes)?;
        file.sync_data()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    if let Err(e) = fs::rename(&tmp_path, &final_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    fsync_dir(dir)?;
    Ok(())
}

/// Write a secondary mirror copy atomically:
/// - If `target` is an existing directory (e.g. `/boot/ferraid`), writes
///   `<target>/<pool_guid_hex>/config.json` (creating `<pool_guid_hex>/` if needed).
/// - If `target` is an explicit `.json` file path (e.g. `/mnt/data0/.ferraid-<guid>.config.json`),
///   requires its parent directory to already exist (so an unmounted mountpoint
///   fails cleanly instead of creating stray local directories) and writes atomically.
/// - If `target` does not exist and is not a `.json` file path, fails with `NotFound`.
fn write_secondary_mirror(target: &Path, pool_hex: &str, bytes: &[u8]) -> Result<()> {
    if target.is_dir() {
        let pool_subdir = target.join(pool_hex);
        ensure_dir_mode(&pool_subdir, DIR_MODE)
            .with_context(|| format!("prepare mirror pool dir {}", pool_subdir.display()))?;
        atomic_write_in_dir(&pool_subdir, CONFIG_FILENAME, bytes)
            .with_context(|| format!("atomic write mirror in {}", pool_subdir.display()))?;
        return Ok(());
    }

    let is_json_file = target
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        || target.is_file();
    if !is_json_file {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("mirror directory does not exist: {}", target.display()),
        )
        .into());
    }

    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow::anyhow!("mirror path has no parent dir: {}", target.display()))?;
    ensure!(
        parent.is_dir(),
        "mirror parent directory does not exist: {}",
        parent.display()
    );
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow::anyhow!("invalid mirror filename: {}", target.display()))?;
    atomic_write_in_dir(parent, file_name, bytes)
        .with_context(|| format!("atomic write mirror {}", target.display()))?;
    Ok(())
}

fn fsync_dir(dir: &Path) -> io::Result<()> {
    let f = File::open(dir)?;
    f.sync_all()
}

fn try_fchown_mon_group(fd: RawFd) {
    // Only attempt chgrp when running as root; non-fatal in unprivileged tests.
    // Safety: geteuid has no preconditions.
    if unsafe { libc::geteuid() } != 0 {
        return;
    }
    let Some(gid) = lookup_group_gid(FERRAID_MON_GROUP) else {
        return;
    };
    // Safety: valid fd; uid = uid_t::MAX (-1) leaves owner unchanged.
    let rc = unsafe { libc::fchown(fd, libc::uid_t::MAX, gid) };
    if rc != 0 {
        log::debug!(
            "best-effort fchown group '{FERRAID_MON_GROUP}' failed: {}",
            io::Error::last_os_error()
        );
    }
}

fn lookup_group_gid(name: &str) -> Option<libc::gid_t> {
    let c_name = CString::new(name).ok()?;
    let mut buf_len = 4096usize;

    loop {
        let mut grp: libc::group = unsafe { std::mem::zeroed() };
        let mut result: *mut libc::group = std::ptr::null_mut();
        let mut buf = vec![0u8; buf_len];

        // Safety: thread-safe `getgrnam_r` with valid NUL-terminated name and scratch buffer.
        let rc = unsafe {
            libc::getgrnam_r(
                c_name.as_ptr(),
                &mut grp,
                buf.as_mut_ptr().cast::<libc::c_char>(),
                buf.len(),
                &mut result,
            )
        };

        if rc == 0 {
            return if result.is_null() {
                None
            } else {
                Some(grp.gr_gid)
            };
        }
        if rc == libc::ERANGE && buf_len < MAX_GETGRNAM_BUF {
            buf_len = (buf_len * 2).min(MAX_GETGRNAM_BUF);
            continue;
        }
        return None;
    }
}

// ---- Tests ---------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::config_store::ConfigMirror;
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, DataDiskIdentity, Hash128, MemberMeta, MemberRole,
        MemberState, MetadataMode, ParityScheme,
    };
    use ferraid_core::meta_region::{MetaGeometry, MetaParams};

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!("ferraid_hc_{}_{}_{tag}", std::process::id(), id));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn guid(seed: u8) -> Guid {
        let mut b = [0u8; 32];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = seed.wrapping_mul(31).wrapping_add(i as u8);
        }
        Guid(b)
    }

    fn make_v2_parity_meta(
        pool_guid: Guid,
        pool_name: &str,
        part2_len: u64,
    ) -> (ArrayMeta, MetaGeometry) {
        let usable = 16 << 20;
        let region_size = 1 << 20;
        let params = MetaParams {
            config_slot_bytes: 16 << 10,
        };
        let d_geom = MetaGeometry::dedicated_data_partition(part2_len, params).unwrap();
        let p_geom =
            MetaGeometry::dedicated_partition(part2_len, usable, region_size, params).unwrap();
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::Gpt,
            parity_scheme: ParityScheme::Native,
            array_guid: pool_guid,
            array_name: pool_name.to_string(),
            granule_size: 64 << 10,
            region_size,
            members: vec![
                MemberMeta {
                    guid: guid(10),
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: usable,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(d_geom),
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: usable,
                        part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
                        gpt_disk_guid: None,
                        hw_ids: vec!["ata-TEST_DATA_0".into()],
                        file_hint: None,
                    }),
                },
                MemberMeta {
                    guid: guid(20),
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: usable,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(p_geom),
                    identity: None,
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        meta.validate().unwrap();
        (meta, p_geom)
    }

    #[test]
    fn config_mirror_2pc_roundtrip_and_permissions() {
        let tmp = TmpDir::new("2pc_rt");
        let pools_base = tmp.path.join("pools");
        let p0_path = tmp.path.join("p0_meta.img");
        let part2_len = 256 << 10;
        let pool_guid = guid(1);
        let (meta, geom) = make_v2_parity_meta(pool_guid, "tank", part2_len);

        let dev = FileDev::create_sized(&p0_path, part2_len).unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid);

        // Format seqno 1 across FileDev + PosixHostConfigStore.
        let mirror = smol::block_on(ConfigMirror::format_with_host(
            vec![(dev.clone(), geom)],
            store.clone(),
            meta.clone(),
        ))
        .unwrap();
        assert_eq!(mirror.seqno(), 1);
        assert!(store.config_path().is_file());
        assert!(!store.tentative_path().exists());

        // Verify directory mode 0750 and file mode 0640.
        let dir_mode = fs::metadata(store.pool_dir()).unwrap().permissions().mode() & 0o777;
        let file_mode = fs::metadata(store.config_path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, DIR_MODE);
        assert_eq!(file_mode, FILE_MODE);

        // 2PC update -> seqno 2.
        let new_seq = smol::block_on(mirror.update(|m| {
            m.array_name = "tank-renamed".into();
        }))
        .unwrap();
        assert_eq!(new_seq, 2);
        assert!(!store.tentative_path().exists());

        // Reassemble cleanly from disk + host store.
        let (reopened, report) = smol::block_on(ConfigMirror::assemble_with_host(
            vec![(dev, geom)],
            store.clone(),
            Some(&pool_guid),
            false,
        ))
        .unwrap();
        assert_eq!(reopened.seqno(), 2);
        assert_eq!(reopened.current().array_name, "tank-renamed");
        assert!(!report.host_repropagated);
        assert!(!report.tentative_discarded);
        assert!(!report.tentative_rolled_forward);

        // Host config itself reads & verifies cleanly.
        let env = smol::block_on(store.read_committed()).unwrap().unwrap();
        assert_eq!(env.seqno, 2);
        assert_eq!(env.phase, CommitPhase::Committed);
        assert!(env.verify());
    }

    #[test]
    fn tentative_crash_and_discard_in_2pc() {
        let tmp = TmpDir::new("tentative");
        let pools_base = tmp.path.join("pools");
        let d0_path = tmp.path.join("d0_meta.img");
        let p0_path = tmp.path.join("p0_meta.img");
        let part2_len = 256 << 10;
        let pool_guid = guid(2);
        let (meta, p_geom) = make_v2_parity_meta(pool_guid, "alpha", part2_len);
        let d_geom = meta.members[0].tail_geom.unwrap();

        let d0_dev = FileDev::create_sized(&d0_path, part2_len).unwrap();
        let p0_dev = FileDev::create_sized(&p0_path, part2_len).unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid);

        let _mirror = smol::block_on(ConfigMirror::format_with_host(
            vec![(d0_dev.clone(), d_geom), (p0_dev.clone(), p_geom)],
            store.clone(),
            meta.clone(),
        ))
        .unwrap();

        // Simulate a Phase-1 crash where host wrote config.tentative.json at seqno 2,
        // while Committed(1) remains intact on all member Partition 2s and host.
        let committed1 = smol::block_on(store.read_committed()).unwrap().unwrap();
        let mut meta2 = meta;
        meta2.array_name = "alpha-aborted".into();
        let tent_env =
            ConfigEnvelope::new(2, 10, CommitPhase::Tentative, committed1.blob_hash, meta2)
                .unwrap();
        smol::block_on(store.write_tentative(&tent_env)).unwrap();
        assert!(store.tentative_path().is_file());
        let tent_mode = fs::metadata(store.tentative_path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(tent_mode, FILE_MODE);
        assert_eq!(
            smol::block_on(store.read_tentative()).unwrap().as_ref(),
            Some(&tent_env)
        );

        // Assembly with all members of meta_1 present must discard Tentative(2)
        // and clean up config.tentative.json on roll_forward.
        let (reopened, report) = smol::block_on(ConfigMirror::assemble_with_host(
            vec![(d0_dev, d_geom), (p0_dev, p_geom)],
            store.clone(),
            Some(&pool_guid),
            false,
        ))
        .unwrap();
        assert_eq!(reopened.seqno(), 1);
        assert_eq!(reopened.current().array_name, "alpha");
        assert!(report.tentative_discarded);
        assert!(!store.tentative_path().exists());

        // Calling discard_tentative when already absent is a clean no-op.
        smol::block_on(store.discard_tentative()).unwrap();
    }

    #[test]
    fn corrupt_config_json_rejected_and_repaired_from_parity() {
        let tmp = TmpDir::new("corrupt");
        let pools_base = tmp.path.join("pools");
        let p0_path = tmp.path.join("p0_meta.img");
        let part2_len = 256 << 10;
        let pool_guid = guid(3);
        let (meta, geom) = make_v2_parity_meta(pool_guid, "beta", part2_len);

        let dev = FileDev::create_sized(&p0_path, part2_len).unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid);
        let _mirror = smol::block_on(ConfigMirror::format_with_host(
            vec![(dev.clone(), geom)],
            store.clone(),
            meta,
        ))
        .unwrap();

        // Case 1: unparseable JSON -> Ok(None).
        fs::write(store.config_path(), b"{ not valid json").unwrap();
        assert!(smol::block_on(store.read_committed()).unwrap().is_none());

        // Case 2: valid JSON, tampered array_name (breaks blob_hash) -> Ok(None).
        let env = ConfigEnvelope::new(
            1,
            1,
            CommitPhase::Committed,
            Hash128::ZERO,
            make_v2_parity_meta(pool_guid, "beta", part2_len).0,
        )
        .unwrap();
        let mut tampered = env.clone();
        tampered.meta.array_name = "evil-tamper".into();
        fs::write(
            store.config_path(),
            serde_json::to_vec_pretty(&tampered).unwrap(),
        )
        .unwrap();
        assert!(smol::block_on(store.read_committed()).unwrap().is_none());

        // Case 3: tampered envelope_hash -> Ok(None).
        let mut bad_env_hash = env.clone();
        bad_env_hash.envelope_hash.0[0] ^= 0xFF;
        fs::write(
            store.config_path(),
            serde_json::to_vec_pretty(&bad_env_hash).unwrap(),
        )
        .unwrap();
        assert!(smol::block_on(store.read_committed()).unwrap().is_none());

        // Case 4: wrong phase (Tentative written into config.json) -> Ok(None).
        let wrong_phase = ConfigEnvelope::new(
            1,
            1,
            CommitPhase::Tentative,
            Hash128::ZERO,
            make_v2_parity_meta(pool_guid, "beta", part2_len).0,
        )
        .unwrap();
        fs::write(
            store.config_path(),
            serde_json::to_vec_pretty(&wrong_phase).unwrap(),
        )
        .unwrap();
        assert!(smol::block_on(store.read_committed()).unwrap().is_none());

        // Parity disk takes over during assemble_with_host and repairs config.json!
        let (reopened, report) = smol::block_on(ConfigMirror::assemble_with_host(
            vec![(dev, geom)],
            store.clone(),
            Some(&pool_guid),
            false,
        ))
        .unwrap();
        assert_eq!(reopened.seqno(), 1);
        assert_eq!(reopened.current().array_name, "beta");
        assert!(report.host_repropagated);
        let repaired = smol::block_on(store.read_committed()).unwrap().unwrap();
        assert_eq!(repaired.meta.array_name, "beta");
    }

    #[test]
    fn secondary_mirror_fanout_and_unreachable_non_fatal() {
        let tmp = TmpDir::new("mirrors");
        let pools_base = tmp.path.join("pools");
        let mirror_dir = tmp.path.join("boot_ferraid");
        let mirror_file_dir = tmp.path.join("mounted_data0");
        fs::create_dir_all(&mirror_dir).unwrap();
        fs::create_dir_all(&mirror_file_dir).unwrap();

        let pool_guid = guid(4);
        let explicit_file =
            mirror_file_dir.join(format!(".ferraid-{}.config.json", pool_guid.to_hex()));
        let missing_dir = tmp.path.join("unplugged_usb_stick");
        let missing_file = tmp.path.join("unplugged_usb_2/config.json");

        let (meta, _) = make_v2_parity_meta(pool_guid, "gamma", 256 << 10);
        let env = ConfigEnvelope::new(1, 1, CommitPhase::Committed, Hash128::ZERO, meta).unwrap();

        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid)
            .with_secondary_mirrors(vec![
                mirror_dir.clone(),
                explicit_file.clone(),
                missing_dir.clone(),
                missing_file.clone(),
            ]);

        // Primary commit MUST succeed even though 2 of 4 mirrors are unreachable.
        smol::block_on(store.commit(&env)).unwrap();

        let report = store.last_mirror_report();
        assert_eq!(report.configured, 4);
        assert_eq!(report.reachable, 2);
        assert_eq!(report.failed.len(), 2);
        assert_eq!(report.failed[0].0, missing_dir);
        assert_eq!(report.failed[1].0, missing_file);

        // Both reachable mirrors hold exact verified copies.
        let dir_copy =
            read_verified_config_file(&mirror_dir.join(pool_guid.to_hex()).join(CONFIG_FILENAME))
                .expect("dir mirror valid");
        let file_copy = read_verified_config_file(&explicit_file).expect("file mirror valid");
        assert_eq!(dir_copy, env);
        assert_eq!(file_copy, env);

        // scan_host_configs also discovers the directory mirror cleanly.
        let scanned_mirror = scan_host_configs(&mirror_dir);
        assert_eq!(scanned_mirror.len(), 1);
        assert_eq!(scanned_mirror[0].1, env);
    }

    #[test]
    fn scan_host_configs_and_mirrors_conf_roundtrip() {
        let tmp = TmpDir::new("scan");
        let pools_base = tmp.path.join("pools");

        let g1 = guid(11);
        let g2 = guid(12);
        let g_bad = guid(13);

        let (m1, _) = make_v2_parity_meta(g1, "pool-one", 256 << 10);
        let (m2, _) = make_v2_parity_meta(g2, "pool-two", 256 << 10);
        let e1 = ConfigEnvelope::new(1, 1, CommitPhase::Committed, Hash128::ZERO, m1).unwrap();
        let e2 = ConfigEnvelope::new(3, 5, CommitPhase::Committed, Hash128::ZERO, m2).unwrap();

        let s1 = PosixHostConfigStore::in_base_dir(&pools_base, g1);
        let s2 = PosixHostConfigStore::in_base_dir(&pools_base, g2);
        smol::block_on(s1.commit(&e1)).unwrap();
        smol::block_on(s2.commit(&e2)).unwrap();

        // Corrupt third pool directory must be skipped, not abort scan.
        let bad_dir = pools_base.join(g_bad.to_hex());
        fs::create_dir_all(&bad_dir).unwrap();
        fs::write(bad_dir.join(CONFIG_FILENAME), b"corrupt!").unwrap();

        let found = scan_host_configs(&pools_base);
        assert_eq!(found.len(), 2);
        let names: Vec<&str> = found
            .iter()
            .map(|(_, e)| e.meta.array_name.as_str())
            .collect();
        assert!(names.contains(&"pool-one"));
        assert!(names.contains(&"pool-two"));

        // Nonexistent base dir returns empty Vec.
        assert!(scan_host_configs(&tmp.path.join("does_not_exist")).is_empty());

        // mirrors.conf round-trip (comments, blanks, dedup).
        let targets = vec![
            PathBuf::from("/boot/ferraid"),
            PathBuf::from("/mnt/usb/config.json"),
        ];
        write_mirrors_conf(s1.pool_dir(), &targets).unwrap();
        assert_eq!(read_mirrors_conf(s1.pool_dir()).unwrap(), targets);

        // Reload via with_mirrors_from_conf.
        let loaded = PosixHostConfigStore::in_base_dir(&pools_base, g1)
            .with_mirrors_from_conf()
            .unwrap();
        assert_eq!(loaded.secondary_mirrors(), targets.as_slice());

        // Missing mirrors.conf reads as empty.
        assert!(read_mirrors_conf(s2.pool_dir()).unwrap().is_empty());
    }

    #[test]
    fn disabled_host_store_is_noop() {
        let store = PosixHostConfigStore::disabled();
        assert!(!store.is_enabled());
        assert!(!HostConfigStore::is_enabled(&store));
        assert!(store.check_external_redundancy().is_none());

        let pool_guid = guid(21);
        let (meta, _) = make_v2_parity_meta(pool_guid, "disabled", 256 << 10);
        let env = ConfigEnvelope::new(1, 1, CommitPhase::Committed, Hash128::ZERO, meta).unwrap();
        assert!(smol::block_on(store.read_committed()).unwrap().is_none());
        assert!(smol::block_on(store.read_tentative()).unwrap().is_none());
        smol::block_on(store.write_tentative(&env)).unwrap();
        smol::block_on(store.commit(&env)).unwrap();
        smol::block_on(store.discard_tentative()).unwrap();
    }

    #[test]
    fn host_pools_dir_precedence_and_store_for_pool_dedup_and_redundancy() {
        // Precedence: override_dir -> $FERRAID_VAR_DIR/pools -> DEFAULT_POOLS_DIR.
        assert_eq!(
            host_pools_dir_inner(Some(Path::new("/custom/pools")), Some("/env/var".into())),
            PathBuf::from("/custom/pools")
        );
        assert_eq!(
            host_pools_dir_inner(None, Some("/env/var".into())),
            PathBuf::from("/env/var/pools")
        );
        assert_eq!(
            host_pools_dir_inner(None, Some("".into())),
            PathBuf::from(DEFAULT_POOLS_DIR)
        );
        assert_eq!(
            host_pools_dir_inner(None, None),
            PathBuf::from(DEFAULT_POOLS_DIR)
        );

        let tmp = TmpDir::new("store_for_pool");
        let pools_base = tmp.path.join("pools");
        let m1 = tmp.path.join("mirror1");
        let m2 = tmp.path.join("mirror2");
        let missing = tmp.path.join("not_mounted");
        fs::create_dir_all(&m1).unwrap();
        fs::create_dir_all(&m2).unwrap();

        let g = guid(22);
        let pool_dir = pools_base.join(g.to_hex());
        write_mirrors_conf(&pool_dir, std::slice::from_ref(&m1)).unwrap();

        // store_for_pool loads mirrors.conf and appends deduplicated extra_mirrors.
        let store =
            store_for_pool(Some(&pools_base), g, &[m1.clone(), m2.clone(), m2.clone()]).unwrap();
        assert_eq!(store.secondary_mirrors(), &[m1.clone(), m2.clone()]);
        assert!(
            store.check_external_redundancy().is_none(),
            "reachable mirrors must suppress SingleConfigCopy"
        );

        // No secondary mirrors -> SingleConfigCopy warning.
        let lonely = store_for_pool(Some(&pools_base), guid(23), &[]).unwrap();
        let warn = lonely
            .check_external_redundancy()
            .expect("expected SingleConfigCopy warning");
        assert!(warn.contains("SingleConfigCopy"), "got: {warn}");

        // Only unreachable mirror -> SingleConfigCopy warning.
        let unreach =
            store_for_pool(Some(&pools_base), guid(24), std::slice::from_ref(&missing)).unwrap();
        let warn2 = unreach
            .check_external_redundancy()
            .expect("expected SingleConfigCopy warning for unreachable mirror");
        assert!(warn2.contains("SingleConfigCopy"), "got: {warn2}");

        // meta_dir.link works uniformly for both Gpt and External modes.
        let custom_intent = tmp.path.join("nvme_intent");
        assert_eq!(
            resolve_intent_log_dir(MetadataMode::Gpt, &pool_dir, None).unwrap(),
            None
        );
        assert_eq!(
            resolve_intent_log_dir(MetadataMode::External, &pool_dir, None).unwrap(),
            Some(pool_dir.clone())
        );
        write_meta_dir_link(&pool_dir, &custom_intent).unwrap();
        assert_eq!(
            resolve_intent_log_dir(MetadataMode::Gpt, &pool_dir, None).unwrap(),
            Some(custom_intent.clone())
        );
        assert_eq!(
            resolve_intent_log_dir(MetadataMode::External, &pool_dir, None).unwrap(),
            Some(custom_intent.clone())
        );
        let override_dir = tmp.path.join("override_intent");
        assert_eq!(
            resolve_intent_log_dir(MetadataMode::Gpt, &pool_dir, Some(&override_dir)).unwrap(),
            Some(override_dir.clone())
        );
        assert_eq!(
            resolve_intent_log_dir(MetadataMode::External, &pool_dir, Some(&override_dir)).unwrap(),
            Some(override_dir)
        );
    }

    #[test]
    fn clean_state_atomic_roundtrip_and_corrupt_fallback() {
        let tmp = TmpDir::new("clean_state");
        let meta_dir = tmp.path.join("meta");

        // Missing -> None.
        assert_eq!(read_clean_state(&meta_dir).unwrap(), None);

        // Mark dirty for boot.
        mark_dirty_for_boot(&meta_dir, 5).unwrap();
        assert_eq!(
            read_clean_state(&meta_dir).unwrap(),
            Some(CleanState {
                seqno: 5,
                clean: false,
            })
        );
        let mode = fs::metadata(meta_dir.join(CLEAN_STATE_FILENAME))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, FILE_MODE);

        // Mark clean on shutdown.
        mark_clean_on_shutdown(&meta_dir, 7).unwrap();
        assert_eq!(
            read_clean_state(&meta_dir).unwrap(),
            Some(CleanState {
                seqno: 7,
                clean: true,
            })
        );

        // Corrupt clean_state.json -> safely degrades to Ok(None) (dirty).
        fs::write(meta_dir.join(CLEAN_STATE_FILENAME), b"not json").unwrap();
        assert_eq!(read_clean_state(&meta_dir).unwrap(), None);

        // resolve_external_meta_dir honors override -> meta_dir.link -> pool_dir.
        let pool_dir = tmp.path.join("pool");
        fs::create_dir_all(&pool_dir).unwrap();
        assert_eq!(
            resolve_external_meta_dir(&pool_dir, None).unwrap(),
            pool_dir
        );
        let linked = tmp.path.join("external_meta");
        fs::write(
            pool_dir.join(META_DIR_LINK_FILENAME),
            format!("{}\n", linked.display()),
        )
        .unwrap();
        assert_eq!(resolve_external_meta_dir(&pool_dir, None).unwrap(), linked);
        let explicit = tmp.path.join("override_meta");
        assert_eq!(
            resolve_external_meta_dir(&pool_dir, Some(&explicit)).unwrap(),
            explicit
        );
    }

    #[test]
    fn concurrent_atomic_writes_and_error_cleanup_leave_no_temp_files() {
        let tmp = TmpDir::new("concurrent_atomic");
        let dir = Arc::new(tmp.path.clone());

        // 1. Concurrent same-process writes to the exact same file never collide.
        let mut threads = Vec::new();
        for t in 0..8usize {
            let d = Arc::clone(&dir);
            threads.push(std::thread::spawn(move || {
                for iter in 0..25usize {
                    let payload = format!("{{\"thread\":{t},\"iter\":{iter}}}\n");
                    atomic_write_in_dir(&d, CONFIG_FILENAME, payload.as_bytes()).unwrap();
                }
            }));
        }
        for th in threads {
            th.join().unwrap();
        }
        let final_path = dir.join(CONFIG_FILENAME);
        let final_bytes = fs::read(&final_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&final_bytes).unwrap();
        assert!(parsed.get("thread").is_some());
        let mode = fs::metadata(&final_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, FILE_MODE);

        // 2. Rename error (target is a non-empty directory) cleans up its temp file.
        let blocking_dir = dir.join("blocked.json");
        fs::create_dir_all(&blocking_dir).unwrap();
        fs::write(blocking_dir.join("child"), b"keep").unwrap();
        assert!(atomic_write_in_dir(&dir, "blocked.json", b"{}\n").is_err());

        // Zero leftover `.tmp.` files in directory.
        let leftover: Vec<String> = fs::read_dir(&*dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp."))
            .collect();
        assert!(leftover.is_empty(), "leftover temp files: {leftover:?}");

        // 3. lookup_group_gid resolves `root` and returns None for unknown groups.
        assert_eq!(lookup_group_gid("root"), Some(0));
        assert_eq!(
            lookup_group_gid("ferraid_definitely_no_such_group_999"),
            None
        );
    }

    fn make_committed_env(
        pool_guid: Guid,
        seqno: u64,
        name: &str,
        parent_hash: Hash128,
    ) -> ConfigEnvelope {
        let (meta, _) = make_v2_parity_meta(pool_guid, name, 256 << 10);
        ConfigEnvelope::new(seqno, seqno, CommitPhase::Committed, parent_hash, meta).unwrap()
    }

    fn wait_until_idle(store: &PosixHostConfigStore, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        while store.active_mirror_count() > 0 || store.stalled_mirror_worker_count() > 0 {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for released mirror worker to finish (active={}, stalled={})",
                store.active_mirror_count(),
                store.stalled_mirror_worker_count()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn offloaded_parallel_primary_and_backup_commit_lifecycle_and_primary_ttl() {
        let tmp = TmpDir::new("offload_parallel");
        let pools_base = tmp.path.join("pools");
        let mirror_dir1 = tmp.path.join("backup_dir_1");
        let mirror_dir2 = tmp.path.join("backup_dir_2");
        fs::create_dir_all(&mirror_dir1).unwrap();
        fs::create_dir_all(&mirror_dir2).unwrap();

        let pool_guid = guid(31);
        let pool = OffloadPool::new(3).unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid)
            .with_secondary_mirrors(vec![mirror_dir1.clone(), mirror_dir2.clone()])
            .with_offload(pool.clone());
        assert!(store.has_offload());

        // Full 2PC lifecycle on offloaded store: tentative -> discard -> tentative -> commit.
        let (tent_meta, _) = make_v2_parity_meta(pool_guid, "life-tent", 256 << 10);
        let tent_env =
            ConfigEnvelope::new(1, 1, CommitPhase::Tentative, Hash128::ZERO, tent_meta).unwrap();
        smol::block_on(store.write_tentative(&tent_env)).unwrap();
        assert_eq!(
            smol::block_on(store.read_tentative()).unwrap().as_ref(),
            Some(&tent_env)
        );
        smol::block_on(store.discard_tentative()).unwrap();
        assert!(smol::block_on(store.read_tentative()).unwrap().is_none());

        let env1 = make_committed_env(pool_guid, 1, "parallel-v1", Hash128::ZERO);
        smol::block_on(store.write_tentative(&tent_env)).unwrap();
        smol::block_on(store.commit(&env1)).unwrap();

        // Both primary AND all secondary backup mirrors are durably updated
        // inline before `commit()` returns (zero background drain needed).
        assert!(!store.tentative_path().exists());
        assert_eq!(
            smol::block_on(store.read_committed()).unwrap().as_ref(),
            Some(&env1)
        );
        for dir in [&mirror_dir1, &mirror_dir2] {
            let copy =
                read_verified_config_file(&dir.join(pool_guid.to_hex()).join(CONFIG_FILENAME))
                    .expect("backup mirror updated synchronously on commit return");
            assert_eq!(copy, env1);
        }
        let report = store.last_mirror_report();
        assert_eq!(report.configured, 2);
        assert_eq!(report.reachable, 2);
        assert!(report.failed.is_empty());

        // Primary TTL expiry when all offload workers are saturated returns
        // transient ETIMEDOUT cleanly.
        let release = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let (started_tx, started_rx) = smol::channel::bounded::<()>(3);
        let exe = std::rc::Rc::new(smol::LocalExecutor::new());

        let store_ttl = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid)
            .with_primary_ttl(Duration::from_millis(35))
            .with_offload(pool.clone());

        let err = smol::block_on(exe.run(async {
            let mut holders = Vec::new();
            for _ in 0..3 {
                let p = pool.clone();
                let rel = Arc::clone(&release);
                let stx = started_tx.clone();
                holders.push(exe.spawn(async move {
                    let _ = p
                        .run(move || {
                            let _ = stx.try_send(());
                            let (m, cv) = &*rel;
                            let mut open = m.lock().unwrap();
                            while !*open {
                                open = cv.wait(open).unwrap();
                            }
                        })
                        .await;
                }));
            }
            for _ in 0..3 {
                started_rx.recv().await.unwrap();
            }

            let res = store_ttl.read_committed().await;

            {
                let (m, cv) = &*release;
                *m.lock().unwrap() = true;
                cv.notify_all();
            }
            for h in holders {
                h.await;
            }
            res.unwrap_err()
        }));

        assert_eq!(
            err,
            DevError::Io {
                errno: libc::ETIMEDOUT,
                transient: true,
            }
        );
    }

    #[test]
    fn offloaded_unreachable_and_timed_out_mirrors_populate_report_synchronously() {
        let tmp = TmpDir::new("offload_unreach");
        let pools_base = tmp.path.join("pools");
        let good_dir = tmp.path.join("good_mirror");
        fs::create_dir_all(&good_dir).unwrap();
        let missing_dir = tmp.path.join("missing_usb");
        let missing_file = tmp.path.join("missing_mount/config.json");

        let pool_guid = guid(33);
        let pool = OffloadPool::new(2).unwrap();

        // 1. Mix of 1 reachable + 2 unreachable mirrors: commit succeeds, report
        //    is populated immediately on return, and shared handle matches.
        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid)
            .with_secondary_mirrors(vec![
                good_dir.clone(),
                missing_dir.clone(),
                missing_file.clone(),
            ])
            .with_offload(pool.clone());
        let report_handle = store.mirror_report_handle();

        let env1 = make_committed_env(pool_guid, 1, "unreach-1", Hash128::ZERO);
        smol::block_on(store.commit(&env1)).unwrap();

        let report = store.last_mirror_report();
        assert_eq!(report, *lock_unpoisoned(&report_handle));
        assert_eq!(report.configured, 3);
        assert_eq!(report.reachable, 1);
        assert_eq!(report.failed.len(), 2);
        assert_eq!(report.failed[0].0, missing_dir);
        assert_eq!(report.failed[1].0, missing_file);
        assert!(store.check_external_redundancy().is_none());

        let good_copy =
            read_verified_config_file(&good_dir.join(pool_guid.to_hex()).join(CONFIG_FILENAME))
                .expect("reachable mirror updated");
        assert_eq!(good_copy, env1);

        // 2. All mirrors unreachable: primary commit still succeeds and
        //    check_external_redundancy surfaces SingleConfigCopy immediately.
        let mut all_bad = store.clone();
        all_bad.set_secondary_mirrors(vec![missing_dir.clone(), missing_file.clone()]);
        let env2 = make_committed_env(pool_guid, 2, "unreach-2", env1.blob_hash);
        smol::block_on(all_bad.commit(&env2)).unwrap();

        let bad_report = all_bad.last_mirror_report();
        assert_eq!(bad_report.configured, 2);
        assert_eq!(bad_report.reachable, 0);
        assert_eq!(bad_report.failed.len(), 2);
        let warn = all_bad
            .check_external_redundancy()
            .expect("expected SingleConfigCopy warning when all mirrors fail");
        assert!(warn.contains("SingleConfigCopy"), "got: {warn}");

        // 3. Stalled mirror hitting short mirror_ttl records timeout failure
        //    synchronously on return without failing primary commit.
        let stalled_dir = tmp.path.join("timeout_mirror");
        fs::create_dir_all(&stalled_dir).unwrap();
        let hook = TestMirrorHook::new(Some(stalled_dir.clone()));
        let ttl_store = PosixHostConfigStore::in_base_dir(&pools_base, guid(34))
            .with_secondary_mirrors(vec![stalled_dir.clone()])
            .with_mirror_ttl(Duration::from_millis(50))
            .with_test_mirror_hook(hook.clone())
            .with_offload(pool);
        let _release_guard = hook.release_guard();

        let env_ttl = make_committed_env(guid(34), 1, "ttl-1", Hash128::ZERO);
        smol::block_on(ttl_store.commit(&env_ttl)).unwrap();

        let primary = smol::block_on(ttl_store.read_committed()).unwrap().unwrap();
        assert_eq!(primary, env_ttl);
        let ttl_report = ttl_store.last_mirror_report();
        assert_eq!(ttl_report.configured, 1);
        assert_eq!(ttl_report.reachable, 0);
        assert_eq!(ttl_report.failed.len(), 1);
        assert_eq!(ttl_report.failed[0].0, stalled_dir);
        assert!(
            ttl_report.failed[0].1.contains("timed out"),
            "expected timeout message, got: {}",
            ttl_report.failed[0].1
        );

        hook.release_all();
        wait_until_idle(&ttl_store, Duration::from_secs(2));
    }

    #[test]
    fn offloaded_hung_target_skips_duplicates_preserves_primary_and_recovers() {
        let tmp = TmpDir::new("offload_hung_recover");
        let pools_base = tmp.path.join("pools");
        let stalled_dir = tmp.path.join("stalled_mirror");
        let good_dir = tmp.path.join("good_mirror");
        fs::create_dir_all(&stalled_dir).unwrap();
        fs::create_dir_all(&good_dir).unwrap();

        let pool_guid = guid(35);
        // 2-worker pool: 1 worker reserved for primary, 1 worker for mirrors.
        let pool = OffloadPool::new(2).unwrap();
        let hook = TestMirrorHook::new(Some(stalled_dir.clone()));
        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid)
            .with_secondary_mirrors(vec![stalled_dir.clone(), good_dir.clone()])
            .with_mirror_ttl(Duration::from_millis(200))
            .with_test_mirror_hook(hook.clone())
            .with_offload(pool);
        let _release_guard = hook.release_guard();

        // Commit 1: `stalled_dir` wedges worker 1 and hits `mirror_ttl`, while
        // primary succeeds on worker 0 and `good_dir` cannot starve worker 0.
        let env1 = make_committed_env(pool_guid, 1, "hung-v1", Hash128::ZERO);
        smol::block_on(store.commit(&env1)).unwrap();
        assert_eq!(
            smol::block_on(store.read_committed()).unwrap().as_ref(),
            Some(&env1)
        );
        assert_eq!(hook.started_count(), 1);
        assert_eq!(store.active_mirror_count(), 1);
        assert_eq!(store.stalled_mirror_worker_count(), 1);
        let rep1 = store.last_mirror_report();
        assert_eq!(rep1.configured, 2);
        assert_eq!(rep1.reachable, 0);
        assert_eq!(rep1.failed.len(), 2);

        // Commit 2 while `stalled_dir` is STILL wedged: skips `stalled_dir` via
        // `active_mirror_targets` and skips `good_dir` due to reserved primary
        // headroom — completes without waiting for `mirror_ttl`, piling
        // duplicate hung tasks, or starving the primary worker.
        let env2 = make_committed_env(pool_guid, 2, "hung-v2", env1.blob_hash);
        let t0 = Instant::now();
        smol::block_on(store.commit(&env2)).unwrap();
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(180),
            "repeat commit while target wedged should skip immediately (took {elapsed:?})"
        );
        assert_eq!(
            smol::block_on(store.read_committed()).unwrap().as_ref(),
            Some(&env2)
        );
        assert_eq!(
            hook.started_count(),
            1,
            "must not submit duplicate hung task for already-active target"
        );
        let rep2 = store.last_mirror_report();
        assert_eq!(rep2.configured, 2);
        assert_eq!(rep2.reachable, 0);
        assert_eq!(rep2.failed.len(), 2);
        assert!(
            rep2.failed[0].1.contains("still in flight"),
            "expected active-target skip message, got: {}",
            rep2.failed[0].1
        );
        assert!(
            rep2.failed[1].1.contains("capacity busy"),
            "expected headroom skip message, got: {}",
            rep2.failed[1].1
        );

        // Release wedged mirror worker and wait for lease cleanup.
        hook.release_all();
        wait_until_idle(&store, Duration::from_secs(2));

        // Commit 3: both mirrors recover cleanly and MirrorReport clears failures.
        // Use the default 5 s mirror TTL on a shared clone so parallel test fsync
        // contention never causes a spurious timeout.
        let recovered_store = store.clone().with_mirror_ttl(DEFAULT_MIRROR_TTL);
        let env3 = make_committed_env(pool_guid, 3, "hung-v3", env2.blob_hash);
        smol::block_on(recovered_store.commit(&env3)).unwrap();
        let rep3 = store.last_mirror_report();
        assert_eq!(rep3.configured, 2);
        assert_eq!(rep3.reachable, 2, "unexpected failures: {:?}", rep3.failed);
        assert!(rep3.failed.is_empty());
        for dir in [&stalled_dir, &good_dir] {
            let copy =
                read_verified_config_file(&dir.join(pool_guid.to_hex()).join(CONFIG_FILENAME))
                    .expect("recovered mirror must hold latest env");
            assert_eq!(copy, env3);
        }
    }

    #[test]
    fn offloaded_three_worker_pool_keeps_healthy_mirror_working_while_peer_stalls() {
        let tmp = TmpDir::new("offload_3w");
        let pools_base = tmp.path.join("pools");
        let stalled_dir = tmp.path.join("stalled_mirror");
        let good_dir = tmp.path.join("good_mirror");
        fs::create_dir_all(&stalled_dir).unwrap();
        fs::create_dir_all(&good_dir).unwrap();

        let pool_guid = guid(36);
        let pool = OffloadPool::new(3).unwrap();
        let hook = TestMirrorHook::new(Some(stalled_dir.clone()));
        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid)
            .with_secondary_mirrors(vec![stalled_dir.clone(), good_dir.clone()])
            .with_mirror_ttl(Duration::from_millis(250))
            .with_test_mirror_hook(hook.clone())
            .with_offload(pool);
        let _release_guard = hook.release_guard();

        // Commit 1: primary (W0), stalled_dir (W1), good_dir (W2) run in parallel.
        let env1 = make_committed_env(pool_guid, 1, "w3-v1", Hash128::ZERO);
        smol::block_on(store.commit(&env1)).unwrap();
        let rep1 = store.last_mirror_report();
        assert_eq!(rep1.configured, 2);
        assert_eq!(rep1.reachable, 1, "unexpected failures: {:?}", rep1.failed);
        assert_eq!(rep1.failed.len(), 1);
        assert_eq!(rep1.failed[0].0, stalled_dir);
        assert_eq!(
            read_verified_config_file(&good_dir.join(pool_guid.to_hex()).join(CONFIG_FILENAME)),
            Some(env1.clone())
        );

        // Commit 2 while stalled_dir is still wedged: stalled_dir is skipped
        // immediately, while good_dir still updates using remaining headroom.
        let store2 = store.clone().with_mirror_ttl(DEFAULT_MIRROR_TTL);
        let env2 = make_committed_env(pool_guid, 2, "w3-v2", env1.blob_hash);
        smol::block_on(store2.commit(&env2)).unwrap();
        let rep2 = store.last_mirror_report();
        assert_eq!(rep2.configured, 2);
        assert_eq!(rep2.reachable, 1, "unexpected failures: {:?}", rep2.failed);
        assert_eq!(rep2.failed.len(), 1);
        assert_eq!(rep2.failed[0].0, stalled_dir);
        assert_eq!(
            read_verified_config_file(&good_dir.join(pool_guid.to_hex()).join(CONFIG_FILENAME)),
            Some(env2)
        );

        hook.release_all();
        wait_until_idle(&store, Duration::from_secs(2));
    }

    #[test]
    fn matches_pool_selector_and_find_host_pool_cover_name_guid_and_prefix() {
        let g1 = Guid([0xab; 32]);
        let mut g2_bytes = [0xab; 32];
        g2_bytes[31] = 0xcd;
        let g2 = Guid(g2_bytes);
        let g3 = Guid([0x12; 32]);

        assert!(matches_pool_selector("tank", "tank", &g1));
        assert!(matches_pool_selector(
            &g1.to_hex().to_uppercase(),
            "tank",
            &g1
        ));
        assert!(matches_pool_selector("abab", "tank", &g1));
        assert!(!matches_pool_selector("aba", "tank", &g1)); // < 4 hex chars
        assert!(!matches_pool_selector("other", "tank", &g1));

        let configs = vec![
            (
                PathBuf::from("/a"),
                make_committed_env(g1, 1, "tank", Hash128::ZERO),
            ),
            (
                PathBuf::from("/b"),
                make_committed_env(g2, 1, "vault", Hash128::ZERO),
            ),
            (
                PathBuf::from("/c"),
                make_committed_env(g3, 1, "media", Hash128::ZERO),
            ),
        ];
        assert_eq!(
            find_host_pool(&configs, "vault")
                .unwrap()
                .unwrap()
                .meta
                .array_guid,
            g2
        );
        assert_eq!(
            find_host_pool(&configs, &g1.to_hex())
                .unwrap()
                .unwrap()
                .meta
                .array_guid,
            g1
        );
        assert_eq!(
            find_host_pool(&configs, "1212")
                .unwrap()
                .unwrap()
                .meta
                .array_guid,
            g3
        );
        assert!(find_host_pool(&configs, "abab").is_err());
        assert!(find_host_pool(&configs, "nope").unwrap().is_none());
    }
}
