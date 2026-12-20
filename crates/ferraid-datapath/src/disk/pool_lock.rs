//! Pool exclusivity (`flock` lock ordering), standardized runtime directory
//! schemas (`meta.json`, `ublk.json`), and stable `/dev/disk/by-ferraid`
//! symlink management.

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::{self, File, OpenOptions, Permissions};
use std::io;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt, fchown, symlink};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, ensure};
use ferraid_core::disk::ExternalIntentErrorPolicy;
use ferraid_core::meta::Guid;
use serde::{Deserialize, Serialize};

use crate::disk::fs_atomic::{
    ensure_dir_mode, fsync_dir, mon_group_gid, read_json_opt, remove_file_synced, write_json_atomic,
};

/// Process-local lock serializing atomic read-modify-write updates to
/// per-pool runtime files (`ublk.json`) across vdev startup and online IPC
/// mutations (such as pool renames and membership changes).
pub static RUNTIME_FILES_LOCK: Mutex<()> = Mutex::new(());

/// Default runtime base directory for pool sockets, locks, and metadata.
pub const DEFAULT_RUN_DIR: &str = "/run/ferraid";

/// Default base directory for stable `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
pub const DEFAULT_BY_FERRAID_DIR: &str = "/dev/disk/by-ferraid";

/// Environment variable overriding [`DEFAULT_RUN_DIR`].
pub const FERRAID_RUN_DIR_ENV: &str = "FERRAID_RUN_DIR";

/// Subdirectory under `<run_dir>` containing per-pool runtime directories.
pub const POOLS_SUBDIR: &str = "pools";
/// Per-pool root-only control socket filename.
pub const ADMIN_SOCK_FILENAME: &str = "admin.sock";
/// Per-pool unprivileged read-only monitor socket filename.
pub const MON_SOCK_FILENAME: &str = "mon.sock";
/// Per-pool exclusive `flock` filename.
pub const POOL_LOCK_FILENAME: &str = "pool.lock";
/// Per-pool atomic runtime metadata filename.
pub const META_JSON_FILENAME: &str = "meta.json";
/// Per-pool atomic `UBLK_F_USER_RECOVERY` device table filename.
pub const UBLK_JSON_FILENAME: &str = "ublk.json";
/// Per-pool one-shot systemd boot hint filename (forwarded `up -> serve` options).
pub const START_OPTS_JSON_FILENAME: &str = "start_opts.json";

/// Current schema version for [`UblkRecoveryTable`].
pub const UBLK_TABLE_SCHEMA_VERSION: u32 = 1;

const RUN_DIR_MODE: u32 = 0o755;
const POOL_DIR_MON_MODE: u32 = 0o750;
const POOL_LOCK_MODE: u32 = 0o600;
const META_JSON_MODE: u32 = 0o644;
const UBLK_JSON_MODE: u32 = 0o600;
const START_OPTS_JSON_MODE: u32 = 0o600;

// ---- Safe pool / member name validation ----------------------------------

/// Validate a pool or member name against `^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$`.
///
/// Rejects empty names, names longer than 63 characters, leading `.`, `-`, or
/// `_`, path separators (`/`), `..`, NUL bytes, whitespace, and non-ASCII
/// characters.
pub fn validate_safe_name(name: &str) -> Result<()> {
    ensure!(!name.is_empty(), "name must not be empty");
    ensure!(
        name.len() <= 63,
        "name {:?} exceeds maximum length of 63 characters",
        name
    );

    let bytes = name.as_bytes();
    ensure!(
        bytes[0].is_ascii_alphanumeric(),
        "name {:?} must start with an ASCII alphanumeric character [A-Za-z0-9]",
        name
    );
    for &b in &bytes[1..] {
        ensure!(
            b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'),
            "name {:?} contains disallowed byte {:#04x} (allowed: [A-Za-z0-9._-])",
            name,
            b
        );
    }
    ensure!(
        !name.contains(".."),
        "name {:?} must not contain '..'",
        name
    );
    Ok(())
}

// ---- Standardized runtime directory paths --------------------------------

fn resolve_run_dir_inner(override_dir: Option<&Path>, env_val: Option<OsString>) -> PathBuf {
    if let Some(dir) = override_dir {
        return dir.to_path_buf();
    }
    if let Some(val) = env_val
        && !val.is_empty()
    {
        return PathBuf::from(val);
    }
    PathBuf::from(DEFAULT_RUN_DIR)
}

/// Resolve the runtime base directory with precedence:
/// `override_dir` -> `$FERRAID_RUN_DIR` -> [`DEFAULT_RUN_DIR`].
pub fn resolve_run_dir(override_dir: Option<&Path>) -> PathBuf {
    resolve_run_dir_inner(override_dir, std::env::var_os(FERRAID_RUN_DIR_ENV))
}

/// `<run_dir>/pools`
pub fn pools_run_dir(run_dir: &Path) -> PathBuf {
    run_dir.join(POOLS_SUBDIR)
}

/// `<run_dir>/pools/<pool_guid_hex>`
pub fn pool_run_dir(run_dir: &Path, pool_guid: Guid) -> PathBuf {
    pools_run_dir(run_dir).join(pool_guid.to_hex())
}

/// `<run_dir>/pools/<pool_guid_hex>/admin.sock`
pub fn admin_sock_path(run_dir: &Path, pool_guid: Guid) -> PathBuf {
    pool_run_dir(run_dir, pool_guid).join(ADMIN_SOCK_FILENAME)
}

/// `<run_dir>/pools/<pool_guid_hex>/mon.sock`
pub fn mon_sock_path(run_dir: &Path, pool_guid: Guid) -> PathBuf {
    pool_run_dir(run_dir, pool_guid).join(MON_SOCK_FILENAME)
}

/// `<run_dir>/pools/<pool_guid_hex>/pool.lock`
pub fn pool_lock_path(run_dir: &Path, pool_guid: Guid) -> PathBuf {
    pool_run_dir(run_dir, pool_guid).join(POOL_LOCK_FILENAME)
}

/// `<run_dir>/pools/<pool_guid_hex>/meta.json`
pub fn meta_json_path(run_dir: &Path, pool_guid: Guid) -> PathBuf {
    pool_run_dir(run_dir, pool_guid).join(META_JSON_FILENAME)
}

/// `<run_dir>/pools/<pool_guid_hex>/ublk.json`
pub fn ublk_json_path(run_dir: &Path, pool_guid: Guid) -> PathBuf {
    pool_run_dir(run_dir, pool_guid).join(UBLK_JSON_FILENAME)
}

/// `<run_dir>/pools/<pool_guid_hex>/start_opts.json`
pub fn start_opts_json_path(run_dir: &Path, pool_guid: Guid) -> PathBuf {
    pool_run_dir(run_dir, pool_guid).join(START_OPTS_JSON_FILENAME)
}

// ---- Atomic runtime metadata & ublk recovery schemas ---------------------

/// Atomic runtime identity & liveness metadata stored in
/// `/run/ferraid/pools/<pool_guid>/meta.json` (`0644`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeMeta {
    pub pool_guid: String,
    pub pool_name: String,
    pub pid: u32,
    pub boot_id: u64,
    pub protocol_version: u32,
    pub started_at_unix: u64,
}

/// One vdev entry recorded in [`UblkRecoveryTable`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UblkDeviceEntry {
    pub member_guid: String,
    pub label: String,
    pub dev_id: i32,
    pub size_bytes: u64,
}

/// Atomic `ublk` device table stored in
/// `/run/ferraid/pools/<pool_guid>/ublk.json` (`0600`)
/// to support `UBLK_F_USER_RECOVERY` across worker restarts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UblkRecoveryTable {
    pub schema_version: u32,
    pub pool_guid: String,
    pub recovery_reissue: bool,
    pub devices: Vec<UblkDeviceEntry>,
}

/// Atomically write `meta.json` (`0644`).
pub fn write_runtime_meta(path: &Path, meta: &RuntimeMeta) -> Result<()> {
    ensure_runtime_parent_for_file(path)?;
    write_json_atomic(path, meta, META_JSON_MODE)
        .with_context(|| format!("write runtime meta {}", path.display()))
}

/// Read `meta.json`. Returns `Ok(None)` if the file does not exist.
pub fn read_runtime_meta(path: &Path) -> Result<Option<RuntimeMeta>> {
    read_json_opt(path)
}

/// Remove `meta.json` if present and fsync its parent directory.
pub fn remove_runtime_meta(path: &Path) -> Result<()> {
    remove_file_synced(path).map(|_| ())
}

/// Atomically write `ublk.json` (`0600`).
pub fn write_ublk_table(path: &Path, table: &UblkRecoveryTable) -> Result<()> {
    ensure_runtime_parent_for_file(path)?;
    write_json_atomic(path, table, UBLK_JSON_MODE)
        .with_context(|| format!("write ublk table {}", path.display()))
}

/// Read `ublk.json`. Returns `Ok(None)` if the file does not exist.
pub fn read_ublk_table(path: &Path) -> Result<Option<UblkRecoveryTable>> {
    read_json_opt(path)
}

/// Remove `ublk.json` if present and fsync its parent directory.
pub fn remove_ublk_table(path: &Path) -> Result<()> {
    remove_file_synced(path).map(|_| ())
}

/// One-shot boot start hints written to
/// `<run_dir>/pools/<pool_guid>/start_opts.json` (`0600`) before starting
/// `ferraid@<guid>.service`, and consumed (read + unlinked) by
/// `ferraid_control::control::pool_service::PoolService::run`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BootStartHints {
    #[serde(default)]
    pub allow_degraded: bool,
    #[serde(default)]
    pub read_only: bool,
    #[serde(default)]
    pub devices: Vec<PathBuf>,
    #[serde(default)]
    pub scan_dir: Option<PathBuf>,
    #[serde(default)]
    pub intent_log_dir: Option<PathBuf>,
    #[serde(default)]
    pub intent_error_policy: Option<ExternalIntentErrorPolicy>,
    #[serde(default)]
    pub host_config_dirs: Vec<PathBuf>,
    #[serde(default)]
    pub by_ferraid_dir: Option<PathBuf>,
}

impl BootStartHints {
    /// True when every forwarded start option is at its default value.
    pub fn is_default(&self) -> bool {
        !self.allow_degraded
            && !self.read_only
            && self.devices.is_empty()
            && self.scan_dir.is_none()
            && self.intent_log_dir.is_none()
            && self.intent_error_policy.is_none()
            && self.host_config_dirs.is_empty()
            && self.by_ferraid_dir.is_none()
    }
}

/// Atomically write `start_opts.json` (`0600`).
pub fn write_boot_start_hints(path: &Path, hints: &BootStartHints) -> Result<()> {
    ensure_runtime_parent_for_file(path)?;
    write_json_atomic(path, hints, START_OPTS_JSON_MODE)
        .with_context(|| format!("write boot start hints {}", path.display()))
}

/// Remove `start_opts.json` if present and fsync its parent directory.
pub fn remove_boot_start_hints(path: &Path) -> Result<()> {
    remove_file_synced(path).map(|_| ())
}

/// Atomically consume (read + unlink) `start_opts.json` if present.
/// Returns `Ok(None)` when the file does not exist.
pub fn consume_boot_start_hints(path: &Path) -> Result<Option<BootStartHints>> {
    let hints: Option<BootStartHints> = read_json_opt(path)?;
    if hints.is_some() {
        remove_file_synced(path)?;
    }
    Ok(hints)
}

/// Scan `<run_dir>/pools/*/meta.json` and return every valid
/// `(pool_run_dir, RuntimeMeta)` sorted deterministically by directory path.
///
/// Missing `<run_dir>/pools` returns `Ok(Vec::new())`. Corrupt or unreadable
/// entries are logged and skipped so one bad directory never blocks listing
/// other live pools.
pub fn scan_runtime_pools(run_dir: &Path) -> Result<Vec<(PathBuf, RuntimeMeta)>> {
    let base = pools_run_dir(run_dir);
    let entries = match fs::read_dir(&base) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("read_dir {}", base.display())),
    };

    let mut dirs: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let Ok(de) = entry else { continue };
        let path = de.path();
        if path.is_dir() {
            dirs.push(path);
        }
    }
    dirs.sort();

    let mut out = Vec::new();
    for dir in dirs {
        let meta_path = dir.join(META_JSON_FILENAME);
        match read_runtime_meta(&meta_path) {
            Ok(Some(meta)) => out.push((dir, meta)),
            Ok(None) => {}
            Err(e) => {
                log::warn!(
                    "skipping unreadable runtime metadata {}: {e:#}",
                    meta_path.display()
                );
            }
        }
    }
    Ok(out)
}

// ---- PoolLockGuard ---------------------------------------------------------

/// Structured error returned when `flock(LOCK_EX | LOCK_NB)` encounters
/// contention on `pool.lock`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolLockedError {
    pub path: PathBuf,
    pub holder_pid: Option<u32>,
}

impl fmt::Display for PoolLockedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.holder_pid {
            Some(pid) => write!(
                f,
                "pool is already locked: {} (held by pid {pid})",
                self.path.display()
            ),
            None => write!(f, "pool is already locked: {}", self.path.display()),
        }
    }
}

impl std::error::Error for PoolLockedError {}

/// RAII guard holding an exclusive non-blocking kernel `flock(2)` lock on
/// `pool.lock`.
///
/// Dropping the guard closes the file descriptor and atomically releases the
/// kernel lock. Backing member devices hold their own long-lived exclusive
/// `flock`s inside `UringDev::open`.
#[derive(Debug)]
pub struct PoolLockGuard {
    pool_lock_path: PathBuf,
    _pool_lock: File,
}

impl PoolLockGuard {
    /// Ensure the parent runtime directory exists and acquire an exclusive
    /// non-blocking `flock(2)` on `pool_lock_path`.
    ///
    /// Returns [`PoolLockedError`] (enriched with `meta.json`'s `pid` when
    /// available) on `EWOULDBLOCK`.
    pub fn acquire(pool_lock_path: &Path) -> Result<Self> {
        ensure_runtime_parent_for_file(pool_lock_path)?;

        let lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(POOL_LOCK_MODE)
            .custom_flags(libc::O_CLOEXEC)
            .open(pool_lock_path)
            .with_context(|| format!("open pool lock {}", pool_lock_path.display()))?;

        match try_flock_ex_nb(&lock_file) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                let holder_pid = pool_lock_path
                    .parent()
                    .map(|dir| dir.join(META_JSON_FILENAME))
                    .and_then(|meta_path| read_runtime_meta(&meta_path).ok().flatten())
                    .map(|meta| meta.pid);
                return Err(PoolLockedError {
                    path: pool_lock_path.to_path_buf(),
                    holder_pid,
                }
                .into());
            }
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("flock(LOCK_EX) {}", pool_lock_path.display()));
            }
        }

        // Enforce 0600 only after we own the exclusive lock.
        lock_file
            .set_permissions(Permissions::from_mode(POOL_LOCK_MODE))
            .with_context(|| format!("chmod 0600 {}", pool_lock_path.display()))?;

        Ok(Self {
            pool_lock_path: pool_lock_path.to_path_buf(),
            _pool_lock: lock_file,
        })
    }

    /// Explicitly release the held `pool.lock` fd.
    #[cfg(test)]
    pub fn release(self) {
        drop(self);
    }

    /// Path to `pool.lock` held by this guard.
    pub fn pool_lock_path(&self) -> &Path {
        &self.pool_lock_path
    }
}

fn try_flock_ex_nb(file: &File) -> io::Result<()> {
    ferraid_core::file_dev::flock_exclusive_nonblocking_udev_tolerant(file.as_raw_fd())
}

// ---- Stable /dev/disk/by-ferraid/<pool>/<member> symlink helpers ---------

/// Compute `<base_dir>/<pool_name>/<member_name>` after validating both names.
pub fn member_symlink_path(base_dir: &Path, pool_name: &str, member_name: &str) -> Result<PathBuf> {
    validate_safe_name(pool_name).context("invalid pool name for symlink")?;
    validate_safe_name(member_name).context("invalid member name for symlink")?;
    Ok(base_dir.join(pool_name).join(member_name))
}

static TMP_SYMLINK_SEQ: AtomicU64 = AtomicU64::new(0);

/// Atomically create or replace `<base_dir>/<pool_name>/<member_name>` pointing
/// to `target_bdev` via `symlink(.tmp.<pid>.<seq>) -> rename`.
pub fn ensure_member_symlink(
    base_dir: &Path,
    pool_name: &str,
    member_name: &str,
    target_bdev: &Path,
) -> Result<PathBuf> {
    validate_safe_name(pool_name).context("invalid pool name for symlink")?;
    validate_safe_name(member_name).context("invalid member name for symlink")?;

    let pool_dir = base_dir.join(pool_name);
    ensure_dir_mode(&pool_dir, RUN_DIR_MODE)
        .with_context(|| format!("create symlink dir {}", pool_dir.display()))?;

    let final_path = pool_dir.join(member_name);
    let seq = TMP_SYMLINK_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = pool_dir.join(format!(".{member_name}.tmp.{}.{seq}", std::process::id()));

    match fs::remove_file(&tmp_path) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(e)
                .with_context(|| format!("clean stale temp symlink {}", tmp_path.display()));
        }
    }

    symlink(target_bdev, &tmp_path).with_context(|| {
        format!(
            "create temp symlink {} -> {}",
            tmp_path.display(),
            target_bdev.display()
        )
    })?;

    if let Err(e) = fs::rename(&tmp_path, &final_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| {
            format!(
                "rename symlink {} -> {}",
                tmp_path.display(),
                final_path.display()
            )
        });
    }

    best_effort_fsync_dir(&pool_dir);
    Ok(final_path)
}

/// Atomically rotate `<base_dir>/<old_pool_name>` to `<base_dir>/<new_pool_name>`.
///
/// If `<base_dir>/<old_pool_name>` does not exist, succeeds as a no-op.
#[cfg(test)]
pub fn rotate_pool_symlinks(
    base_dir: &Path,
    old_pool_name: &str,
    new_pool_name: &str,
) -> Result<PathBuf> {
    validate_safe_name(old_pool_name).context("invalid old pool name for symlink rotation")?;
    validate_safe_name(new_pool_name).context("invalid new pool name for symlink rotation")?;

    let old_dir = base_dir.join(old_pool_name);
    let new_dir = base_dir.join(new_pool_name);
    if old_pool_name == new_pool_name {
        return Ok(new_dir);
    }

    match fs::symlink_metadata(&old_dir) {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(new_dir),
        Err(e) => return Err(e).with_context(|| format!("stat {}", old_dir.display())),
    }

    fs::rename(&old_dir, &new_dir).with_context(|| {
        format!(
            "rotate pool symlinks {} -> {}",
            old_dir.display(),
            new_dir.display()
        )
    })?;
    best_effort_fsync_dir(base_dir);
    Ok(new_dir)
}

/// Remove a single member symlink `<base_dir>/<pool_name>/<member_name>` if present.
#[cfg(test)]
pub fn remove_member_symlink(base_dir: &Path, pool_name: &str, member_name: &str) -> Result<()> {
    let link_path = member_symlink_path(base_dir, pool_name, member_name)?;
    match fs::remove_file(&link_path) {
        Ok(()) => {
            if let Some(parent) = link_path.parent() {
                best_effort_fsync_dir(parent);
            }
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("remove symlink {}", link_path.display())),
    }
}

/// Remove all member symlinks under `<base_dir>/<pool_name>` and remove the
/// `<pool_name>` directory itself. No-op if already absent.
pub fn remove_pool_symlinks(base_dir: &Path, pool_name: &str) -> Result<()> {
    validate_safe_name(pool_name).context("invalid pool name for symlink removal")?;
    let pool_dir = base_dir.join(pool_name);
    let entries = match fs::read_dir(&pool_dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e).with_context(|| format!("read_dir {}", pool_dir.display())),
    };

    for entry in entries {
        let entry = entry.with_context(|| format!("iterate {}", pool_dir.display()))?;
        let path = entry.path();
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("remove {}", path.display())),
        }
    }

    match fs::remove_dir(&pool_dir) {
        Ok(()) => {
            best_effort_fsync_dir(base_dir);
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("remove_dir {}", pool_dir.display())),
    }
}

// ---- Per-pool runtime directory permission helper ------------------------

fn best_effort_fsync_dir(dir: &Path) {
    let _ = fsync_dir(dir);
}

fn ensure_runtime_parent_for_file(file_path: &Path) -> Result<()> {
    let Some(parent) = file_path.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return Ok(());
    };
    if parent
        .parent()
        .and_then(|p| p.file_name())
        .is_some_and(|n| n == OsStr::new(POOLS_SUBDIR))
    {
        ensure_pool_dir_at(parent)
    } else {
        ensure_dir_mode(parent, RUN_DIR_MODE)
            .with_context(|| format!("create parent dir {}", parent.display()))
    }
}

fn should_chmod_run_dir(run_dir: &Path) -> bool {
    !run_dir.as_os_str().is_empty()
        && run_dir != Path::new("/tmp")
        && run_dir != Path::new("/var/tmp")
        && run_dir != Path::new("/")
}

fn ensure_pool_dir_at(pool_dir: &Path) -> Result<()> {
    if let Some(pools_dir) = pool_dir.parent()
        && !pools_dir.as_os_str().is_empty()
    {
        if let Some(run_dir) = pools_dir.parent()
            && should_chmod_run_dir(run_dir)
        {
            ensure_dir_mode(run_dir, RUN_DIR_MODE)?;
        }
        ensure_dir_mode(pools_dir, RUN_DIR_MODE)?;
    }

    let existed = pool_dir.exists();
    fs::create_dir_all(pool_dir).with_context(|| format!("create dir {}", pool_dir.display()))?;
    let dir_file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
        .open(pool_dir)
        .with_context(|| format!("open dir {}", pool_dir.display()))?;
    let gid_applied = mon_group_gid().is_some_and(|gid| match fchown(&dir_file, None, Some(gid)) {
        Ok(()) => true,
        Err(e) => {
            log::debug!(
                "best-effort chgrp {} to gid {gid} failed: {e}",
                pool_dir.display()
            );
            false
        }
    });
    let mode = if gid_applied {
        POOL_DIR_MON_MODE
    } else {
        RUN_DIR_MODE
    };
    dir_file
        .set_permissions(Permissions::from_mode(mode))
        .with_context(|| format!("chmod {:04o} dir {}", mode, pool_dir.display()))?;
    if !existed {
        let _ = dir_file.sync_all();
        if let Some(parent) = pool_dir.parent()
            && !parent.as_os_str().is_empty()
        {
            best_effort_fsync_dir(parent);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::fs_atomic::atomic_write;
    use crate::test_support::tempdir;
    use std::os::unix::fs::MetadataExt;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn test_guid(seed: u8) -> Guid {
        let mut b = [0u8; 16];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = seed.wrapping_mul(17).wrapping_add(i as u8);
        }
        Guid(b)
    }

    #[test]
    fn validate_safe_name_accepts_and_rejects_boundary_cases() {
        // Valid names: 1 char, 63 chars, mixed alnum + ._-
        assert!(validate_safe_name("a").is_ok());
        assert!(validate_safe_name("0").is_ok());
        assert!(validate_safe_name("tank").is_ok());
        assert!(validate_safe_name("Pool_01-prod.v2").is_ok());
        let max_len = "a".repeat(63);
        assert!(validate_safe_name(&max_len).is_ok());

        // Invalid names
        let too_long = "a".repeat(64);
        for bad in [
            "",
            &too_long,
            ".hidden",
            "-leading-dash",
            "_leading_under",
            ".",
            "..",
            "a..b",
            "foo/bar",
            "../escape",
            "has space",
            "has\ttab",
            "has\nnewline",
            "has\0nul",
            "café",
            "tank:1",
        ] {
            assert!(
                validate_safe_name(bad).is_err(),
                "expected {:?} to be rejected",
                bad
            );
        }
    }

    #[test]
    fn standardized_paths_and_run_dir_precedence() {
        assert_eq!(
            resolve_run_dir_inner(Some(Path::new("/custom/run")), Some("/env/run".into())),
            PathBuf::from("/custom/run")
        );
        assert_eq!(
            resolve_run_dir_inner(None, Some("/env/run".into())),
            PathBuf::from("/env/run")
        );
        assert_eq!(
            resolve_run_dir_inner(None, Some("".into())),
            PathBuf::from(DEFAULT_RUN_DIR)
        );
        assert_eq!(
            resolve_run_dir_inner(None, None),
            PathBuf::from(DEFAULT_RUN_DIR)
        );

        {
            let _env_guard = ENV_LOCK.lock().unwrap();
            // Safety: serialized by ENV_LOCK across all tests in this module.
            unsafe { std::env::set_var(FERRAID_RUN_DIR_ENV, "/tmp/ferraid-env-test") };
            assert_eq!(
                resolve_run_dir(None),
                PathBuf::from("/tmp/ferraid-env-test")
            );
            assert_eq!(
                resolve_run_dir(Some(Path::new("/tmp/override"))),
                PathBuf::from("/tmp/override")
            );
            unsafe { std::env::remove_var(FERRAID_RUN_DIR_ENV) };
            assert_eq!(resolve_run_dir(None), PathBuf::from(DEFAULT_RUN_DIR));
        }

        let run = Path::new("/run/ferraid");
        let g = test_guid(3);
        let hex = g.to_hex();
        assert_eq!(pools_run_dir(run), PathBuf::from("/run/ferraid/pools"));
        assert_eq!(
            pool_run_dir(run, g),
            PathBuf::from(format!("/run/ferraid/pools/{hex}"))
        );
        assert_eq!(
            admin_sock_path(run, g),
            PathBuf::from(format!("/run/ferraid/pools/{hex}/admin.sock"))
        );
        assert_eq!(
            mon_sock_path(run, g),
            PathBuf::from(format!("/run/ferraid/pools/{hex}/mon.sock"))
        );
        assert_eq!(
            pool_lock_path(run, g),
            PathBuf::from(format!("/run/ferraid/pools/{hex}/pool.lock"))
        );
        assert_eq!(
            meta_json_path(run, g),
            PathBuf::from(format!("/run/ferraid/pools/{hex}/meta.json"))
        );
        assert_eq!(
            ublk_json_path(run, g),
            PathBuf::from(format!("/run/ferraid/pools/{hex}/ublk.json"))
        );
    }

    #[test]
    fn atomic_runtime_meta_and_ublk_table_roundtrip_permissions_and_scan() {
        let tmp = tempdir();
        let g1 = test_guid(1);
        let g2 = test_guid(2);

        // Missing files return Ok(None) and empty scan.
        assert_eq!(
            read_runtime_meta(&meta_json_path(tmp.path(), g1)).unwrap(),
            None
        );
        assert_eq!(
            read_ublk_table(&ublk_json_path(tmp.path(), g1)).unwrap(),
            None
        );
        assert!(scan_runtime_pools(tmp.path()).unwrap().is_empty());

        let m1 = RuntimeMeta {
            pool_guid: g1.to_hex(),
            pool_name: "tank".into(),
            pid: 4120,
            boot_id: 1734087325001,
            protocol_version: 2,
            started_at_unix: 1734087325,
        };
        let m2 = RuntimeMeta {
            pool_guid: g2.to_hex(),
            pool_name: "media".into(),
            pid: 5204,
            boot_id: 1734087329002,
            protocol_version: 2,
            started_at_unix: 1734087329,
        };

        let m1_path = meta_json_path(tmp.path(), g1);
        write_runtime_meta(&m1_path, &m1).unwrap();
        write_runtime_meta(&meta_json_path(tmp.path(), g2), &m2).unwrap();

        assert_eq!(read_runtime_meta(&m1_path).unwrap(), Some(m1.clone()));
        let mode_meta = fs::metadata(&m1_path).unwrap().mode() & 0o777;
        assert_eq!(mode_meta, 0o644);

        // Write a corrupt sibling pool dir and verify scan skips it without failing.
        let bad_dir = pools_run_dir(tmp.path()).join("zzzz_corrupt");
        fs::create_dir_all(&bad_dir).unwrap();
        fs::write(bad_dir.join(META_JSON_FILENAME), b"{ not json").unwrap();

        let scanned = scan_runtime_pools(tmp.path()).unwrap();
        assert_eq!(scanned.len(), 2);
        let names: Vec<&str> = scanned.iter().map(|(_, m)| m.pool_name.as_str()).collect();
        assert!(names.contains(&"tank"));
        assert!(names.contains(&"media"));

        // UblkRecoveryTable atomic write, mode 0600, overwrite, and remove.
        let ublk_path = ublk_json_path(tmp.path(), g1);
        let table = UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: g1.to_hex(),
            recovery_reissue: true,
            devices: vec![
                UblkDeviceEntry {
                    member_guid: test_guid(10).to_hex(),
                    label: "data-0".into(),
                    dev_id: 0,
                    size_bytes: 4_000_787_030_016,
                },
                UblkDeviceEntry {
                    member_guid: test_guid(11).to_hex(),
                    label: "data-1".into(),
                    dev_id: 1,
                    size_bytes: 4_000_787_030_016,
                },
            ],
        };
        write_ublk_table(&ublk_path, &table).unwrap();
        assert_eq!(read_ublk_table(&ublk_path).unwrap(), Some(table));
        let mode_ublk = fs::metadata(&ublk_path).unwrap().mode() & 0o777;
        assert_eq!(mode_ublk, 0o600);

        remove_runtime_meta(&m1_path).unwrap();
        assert_eq!(read_runtime_meta(&m1_path).unwrap(), None);
        remove_runtime_meta(&m1_path).unwrap(); // idempotent

        remove_ublk_table(&ublk_path).unwrap();
        assert_eq!(read_ublk_table(&ublk_path).unwrap(), None);
        remove_ublk_table(&ublk_path).unwrap(); // idempotent
    }

    #[test]
    fn pool_lock_guard_contention_holder_pid_and_release() {
        let tmp = tempdir();
        let g = test_guid(7);
        let lock_path = pool_lock_path(tmp.path(), g);
        let meta_path = meta_json_path(tmp.path(), g);

        // Write sibling meta.json to test best-effort holder_pid lookup on pool.lock contention.
        write_runtime_meta(
            &meta_path,
            &RuntimeMeta {
                pool_guid: g.to_hex(),
                pool_name: "tank".into(),
                pid: 4242,
                boot_id: 99,
                protocol_version: 2,
                started_at_unix: 1000,
            },
        )
        .unwrap();

        // 1. Acquire lock on pool.lock cleanly and verify mode 0600 + dir permissions.
        let guard = PoolLockGuard::acquire(&lock_path).expect("initial lock acquisition");
        assert_eq!(guard.pool_lock_path(), lock_path.as_path());
        let mode_lock = fs::metadata(&lock_path).unwrap().mode() & 0o777;
        assert_eq!(mode_lock, 0o600);
        let run_mode = fs::metadata(tmp.path()).unwrap().mode() & 0o777;
        let pools_mode = fs::metadata(pools_run_dir(tmp.path())).unwrap().mode() & 0o777;
        assert_eq!(run_mode, RUN_DIR_MODE);
        assert_eq!(pools_mode, RUN_DIR_MODE);

        // 2. Second contender on pool.lock fails with PoolLockedError and holder_pid = Some(4242).
        let err = PoolLockGuard::acquire(&lock_path).unwrap_err();
        let locked = err
            .downcast_ref::<PoolLockedError>()
            .expect("expected PoolLockedError");
        assert_eq!(locked.path, lock_path);
        assert_eq!(locked.holder_pid, Some(4242));

        // 3. Releasing allows immediate re-acquisition.
        guard.release();
        let reacquired = PoolLockGuard::acquire(&lock_path).expect("reacquire after release");
        reacquired.release();
    }

    #[test]
    fn by_ferraid_symlink_create_replace_rotate_and_remove() {
        let tmp = tempdir();
        let base = tmp.path().join("by-ferraid");

        // Reject unsafe names.
        assert!(ensure_member_symlink(&base, "../bad", "d0", Path::new("/dev/ublkb0")).is_err());
        assert!(
            ensure_member_symlink(&base, "tank", "bad/name", Path::new("/dev/ublkb0")).is_err()
        );

        let link_d0 = ensure_member_symlink(&base, "tank", "d0", Path::new("/dev/ublkb0")).unwrap();
        let link_d1 = ensure_member_symlink(&base, "tank", "d1", Path::new("/dev/ublkb1")).unwrap();
        assert_eq!(
            fs::read_link(&link_d0).unwrap(),
            PathBuf::from("/dev/ublkb0")
        );
        assert_eq!(
            fs::read_link(&link_d1).unwrap(),
            PathBuf::from("/dev/ublkb1")
        );

        // Atomic overwrite of an existing symlink.
        ensure_member_symlink(&base, "tank", "d0", Path::new("/dev/ublkb9")).unwrap();
        assert_eq!(
            fs::read_link(&link_d0).unwrap(),
            PathBuf::from("/dev/ublkb9")
        );

        // Rotate pool directory tank -> vault.
        let rotated_dir = rotate_pool_symlinks(&base, "tank", "vault").unwrap();
        assert_eq!(rotated_dir, base.join("vault"));
        assert!(!base.join("tank").exists());
        assert_eq!(
            fs::read_link(rotated_dir.join("d0")).unwrap(),
            PathBuf::from("/dev/ublkb9")
        );
        assert_eq!(
            fs::read_link(rotated_dir.join("d1")).unwrap(),
            PathBuf::from("/dev/ublkb1")
        );

        // Remove single member symlink, then remove entire pool symlink dir.
        remove_member_symlink(&base, "vault", "d1").unwrap();
        assert!(fs::symlink_metadata(rotated_dir.join("d1")).is_err());
        assert!(fs::symlink_metadata(rotated_dir.join("d0")).is_ok());

        remove_pool_symlinks(&base, "vault").unwrap();
        assert!(!rotated_dir.exists());
        // Idempotent removal on absent pool.
        remove_pool_symlinks(&base, "vault").unwrap();
        rotate_pool_symlinks(&base, "nonexistent", "other").unwrap();
    }

    #[test]
    fn boot_start_hints_write_consume_and_remove_roundtrip() {
        let tmp = tempdir();
        let g = test_guid(21);
        let p = start_opts_json_path(tmp.path(), g);
        assert_eq!(
            p,
            tmp.path()
                .join(POOLS_SUBDIR)
                .join(g.to_hex())
                .join(START_OPTS_JSON_FILENAME)
        );
        assert_eq!(consume_boot_start_hints(&p).unwrap(), None);

        let hints = BootStartHints {
            allow_degraded: true,
            read_only: true,
            devices: vec![PathBuf::from("/dev/sda"), PathBuf::from("/dev/sdb")],
            scan_dir: Some(PathBuf::from("/tmp/devs")),
            intent_log_dir: Some(PathBuf::from("/mnt/nvme/intents")),
            intent_error_policy: Some(ExternalIntentErrorPolicy::FailClosed),
            host_config_dirs: vec![PathBuf::from("/mnt/usb/pools")],
            by_ferraid_dir: Some(PathBuf::from("/tmp/by-ferraid")),
        };
        assert!(!hints.is_default());
        assert!(BootStartHints::default().is_default());
        write_boot_start_hints(&p, &hints).unwrap();
        let mode = fs::metadata(&p).unwrap().mode() & 0o777;
        assert_eq!(mode, 0o600);

        // Consuming returns hints once and removes the file atomically.
        assert_eq!(consume_boot_start_hints(&p).unwrap(), Some(hints.clone()));
        assert!(!p.exists());
        assert_eq!(consume_boot_start_hints(&p).unwrap(), None);

        // Forward-compatible partial JSON deserializes missing fields as default.
        let legacy_json = br#"{"allow_degraded":true}"#;
        fs::write(&p, legacy_json).unwrap();
        assert_eq!(
            consume_boot_start_hints(&p).unwrap(),
            Some(BootStartHints {
                allow_degraded: true,
                ..Default::default()
            })
        );

        // Write + explicit remove_boot_start_hints is idempotent.
        write_boot_start_hints(&p, &hints).unwrap();
        assert!(p.exists());
        remove_boot_start_hints(&p).unwrap();
        assert!(!p.exists());
        remove_boot_start_hints(&p).unwrap();
    }

    #[test]
    fn concurrent_atomic_write_file() {
        use std::sync::Arc;

        let tmp = tempdir();
        let target = Arc::new(tmp.path().join("ublk.json"));

        let mut threads = Vec::new();
        for t in 0..8usize {
            let p = Arc::clone(&target);
            threads.push(std::thread::spawn(move || {
                for iter in 0..25usize {
                    let body = format!("{{\"t\":{t},\"i\":{iter}}}\n");
                    atomic_write(&p, body.as_bytes(), UBLK_JSON_MODE).unwrap();
                }
            }));
        }
        for th in threads {
            th.join().unwrap();
        }
        let data = fs::read(&*target).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&data).unwrap();
        assert!(v.get("t").is_some());
        let mode = fs::metadata(&*target).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, UBLK_JSON_MODE);

        let leftover: Vec<String> = fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp."))
            .collect();
        assert!(leftover.is_empty(), "leftover temp files: {leftover:?}");
    }

    #[test]
    fn should_chmod_run_dir_skips_shared_system_dirs() {
        assert!(!should_chmod_run_dir(Path::new("")));
        assert!(!should_chmod_run_dir(Path::new("/")));
        assert!(!should_chmod_run_dir(Path::new("/tmp")));
        assert!(!should_chmod_run_dir(Path::new("/var/tmp")));
        assert!(should_chmod_run_dir(Path::new("/run/ferraid")));
        assert!(should_chmod_run_dir(Path::new("/tmp/ferraid-run")));
    }

    #[test]
    fn ensure_member_symlink_uses_unique_seq_and_leaves_no_temp() {
        let tmp = tempdir();
        let before = TMP_SYMLINK_SEQ.load(Ordering::Relaxed);
        let p1 = ensure_member_symlink(tmp.path(), "tank", "d0", Path::new("/dev/ublkb0")).unwrap();
        let p2 = ensure_member_symlink(tmp.path(), "tank", "d0", Path::new("/dev/ublkb1")).unwrap();
        let after = TMP_SYMLINK_SEQ.load(Ordering::Relaxed);
        assert_eq!(p1, p2);
        assert!(after >= before + 2);
        assert_eq!(fs::read_link(&p2).unwrap(), PathBuf::from("/dev/ublkb1"));
        let leftover: Vec<String> = fs::read_dir(tmp.path().join("tank"))
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp."))
            .collect();
        assert!(leftover.is_empty(), "leftover temp symlinks: {leftover:?}");
    }
}
