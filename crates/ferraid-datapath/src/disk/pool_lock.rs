//! Pool exclusivity (`flock` lock ordering), standardized runtime directory
//! schemas (`meta.json`, `ublk.json`), and stable `/dev/disk/by-ferraid`
//! symlink management.

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::{self, File, OpenOptions, Permissions};
use std::io;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, ensure};
use ferraid_core::meta::{Guid, PoolName};
use serde::{Deserialize, Serialize};

use crate::disk::fs_atomic::{
    atomic_write, ensure_dir_mode, ensure_dir_mode_with_group_fallback, fsync_dir, mon_group_gid,
    read_json_opt, remove_file_synced, write_json_atomic,
};

/// Process-local lock serializing atomic read-modify-write updates to
/// per-pool runtime files (`ublk.json`) across vdev startup and online IPC
/// mutations (such as pool renames and membership changes).
static RUNTIME_FILES_LOCK: Mutex<()> = Mutex::new(());

/// Default runtime base directory for pool sockets, locks, and metadata.
pub(crate) const DEFAULT_RUN_DIR: &str = "/run/ferraid";

/// Default base directory for stable `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
pub const DEFAULT_BY_FERRAID_DIR: &str = "/dev/disk/by-ferraid";

/// Environment variable overriding [`DEFAULT_RUN_DIR`].
pub(crate) const FERRAID_RUN_DIR_ENV: &str = "FERRAID_RUN_DIR";

/// Subdirectory under `<run_dir>` containing per-pool runtime directories.
pub(crate) const POOLS_SUBDIR: &str = "pools";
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

/// Ownership marker filename inside `<by-ferraid>/<pool_name>/` holding the
/// lowercase hex GUID of the pool that owns the symlink directory.
pub(crate) const POOL_GUID_MARKER_FILENAME: &str = ".pool_guid";

/// Current schema version for [`UblkRecoveryTable`].
pub const UBLK_TABLE_SCHEMA_VERSION: u32 = 3;

const RUN_DIR_MODE: u32 = 0o755;
const POOL_DIR_MON_MODE: u32 = 0o750;
const POOL_LOCK_MODE: u32 = 0o600;
const META_JSON_MODE: u32 = 0o644;
const UBLK_JSON_MODE: u32 = 0o600;
const POOL_GUID_MARKER_MODE: u32 = 0o644;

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
/// `override_dir` -> `$FERRAID_RUN_DIR` -> `DEFAULT_RUN_DIR`.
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
    #[serde(default)]
    pub config_hash: String,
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

/// Remove `ublk.json` under `RUNTIME_FILES_LOCK` so deletion serializes with
/// concurrent vdev pre-start registration and online `config_hash` updates.
pub(crate) fn remove_ublk_table_locked(path: &Path) -> Result<()> {
    let _serial = RUNTIME_FILES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    remove_ublk_table(path)
}

/// Extract the numeric slot index from a deterministic `data-<N>` label for
/// numeric (non-lexicographic) sorting so `"data-2"` always precedes
/// `"data-10"`.
fn parse_data_slot_index(label: &str) -> Option<u32> {
    label.strip_prefix("data-")?.parse::<u32>().ok()
}

fn sort_ublk_entries_by_numeric_slot(devices: &mut [UblkDeviceEntry]) {
    devices.sort_by(|a, b| {
        let ka = (
            parse_data_slot_index(&a.label).unwrap_or(u32::MAX),
            a.label.as_str(),
        );
        let kb = (
            parse_data_slot_index(&b.label).unwrap_or(u32::MAX),
            b.label.as_str(),
        );
        ka.cmp(&kb)
    });
}

/// How [`upsert_ublk_device_locked`] updates `table.config_hash` when an
/// existing `ublk.json` table for the same `pool_guid` is already present.
#[derive(Debug, Clone)]
pub(crate) enum UblkConfigHashMode {
    /// Boot-time fresh/reattached vdev registration: overwrite `config_hash`
    /// with the adopted boot `ArrayMeta` hash.
    Overwrite(String),
    /// Late-attach registration: preserve any existing `table.config_hash`
    /// (already kept fresh under `config.lock()` by `sync_ublk_config_hash`, so
    /// an earlier `LateAttachRequest` can never regress a newer config commit's
    /// hash), initializing with this hash only when creating a new table.
    PreserveOrInit(String),
}

impl UblkConfigHashMode {
    fn as_str(&self) -> &str {
        match self {
            Self::Overwrite(h) | Self::PreserveOrInit(h) => h,
        }
    }
}

/// Atomically record or update one vdev entry in `ublk.json` under
/// `RUNTIME_FILES_LOCK`, keeping `table.devices` sorted by numeric slot index
/// (`data-0`, `data-2`, `data-10`). Called right after
/// `UblkCtrlBuilder::build()` and strictly BEFORE `UBLK_U_CMD_START_DEV`
/// exposes `/dev/ublkb<dev_id>` so `ferraid internal udev-link` never races
/// with vdev startup.
pub(crate) fn upsert_ublk_device_locked(
    path: &Path,
    pool_guid_hex: &str,
    hash_mode: &UblkConfigHashMode,
    entry: UblkDeviceEntry,
) -> Result<()> {
    let _serial = RUNTIME_FILES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut table = match read_ublk_table(path)? {
        Some(mut t)
            if t.pool_guid == pool_guid_hex && t.schema_version == UBLK_TABLE_SCHEMA_VERSION =>
        {
            if let UblkConfigHashMode::Overwrite(ref h) = *hash_mode {
                t.config_hash = h.clone();
            }
            t
        }
        _ => UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: pool_guid_hex.to_string(),
            config_hash: hash_mode.as_str().to_string(),
            recovery_reissue: true,
            devices: Vec::new(),
        },
    };
    if let Some(existing) = table.devices.iter_mut().find(|d| d.label == entry.label) {
        *existing = entry;
    } else {
        table.devices.push(entry);
    }
    sort_ublk_entries_by_numeric_slot(&mut table.devices);
    write_ublk_table(path, &table)
}

/// Atomically remove a single failed `(label, dev_id)` entry from `ublk.json`
/// under `RUNTIME_FILES_LOCK` when a freshly spawned vdev fails `START_DEV`
/// after `on_pre_start` already recorded it and its kernel device was cleanly
/// deleted.
pub(crate) fn remove_ublk_device_locked(
    path: &Path,
    pool_guid_hex: &str,
    label: &str,
    dev_id: i32,
) -> Result<()> {
    let _serial = RUNTIME_FILES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut table) = read_ublk_table(path)? else {
        return Ok(());
    };
    if table.pool_guid != pool_guid_hex || table.schema_version != UBLK_TABLE_SCHEMA_VERSION {
        return Ok(());
    }
    let before = table.devices.len();
    table
        .devices
        .retain(|d| !(d.label == label && d.dev_id == dev_id));
    if table.devices.len() != before {
        write_ublk_table(path, &table)?;
    }
    Ok(())
}

/// Atomically update `config_hash` in `ublk.json` under `RUNTIME_FILES_LOCK`.
///
/// Returns `Ok(true)` iff `ublk.json` existed for `pool_guid_hex` with matching
/// schema version and a different `config_hash`.
pub fn update_ublk_table_config_hash(
    path: &Path,
    pool_guid_hex: &str,
    config_hash: &str,
) -> Result<bool> {
    let _serial = RUNTIME_FILES_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut table) = read_ublk_table(path)? else {
        return Ok(false);
    };
    if table.pool_guid != pool_guid_hex
        || table.schema_version != UBLK_TABLE_SCHEMA_VERSION
        || table.config_hash == config_hash
    {
        return Ok(false);
    }
    table.config_hash = config_hash.to_string();
    write_ublk_table(path, &table)?;
    Ok(true)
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
    ferraid_core::file_dev::flock_exclusive_nonblocking_udev_tolerant(file)
}

// ---- Stable /dev/disk/by-ferraid/<pool>/<member> symlink helpers ---------

/// Compute `<base_dir>/<pool_name>/<member_name>` after validating both names.
#[cfg(test)]
pub(crate) fn member_symlink_path(
    base_dir: &Path,
    pool_name: &str,
    member_name: &str,
) -> Result<PathBuf> {
    PoolName::parse(pool_name).context("invalid pool name for symlink")?;
    PoolName::parse(member_name).context("invalid member name for symlink")?;
    Ok(base_dir.join(pool_name).join(member_name))
}

static TMP_SYMLINK_SEQ: AtomicU64 = AtomicU64::new(0);

fn read_pool_guid_marker(pool_dir: &Path) -> Result<Option<String>> {
    let path = pool_dir.join(POOL_GUID_MARKER_FILENAME);
    match fs::read_to_string(&path) {
        Ok(contents) => {
            let trimmed = contents.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed.to_ascii_lowercase()))
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("read pool guid marker {}", path.display())),
    }
}

/// Atomically create or replace `<base_dir>/<pool_name>/<member_name>` pointing
/// to `target_bdev` via `symlink(.tmp.<pid>.<seq>) -> rename`, recording and
/// verifying `<base_dir>/<pool_name>/.pool_guid` so another pool sharing the
/// same name cannot overwrite this directory's symlinks.
pub(crate) fn ensure_member_symlink(
    base_dir: &Path,
    pool_name: &str,
    member_name: &str,
    target_bdev: &Path,
    pool_guid: &str,
) -> Result<PathBuf> {
    PoolName::parse(pool_name).context("invalid pool name for symlink")?;
    PoolName::parse(member_name).context("invalid member name for symlink")?;
    let expected_guid = pool_guid.trim().to_ascii_lowercase();
    ensure!(!expected_guid.is_empty(), "pool guid must not be empty");

    let pool_dir = base_dir.join(pool_name);
    let existing_guid = read_pool_guid_marker(&pool_dir)?;
    if let Some(ref owner) = existing_guid
        && owner != &expected_guid
    {
        anyhow::bail!(
            "refusing to overwrite symlink dir {} owned by pool {} (current pool {})",
            pool_dir.display(),
            owner,
            expected_guid
        );
    }

    ensure_dir_mode(&pool_dir, RUN_DIR_MODE)
        .with_context(|| format!("create symlink dir {}", pool_dir.display()))?;

    if existing_guid.is_none() {
        let marker_path = pool_dir.join(POOL_GUID_MARKER_FILENAME);
        atomic_write(
            &marker_path,
            format!("{expected_guid}\n").as_bytes(),
            POOL_GUID_MARKER_MODE,
        )
        .with_context(|| format!("write pool guid marker {}", marker_path.display()))?;
    }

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
pub(crate) fn rotate_pool_symlinks(
    base_dir: &Path,
    old_pool_name: &str,
    new_pool_name: &str,
) -> Result<PathBuf> {
    PoolName::parse(old_pool_name).context("invalid old pool name for symlink rotation")?;
    PoolName::parse(new_pool_name).context("invalid new pool name for symlink rotation")?;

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
pub(crate) fn remove_member_symlink(
    base_dir: &Path,
    pool_name: &str,
    member_name: &str,
) -> Result<()> {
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

/// Remove all member symlinks (and `.pool_guid`) under `<base_dir>/<pool_name>`
/// and remove the `<pool_name>` directory itself, unless `.pool_guid` is present
/// and identifies a different pool.
///
/// Returns `Ok(true)` if the directory was removed (or already absent), or
/// `Ok(false)` if preserved because a different pool owns it.
pub fn remove_pool_symlinks_for_pool(
    base_dir: &Path,
    pool_name: &str,
    pool_guid: &str,
) -> Result<bool> {
    PoolName::parse(pool_name).context("invalid pool name for symlink removal")?;
    let pool_dir = base_dir.join(pool_name);
    let expected = pool_guid.trim().to_ascii_lowercase();
    if let Some(owner) = read_pool_guid_marker(&pool_dir)?
        && owner != expected
    {
        log::warn!(
            "refusing to remove symlink dir {} owned by pool {} (stopping pool {})",
            pool_dir.display(),
            owner,
            expected
        );
        return Ok(false);
    }

    let entries = match fs::read_dir(&pool_dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(true),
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
            Ok(true)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(true),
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

    ensure_dir_mode_with_group_fallback(pool_dir, POOL_DIR_MON_MODE, RUN_DIR_MODE, mon_group_gid())
}

#[cfg(test)]
mod tests {
    use super::*;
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
            config_hash: "aa".repeat(16),
            recovery_reissue: true,
            devices: vec![
                UblkDeviceEntry {
                    label: "data-0".into(),
                    dev_id: 0,
                    size_bytes: 4_000_787_030_016,
                },
                UblkDeviceEntry {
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
        let guid = test_guid(1).to_hex();

        // Reject unsafe names.
        assert!(
            ensure_member_symlink(&base, "../bad", "d0", Path::new("/dev/ublkb0"), &guid).is_err()
        );
        assert!(
            ensure_member_symlink(&base, "tank", "bad/name", Path::new("/dev/ublkb0"), &guid)
                .is_err()
        );

        let link_d0 =
            ensure_member_symlink(&base, "tank", "d0", Path::new("/dev/ublkb0"), &guid).unwrap();
        let link_d1 =
            ensure_member_symlink(&base, "tank", "d1", Path::new("/dev/ublkb1"), &guid).unwrap();
        assert_eq!(
            fs::read_link(&link_d0).unwrap(),
            PathBuf::from("/dev/ublkb0")
        );
        assert_eq!(
            fs::read_link(&link_d1).unwrap(),
            PathBuf::from("/dev/ublkb1")
        );
        assert_eq!(
            read_pool_guid_marker(&base.join("tank"))
                .unwrap()
                .as_deref(),
            Some(guid.as_str())
        );

        // Atomic overwrite of an existing symlink.
        ensure_member_symlink(&base, "tank", "d0", Path::new("/dev/ublkb9"), &guid).unwrap();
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
        assert_eq!(
            read_pool_guid_marker(&rotated_dir).unwrap().as_deref(),
            Some(guid.as_str())
        );

        // Remove single member symlink, then remove entire pool symlink dir.
        remove_member_symlink(&base, "vault", "d1").unwrap();
        assert!(fs::symlink_metadata(rotated_dir.join("d1")).is_err());
        assert!(fs::symlink_metadata(rotated_dir.join("d0")).is_ok());

        assert!(remove_pool_symlinks_for_pool(&base, "vault", &guid).unwrap());
        assert!(!rotated_dir.exists());
        // Idempotent removal on absent pool.
        assert!(remove_pool_symlinks_for_pool(&base, "vault", &guid).unwrap());
        rotate_pool_symlinks(&base, "nonexistent", "other").unwrap();
    }

    #[test]
    fn pool_symlinks_guid_marker_prevents_cross_pool_overwrite_and_removal() {
        let tmp = tempdir();
        let base = tmp.path().join("by-ferraid");
        let guid_a = test_guid(10).to_hex();
        let guid_b = test_guid(20).to_hex();

        let link_a =
            ensure_member_symlink(&base, "shared", "d0", Path::new("/dev/ublkb0"), &guid_a)
                .unwrap();
        assert_eq!(
            read_pool_guid_marker(&base.join("shared"))
                .unwrap()
                .as_deref(),
            Some(guid_a.as_str())
        );

        // Pool B with the same name must not overwrite Pool A's symlink or marker.
        assert!(
            ensure_member_symlink(&base, "shared", "d0", Path::new("/dev/ublkb9"), &guid_b)
                .is_err()
        );
        assert_eq!(
            fs::read_link(&link_a).unwrap(),
            PathBuf::from("/dev/ublkb0")
        );
        assert_eq!(
            read_pool_guid_marker(&base.join("shared"))
                .unwrap()
                .as_deref(),
            Some(guid_a.as_str())
        );

        // Pool B removing "shared" must preserve Pool A's symlink and marker.
        assert!(!remove_pool_symlinks_for_pool(&base, "shared", &guid_b).unwrap());
        assert_eq!(
            fs::read_link(&link_a).unwrap(),
            PathBuf::from("/dev/ublkb0")
        );
        assert_eq!(
            read_pool_guid_marker(&base.join("shared"))
                .unwrap()
                .as_deref(),
            Some(guid_a.as_str())
        );

        // Pool A (case-insensitive GUID match) removes its own directory cleanly.
        assert!(
            remove_pool_symlinks_for_pool(&base, "shared", &guid_a.to_ascii_uppercase()).unwrap()
        );
        assert!(!base.join("shared").exists());
        assert!(remove_pool_symlinks_for_pool(&base, "shared", &guid_a).unwrap());

        // Pre-existing legacy dir without .pool_guid is stamped cleanly on write.
        let legacy_dir = base.join("legacy");
        fs::create_dir_all(&legacy_dir).unwrap();
        ensure_member_symlink(&base, "legacy", "d0", Path::new("/dev/ublkb2"), &guid_b).unwrap();
        assert_eq!(
            read_pool_guid_marker(&legacy_dir).unwrap().as_deref(),
            Some(guid_b.as_str())
        );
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
        let guid = test_guid(1).to_hex();
        let before = TMP_SYMLINK_SEQ.load(Ordering::Relaxed);
        let p1 = ensure_member_symlink(tmp.path(), "tank", "d0", Path::new("/dev/ublkb0"), &guid)
            .unwrap();
        let p2 = ensure_member_symlink(tmp.path(), "tank", "d0", Path::new("/dev/ublkb1"), &guid)
            .unwrap();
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

    #[test]
    fn update_ublk_table_config_hash_updates_noop_missing_and_wrong_pool() {
        let tmp = tempdir();
        let path = tmp.path().join("ublk.json");
        let pool_guid = test_guid(1).to_hex();
        let other_pool = test_guid(2).to_hex();
        let h1 = "aa".repeat(16);
        let h2 = "bb".repeat(16);

        // Missing file -> Ok(false).
        assert!(!update_ublk_table_config_hash(&path, &pool_guid, &h2).unwrap());

        let table = UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: pool_guid.clone(),
            config_hash: h1.clone(),
            recovery_reissue: true,
            devices: vec![UblkDeviceEntry {
                label: "data-0".into(),
                dev_id: 0,
                size_bytes: 16 << 20,
            }],
        };
        write_ublk_table(&path, &table).unwrap();

        // Wrong pool GUID -> Ok(false), hash unchanged.
        assert!(!update_ublk_table_config_hash(&path, &other_pool, &h2).unwrap());
        assert_eq!(read_ublk_table(&path).unwrap().unwrap().config_hash, h1);

        // Matching hash -> Ok(false) no-op.
        assert!(!update_ublk_table_config_hash(&path, &pool_guid, &h1).unwrap());

        // New hash -> Ok(true), preserves devices.
        assert!(update_ublk_table_config_hash(&path, &pool_guid, &h2).unwrap());
        let updated = read_ublk_table(&path).unwrap().unwrap();
        assert_eq!(updated.config_hash, h2);
        assert_eq!(updated.devices, table.devices);

        // Mismatched schema_version -> Ok(false), hash unchanged.
        let mut legacy = updated;
        legacy.schema_version = UBLK_TABLE_SCHEMA_VERSION - 1;
        write_ublk_table(&path, &legacy).unwrap();
        assert!(!update_ublk_table_config_hash(&path, &pool_guid, &h1).unwrap());
        assert_eq!(read_ublk_table(&path).unwrap().unwrap().config_hash, h2);
    }

    #[test]
    fn ublk_device_locked_upsert_sort_and_remove() {
        let tmp = tempdir();
        let path = tmp.path().join("ublk.json");
        let pool_guid = test_guid(1).to_hex();
        let other_pool = test_guid(2).to_hex();
        let h1 = "aa".repeat(16);
        let h2 = "bb".repeat(16);

        // Missing file removal is a no-op.
        remove_ublk_device_locked(&path, &pool_guid, "data-0", 0).unwrap();

        // Upsert out-of-order slots and verify numeric sorting (`data-2` < `data-10`).
        for (label, dev_id) in [("data-10", 10), ("data-2", 2), ("data-0", 0)] {
            upsert_ublk_device_locked(
                &path,
                &pool_guid,
                &UblkConfigHashMode::Overwrite(h1.clone()),
                UblkDeviceEntry {
                    label: label.into(),
                    dev_id,
                    size_bytes: 4096,
                },
            )
            .unwrap();
        }
        // PreserveOrInit preserves existing h1 instead of regressing to h2.
        upsert_ublk_device_locked(
            &path,
            &pool_guid,
            &UblkConfigHashMode::PreserveOrInit(h2.clone()),
            UblkDeviceEntry {
                label: "data-2".into(),
                dev_id: 22,
                size_bytes: 8192,
            },
        )
        .unwrap();
        let tbl = read_ublk_table(&path).unwrap().unwrap();
        assert_eq!(tbl.config_hash, h1);
        assert_eq!(
            tbl.devices
                .iter()
                .map(|d| (d.label.as_str(), d.dev_id))
                .collect::<Vec<_>>(),
            vec![("data-0", 0), ("data-2", 22), ("data-10", 10)]
        );

        // Mismatched pool_guid or dev_id does not remove the entry.
        remove_ublk_device_locked(&path, &other_pool, "data-2", 22).unwrap();
        remove_ublk_device_locked(&path, &pool_guid, "data-2", 2).unwrap();
        assert_eq!(read_ublk_table(&path).unwrap().unwrap().devices.len(), 3);

        // Matching (pool_guid, label, dev_id) removes only that entry.
        remove_ublk_device_locked(&path, &pool_guid, "data-2", 22).unwrap();
        let tbl = read_ublk_table(&path).unwrap().unwrap();
        assert_eq!(
            tbl.devices
                .iter()
                .map(|d| d.label.as_str())
                .collect::<Vec<_>>(),
            vec!["data-0", "data-10"]
        );

        remove_ublk_table_locked(&path).unwrap();
        assert_eq!(read_ublk_table(&path).unwrap(), None);
    }

    #[test]
    fn pool_lock_scan_skips_empty_pool_dirs_and_guid_marker_treats_empty_file_as_none() {
        let tmp = tempdir();

        // Pool dir without meta.json and a stray non-directory file under pools/ are skipped.
        let empty_pool_dir = pools_run_dir(tmp.path()).join(test_guid(30).to_hex());
        fs::create_dir_all(&empty_pool_dir).unwrap();
        fs::write(pools_run_dir(tmp.path()).join("stray.txt"), b"ignored").unwrap();
        assert!(scan_runtime_pools(tmp.path()).unwrap().is_empty());

        // PoolLockedError Display handles both holder_pid = Some and holder_pid = None.
        let without_pid = PoolLockedError {
            path: tmp.path().join("pool.lock"),
            holder_pid: None,
        };
        assert!(!without_pid.to_string().contains("held by pid"));
        let with_pid = PoolLockedError {
            path: tmp.path().join("pool.lock"),
            holder_pid: Some(9876),
        };
        assert!(with_pid.to_string().contains("held by pid 9876"));

        // Empty or whitespace-only `.pool_guid` marker reads as Ok(None) and gets stamped on write.
        let by_ferraid = tmp.path().join("by-ferraid");
        let pool_dir = by_ferraid.join("emptymarker");
        fs::create_dir_all(&pool_dir).unwrap();
        fs::write(pool_dir.join(POOL_GUID_MARKER_FILENAME), "   \n").unwrap();
        assert_eq!(read_pool_guid_marker(&pool_dir).unwrap(), None);

        let guid = test_guid(31).to_hex();
        ensure_member_symlink(
            &by_ferraid,
            "emptymarker",
            "data-0",
            Path::new("/dev/ublkb0"),
            &guid,
        )
        .unwrap();
        assert_eq!(
            read_pool_guid_marker(&pool_dir).unwrap().as_deref(),
            Some(guid.as_str())
        );

        // Empty pool_guid rejected; same-name rotate and absent member removal are no-ops.
        assert!(
            ensure_member_symlink(
                &by_ferraid,
                "emptymarker",
                "data-0",
                Path::new("/dev/ublkb0"),
                "   "
            )
            .is_err()
        );
        assert_eq!(
            rotate_pool_symlinks(&by_ferraid, "emptymarker", "emptymarker").unwrap(),
            pool_dir
        );
        remove_member_symlink(&by_ferraid, "emptymarker", "nonexistent").unwrap();
    }
}
