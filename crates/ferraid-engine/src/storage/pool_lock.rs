//! Pool exclusivity (`flock` lock ordering), standardized runtime directory
//! schemas (`meta.json`, `ublk.json`), stable `/dev/disk/by-ferraid` symlink
//! management, and pure-Rust `sd_notify` client.

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt, symlink};
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::array::ExternalIntentErrorPolicy;
use ferraid_core::meta::Guid;
use serde::{Deserialize, Serialize};

/// Process-local lock serializing atomic read-modify-write updates to
/// per-pool runtime files (`ublk.json`) across vdev startup and online IPC
/// mutations (such as online disk renames).
pub static RUNTIME_FILES_LOCK: Mutex<()> = Mutex::new(());

/// Default runtime base directory for pool sockets, locks, and metadata.
pub const DEFAULT_RUN_DIR: &str = "/run/ferraid";

/// Default base directory for stable `/dev/disk/by-ferraid/<pool>/<member>` symlinks.
pub const DEFAULT_BY_FERRAID_DIR: &str = "/dev/disk/by-ferraid";

/// Environment variable overriding [`DEFAULT_RUN_DIR`].
pub const FERRAID_RUN_DIR_ENV: &str = "FERRAID_RUN_DIR";

/// Environment variable set by `systemd` for `Type=notify` services.
pub const NOTIFY_SOCKET_ENV: &str = "NOTIFY_SOCKET";

/// Subdirectory under `<run_dir>` containing per-pool runtime directories.
pub const POOLS_SUBDIR: &str = "pools";
/// Per-pool control socket filename.
pub const POOL_SOCK_FILENAME: &str = "pool.sock";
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

/// `<run_dir>/pools/<pool_guid_hex>/pool.sock`
pub fn pool_sock_path(run_dir: &Path, pool_guid: Guid) -> PathBuf {
    pool_run_dir(run_dir, pool_guid).join(POOL_SOCK_FILENAME)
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

/// Legacy conventional socket paths (checked alongside `<run_dir>/pools/*/pool.sock`
/// in [`crate::storage::pool_admin::pool_daemon_running_in`]).
pub fn candidate_sockets(pool: &str) -> [PathBuf; 2] {
    [
        PathBuf::from(format!("/run/ferraid/{pool}.sock")),
        PathBuf::from(format!("/tmp/ferraid-{pool}.sock")),
    ]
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
    pub name: String,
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

/// Atomically write `meta.json` (`0644`) via
/// `write(.tmp.<pid>.<seq>) -> fchmod -> sync_data -> rename -> fsync(dir)`.
pub fn write_runtime_meta(path: &Path, meta: &RuntimeMeta) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(meta).context("serialize RuntimeMeta")?;
    bytes.push(b'\n');
    atomic_write_file(path, &bytes, META_JSON_MODE)
        .with_context(|| format!("write runtime meta {}", path.display()))
}

/// Read `meta.json`. Returns `Ok(None)` if the file does not exist.
pub fn read_runtime_meta(path: &Path) -> Result<Option<RuntimeMeta>> {
    let data = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    let meta = serde_json::from_slice(&data)
        .with_context(|| format!("parse RuntimeMeta JSON {}", path.display()))?;
    Ok(Some(meta))
}

/// Remove `meta.json` if present and fsync its parent directory.
pub fn remove_runtime_meta(path: &Path) -> Result<()> {
    remove_file_and_fsync_parent(path)
}

/// Atomically write `ublk.json` (`0600`) via
/// `write(.tmp.<pid>.<seq>) -> fchmod -> sync_data -> rename -> fsync(dir)`.
pub fn write_ublk_table(path: &Path, table: &UblkRecoveryTable) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(table).context("serialize UblkRecoveryTable")?;
    bytes.push(b'\n');
    atomic_write_file(path, &bytes, UBLK_JSON_MODE)
        .with_context(|| format!("write ublk table {}", path.display()))
}

/// Read `ublk.json`. Returns `Ok(None)` if the file does not exist.
pub fn read_ublk_table(path: &Path) -> Result<Option<UblkRecoveryTable>> {
    let data = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    let table = serde_json::from_slice(&data)
        .with_context(|| format!("parse UblkRecoveryTable JSON {}", path.display()))?;
    Ok(Some(table))
}

/// Remove `ublk.json` if present and fsync its parent directory.
pub fn remove_ublk_table(path: &Path) -> Result<()> {
    remove_file_and_fsync_parent(path)
}

/// Serialized external write-intent error policy stored in `start_opts.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BootIntentErrorPolicy {
    DegradeLog,
    FailWrites,
}

impl From<BootIntentErrorPolicy> for ExternalIntentErrorPolicy {
    fn from(p: BootIntentErrorPolicy) -> Self {
        match p {
            BootIntentErrorPolicy::DegradeLog => ExternalIntentErrorPolicy::DegradeIntent,
            BootIntentErrorPolicy::FailWrites => ExternalIntentErrorPolicy::FailClosed,
        }
    }
}

impl From<ExternalIntentErrorPolicy> for BootIntentErrorPolicy {
    fn from(p: ExternalIntentErrorPolicy) -> Self {
        match p {
            ExternalIntentErrorPolicy::DegradeIntent => BootIntentErrorPolicy::DegradeLog,
            ExternalIntentErrorPolicy::FailClosed => BootIntentErrorPolicy::FailWrites,
        }
    }
}

/// One-shot boot start hints written to
/// `<run_dir>/pools/<pool_guid>/start_opts.json` (`0600`) before starting
/// `ferraid@<guid>.service`, and consumed (read + unlinked) by
/// [`crate::control::pool_service::PoolService::run`].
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
    pub no_intent_bitmap: bool,
    #[serde(default)]
    pub intent_error_policy: Option<BootIntentErrorPolicy>,
    #[serde(default)]
    pub config_backups: Vec<PathBuf>,
    #[serde(default)]
    pub by_ferraid_dir: Option<PathBuf>,
    #[serde(default)]
    pub allow_grown_disk: bool,
    #[serde(default)]
    pub accept_fs_change: bool,
    #[serde(default)]
    pub allow_cloned_disk: bool,
}

impl BootStartHints {
    /// True when every forwarded start option is at its default value.
    pub fn is_default(&self) -> bool {
        !self.allow_degraded
            && !self.read_only
            && self.devices.is_empty()
            && self.scan_dir.is_none()
            && self.intent_log_dir.is_none()
            && !self.no_intent_bitmap
            && self.intent_error_policy.is_none()
            && self.config_backups.is_empty()
            && self.by_ferraid_dir.is_none()
            && !self.allow_grown_disk
            && !self.accept_fs_change
            && !self.allow_cloned_disk
    }
}

/// Atomically write `start_opts.json` (`0600`) via
/// `write(.tmp.<pid>.<seq>) -> fchmod -> sync_data -> rename -> fsync(dir)`.
pub fn write_boot_start_hints(path: &Path, hints: &BootStartHints) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(hints).context("serialize BootStartHints")?;
    bytes.push(b'\n');
    atomic_write_file(path, &bytes, START_OPTS_JSON_MODE)
        .with_context(|| format!("write boot start hints {}", path.display()))
}

/// Remove `start_opts.json` if present and fsync its parent directory.
pub fn remove_boot_start_hints(path: &Path) -> Result<()> {
    remove_file_and_fsync_parent(path)
}

/// Atomically consume (read + unlink) `start_opts.json` if present.
/// Returns `Ok(None)` when the file does not exist.
pub fn consume_boot_start_hints(path: &Path) -> Result<Option<BootStartHints>> {
    let data = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    remove_file_and_fsync_parent(path)?;
    let hints = serde_json::from_slice(&data)
        .with_context(|| format!("parse BootStartHints JSON {}", path.display()))?;
    Ok(Some(hints))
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

// ---- Deadlock-free PoolLockGuard -----------------------------------------

/// Structured error returned when `flock(LOCK_EX | LOCK_NB)` encounters
/// contention on `pool.lock` or a member device fd.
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
                "pool or device is already locked: {} (held by pid {pid})",
                self.path.display()
            ),
            None => write!(
                f,
                "pool or device is already locked: {}",
                self.path.display()
            ),
        }
    }
}

impl std::error::Error for PoolLockedError {}

/// Kernel device identity captured via `fstat(2)` / `stat(2)` for a member
/// device or backing file, used to verify post-open identity across the
/// `PoolLockGuard` -> `UringDev::open` `flock` handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemberDevIdentity {
    pub is_block: bool,
    pub st_rdev: u64,
    pub st_dev: u64,
    pub st_ino: u64,
}

impl MemberDevIdentity {
    /// True when `self` and `other` refer to the same underlying block device
    /// (`st_rdev`) or regular file (`(st_dev, st_ino)`).
    pub fn same_target(&self, other: &Self) -> bool {
        if self.is_block || other.is_block {
            self.is_block && other.is_block && self.st_rdev == other.st_rdev
        } else {
            self.st_dev == other.st_dev && self.st_ino == other.st_ino
        }
    }
}

/// Inspect the current underlying [`MemberDevIdentity`] of `path` by opening
/// it read-only and calling `fstat(2)`.
pub fn stat_dev_identity(path: &Path) -> io::Result<MemberDevIdentity> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC)
        .open(path)?;
    let st = fstat_fd(file.as_raw_fd())?;
    Ok(MemberDevIdentity {
        is_block: (st.st_mode & libc::S_IFMT) == libc::S_IFBLK,
        st_rdev: st.st_rdev as u64,
        st_dev: st.st_dev as u64,
        st_ino: st.st_ino as u64,
    })
}

struct PendingMemberLock {
    path: PathBuf,
    file: File,
    identity: MemberDevIdentity,
}

impl PendingMemberLock {
    fn sort_key(&self) -> (bool, u64, u64, u64) {
        (
            self.identity.is_block,
            self.identity.st_rdev,
            self.identity.st_dev,
            self.identity.st_ino,
        )
    }

    fn same_target(&self, other: &Self) -> bool {
        self.identity.same_target(&other.identity)
    }
}

/// RAII guard holding exclusive non-blocking kernel `flock(2)` locks on
/// `pool.lock` (optional) and every target member device in deadlock-free
/// ascending `(is_block, st_rdev, st_dev, st_ino)` order.
///
/// Dropping the guard closes all file descriptors and atomically releases all
/// kernel locks.
#[derive(Debug)]
pub struct PoolLockGuard {
    pool_lock_path: Option<PathBuf>,
    _pool_lock: Option<File>,
    member_paths: Vec<PathBuf>,
    member_identities: Vec<(PathBuf, MemberDevIdentity)>,
    _member_locks: Vec<File>,
}

impl PoolLockGuard {
    /// Acquire `pool.lock` (when `Some`) followed by exclusive `flock` on every
    /// unique underlying target in `member_paths` — plus any kernel child
    /// partitions of whole-disk block devices discovered under
    /// `/sys/dev/block/<maj>:<min>/` — in strictly ascending
    /// `(is_block, st_rdev, st_dev, st_ino)` order.
    ///
    /// Locking a partition (e.g. `/dev/loopNp1`) locks only that partition so
    /// independent pools on sibling partitions do not collide; locking a whole
    /// disk (e.g. `/dev/loopN`) locks both the whole disk and all its child
    /// partitions, colliding cleanly (`EWOULDBLOCK`) with any worker holding a
    /// child partition.
    ///
    /// If any lock fails with `EWOULDBLOCK`, all previously acquired fds are
    /// dropped immediately before returning [`PoolLockedError`].
    pub fn acquire(pool_lock_path: Option<&Path>, member_paths: &[PathBuf]) -> Result<Self> {
        Self::acquire_with_child_resolver(pool_lock_path, member_paths, |_path, st, is_block| {
            if is_block {
                let maj = libc::major(st.st_rdev);
                let min = libc::minor(st.st_rdev);
                discover_child_partition_paths(maj, min)
            } else {
                Vec::new()
            }
        })
    }

    fn acquire_with_child_resolver(
        pool_lock_path: Option<&Path>,
        member_paths: &[PathBuf],
        mut resolve_children: impl FnMut(&Path, &libc::stat, bool) -> Vec<PathBuf>,
    ) -> Result<Self> {
        let mut acquired_pool_lock: Option<File> = None;
        let acquired_pool_lock_path = pool_lock_path.map(Path::to_path_buf);

        // 1. Acquire `pool.lock` first (when requested).
        if let Some(lock_path) = pool_lock_path {
            if let Some(parent) = lock_path.parent()
                && !parent.as_os_str().is_empty()
            {
                ensure_dir_mode(parent, RUN_DIR_MODE)
                    .with_context(|| format!("create pool lock parent {}", parent.display()))?;
            }
            let lock_file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .mode(POOL_LOCK_MODE)
                .custom_flags(libc::O_CLOEXEC)
                .open(lock_path)
                .with_context(|| format!("open pool lock {}", lock_path.display()))?;

            match try_flock_ex_nb(&lock_file) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    let holder_pid = lock_path
                        .parent()
                        .map(|dir| dir.join(META_JSON_FILENAME))
                        .and_then(|meta_path| read_runtime_meta(&meta_path).ok().flatten())
                        .map(|meta| meta.pid);
                    return Err(PoolLockedError {
                        path: lock_path.to_path_buf(),
                        holder_pid,
                    }
                    .into());
                }
                Err(e) => {
                    return Err(e)
                        .with_context(|| format!("flock(LOCK_EX) {}", lock_path.display()));
                }
            }

            // Enforce 0600 only after we own the exclusive lock.
            fchmod_fd(lock_file.as_raw_fd(), POOL_LOCK_MODE)
                .with_context(|| format!("fchmod {}", lock_path.display()))?;
            acquired_pool_lock = Some(lock_file);
        }

        // 2. Open each member target (and child partitions of whole block
        //    devices) read-only, inspect fstat, deduplicate, and sort.
        let mut pending: Vec<PendingMemberLock> = Vec::with_capacity(member_paths.len());
        for path in member_paths {
            let file = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_CLOEXEC)
                .open(path)
                .with_context(|| format!("open member device for lock {}", path.display()))?;
            let st =
                fstat_fd(file.as_raw_fd()).with_context(|| format!("fstat {}", path.display()))?;
            let is_block = (st.st_mode & libc::S_IFMT) == libc::S_IFBLK;
            let child_paths = resolve_children(path, &st, is_block);
            pending.push(PendingMemberLock {
                path: path.clone(),
                file,
                identity: MemberDevIdentity {
                    is_block,
                    st_rdev: st.st_rdev as u64,
                    st_dev: st.st_dev as u64,
                    st_ino: st.st_ino as u64,
                },
            });
            for child_path in child_paths {
                let child_file = match OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_CLOEXEC)
                    .open(&child_path)
                {
                    Ok(f) => f,
                    Err(e)
                        if e.kind() == io::ErrorKind::NotFound
                            || e.raw_os_error() == Some(libc::ENXIO) =>
                    {
                        continue;
                    }
                    Err(e) => {
                        return Err(e).with_context(|| {
                            format!("open child partition for lock {}", child_path.display())
                        });
                    }
                };
                let child_st = fstat_fd(child_file.as_raw_fd())
                    .with_context(|| format!("fstat {}", child_path.display()))?;
                let child_is_block = (child_st.st_mode & libc::S_IFMT) == libc::S_IFBLK;
                pending.push(PendingMemberLock {
                    path: child_path,
                    file: child_file,
                    identity: MemberDevIdentity {
                        is_block: child_is_block,
                        st_rdev: child_st.st_rdev as u64,
                        st_dev: child_st.st_dev as u64,
                        st_ino: child_st.st_ino as u64,
                    },
                });
            }
        }

        pending.sort_by_key(PendingMemberLock::sort_key);
        pending.dedup_by(|b, a| a.same_target(b));

        // 3. Acquire member locks in strictly ascending order; drop all on any contention.
        let mut locked_paths = Vec::with_capacity(pending.len());
        let mut locked_identities = Vec::with_capacity(pending.len());
        let mut locked_files = Vec::with_capacity(pending.len());
        for entry in pending {
            match try_flock_ex_nb(&entry.file) {
                Ok(()) => {
                    locked_identities.push((entry.path.clone(), entry.identity));
                    locked_paths.push(entry.path);
                    locked_files.push(entry.file);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    // Explicit drop releases all already-held locks immediately.
                    drop(locked_files);
                    drop(acquired_pool_lock);
                    return Err(PoolLockedError {
                        path: entry.path,
                        holder_pid: None,
                    }
                    .into());
                }
                Err(e) => {
                    drop(locked_files);
                    drop(acquired_pool_lock);
                    return Err(e)
                        .with_context(|| format!("flock(LOCK_EX) {}", entry.path.display()));
                }
            }
        }

        Ok(Self {
            pool_lock_path: acquired_pool_lock_path,
            _pool_lock: acquired_pool_lock,
            member_paths: locked_paths,
            member_identities: locked_identities,
            _member_locks: locked_files,
        })
    }

    /// Explicitly release all held locks.
    pub fn release(self) {
        drop(self);
    }

    /// Path to `pool.lock` if one was acquired by this guard.
    pub fn pool_lock_path(&self) -> Option<&Path> {
        self.pool_lock_path.as_deref()
    }

    /// Deduplicated member paths currently locked, in acquisition order.
    pub fn locked_member_paths(&self) -> &[PathBuf] {
        &self.member_paths
    }

    /// Deduplicated `(path, fstat identity)` pairs captured on the locked fds.
    pub fn locked_member_identities(&self) -> &[(PathBuf, MemberDevIdentity)] {
        &self.member_identities
    }

    /// Number of unique member targets locked by this guard.
    pub fn locked_member_count(&self) -> usize {
        self._member_locks.len()
    }
}

fn try_flock_ex_nb(file: &File) -> io::Result<()> {
    ferraid_core::file_dev::flock_exclusive_nonblocking_udev_tolerant(file.as_raw_fd())
}

fn fstat_fd(fd: libc::c_int) -> io::Result<libc::stat> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // Safety: `fd` is open and `st` is valid for writes.
    let rc = unsafe { libc::fstat(fd, &mut st) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(st)
}

fn parse_sysfs_maj_min(raw: &str) -> Option<(u32, u32)> {
    let (maj_s, min_s) = raw.trim().split_once(':')?;
    let maj = maj_s.trim().parse::<u32>().ok()?;
    let min = min_s.trim().parse::<u32>().ok()?;
    Some((maj, min))
}

fn read_sysfs_devname(dir: &Path) -> Option<String> {
    let uevent = fs::read_to_string(dir.join("uevent")).ok()?;
    uevent
        .lines()
        .find_map(|line| line.strip_prefix("DEVNAME="))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Discover kernel child partition paths under `<sys_block_root>/<maj>:<min>/`
/// for a whole block device.
///
/// When `<sys_dir>/partition` exists, `(major, minor)` is already a partition
/// and returns an empty `Vec` so independent pools on sibling partitions do not
/// block each other.
fn discover_child_partition_paths_in(
    sys_block_root: &Path,
    dev_root: &Path,
    major: u32,
    minor: u32,
) -> Vec<PathBuf> {
    let sys_dir = sys_block_root.join(format!("{major}:{minor}"));
    if sys_dir.join("partition").exists() {
        return Vec::new();
    }
    let parent_name = read_sysfs_devname(&sys_dir).or_else(|| {
        fs::canonicalize(&sys_dir)
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
    });
    let Ok(entries) = fs::read_dir(&sys_dir) else {
        return Vec::new();
    };

    let mut children = Vec::new();
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() {
            continue;
        }
        let child_dir = entry.path();
        let child_entry_name = entry.file_name().to_string_lossy().into_owned();
        let has_partition_attr = child_dir.join("partition").is_file();
        let dev_attr = fs::read_to_string(child_dir.join("dev"))
            .ok()
            .and_then(|s| parse_sysfs_maj_min(&s));
        let matches_parent_prefix = parent_name.as_deref().is_some_and(|p| {
            let p_sys = p.replace('/', "!");
            child_entry_name.starts_with(&p_sys) && child_entry_name.len() > p_sys.len()
        });

        if !has_partition_attr && !(matches_parent_prefix && dev_attr.is_some()) {
            continue;
        }

        let mut candidates = Vec::with_capacity(3);
        if let Some(devname) = read_sysfs_devname(&child_dir) {
            candidates.push(dev_root.join(devname));
        }
        candidates.push(dev_root.join(child_entry_name.replace('!', "/")));
        if let Some((cmaj, cmin)) = dev_attr {
            candidates.push(dev_root.join("block").join(format!("{cmaj}:{cmin}")));
        }
        if let Some(found) = candidates.into_iter().find(|p| fs::metadata(p).is_ok()) {
            children.push(found);
        }
    }
    children.sort();
    children.dedup();
    children
}

fn discover_child_partition_paths(major: u32, minor: u32) -> Vec<PathBuf> {
    discover_child_partition_paths_in(Path::new("/sys/dev/block"), Path::new("/dev"), major, minor)
}

// ---- Stable /dev/disk/by-ferraid/<pool>/<member> symlink helpers ---------

/// Compute `<base_dir>/<pool_name>/<member_name>` after validating both names.
pub fn member_symlink_path(base_dir: &Path, pool_name: &str, member_name: &str) -> Result<PathBuf> {
    validate_safe_name(pool_name).context("invalid pool name for symlink")?;
    validate_safe_name(member_name).context("invalid member name for symlink")?;
    Ok(base_dir.join(pool_name).join(member_name))
}

/// Atomically create or replace `<base_dir>/<pool_name>/<member_name>` pointing
/// to `target_bdev` via `symlink(.tmp.<pid>) -> rename`.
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
    let tmp_path = pool_dir.join(format!(".{member_name}.tmp.{}", std::process::id()));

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

/// Default-directory wrapper around [`ensure_member_symlink`] using
/// [`DEFAULT_BY_FERRAID_DIR`].
pub fn ensure_default_member_symlink(
    pool_name: &str,
    member_name: &str,
    target_bdev: &Path,
) -> Result<PathBuf> {
    ensure_member_symlink(
        Path::new(DEFAULT_BY_FERRAID_DIR),
        pool_name,
        member_name,
        target_bdev,
    )
}

/// Default-directory wrapper around [`rotate_pool_symlinks`] using
/// [`DEFAULT_BY_FERRAID_DIR`].
pub fn rotate_default_pool_symlinks(old_pool_name: &str, new_pool_name: &str) -> Result<PathBuf> {
    rotate_pool_symlinks(
        Path::new(DEFAULT_BY_FERRAID_DIR),
        old_pool_name,
        new_pool_name,
    )
}

/// Default-directory wrapper around [`remove_member_symlink`] using
/// [`DEFAULT_BY_FERRAID_DIR`].
pub fn remove_default_member_symlink(pool_name: &str, member_name: &str) -> Result<()> {
    remove_member_symlink(Path::new(DEFAULT_BY_FERRAID_DIR), pool_name, member_name)
}

/// Default-directory wrapper around [`remove_pool_symlinks`] using
/// [`DEFAULT_BY_FERRAID_DIR`].
pub fn remove_default_pool_symlinks(pool_name: &str) -> Result<()> {
    remove_pool_symlinks(Path::new(DEFAULT_BY_FERRAID_DIR), pool_name)
}

// ---- Pure-Rust sd_notify client ------------------------------------------

fn sanitize_status_line(status: &str) -> String {
    status
        .chars()
        .map(|c| if matches!(c, '\n' | '\r') { ' ' } else { c })
        .collect()
}

/// Send an arbitrary `sd_notify(3)` state payload to `socket_addr` (filesystem
/// `/...` path or Linux abstract `@...` socket).
///
/// Returns `Ok(false)` silently when `socket_addr` is `None` or empty.
pub fn sd_notify_to(socket_addr: Option<&OsStr>, state: &str) -> Result<bool> {
    let Some(raw_addr) = socket_addr else {
        return Ok(false);
    };
    let addr_bytes = raw_addr.as_bytes();
    if addr_bytes.is_empty() {
        return Ok(false);
    }

    let mut sun: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    sun.sun_family = libc::AF_UNIX as libc::sa_family_t;
    let sun_path_offset = std::mem::offset_of!(libc::sockaddr_un, sun_path);
    let max_path = sun.sun_path.len();

    let addrlen: usize = match addr_bytes[0] {
        b'@' => {
            let name = &addr_bytes[1..];
            ensure!(
                !name.is_empty(),
                "NOTIFY_SOCKET abstract socket name is empty"
            );
            ensure!(
                name.len() < max_path,
                "NOTIFY_SOCKET abstract socket name exceeds sun_path capacity ({} >= {})",
                name.len(),
                max_path
            );
            sun.sun_path[0] = 0;
            for (dst, &src) in sun.sun_path[1..1 + name.len()].iter_mut().zip(name) {
                *dst = src as libc::c_char;
            }
            sun_path_offset + 1 + name.len()
        }
        b'/' => {
            ensure!(
                !addr_bytes.contains(&0),
                "NOTIFY_SOCKET filesystem path contains interior NUL"
            );
            ensure!(
                addr_bytes.len() < max_path,
                "NOTIFY_SOCKET filesystem path exceeds sun_path capacity ({} >= {})",
                addr_bytes.len(),
                max_path
            );
            for (dst, &src) in sun.sun_path[..addr_bytes.len()].iter_mut().zip(addr_bytes) {
                *dst = src as libc::c_char;
            }
            sun.sun_path[addr_bytes.len()] = 0;
            sun_path_offset + addr_bytes.len() + 1
        }
        _ => {
            bail!(
                "invalid NOTIFY_SOCKET {:?}: must start with '/' or '@'",
                raw_addr
            );
        }
    };

    // Safety: standard Linux AF_UNIX SOCK_DGRAM socket creation.
    let raw_fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_DGRAM | libc::SOCK_CLOEXEC, 0) };
    if raw_fd < 0 {
        return Err(io::Error::last_os_error()).context("socket(AF_UNIX, SOCK_DGRAM)");
    }
    // Safety: `raw_fd` is a newly created, valid file descriptor owned by us.
    let sock = unsafe { OwnedFd::from_raw_fd(raw_fd) };

    let payload = state.as_bytes();
    // Safety: `sock` is valid, `payload` and `sun` are valid for the duration of sendto.
    let sent = unsafe {
        libc::sendto(
            sock.as_raw_fd(),
            payload.as_ptr().cast(),
            payload.len(),
            libc::MSG_NOSIGNAL,
            (&sun as *const libc::sockaddr_un).cast(),
            addrlen as libc::socklen_t,
        )
    };
    if sent < 0 {
        return Err(io::Error::last_os_error())
            .with_context(|| format!("sendto NOTIFY_SOCKET {:?}", raw_addr));
    }
    ensure!(
        sent as usize == payload.len(),
        "short sendto on NOTIFY_SOCKET: sent {sent} of {} bytes",
        payload.len()
    );
    Ok(true)
}

/// Send an arbitrary `sd_notify(3)` state payload using `$NOTIFY_SOCKET`.
/// Returns `Ok(false)` silently when `$NOTIFY_SOCKET` is unset.
pub fn sd_notify(state: &str) -> Result<bool> {
    let sock = std::env::var_os(NOTIFY_SOCKET_ENV);
    sd_notify_to(sock.as_deref(), state)
}

/// Notify systemd with `STATUS=<status>`.
pub fn sd_notify_status(status: &str) -> Result<bool> {
    let clean = sanitize_status_line(status);
    sd_notify(&format!("STATUS={clean}"))
}

/// Notify systemd with `READY=1` (and `STATUS=<status>` if non-empty).
pub fn sd_notify_ready(status: &str) -> Result<bool> {
    if status.is_empty() {
        sd_notify("READY=1")
    } else {
        let clean = sanitize_status_line(status);
        sd_notify(&format!("READY=1\nSTATUS={clean}"))
    }
}

/// Notify systemd with `WATCHDOG=1`.
pub fn sd_notify_watchdog() -> Result<bool> {
    sd_notify("WATCHDOG=1")
}

/// Notify systemd with `STOPPING=1` (and `STATUS=<status>` if non-empty).
pub fn sd_notify_stopping(status: &str) -> Result<bool> {
    if status.is_empty() {
        sd_notify("STOPPING=1")
    } else {
        let clean = sanitize_status_line(status);
        sd_notify(&format!("STOPPING=1\nSTATUS={clean}"))
    }
}

// ---- Low-level POSIX atomic file & directory helpers ---------------------

fn ensure_dir_mode(dir: &Path, mode: u32) -> io::Result<()> {
    let existed = dir.exists();
    fs::create_dir_all(dir)?;
    fs::set_permissions(dir, fs::Permissions::from_mode(mode))?;
    if !existed {
        best_effort_fsync_dir(dir);
        if let Some(parent) = dir.parent()
            && !parent.as_os_str().is_empty()
        {
            best_effort_fsync_dir(parent);
        }
    }
    Ok(())
}

fn fchmod_fd(fd: libc::c_int, mode: u32) -> io::Result<()> {
    // Safety: `fd` is a valid open file descriptor.
    if unsafe { libc::fchmod(fd, mode as libc::mode_t) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn fsync_dir(dir: &Path) -> io::Result<()> {
    let f = File::open(dir)?;
    f.sync_all()
}

fn best_effort_fsync_dir(dir: &Path) {
    let _ = fsync_dir(dir);
}

fn atomic_write_file(path: &Path, bytes: &[u8], mode: u32) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow::anyhow!("path has no parent directory: {}", path.display()))?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow::anyhow!("invalid filename: {}", path.display()))?;

    ensure_dir_mode(parent, RUN_DIR_MODE)
        .with_context(|| format!("create parent dir {}", parent.display()))?;

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let write_res: io::Result<()> = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(mode)
            .custom_flags(libc::O_CLOEXEC)
            .open(&tmp_path)?;
        // Explicit fchmod overrides any restrictive process umask.
        fchmod_fd(file.as_raw_fd(), mode)?;
        file.write_all(bytes)?;
        file.sync_data()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e).with_context(|| format!("write temp file {}", tmp_path.display()));
    }

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e)
            .with_context(|| format!("rename {} -> {}", tmp_path.display(), path.display()));
    }

    fsync_dir(parent).with_context(|| format!("fsync dir {}", parent.display()))?;
    Ok(())
}

fn remove_file_and_fsync_parent(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                best_effort_fsync_dir(parent);
            }
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("remove {}", path.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::net::UnixDatagram;
    use std::time::Duration;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "ferraid_pl_{}_{}_{tag}",
                std::process::id(),
                id
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn test_guid(seed: u8) -> Guid {
        let mut b = [0u8; 32];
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
            pool_sock_path(run, g),
            PathBuf::from(format!("/run/ferraid/pools/{hex}/pool.sock"))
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
        let tmp = TmpDir::new("schemas");
        let g1 = test_guid(1);
        let g2 = test_guid(2);

        // Missing files return Ok(None) and empty scan.
        assert_eq!(
            read_runtime_meta(&meta_json_path(&tmp.path, g1)).unwrap(),
            None
        );
        assert_eq!(
            read_ublk_table(&ublk_json_path(&tmp.path, g1)).unwrap(),
            None
        );
        assert!(scan_runtime_pools(&tmp.path).unwrap().is_empty());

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

        let m1_path = meta_json_path(&tmp.path, g1);
        write_runtime_meta(&m1_path, &m1).unwrap();
        write_runtime_meta(&meta_json_path(&tmp.path, g2), &m2).unwrap();

        assert_eq!(read_runtime_meta(&m1_path).unwrap(), Some(m1.clone()));
        let mode_meta = fs::metadata(&m1_path).unwrap().mode() & 0o777;
        assert_eq!(mode_meta, 0o644);

        // Write a corrupt sibling pool dir and verify scan skips it without failing.
        let bad_dir = pools_run_dir(&tmp.path).join("zzzz_corrupt");
        fs::create_dir_all(&bad_dir).unwrap();
        fs::write(bad_dir.join(META_JSON_FILENAME), b"{ not json").unwrap();

        let scanned = scan_runtime_pools(&tmp.path).unwrap();
        assert_eq!(scanned.len(), 2);
        let names: Vec<&str> = scanned.iter().map(|(_, m)| m.pool_name.as_str()).collect();
        assert!(names.contains(&"tank"));
        assert!(names.contains(&"media"));

        // UblkRecoveryTable atomic write, mode 0600, overwrite, and remove.
        let ublk_path = ublk_json_path(&tmp.path, g1);
        let table = UblkRecoveryTable {
            schema_version: UBLK_TABLE_SCHEMA_VERSION,
            pool_guid: g1.to_hex(),
            recovery_reissue: true,
            devices: vec![
                UblkDeviceEntry {
                    member_guid: test_guid(10).to_hex(),
                    name: "d0".into(),
                    dev_id: 0,
                    size_bytes: 4_000_787_030_016,
                },
                UblkDeviceEntry {
                    member_guid: test_guid(11).to_hex(),
                    name: "d1".into(),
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
    fn pool_lock_guard_contention_holder_pid_dedup_and_rollback_on_failure() {
        let tmp = TmpDir::new("locks");
        let g = test_guid(7);
        let lock_path = pool_lock_path(&tmp.path, g);
        let meta_path = meta_json_path(&tmp.path, g);

        let d0 = tmp.path.join("d0.img");
        let d1 = tmp.path.join("d1.img");
        let d2 = tmp.path.join("d2.img");
        fs::write(&d0, b"disk0").unwrap();
        fs::write(&d1, b"disk1").unwrap();
        fs::write(&d2, b"disk2").unwrap();

        // Symlink alias to d0 must deduplicate cleanly without self-deadlocking.
        let d0_alias = tmp.path.join("d0_alias.img");
        symlink(&d0, &d0_alias).unwrap();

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

        // 1. Acquire lock on pool.lock + d2, d0, d0_alias (duplicate alias + unsorted order).
        let guard = PoolLockGuard::acquire(
            Some(&lock_path),
            &[d2.clone(), d0.clone(), d0_alias.clone()],
        )
        .expect("initial lock acquisition");
        assert_eq!(guard.locked_member_count(), 2);
        assert_eq!(guard.pool_lock_path(), Some(lock_path.as_path()));
        let mode_lock = fs::metadata(&lock_path).unwrap().mode() & 0o777;
        assert_eq!(mode_lock, 0o600);

        // 2. Second contender on pool.lock fails with PoolLockedError and holder_pid = Some(4242).
        let err = PoolLockGuard::acquire(Some(&lock_path), std::slice::from_ref(&d1)).unwrap_err();
        let locked = err
            .downcast_ref::<PoolLockedError>()
            .expect("expected PoolLockedError");
        assert_eq!(locked.path, lock_path);
        assert_eq!(locked.holder_pid, Some(4242));

        // 3. Alternate run-dir contender (None pool_lock_path) touching d0 fails on member flock!
        let err_alt = PoolLockGuard::acquire(None, &[d1.clone(), d0_alias.clone()]).unwrap_err();
        let locked_alt = err_alt
            .downcast_ref::<PoolLockedError>()
            .expect("expected PoolLockedError on member");
        assert_eq!(locked_alt.holder_pid, None);

        // Release first guard and test partial-acquisition rollback on sorted member failure.
        guard.release();

        // Sort d0, d1, d2 by (st_dev, st_ino) to pick the strictly highest-sorted disk.
        let mut by_ino: Vec<(u64, u64, PathBuf)> = [&d0, &d1, &d2]
            .into_iter()
            .map(|p| {
                let m = fs::metadata(p).unwrap();
                (m.dev(), m.ino(), p.clone())
            })
            .collect();
        by_ino.sort();
        let lowest = by_ino[0].2.clone();
        let highest = by_ino[2].2.clone();

        // Hold an external lock ONLY on `highest`.
        let holder = PoolLockGuard::acquire(None, std::slice::from_ref(&highest)).unwrap();

        // Attempt to acquire `pool.lock` + `[highest, lowest]`:
        // `pool.lock` succeeds, `lowest` sorts first and succeeds, then `highest` fails with EWOULDBLOCK.
        let err_rollback =
            PoolLockGuard::acquire(Some(&lock_path), &[highest.clone(), lowest.clone()])
                .unwrap_err();
        let locked_rb = err_rollback
            .downcast_ref::<PoolLockedError>()
            .expect("expected PoolLockedError on highest");
        assert_eq!(locked_rb.path, highest);

        // Verify rollback: BOTH `pool.lock` AND `lowest` must be unlocked immediately!
        let verify_released =
            PoolLockGuard::acquire(Some(&lock_path), std::slice::from_ref(&lowest))
                .expect("pool.lock and lowest must have been released on partial lock failure");
        verify_released.release();
        holder.release();

        // Empty acquisition (no pool.lock, no members) succeeds cleanly.
        let empty = PoolLockGuard::acquire(None, &[]).unwrap();
        assert_eq!(empty.locked_member_count(), 0);
        assert_eq!(empty.pool_lock_path(), None);
        assert!(empty.locked_member_paths().is_empty());
        empty.release();
    }

    #[test]
    fn by_ferraid_symlink_create_replace_rotate_and_remove() {
        let tmp = TmpDir::new("symlinks");
        let base = tmp.path.join("by-ferraid");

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
    fn sd_notify_unset_filesystem_socket_and_abstract_socket() {
        let _guard = ENV_LOCK.lock().unwrap();

        // 1. Unset NOTIFY_SOCKET returns Ok(false) silently.
        // Safety: serialized by ENV_LOCK across all tests in this module.
        unsafe { std::env::remove_var(NOTIFY_SOCKET_ENV) };
        assert!(!sd_notify_status("recovering").unwrap());
        assert!(!sd_notify_ready("online").unwrap());
        assert!(!sd_notify_watchdog().unwrap());
        assert!(!sd_notify_stopping("draining").unwrap());

        // 2. Filesystem UnixDatagram socket via $NOTIFY_SOCKET.
        let tmp = TmpDir::new("sdnotify");
        let sock_path = tmp.path.join("notify.sock");
        let server = UnixDatagram::bind(&sock_path).unwrap();
        server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        unsafe { std::env::set_var(NOTIFY_SOCKET_ENV, &sock_path) };
        let recv_msg = |srv: &UnixDatagram| -> String {
            let mut buf = [0u8; 256];
            let n = srv.recv(&mut buf).unwrap();
            String::from_utf8(buf[..n].to_vec()).unwrap()
        };

        assert!(sd_notify_status("recovering\n1/4").unwrap());
        assert_eq!(recv_msg(&server), "STATUS=recovering 1/4");

        assert!(sd_notify_ready("pool tank online").unwrap());
        assert_eq!(recv_msg(&server), "READY=1\nSTATUS=pool tank online");

        assert!(sd_notify_ready("").unwrap());
        assert_eq!(recv_msg(&server), "READY=1");

        assert!(sd_notify_watchdog().unwrap());
        assert_eq!(recv_msg(&server), "WATCHDOG=1");

        assert!(sd_notify_stopping("draining ublk").unwrap());
        assert_eq!(recv_msg(&server), "STOPPING=1\nSTATUS=draining ublk");

        assert!(sd_notify_stopping("").unwrap());
        assert_eq!(recv_msg(&server), "STOPPING=1");

        // 3. Linux abstract namespace socket (@...).
        use std::os::linux::net::SocketAddrExt;
        let abstract_name = format!("ferraid-test-notify-{}", std::process::id());
        let abs_addr =
            std::os::unix::net::SocketAddr::from_abstract_name(abstract_name.as_bytes()).unwrap();
        let abs_server = UnixDatagram::bind_addr(&abs_addr).unwrap();
        abs_server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        let env_abstract = format!("@{abstract_name}");
        unsafe { std::env::set_var(NOTIFY_SOCKET_ENV, &env_abstract) };
        assert!(sd_notify_ready("abstract ok").unwrap());
        assert_eq!(recv_msg(&abs_server), "READY=1\nSTATUS=abstract ok");

        // 4. Malformed NOTIFY_SOCKET fails cleanly.
        unsafe { std::env::set_var(NOTIFY_SOCKET_ENV, "relative/bad.sock") };
        assert!(sd_notify_watchdog().is_err());

        unsafe { std::env::remove_var(NOTIFY_SOCKET_ENV) };
    }

    #[test]
    fn boot_start_hints_write_consume_and_remove_roundtrip() {
        let tmp = TmpDir::new("start_opts");
        let g = test_guid(21);
        let p = start_opts_json_path(&tmp.path, g);
        assert_eq!(
            p,
            tmp.path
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
            no_intent_bitmap: true,
            intent_error_policy: Some(BootIntentErrorPolicy::FailWrites),
            config_backups: vec![PathBuf::from("/mnt/usb/backup.json")],
            by_ferraid_dir: Some(PathBuf::from("/tmp/by-ferraid")),
            allow_grown_disk: true,
            accept_fs_change: true,
            allow_cloned_disk: true,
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
    fn sysfs_child_partition_discovery_and_whole_disk_vs_partition_lock_aliasing() {
        let tmp = TmpDir::new("sysfs_parts");
        let sys_block = tmp.path.join("sys_dev_block");
        let dev_root = tmp.path.join("dev");
        fs::create_dir_all(sys_block.join("7:0/loop0p1")).unwrap();
        fs::create_dir_all(sys_block.join("7:0/loop0p2")).unwrap();
        fs::create_dir_all(sys_block.join("7:0/loop0p3")).unwrap();
        fs::create_dir_all(sys_block.join("7:0/holders")).unwrap();
        fs::create_dir_all(sys_block.join("7:0/queue")).unwrap();
        fs::create_dir_all(sys_block.join("259:0")).unwrap();
        fs::create_dir_all(dev_root.join("block")).unwrap();

        // Whole disk 7:0 (`loop0`) with 3 child partitions:
        // - loop0p1 via uevent DEVNAME + partition file
        // - loop0p2 via sysfs dir name + dev file (no partition file, matches prefix)
        // - loop0p3 fallback via /dev/block/259:2 (no /dev/loop0p3 node)
        fs::write(
            sys_block.join("7:0/uevent"),
            "DEVNAME=loop0\nDEVTYPE=disk\n",
        )
        .unwrap();
        fs::write(sys_block.join("7:0/loop0p1/partition"), "1\n").unwrap();
        fs::write(sys_block.join("7:0/loop0p1/dev"), "259:0\n").unwrap();
        fs::write(
            sys_block.join("7:0/loop0p1/uevent"),
            "DEVNAME=loop0p1\nDEVTYPE=partition\n",
        )
        .unwrap();
        fs::write(sys_block.join("7:0/loop0p2/dev"), "259:1\n").unwrap();
        fs::write(sys_block.join("7:0/loop0p3/partition"), "3\n").unwrap();
        fs::write(sys_block.join("7:0/loop0p3/dev"), "259:2\n").unwrap();

        // Partition 259:0 itself has a `partition` attribute -> must yield no children.
        fs::write(sys_block.join("259:0/partition"), "1\n").unwrap();

        let dev_loop0 = dev_root.join("loop0");
        let dev_p1 = dev_root.join("loop0p1");
        let dev_p2 = dev_root.join("loop0p2");
        let dev_p3_blk = dev_root.join("block/259:2");
        for p in [&dev_loop0, &dev_p1, &dev_p2, &dev_p3_blk] {
            fs::write(p, b"img").unwrap();
        }

        let found_whole = discover_child_partition_paths_in(&sys_block, &dev_root, 7, 0);
        assert_eq!(
            found_whole,
            vec![dev_p3_blk.clone(), dev_p1.clone(), dev_p2.clone()]
        );
        assert!(
            discover_child_partition_paths_in(&sys_block, &dev_root, 259, 0).is_empty(),
            "locking a partition must not expand into sibling partitions or parent"
        );

        // Simulated partition vs whole-disk locking with child resolver:
        let resolver = |path: &Path, _st: &libc::stat, _is_blk: bool| -> Vec<PathBuf> {
            if path == dev_loop0 {
                vec![dev_p1.clone(), dev_p2.clone()]
            } else {
                Vec::new()
            }
        };

        // Independent pools on sibling partitions p1 & p2 succeed concurrently.
        let g_p1 = PoolLockGuard::acquire_with_child_resolver(
            None,
            std::slice::from_ref(&dev_p1),
            resolver,
        )
        .unwrap();
        let g_p2 = PoolLockGuard::acquire_with_child_resolver(
            None,
            std::slice::from_ref(&dev_p2),
            resolver,
        )
        .unwrap();
        assert_eq!(g_p1.locked_member_count(), 1);
        assert_eq!(g_p2.locked_member_count(), 1);

        // Whole-disk opener MUST collide with held child partition p1/p2 -> PoolLockedError
        // and roll back `dev_loop0` cleanly!
        let err = PoolLockGuard::acquire_with_child_resolver(
            None,
            std::slice::from_ref(&dev_loop0),
            resolver,
        )
        .unwrap_err();
        let locked = err
            .downcast_ref::<PoolLockedError>()
            .expect("whole-disk lock must fail with PoolLockedError when child partition is held");
        assert!(
            locked.path == dev_p1 || locked.path == dev_p2,
            "expected contention on child partition, got {}",
            locked.path.display()
        );

        // Confirm rollback: whole-disk inode itself is NOT leaked locked.
        let g_raw_only = PoolLockGuard::acquire(None, std::slice::from_ref(&dev_loop0)).unwrap();
        g_raw_only.release();

        g_p1.release();
        g_p2.release();

        // Passing whole disk + explicit child partition deduplicates cleanly
        // without self-deadlock and locks all 3 unique targets.
        let g_both = PoolLockGuard::acquire_with_child_resolver(
            None,
            &[dev_loop0.clone(), dev_p1.clone()],
            resolver,
        )
        .unwrap();
        assert_eq!(g_both.locked_member_count(), 3);
        g_both.release();
    }

    #[test]
    fn concurrent_atomic_write_file_and_member_identity_checks() {
        use std::sync::Arc;

        let tmp = TmpDir::new("concurrent_write");
        let target = Arc::new(tmp.path.join("ublk.json"));

        let mut threads = Vec::new();
        for t in 0..8usize {
            let p = Arc::clone(&target);
            threads.push(std::thread::spawn(move || {
                for iter in 0..25usize {
                    let body = format!("{{\"t\":{t},\"i\":{iter}}}\n");
                    atomic_write_file(&p, body.as_bytes(), UBLK_JSON_MODE).unwrap();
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

        let leftover: Vec<String> = fs::read_dir(&tmp.path)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp."))
            .collect();
        assert!(leftover.is_empty(), "leftover temp files: {leftover:?}");

        // MemberDevIdentity matches same file and rejects swapped inode.
        let f1 = tmp.path.join("disk.img");
        fs::write(&f1, b"v1").unwrap();
        let guard = PoolLockGuard::acquire(None, std::slice::from_ref(&f1)).unwrap();
        let ids = guard.locked_member_identities().to_vec();
        assert_eq!(ids.len(), 1);
        assert!(stat_dev_identity(&f1).unwrap().same_target(&ids[0].1));
        guard.release();

        // Replace `f1` via atomic rename from a distinct inode.
        let f2 = tmp.path.join("disk_new.img");
        fs::write(&f2, b"v2").unwrap();
        fs::rename(&f2, &f1).unwrap();
        assert!(!stat_dev_identity(&f1).unwrap().same_target(&ids[0].1));
    }
}
