//! Shared atomic POSIX file/directory helpers, JSON persistence helpers,
//! and zero-`unsafe` `/etc/group` GID lookup.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt, fchown};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde::de::DeserializeOwned;

/// Unprivileged monitoring group granted read-only access (`mon.sock` / host
/// config snapshots).
pub const MON_GROUP_NAME: &str = "ferraid-mon";

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static MON_GID_CACHE: OnceLock<Option<u32>> = OnceLock::new();

/// Ensure `path` exists (creating missing ancestors) and has POSIX permission
/// bits `mode` (best-effort `fsync` when newly created).
pub(crate) fn ensure_dir_mode(path: &Path, mode: u32) -> Result<()> {
    ensure_dir_mode_with_group(path, mode, None)
}

/// Like [`ensure_dir_mode`], additionally attempting best-effort `chgrp` to
/// `group_gid` when `Some`. Failures to `chgrp` (e.g. in unprivileged tests)
/// are ignored with a debug log.
pub(crate) fn ensure_dir_mode_with_group(
    path: &Path,
    mode: u32,
    group_gid: Option<u32>,
) -> Result<()> {
    ensure_dir_mode_with_group_fallback(path, mode, mode, group_gid)
}

/// Result of atomically ensuring a regular file and its parent directories via
/// `mkdir` and `O_CREAT | O_EXCL` (zero TOCTOU `.exists()` probes).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EnsureFileResult {
    /// `true` iff this call atomically created the file via `O_CREAT | O_EXCL`.
    pub created: bool,
    /// Ancestor directories newly created by this call, ordered outermost-first.
    pub created_dirs: Vec<PathBuf>,
}

/// RAII rollback guard for newly created host files and directories.
///
/// Unless [`disarm`](Self::disarm)ed (or converted via
/// `into_ensure_result`), dropping this guard
/// removes every tracked file and then every tracked directory in reverse
/// creation order (best-effort, never unlinking pre-existing files).
#[derive(Debug, Default)]
pub struct CreatedPathsGuard {
    files: Vec<PathBuf>,
    dirs: Vec<PathBuf>,
    armed: bool,
}

impl CreatedPathsGuard {
    pub fn new() -> Self {
        Self {
            files: Vec::new(),
            dirs: Vec::new(),
            armed: true,
        }
    }

    pub fn push_file(&mut self, path: PathBuf) {
        self.files.push(path);
    }

    pub fn push_dirs(&mut self, dirs: impl IntoIterator<Item = PathBuf>) {
        self.dirs.extend(dirs);
    }

    pub fn record(&mut self, path: &Path, res: EnsureFileResult) {
        if res.created {
            self.files.push(path.to_path_buf());
        }
        self.dirs.extend(res.created_dirs);
    }

    pub fn absorb(&mut self, mut other: Self) {
        other.armed = false;
        self.files.append(&mut other.files);
        self.dirs.append(&mut other.dirs);
    }

    pub fn disarm(&mut self) {
        self.armed = false;
    }

    fn into_ensure_result(mut self, created: bool) -> EnsureFileResult {
        self.armed = false;
        EnsureFileResult {
            created,
            created_dirs: std::mem::take(&mut self.dirs),
        }
    }
}

impl Drop for CreatedPathsGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        for f in self.files.drain(..).rev() {
            let _ = fs::remove_file(f);
        }
        for d in self.dirs.drain(..).rev() {
            let _ = fs::remove_dir(d);
        }
    }
}

/// Race-free recursive directory creation recording ONLY the exact directories
/// whose `mkdir(2)` succeeded for this caller (outermost-first).
fn create_dir_all_tracking(path: &Path, created_dirs: &mut Vec<PathBuf>) -> io::Result<()> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    match fs::create_dir(path) {
        Ok(()) => {
            created_dirs.push(path.to_path_buf());
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            if path.is_dir() {
                Ok(())
            } else {
                Err(e)
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) else {
                return Err(e);
            };
            create_dir_all_tracking(parent, created_dirs)?;
            match fs::create_dir(path) {
                Ok(()) => {
                    created_dirs.push(path.to_path_buf());
                    Ok(())
                }
                Err(e2) if e2.kind() == io::ErrorKind::AlreadyExists && path.is_dir() => Ok(()),
                Err(e2) => Err(e2),
            }
        }
        Err(e) => Err(e),
    }
}

/// Like [`ensure_dir_mode_with_group`], applying `group_mode` when `chgrp` to
/// `group_gid` succeeds and `fallback_mode` otherwise (e.g. `0o750` when the
/// monitoring group is applied vs `0o700` when absent or unprivileged).
pub(crate) fn ensure_dir_mode_with_group_fallback(
    path: &Path,
    group_mode: u32,
    fallback_mode: u32,
    group_gid: Option<u32>,
) -> Result<()> {
    ensure_dir_mode_with_group_fallback_tracking(path, group_mode, fallback_mode, group_gid)
        .map(|_| ())
}

fn ensure_dir_mode_with_group_fallback_tracking(
    path: &Path,
    group_mode: u32,
    fallback_mode: u32,
    group_gid: Option<u32>,
) -> Result<Vec<PathBuf>> {
    let mut guard = CreatedPathsGuard::new();
    create_dir_all_tracking(path, &mut guard.dirs)
        .with_context(|| format!("create dir {}", path.display()))?;
    let dir_file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
        .open(path)
        .with_context(|| format!("open dir {}", path.display()))?;
    let gid_applied = group_gid.is_some_and(|gid| match fchown(&dir_file, None, Some(gid)) {
        Ok(()) => true,
        Err(e) => {
            log::debug!(
                "best-effort chgrp {} to gid {gid} failed: {e}",
                path.display()
            );
            false
        }
    });
    let mode = if gid_applied {
        group_mode
    } else {
        fallback_mode
    };
    dir_file
        .set_permissions(fs::Permissions::from_mode(mode))
        .with_context(|| format!("chmod {:04o} dir {}", mode, path.display()))?;
    if !guard.dirs.is_empty() {
        let _ = dir_file.sync_all();
        for d in guard.dirs.iter().rev() {
            if let Some(parent) = d.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = fsync_dir(parent);
            }
        }
    }
    guard.disarm();
    Ok(std::mem::take(&mut guard.dirs))
}

/// Required regular-file length policy for [`ensure_sized_regular_file`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegularFileSize {
    /// Set file length to the exact byte count (e.g. 128 KiB `config.img`).
    Exact(u64),
    /// Grow file to at least `min_len` bytes without truncating larger files
    /// (e.g. host `intent_*.img`).
    AtLeast(u64),
}

static ZERO_FILL_CHUNK: [u8; 64 * 1024] = [0u8; 64 * 1024];

fn fallback_zero_extend(file: &File, cur_len: u64, alloc_len: u64) -> io::Result<()> {
    if cur_len >= alloc_len {
        return Ok(());
    }
    // Do NOT call `set_len(alloc_len)` before writing: if `write_all_at` hits
    // `ENOSPC` mid-way, keeping the file length at the last written byte lets
    // a subsequent retry resume filling the remaining tail instead of seeing
    // `cur_len == alloc_len` with unallocated sparse holes.
    let mut off = cur_len;
    while off < alloc_len {
        let chunk = ((alloc_len - off) as usize).min(ZERO_FILL_CHUNK.len());
        file.write_all_at(&ZERO_FILL_CHUNK[..chunk], off)?;
        off += chunk as u64;
    }
    Ok(())
}

/// Preallocate real extents for `[0..alloc_len)` via Linux `fallocate(mode = 0)`,
/// retrying `EINTR` and falling back to zero-filling strictly `[cur_len..alloc_len)`
/// only on `EOPNOTSUPP` / `ENOSYS`. Any other error (including `ENOSPC`)
/// propagates immediately.
fn fallocate_full(file: &File, cur_len: u64, alloc_len: u64) -> io::Result<()> {
    let len = libc::off_t::try_from(alloc_len).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("preallocation size {alloc_len} exceeds off_t::MAX"),
        )
    })?;
    loop {
        // SAFETY: `file` owns a valid writable fd; Linux `fallocate` with
        // `mode = 0` allocates holes across `[0, len)` without overwriting
        // existing written bytes.
        let rc = unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, len) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(libc::EOPNOTSUPP | libc::ENOSYS) => {
                return fallback_zero_extend(file, cur_len, alloc_len);
            }
            _ => return Err(err),
        }
    }
}

/// Ensure a regular file at `path` exists (creating parent directories with
/// `dir_mode` and optional `dir_group_gid`), apply optional `file_group_gid`
/// and `file_mode` via open-fd `fchown`/`fchmod`, enforce `size`, preallocate
/// backing extents so later in-place writes cannot fail with `ENOSPC`, and
/// durably `sync_all` + `fsync_dir(parent)` whenever created, resized, or
/// healed from a sparse allocation.
///
/// Opens newly created files with `O_CREAT | O_EXCL | O_CLOEXEC` (mode `0600`)
/// and existing files with `O_CLOEXEC` (plus `O_NOFOLLOW` when `nofollow` is
/// `true`).
pub(crate) fn ensure_sized_regular_file(
    path: &Path,
    size: RegularFileSize,
    file_mode: u32,
    dir_mode: u32,
    dir_group_gid: Option<u32>,
    file_group_gid: Option<u32>,
    nofollow: bool,
) -> Result<EnsureFileResult> {
    // Declared BEFORE `file` so any post-`create_dir` / post-`create_new` error
    // closes the file descriptor first and rolls back ONLY what this call created.
    let mut guard = CreatedPathsGuard::new();
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(parent) = parent {
        let created_dirs =
            ensure_dir_mode_with_group_fallback_tracking(parent, dir_mode, dir_mode, dir_group_gid)
                .with_context(|| format!("create parent dir {}", parent.display()))?;
        guard.push_dirs(created_dirs);
    }

    let (file, created) = match OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_CLOEXEC)
        .open(path)
    {
        Ok(f) => {
            guard.push_file(path.to_path_buf());
            (f, true)
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            let existing_flags = libc::O_CLOEXEC | if nofollow { libc::O_NOFOLLOW } else { 0 };
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(existing_flags)
                .open(path)
                .with_context(|| format!("open existing {}", path.display()))?;
            (f, false)
        }
        Err(e) => return Err(e).with_context(|| format!("create {}", path.display())),
    };

    let meta = file
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?;
    if !meta.file_type().is_file() {
        bail!("path {} is not a regular file", path.display());
    }
    if let Some(gid) = file_group_gid
        && let Err(e) = fchown(&file, None, Some(gid))
    {
        log::debug!(
            "best-effort chgrp {} to gid {gid} failed: {e}",
            path.display()
        );
    }
    file.set_permissions(fs::Permissions::from_mode(file_mode))
        .with_context(|| format!("chmod {:04o} {}", file_mode, path.display()))?;

    let cur_len = meta.len();
    let blocks_before = meta.blocks();
    if let RegularFileSize::Exact(len) = size
        && cur_len > len
    {
        file.set_len(len)
            .with_context(|| format!("set_len({len}) on {}", path.display()))?;
    }
    let alloc_len = match size {
        RegularFileSize::Exact(len) => len,
        RegularFileSize::AtLeast(min) => cur_len.max(min),
    };
    let mut changed = created
        || matches!(size, RegularFileSize::Exact(len) if cur_len != len)
        || matches!(size, RegularFileSize::AtLeast(min) if cur_len < min);

    if alloc_len > 0 {
        if blocks_before.saturating_mul(512) < alloc_len {
            changed = true;
        }
        fallocate_full(&file, cur_len.min(alloc_len), alloc_len)
            .with_context(|| format!("preallocate {alloc_len} bytes on {}", path.display()))?;
        if !changed {
            let blocks_after = file
                .metadata()
                .with_context(|| format!("stat {} after preallocate", path.display()))?
                .blocks();
            if blocks_after != blocks_before {
                changed = true;
            }
        }
    }

    if changed {
        file.sync_all()
            .with_context(|| format!("sync {}", path.display()))?;
        if let Some(parent) = parent {
            fsync_dir(parent)?;
        }
    }
    Ok(guard.into_ensure_result(created))
}

/// Open directory `dir` and call `fsync(2)` (`sync_all`) on it so directory
/// entry updates (creates, renames, unlinks) are durable.
pub(crate) fn fsync_dir(dir: &Path) -> Result<()> {
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
        .open(dir)
        .with_context(|| format!("open dir {} for fsync", dir.display()))?;
    f.sync_all()
        .with_context(|| format!("fsync dir {}", dir.display()))
}

/// Atomically write `bytes` to `path` via
/// `open(.tmp.<pid>.<seq>, 0o600) -> write_all -> sync_all -> set_permissions(mode) -> rename -> fsync_dir`.
///
/// The parent directory of `path` must already exist. On any write/permission/
/// rename error, the temporary file is removed best-effort before returning.
pub fn atomic_write(path: &Path, bytes: &[u8], mode: u32) -> Result<()> {
    atomic_write_with_group(path, bytes, mode, None)
}

/// Like [`atomic_write`], attempting best-effort `chgrp` to `group_gid` on the
/// temporary file before setting final `mode` and renaming into place.
pub(crate) fn atomic_write_with_group(
    path: &Path,
    bytes: &[u8],
    mode: u32,
    group_gid: Option<u32>,
) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow::anyhow!("path has no parent directory: {}", path.display()))?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow::anyhow!("invalid filename: {}", path.display()))?;

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_CLOEXEC)
        .open(&tmp_path)
        .with_context(|| format!("open temp file {}", tmp_path.display()))?;

    let write_res: Result<()> = (|| {
        file.write_all(bytes)
            .with_context(|| format!("write temp file {}", tmp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("fsync temp file {}", tmp_path.display()))?;
        if let Some(gid) = group_gid
            && let Err(e) = fchown(&file, None, Some(gid))
        {
            log::debug!(
                "best-effort chgrp {} to gid {gid} failed: {e}",
                tmp_path.display()
            );
        }
        // Apply final mode on the open fd after write + fchown (and override umask).
        file.set_permissions(fs::Permissions::from_mode(mode))
            .with_context(|| format!("chmod {:04o} temp file {}", mode, tmp_path.display()))?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e)
            .with_context(|| format!("rename {} -> {}", tmp_path.display(), path.display()));
    }

    fsync_dir(parent)?;
    Ok(())
}

/// Remove `path` if it exists and `fsync` its parent directory.
/// Returns `Ok(true)` if the file was removed, or `Ok(false)` on `NotFound`.
pub(crate) fn remove_file_synced(path: &Path) -> Result<bool> {
    match fs::remove_file(path) {
        Ok(()) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fsync_dir(parent)?;
            }
            Ok(true)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| format!("remove {}", path.display())),
    }
}

/// Read and deserialize a JSON file, returning `Ok(None)` on `NotFound`.
pub(crate) fn read_json_opt<T: DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    let data = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    let parsed =
        serde_json::from_slice(&data).with_context(|| format!("parse JSON {}", path.display()))?;
    Ok(Some(parsed))
}

/// Pretty-print `value` as JSON (trailing newline) and atomically write it to
/// `path` with permission bits `mode`.
pub(crate) fn write_json_atomic<T: Serialize>(path: &Path, value: &T, mode: u32) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(value)
        .with_context(|| format!("serialize JSON for {}", path.display()))?;
    bytes.push(b'\n');
    atomic_write(path, &bytes, mode)
}

/// Parse `/etc/group`-formatted `contents` and return the numeric GID for exact
/// group `name`.
pub(crate) fn lookup_group_gid_in(contents: &str, name: &str) -> Option<u32> {
    if name.is_empty() || name.contains(':') || name.contains('\n') || name.contains('\r') {
        return None;
    }
    for raw_line in contents.lines() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut fields = line.splitn(4, ':');
        let (Some(grp_name), Some(_passwd), Some(gid_str)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if grp_name == name {
            return gid_str.trim().parse::<u32>().ok();
        }
    }
    None
}

/// Look up the numeric GID for local group `name` in `/etc/group` (zero `unsafe`).
pub fn lookup_group_gid(name: &str) -> Option<u32> {
    let contents = fs::read_to_string("/etc/group").ok()?;
    lookup_group_gid_in(&contents, name)
}

/// Process-cached GID lookup for [`MON_GROUP_NAME`] (`ferraid-mon`).
pub fn mon_group_gid() -> Option<u32> {
    *MON_GID_CACHE.get_or_init(|| lookup_group_gid(MON_GROUP_NAME))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::tempdir;
    use serde::Deserialize;

    #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct SampleDoc {
        name: String,
        count: u64,
    }

    #[test]
    fn lookup_group_gid_in_parses_etc_group_safely() {
        let sample = "\
# leading comment
root:x:0:
daemon:x:1:
ferraid-mon2:x:998:bob
ferraid-mon:x:997:alice,charlie\r
badgid:x:notanumber:
malformed_line_without_colons
nobody:x:65534:
";
        assert_eq!(lookup_group_gid_in(sample, "root"), Some(0));
        assert_eq!(lookup_group_gid_in(sample, "daemon"), Some(1));
        assert_eq!(lookup_group_gid_in(sample, "ferraid-mon"), Some(997));
        assert_eq!(lookup_group_gid_in(sample, "ferraid-mon2"), Some(998));
        assert_eq!(lookup_group_gid_in(sample, "nobody"), Some(65534));
        assert_eq!(lookup_group_gid_in(sample, "badgid"), None);
        assert_eq!(lookup_group_gid_in(sample, "missing"), None);
        assert_eq!(lookup_group_gid_in(sample, ""), None);
        assert_eq!(lookup_group_gid_in(sample, "root:x"), None);
        assert_eq!(lookup_group_gid_in(sample, "# leading comment"), None);
    }

    #[test]
    fn lookup_group_gid_finds_root_and_misses_bogus() {
        assert_eq!(lookup_group_gid("root"), Some(0));
        assert_eq!(
            lookup_group_gid("ferraid_definitely_no_such_group_999"),
            None
        );
    }

    #[test]
    fn atomic_write_remove_and_json_roundtrip() {
        let tmp = tempdir();
        let sub = tmp.path().join("a/b");
        ensure_dir_mode(&sub, 0o750).unwrap();
        assert_eq!(
            fs::metadata(&sub).unwrap().permissions().mode() & 0o777,
            0o750
        );

        let file = sub.join("doc.json");
        assert_eq!(read_json_opt::<SampleDoc>(&file).unwrap(), None);

        let doc = SampleDoc {
            name: "tank".into(),
            count: 42,
        };
        write_json_atomic(&file, &doc, 0o640).unwrap();
        assert_eq!(
            fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o640
        );
        assert_eq!(read_json_opt::<SampleDoc>(&file).unwrap(), Some(doc));

        assert!(remove_file_synced(&file).unwrap());
        assert!(!remove_file_synced(&file).unwrap());
    }

    #[test]
    fn atomic_write_cleans_up_temp_on_rename_error() {
        let tmp = tempdir();
        let blocking_dir = tmp.path().join("blocked");
        fs::create_dir_all(&blocking_dir).unwrap();
        fs::write(blocking_dir.join("child"), b"keep").unwrap();

        let err = atomic_write(&blocking_dir, b"payload", 0o600).unwrap_err();
        let io_err = err
            .chain()
            .find_map(|c| c.downcast_ref::<io::Error>())
            .expect("expected io::Error in chain");
        assert_eq!(io_err.kind(), io::ErrorKind::IsADirectory);

        let leftover: Vec<String> = fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp."))
            .collect();
        assert!(leftover.is_empty(), "leftover temp files: {leftover:?}");
    }

    #[test]
    fn atomic_write_overwrites_sets_mode_and_leaves_no_tmp() {
        let tmp = tempdir();
        let path = tmp.path().join("state.bin");
        atomic_write(&path, b"first-payload", 0o640).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"first-payload");
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o640
        );

        atomic_write(&path, b"second", 0o600).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"second");
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let leftover: Vec<String> = fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp."))
            .collect();
        assert!(leftover.is_empty(), "leftover temp files: {leftover:?}");
    }

    #[test]
    fn ensure_sized_regular_file_handles_at_least_exact_nofollow_and_non_regular() {
        let tmp = tempdir();
        let at_least_path = tmp.path().join("intent.img");
        let r1 = ensure_sized_regular_file(
            &at_least_path,
            RegularFileSize::AtLeast(4096),
            0o600,
            0o750,
            None,
            None,
            false,
        )
        .unwrap();
        assert!(r1.created);
        assert_eq!(fs::metadata(&at_least_path).unwrap().len(), 4096);

        // Grow to 16 KiB, then AtLeast(8 KiB) must NOT truncate.
        let r2 = ensure_sized_regular_file(
            &at_least_path,
            RegularFileSize::AtLeast(16384),
            0o600,
            0o750,
            None,
            None,
            false,
        )
        .unwrap();
        assert!(!r2.created);
        assert_eq!(fs::metadata(&at_least_path).unwrap().len(), 16384);

        let r3 = ensure_sized_regular_file(
            &at_least_path,
            RegularFileSize::AtLeast(8192),
            0o600,
            0o750,
            None,
            None,
            false,
        )
        .unwrap();
        assert!(!r3.created);
        assert_eq!(fs::metadata(&at_least_path).unwrap().len(), 16384);

        // Exact(8192) shrinks back down.
        let r4 = ensure_sized_regular_file(
            &at_least_path,
            RegularFileSize::Exact(8192),
            0o640,
            0o750,
            None,
            None,
            true,
        )
        .unwrap();
        assert!(!r4.created);
        assert_eq!(fs::metadata(&at_least_path).unwrap().len(), 8192);
        assert_eq!(
            fs::metadata(&at_least_path).unwrap().permissions().mode() & 0o777,
            0o640
        );

        // nofollow = true rejects symlink with ELOOP.
        let link = tmp.path().join("intent_link.img");
        std::os::unix::fs::symlink(&at_least_path, &link).unwrap();
        let sym_err = ensure_sized_regular_file(
            &link,
            RegularFileSize::AtLeast(4096),
            0o600,
            0o750,
            None,
            None,
            true,
        )
        .unwrap_err();
        let sym_io = sym_err
            .chain()
            .find_map(|c| c.downcast_ref::<io::Error>())
            .expect("expected io::Error for O_NOFOLLOW symlink");
        assert_eq!(sym_io.raw_os_error(), Some(libc::ELOOP));

        // Non-regular target (directory) is rejected cleanly.
        let dir_target = tmp.path().join("not_a_file");
        fs::create_dir(&dir_target).unwrap();
        let dir_err = ensure_sized_regular_file(
            &dir_target,
            RegularFileSize::Exact(4096),
            0o600,
            0o750,
            None,
            None,
            false,
        )
        .unwrap_err();
        assert!(
            format!("{dir_err:#}").contains("not a regular file")
                || dir_err
                    .chain()
                    .find_map(|c| c.downcast_ref::<io::Error>())
                    .is_some_and(|e| e.kind() == io::ErrorKind::IsADirectory),
            "unexpected non-regular error: {dir_err:#}"
        );
    }

    #[test]
    fn ensure_sized_regular_file_rolls_back_on_post_create_failure_and_preserves_existing() {
        let tmp = tempdir();
        let nested_dir = tmp.path().join("new-parent/new-child");
        let doomed = nested_dir.join("doomed.img");

        // `u64::MAX` fails preallocation AFTER `create_dir` and `O_CREAT|O_EXCL`.
        let err = ensure_sized_regular_file(
            &doomed,
            RegularFileSize::Exact(u64::MAX),
            0o640,
            0o750,
            None,
            None,
            true,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("preallocate"), "got: {err:#}");
        assert!(
            !doomed.exists(),
            "post-create_new failure must unlink newly created file"
        );
        assert!(
            !nested_dir.exists() && !tmp.path().join("new-parent").exists(),
            "post-create_new failure must remove newly created ancestor dirs"
        );

        // Fresh creation reports `created == true` and exact `created_dirs` outermost-first.
        let fresh_dir = tmp.path().join("p1/p2");
        let fresh = fresh_dir.join("ok.img");
        let res = ensure_sized_regular_file(
            &fresh,
            RegularFileSize::Exact(4096),
            0o640,
            0o750,
            None,
            None,
            true,
        )
        .unwrap();
        assert!(res.created);
        assert_eq!(
            res.created_dirs,
            vec![tmp.path().join("p1"), fresh_dir.clone()]
        );

        // Re-running on an existing file reports `created == false`, empty `created_dirs`,
        // and a post-open preallocation error NEVER unlinks the pre-existing file.
        let res2 = ensure_sized_regular_file(
            &fresh,
            RegularFileSize::Exact(4096),
            0o640,
            0o750,
            None,
            None,
            true,
        )
        .unwrap();
        assert!(!res2.created);
        assert!(res2.created_dirs.is_empty());

        assert!(
            ensure_sized_regular_file(
                &fresh,
                RegularFileSize::Exact(u64::MAX),
                0o640,
                0o750,
                None,
                None,
                true,
            )
            .is_err()
        );
        assert!(
            fresh.exists(),
            "pre-existing file must NEVER be unlinked on error"
        );
    }

    #[test]
    fn ensure_sized_regular_file_preallocates_extents() {
        let tmp = tempdir();
        let exact_path = tmp.path().join("pools/p1/config.img");
        let target_len = 64 * 1024u64;
        ensure_sized_regular_file(
            &exact_path,
            RegularFileSize::Exact(target_len),
            0o640,
            0o750,
            None,
            None,
            true,
        )
        .unwrap();
        let meta = fs::metadata(&exact_path).unwrap();
        assert_eq!(meta.len(), target_len);
        assert!(
            meta.blocks().saturating_mul(512) >= target_len,
            "expected preallocated blocks >= {target_len} bytes, got {} blocks ({} bytes)",
            meta.blocks(),
            meta.blocks().saturating_mul(512)
        );

        let min_path = tmp.path().join("pools/p1/intent_p0.img");
        let min_len = 128 * 1024u64;
        ensure_sized_regular_file(
            &min_path,
            RegularFileSize::AtLeast(min_len),
            0o600,
            0o750,
            None,
            None,
            false,
        )
        .unwrap();
        let min_meta = fs::metadata(&min_path).unwrap();
        assert_eq!(min_meta.len(), min_len);
        assert!(
            min_meta.blocks().saturating_mul(512) >= min_len,
            "expected preallocated blocks >= {min_len} bytes, got {} blocks",
            min_meta.blocks()
        );
    }

    #[test]
    fn ensure_sized_regular_file_preserves_existing_content_and_truncates_exact() {
        let tmp = tempdir();
        let path = tmp.path().join("meta.img");

        // 1. Seed existing content (8 KiB) with distinct pages.
        let mut initial = vec![0xA5u8; 4096];
        initial.extend_from_slice(&[0x5Au8; 4096]);
        fs::write(&path, &initial).unwrap();

        // Exact(8192) preserves all existing bytes.
        ensure_sized_regular_file(
            &path,
            RegularFileSize::Exact(8192),
            0o600,
            0o750,
            None,
            None,
            true,
        )
        .unwrap();
        assert_eq!(fs::read(&path).unwrap(), initial);

        // AtLeast(16384) grows + preallocates without touching [0..8192).
        ensure_sized_regular_file(
            &path,
            RegularFileSize::AtLeast(16384),
            0o600,
            0o750,
            None,
            None,
            false,
        )
        .unwrap();
        let grown = fs::read(&path).unwrap();
        assert_eq!(grown.len(), 16384);
        assert_eq!(&grown[..8192], initial.as_slice());
        assert!(grown[8192..].iter().all(|&b| b == 0));
        let grown_meta = fs::metadata(&path).unwrap();
        assert!(grown_meta.blocks().saturating_mul(512) >= 16384);

        // AtLeast(8192) does not shrink an already-larger file.
        ensure_sized_regular_file(
            &path,
            RegularFileSize::AtLeast(8192),
            0o600,
            0o750,
            None,
            None,
            false,
        )
        .unwrap();
        assert_eq!(fs::metadata(&path).unwrap().len(), 16384);
        assert_eq!(&fs::read(&path).unwrap()[..8192], initial.as_slice());

        // Exact(4096) shrinks cleanly while preserving [0..4096).
        ensure_sized_regular_file(
            &path,
            RegularFileSize::Exact(4096),
            0o600,
            0o750,
            None,
            None,
            true,
        )
        .unwrap();
        let shrunk = fs::read(&path).unwrap();
        assert_eq!(shrunk.len(), 4096);
        assert_eq!(shrunk.as_slice(), &[0xA5u8; 4096]);
        assert!(fs::metadata(&path).unwrap().blocks().saturating_mul(512) >= 4096);

        // 2. Sparse hole healing preserves written bytes and allocates the hole.
        let sparse_path = tmp.path().join("sparse.img");
        {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&sparse_path)
                .unwrap();
            f.write_all_at(&[0x3Cu8; 4096], 0).unwrap();
            f.set_len(32768).unwrap();
            f.sync_all().unwrap();
        }
        ensure_sized_regular_file(
            &sparse_path,
            RegularFileSize::Exact(32768),
            0o600,
            0o750,
            None,
            None,
            true,
        )
        .unwrap();
        let healed_meta = fs::metadata(&sparse_path).unwrap();
        assert_eq!(healed_meta.len(), 32768);
        assert!(healed_meta.blocks().saturating_mul(512) >= 32768);
        let healed = fs::read(&sparse_path).unwrap();
        assert_eq!(&healed[..4096], &[0x3Cu8; 4096]);
        assert!(healed[4096..].iter().all(|&b| b == 0));

        // 3. Fallback zero-fill extends strictly [cur_len..alloc_len) without
        //    disturbing existing data.
        let fb_path = tmp.path().join("fallback.img");
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&fb_path)
            .unwrap();
        f.write_all_at(&[0x7Eu8; 4096], 0).unwrap();
        fallback_zero_extend(&f, 4096, 12288).unwrap();
        let fb_bytes = fs::read(&fb_path).unwrap();
        assert_eq!(fb_bytes.len(), 12288);
        assert_eq!(&fb_bytes[..4096], &[0x7Eu8; 4096]);
        assert!(fb_bytes[4096..].iter().all(|&b| b == 0));
    }
}
