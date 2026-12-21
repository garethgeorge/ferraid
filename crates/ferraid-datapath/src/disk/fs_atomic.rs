//! Shared atomic POSIX file/directory helpers, JSON persistence helpers,
//! and zero-`unsafe` `/etc/group` GID lookup.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt, fchown};
use std::path::Path;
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

/// Like [`ensure_dir_mode_with_group`], applying `group_mode` when `chgrp` to
/// `group_gid` succeeds and `fallback_mode` otherwise (e.g. `0o750` when the
/// monitoring group is applied vs `0o700` when absent or unprivileged).
pub(crate) fn ensure_dir_mode_with_group_fallback(
    path: &Path,
    group_mode: u32,
    fallback_mode: u32,
    group_gid: Option<u32>,
) -> Result<()> {
    let existed = path.exists();
    fs::create_dir_all(path).with_context(|| format!("create dir {}", path.display()))?;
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
    if !existed {
        let _ = dir_file.sync_all();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fsync_dir(parent);
        }
    }
    Ok(())
}

/// Required regular-file length policy for [`ensure_sized_regular_file`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegularFileSize {
    /// Set file length to the exact byte count (e.g. 8 KiB `config.img`).
    Exact(u64),
    /// Grow file to at least `min_len` bytes without truncating larger files
    /// (e.g. host `intent_*.img`).
    AtLeast(u64),
}

/// Ensure a regular file at `path` exists (creating parent directories with
/// `dir_mode` and optional `dir_group_gid`), apply optional `file_group_gid`
/// and `file_mode` via open-fd `fchown`/`fchmod`, enforce `size`, and durably
/// `sync_all` + `fsync_dir(parent)` whenever created or resized.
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
) -> Result<()> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(parent) = parent {
        ensure_dir_mode_with_group(parent, dir_mode, dir_group_gid)
            .with_context(|| format!("create parent dir {}", parent.display()))?;
    }

    let (file, created) = match OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_CLOEXEC)
        .open(path)
    {
        Ok(f) => (f, true),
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
    let target_len = match size {
        RegularFileSize::Exact(len) if cur_len != len => Some(len),
        RegularFileSize::AtLeast(min_len) if cur_len < min_len => Some(min_len),
        _ => None,
    };
    if target_len.is_some() || created {
        if let Some(len) = target_len {
            file.set_len(len)
                .with_context(|| format!("set_len({len}) on {}", path.display()))?;
        }
        file.sync_all()
            .with_context(|| format!("sync {}", path.display()))?;
        if let Some(parent) = parent {
            fsync_dir(parent)?;
        }
    }
    Ok(())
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
pub(crate) fn atomic_write(path: &Path, bytes: &[u8], mode: u32) -> Result<()> {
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

        assert!(atomic_write(&blocking_dir, b"payload", 0o600).is_err());

        let leftover: Vec<String> = fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp."))
            .collect();
        assert!(leftover.is_empty(), "leftover temp files: {leftover:?}");
    }
}
