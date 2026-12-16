//! Shared Linux block-device, sysfs, device-key, and `flock`/`O_EXCL` helpers.
//!
//! Consolidates `DeviceKey`, `major:minor` parsing, sysfs parent/partition/holder
//! inspection, kernel partition table lookup (GPT + MBR), and locked
//! backing-device opens across `disk/` and `ferraid-control`.

use std::collections::BTreeSet;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::disk::gpt::{read_gpt, read_mbr};
use crate::io::backing_geometry;

/// Default device-scan directory: stable-by-id symlinks to every disk and
/// partition (`-partN` included).
pub const DEFAULT_SCAN_DIR: &str = "/dev/disk/by-id";

/// Default udev `/dev/disk/by-partuuid` symlink directory.
pub const DEFAULT_PARTUUID_DIR: &str = "/dev/disk/by-partuuid";

/// Default udev `/dev/disk/by-parttypeuuid` symlink directory (used for fast-path
/// `FERRAID_META_TYPE_GUID` Partition 2 discovery).
pub const DEFAULT_PARTTYPEUUID_DIR: &str = "/dev/disk/by-parttypeuuid";

/// Canonical deduplication key for scanned block devices and regular test
/// files: `(major, minor)` for block nodes, `(st_dev, st_ino)` for regular
/// files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeviceKey {
    Block(u32, u32),
    File(u64, u64),
}

impl fmt::Display for DeviceKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeviceKey::Block(major, minor) => write!(f, "block {major}:{minor}"),
            DeviceKey::File(dev, ino) => write!(f, "file dev={dev} ino={ino}"),
        }
    }
}

/// Extract `(major, minor)` from a raw `st_rdev` value.
pub fn rdev_major_minor(rdev: u64) -> (u32, u32) {
    let raw = rdev as libc::dev_t;
    (libc::major(raw), libc::minor(raw))
}

/// Classify a `stat(2)` metadata entry into `(DeviceKey, dev_num_pair, is_block)`.
pub fn device_key_for(md: &fs::Metadata) -> Option<(DeviceKey, (u32, u32), bool)> {
    let ft = md.file_type();
    if ft.is_block_device() {
        let (maj, min) = rdev_major_minor(md.rdev());
        Some((DeviceKey::Block(maj, min), (maj, min), true))
    } else if ft.is_file() {
        let dev = md.dev();
        let ino = md.ino();
        let dev_num = (
            (dev as u32) ^ ((dev >> 32) as u32),
            (ino as u32) ^ ((ino >> 32) as u32),
        );
        Some((DeviceKey::File(dev, ino), dev_num, false))
    } else {
        None
    }
}

/// Parse a Linux sysfs/mountinfo `major:minor` device number string (e.g. `"8:0"`).
pub fn parse_sysfs_dev_num(s: &str) -> Option<(u32, u32)> {
    let (maj_s, min_s) = s.trim().split_once(':')?;
    let maj_s = maj_s.trim();
    let min_s = min_s.trim();
    if maj_s.is_empty()
        || min_s.is_empty()
        || !maj_s.bytes().all(|b| b.is_ascii_digit())
        || !min_s.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((maj_s.parse().ok()?, min_s.parse().ok()?))
}

/// Read `DEVNAME=<name>` from `<sys_dir>/uevent`.
pub fn read_sysfs_devname(dir: &Path) -> Option<String> {
    let uevent = fs::read_to_string(dir.join("uevent")).ok()?;
    uevent
        .lines()
        .find_map(|line| line.strip_prefix("DEVNAME="))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Resolve the kernel device name for a sysfs block directory (`uevent` `DEVNAME=`
/// with canonicalized directory basename fallback).
pub fn sysfs_parent_name(sys_dir: &Path) -> Option<String> {
    read_sysfs_devname(sys_dir).or_else(|| {
        fs::canonicalize(sys_dir)
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
    })
}

/// True if `path` is a Linux kernel block partition node (has
/// `/sys/dev/block/<maj>:<min>/partition`).
pub fn is_block_partition(path: &Path) -> bool {
    let Ok(md) = fs::metadata(path) else {
        return false;
    };
    if !md.file_type().is_block_device() {
        return false;
    }
    let (maj, min) = rdev_major_minor(md.rdev());
    PathBuf::from(format!("/sys/dev/block/{maj}:{min}/partition")).exists()
}

/// If `<sysfs_root>/dev/block/<maj>:<min>` is a partition node, return its parent
/// whole-disk `(major, minor)`.
pub fn resolve_parent_dev_num_in(sysfs_root: &Path, maj: u32, min: u32) -> Option<(u32, u32)> {
    let sys_node = sysfs_root.join("dev/block").join(format!("{maj}:{min}"));
    if !sys_node.join("partition").exists() {
        return None;
    }
    // Canonicalize symlink first so `.parent()` walks the real sysfs hierarchy
    // (e.g. `/sys/devices/.../block/sda/sda1` -> `/sys/devices/.../block/sda`).
    let real_sys = fs::canonicalize(&sys_node).unwrap_or(sys_node);
    let raw = fs::read_to_string(real_sys.parent()?.join("dev")).ok()?;
    parse_sysfs_dev_num(&raw)
}

/// If `/sys/dev/block/<maj>:<min>` is a partition node, return its parent
/// whole-disk `(major, minor)`.
pub fn resolve_parent_dev_num(maj: u32, min: u32) -> Option<(u32, u32)> {
    resolve_parent_dev_num_in(Path::new("/sys"), maj, min)
}

/// Collect the target `(major, minor)`, its parent whole disk (if target is a
/// partition), and all of its child partitions (if target is a whole disk).
pub fn collect_related_block_devs_in(
    sysfs_root: &Path,
    major: u32,
    minor: u32,
) -> BTreeSet<(u32, u32)> {
    let mut devs = BTreeSet::new();
    devs.insert((major, minor));

    if let Some(parent) = resolve_parent_dev_num_in(sysfs_root, major, minor) {
        devs.insert(parent);
    }

    let node = sysfs_root
        .join("dev/block")
        .join(format!("{major}:{minor}"));
    if let Ok(entries) = fs::read_dir(&node) {
        for entry in entries.flatten() {
            let child = entry.path();
            if child.is_dir()
                && child.join("partition").exists()
                && let Ok(raw) = fs::read_to_string(child.join("dev"))
                && let Some(cm) = parse_sysfs_dev_num(&raw)
            {
                devs.insert(cm);
            }
        }
    }

    devs
}

/// Read sorted sysfs consumer names under `<sysfs_root>/dev/block/<maj>:<min>/holders/`.
pub fn read_sysfs_holders_in(sysfs_root: &Path, major: u32, minor: u32) -> Vec<String> {
    let holders_dir = sysfs_root
        .join("dev/block")
        .join(format!("{major}:{minor}"))
        .join("holders");
    let Ok(entries) = fs::read_dir(&holders_dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// Read sorted sysfs consumer names under `/sys/dev/block/<maj>:<min>/holders/`.
pub fn read_sysfs_holders(major: u32, minor: u32) -> Vec<String> {
    read_sysfs_holders_in(Path::new("/sys"), major, minor)
}

/// Discover kernel child partition paths under `<sys_block_root>/<maj>:<min>/`
/// for a whole block device.
///
/// When `<sys_dir>/partition` exists, `(major, minor)` is already a partition
/// and returns an empty `Vec` so independent pools on sibling partitions do not
/// block each other.
pub fn enumerate_child_partitions_in(
    sys_block_root: &Path,
    dev_root: &Path,
    major: u32,
    minor: u32,
) -> Vec<PathBuf> {
    let sys_dir = sys_block_root.join(format!("{major}:{minor}"));
    if sys_dir.join("partition").exists() {
        return Vec::new();
    }
    let parent_name = sysfs_parent_name(&sys_dir);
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
            .and_then(|s| parse_sysfs_dev_num(&s));
        let matches_parent_prefix = parent_name.as_deref().is_some_and(|p| {
            let p_sys = p.replace('/', "!");
            child_entry_name.starts_with(&p_sys) && child_entry_name.len() > p_sys.len()
        });

        if !(has_partition_attr || matches_parent_prefix && dev_attr.is_some()) {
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

/// Discover kernel child partition `/dev/...` paths for a whole block device.
pub fn enumerate_child_partitions(major: u32, minor: u32) -> Vec<PathBuf> {
    enumerate_child_partitions_in(Path::new("/sys/dev/block"), Path::new("/dev"), major, minor)
}

/// Best-effort lookup of `(part_uuid, gpt_type_guid, disk_guid)` for a
/// Linux kernel block partition node by reading its parent whole disk's GPT
/// (falling back to MBR when no GPT is present).
pub fn lookup_kernel_partition_table(
    maj: u32,
    min: u32,
    parent: (u32, u32),
) -> Option<(String, Option<String>, String)> {
    let part_num: u32 = fs::read_to_string(format!("/sys/dev/block/{maj}:{min}/partition"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let devname = read_sysfs_devname(&PathBuf::from(format!(
        "/sys/dev/block/{}:{}",
        parent.0, parent.1
    )))?;
    let parent_file = File::open(PathBuf::from("/dev").join(devname)).ok()?;
    let pgeo = backing_geometry(&parent_file).ok()?;
    let plbs = 1u64 << pgeo.logical_bs_shift;
    if let Ok(Some(gpt)) = read_gpt(&parent_file, pgeo.size_bytes, plbs) {
        let part = gpt.partition(part_num)?;
        return Some((
            part.part_uuid_str(),
            Some(part.type_guid_str()),
            gpt.disk_guid_str(),
        ));
    }
    if let Ok(Some(mbr)) = read_mbr(&parent_file, pgeo.size_bytes, plbs) {
        let _part = mbr.partition(part_num)?;
        return Some((mbr.part_uuid_str(part_num), None, mbr.disk_guid_str()));
    }
    None
}

/// Convenience wrapper around [`lookup_kernel_partition_table`] starting from a
/// device path. Returns `(part_uuid, gpt_type_guid, disk_guid)`.
pub fn lookup_kernel_partition_table_by_path(
    path: &Path,
) -> Option<(String, Option<String>, String)> {
    let md = fs::metadata(path).ok()?;
    if !md.file_type().is_block_device() {
        return None;
    }
    let (maj, min) = rdev_major_minor(md.rdev());
    let parent = resolve_parent_dev_num(maj, min)?;
    lookup_kernel_partition_table(maj, min, parent)
}

/// Acquire a non-blocking exclusive `flock(LOCK_EX | LOCK_NB)` on an already
/// opened `File` (udev-tolerant retry).
pub fn flock_exclusive_fd(file: &File, path: &Path) -> Result<()> {
    if let Err(err) =
        ferraid_core::file_dev::flock_exclusive_nonblocking_udev_tolerant(file.as_raw_fd())
    {
        if err.kind() == io::ErrorKind::WouldBlock {
            bail!(
                "device {} is locked by another running ferraid process",
                path.display()
            );
        }
        return Err(err).with_context(|| format!("flock(LOCK_EX | LOCK_NB) {}", path.display()));
    }
    Ok(())
}

/// Open `path` read-write and acquire a non-blocking exclusive `flock` (plus
/// kernel `O_EXCL` when `path` is a Linux block device so mounts/md/dm cannot
/// race formatting).
pub fn open_locked_rw(path: &Path) -> Result<File> {
    let is_block = fs::metadata(path)
        .map(|m| m.file_type().is_block_device())
        .unwrap_or(false);
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    if is_block {
        opts.custom_flags(libc::O_EXCL);
    }
    let file = opts.open(path).map_err(|e| {
        if is_block && e.raw_os_error() == Some(libc::EBUSY) {
            anyhow::anyhow!(
                "block device {} is exclusively held by the kernel (O_EXCL EBUSY)",
                path.display()
            )
        } else {
            anyhow::Error::from(e).context(format!("open {} read-write", path.display()))
        }
    })?;
    flock_exclusive_fd(&file, path)?;
    if is_block {
        probe_child_partition_flocks(path)?;
    }
    Ok(file)
}

/// Open `path` strictly read-only and acquire a non-blocking exclusive `flock`
/// (BSD `flock(LOCK_EX)` works on `O_RDONLY` fds on Linux without granting
/// write access).
pub fn open_locked_ro(path: &Path) -> Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .open(path)
        .with_context(|| format!("open {} read-only", path.display()))?;
    flock_exclusive_fd(&file, path)?;
    probe_child_partition_flocks(path)?;
    Ok(file)
}

fn check_flocks_on_paths(paths: &[PathBuf]) -> Result<()> {
    for child in paths {
        let child_file = match OpenOptions::new().read(true).open(child) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("open child partition {} to probe flock", child.display())
                });
            }
        };
        flock_exclusive_fd(&child_file, child)?;
    }
    Ok(())
}

/// When `path` is a whole block device, verify none of its kernel child
/// partitions currently hold an exclusive `flock` from another `ferraid`
/// process (probing briefly with read-only handles and dropping immediately so
/// later `BLKRRPART`/wipe operations are unblocked).
pub fn probe_child_partition_flocks(path: &Path) -> Result<()> {
    let Ok(md) = fs::metadata(path) else {
        return Ok(());
    };
    if !md.file_type().is_block_device() {
        return Ok(());
    }
    let (maj, min) = rdev_major_minor(md.rdev());
    let children = enumerate_child_partitions(maj, min);
    check_flocks_on_paths(&children)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_sysfs_dev_num_handles_valid_and_invalid_strings() {
        assert_eq!(parse_sysfs_dev_num("8:0"), Some((8, 0)));
        assert_eq!(parse_sysfs_dev_num("259:12\n"), Some((259, 12)));
        assert_eq!(parse_sysfs_dev_num("259:00"), Some((259, 0)));
        assert_eq!(parse_sysfs_dev_num("bad"), None);
        assert_eq!(parse_sysfs_dev_num("8:"), None);
        assert_eq!(parse_sysfs_dev_num(":0"), None);
        assert_eq!(parse_sysfs_dev_num("+8:0"), None);
    }

    #[test]
    fn check_flocks_on_paths_detects_held_child_lock_and_skips_missing() {
        let dir = tempfile::tempdir().unwrap();
        let p1 = dir.path().join("part1");
        let p2 = dir.path().join("part2");
        let missing = dir.path().join("gone");
        fs::write(&p1, b"").unwrap();
        fs::write(&p2, b"").unwrap();

        check_flocks_on_paths(&[missing.clone(), p1.clone(), p2.clone()]).unwrap();

        let held = open_locked_ro(&p2).unwrap();
        let err = check_flocks_on_paths(&[missing, p1, p2]).unwrap_err();
        assert!(
            format!("{err:#}").contains("locked by another running ferraid process"),
            "unexpected error: {err:#}"
        );
        drop(held);
    }
}
