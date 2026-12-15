//! `st_rdev`-matched `/proc/self/mountinfo` tracking.
//!
//! Replaces brittle string path matching against `/proc/self/mounts` (which
//! misses `UUID=`/`LABEL=`/`/dev/disk/by-ferraid/...` aliases, bind mounts, and
//! escaped mountpoint whitespace) with strict kernel `(major, minor)` matching
//! against `/proc/self/mountinfo`.

use std::collections::BTreeSet;
use std::ffi::CString;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::disk::device::{parse_sysfs_dev_num, rdev_major_minor};

/// Path to the kernel mountinfo table for the current process's mount namespace.
pub const PROC_MOUNTINFO_PATH: &str = "/proc/self/mountinfo";

/// One active mount entry matched to a vdev's kernel `(major, minor)` device
/// number (maps directly to wire `VdevMount` in `ferraid-proto`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VdevMountEntry {
    pub mountpoint: String,
    pub fstype: String,
    pub read_only: bool,
    pub source: String,
}

/// Decode Linux `/proc/self/mountinfo` octal escapes (`\040` -> `' '`,
/// `\011` -> `'\t'`, `\012` -> `'\n'`, `\134` -> `'\\'`, plus general `\ooo`
/// three-octal-digit byte sequences in `000..=377`).
///
/// Unrecognized escapes (fewer than 3 octal digits or values `> 255`) are
/// preserved literally without panicking.
pub fn unescape_mountinfo(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'\\'
            && i + 3 < bytes.len()
            && is_octal_digit(bytes[i + 1])
            && is_octal_digit(bytes[i + 2])
            && is_octal_digit(bytes[i + 3])
        {
            let val = ((bytes[i + 1] - b'0') as u32) * 64
                + ((bytes[i + 2] - b'0') as u32) * 8
                + ((bytes[i + 3] - b'0') as u32);
            if val <= 0xFF {
                out.push(val as u8);
                i += 4;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }

    match String::from_utf8(out) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    }
}

/// One active mount entry paired with the target `(major, minor)` it matched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DevMountMatch {
    pub dev: (u32, u32),
    pub entry: VdevMountEntry,
}

#[inline]
fn is_octal_digit(b: u8) -> bool {
    (b'0'..=b'7').contains(&b)
}

fn parse_mountinfo_line(line: &str) -> Option<((u32, u32), VdevMountEntry)> {
    let fields: Vec<&str> = line.split_ascii_whitespace().collect();
    // Minimum mountinfo line has fields 1..=6, '-', fstype, source (9 tokens).
    if fields.len() < 9 {
        return None;
    }

    // Field 3 (index 2): major:minor
    let dev = parse_sysfs_dev_num(fields[2])?;

    // Scan optional fields starting at index 6 for the '-' separator token.
    let rel_sep = fields[6..].iter().position(|&tok| tok == "-")?;
    let sep_idx = 6 + rel_sep;
    let (Some(&fstype_raw), Some(&source_raw)) = (fields.get(sep_idx + 1), fields.get(sep_idx + 2))
    else {
        return None;
    };

    // Field 5 (index 4): mountpoint (octal-unescaped).
    let mountpoint = unescape_mountinfo(fields[4]);
    // Field 6 (index 5): comma-separated per-mount options.
    let read_only = fields[5].split(',').any(|opt| opt == "ro");
    let fstype = unescape_mountinfo(fstype_raw);
    let source = unescape_mountinfo(source_raw);

    Some((
        dev,
        VdevMountEntry {
            mountpoint,
            fstype,
            read_only,
            source,
        },
    ))
}

/// Pure parser for `/proc/self/mountinfo` contents matching a specific kernel
/// `(major, minor)` device pair.
///
/// Collects every matching entry (covering bind mounts and multi-mounts) in
/// file order.
pub fn parse_mountinfo_for_dev(contents: &str, major: u32, minor: u32) -> Vec<VdevMountEntry> {
    contents
        .lines()
        .filter_map(parse_mountinfo_line)
        .filter_map(|(dev, entry)| (dev == (major, minor)).then_some(entry))
        .collect()
}

/// Pure multi-device parser for `/proc/self/mountinfo` contents matching any
/// `(major, minor)` in `target_devs`, with a secondary `/dev/...` mount-source
/// fallback for filesystems reporting anonymous `0:N` `st_dev` (e.g. btrfs).
pub fn parse_mountinfo_for_devs(
    contents: &str,
    target_devs: &BTreeSet<(u32, u32)>,
    resolve_dev_source: impl Fn(&str) -> Option<(u32, u32)>,
) -> Vec<DevMountMatch> {
    let mut matches = Vec::new();
    for (dev, entry) in contents.lines().filter_map(parse_mountinfo_line) {
        if target_devs.contains(&dev) {
            matches.push(DevMountMatch { dev, entry });
            continue;
        }
        if entry.source.starts_with("/dev/")
            && let Some(src_dev) = resolve_dev_source(&entry.source)
            && target_devs.contains(&src_dev)
        {
            matches.push(DevMountMatch {
                dev: src_dev,
                entry,
            });
        }
    }
    matches
}

/// Inspect `mountinfo_path` and return every active mount matching any
/// `(major, minor)` in `target_devs` (or `/dev/...` mount source resolving to
/// one via `stat(2)`).
pub fn find_mounts_for_devs(
    mountinfo_path: &Path,
    target_devs: &BTreeSet<(u32, u32)>,
) -> Result<Vec<DevMountMatch>> {
    let contents = std::fs::read_to_string(mountinfo_path)
        .with_context(|| format!("read {}", mountinfo_path.display()))?;
    Ok(parse_mountinfo_for_devs(&contents, target_devs, |src| {
        let m = std::fs::metadata(src).ok()?;
        m.file_type()
            .is_block_device()
            .then(|| rdev_major_minor(m.rdev()))
    }))
}

/// Resolve `path` (following symlinks via `stat(2)`) and return its kernel
/// `(major, minor)` device numbers from `st_rdev`.
///
/// Fails with a descriptive error if `stat(2)` fails or if `path` does not refer
/// to a block or character device node.
pub fn stat_rdev(path: &Path) -> Result<(u32, u32)> {
    let c_path = CString::new(path.as_os_str().as_bytes())
        .with_context(|| format!("device path contains interior NUL: {}", path.display()))?;
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // Safety: `c_path` is a valid NUL-terminated string and `st` is valid for writes.
    let rc = unsafe { libc::stat(c_path.as_ptr(), &mut st) };
    if rc != 0 {
        return Err(io::Error::last_os_error()).with_context(|| format!("stat {}", path.display()));
    }

    let ftype = st.st_mode & libc::S_IFMT;
    if ftype != libc::S_IFBLK && ftype != libc::S_IFCHR {
        bail!(
            "{} is not a block or character device (st_mode={:#o})",
            path.display(),
            st.st_mode
        );
    }

    Ok((libc::major(st.st_rdev), libc::minor(st.st_rdev)))
}

/// Inspect `/proc/self/mountinfo` and return every active mount whose kernel
/// `(major, minor)` matches `stat_rdev(path)`.
pub fn mounts_for_bdev(path: &Path) -> Result<Vec<VdevMountEntry>> {
    mounts_for_bdev_from(path, Path::new(PROC_MOUNTINFO_PATH))
}

fn mounts_for_bdev_from(path: &Path, mountinfo_path: &Path) -> Result<Vec<VdevMountEntry>> {
    let (major, minor) = stat_rdev(path)?;
    let contents = std::fs::read_to_string(mountinfo_path)
        .with_context(|| format!("read {}", mountinfo_path.display()))?;
    Ok(parse_mountinfo_for_dev(&contents, major, minor))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_path(tag: &str) -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let id = N.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ferraid_mountinfo_{}_{}_{tag}",
            std::process::id(),
            id
        ))
    }

    #[test]
    fn unescape_standard_and_general_octal_sequences() {
        assert_eq!(unescape_mountinfo("/mnt/plain"), "/mnt/plain");
        assert_eq!(
            unescape_mountinfo(r"/mnt/my\040media\040disk"),
            "/mnt/my media disk"
        );
        assert_eq!(
            unescape_mountinfo(r"/mnt/tab\011here/nl\012end/bs\134slash"),
            "/mnt/tab\there/nl\nend/bs\\slash"
        );
        // General 3-digit octal sequences: \043 = '#', \101 = 'A', UTF-8 bytes \303\251 = 'é'.
        assert_eq!(
            unescape_mountinfo(r"/mnt/hash\043/\101/caf\303\251"),
            "/mnt/hash#/A/café"
        );
        // Literal backslash followed by "040" must NOT double-unescape.
        assert_eq!(unescape_mountinfo(r"/mnt/\134040"), r"/mnt/\040");
        // Double backslash.
        assert_eq!(unescape_mountinfo(r"/mnt/\134\134dir"), r"/mnt/\\dir");
    }

    #[test]
    fn unescape_malformed_and_edge_cases() {
        // Out-of-range octal (> 0377), non-octal digits, truncated escapes preserved literally.
        assert_eq!(unescape_mountinfo(r"/mnt/\400"), r"/mnt/\400");
        assert_eq!(unescape_mountinfo(r"/mnt/\777"), r"/mnt/\777");
        assert_eq!(unescape_mountinfo(r"/mnt/\089"), r"/mnt/\089");
        assert_eq!(unescape_mountinfo(r"/mnt/trailing\"), r"/mnt/trailing\");
        assert_eq!(unescape_mountinfo(r"/mnt/short\04"), r"/mnt/short\04");
        assert_eq!(unescape_mountinfo(""), "");
    }

    #[test]
    fn parse_mountinfo_matches_strictly_with_bind_mounts_ro_rw_and_sources() {
        let fixture = "\
22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw,errors=remount-ro
101 22 259:0 / /mnt/my\\040data\\011vol rw,noatime shared:45 master:2 - xfs /dev/disk/by-ferraid/tank/d0 rw,attr2,inode64
102 22 259:0 /sub/dir /mnt/bind\\134ro ro,nosuid,nodev shared:46 - xfs UUID=12345678-1234-4123-8123-123456789abc rw,attr2
103 22 259:1 / /mnt/other_minor rw,relatime - xfs /dev/ublkb1 rw
104 22 259:0 / /mnt/no_optional_fields ro - btrfs /dev/disk/by-label/Media\\040One ro,space_cache=v2
105 22 259:00 / /mnt/leading_zero rw - xfs /dev/ublkb0 rw
";

        let hits = parse_mountinfo_for_dev(fixture, 259, 0);
        assert_eq!(
            hits,
            vec![
                VdevMountEntry {
                    mountpoint: "/mnt/my data\tvol".into(),
                    fstype: "xfs".into(),
                    read_only: false,
                    source: "/dev/disk/by-ferraid/tank/d0".into(),
                },
                VdevMountEntry {
                    mountpoint: r"/mnt/bind\ro".into(),
                    fstype: "xfs".into(),
                    read_only: true,
                    source: "UUID=12345678-1234-4123-8123-123456789abc".into(),
                },
                VdevMountEntry {
                    mountpoint: "/mnt/no_optional_fields".into(),
                    fstype: "btrfs".into(),
                    read_only: true,
                    source: "/dev/disk/by-label/Media One".into(),
                },
                VdevMountEntry {
                    mountpoint: "/mnt/leading_zero".into(),
                    fstype: "xfs".into(),
                    read_only: false,
                    source: "/dev/ublkb0".into(),
                },
            ]
        );

        // Ensure `errors=remount-ro` in super options and `rw` in field 6 does not report read_only.
        let root_hits = parse_mountinfo_for_dev(fixture, 8, 1);
        assert_eq!(root_hits.len(), 1);
        assert!(!root_hits[0].read_only);
        assert_eq!(root_hits[0].mountpoint, "/");
        assert_eq!(root_hits[0].fstype, "ext4");
        assert_eq!(root_hits[0].source, "/dev/sda1");

        // Unmatched device returns empty vec.
        assert!(parse_mountinfo_for_dev(fixture, 259, 99).is_empty());
    }

    #[test]
    fn parse_mountinfo_ignores_malformed_lines_and_handles_dash_in_early_fields() {
        let fixture = "\nshort line\n\
1 2 not_a_pair / /mnt rw - xfs /dev/ublkb0 rw
1 2 259: / /mnt rw - xfs /dev/ublkb0 rw
1 2 :0 / /mnt rw - xfs /dev/ublkb0 rw
1 2 259:0 / /mnt rw no_separator xfs /dev/ublkb0 rw
1 2 259:0 / /mnt rw - xfs
1 2 259:0 / - rw,relatime opt:1 - xfs /dev/ublkb0 rw
";
        let hits = parse_mountinfo_for_dev(fixture, 259, 0);
        assert_eq!(
            hits,
            vec![VdevMountEntry {
                mountpoint: "-".into(),
                fstype: "xfs".into(),
                read_only: false,
                source: "/dev/ublkb0".into(),
            }]
        );
    }

    #[test]
    fn parse_mountinfo_ro_option_exact_token_matching() {
        // Options containing "ro" as a substring (e.g. "noexec", "rootcontext=...", "errors=remount-ro")
        // must NOT trigger read_only.
        let fixture = "\
50 1 259:4 / /mnt/a rw,rootcontext=foo,errors=remount-ro - xfs /dev/ublkb4 rw
51 1 259:4 / /mnt/b relatime,ro,noatime - xfs /dev/ublkb4 ro
52 1 259:4 / /mnt/c ro - xfs /dev/ublkb4 ro
";
        let hits = parse_mountinfo_for_dev(fixture, 259, 4);
        assert_eq!(hits.len(), 3);
        assert!(!hits[0].read_only);
        assert!(hits[1].read_only);
        assert!(hits[2].read_only);
    }

    #[test]
    fn stat_rdev_works_on_chardev_and_rejects_regular_file_and_missing() {
        // /dev/null is universally major 1, minor 3 on Linux.
        let (maj, min) = stat_rdev(Path::new("/dev/null")).expect("stat /dev/null");
        assert_eq!((maj, min), (1, 3));

        // Symlink to /dev/null follows through via stat(2) (not lstat).
        let link = tmp_path("null_link");
        std::os::unix::fs::symlink("/dev/null", &link).unwrap();
        let link_rdev = stat_rdev(&link).expect("stat symlink to /dev/null");
        let _ = fs::remove_file(&link);
        assert_eq!(link_rdev, (1, 3));

        // Regular file is rejected cleanly.
        let reg = tmp_path("reg");
        fs::write(&reg, b"not a device").unwrap();
        let err = stat_rdev(&reg).unwrap_err();
        let _ = fs::remove_file(&reg);
        assert!(
            err.to_string().contains("not a block or character device"),
            "unexpected error: {err:#}"
        );

        // Nonexistent path fails cleanly.
        let missing = tmp_path("missing");
        assert!(stat_rdev(&missing).is_err());
    }

    #[test]
    fn mounts_for_bdev_from_matches_resolved_rdev() {
        let mi_path = tmp_path("mountinfo");
        fs::write(
            &mi_path,
            "99 1 1:3 / /mnt/null\\040test ro,nosuid - tmpfs /dev/null ro\n",
        )
        .unwrap();
        let res = mounts_for_bdev_from(Path::new("/dev/null"), &mi_path).unwrap();
        let _ = fs::remove_file(&mi_path);
        assert_eq!(
            res,
            vec![VdevMountEntry {
                mountpoint: "/mnt/null test".into(),
                fstype: "tmpfs".into(),
                read_only: true,
                source: "/dev/null".into(),
            }]
        );

        // Live read against /proc/self/mountinfo succeeds without error.
        let _live =
            mounts_for_bdev(Path::new("/dev/null")).expect("read live /proc/self/mountinfo");
    }
}
