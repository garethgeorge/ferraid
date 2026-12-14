//! Pre-flight safety guards and read-only foreign signature probing.
//!
//! Executed by destructive or topology-mutating commands (`pool create`,
//! `disk add`, `disk replace`, `pool import`) **before** opening any target
//! device read-write:
//! 1. Canonical `(major, minor)` / `(st_dev, st_ino)` deduplication + parent
//!    whole-disk vs child partition conflict rejection.
//! 2. Unconditional mount (`/proc/self/mountinfo`), sysfs holder
//!    (`/sys/dev/block/<maj>:<min>/holders/`), `flock(LOCK_EX | LOCK_NB)`, and
//!    block-device `O_EXCL` exclusivity guards — **never bypassable by `--force`**.
//! 3. Strictly read-only signature probing (`probe_foreign_signatures` &
//!    `probe_fs_signature`) covering Ferraid anchors (direct & child GPT
//!    `FERRAID_META_TYPE_GUID`), Protective/Legacy MBR, Primary/Backup GPT,
//!    XFS, ext2/3/4, btrfs, LUKS1/LUKS2, ZFS, LVM2 PV, and mdadm.
//! 4. Role × signature enforcement policy matrix.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, FileTypeExt, MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use ferraid_core::layout::align_down;
use ferraid_core::meta::{FsKind, FsSignature, Guid, MemberRole};
use ferraid_core::meta_region::{FERRAID_META_TYPE_GUID_BYTES, probe_anchor};

use crate::datapath::ublk::passthrough::backing_geometry;
use crate::storage::gpt::{GPT_SIGNATURE, read_gpt};

// ---- Read-only signature probing -----------------------------------------

/// One on-disk signature discovered read-only by [`probe_foreign_signatures`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForeignSignature {
    /// Existing Ferraid identity anchor (`FERSVP01`, `PageRole::MetaAnchor`),
    /// either at the tail of this device/partition (`in_gpt_part: None`) or
    /// inside a child GPT `FERRAID_META_TYPE_GUID` partition (`in_gpt_part: Some(n)`).
    FerraidAnchor {
        array_guid: Guid,
        disk_guid: Guid,
        role: MemberRole,
        format_version: u32,
        in_gpt_part: Option<u32>,
    },
    /// Protective (`0xEE`) or legacy MBR boot signature (`0x55 0xAA` @ 510).
    Mbr { protective: bool },
    /// UEFI GPT signature (`"EFI PART"`) at LBA 1 (Primary) and/or last LBA (Backup).
    Gpt {
        primary: bool,
        backup: bool,
        disk_guid: Option<String>,
    },
    /// Filesystem or crypto-container superblock (XFS, ext2/3/4, btrfs, LUKS, ZFS).
    Filesystem(FsSignature),
    /// LVM2 Physical Volume label (`"LABELONE"`).
    Lvm2Pv,
    /// Linux mdadm RAID superblock (`0xA92B4EFC`).
    Mdadm { offset: u64 },
}

impl fmt::Display for ForeignSignature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ForeignSignature::FerraidAnchor {
                array_guid,
                role,
                format_version,
                in_gpt_part,
                ..
            } => {
                if let Some(p) = in_gpt_part {
                    write!(
                        f,
                        "ferraid v{format_version} anchor in GPT part {p} (array {}, role {:?})",
                        &array_guid.to_hex()[..12],
                        role
                    )
                } else {
                    write!(
                        f,
                        "ferraid v{format_version} anchor (array {}, role {:?})",
                        &array_guid.to_hex()[..12],
                        role
                    )
                }
            }
            ForeignSignature::Mbr { protective: true } => f.write_str("protective MBR"),
            ForeignSignature::Mbr { protective: false } => f.write_str("legacy MBR"),
            ForeignSignature::Gpt {
                primary,
                backup,
                disk_guid,
            } => {
                let which = match (*primary, *backup) {
                    (true, true) => "primary+backup",
                    (true, false) => "primary-only",
                    (false, true) => "backup-only",
                    (false, false) => "none",
                };
                if let Some(g) = disk_guid {
                    write!(f, "GPT ({which}, disk_guid={g})")
                } else {
                    write!(f, "GPT ({which})")
                }
            }
            ForeignSignature::Filesystem(fs) => {
                if fs.uuid.is_empty() {
                    write!(f, "{:?} filesystem", fs.kind)
                } else {
                    write!(f, "{:?} filesystem (uuid={})", fs.kind, fs.uuid)
                }
            }
            ForeignSignature::Lvm2Pv => f.write_str("LVM2 PV"),
            ForeignSignature::Mdadm { offset } => write!(f, "mdadm superblock @ {offset}"),
        }
    }
}

/// Strictly read-only [`BlockDev`] adapter over a borrowed [`File`] slice so
/// [`probe_foreign_signatures`] can invoke `ferraid_core::meta_region::probe_anchor`
/// directly without opening a second fd or allowing writes.
struct ReadOnlyFileSlice<'a> {
    file: &'a File,
    base: u64,
    len: u64,
}

impl BlockDev for ReadOnlyFileSlice<'_> {
    fn len_bytes(&self) -> u64 {
        self.len
    }

    fn io_align(&self) -> u32 {
        512
    }

    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        if !off.is_multiple_of(512) || !(buf.len() as u64).is_multiple_of(512) {
            return Err(DevError::InvalidRange);
        }
        let end = off
            .checked_add(buf.len() as u64)
            .ok_or(DevError::InvalidRange)?;
        if end > self.len {
            return Err(DevError::InvalidRange);
        }
        let abs = self.base.checked_add(off).ok_or(DevError::InvalidRange)?;
        self.file
            .read_exact_at(buf.as_mut_slice(), abs)
            .map_err(|e| DevError::Io {
                errno: e.raw_os_error().unwrap_or(libc::EIO),
                transient: false,
            })
    }

    async fn write_at(&self, _off: u64, _buf: &AlignedBuf) -> DevResult<()> {
        Err(DevError::Io {
            errno: libc::EROFS,
            transient: false,
        })
    }

    async fn flush(&self) -> DevResult<()> {
        Err(DevError::Io {
            errno: libc::EROFS,
            transient: false,
        })
    }
}

/// Format 16 big-endian UUID bytes into canonical lowercase hyphenated form
/// (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`), as used by XFS, ext2/3/4, and btrfs.
pub fn format_uuid_be(bytes: &[u8; 16]) -> String {
    let mut out = String::with_capacity(36);
    for (i, &byte) in bytes.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            out.push('-');
        }
        out.push(char::from_digit((byte >> 4) as u32, 16).expect("nibble"));
        out.push(char::from_digit((byte & 0x0F) as u32, 16).expect("nibble"));
    }
    out
}

fn read_probe_slice(
    file: &File,
    base: u64,
    slice_len: u64,
    rel: u64,
    buf: &mut [u8],
) -> Result<bool> {
    let Some(end) = rel.checked_add(buf.len() as u64) else {
        return Ok(false);
    };
    if end > slice_len {
        return Ok(false);
    }
    let Some(abs) = base.checked_add(rel) else {
        return Ok(false);
    };
    file.read_exact_at(buf, abs)
        .with_context(|| format!("read signature probe @ {abs} ({} B)", buf.len()))?;
    Ok(true)
}

fn probe_xfs(file: &File, base: u64, len: u64) -> Result<Option<FsSignature>> {
    let mut sb = [0u8; 48];
    if !read_probe_slice(file, base, len, 0, &mut sb)? {
        return Ok(None);
    }
    if &sb[0..4] != b"XFSB" {
        return Ok(None);
    }
    let uuid_bytes: [u8; 16] = sb[32..48].try_into().unwrap();
    Ok(Some(FsSignature {
        kind: FsKind::Xfs,
        uuid: format_uuid_be(&uuid_bytes),
    }))
}

fn probe_ext(file: &File, base: u64, len: u64) -> Result<Option<FsSignature>> {
    // ext2/3/4 superblock sits at byte offset 1024:
    //   s_magic @ 1024 + 56  = 1080 (0xEF53 LE)
    //   s_uuid  @ 1024 + 104 = 1128..1144 (16 B)
    let mut sb = [0u8; 120];
    if !read_probe_slice(file, base, len, 1024, &mut sb)? {
        return Ok(None);
    }
    if u16::from_le_bytes([sb[56], sb[57]]) != 0xEF53 {
        return Ok(None);
    }
    let uuid_bytes: [u8; 16] = sb[104..120].try_into().unwrap();
    Ok(Some(FsSignature {
        kind: FsKind::Ext4,
        uuid: format_uuid_be(&uuid_bytes),
    }))
}

fn probe_btrfs(file: &File, base: u64, len: u64) -> Result<Option<FsSignature>> {
    // Primary btrfs superblock @ 65536:
    //   fsid  @ 65536 + 32 = 65568..65584 (16 B)
    //   magic @ 65536 + 64 = 65600..65608 ("_BHRfS_M")
    let mut sb = [0u8; 72];
    if !read_probe_slice(file, base, len, 65536, &mut sb)? {
        return Ok(None);
    }
    if &sb[64..72] != b"_BHRfS_M" {
        return Ok(None);
    }
    let fsid: [u8; 16] = sb[32..48].try_into().unwrap();
    Ok(Some(FsSignature {
        kind: FsKind::Btrfs,
        uuid: format_uuid_be(&fsid),
    }))
}

fn probe_luks(file: &File, base: u64, len: u64) -> Result<Option<FsSignature>> {
    // LUKS1 & LUKS2 header: magic "LUKS\xba\xbe" @ 0..6, ASCII uuid[40] @ 168..208.
    let mut magic = [0u8; 6];
    if !read_probe_slice(file, base, len, 0, &mut magic)? {
        return Ok(None);
    }
    if &magic != b"LUKS\xba\xbe" {
        return Ok(None);
    }
    let mut uuid_buf = [0u8; 40];
    let uuid = if read_probe_slice(file, base, len, 168, &mut uuid_buf)? {
        let nul = uuid_buf.iter().position(|&b| b == 0).unwrap_or(40);
        std::str::from_utf8(&uuid_buf[..nul])
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default()
    } else {
        String::new()
    };
    Ok(Some(FsSignature {
        kind: FsKind::Luks,
        uuid,
    }))
}

fn probe_zfs(file: &File, base: u64, len: u64) -> Result<Option<FsSignature>> {
    // ZFS vdev label 0 places 128 uberblocks across [128 KiB .. 256 KiB) at 1 KiB
    // (or 4 KiB) strides. Magic = 0x00BAB10C (LE or BE) at offset 0 of each slot;
    // ub_txg @ +16, ub_guid_sum @ +24.
    const UBERBLOCK_BASE: u64 = 128 << 10;
    const UBERBLOCK_REGION_LEN: usize = 128 << 10;
    const ZFS_UBERBLOCK_MAGIC: u64 = 0x00BA_B10C;

    if len < UBERBLOCK_BASE + 32 {
        return Ok(None);
    }
    let read_len = (len - UBERBLOCK_BASE).min(UBERBLOCK_REGION_LEN as u64) as usize;
    let mut buf = vec![0u8; read_len];
    if !read_probe_slice(file, base, len, UBERBLOCK_BASE, &mut buf)? {
        return Ok(None);
    }

    let mut best: Option<(u64, u64)> = None; // (txg, guid_sum)
    let mut off = 0usize;
    while off + 32 <= buf.len() {
        let m_le = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
        let m_be = u64::from_be_bytes(buf[off..off + 8].try_into().unwrap());
        let parsed = if m_le == ZFS_UBERBLOCK_MAGIC {
            let txg = u64::from_le_bytes(buf[off + 16..off + 24].try_into().unwrap());
            let guid_sum = u64::from_le_bytes(buf[off + 24..off + 32].try_into().unwrap());
            Some((txg, guid_sum))
        } else if m_be == ZFS_UBERBLOCK_MAGIC {
            let txg = u64::from_be_bytes(buf[off + 16..off + 24].try_into().unwrap());
            let guid_sum = u64::from_be_bytes(buf[off + 24..off + 32].try_into().unwrap());
            Some((txg, guid_sum))
        } else {
            None
        };
        if let Some((txg, guid_sum)) = parsed
            && best.is_none_or(|(best_txg, _)| txg >= best_txg)
        {
            best = Some((txg, guid_sum));
        }
        off += 1024;
    }

    Ok(best.map(|(_, guid_sum)| FsSignature {
        kind: FsKind::Zfs,
        uuid: if guid_sum != 0 {
            format!("{guid_sum:016x}")
        } else {
            String::new()
        },
    }))
}

type FsProbeFn = fn(&File, u64, u64) -> Result<Option<FsSignature>>;
const FS_PROBES: [FsProbeFn; 5] = [probe_xfs, probe_ext, probe_btrfs, probe_luks, probe_zfs];

fn probe_mbr(file: &File, dev_len: u64) -> Result<Option<bool>> {
    let mut mbr = [0u8; 512];
    if !read_probe_slice(file, 0, dev_len, 0, &mut mbr)? {
        return Ok(None);
    }
    if mbr[510] != 0x55 || mbr[511] != 0xAA {
        return Ok(None);
    }
    let protective = (0..4).any(|i| mbr[446 + i * 16 + 4] == 0xEE);
    Ok(Some(protective))
}

fn probe_gpt_raw_presence(file: &File, dev_len: u64, logical_bs: u64) -> Result<(bool, bool)> {
    if !(512..=4096).contains(&logical_bs) || !logical_bs.is_power_of_two() {
        return Ok((false, false));
    }
    let total_lbas = dev_len / logical_bs;
    if total_lbas < 2 {
        return Ok((false, false));
    }

    let mut sig = [0u8; 8];
    let primary = read_probe_slice(file, 0, dev_len, logical_bs, &mut sig)? && sig == GPT_SIGNATURE;
    let backup_off = (total_lbas - 1) * logical_bs;
    let backup = backup_off != logical_bs
        && read_probe_slice(file, 0, dev_len, backup_off, &mut sig)?
        && sig == GPT_SIGNATURE;
    Ok((primary, backup))
}

fn probe_lvm2(file: &File, dev_len: u64) -> Result<bool> {
    // Primary LVM2 PV label sits at sector 1 (offset 512) with "LABELONE".
    let mut hdr = [0u8; 32];
    if read_probe_slice(file, 0, dev_len, 512, &mut hdr)? && &hdr[0..8] == b"LABELONE" {
        return Ok(true);
    }
    // LVM2 also permits label placement in sectors 0, 2, or 3 with type "LVM2 001".
    for sector in [0u64, 2, 3] {
        if read_probe_slice(file, 0, dev_len, sector * 512, &mut hdr)?
            && &hdr[0..8] == b"LABELONE"
            && &hdr[24..32] == b"LVM2 001"
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn probe_mdadm(file: &File, dev_len: u64) -> Result<Option<u64>> {
    const MD_SB_MAGIC: u32 = 0xA92B_4EFC;

    // mdadm v1.2 superblock @ 4096.
    let mut sb = [0u8; 8];
    if read_probe_slice(file, 0, dev_len, 4096, &mut sb)?
        && u32::from_le_bytes(sb[0..4].try_into().unwrap()) == MD_SB_MAGIC
    {
        return Ok(Some(4096));
    }
    // mdadm v1.1 superblock @ 0 (also require major_version == 1 to avoid false hits).
    if read_probe_slice(file, 0, dev_len, 0, &mut sb)?
        && u32::from_le_bytes(sb[0..4].try_into().unwrap()) == MD_SB_MAGIC
        && u32::from_le_bytes(sb[4..8].try_into().unwrap()) == 1
    {
        return Ok(Some(0));
    }
    // mdadm v1.0 superblock @ align_down(dev_len - 8192, 4096).
    if dev_len >= 16384 {
        let tail_off = align_down(dev_len - 8192, 4096);
        if tail_off != 4096
            && read_probe_slice(file, 0, dev_len, tail_off, &mut sb)?
            && u32::from_le_bytes(sb[0..4].try_into().unwrap()) == MD_SB_MAGIC
            && u32::from_le_bytes(sb[4..8].try_into().unwrap()) == 1
        {
            return Ok(Some(tail_off));
        }
    }
    Ok(None)
}

/// Strictly read-only filesystem superblock probe (XFS, ext2/3/4, btrfs, LUKS,
/// ZFS) within the byte slice `[base, base + len)` of `file`.
pub fn probe_fs_signature_at_offset(
    file: &File,
    base: u64,
    len: u64,
) -> Result<Option<FsSignature>> {
    for probe in FS_PROBES {
        if let Some(sig) = probe(file, base, len)? {
            return Ok(Some(sig));
        }
    }
    Ok(None)
}

/// Strictly read-only filesystem superblock probe (XFS, ext2/3/4, btrfs, LUKS,
/// ZFS) starting at byte 0 of `file`.
pub fn probe_fs_signature(
    file: &File,
    dev_len: u64,
    _logical_bs: u64,
) -> Result<Option<FsSignature>> {
    probe_fs_signature_at_offset(file, 0, dev_len)
}

/// Strictly read-only signature probe across fixed small offsets.
///
/// Issues **zero writes** and never mutates the file cursor (uses `pread`).
pub fn probe_foreign_signatures(
    file: &File,
    dev_len: u64,
    logical_bs: u64,
) -> Result<Vec<ForeignSignature>> {
    let mut sigs = Vec::new();

    // 1. Direct Ferraid anchor at aligned_end - 4096.
    let slice_dev = ReadOnlyFileSlice {
        file,
        base: 0,
        len: dev_len,
    };
    if let Some(anchor) = smol::block_on(probe_anchor(&slice_dev))
        .map_err(|e| anyhow::anyhow!("probe ferraid anchor: {e}"))?
    {
        sigs.push(ForeignSignature::FerraidAnchor {
            array_guid: anchor.array_guid,
            disk_guid: anchor.disk_guid,
            role: anchor.role,
            format_version: anchor.format_version,
            in_gpt_part: None,
        });
    }

    // 2. Protective / Legacy MBR @ 510.
    if let Some(protective) = probe_mbr(file, dev_len)? {
        sigs.push(ForeignSignature::Mbr { protective });
    }

    // 3. Primary & Backup GPT ("EFI PART") + optional child FERRAID_META_TYPE_GUID anchor.
    let (primary_raw, backup_raw) = probe_gpt_raw_presence(file, dev_len, logical_bs)?;
    let parsed_gpt = if (512..=4096).contains(&logical_bs) && logical_bs.is_power_of_two() {
        read_gpt(file, dev_len, logical_bs)?
    } else {
        None
    };
    if primary_raw || backup_raw || parsed_gpt.is_some() {
        sigs.push(ForeignSignature::Gpt {
            primary: primary_raw,
            backup: backup_raw,
            disk_guid: parsed_gpt.as_ref().map(|g| g.disk_guid_str()),
        });
    }
    if let Some(ref gpt) = parsed_gpt {
        for part in gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES) {
            let p_base = part.start_bytes(logical_bs);
            let p_len = part.len_bytes(logical_bs);
            if p_base.saturating_add(p_len) <= dev_len {
                let p_dev = ReadOnlyFileSlice {
                    file,
                    base: p_base,
                    len: p_len,
                };
                if let Some(anchor) = smol::block_on(probe_anchor(&p_dev))
                    .map_err(|e| anyhow::anyhow!("probe GPT part {} anchor: {e}", part.part_num))?
                {
                    sigs.push(ForeignSignature::FerraidAnchor {
                        array_guid: anchor.array_guid,
                        disk_guid: anchor.disk_guid,
                        role: anchor.role,
                        format_version: anchor.format_version,
                        in_gpt_part: Some(part.part_num),
                    });
                }
            }
        }
    }

    // 4. Filesystems & crypto containers (XFS, ext2/3/4, btrfs, LUKS, ZFS).
    for probe in FS_PROBES {
        if let Some(fs) = probe(file, 0, dev_len)? {
            sigs.push(ForeignSignature::Filesystem(fs));
        }
    }

    // 5. LVM2 PV & mdadm superblocks.
    if probe_lvm2(file, dev_len)? {
        sigs.push(ForeignSignature::Lvm2Pv);
    }
    if let Some(offset) = probe_mdadm(file, dev_len)? {
        sigs.push(ForeignSignature::Mdadm { offset });
    }

    Ok(sigs)
}

// ---- Canonical device deduplication & parent/child conflict checks -------

/// Canonical kernel identity of a target device or test image file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CanonicalDevId {
    Block { major: u32, minor: u32 },
    File { dev: u64, ino: u64 },
}

impl fmt::Display for CanonicalDevId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CanonicalDevId::Block { major, minor } => write!(f, "block {major}:{minor}"),
            CanonicalDevId::File { dev, ino } => write!(f, "file dev={dev} ino={ino}"),
        }
    }
}

/// Resolved identity and optional parent block device for one input path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalDeviceInfo {
    pub path: PathBuf,
    pub id: CanonicalDevId,
    /// For a partition block device, its parent whole-disk `(major, minor)`.
    pub parent: Option<(u32, u32)>,
}

/// Pure conflict checker behind [`dedup_canonical_devices`]: rejects any
/// duplicate canonical device identity OR parent whole-disk paired with one of
/// its child partitions.
pub fn check_canonical_device_conflicts(devices: &[CanonicalDeviceInfo]) -> Result<()> {
    let mut seen: BTreeMap<CanonicalDevId, &Path> = BTreeMap::new();
    for dev in devices {
        if let Some(prev) = seen.insert(dev.id, dev.path.as_path()) {
            bail!(
                "duplicate device: '{}' and '{}' resolve to the same {}",
                prev.display(),
                dev.path.display(),
                dev.id
            );
        }
    }

    for dev in devices {
        if let Some((pmaj, pmin)) = dev.parent {
            let parent_id = CanonicalDevId::Block {
                major: pmaj,
                minor: pmin,
            };
            if let Some(parent_path) = seen.get(&parent_id) {
                bail!(
                    "conflicting whole-disk and partition targets: '{}' ({}) is a partition of '{}' ({parent_id})",
                    dev.path.display(),
                    dev.id,
                    parent_path.display()
                );
            }
        }
    }

    Ok(())
}

/// Reject duplicate canonical devices (`(major, minor)` for block devices,
/// `(st_dev, st_ino)` for regular files) AND parent whole-disk + child
/// partition combinations.
pub fn dedup_canonical_devices(paths: &[PathBuf]) -> Result<()> {
    let sysfs_root = Path::new("/sys");
    let mut infos = Vec::with_capacity(paths.len());
    for path in paths {
        let meta = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
        let ft = meta.file_type();
        if ft.is_block_device() {
            let (major, minor) = rdev_major_minor(meta.rdev());
            let parent = resolve_parent_block_dev(sysfs_root, major, minor);
            infos.push(CanonicalDeviceInfo {
                path: path.clone(),
                id: CanonicalDevId::Block { major, minor },
                parent,
            });
        } else if ft.is_file() {
            infos.push(CanonicalDeviceInfo {
                path: path.clone(),
                id: CanonicalDevId::File {
                    dev: meta.dev(),
                    ino: meta.ino(),
                },
                parent: None,
            });
        } else {
            bail!(
                "unsupported target type for {} (expected block device or regular file)",
                path.display()
            );
        }
    }
    check_canonical_device_conflicts(&infos)
}

fn rdev_major_minor(rdev: u64) -> (u32, u32) {
    let raw = rdev as libc::dev_t;
    (libc::major(raw), libc::minor(raw))
}

fn parse_maj_min(text: &str) -> Option<(u32, u32)> {
    let trimmed = text.trim();
    let (a, b) = trimmed.split_once(':')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

/// If `<sysfs>/dev/block/<maj>:<min>` is a partition (has a `partition` file),
/// return its parent whole-disk `(major, minor)` from `<parent>/dev`.
fn resolve_parent_block_dev(sysfs_root: &Path, major: u32, minor: u32) -> Option<(u32, u32)> {
    let node = sysfs_root
        .join("dev/block")
        .join(format!("{major}:{minor}"));
    if !node.join("partition").exists() {
        return None;
    }
    // Canonicalize symlink first so `.parent()` walks the real sysfs hierarchy
    // (e.g. `/sys/devices/.../block/sda/sda1` -> `/sys/devices/.../block/sda`).
    let real_node = fs::canonicalize(&node).unwrap_or(node);
    let parent_dev_file = real_node.parent()?.join("dev");
    let raw = fs::read_to_string(parent_dev_file).ok()?;
    parse_maj_min(&raw)
}

/// Collect the target `(major, minor)`, its parent whole disk (if target is a
/// partition), and all of its child partitions (if target is a whole disk).
fn collect_related_block_devs(sysfs_root: &Path, major: u32, minor: u32) -> BTreeSet<(u32, u32)> {
    let mut devs = BTreeSet::new();
    devs.insert((major, minor));

    if let Some(parent) = resolve_parent_block_dev(sysfs_root, major, minor) {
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
                && let Some(cm) = parse_maj_min(&raw)
            {
                devs.insert(cm);
            }
        }
    }

    devs
}

// ---- Unconditional mount & sysfs holder guards ---------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct MountConflict {
    dev: (u32, u32),
    mount_point: String,
    mount_source: String,
}

fn find_mountinfo_conflicts(
    mountinfo: &str,
    target_devs: &BTreeSet<(u32, u32)>,
    resolve_dev_source: impl Fn(&str) -> Option<(u32, u32)>,
) -> Vec<MountConflict> {
    let mut conflicts = Vec::new();
    for line in mountinfo.lines() {
        let fields: Vec<&str> = line.split_ascii_whitespace().collect();
        if fields.len() < 7 {
            continue;
        }
        let mount_point = fields[4];
        let sep = fields.iter().position(|&f| f == "-");
        let mount_source = sep
            .and_then(|idx| fields.get(idx + 2).copied())
            .unwrap_or("");

        // Column 3 (index 2): kernel `major:minor` st_dev.
        if let Some(dev) = parse_maj_min(fields[2])
            && target_devs.contains(&dev)
        {
            conflicts.push(MountConflict {
                dev,
                mount_point: mount_point.to_string(),
                mount_source: mount_source.to_string(),
            });
            continue;
        }

        // Secondary fallback for filesystems with anonymous `0:N` st_dev (e.g. btrfs):
        // check `mount_source` when it names a `/dev/...` block device.
        if mount_source.starts_with("/dev/")
            && let Some(src_dev) = resolve_dev_source(mount_source)
            && target_devs.contains(&src_dev)
        {
            conflicts.push(MountConflict {
                dev: src_dev,
                mount_point: mount_point.to_string(),
                mount_source: mount_source.to_string(),
            });
        }
    }
    conflicts
}

fn check_holders_under(sysfs_root: &Path, related_devs: &BTreeSet<(u32, u32)>) -> Result<()> {
    for &(maj, min) in related_devs {
        let holders_dir = sysfs_root
            .join("dev/block")
            .join(format!("{maj}:{min}"))
            .join("holders");
        let Ok(entries) = fs::read_dir(&holders_dir) else {
            continue;
        };
        let mut names: Vec<String> = entries
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        if !names.is_empty() {
            bail!(
                "block device {maj}:{min} has active kernel holder(s): {} \
                 (dm-crypt/LVM/mdraid/zfs/ublk) — unconditional safety refusal",
                names.join(", ")
            );
        }
    }
    Ok(())
}

fn check_mounts_and_holders_with_roots(
    path: &Path,
    major: u32,
    minor: u32,
    sysfs_root: &Path,
    mountinfo_path: &Path,
) -> Result<()> {
    let related = collect_related_block_devs(sysfs_root, major, minor);

    let mountinfo = fs::read_to_string(mountinfo_path)
        .with_context(|| format!("read {}", mountinfo_path.display()))?;
    let conflicts = find_mountinfo_conflicts(&mountinfo, &related, |src| {
        let m = fs::metadata(src).ok()?;
        if m.file_type().is_block_device() {
            Some(rdev_major_minor(m.rdev()))
        } else {
            None
        }
    });
    if let Some(first) = conflicts.first() {
        bail!(
            "target {} (related block node {}:{}) is currently mounted at '{}' (source '{}') \
             — unconditional safety refusal (cannot be overridden with --force)",
            path.display(),
            first.dev.0,
            first.dev.1,
            first.mount_point,
            first.mount_source
        );
    }

    check_holders_under(sysfs_root, &related).with_context(|| {
        format!(
            "target {} (block {major}:{minor}) is held by an active kernel consumer \
             (cannot be overridden with --force)",
            path.display()
        )
    })?;

    Ok(())
}

/// Unconditionally refuse if `path` (or any parent whole disk / child
/// partition of `path`) is mounted in `/proc/self/mountinfo` or has active
/// kernel holders under `/sys/dev/block/<maj>:<min>/holders/`.
///
/// Never bypassable by `--force`. Safe no-op on regular files.
pub fn check_mounts_and_holders(path: &Path) -> Result<()> {
    let meta = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    if !meta.file_type().is_block_device() {
        return Ok(());
    }
    let (major, minor) = rdev_major_minor(meta.rdev());
    check_mounts_and_holders_with_roots(
        path,
        major,
        minor,
        Path::new("/sys"),
        Path::new("/proc/self/mountinfo"),
    )
}

// ---- Target role, options, and full pre-flight enforcement ---------------

/// Role of the target device in the pending administrative command
/// (drives the role x signature safety matrix).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetRole {
    /// Data disk target in `pool create` or `disk add`.
    DataAdd,
    /// Parity disk target in `pool create`, `disk add`, or `disk replace`.
    Parity,
    /// Replacement target for a failed data disk (`disk replace`).
    DataReplace,
}

/// Caller flags governing non-blank signature handling in
/// [`preflight_check_target`]. Note that mount, holder, `flock`, and `O_EXCL`
/// guards are **unconditional** and ignore `force`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PreflightOpts {
    /// Zero-touch adoption (`--keep-existing-data`): preserves
    /// existing data disk/partition (or verified `External` parity disk).
    pub adopt: bool,
    /// Explicit destructive override (`--force`) for foreign or inactive
    /// Ferraid signatures. Never bypasses mounts, holders, or active locks.
    pub force: bool,
    /// Allow unpartitioned raw data disk (no GPT partitioning).
    pub raw: bool,
    /// True when operating in `MetadataMode::External` (permits zero-touch
    /// `--keep-existing-data` on verified parity disks).
    pub external_mode: bool,
}

/// Permitted action decided by [`preflight_check_target`] from target role, flags, and on-disk signatures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannedAction {
    /// Blank (or forced) data disk: create a standard 1 MiB-aligned GPT Partition 1.
    CreateFreshGpt,
    /// Blank (or forced) unpartitioned raw data disk: bind directly without GPT partitioning.
    UseRawBlank,
    /// Zero-touch adoption: do not repartition or write ferraid metadata.
    AdoptZeroTouch,
    /// Destructive format / rebuild permitted (parity target or data replace target).
    FormatTarget,
}

/// Result of a passing [`preflight_check_target`] inspection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreflightReport {
    pub path: PathBuf,
    pub dev_len: u64,
    pub logical_bs: u64,
    pub is_block_device: bool,
    pub signatures: Vec<ForeignSignature>,
    pub fs_sig: Option<FsSignature>,
    pub action: PlannedAction,
}

fn try_flock_exclusive(file: &File, path: &Path) -> Result<()> {
    if let Err(err) =
        ferraid_core::file_dev::flock_exclusive_nonblocking_udev_tolerant(file.as_raw_fd())
    {
        if err.kind() == io::ErrorKind::WouldBlock {
            bail!(
                "{} is locked by another running ferraid process (flock contention) \
                 — unconditional safety refusal",
                path.display()
            );
        }
        return Err(err).with_context(|| format!("flock(LOCK_EX | LOCK_NB) {}", path.display()));
    }
    Ok(())
}

fn probe_block_o_excl(path: &Path) -> Result<()> {
    // Opening a Linux block device with O_RDONLY | O_EXCL still claims
    // BLK_OPEN_EXCL in the kernel and returns EBUSY if any mount, swap,
    // mdraid, dm, or other exclusive consumer holds it, while granting zero
    // write access (respecting zero-touch `--keep-existing-data`) and crucially NOT
    // triggering IN_CLOSE_WRITE inotify events that cause systemd-udevd 260+
    // to grab a LOCK_EX flock on the block device (e.g. /dev/loop0) right
    // before `format_parity_meta::open_locked_rw` runs.
    match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_EXCL)
        .open(path)
    {
        Ok(_excl_fd) => Ok(()),
        Err(e) if e.raw_os_error() == Some(libc::EBUSY) => {
            bail!(
                "{} is exclusively held by the kernel (O_EXCL returned EBUSY: active mount, \
                 swap, mdraid, or device-mapper) — unconditional safety refusal",
                path.display()
            );
        }
        Err(e) => Err(e).with_context(|| format!("open(O_RDONLY | O_EXCL) {}", path.display())),
    }
}

fn evaluate_policy(
    path: &Path,
    role: TargetRole,
    opts: PreflightOpts,
    signatures: &[ForeignSignature],
) -> Result<PlannedAction> {
    ensure!(
        !(opts.adopt && opts.force),
        "{}: --keep-existing-data and --force are mutually exclusive",
        path.display()
    );

    let has_anchor = signatures
        .iter()
        .any(|s| matches!(s, ForeignSignature::FerraidAnchor { .. }));
    let is_blank = signatures.is_empty();

    let sig_summary = || {
        signatures
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    };

    match role {
        TargetRole::DataAdd => {
            if is_blank {
                if opts.adopt {
                    Ok(PlannedAction::AdoptZeroTouch)
                } else if opts.raw {
                    Ok(PlannedAction::UseRawBlank)
                } else {
                    Ok(PlannedAction::CreateFreshGpt)
                }
            } else if has_anchor {
                if opts.force {
                    Ok(if opts.raw {
                        PlannedAction::UseRawBlank
                    } else {
                        PlannedAction::CreateFreshGpt
                    })
                } else {
                    bail!(
                        "{} contains an existing Ferraid member anchor ({}); \
                         refusing without --force",
                        path.display(),
                        sig_summary()
                    );
                }
            } else if opts.adopt {
                Ok(PlannedAction::AdoptZeroTouch)
            } else if opts.force {
                Ok(if opts.raw {
                    PlannedAction::UseRawBlank
                } else {
                    PlannedAction::CreateFreshGpt
                })
            } else {
                bail!(
                    "{} is not blank (found: {}); pass --keep-existing-data for zero-touch adoption \
                     or --force to wipe",
                    path.display(),
                    sig_summary()
                );
            }
        }
        TargetRole::Parity => {
            if is_blank {
                if opts.external_mode && opts.adopt {
                    Ok(PlannedAction::AdoptZeroTouch)
                } else {
                    Ok(PlannedAction::FormatTarget)
                }
            } else if has_anchor {
                if opts.force {
                    Ok(PlannedAction::FormatTarget)
                } else {
                    bail!(
                        "{} contains an existing Ferraid member anchor ({}); \
                         refusing parity target without --force",
                        path.display(),
                        sig_summary()
                    );
                }
            } else if opts.external_mode && opts.adopt {
                Ok(PlannedAction::AdoptZeroTouch)
            } else if opts.force {
                Ok(PlannedAction::FormatTarget)
            } else {
                bail!(
                    "{} is not blank (found: {}); refusing parity target without --force \
                     (or External --keep-existing-data for verified parity import)",
                    path.display(),
                    sig_summary()
                );
            }
        }
        TargetRole::DataReplace => {
            if is_blank || opts.force {
                Ok(PlannedAction::FormatTarget)
            } else if has_anchor {
                bail!(
                    "{} contains an existing Ferraid member anchor ({}); \
                     refusing replacement target without --force",
                    path.display(),
                    sig_summary()
                );
            } else {
                bail!(
                    "{} is not blank (found: {}); refusing replacement target without --force",
                    path.display(),
                    sig_summary()
                );
            }
        }
    }
}

/// Run the full pre-flight safety pipeline on a single target path:
/// 1. Unconditional mount & sysfs holder guard (`check_mounts_and_holders`)
/// 2. Non-blocking `flock(LOCK_EX | LOCK_NB)` + block-device `O_RDONLY | O_EXCL` probe
/// 3. Strictly read-only signature & filesystem probe
/// 4. Role × signature enforcement matrix
pub fn preflight_check_target(
    path: &Path,
    role: TargetRole,
    opts: PreflightOpts,
) -> Result<PreflightReport> {
    // 1. Unconditional mount & holder checks (NEVER bypassable by --force).
    check_mounts_and_holders(path)?;

    // 2. Open read-only to inspect geometry and take non-blocking flock.
    let file = OpenOptions::new()
        .read(true)
        .open(path)
        .with_context(|| format!("open {} for pre-flight check", path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?;
    let is_block_device = meta.file_type().is_block_device();
    ensure!(
        is_block_device || meta.file_type().is_file(),
        "unsupported target type for {} (expected block device or regular file)",
        path.display()
    );

    try_flock_exclusive(&file, path)?;
    if is_block_device {
        probe_block_o_excl(path)?;
    }

    let geo = backing_geometry(&file)?;
    let dev_len = geo.size_bytes;
    let logical_bs = 1u64 << geo.logical_bs_shift;

    // 3. Strictly read-only signature & filesystem probe.
    let signatures = probe_foreign_signatures(&file, dev_len, logical_bs)?;
    let fs_sig = signatures.iter().find_map(|s| match s {
        ForeignSignature::Filesystem(fs) => Some(fs.clone()),
        _ => None,
    });

    // 4. Enforce role x signature safety matrix.
    let action = evaluate_policy(path, role, opts, &signatures)?;

    Ok(PreflightReport {
        path: path.to_path_buf(),
        dev_len,
        logical_bs,
        is_block_device,
        signatures,
        fs_sig,
        action,
    })
}

// ---- Tests ---------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::gpt::{generate_gpt_uuid, plan_member_gpt, write_gpt_layout};
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta_region::{MEMBER_META_TAIL_BYTES, MetaGeometry, MetaParams};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TmpFile {
        path: PathBuf,
        file: File,
    }

    impl TmpFile {
        fn new(tag: &str, len: u64) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!(
                "ferraid_pf_{}_{}_{tag}.img",
                std::process::id(),
                id
            ));
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .unwrap();
            file.set_len(len).unwrap();
            Self { path, file }
        }
    }

    impl Drop for TmpFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!("ferraid_pfdir_{}_{}_{tag}", std::process::id(), id));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn probe_xfs_ext4_btrfs_luks_zfs_signatures_and_uuids() {
        let uuid_raw: [u8; 16] = [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0x4c, 0xde, 0x8f, 0x10, 0x11, 0x22, 0x33, 0x44,
            0x55, 0x66,
        ];
        let uuid_str = "01234567-89ab-4cde-8f10-112233445566";

        // XFS: "XFSB" @ 0, sb_uuid @ 32..48.
        {
            let tmp = TmpFile::new("xfs", 1 << 20);
            tmp.file.write_all_at(b"XFSB", 0).unwrap();
            tmp.file.write_all_at(&uuid_raw, 32).unwrap();
            let fs = probe_fs_signature(&tmp.file, 1 << 20, 512)
                .unwrap()
                .expect("xfs detected");
            assert_eq!(fs.kind, FsKind::Xfs);
            assert_eq!(fs.uuid, uuid_str);
            let sigs = probe_foreign_signatures(&tmp.file, 1 << 20, 512).unwrap();
            assert!(sigs.contains(&ForeignSignature::Filesystem(fs)));
        }

        // ext4: 0xEF53 LE @ 1080, s_uuid @ 1024 + 104 = 1128..1144.
        {
            let tmp = TmpFile::new("ext4", 1 << 20);
            tmp.file
                .write_all_at(&0xEF53u16.to_le_bytes(), 1080)
                .unwrap();
            tmp.file.write_all_at(&uuid_raw, 1024 + 104).unwrap();
            let fs = probe_fs_signature(&tmp.file, 1 << 20, 512)
                .unwrap()
                .expect("ext4 detected");
            assert_eq!(fs.kind, FsKind::Ext4);
            assert_eq!(fs.uuid, uuid_str);
            let sigs = probe_foreign_signatures(&tmp.file, 1 << 20, 512).unwrap();
            assert!(sigs.contains(&ForeignSignature::Filesystem(fs)));
        }

        // btrfs: "_BHRfS_M" @ 65600, fsid @ 65568..65584.
        {
            let tmp = TmpFile::new("btrfs", 1 << 20);
            tmp.file.write_all_at(&uuid_raw, 65568).unwrap();
            tmp.file.write_all_at(b"_BHRfS_M", 65600).unwrap();
            let fs = probe_fs_signature(&tmp.file, 1 << 20, 512)
                .unwrap()
                .expect("btrfs detected");
            assert_eq!(fs.kind, FsKind::Btrfs);
            assert_eq!(fs.uuid, uuid_str);
            let sigs = probe_foreign_signatures(&tmp.file, 1 << 20, 512).unwrap();
            assert!(sigs.contains(&ForeignSignature::Filesystem(fs)));
        }

        // LUKS1/LUKS2: "LUKS\xba\xbe" @ 0, ASCII uuid @ 168..208.
        {
            let tmp = TmpFile::new("luks", 1 << 20);
            tmp.file.write_all_at(b"LUKS\xba\xbe", 0).unwrap();
            tmp.file.write_all_at(&2u16.to_be_bytes(), 6).unwrap();
            tmp.file.write_all_at(uuid_str.as_bytes(), 168).unwrap();
            let fs = probe_fs_signature(&tmp.file, 1 << 20, 512)
                .unwrap()
                .expect("luks detected");
            assert_eq!(fs.kind, FsKind::Luks);
            assert_eq!(fs.uuid, uuid_str);
            let sigs = probe_foreign_signatures(&tmp.file, 1 << 20, 512).unwrap();
            assert!(sigs.contains(&ForeignSignature::Filesystem(fs)));
        }

        // ZFS: uberblock magic 0x00BAB10C @ 128 KiB + 4 KiB.
        {
            let tmp = TmpFile::new("zfs", 512 << 10);
            let ub_off = (128 << 10) + 4096;
            tmp.file
                .write_all_at(&0x00BA_B10Cu64.to_le_bytes(), ub_off)
                .unwrap();
            tmp.file
                .write_all_at(&42u64.to_le_bytes(), ub_off + 16)
                .unwrap();
            tmp.file
                .write_all_at(&0xDEAD_BEEF_CAFE_0123u64.to_le_bytes(), ub_off + 24)
                .unwrap();
            let fs = probe_fs_signature(&tmp.file, 512 << 10, 512)
                .unwrap()
                .expect("zfs detected");
            assert_eq!(fs.kind, FsKind::Zfs);
            assert_eq!(fs.uuid, "deadbeefcafe0123");
            let sigs = probe_foreign_signatures(&tmp.file, 512 << 10, 512).unwrap();
            assert!(sigs.contains(&ForeignSignature::Filesystem(fs)));
        }

        // Offset probe (`probe_fs_signature_at_offset`) @ 1 MiB slice base.
        {
            let base = 1u64 << 20;
            let slice_len = 512u64 << 10;
            let tmp = TmpFile::new("xfs_off", base + slice_len);
            tmp.file.write_all_at(b"XFSB", base).unwrap();
            tmp.file.write_all_at(&uuid_raw, base + 32).unwrap();
            assert_eq!(
                probe_fs_signature(&tmp.file, base + slice_len, 512).unwrap(),
                None
            );
            let fs = probe_fs_signature_at_offset(&tmp.file, base, slice_len)
                .unwrap()
                .expect("offset xfs detected");
            assert_eq!(fs.kind, FsKind::Xfs);
            assert_eq!(fs.uuid, uuid_str);
        }
    }

    #[test]
    fn probe_mbr_gpt_lvm2_mdadm_and_ferraid_anchors() {
        // Legacy MBR @ 510.
        {
            let tmp = TmpFile::new("mbr", 1 << 20);
            tmp.file.write_all_at(&[0x55, 0xAA], 510).unwrap();
            let sigs = probe_foreign_signatures(&tmp.file, 1 << 20, 512).unwrap();
            assert_eq!(sigs, vec![ForeignSignature::Mbr { protective: false }]);
        }

        // LVM2 PV ("LABELONE" @ 512) + mdadm (0xA92B4EFC @ 4096).
        {
            let tmp = TmpFile::new("lvm_md", 1 << 20);
            tmp.file.write_all_at(b"LABELONE", 512).unwrap();
            tmp.file
                .write_all_at(&0xA92B_4EFCu32.to_le_bytes(), 4096)
                .unwrap();
            let sigs = probe_foreign_signatures(&tmp.file, 1 << 20, 512).unwrap();
            assert!(sigs.contains(&ForeignSignature::Lvm2Pv));
            assert!(sigs.contains(&ForeignSignature::Mdadm { offset: 4096 }));
        }

        // Direct v2 dedicated-partition Ferraid anchor at aligned_end - 4096 (e.g. kernel Partition 2).
        {
            let len = 1 << 20;
            let tmp = TmpFile::new("anchor_v2_direct", len);
            let dev = FileDev::open(&tmp.path, true).unwrap();
            let ag = Guid([0x11; 32]);
            let dg = Guid([0x22; 32]);
            let geom = MetaGeometry::dedicated_data_partition(
                len,
                MetaParams {
                    config_slot_bytes: 16 << 10,
                },
            )
            .unwrap();
            smol::block_on(geom.write_anchor_v2(&dev, ag, dg, MemberRole::Data)).unwrap();

            let sigs = probe_foreign_signatures(&tmp.file, len, 512).unwrap();
            assert_eq!(
                sigs,
                vec![ForeignSignature::FerraidAnchor {
                    array_guid: ag,
                    disk_guid: dg,
                    role: MemberRole::Data,
                    format_version: 2,
                    in_gpt_part: None,
                }]
            );
        }

        // GPT disk with child FERRAID_META_TYPE_GUID Partition 2 holding a v2 anchor.
        {
            let dev_len = 32 << 20;
            let lbs = 512u64;
            let tmp = TmpFile::new("gpt_anchor_v2", dev_len);
            let disk_guid = generate_gpt_uuid().unwrap();
            let specs = plan_member_gpt(
                dev_len,
                lbs,
                MemberRole::Parity,
                "ferraid-parity-poolx",
                "poolx",
                MEMBER_META_TAIL_BYTES,
            )
            .unwrap();
            let table = write_gpt_layout(&tmp.file, dev_len, lbs, disk_guid, &specs).unwrap();
            let p2 = table.partition(2).unwrap();
            let p2_off = p2.start_bytes(lbs);
            let p2_len = p2.len_bytes(lbs);

            let dev = FileDev::open(&tmp.path, true).unwrap();
            let p2_win = ferraid_core::dev_adapters::WindowedDev::new(dev, p2_off, p2_len).unwrap();
            let geom = MetaGeometry::dedicated_partition(
                p2_len,
                table.partition(1).unwrap().len_bytes(lbs),
                1 << 20,
                MetaParams::default(),
            )
            .unwrap();
            let ag = Guid([0xAA; 32]);
            let dg = Guid([0xBB; 32]);
            smol::block_on(geom.write_anchor_v2(&p2_win, ag, dg, MemberRole::Parity)).unwrap();

            let sigs = probe_foreign_signatures(&tmp.file, dev_len, lbs).unwrap();
            assert!(sigs.contains(&ForeignSignature::Mbr { protective: true }));
            assert!(sigs.contains(&ForeignSignature::Gpt {
                primary: true,
                backup: true,
                disk_guid: Some(table.disk_guid_str()),
            }));
            assert!(sigs.contains(&ForeignSignature::FerraidAnchor {
                array_guid: ag,
                disk_guid: dg,
                role: MemberRole::Parity,
                format_version: 2,
                in_gpt_part: Some(2),
            }));
        }
    }

    #[test]
    fn dedup_canonical_devices_and_parent_child_conflicts() {
        let dir = TmpDir::new("dedup");
        let f1 = dir.path.join("d0.img");
        let f2 = dir.path.join("d1.img");
        let sym1 = dir.path.join("d0_symlink.img");
        let hard1 = dir.path.join("d0_hardlink.img");
        File::create(&f1).unwrap().set_len(4096).unwrap();
        File::create(&f2).unwrap().set_len(4096).unwrap();
        std::os::unix::fs::symlink(&f1, &sym1).unwrap();
        fs::hard_link(&f1, &hard1).unwrap();

        // Distinct files pass.
        dedup_canonical_devices(&[f1.clone(), f2.clone()]).unwrap();
        // Same path twice rejected.
        assert!(dedup_canonical_devices(&[f1.clone(), f1.clone()]).is_err());
        // Symlink to same file rejected.
        assert!(dedup_canonical_devices(&[f1.clone(), sym1]).is_err());
        // Hardlink to same inode rejected.
        assert!(dedup_canonical_devices(&[f1, hard1]).is_err());

        // Block device duplicate (major, minor) rejected.
        let dup_block = vec![
            CanonicalDeviceInfo {
                path: PathBuf::from("/dev/sda"),
                id: CanonicalDevId::Block { major: 8, minor: 0 },
                parent: None,
            },
            CanonicalDeviceInfo {
                path: PathBuf::from("/dev/disk/by-id/ata-DISK0"),
                id: CanonicalDevId::Block { major: 8, minor: 0 },
                parent: None,
            },
        ];
        assert!(check_canonical_device_conflicts(&dup_block).is_err());

        // Parent whole-disk + child partition together rejected (either order).
        let parent_child = vec![
            CanonicalDeviceInfo {
                path: PathBuf::from("/dev/sda"),
                id: CanonicalDevId::Block { major: 8, minor: 0 },
                parent: None,
            },
            CanonicalDeviceInfo {
                path: PathBuf::from("/dev/sda1"),
                id: CanonicalDevId::Block { major: 8, minor: 1 },
                parent: Some((8, 0)),
            },
        ];
        let err = check_canonical_device_conflicts(&parent_child).unwrap_err();
        assert!(format!("{err:#}").contains("partition of"));

        let child_parent = vec![parent_child[1].clone(), parent_child[0].clone()];
        assert!(check_canonical_device_conflicts(&child_parent).is_err());

        // Two distinct partitions of the same parent (without the whole disk) pass.
        let two_parts = vec![
            CanonicalDeviceInfo {
                path: PathBuf::from("/dev/sda1"),
                id: CanonicalDevId::Block { major: 8, minor: 1 },
                parent: Some((8, 0)),
            },
            CanonicalDeviceInfo {
                path: PathBuf::from("/dev/sda2"),
                id: CanonicalDevId::Block { major: 8, minor: 2 },
                parent: Some((8, 0)),
            },
        ];
        check_canonical_device_conflicts(&two_parts).unwrap();
    }

    #[test]
    fn mountinfo_and_sysfs_holders_blocking_unconditional() {
        let dir = TmpDir::new("sysfs");
        let sysfs = dir.path.join("sys");

        // Build synthetic sysfs hierarchy for whole disk sda (8:0) with child sda1 (8:1).
        let sda_dir = sysfs.join("devices/block/sda");
        let sda1_dir = sda_dir.join("sda1");
        fs::create_dir_all(sda_dir.join("holders")).unwrap();
        fs::create_dir_all(sda1_dir.join("holders")).unwrap();
        fs::write(sda_dir.join("dev"), "8:0\n").unwrap();
        fs::write(sda1_dir.join("dev"), "8:1\n").unwrap();
        fs::write(sda1_dir.join("partition"), "1\n").unwrap();

        let dev_block = sysfs.join("dev/block");
        fs::create_dir_all(&dev_block).unwrap();
        std::os::unix::fs::symlink(&sda_dir, dev_block.join("8:0")).unwrap();
        std::os::unix::fs::symlink(&sda1_dir, dev_block.join("8:1")).unwrap();

        // Mountinfo where child 8:1 is mounted at /mnt/data.
        let mountinfo_path = dir.path.join("mountinfo");
        fs::write(
            &mountinfo_path,
            "36 29 8:1 / /mnt/data rw,relatime shared:1 - xfs /dev/sda1 rw\n\
             40 29 0:55 / /mnt/btrfs rw,relatime - btrfs /dev/sdb1 rw\n",
        )
        .unwrap();

        // Targeting child 8:1 is refused.
        assert!(
            check_mounts_and_holders_with_roots(
                Path::new("/dev/sda1"),
                8,
                1,
                &sysfs,
                &mountinfo_path
            )
            .is_err()
        );
        // Targeting parent whole disk 8:0 is ALSO refused because child 8:1 is mounted!
        assert!(
            check_mounts_and_holders_with_roots(
                Path::new("/dev/sda"),
                8,
                0,
                &sysfs,
                &mountinfo_path
            )
            .is_err()
        );

        // Clear mountinfo -> clean when no holders.
        fs::write(&mountinfo_path, "").unwrap();
        check_mounts_and_holders_with_roots(Path::new("/dev/sda"), 8, 0, &sysfs, &mountinfo_path)
            .unwrap();
        check_mounts_and_holders_with_roots(Path::new("/dev/sda1"), 8, 1, &sysfs, &mountinfo_path)
            .unwrap();

        // Add dm-0 holder under sda1/holders/ -> blocks BOTH sda1 and parent sda!
        fs::write(sda1_dir.join("holders/dm-0"), "").unwrap();
        assert!(
            check_mounts_and_holders_with_roots(
                Path::new("/dev/sda1"),
                8,
                1,
                &sysfs,
                &mountinfo_path
            )
            .is_err()
        );
        assert!(
            check_mounts_and_holders_with_roots(
                Path::new("/dev/sda"),
                8,
                0,
                &sysfs,
                &mountinfo_path
            )
            .is_err()
        );

        // btrfs anonymous st_dev (0:55) matched via mount_source resolution.
        let mut target_sdb1 = BTreeSet::new();
        target_sdb1.insert((8, 17));
        let conflicts = find_mountinfo_conflicts(
            "40 29 0:55 / /mnt/btrfs rw - btrfs /dev/sdb1 rw\n",
            &target_sdb1,
            |src| (src == "/dev/sdb1").then_some((8, 17)),
        );
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].mount_point, "/mnt/btrfs");
    }

    #[test]
    fn flock_contention_refused_even_with_force() {
        let tmp = TmpFile::new("flock", 1 << 20);
        let held = FileDev::open_locked(&tmp.path).unwrap();

        let err = preflight_check_target(
            &tmp.path,
            TargetRole::Parity,
            PreflightOpts {
                force: true,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("flock contention"));

        drop(held);
        // After releasing lock, blank target passes.
        let rep = preflight_check_target(&tmp.path, TargetRole::Parity, PreflightOpts::default())
            .unwrap();
        assert_eq!(rep.action, PlannedAction::FormatTarget);
    }

    #[test]
    fn enforcement_policy_matrix() {
        // Prepare 3 regular-file fixtures: Blank, XFS (foreign), Ferraid Anchor.
        let blank = TmpFile::new("mat_blank", 1 << 20);

        let foreign = TmpFile::new("mat_xfs", 1 << 20);
        foreign.file.write_all_at(b"XFSB", 0).unwrap();
        foreign.file.write_all_at(&[0x5A; 16], 32).unwrap();

        let anchored = TmpFile::new("mat_anchor", 1 << 20);
        {
            let dev = FileDev::open(&anchored.path, true).unwrap();
            let geom = MetaGeometry::dedicated_data_partition(
                1 << 20,
                MetaParams {
                    config_slot_bytes: 16 << 10,
                },
            )
            .unwrap();
            smol::block_on(geom.write_anchor_v2(
                &dev,
                Guid([1; 32]),
                Guid([2; 32]),
                MemberRole::Parity,
            ))
            .unwrap();
        }

        let default = PreflightOpts::default();
        let adopt = PreflightOpts {
            adopt: true,
            ..Default::default()
        };
        let force = PreflightOpts {
            force: true,
            ..Default::default()
        };
        let raw = PreflightOpts {
            raw: true,
            ..Default::default()
        };
        let ext_adopt = PreflightOpts {
            adopt: true,
            external_mode: true,
            ..Default::default()
        };
        let both = PreflightOpts {
            adopt: true,
            force: true,
            ..Default::default()
        };

        // --- Row 1: DataAdd (create / add) ---
        assert_eq!(
            preflight_check_target(&blank.path, TargetRole::DataAdd, default)
                .unwrap()
                .action,
            PlannedAction::CreateFreshGpt
        );
        assert_eq!(
            preflight_check_target(&blank.path, TargetRole::DataAdd, raw)
                .unwrap()
                .action,
            PlannedAction::UseRawBlank
        );
        // Foreign on DataAdd: refused by default; allowed with --keep-existing-data (zero-touch) or --force (wipe).
        assert!(preflight_check_target(&foreign.path, TargetRole::DataAdd, default).is_err());
        let adopted_rep =
            preflight_check_target(&foreign.path, TargetRole::DataAdd, adopt).unwrap();
        assert_eq!(adopted_rep.action, PlannedAction::AdoptZeroTouch);
        assert_eq!(adopted_rep.fs_sig.as_ref().unwrap().kind, FsKind::Xfs);
        assert_eq!(
            preflight_check_target(&foreign.path, TargetRole::DataAdd, force)
                .unwrap()
                .action,
            PlannedAction::CreateFreshGpt
        );
        // Existing Ferraid anchor on DataAdd: refused by default AND refused with --keep-existing-data; needs --force.
        assert!(preflight_check_target(&anchored.path, TargetRole::DataAdd, default).is_err());
        assert!(preflight_check_target(&anchored.path, TargetRole::DataAdd, adopt).is_err());
        assert_eq!(
            preflight_check_target(&anchored.path, TargetRole::DataAdd, force)
                .unwrap()
                .action,
            PlannedAction::CreateFreshGpt
        );
        // Mutual exclusion of --keep-existing-data && --force.
        assert!(preflight_check_target(&foreign.path, TargetRole::DataAdd, both).is_err());

        // --- Row 2: Parity (create / add / replace) ---
        assert_eq!(
            preflight_check_target(&blank.path, TargetRole::Parity, default)
                .unwrap()
                .action,
            PlannedAction::FormatTarget
        );
        assert!(preflight_check_target(&foreign.path, TargetRole::Parity, default).is_err());
        assert!(preflight_check_target(&foreign.path, TargetRole::Parity, adopt).is_err());
        assert_eq!(
            preflight_check_target(&foreign.path, TargetRole::Parity, ext_adopt)
                .unwrap()
                .action,
            PlannedAction::AdoptZeroTouch
        );
        assert_eq!(
            preflight_check_target(&foreign.path, TargetRole::Parity, force)
                .unwrap()
                .action,
            PlannedAction::FormatTarget
        );
        assert!(preflight_check_target(&anchored.path, TargetRole::Parity, default).is_err());
        assert!(preflight_check_target(&anchored.path, TargetRole::Parity, ext_adopt).is_err());
        assert_eq!(
            preflight_check_target(&anchored.path, TargetRole::Parity, force)
                .unwrap()
                .action,
            PlannedAction::FormatTarget
        );

        // --- Row 3: DataReplace ---
        assert_eq!(
            preflight_check_target(&blank.path, TargetRole::DataReplace, default)
                .unwrap()
                .action,
            PlannedAction::FormatTarget
        );
        assert!(preflight_check_target(&foreign.path, TargetRole::DataReplace, default).is_err());
        assert!(preflight_check_target(&foreign.path, TargetRole::DataReplace, adopt).is_err());
        assert_eq!(
            preflight_check_target(&foreign.path, TargetRole::DataReplace, force)
                .unwrap()
                .action,
            PlannedAction::FormatTarget
        );
        assert!(preflight_check_target(&anchored.path, TargetRole::DataReplace, default).is_err());
        assert_eq!(
            preflight_check_target(&anchored.path, TargetRole::DataReplace, force)
                .unwrap()
                .action,
            PlannedAction::FormatTarget
        );
    }
}
