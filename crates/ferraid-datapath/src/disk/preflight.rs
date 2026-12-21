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
//! 3. Strictly read-only signature probing (`probe_foreign_signatures`) covering
//!    Ferraid v2 metadata (`SealedPage` Config/Intent headers and GPT
//!    `FERRAID_{META,INTENT,PARITY}_TYPE_GUID` partitions), Protective/Legacy
//!    MBR, Primary/Backup GPT, XFS, ext2/3/4, btrfs, LUKS1/LUKS2, ZFS, LVM2 PV,
//!    and mdadm.
//! 4. Role × signature enforcement policy matrix.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File};
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ferraid_core::blockdev::{AlignedBuf, BlockDev};
use ferraid_core::config_store::read_best;
use ferraid_core::file_dev::FileDev;
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_core::format::sealed::{FORMAT_MAGIC, FORMAT_VERSION, PAGE_SIZE, PageRole, SealedPage};
use ferraid_core::intent::IntentHeaderPage;
use ferraid_core::meta::{FsKind, FsSignature, Guid};

use crate::disk::device::{
    AccessKind, BackingOpenError, DeviceKey, ExclusiveBacking, collect_related_block_devs_in,
    device_key_for, open_exclusive_backing, rdev_major_minor, read_aligned_at,
    read_sysfs_holders_in, resolve_parent_dev_num_in,
};
use crate::disk::gpt::{
    FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES,
    probe_gpt,
};
use crate::disk::mountinfo::find_mounts_for_devs;
#[cfg(test)]
use crate::disk::mountinfo::parse_mountinfo_for_devs;
use crate::disk::planner::PlanError;

// ---- Read-only signature probing -----------------------------------------

/// Specific Ferraid v2 metadata or partition signature detected on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FerraidMetaKind {
    /// Authenticated `SealedPage<ConfigPage>` (`PageRole::Config`).
    Config,
    /// Authenticated `SealedPage<IntentHeaderPage>` (`PageRole::IntentHeader`).
    Intent,
    /// GPT partition typed `FERRAID_META_TYPE_GUID` without valid `ConfigPage`.
    MetaPartition,
    /// GPT partition typed `FERRAID_INTENT_TYPE_GUID` without valid `IntentHeaderPage`.
    IntentPartition,
    /// GPT partition typed `FERRAID_PARITY_TYPE_GUID`.
    ParityPartition,
}

/// One on-disk signature discovered read-only by [`probe_foreign_signatures`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForeignSignature {
    /// Existing Ferraid v2 metadata (`FERRMD02` sealed pages or Ferraid GPT
    /// partition type GUIDs), either directly on this device/partition
    /// (`in_gpt_part: None`) or inside a child GPT partition (`in_gpt_part: Some(n)`).
    FerraidMetadata {
        kind: FerraidMetaKind,
        array_guid: Option<Guid>,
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
            ForeignSignature::FerraidMetadata {
                kind,
                array_guid,
                in_gpt_part,
            } => {
                let what = match kind {
                    FerraidMetaKind::Config => "config",
                    FerraidMetaKind::Intent => "intent log",
                    FerraidMetaKind::MetaPartition => "metadata partition",
                    FerraidMetaKind::IntentPartition => "intent partition",
                    FerraidMetaKind::ParityPartition => "parity partition",
                };
                match (in_gpt_part, array_guid) {
                    (Some(p), Some(g)) => {
                        write!(f, "ferraid {what} in GPT part {p} (array {g})")
                    }
                    (Some(p), None) => write!(f, "ferraid {what} in GPT part {p}"),
                    (None, Some(g)) => write!(f, "ferraid {what} (array {g})"),
                    (None, None) => write!(f, "ferraid {what}"),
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
    logical_bs: u64,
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
    read_aligned_at(file, logical_bs, abs, buf)
        .with_context(|| format!("read signature probe @ {abs} ({} B)", buf.len()))?;
    Ok(true)
}

fn probe_xfs(file: &File, logical_bs: u64, base: u64, len: u64) -> Result<Option<FsSignature>> {
    let mut sb = [0u8; 48];
    if !read_probe_slice(file, logical_bs, base, len, 0, &mut sb)? {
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

fn probe_ext(file: &File, logical_bs: u64, base: u64, len: u64) -> Result<Option<FsSignature>> {
    // ext2/3/4 superblock sits at byte offset 1024:
    //   s_magic @ 1024 + 56  = 1080 (0xEF53 LE)
    //   s_uuid  @ 1024 + 104 = 1128..1144 (16 B)
    let mut sb = [0u8; 120];
    if !read_probe_slice(file, logical_bs, base, len, 1024, &mut sb)? {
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

fn probe_btrfs(file: &File, logical_bs: u64, base: u64, len: u64) -> Result<Option<FsSignature>> {
    // Primary btrfs superblock @ 65536:
    //   fsid  @ 65536 + 32 = 65568..65584 (16 B)
    //   magic @ 65536 + 64 = 65600..65608 ("_BHRfS_M")
    let mut sb = [0u8; 72];
    if !read_probe_slice(file, logical_bs, base, len, 65536, &mut sb)? {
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

fn probe_luks(file: &File, logical_bs: u64, base: u64, len: u64) -> Result<Option<FsSignature>> {
    // LUKS1 & LUKS2 header: magic "LUKS\xba\xbe" @ 0..6, ASCII uuid[40] @ 168..208.
    let mut magic = [0u8; 6];
    if !read_probe_slice(file, logical_bs, base, len, 0, &mut magic)? {
        return Ok(None);
    }
    if &magic != b"LUKS\xba\xbe" {
        return Ok(None);
    }
    let mut uuid_buf = [0u8; 40];
    let uuid = if read_probe_slice(file, logical_bs, base, len, 168, &mut uuid_buf)? {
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

fn probe_zfs(file: &File, logical_bs: u64, base: u64, len: u64) -> Result<Option<FsSignature>> {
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
    if !read_probe_slice(file, logical_bs, base, len, UBERBLOCK_BASE, &mut buf)? {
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

type FsProbeFn = fn(&File, u64, u64, u64) -> Result<Option<FsSignature>>;
const FS_PROBES: [FsProbeFn; 5] = [probe_xfs, probe_ext, probe_btrfs, probe_luks, probe_zfs];

fn probe_mbr(file: &File, logical_bs: u64, dev_len: u64) -> Result<Option<bool>> {
    let mut mbr = [0u8; 512];
    if !read_probe_slice(file, logical_bs, 0, dev_len, 0, &mut mbr)? {
        return Ok(None);
    }
    if mbr[510] != 0x55 || mbr[511] != 0xAA {
        return Ok(None);
    }
    let protective = (0..4).any(|i| mbr[446 + i * 16 + 4] == 0xEE);
    Ok(Some(protective))
}

fn probe_lvm2(file: &File, logical_bs: u64, dev_len: u64) -> Result<bool> {
    // Primary LVM2 PV label sits at sector 1 (offset 512) with "LABELONE".
    let mut hdr = [0u8; 32];
    if read_probe_slice(file, logical_bs, 0, dev_len, 512, &mut hdr)? && &hdr[0..8] == b"LABELONE" {
        return Ok(true);
    }
    // LVM2 also permits label placement in sectors 0, 2, or 3 with type "LVM2 001".
    for sector in [0u64, 2, 3] {
        if read_probe_slice(file, logical_bs, 0, dev_len, sector * 512, &mut hdr)?
            && &hdr[0..8] == b"LABELONE"
            && &hdr[24..32] == b"LVM2 001"
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn probe_mdadm(file: &File, logical_bs: u64, dev_len: u64) -> Result<Option<u64>> {
    const MD_SB_MAGIC: u32 = 0xA92B_4EFC;

    // mdadm v1.2 superblock @ 4096.
    let mut sb = [0u8; 8];
    if read_probe_slice(file, logical_bs, 0, dev_len, 4096, &mut sb)?
        && u32::from_le_bytes(sb[0..4].try_into().unwrap()) == MD_SB_MAGIC
    {
        return Ok(Some(4096));
    }
    // mdadm v1.1 superblock @ 0 (also require major_version == 1 to avoid false hits).
    if read_probe_slice(file, logical_bs, 0, dev_len, 0, &mut sb)?
        && u32::from_le_bytes(sb[0..4].try_into().unwrap()) == MD_SB_MAGIC
        && u32::from_le_bytes(sb[4..8].try_into().unwrap()) == 1
    {
        return Ok(Some(0));
    }
    // mdadm v1.0 superblock @ align_down(dev_len - 8192, 4096).
    if dev_len >= 16384 {
        let tail_off = ferraid_core::layout::align_down(dev_len - 8192, 4096);
        if tail_off != 4096
            && read_probe_slice(file, logical_bs, 0, dev_len, tail_off, &mut sb)?
            && u32::from_le_bytes(sb[0..4].try_into().unwrap()) == MD_SB_MAGIC
            && u32::from_le_bytes(sb[4..8].try_into().unwrap()) == 1
        {
            return Ok(Some(tail_off));
        }
    }
    Ok(None)
}

pub(crate) fn probe_sealed_config_or_intent(
    file: &File,
    logical_bs: u64,
    fdev: &FileDev,
    base: u64,
    len: u64,
) -> Option<(FerraidMetaKind, Option<Guid>)> {
    if len >= CONFIG_MIN_BYTES
        && let Ok(slice) = fdev.slice(base, CONFIG_MIN_BYTES)
        && let Ok(Some(decoded)) = smol::block_on(read_best(&slice, None))
    {
        return Some((
            FerraidMetaKind::Config,
            Some(decoded.meta.array_guid.as_guid()),
        ));
    }
    let slots = if len >= (PAGE_SIZE * 2) as u64 {
        2
    } else if len >= PAGE_SIZE as u64 {
        1
    } else {
        0
    };
    let mut page_buf = AlignedBuf::new(PAGE_SIZE);
    for slot in 0..slots {
        let off = base + (slot * PAGE_SIZE) as u64;
        if read_aligned_at(file, logical_bs, off, page_buf.as_mut_slice()).is_ok()
            && let Some(hdr) = SealedPage::open::<IntentHeaderPage>(page_buf.as_slice())
            && hdr.magic == FORMAT_MAGIC
            && hdr.format_version.get() == FORMAT_VERSION
            && hdr.role == PageRole::IntentHeader as u8
        {
            return Some((
                FerraidMetaKind::Intent,
                Some(Guid::from_bytes(hdr.array_guid)),
            ));
        }
    }
    None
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
    let align = u32::try_from(logical_bs.max(512)).unwrap_or(4096);
    let fdev = file
        .try_clone()
        .and_then(|f| FileDev::from_file_with_align(f, align))
        .context("clone fd for signature probe")?;

    // 1. Direct Ferraid ConfigPage / IntentHeaderPage at the head of this device/partition.
    if let Some((kind, array_guid)) =
        probe_sealed_config_or_intent(file, logical_bs, &fdev, 0, fdev.len_bytes())
    {
        sigs.push(ForeignSignature::FerraidMetadata {
            kind,
            array_guid,
            in_gpt_part: None,
        });
    }

    // 2. Protective / Legacy MBR @ 510.
    if let Some(protective) = probe_mbr(file, logical_bs, dev_len)? {
        sigs.push(ForeignSignature::Mbr { protective });
    }

    // 3. Primary & Backup GPT ("EFI PART") + child Ferraid GPT partitions.
    let gpt_probe = probe_gpt(file, dev_len, logical_bs)?;
    if gpt_probe.primary_sig || gpt_probe.backup_sig || gpt_probe.table.is_some() {
        sigs.push(ForeignSignature::Gpt {
            primary: gpt_probe.primary_sig,
            backup: gpt_probe.backup_sig,
            disk_guid: gpt_probe.table.as_ref().map(|g| g.disk_guid_str()),
        });
    }
    if let Some(ref gpt) = gpt_probe.table {
        for part in gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES) {
            let p_base = part.start_bytes(logical_bs);
            let p_len = part.len_bytes(logical_bs);
            let (kind, array_guid) = if p_base.checked_add(p_len).is_some_and(|end| end <= dev_len)
            {
                probe_sealed_config_or_intent(file, logical_bs, &fdev, p_base, p_len)
                    .unwrap_or((FerraidMetaKind::MetaPartition, None))
            } else {
                (FerraidMetaKind::MetaPartition, None)
            };
            sigs.push(ForeignSignature::FerraidMetadata {
                kind,
                array_guid,
                in_gpt_part: Some(part.part_num),
            });
        }
        for part in gpt.find_by_type(&FERRAID_INTENT_TYPE_GUID_BYTES) {
            let p_base = part.start_bytes(logical_bs);
            let p_len = part.len_bytes(logical_bs);
            let (kind, array_guid) = if p_base.checked_add(p_len).is_some_and(|end| end <= dev_len)
            {
                probe_sealed_config_or_intent(file, logical_bs, &fdev, p_base, p_len)
                    .unwrap_or((FerraidMetaKind::IntentPartition, None))
            } else {
                (FerraidMetaKind::IntentPartition, None)
            };
            sigs.push(ForeignSignature::FerraidMetadata {
                kind,
                array_guid,
                in_gpt_part: Some(part.part_num),
            });
        }
        for part in gpt.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES) {
            sigs.push(ForeignSignature::FerraidMetadata {
                kind: FerraidMetaKind::ParityPartition,
                array_guid: None,
                in_gpt_part: Some(part.part_num),
            });
        }
    }

    // 4. Filesystems & crypto containers (XFS, ext2/3/4, btrfs, LUKS, ZFS).
    for probe in FS_PROBES {
        if let Some(fs) = probe(file, logical_bs, 0, dev_len)? {
            sigs.push(ForeignSignature::Filesystem(fs));
        }
    }

    // 5. LVM2 PV & mdadm superblocks.
    if probe_lvm2(file, logical_bs, dev_len)? {
        sigs.push(ForeignSignature::Lvm2Pv);
    }
    if let Some(offset) = probe_mdadm(file, logical_bs, dev_len)? {
        sigs.push(ForeignSignature::Mdadm { offset });
    }

    Ok(sigs)
}

// ---- Canonical device deduplication & parent/child conflict checks -------

/// Resolved identity and optional parent block device for one input path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalDeviceInfo {
    pub path: PathBuf,
    pub id: DeviceKey,
    /// For a partition block device, its parent whole-disk `(major, minor)`.
    pub parent: Option<(u32, u32)>,
}

/// Pure conflict checker behind [`dedup_canonical_devices`]: rejects any
/// duplicate canonical device identity OR parent whole-disk paired with one of
/// its child partitions.
pub fn check_canonical_device_conflicts(devices: &[CanonicalDeviceInfo]) -> Result<()> {
    let mut seen: BTreeMap<DeviceKey, &Path> = BTreeMap::new();
    for dev in devices {
        if let Some(prev) = seen.insert(dev.id, dev.path.as_path()) {
            return Err(PlanError::PreFlightFailed(format!(
                "duplicate device: '{}' and '{}' resolve to the same {}",
                prev.display(),
                dev.path.display(),
                dev.id
            ))
            .into());
        }
    }

    for dev in devices {
        if let Some((pmaj, pmin)) = dev.parent {
            let parent_id = DeviceKey::Block(pmaj, pmin);
            if let Some(parent_path) = seen.get(&parent_id) {
                return Err(PlanError::PreFlightFailed(format!(
                    "conflicting whole-disk and partition targets: '{}' ({}) is a partition of '{}' ({parent_id})",
                    dev.path.display(),
                    dev.id,
                    parent_path.display()
                ))
                .into());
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
        let Some((id, (major, minor), is_block)) = device_key_for(&meta) else {
            return Err(BackingOpenError::NotBlockOrFile { path: path.clone() }.into());
        };
        let parent = is_block
            .then(|| resolve_parent_dev_num_in(sysfs_root, major, minor))
            .flatten();
        infos.push(CanonicalDeviceInfo {
            path: path.clone(),
            id,
            parent,
        });
    }
    check_canonical_device_conflicts(&infos)
}

// ---- Unconditional mount & sysfs holder guards ---------------------------

fn check_holders_under(sysfs_root: &Path, related_devs: &BTreeSet<(u32, u32)>) -> Result<()> {
    for &(maj, min) in related_devs {
        let names = read_sysfs_holders_in(sysfs_root, maj, min);
        if !names.is_empty() {
            return Err(PlanError::PreFlightFailed(format!(
                "block device {maj}:{min} has active kernel holder(s): {} \
                 (dm-crypt/LVM/mdraid/zfs/ublk) — unconditional safety refusal",
                names.join(", ")
            ))
            .into());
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
    let related = collect_related_block_devs_in(sysfs_root, major, minor);

    let conflicts = find_mounts_for_devs(mountinfo_path, &related)?;
    if let Some(first) = conflicts.first() {
        return Err(PlanError::PreFlightFailed(format!(
            "target {} (related block node {}:{}) is currently mounted at '{}' (source '{}') \
             — unconditional safety refusal (cannot be overridden with --force)",
            path.display(),
            first.dev.0,
            first.dev.1,
            first.entry.mountpoint,
            first.entry.source
        ))
        .into());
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

/// Unconditionally refuse if `backing` (or any parent whole disk / child
/// partition of `backing`) is mounted in `/proc/self/mountinfo` or has active
/// kernel holders under `/sys/dev/block/<maj>:<min>/holders/`, using the
/// opened descriptor's `dev_num()` (zero path-based TOCTOU).
///
/// Never bypassable by `--force`. Safe no-op on regular files.
pub fn check_mounts_and_holders_for_backing<M: AccessKind>(
    path: &Path,
    backing: &ExclusiveBacking<M>,
) -> Result<()> {
    if !backing.is_block() {
        return Ok(());
    }
    let (major, minor) = backing.dev_num();
    check_mounts_and_holders_with_roots(
        path,
        major,
        minor,
        Path::new("/sys"),
        Path::new("/proc/self/mountinfo"),
    )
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

// ---- Shared pure signature classification --------------------------------

/// Pure classification of probed [`ForeignSignature`]s shared by preflight
/// enforcement ([`evaluate_policy`]) and anti-TOCTOU plan derivation
/// ([`crate::disk::planner`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignatureSummary {
    pub is_blank: bool,
    pub has_ferraid: bool,
    pub has_lvm2: bool,
    pub has_mdadm: bool,
    pub has_legacy_mbr: bool,
    pub has_gpt: bool,
    pub fs_sig: Option<FsSignature>,
}

impl SignatureSummary {
    /// True when the disk contains signatures incompatible with
    /// `--keep-existing-data` adoption (Ferraid metadata, LVM2 PV, mdadm
    /// superblock, or legacy non-protective MBR).
    pub fn blocks_adopt(&self) -> bool {
        self.has_ferraid || self.has_lvm2 || self.has_mdadm || self.has_legacy_mbr
    }

    /// True when the disk carries non-blank adoptable existing data
    /// (a direct filesystem or clean GPT without Ferraid/LVM2/mdadm/legacy MBR).
    pub fn is_adoptable_existing(&self) -> bool {
        !self.is_blank && !self.blocks_adopt() && (self.fs_sig.is_some() || self.has_gpt)
    }
}

/// Classify a slice of probed [`ForeignSignature`]s into a [`SignatureSummary`].
pub fn classify_signatures(signatures: &[ForeignSignature]) -> SignatureSummary {
    let mut summary = SignatureSummary {
        is_blank: signatures.is_empty(),
        has_ferraid: false,
        has_lvm2: false,
        has_mdadm: false,
        has_legacy_mbr: false,
        has_gpt: false,
        fs_sig: None,
    };
    for sig in signatures {
        match sig {
            ForeignSignature::FerraidMetadata { .. } => summary.has_ferraid = true,
            ForeignSignature::Lvm2Pv => summary.has_lvm2 = true,
            ForeignSignature::Mdadm { .. } => summary.has_mdadm = true,
            ForeignSignature::Mbr { protective: false } => summary.has_legacy_mbr = true,
            ForeignSignature::Mbr { protective: true } => {}
            ForeignSignature::Gpt { .. } => summary.has_gpt = true,
            ForeignSignature::Filesystem(fs) if summary.fs_sig.is_none() => {
                summary.fs_sig = Some(fs.clone());
            }
            ForeignSignature::Filesystem(_) => {}
        }
    }
    summary
}

// ---- Target role, options, and single-open pre-flight enforcement --------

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
/// [`preflight_and_lock`]. Note that mount, holder, `flock`, and `O_EXCL`
/// guards are **unconditional** and ignore `force`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PreflightOpts {
    /// Zero-touch / in-place GPT adoption (`--keep-existing-data`): preserves
    /// existing data disk/partition contents.
    pub adopt: bool,
    /// Explicit destructive override (`--force`) for foreign or inactive
    /// Ferraid signatures. Never bypasses mounts, holders, or active locks.
    pub force: bool,
}

/// Permitted action decided by [`preflight_and_lock`] from target role, flags,
/// and on-disk signatures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannedAction {
    /// Blank (or forced) data disk: create a standard 1 MiB-aligned GPT layout.
    CreateFreshGpt,
    /// Preserve existing data partition contents (optionally appending Partition 2).
    AdoptZeroTouch,
    /// Destructive format / rebuild permitted (parity target or data replace target).
    FormatTarget,
}

/// Result of a passing [`preflight_and_lock`] inspection.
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

/// Single-open capability token proving `path` has been opened exclusively
/// (`O_EXCL` + `flock`), verified free of active mounts and sysfs holders via
/// its opened `dev_num()`, and passed policy checks.
///
/// Destructive member operations (`prepare_spare_disk`, etc.) operate strictly
/// through the held fd carried by this token, eliminating TOCTOU reopens.
pub struct VerifiedTarget<M: AccessKind> {
    path: PathBuf,
    backing: ExclusiveBacking<M>,
    report: PreflightReport,
}

impl<M: AccessKind> VerifiedTarget<M> {
    /// Construct a verified token for an existing pool member being reattached
    /// (`self_replace`) or resumed (`rebuild.state`), bypassing foreign-signature
    /// refusal while STILL enforcing unconditional mount and sysfs-holder checks
    /// on the opened `backing.dev_num()`.
    pub fn for_existing_member(path: PathBuf, backing: ExclusiveBacking<M>) -> Result<Self> {
        check_mounts_and_holders_for_backing(&path, &backing)?;
        let report = PreflightReport {
            path: path.clone(),
            dev_len: backing.len_bytes(),
            logical_bs: u64::from(backing.logical_bs()),
            is_block_device: backing.is_block(),
            signatures: Vec::new(),
            fs_sig: None,
            action: PlannedAction::FormatTarget,
        };
        Ok(Self {
            path,
            backing,
            report,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn backing(&self) -> &ExclusiveBacking<M> {
        &self.backing
    }

    pub fn report(&self) -> &PreflightReport {
        &self.report
    }

    pub fn into_backing(self) -> ExclusiveBacking<M> {
        self.backing
    }

    pub fn into_parts(self) -> (ExclusiveBacking<M>, PreflightReport) {
        (self.backing, self.report)
    }
}

fn evaluate_policy(
    path: &Path,
    role: TargetRole,
    opts: PreflightOpts,
    signatures: &[ForeignSignature],
    summary: &SignatureSummary,
) -> Result<PlannedAction> {
    if opts.adopt && opts.force {
        return Err(PlanError::PreFlightFailed(format!(
            "{}: --keep-existing-data and --force are mutually exclusive",
            path.display()
        ))
        .into());
    }

    let sig_summary = || {
        signatures
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    };

    match role {
        TargetRole::DataAdd => {
            if summary.is_blank {
                if opts.adopt {
                    Ok(PlannedAction::AdoptZeroTouch)
                } else {
                    Ok(PlannedAction::CreateFreshGpt)
                }
            } else if summary.has_ferraid {
                if opts.force {
                    Ok(PlannedAction::CreateFreshGpt)
                } else {
                    Err(PlanError::ForeignMember {
                        device: path.to_path_buf(),
                        detail: format!(
                            "{} contains existing Ferraid member metadata ({}); \
                             refusing without --force",
                            path.display(),
                            sig_summary()
                        ),
                    }
                    .into())
                }
            } else if opts.adopt {
                if !summary.is_adoptable_existing() {
                    return Err(PlanError::PreFlightFailed(format!(
                        "{} contains signature(s) incompatible with --keep-existing-data ({}); \
                         refusing adoption (pass --force to wipe instead)",
                        path.display(),
                        sig_summary()
                    ))
                    .into());
                }
                Ok(PlannedAction::AdoptZeroTouch)
            } else if opts.force {
                Ok(PlannedAction::CreateFreshGpt)
            } else {
                Err(PlanError::PreFlightFailed(format!(
                    "{} is not blank (found: {}); pass --keep-existing-data for adoption \
                     or --force to wipe",
                    path.display(),
                    sig_summary()
                ))
                .into())
            }
        }
        TargetRole::Parity => {
            if summary.is_blank {
                Ok(PlannedAction::FormatTarget)
            } else if summary.has_ferraid {
                if opts.force {
                    Ok(PlannedAction::FormatTarget)
                } else {
                    Err(PlanError::ForeignMember {
                        device: path.to_path_buf(),
                        detail: format!(
                            "{} contains existing Ferraid member metadata ({}); \
                             refusing parity target without --force",
                            path.display(),
                            sig_summary()
                        ),
                    }
                    .into())
                }
            } else if opts.force {
                Ok(PlannedAction::FormatTarget)
            } else {
                Err(PlanError::PreFlightFailed(format!(
                    "{} is not blank (found: {}); refusing parity target without --force",
                    path.display(),
                    sig_summary()
                ))
                .into())
            }
        }
        TargetRole::DataReplace => {
            if summary.is_blank || opts.force {
                Ok(PlannedAction::FormatTarget)
            } else if summary.has_ferraid {
                Err(PlanError::ForeignMember {
                    device: path.to_path_buf(),
                    detail: format!(
                        "{} contains existing Ferraid member metadata ({}); \
                         refusing replacement target without --force",
                        path.display(),
                        sig_summary()
                    ),
                }
                .into())
            } else {
                Err(PlanError::PreFlightFailed(format!(
                    "{} is not blank (found: {}); refusing replacement target without --force",
                    path.display(),
                    sig_summary()
                ))
                .into())
            }
        }
    }
}

/// Run the full pre-flight safety pipeline on an already-opened
/// [`ExclusiveBacking`] token without re-opening `path`:
/// 1. Unconditional mount & sysfs holder guard via `backing.dev_num()`
/// 2. Strictly read-only signature & filesystem probe on `backing.as_file()`
/// 3. Role × signature enforcement matrix via [`classify_signatures`]
pub fn preflight_locked_backing<M: AccessKind>(
    path: &Path,
    backing: ExclusiveBacking<M>,
    role: TargetRole,
    opts: PreflightOpts,
) -> Result<VerifiedTarget<M>> {
    // 1. Unconditional mount & holder checks via opened dev_num (NEVER bypassable).
    check_mounts_and_holders_for_backing(path, &backing)?;

    let is_block_device = backing.is_block();
    let dev_len = backing.len_bytes();
    let logical_bs = u64::from(backing.logical_bs());

    // 2. Strictly read-only signature & filesystem probe on the held fd.
    let signatures = probe_foreign_signatures(backing.as_file(), dev_len, logical_bs)?;
    let summary = classify_signatures(&signatures);

    // 3. Enforce role x signature safety matrix.
    let action = evaluate_policy(path, role, opts, &signatures, &summary)?;

    let report = PreflightReport {
        path: path.to_path_buf(),
        dev_len,
        logical_bs,
        is_block_device,
        signatures,
        fs_sig: summary.fs_sig,
        action,
    };

    Ok(VerifiedTarget {
        path: path.to_path_buf(),
        backing,
        report,
    })
}

/// Single-open pre-flight safety pipeline on `path`:
/// 1. Acquire exclusive handle (`O_EXCL` + `flock` on block devices; `flock` on
///    regular files) with compile-time access capability `M` ([`ReadOnly`] or
///    [`ReadWrite`]).
/// 2. Check mounts & sysfs holders via `backing.dev_num()` (zero path TOCTOU).
/// 3. Probe signatures strictly on `backing.as_file()`.
/// 4. Enforce role × signature matrix and return [`VerifiedTarget<M>`] carrying
///    the held exclusive descriptor directly into subsequent planning/formatting.
pub fn preflight_and_lock<M: AccessKind>(
    path: &Path,
    role: TargetRole,
    opts: PreflightOpts,
) -> Result<VerifiedTarget<M>> {
    let backing = open_exclusive_backing::<M>(path)
        .with_context(|| format!("open {} for pre-flight check", path.display()))?;
    preflight_locked_backing(path, backing, role, opts)
}

// ---- Tests ---------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::gpt::{
        DEFAULT_META_PARTITION_BYTES, generate_gpt_uuid, plan_member_gpt, write_gpt_layout,
    };
    use crate::test_support::{make_sparse, temp_disk, tempdir};
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
    use ferraid_core::intent::{IntentLog, IntentParams};
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta,
        MemberRole, MemberState, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use std::os::unix::fs::FileExt;

    fn sample_meta(array_guid: Guid, part_uuid: Guid, meta_part_uuid: Guid) -> ArrayMeta {
        ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid: PoolGuid::try_from(array_guid).unwrap(),
            array_name: PoolName::new("poolx").unwrap(),
            granule_size: 4096,
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    ferraid_core::meta::PayloadPartUuid::from_bytes([0xD0; 16]).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    None,
                ),
                MemberMeta::new_parity(
                    ferraid_core::meta::PayloadPartUuid::try_from(part_uuid).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    1 << 20,
                    0,
                    ferraid_core::meta::MetaPartUuid::try_new(meta_part_uuid),
                    None,
                ),
            ],
            lineage: Vec::new(),
        }
    }

    #[test]
    fn probe_mbr_gpt_lvm2_mdadm_and_ferraid_metadata() {
        // Legacy MBR @ 510.
        {
            let tmp = temp_disk(1 << 20);
            tmp.as_file().write_all_at(&[0x55, 0xAA], 510).unwrap();
            let sigs = probe_foreign_signatures(tmp.as_file(), 1 << 20, 512).unwrap();
            assert_eq!(sigs, vec![ForeignSignature::Mbr { protective: false }]);
        }

        // LVM2 PV ("LABELONE" @ 512) + mdadm (0xA92B4EFC @ 4096).
        {
            let tmp = temp_disk(1 << 20);
            tmp.as_file().write_all_at(b"LABELONE", 512).unwrap();
            tmp.as_file()
                .write_all_at(&0xA92B_4EFCu32.to_le_bytes(), 4096)
                .unwrap();
            let sigs = probe_foreign_signatures(tmp.as_file(), 1 << 20, 512).unwrap();
            assert!(sigs.contains(&ForeignSignature::Lvm2Pv));
            assert!(sigs.contains(&ForeignSignature::Mdadm { offset: 4096 }));
        }

        // Direct dedicated-partition ConfigPage (`PageRole::Config`).
        {
            let len = 64 << 10;
            let tmp = temp_disk(len);
            let dev = FileDev::open(tmp.path(), true).unwrap();
            let ag = Guid([0x11; 16]);
            let meta = sample_meta(ag, Guid([0x21; 16]), Guid([0x22; 16]));
            let meta_pu = meta.members[1].meta_part_uuid.unwrap();
            smol::block_on(ConfigMirror::format(
                vec![(dev, ReplicaId::Disk(meta_pu))],
                meta,
            ))
            .unwrap();

            let sigs = probe_foreign_signatures(tmp.as_file(), len, 512).unwrap();
            assert_eq!(
                sigs,
                vec![ForeignSignature::FerraidMetadata {
                    kind: FerraidMetaKind::Config,
                    array_guid: Some(ag),
                    in_gpt_part: None,
                }]
            );
        }

        // Direct IntentHeaderPage (`PageRole::IntentHeader`).
        {
            let len = 64 << 10;
            let tmp = temp_disk(len);
            let dev = FileDev::open(tmp.path(), true).unwrap();
            let ag = Guid([0x33; 16]);
            let params = IntentParams::new(*ag.as_bytes(), [0x44; 16], 64, 65536);
            smol::block_on(IntentLog::create(dev, params)).unwrap();

            let sigs = probe_foreign_signatures(tmp.as_file(), len, 512).unwrap();
            assert_eq!(
                sigs,
                vec![ForeignSignature::FerraidMetadata {
                    kind: FerraidMetaKind::Intent,
                    array_guid: Some(ag),
                    in_gpt_part: None,
                }]
            );
        }

        // GPT disk with child FERRAID_META_TYPE_GUID Partition 2 holding ConfigPage.
        {
            let dev_len = 32 << 20;
            let lbs = 512u64;
            let tmp = temp_disk(dev_len);
            let disk_guid = generate_gpt_uuid().unwrap();
            let planned = plan_member_gpt(
                dev_len,
                lbs,
                MemberRole::Parity,
                "ferraid-parity-poolx",
                "poolx",
                true,
                DEFAULT_META_PARTITION_BYTES,
            )
            .unwrap();
            let specs = planned.partitions();
            let table = write_gpt_layout(tmp.as_file(), dev_len, lbs, disk_guid, &specs).unwrap();
            let p1 = table
                .find_by_part_uuid(planned.payload.part_uuid_guid())
                .unwrap();
            let p2 = table
                .find_by_part_uuid(planned.meta.as_ref().unwrap().part_uuid_guid())
                .unwrap();

            let dev = FileDev::open(tmp.path(), true).unwrap();
            let p2_dev = dev.slice(p2.start_bytes(lbs), p2.len_bytes(lbs)).unwrap();
            let ag = Guid([0xAA; 16]);
            let meta = sample_meta(ag, p1.part_uuid_guid(), p2.part_uuid_guid());
            let meta_pu = p2.meta_part_uuid().unwrap();
            smol::block_on(ConfigMirror::format(
                vec![(p2_dev, ReplicaId::Disk(meta_pu))],
                meta,
            ))
            .unwrap();

            let sigs = probe_foreign_signatures(tmp.as_file(), dev_len, lbs).unwrap();
            assert!(sigs.contains(&ForeignSignature::Mbr { protective: true }));
            assert!(sigs.contains(&ForeignSignature::Gpt {
                primary: true,
                backup: true,
                disk_guid: Some(table.disk_guid_str()),
            }));
            assert!(sigs.contains(&ForeignSignature::FerraidMetadata {
                kind: FerraidMetaKind::ParityPartition,
                array_guid: None,
                in_gpt_part: Some(1),
            }));
            assert!(sigs.contains(&ForeignSignature::FerraidMetadata {
                kind: FerraidMetaKind::Config,
                array_guid: Some(ag),
                in_gpt_part: Some(2),
            }));
        }
    }

    #[test]
    fn dedup_canonical_devices_and_parent_child_conflicts() {
        let dir = tempdir();
        let f1 = dir.path().join("d0.img");
        let f2 = dir.path().join("d1.img");
        let sym1 = dir.path().join("d0_symlink.img");
        let hard1 = dir.path().join("d0_hardlink.img");
        make_sparse(&f1, 4096);
        make_sparse(&f2, 4096);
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
                id: DeviceKey::Block(8, 0),
                parent: None,
            },
            CanonicalDeviceInfo {
                path: PathBuf::from("/dev/disk/by-id/ata-DISK0"),
                id: DeviceKey::Block(8, 0),
                parent: None,
            },
        ];
        assert!(check_canonical_device_conflicts(&dup_block).is_err());

        // Parent whole-disk + child partition together rejected (either order).
        let parent_child = vec![
            CanonicalDeviceInfo {
                path: PathBuf::from("/dev/sda"),
                id: DeviceKey::Block(8, 0),
                parent: None,
            },
            CanonicalDeviceInfo {
                path: PathBuf::from("/dev/sda1"),
                id: DeviceKey::Block(8, 1),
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
                id: DeviceKey::Block(8, 1),
                parent: Some((8, 0)),
            },
            CanonicalDeviceInfo {
                path: PathBuf::from("/dev/sda2"),
                id: DeviceKey::Block(8, 2),
                parent: Some((8, 0)),
            },
        ];
        check_canonical_device_conflicts(&two_parts).unwrap();
    }

    #[test]
    fn mountinfo_and_sysfs_holders_blocking_unconditional() {
        let dir = tempdir();
        let sysfs = dir.path().join("sys");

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
        let mountinfo_path = dir.path().join("mountinfo");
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
        let conflicts = parse_mountinfo_for_devs(
            "40 29 0:55 / /mnt/btrfs rw - btrfs /dev/sdb1 rw\n",
            &target_sdb1,
            |src| (src == "/dev/sdb1").then_some((8, 17)),
        );
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].entry.mountpoint, "/mnt/btrfs");
    }

    #[test]
    fn flock_contention_refused_even_with_force() {
        use crate::disk::device::{ReadOnly, ReadWrite};

        let tmp = temp_disk(1 << 20);
        let held = FileDev::open_locked(tmp.path()).unwrap();

        let err = preflight_and_lock::<ReadWrite>(
            tmp.path(),
            TargetRole::Parity,
            PreflightOpts {
                force: true,
                ..Default::default()
            },
        )
        .err()
        .expect("flock contention must fail");
        assert!(format!("{err:#}").contains("flock contention"));

        drop(held);
        // After releasing lock, blank target passes and holds lock until dropped.
        let verified = preflight_and_lock::<ReadOnly>(
            tmp.path(),
            TargetRole::Parity,
            PreflightOpts::default(),
        )
        .unwrap();
        assert_eq!(verified.report().action, PlannedAction::FormatTarget);
        assert!(
            open_exclusive_backing::<ReadWrite>(tmp.path()).is_err(),
            "VerifiedTarget must retain exclusive flock while alive"
        );
        drop(verified);
    }

    #[test]
    fn enforcement_policy_matrix() {
        use crate::disk::device::ReadOnly;

        let check = |path: &Path, role: TargetRole, opts: PreflightOpts| {
            preflight_and_lock::<ReadOnly>(path, role, opts).map(|t| t.into_parts().1)
        };

        // Prepare 3 regular-file fixtures: Blank, XFS (foreign), Ferraid Config.
        let blank = temp_disk(1 << 20);

        let foreign = temp_disk(1 << 20);
        foreign.as_file().write_all_at(b"XFSB", 0).unwrap();
        foreign.as_file().write_all_at(&[0x5A; 16], 32).unwrap();

        let existing_ferraid = temp_disk(1 << 20);
        {
            let dev = FileDev::open(existing_ferraid.path(), true).unwrap();
            let meta = sample_meta(Guid([1; 16]), Guid([2; 16]), Guid([3; 16]));
            let meta_pu = meta.members[1].meta_part_uuid.unwrap();
            smol::block_on(ConfigMirror::format(
                vec![(dev, ReplicaId::Disk(meta_pu))],
                meta,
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
        let both = PreflightOpts {
            adopt: true,
            force: true,
        };

        let mbr_only = temp_disk(4 << 20);
        mbr_only.as_file().write_all_at(&[0x55, 0xAA], 510).unwrap();

        // --- Row 1: DataAdd (create / add) ---
        assert_eq!(
            check(blank.path(), TargetRole::DataAdd, default)
                .unwrap()
                .action,
            PlannedAction::CreateFreshGpt
        );
        // Legacy MBR overwrite refused unless --force; also refused under --keep-existing-data.
        assert!(check(mbr_only.path(), TargetRole::DataAdd, default).is_err());
        assert!(check(mbr_only.path(), TargetRole::DataAdd, adopt).is_err());
        assert_eq!(
            check(mbr_only.path(), TargetRole::DataAdd, force)
                .unwrap()
                .action,
            PlannedAction::CreateFreshGpt
        );
        // Foreign on DataAdd: refused by default; allowed with --keep-existing-data or --force.
        assert!(check(foreign.path(), TargetRole::DataAdd, default).is_err());
        let adopted_rep = check(foreign.path(), TargetRole::DataAdd, adopt).unwrap();
        assert_eq!(adopted_rep.action, PlannedAction::AdoptZeroTouch);
        assert_eq!(adopted_rep.fs_sig.as_ref().unwrap().kind, FsKind::Xfs);
        assert_eq!(
            check(foreign.path(), TargetRole::DataAdd, force)
                .unwrap()
                .action,
            PlannedAction::CreateFreshGpt
        );
        // Existing Ferraid metadata on DataAdd: refused by default AND with --keep-existing-data; needs --force.
        assert!(check(existing_ferraid.path(), TargetRole::DataAdd, default).is_err());
        assert!(check(existing_ferraid.path(), TargetRole::DataAdd, adopt).is_err());
        assert_eq!(
            check(existing_ferraid.path(), TargetRole::DataAdd, force)
                .unwrap()
                .action,
            PlannedAction::CreateFreshGpt
        );
        // Mutual exclusion of --keep-existing-data && --force.
        assert!(check(foreign.path(), TargetRole::DataAdd, both).is_err());

        // --- Row 2: Parity (create / add / replace) ---
        assert_eq!(
            check(blank.path(), TargetRole::Parity, default)
                .unwrap()
                .action,
            PlannedAction::FormatTarget
        );
        assert!(check(mbr_only.path(), TargetRole::Parity, default).is_err());
        assert_eq!(
            check(mbr_only.path(), TargetRole::Parity, force)
                .unwrap()
                .action,
            PlannedAction::FormatTarget
        );
        assert!(check(foreign.path(), TargetRole::Parity, default).is_err());
        assert!(check(foreign.path(), TargetRole::Parity, adopt).is_err());
        assert_eq!(
            check(foreign.path(), TargetRole::Parity, force)
                .unwrap()
                .action,
            PlannedAction::FormatTarget
        );
        assert!(check(existing_ferraid.path(), TargetRole::Parity, default).is_err());
        assert!(check(existing_ferraid.path(), TargetRole::Parity, adopt).is_err());
        assert_eq!(
            check(existing_ferraid.path(), TargetRole::Parity, force)
                .unwrap()
                .action,
            PlannedAction::FormatTarget
        );

        // --- Row 3: DataReplace ---
        assert_eq!(
            check(blank.path(), TargetRole::DataReplace, default)
                .unwrap()
                .action,
            PlannedAction::FormatTarget
        );
        assert!(check(foreign.path(), TargetRole::DataReplace, default).is_err());
        assert!(check(foreign.path(), TargetRole::DataReplace, adopt).is_err());
        assert_eq!(
            check(foreign.path(), TargetRole::DataReplace, force)
                .unwrap()
                .action,
            PlannedAction::FormatTarget
        );
        assert!(check(existing_ferraid.path(), TargetRole::DataReplace, default).is_err());
        assert_eq!(
            check(existing_ferraid.path(), TargetRole::DataReplace, force)
                .unwrap()
                .action,
            PlannedAction::FormatTarget
        );
    }

    #[test]
    fn hybrid_xfs_with_lvm2_mdadm_or_legacy_mbr_rejects_adopt() {
        use crate::disk::device::ReadOnly;

        let adopt = PreflightOpts {
            adopt: true,
            force: false,
        };
        let force = PreflightOpts {
            adopt: false,
            force: true,
        };

        // (a) Hybrid XFS + LVM2 PV
        let xfs_lvm = temp_disk(1 << 20);
        xfs_lvm.as_file().write_all_at(b"XFSB", 0).unwrap();
        xfs_lvm.as_file().write_all_at(b"LABELONE", 512).unwrap();
        xfs_lvm
            .as_file()
            .write_all_at(b"LVM2 001", 512 + 24)
            .unwrap();
        assert!(
            preflight_and_lock::<ReadOnly>(xfs_lvm.path(), TargetRole::DataAdd, adopt).is_err(),
            "hybrid XFS + LVM2 must reject --keep-existing-data"
        );
        assert_eq!(
            preflight_and_lock::<ReadOnly>(xfs_lvm.path(), TargetRole::DataAdd, force)
                .unwrap()
                .report()
                .action,
            PlannedAction::CreateFreshGpt
        );

        // (b) Hybrid XFS + mdadm 1.x
        let xfs_md = temp_disk(1 << 20);
        xfs_md.as_file().write_all_at(b"XFSB", 0).unwrap();
        xfs_md
            .as_file()
            .write_all_at(&0xA92B_4EFCu32.to_le_bytes(), 4096)
            .unwrap();
        xfs_md
            .as_file()
            .write_all_at(&1u32.to_le_bytes(), 4100)
            .unwrap();
        assert!(
            preflight_and_lock::<ReadOnly>(xfs_md.path(), TargetRole::DataAdd, adopt).is_err(),
            "hybrid XFS + mdadm must reject --keep-existing-data"
        );

        // (c) Hybrid XFS + legacy non-protective MBR
        let xfs_mbr = temp_disk(1 << 20);
        xfs_mbr.as_file().write_all_at(b"XFSB", 0).unwrap();
        xfs_mbr.as_file().write_all_at(&[0x83], 446 + 4).unwrap();
        xfs_mbr.as_file().write_all_at(&[0x55, 0xAA], 510).unwrap();
        assert!(
            preflight_and_lock::<ReadOnly>(xfs_mbr.path(), TargetRole::DataAdd, adopt).is_err(),
            "hybrid XFS + legacy MBR must reject --keep-existing-data"
        );
    }
}
