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

use std::collections::BTreeMap;
#[cfg(test)]
use std::collections::BTreeSet;
use std::fmt;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::read_best;
use ferraid_core::file_dev::FileDev;
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_core::format::sealed::PAGE_SIZE;
use ferraid_core::meta::{ArrayMeta, FsKind, FsSignature, Guid, MemberMeta};
use ferraid_proto::rpc::{ConfirmFlags, PlanImpact, VdevMount};

use crate::disk::device::{
    AccessKind, BackingIdentity, BackingOpenError, BackingRef, DeviceKey, ExclusiveBacking,
    collect_related_block_devs_in, device_key_for, lookup_kernel_partition_for_dev,
    map_open_io_err, open_exclusive_backing, open_inspect_backing, read_aligned_at,
    read_sysfs_holders_in, resolve_parent_dev_num_in,
};
use crate::disk::gpt::{
    FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES,
    probe_gpt,
};
use crate::disk::intent_resolve::{IntentHeaderProbe, read_best_intent_header};
#[cfg(test)]
use crate::disk::mountinfo::parse_mountinfo_for_devs;
use crate::disk::mountinfo::{self, find_mounts_for_devs};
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

/// One on-disk signature discovered read-only by `probe_foreign_signatures`.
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
pub(crate) fn format_uuid_be(bytes: &[u8; 16]) -> String {
    Guid(*bytes).to_string()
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
) -> Result<Option<(FerraidMetaKind, Option<Guid>)>> {
    if len >= CONFIG_MIN_BYTES {
        let slice = fdev
            .slice(base, CONFIG_MIN_BYTES)
            .with_context(|| format!("slice config header window [{base}..+{CONFIG_MIN_BYTES})"))?;
        if let Some(decoded) = smol::block_on(read_best(&slice, None))
            .with_context(|| format!("read config header pages @ {base}"))?
        {
            return Ok(Some((
                FerraidMetaKind::Config,
                Some(decoded.meta.array_guid.as_guid()),
            )));
        }
    }
    if len < PAGE_SIZE as u64 {
        return Ok(None);
    }
    match read_best_intent_header(file, logical_bs, base, len)? {
        IntentHeaderProbe::Valid(hdr) => Ok(Some((FerraidMetaKind::Intent, Some(hdr.array_guid)))),
        IntentHeaderProbe::Blank | IntentHeaderProbe::CorruptOrUnsupported => Ok(None),
    }
}

/// Strictly read-only signature probe across fixed small offsets.
///
/// Issues **zero writes** and never mutates the file cursor (uses `pread`).
pub(crate) fn probe_foreign_signatures(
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
        probe_sealed_config_or_intent(file, logical_bs, &fdev, 0, fdev.len_bytes())?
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
        for (type_guid, fallback_kind) in [
            (
                &FERRAID_META_TYPE_GUID_BYTES,
                FerraidMetaKind::MetaPartition,
            ),
            (
                &FERRAID_INTENT_TYPE_GUID_BYTES,
                FerraidMetaKind::IntentPartition,
            ),
        ] {
            for part in gpt.find_by_type(type_guid) {
                let p_base = part.start_bytes(logical_bs);
                let p_len = part.len_bytes(logical_bs);
                let (kind, array_guid) =
                    if p_base.checked_add(p_len).is_some_and(|end| end <= dev_len) {
                        probe_sealed_config_or_intent(file, logical_bs, &fdev, p_base, p_len)?
                            .unwrap_or((fallback_kind, None))
                    } else {
                        (fallback_kind, None)
                    };
                sigs.push(ForeignSignature::FerraidMetadata {
                    kind,
                    array_guid,
                    in_gpt_part: Some(part.part_num),
                });
            }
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
pub(crate) struct CanonicalDeviceInfo {
    pub path: PathBuf,
    pub id: DeviceKey,
    /// For a partition block device, its parent whole-disk `(major, minor)`.
    pub parent: Option<(u32, u32)>,
}

/// Pure conflict checker behind [`dedup_canonical_devices`]: rejects any
/// duplicate canonical device identity OR parent whole-disk paired with one of
/// its child partitions.
pub(crate) fn check_canonical_device_conflicts(devices: &[CanonicalDeviceInfo]) -> Result<()> {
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
        let meta = fs::metadata(path).map_err(|e| map_open_io_err(path, "stat", e))?;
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

fn collect_related_mounts_and_holders_in(
    major: u32,
    minor: u32,
    sysfs_root: &Path,
    mountinfo_path: &Path,
) -> Result<(Vec<VdevMount>, Vec<String>)> {
    let related = collect_related_block_devs_in(sysfs_root, major, minor);
    let mounts: Vec<VdevMount> = find_mounts_for_devs(mountinfo_path, &related)?
        .into_iter()
        .map(|m| VdevMount {
            mountpoint: m.entry.mountpoint,
            fstype: m.entry.fstype,
            read_only: m.entry.read_only,
            source: m.entry.source,
        })
        .collect();

    let mut holders = Vec::new();
    for &(r_maj, r_min) in &related {
        for h in read_sysfs_holders_in(sysfs_root, r_maj, r_min) {
            holders.push(format!("{r_maj}:{r_min}:{h}"));
        }
    }
    holders.sort();
    holders.dedup();
    Ok((mounts, holders))
}

fn collect_mounts_and_holders_for_identity(
    identity: &BackingIdentity,
) -> Result<(Vec<VdevMount>, Vec<String>)> {
    if !identity.is_block {
        return Ok((Vec::new(), Vec::new()));
    }
    collect_related_mounts_and_holders_in(
        identity.dev_num.0,
        identity.dev_num.1,
        Path::new("/sys"),
        Path::new(mountinfo::PROC_MOUNTINFO_PATH),
    )
}

fn refuse_if_mounted_or_held(
    path: &Path,
    dev_num: (u32, u32),
    mounts: &[VdevMount],
    holders: &[String],
) -> Result<()> {
    let (major, minor) = dev_num;
    if let Some(first) = mounts.first() {
        return Err(PlanError::PreFlightFailed(format!(
            "target {} (block {major}:{minor}) or related block node is currently mounted at '{}' (source '{}') \
             — unconditional safety refusal (cannot be overridden with --force)",
            path.display(),
            first.mountpoint,
            first.source
        ))
        .into());
    }
    if !holders.is_empty() {
        return Err(PlanError::PreFlightFailed(format!(
            "target {} (block {major}:{minor}) has active kernel holder(s): {} \
             (dm-crypt/LVM/mdraid/zfs/ublk) — unconditional safety refusal (cannot be overridden with --force)",
            path.display(),
            holders.join(", ")
        ))
        .into());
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
    let (mounts, holders) =
        collect_related_mounts_and_holders_in(major, minor, sysfs_root, mountinfo_path)?;
    refuse_if_mounted_or_held(path, (major, minor), &mounts, &holders)
}

/// Unconditionally refuse if `inspected` (or any parent whole disk / child
/// partition) is mounted in `/proc/self/mountinfo` or has active kernel
/// holders under `/sys/dev/block/<maj>:<min>/holders/`.
///
/// Never bypassable by `--force`.
pub fn ensure_unmounted_and_unheld(inspected: &InspectedDevice) -> Result<()> {
    refuse_if_mounted_or_held(
        &inspected.path,
        inspected.identity.dev_num,
        &inspected.mounts,
        &inspected.holders,
    )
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

fn find_matching_pool_member<'a>(
    uuids: &[Guid],
    meta: &'a ArrayMeta,
) -> Option<(&'a MemberMeta, &'static str, Guid)> {
    for &u in uuids {
        for m in &meta.members {
            if m.part_uuid.as_guid() == u {
                return Some((m, "payload", u));
            }
            if m.meta_part_uuid.is_some_and(|mpu| mpu.as_guid() == u) {
                return Some((m, "config metadata", u));
            }
            if m.intent_part_uuid().is_some_and(|ipu| ipu.as_guid() == u) {
                return Some((m, "intent log", u));
            }
        }
    }
    None
}

fn collect_backing_part_uuids(backing: BackingRef<'_>) -> Result<Vec<Guid>> {
    let mut uuids = Vec::new();
    let file = backing.as_file();
    let dev_len = backing.len_bytes();
    let logical_bs = u64::from(backing.logical_bs()).max(512);
    let mut gpt = probe_gpt(file, dev_len, logical_bs)?.table;
    if gpt.is_none() && !backing.is_block() && logical_bs == 512 {
        gpt = probe_gpt(file, dev_len, 4096)?.table;
    }
    if let Some(table) = gpt {
        for part in &table.partitions {
            if let Some(pu) = part.part_uuid_typed() {
                uuids.push(pu.as_guid());
            }
        }
    }
    if backing.is_partition()
        && let Some(id) = lookup_kernel_partition_for_dev(backing.dev_num())
    {
        let g = id.part_uuid.as_guid();
        if !uuids.contains(&g) {
            uuids.push(g);
        }
    }
    Ok(uuids)
}

/// Unconditionally refuse if `backing` carries any GPT partition `PARTUUID`
/// (Primary or Backup GPT, with 4096 B fallback on regular `.img` files) or
/// verified kernel partition `PARTUUID` (when `backing.is_partition()`) that
/// matches an existing member's `part_uuid`, `meta_part_uuid`, or
/// `intent_part_uuid()` in `meta.members`.
///
/// Never bypassable by `--force`, and works even when `member_devices` is
/// empty (protecting `ConfigPlacement::{Parity, Host}` pools from wiping an
/// active member during `disk add --force`).
pub fn ensure_not_pool_member(
    path: &Path,
    backing: BackingRef<'_>,
    meta: &ArrayMeta,
) -> Result<()> {
    let uuids = collect_backing_part_uuids(backing)
        .with_context(|| format!("probe partition UUIDs on {}", path.display()))?;
    if let Some((member, kind, uuid)) = find_matching_pool_member(&uuids, meta) {
        return Err(PlanError::PreFlightFailed(format!(
            "target {} carries {kind} partition UUID {uuid} belonging to existing member {} \
             of pool '{}' — unconditional safety refusal (cannot be overridden with --force)",
            path.display(),
            member.label(),
            meta.array_name,
        ))
        .into());
    }
    Ok(())
}

// ---- Shared pure signature classification --------------------------------

/// Pure classification of probed [`ForeignSignature`]s shared by preflight
/// enforcement ([`assess_target_policy`]) and `ferraid-control` planners.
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

/// Single unified device probe snapshot over an opened [`BackingRef`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InspectedDevice {
    pub path: PathBuf,
    pub identity: BackingIdentity,
    pub signatures: Vec<ForeignSignature>,
    pub summary: SignatureSummary,
    pub mounts: Vec<VdevMount>,
    pub holders: Vec<String>,
}

/// Probe an already-opened backing without reopening `path`.
///
/// Fail-closed: propagates `find_mounts_for_devs` errors instead of ignoring
/// unreadable mountinfo tables.
pub fn inspect_backing(path: &Path, backing: BackingRef<'_>) -> Result<InspectedDevice> {
    let identity = backing.identity();
    let signatures = probe_foreign_signatures(
        backing.as_file(),
        identity.len_bytes,
        u64::from(identity.logical_bs),
    )?;
    let summary = classify_signatures(&signatures);
    let (mounts, holders) = collect_mounts_and_holders_for_identity(&identity)?;
    Ok(InspectedDevice {
        path: path.to_path_buf(),
        identity,
        signatures,
        summary,
        mounts,
        holders,
    })
}

/// Strictly lockless read-only inspection for preview / `--dry-run`.
pub fn inspect_device_readonly(path: &Path) -> Result<InspectedDevice> {
    let backing = open_inspect_backing(path)?;
    inspect_backing(path, backing.as_backing_ref())
}

/// Classify a slice of probed [`ForeignSignature`]s into a [`SignatureSummary`].
pub(crate) fn classify_signatures(signatures: &[ForeignSignature]) -> SignatureSummary {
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
    pub(crate) fn for_existing_member(path: PathBuf, backing: ExclusiveBacking<M>) -> Result<Self> {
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

    #[cfg(any(test, feature = "test-utils"))]
    pub fn into_parts(self) -> (ExclusiveBacking<M>, PreflightReport) {
        (self.backing, self.report)
    }
}

/// Single source of truth for Role x Signature policy.
pub struct TargetAssessment {
    pub impacts: Vec<PlanImpact>,
    pub required: ConfirmFlags,
    /// Exact enforcement decision given `opts` (`ForeignMember` / `PreFlightFailed`).
    pub outcome: Result<PlannedAction, PlanError>,
}

/// Assess target impacts, required confirmation flags, and enforcement decision
/// from a single [`InspectedDevice`]:
/// - Active mounts emit [`PlanImpact::MountedVdev`] (not an error here; apply
///   enforces them unconditionally via [`ensure_unmounted_and_unheld`]).
/// - When `role == TargetRole::DataAdd && !summary.is_blank && opts.force`,
///   emits [`PlanImpact::ForeignSignature`] + `required.force = true` (never
///   [`PlanImpact::AdoptsExistingData`]).
/// - Keeps exact [`PlanError::ForeignMember`] vs [`PlanError::PreFlightFailed`]
///   in `outcome`.
pub fn assess_target_policy(
    inspected: &InspectedDevice,
    role: TargetRole,
    opts: PreflightOpts,
) -> TargetAssessment {
    let mut impacts = Vec::new();
    let mut required = ConfirmFlags::default();
    let display_path = inspected.path.display().to_string();

    if !inspected.mounts.is_empty() {
        impacts.push(PlanImpact::MountedVdev {
            vdev: display_path.clone(),
            mounts: inspected.mounts.clone(),
        });
    }

    let summary = &inspected.summary;
    let sig_summary = || {
        inspected
            .signatures
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    };

    let push_foreign_impacts = |impacts: &mut Vec<PlanImpact>, required: &mut ConfirmFlags| {
        let mut sigs: Vec<String> = inspected
            .signatures
            .iter()
            .map(ToString::to_string)
            .collect();
        sigs.sort();
        sigs.dedup();
        for signature in sigs {
            impacts.push(PlanImpact::ForeignSignature {
                device: display_path.clone(),
                signature,
            });
        }
        required.force = true;
    };
    let target_noun = match role {
        TargetRole::DataAdd => None,
        TargetRole::Parity => Some("parity"),
        TargetRole::DataReplace => Some("replacement"),
    };

    let outcome = if opts.adopt && opts.force {
        if !summary.is_blank {
            // Keep `impacts` and `required.force` consistent on non-blank targets
            // even when rejecting mutually exclusive flags.
            push_foreign_impacts(&mut impacts, &mut required);
        }
        Err(PlanError::PreFlightFailed(format!(
            "{display_path}: --keep-existing-data and --force are mutually exclusive"
        )))
    } else if summary.is_blank {
        Ok(match (role, opts.adopt) {
            (TargetRole::DataAdd, true) => PlannedAction::AdoptZeroTouch,
            (TargetRole::DataAdd, false) => PlannedAction::CreateFreshGpt,
            (TargetRole::Parity | TargetRole::DataReplace, _) => PlannedAction::FormatTarget,
        })
    } else {
        let adoptable_data = role == TargetRole::DataAdd && summary.is_adoptable_existing();
        if adoptable_data && !opts.force {
            let fstype = summary
                .fs_sig
                .as_ref()
                .map(|fs| format!("{:?}", fs.kind).to_ascii_lowercase());
            impacts.push(PlanImpact::AdoptsExistingData {
                device: display_path.clone(),
                fstype,
            });
            required.adopt = true;
        } else {
            push_foreign_impacts(&mut impacts, &mut required);
        }

        if opts.force {
            Ok(match role {
                TargetRole::DataAdd => PlannedAction::CreateFreshGpt,
                TargetRole::Parity | TargetRole::DataReplace => PlannedAction::FormatTarget,
            })
        } else if summary.has_ferraid {
            let detail = match target_noun {
                Some(noun) => format!(
                    "{display_path} contains existing Ferraid member metadata ({}); \
                     refusing {noun} target without --force",
                    sig_summary()
                ),
                None => format!(
                    "{display_path} contains existing Ferraid member metadata ({}); \
                     refusing without --force",
                    sig_summary()
                ),
            };
            Err(PlanError::ForeignMember {
                device: inspected.path.clone(),
                detail,
            })
        } else if role == TargetRole::DataAdd && opts.adopt {
            if adoptable_data {
                Ok(PlannedAction::AdoptZeroTouch)
            } else {
                Err(PlanError::PreFlightFailed(format!(
                    "{display_path} contains signature(s) incompatible with --keep-existing-data ({}); \
                     refusing adoption (pass --force to wipe instead)",
                    sig_summary()
                )))
            }
        } else {
            let msg = match target_noun {
                Some(noun) => format!(
                    "{display_path} is not blank (found: {}); refusing {noun} target without --force",
                    sig_summary()
                ),
                None => format!(
                    "{display_path} is not blank (found: {}); pass --keep-existing-data for adoption \
                     or --force to wipe",
                    sig_summary()
                ),
            };
            Err(PlanError::PreFlightFailed(msg))
        }
    };

    TargetAssessment {
        impacts,
        required,
        outcome,
    }
}

/// Single-probe verification helper consuming an already-inspected
/// [`InspectedDevice`] paired with its held [`ExclusiveBacking`].
pub(crate) fn verify_locked_inspected<M: AccessKind>(
    backing: ExclusiveBacking<M>,
    inspected: InspectedDevice,
    role: TargetRole,
    opts: PreflightOpts,
) -> Result<VerifiedTarget<M>> {
    ensure_unmounted_and_unheld(&inspected)?;
    let assessment = assess_target_policy(&inspected, role, opts);
    let action = assessment.outcome?;
    let report = PreflightReport {
        path: inspected.path,
        dev_len: inspected.identity.len_bytes,
        logical_bs: u64::from(inspected.identity.logical_bs),
        is_block_device: inspected.identity.is_block,
        signatures: inspected.signatures,
        fs_sig: inspected.summary.fs_sig,
        action,
    };
    Ok(VerifiedTarget {
        path: report.path.clone(),
        backing,
        report,
    })
}

/// Run the full pre-flight safety pipeline on an already-opened
/// [`ExclusiveBacking`] token without re-opening `path`:
/// 1. Inspect signatures, mounts, and sysfs holders via [`inspect_backing`]
/// 2. Enforce unconditional mount/holder guard and role × signature policy via
///    [`verify_locked_inspected`]
pub(crate) fn preflight_locked_backing<M: AccessKind>(
    path: &Path,
    backing: ExclusiveBacking<M>,
    role: TargetRole,
    opts: PreflightOpts,
) -> Result<VerifiedTarget<M>> {
    let inspected = inspect_backing(path, backing.as_backing_ref())?;
    verify_locked_inspected(backing, inspected, role, opts)
}

/// Single-open pre-flight safety pipeline on `path`:
/// 1. Acquire exclusive handle (`O_EXCL` + `flock` on block devices; `flock` on
///    regular files) with compile-time access capability `M` ([`crate::disk::device::ReadOnly`] or
///    [`crate::disk::device::ReadWrite`]).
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

        let mounted = InspectedDevice {
            path: PathBuf::from("/dev/sda1"),
            identity: BackingIdentity {
                is_block: true,
                is_partition: true,
                len_bytes: 1 << 20,
                logical_bs: 512,
                physical_bs: 512,
                key: DeviceKey::Block(8, 1),
                dev_num: (8, 1),
            },
            signatures: Vec::new(),
            summary: classify_signatures(&[]),
            mounts: vec![VdevMount {
                mountpoint: "/mnt/data".into(),
                fstype: "xfs".into(),
                read_only: false,
                source: "/dev/sda1".into(),
            }],
            holders: Vec::new(),
        };
        let assessed =
            assess_target_policy(&mounted, TargetRole::DataAdd, PreflightOpts::default());
        assert!(assessed.outcome.is_ok());
        assert!(
            assessed
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::MountedVdev { .. }))
        );
        assert!(ensure_unmounted_and_unheld(&mounted).is_err());

        // Mounted non-blank adoptable disk emits BOTH MountedVdev AND
        // AdoptsExistingData (unforced) or ForeignSignature (forced).
        let xfs_sig = vec![ForeignSignature::Filesystem(FsSignature {
            kind: FsKind::Xfs,
            uuid: "11111111-2222-3333-4444-555555555555".into(),
        })];
        let mut mounted_xfs = mounted.clone();
        mounted_xfs.summary = classify_signatures(&xfs_sig);
        mounted_xfs.signatures = xfs_sig;
        let xfs_adopt =
            assess_target_policy(&mounted_xfs, TargetRole::DataAdd, PreflightOpts::default());
        assert!(
            xfs_adopt
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::MountedVdev { .. }))
        );
        assert!(
            xfs_adopt
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::AdoptsExistingData { .. }))
        );
        assert!(xfs_adopt.required.adopt && !xfs_adopt.required.force);
        assert!(matches!(
            xfs_adopt.outcome,
            Err(PlanError::PreFlightFailed(_))
        ));
        let xfs_force = assess_target_policy(
            &mounted_xfs,
            TargetRole::DataAdd,
            PreflightOpts {
                adopt: false,
                force: true,
            },
        );
        assert!(
            xfs_force
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::MountedVdev { .. }))
        );
        assert!(
            xfs_force
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::ForeignSignature { .. }))
        );
        assert!(
            !xfs_force
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::AdoptsExistingData { .. }))
        );
        assert!(xfs_force.required.force && !xfs_force.required.adopt);
        assert_eq!(xfs_force.outcome, Ok(PlannedAction::CreateFreshGpt));

        let mut held = mounted;
        held.mounts.clear();
        held.holders.push("8:1:dm-0".into());
        assert!(ensure_unmounted_and_unheld(&held).is_err());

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

    // ---- Exhaustive preflight signature Cartesian sweep ------------------

    /// Every distinct on-disk signature probe variant supported by `preflight.rs`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(u8)]
    enum SigAtom {
        LegacyMbr = 0,
        ProtectiveMbr = 1,
        GptClean = 2,
        GptPrimarySig = 3,
        GptBackupSig = 4,
        Xfs = 5,
        Ext4 = 6,
        Btrfs = 7,
        Luks = 8,
        Zfs = 9,
        Lvm2 = 10,
        Mdadm = 11,
        FerraidDirectConfig = 12,
        FerraidDirectIntent = 13,
        FerraidGptMetaConfig = 14,
        FerraidGptMetaEmpty = 15,
        FerraidGptIntentValid = 16,
        FerraidGptIntentEmpty = 17,
        FerraidGptParity = 18,
    }

    impl SigAtom {
        const ALL: [Self; 19] = [
            Self::LegacyMbr,
            Self::ProtectiveMbr,
            Self::GptClean,
            Self::GptPrimarySig,
            Self::GptBackupSig,
            Self::Xfs,
            Self::Ext4,
            Self::Btrfs,
            Self::Luks,
            Self::Zfs,
            Self::Lvm2,
            Self::Mdadm,
            Self::FerraidDirectConfig,
            Self::FerraidDirectIntent,
            Self::FerraidGptMetaConfig,
            Self::FerraidGptMetaEmpty,
            Self::FerraidGptIntentValid,
            Self::FerraidGptIntentEmpty,
            Self::FerraidGptParity,
        ];

        const fn bit(self) -> u32 {
            1u32 << (self as u8)
        }

        const fn is_valid_gpt_part(self) -> bool {
            matches!(
                self,
                Self::GptClean
                    | Self::FerraidGptMetaConfig
                    | Self::FerraidGptMetaEmpty
                    | Self::FerraidGptIntentValid
                    | Self::FerraidGptIntentEmpty
                    | Self::FerraidGptParity
            )
        }

        const fn is_direct_ferraid(self) -> bool {
            matches!(self, Self::FerraidDirectConfig | Self::FerraidDirectIntent)
        }

        /// Domain classification of a single atom, independent of `classify_signatures`.
        const fn category(self) -> AtomCategory {
            match self {
                Self::FerraidDirectConfig
                | Self::FerraidDirectIntent
                | Self::FerraidGptMetaConfig
                | Self::FerraidGptMetaEmpty
                | Self::FerraidGptIntentValid
                | Self::FerraidGptIntentEmpty
                | Self::FerraidGptParity => AtomCategory::Ferraid,
                Self::LegacyMbr | Self::Lvm2 | Self::Mdadm => AtomCategory::AdoptBlocker,
                Self::GptClean
                | Self::GptPrimarySig
                | Self::GptBackupSig
                | Self::Xfs
                | Self::Ext4
                | Self::Btrfs
                | Self::Luks
                | Self::Zfs => AtomCategory::AdoptableData,
                Self::ProtectiveMbr => AtomCategory::ResidualNonAdoptable,
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum AtomCategory {
        Ferraid,
        AdoptBlocker,
        AdoptableData,
        ResidualNonAdoptable,
    }

    /// 5-state dominance classification of a target disk (independent of `SignatureSummary`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum DiskClass {
        Blank,
        Ferraid,
        ForeignBlocker,
        ResidualOnly,
        Adoptable,
    }

    impl DiskClass {
        fn from_categories(cats: impl Iterator<Item = AtomCategory>) -> Self {
            let (mut any, mut ferraid, mut blocker, mut adoptable) = (false, false, false, false);
            for c in cats {
                any = true;
                match c {
                    AtomCategory::Ferraid => ferraid = true,
                    AtomCategory::AdoptBlocker => blocker = true,
                    AtomCategory::AdoptableData => adoptable = true,
                    AtomCategory::ResidualNonAdoptable => {}
                }
            }
            match (any, ferraid, blocker, adoptable) {
                (false, ..) => Self::Blank,
                (_, true, ..) => Self::Ferraid,
                (_, false, true, _) => Self::ForeignBlocker,
                (_, false, false, true) => Self::Adoptable,
                (_, false, false, false) => Self::ResidualOnly,
            }
        }

        fn from_mask(mask: u32) -> Self {
            Self::from_categories(
                SigAtom::ALL
                    .into_iter()
                    .filter(|a| mask & a.bit() != 0)
                    .map(SigAtom::category),
            )
        }

        fn from_sigs(sigs: &[ForeignSignature]) -> Self {
            Self::from_categories(sigs.iter().map(|s| match s {
                ForeignSignature::FerraidMetadata { .. } => AtomCategory::Ferraid,
                ForeignSignature::Mbr { protective: false }
                | ForeignSignature::Lvm2Pv
                | ForeignSignature::Mdadm { .. } => AtomCategory::AdoptBlocker,
                ForeignSignature::Gpt { .. } | ForeignSignature::Filesystem(_) => {
                    AtomCategory::AdoptableData
                }
                ForeignSignature::Mbr { protective: true } => AtomCategory::ResidualNonAdoptable,
            }))
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum ExpectedRefusal {
        MutuallyExclusiveFlags,
        ForeignMember,
        IncompatibleWithAdopt,
        NotBlank,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum ExpectedPolicy {
        Allow(PlannedAction),
        Refuse(ExpectedRefusal),
    }

    /// Independent declarative policy oracle over `(DiskClass, TargetRole, PreflightOpts)`.
    fn expected_policy(class: DiskClass, role: TargetRole, opts: PreflightOpts) -> ExpectedPolicy {
        use DiskClass::*;
        use ExpectedPolicy::*;
        use ExpectedRefusal::*;
        use PlannedAction::*;
        use TargetRole::*;

        match (opts.adopt, opts.force, role, class) {
            (true, true, _, _) => Refuse(MutuallyExclusiveFlags),

            (false, _, DataAdd, Blank) => Allow(CreateFreshGpt),
            (true, false, DataAdd, Blank) => Allow(AdoptZeroTouch),
            (_, _, Parity | DataReplace, Blank) => Allow(FormatTarget),

            (false, true, DataAdd, _) => Allow(CreateFreshGpt),
            (false, true, Parity | DataReplace, _) => Allow(FormatTarget),

            (_, false, _, Ferraid) => Refuse(ForeignMember),

            (true, false, DataAdd, Adoptable) => Allow(AdoptZeroTouch),
            (true, false, DataAdd, ForeignBlocker | ResidualOnly) => Refuse(IncompatibleWithAdopt),

            (false, false, DataAdd, ForeignBlocker | ResidualOnly | Adoptable)
            | (_, false, Parity | DataReplace, ForeignBlocker | ResidualOnly | Adoptable) => {
                Refuse(NotBlank)
            }
        }
    }

    fn assert_outcome_result(
        res: Result<PlannedAction>,
        expected: ExpectedPolicy,
        path: &Path,
        role: TargetRole,
        ctx: &str,
    ) {
        match (expected, res) {
            (ExpectedPolicy::Allow(want), Ok(got)) => {
                assert_eq!(got, want, "{ctx}: PlannedAction mismatch");
            }
            (ExpectedPolicy::Allow(want), Err(err)) => {
                panic!("{ctx}: expected Allow({want:?}), got Err({err:#})");
            }
            (ExpectedPolicy::Refuse(want), Ok(got)) => {
                panic!("{ctx}: expected Refuse({want:?}), got Ok({got:?})");
            }
            (ExpectedPolicy::Refuse(want), Err(err)) => {
                let plan_err = err
                    .downcast_ref::<PlanError>()
                    .unwrap_or_else(|| panic!("{ctx}: expected typed PlanError, got {err:#}"));
                match (want, plan_err) {
                    (
                        ExpectedRefusal::ForeignMember,
                        PlanError::ForeignMember { device, detail },
                    ) => {
                        assert_eq!(device.as_path(), path, "{ctx}: ForeignMember path mismatch");
                        assert!(!detail.is_empty(), "{ctx}: empty ForeignMember detail");
                    }
                    (ExpectedRefusal::MutuallyExclusiveFlags, PlanError::PreFlightFailed(msg)) => {
                        assert!(
                            msg.contains("mutually exclusive"),
                            "{ctx}: expected mutual-exclusion refusal, got {msg:?}"
                        );
                    }
                    (ExpectedRefusal::IncompatibleWithAdopt, PlanError::PreFlightFailed(msg)) => {
                        assert!(
                            msg.contains("incompatible with --keep-existing-data"),
                            "{ctx}: expected adopt-incompatible refusal, got {msg:?}"
                        );
                    }
                    (ExpectedRefusal::NotBlank, PlanError::PreFlightFailed(msg)) => {
                        assert!(
                            msg.contains("is not blank"),
                            "{ctx}: expected not-blank refusal, got {msg:?}"
                        );
                        match role {
                            TargetRole::Parity => assert!(
                                msg.contains("parity"),
                                "{ctx}: expected parity noun, got {msg:?}"
                            ),
                            TargetRole::DataReplace => assert!(
                                msg.contains("replacement"),
                                "{ctx}: expected replacement noun, got {msg:?}"
                            ),
                            TargetRole::DataAdd => {}
                        }
                    }
                    (want_refusal, other) => {
                        panic!("{ctx}: expected refusal {want_refusal:?}, got {other:?}");
                    }
                }
            }
        }
    }

    fn assert_policy_result(
        assessment: TargetAssessment,
        expected: ExpectedPolicy,
        path: &Path,
        class: DiskClass,
        role: TargetRole,
        opts: PreflightOpts,
        ctx: &str,
    ) {
        let (want_adopt, want_force) = match (class, role, opts.force) {
            (DiskClass::Blank, _, _) => (false, false),
            (DiskClass::Adoptable, TargetRole::DataAdd, false) => (true, false),
            _ => (false, true),
        };
        assert_eq!(
            assessment.required.adopt, want_adopt,
            "{ctx}: required.adopt mismatch"
        );
        assert_eq!(
            assessment.required.force, want_force,
            "{ctx}: required.force mismatch"
        );
        assert!(
            assessment.required.confirm_pool.is_none(),
            "{ctx}: unexpected confirm_pool"
        );
        let has_adopt = assessment
            .impacts
            .iter()
            .any(|i| matches!(i, PlanImpact::AdoptsExistingData { .. }));
        let has_foreign = assessment
            .impacts
            .iter()
            .any(|i| matches!(i, PlanImpact::ForeignSignature { .. }));
        assert_eq!(
            has_adopt, want_adopt,
            "{ctx}: AdoptsExistingData mismatch (impacts={:?})",
            assessment.impacts
        );
        assert_eq!(
            has_foreign, want_force,
            "{ctx}: ForeignSignature mismatch (impacts={:?})",
            assessment.impacts
        );
        assert!(
            !assessment
                .impacts
                .iter()
                .any(|i| matches!(i, PlanImpact::MountedVdev { .. })),
            "{ctx}: unexpected MountedVdev impact"
        );
        assert_outcome_result(
            assessment.outcome.map_err(anyhow::Error::from),
            expected,
            path,
            role,
            ctx,
        );
    }

    fn synthetic_inspected(
        path: &Path,
        sigs: &[ForeignSignature],
        summary: &SignatureSummary,
    ) -> InspectedDevice {
        InspectedDevice {
            path: path.to_path_buf(),
            identity: BackingIdentity {
                is_block: false,
                is_partition: false,
                len_bytes: 4 << 20,
                logical_bs: 512,
                physical_bs: 512,
                key: DeviceKey::File(0, 0),
                dev_num: (0, 0),
            },
            signatures: sigs.to_vec(),
            summary: summary.clone(),
            mounts: Vec::new(),
            holders: Vec::new(),
        }
    }

    fn sweep_seed() -> u64 {
        ferraid_core::test_seed::env_seed("FERRAID_TEST_SEED").unwrap_or(0x50F1_CA7E_2026_0003)
    }

    struct SweepTemplates {
        config_ab: [u8; 8192],
        intent_ab: [u8; 8192],
        config_guid: Guid,
        intent_guid: Guid,
        disk_guid: [u8; 16],
        disk_guid_str: String,
    }

    impl SweepTemplates {
        fn build() -> Self {
            let config_guid = Guid([0xC1; 16]);
            let intent_guid = Guid([0xC2; 16]);
            let disk_guid = [0xD1; 16];
            let disk_guid_str = crate::disk::gpt::format_gpt_guid(&disk_guid);

            let cfg_tmp = temp_disk(64 << 10);
            let meta = sample_meta(config_guid, Guid([0xC3; 16]), Guid([0xC4; 16]));
            let meta_pu = meta.members[1].meta_part_uuid.unwrap();
            let cfg_dev = FileDev::open(cfg_tmp.path(), true).unwrap();
            smol::block_on(ConfigMirror::format(
                vec![(cfg_dev, ReplicaId::Disk(meta_pu))],
                meta,
            ))
            .unwrap();
            let mut config_ab = [0u8; 8192];
            cfg_tmp.as_file().read_exact_at(&mut config_ab, 0).unwrap();

            let int_tmp = temp_disk(64 << 10);
            let int_dev = FileDev::open(int_tmp.path(), true).unwrap();
            let params = IntentParams::new(*intent_guid.as_bytes(), [0xC5; 16], 64, 65536);
            smol::block_on(IntentLog::create(int_dev, params)).unwrap();
            let mut intent_ab = [0u8; 8192];
            int_tmp.as_file().read_exact_at(&mut intent_ab, 0).unwrap();

            Self {
                config_ab,
                intent_ab,
                config_guid,
                intent_guid,
                disk_guid,
                disk_guid_str,
            }
        }

        fn expected_sig(&self, atom: SigAtom, md_off: u64) -> ForeignSignature {
            match atom {
                SigAtom::LegacyMbr => ForeignSignature::Mbr { protective: false },
                SigAtom::ProtectiveMbr => ForeignSignature::Mbr { protective: true },
                SigAtom::GptClean => ForeignSignature::Gpt {
                    primary: true,
                    backup: true,
                    disk_guid: Some(self.disk_guid_str.clone()),
                },
                SigAtom::GptPrimarySig => ForeignSignature::Gpt {
                    primary: true,
                    backup: false,
                    disk_guid: None,
                },
                SigAtom::GptBackupSig => ForeignSignature::Gpt {
                    primary: false,
                    backup: true,
                    disk_guid: None,
                },
                SigAtom::Xfs => ForeignSignature::Filesystem(FsSignature {
                    kind: FsKind::Xfs,
                    uuid: format_uuid_be(&[0x51; 16]),
                }),
                SigAtom::Ext4 => ForeignSignature::Filesystem(FsSignature {
                    kind: FsKind::Ext4,
                    uuid: format_uuid_be(&[0x52; 16]),
                }),
                SigAtom::Btrfs => ForeignSignature::Filesystem(FsSignature {
                    kind: FsKind::Btrfs,
                    uuid: format_uuid_be(&[0x53; 16]),
                }),
                SigAtom::Luks => ForeignSignature::Filesystem(FsSignature {
                    kind: FsKind::Luks,
                    uuid: "11223344-5566-7788-99aa-bbccddeeff00".into(),
                }),
                SigAtom::Zfs => ForeignSignature::Filesystem(FsSignature {
                    kind: FsKind::Zfs,
                    uuid: format!("{:016x}", 0xCAFE_BABE_1234_5678u64),
                }),
                SigAtom::Lvm2 => ForeignSignature::Lvm2Pv,
                SigAtom::Mdadm => ForeignSignature::Mdadm { offset: md_off },
                SigAtom::FerraidDirectConfig => ForeignSignature::FerraidMetadata {
                    kind: FerraidMetaKind::Config,
                    array_guid: Some(self.config_guid),
                    in_gpt_part: None,
                },
                SigAtom::FerraidDirectIntent => ForeignSignature::FerraidMetadata {
                    kind: FerraidMetaKind::Intent,
                    array_guid: Some(self.intent_guid),
                    in_gpt_part: None,
                },
                SigAtom::FerraidGptMetaConfig => ForeignSignature::FerraidMetadata {
                    kind: FerraidMetaKind::Config,
                    array_guid: Some(self.config_guid),
                    in_gpt_part: Some(2),
                },
                SigAtom::FerraidGptMetaEmpty => ForeignSignature::FerraidMetadata {
                    kind: FerraidMetaKind::MetaPartition,
                    array_guid: None,
                    in_gpt_part: Some(5),
                },
                SigAtom::FerraidGptIntentValid => ForeignSignature::FerraidMetadata {
                    kind: FerraidMetaKind::Intent,
                    array_guid: Some(self.intent_guid),
                    in_gpt_part: Some(3),
                },
                SigAtom::FerraidGptIntentEmpty => ForeignSignature::FerraidMetadata {
                    kind: FerraidMetaKind::IntentPartition,
                    array_guid: None,
                    in_gpt_part: Some(6),
                },
                SigAtom::FerraidGptParity => ForeignSignature::FerraidMetadata {
                    kind: FerraidMetaKind::ParityPartition,
                    array_guid: None,
                    in_gpt_part: Some(4),
                },
            }
        }
    }

    fn mask_has(mask: u32, atom: SigAtom) -> bool {
        mask & atom.bit() != 0
    }

    fn mask_has_valid_gpt(mask: u32) -> bool {
        SigAtom::ALL
            .into_iter()
            .any(|a| a.is_valid_gpt_part() && mask_has(mask, a))
    }

    fn mask_has_direct_ferraid(mask: u32) -> bool {
        SigAtom::ALL
            .into_iter()
            .any(|a| a.is_direct_ferraid() && mask_has(mask, a))
    }

    fn mask_has_slot_a_atom(mask: u32, lbs: u64) -> bool {
        mask_has(mask, SigAtom::Xfs)
            || mask_has(mask, SigAtom::Luks)
            || mask_has(mask, SigAtom::LegacyMbr)
            || mask_has(mask, SigAtom::ProtectiveMbr)
            || mask_has(mask, SigAtom::Lvm2)
            || mask_has(mask, SigAtom::Ext4)
            || (lbs == 512 && mask_has(mask, SigAtom::GptPrimarySig))
    }

    /// True when every atom in `mask` has a non-destructive on-disk placement at
    /// sector size `lbs` so `probe_foreign_signatures` detects every atom.
    fn is_physically_composable(mask: u32, lbs: u64) -> bool {
        debug_assert!(mask.count_ones() <= 3);
        if (mask_has(mask, SigAtom::LegacyMbr) && mask_has(mask, SigAtom::ProtectiveMbr))
            || (mask_has(mask, SigAtom::Xfs) && mask_has(mask, SigAtom::Luks))
            || (mask_has(mask, SigAtom::FerraidDirectConfig)
                && mask_has(mask, SigAtom::FerraidDirectIntent))
        {
            return false;
        }
        let has_gpt = mask_has_valid_gpt(mask);
        if has_gpt
            && (mask_has(mask, SigAtom::GptPrimarySig) || mask_has(mask, SigAtom::GptBackupSig))
        {
            return false;
        }
        let has_direct = mask_has_direct_ferraid(mask);
        // On 4Kn, raw primary GPT sig uses Slot B (4096); any Slot A atom leaves no
        // intact A/B page for direct Ferraid headers.
        !(!has_gpt
            && lbs == 4096
            && has_direct
            && mask_has(mask, SigAtom::GptPrimarySig)
            && mask_has_slot_a_atom(mask, lbs))
    }

    /// Disjoint GPT partition layouts for the 6 valid-GPT `SigAtom`s inside a 4 MiB image.
    struct GptPartSpec {
        atom: SigAtom,
        part_num: u32,
        type_guid: [u8; 16],
        uuid_byte: u8,
        start: u64,
        len: u64,
        name: &'static str,
    }

    const GPT_PART_SPECS: [GptPartSpec; 6] = [
        GptPartSpec {
            atom: SigAtom::GptClean,
            part_num: 1,
            type_guid: crate::disk::gpt::LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            uuid_byte: 0xA1,
            start: 1 << 20,
            len: 1 << 20,
            name: "data-p1",
        },
        GptPartSpec {
            atom: SigAtom::FerraidGptMetaConfig,
            part_num: 2,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            uuid_byte: 0xA2,
            start: 2 << 20,
            len: 64 << 10,
            name: "meta-cfg",
        },
        GptPartSpec {
            atom: SigAtom::FerraidGptIntentValid,
            part_num: 3,
            type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
            uuid_byte: 0xA3,
            start: (2 << 20) + (128 << 10),
            len: 64 << 10,
            name: "intent-hdr",
        },
        GptPartSpec {
            atom: SigAtom::FerraidGptParity,
            part_num: 4,
            type_guid: FERRAID_PARITY_TYPE_GUID_BYTES,
            uuid_byte: 0xA4,
            start: (2 << 20) + (512 << 10),
            len: 512 << 10,
            name: "parity-p4",
        },
        GptPartSpec {
            atom: SigAtom::FerraidGptMetaEmpty,
            part_num: 5,
            type_guid: FERRAID_META_TYPE_GUID_BYTES,
            uuid_byte: 0xA5,
            start: 3 << 20,
            len: 64 << 10,
            name: "meta-empty",
        },
        GptPartSpec {
            atom: SigAtom::FerraidGptIntentEmpty,
            part_num: 6,
            type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
            uuid_byte: 0xA6,
            start: (3 << 20) + (128 << 10),
            len: 64 << 10,
            name: "intent-empty",
        },
    ];

    /// Materialize `mask` as real bytes on `file` (`dev_len`, sector size `lbs`).
    /// Returns the written mdadm offset when `SigAtom::Mdadm` is set.
    fn write_mask_to_disk(
        file: &File,
        dev_len: u64,
        lbs: u64,
        mask: u32,
        tpl: &SweepTemplates,
    ) -> Option<u64> {
        file.set_len(0).unwrap();
        file.set_len(dev_len).unwrap();

        let has_gpt = mask_has_valid_gpt(mask);
        let direct_buf = if mask_has(mask, SigAtom::FerraidDirectConfig) {
            Some(&tpl.config_ab)
        } else if mask_has(mask, SigAtom::FerraidDirectIntent) {
            Some(&tpl.intent_ab)
        } else {
            None
        };

        if has_gpt {
            let parts: Vec<crate::disk::gpt::GptPartition> = GPT_PART_SPECS
                .iter()
                .filter(|s| mask_has(mask, s.atom))
                .map(|s| crate::disk::gpt::GptPartition {
                    part_num: s.part_num,
                    type_guid: s.type_guid,
                    part_uuid: [s.uuid_byte; 16],
                    first_lba: s.start / lbs,
                    last_lba: (s.start + s.len) / lbs - 1,
                    attributes: 0,
                    name: s.name.to_string(),
                })
                .collect();
            write_gpt_layout(file, dev_len, lbs, tpl.disk_guid, &parts).unwrap();

            if mask_has(mask, SigAtom::FerraidGptMetaConfig) {
                file.write_all_at(&tpl.config_ab, 2 << 20).unwrap();
            }
            if mask_has(mask, SigAtom::FerraidGptIntentValid) {
                file.write_all_at(&tpl.intent_ab, (2 << 20) + (128 << 10))
                    .unwrap();
            }

            if let Some(buf) = direct_buf {
                // Choose Slot A (0..4096) vs Slot B (4096..8192) to keep either Primary
                // or Backup GPT and every co-located atom intact.
                let use_slot_a = (lbs == 512 && mask_has(mask, SigAtom::Mdadm))
                    || (lbs == 4096 && !mask_has_slot_a_atom(mask, lbs));
                if use_slot_a {
                    file.write_all_at(&buf[..4096], 0).unwrap();
                } else {
                    file.write_all_at(&buf[4096..], 4096).unwrap();
                }
            }
        } else {
            if let Some(buf) = direct_buf {
                file.write_all_at(buf, 0).unwrap();
            }
            if mask_has(mask, SigAtom::GptPrimarySig) {
                file.write_all_at(b"EFI PART", lbs).unwrap();
            }
            if mask_has(mask, SigAtom::GptBackupSig) {
                file.write_all_at(b"EFI PART", dev_len - lbs).unwrap();
            }
        }

        if mask_has(mask, SigAtom::LegacyMbr) {
            file.write_all_at(&[0u8; 64], 446).unwrap();
            file.write_all_at(&[0x83], 450).unwrap();
            file.write_all_at(&[0x55, 0xAA], 510).unwrap();
        } else if mask_has(mask, SigAtom::ProtectiveMbr) && !has_gpt {
            file.write_all_at(&[0u8; 64], 446).unwrap();
            file.write_all_at(&[0xEE], 450).unwrap();
            file.write_all_at(&[0x55, 0xAA], 510).unwrap();
        }

        if mask_has(mask, SigAtom::Lvm2) {
            if lbs == 512 && (has_gpt || mask_has(mask, SigAtom::GptPrimarySig)) {
                file.write_all_at(b"LABELONE", 1536).unwrap();
                file.write_all_at(b"LVM2 001", 1536 + 24).unwrap();
            } else {
                file.write_all_at(b"LABELONE", 512).unwrap();
            }
        }

        let md_off = if mask_has(mask, SigAtom::Mdadm) {
            let use_v10_tail = (lbs == 4096 && (has_gpt || mask_has(mask, SigAtom::GptPrimarySig)))
                || (!has_gpt && direct_buf.is_some() && mask_has_slot_a_atom(mask, lbs));
            let off = if use_v10_tail { dev_len - 8192 } else { 4096 };
            file.write_all_at(&0xA92B_4EFCu32.to_le_bytes(), off)
                .unwrap();
            file.write_all_at(&1u32.to_le_bytes(), off + 4).unwrap();
            Some(off)
        } else {
            None
        };

        if mask_has(mask, SigAtom::Xfs) {
            file.write_all_at(b"XFSB", 0).unwrap();
            file.write_all_at(&[0x51; 16], 32).unwrap();
        }
        if mask_has(mask, SigAtom::Luks) {
            file.write_all_at(b"LUKS\xba\xbe", 0).unwrap();
            file.write_all_at(b"11223344-5566-7788-99AA-BBCCDDEEFF00\0", 168)
                .unwrap();
        }
        if mask_has(mask, SigAtom::Ext4) {
            file.write_all_at(&0xEF53u16.to_le_bytes(), 1080).unwrap();
            file.write_all_at(&[0x52; 16], 1128).unwrap();
        }
        if mask_has(mask, SigAtom::Btrfs) {
            file.write_all_at(&[0x53; 16], 65568).unwrap();
            file.write_all_at(b"_BHRfS_M", 65600).unwrap();
        }
        if mask_has(mask, SigAtom::Zfs) {
            let base = 128 << 10;
            file.write_all_at(&0x00BA_B10Cu64.to_le_bytes(), base)
                .unwrap();
            file.write_all_at(&42u64.to_le_bytes(), base + 16).unwrap();
            file.write_all_at(&0xCAFE_BABE_1234_5678u64.to_le_bytes(), base + 24)
                .unwrap();
        }

        md_off
    }

    fn assert_probed_contains_all_atoms(
        sigs: &[ForeignSignature],
        mask: u32,
        md_off: Option<u64>,
        tpl: &SweepTemplates,
        ctx: &str,
    ) {
        if mask == 0 {
            assert!(sigs.is_empty(), "{ctx}: expected blank, got {sigs:?}");
            return;
        }
        for atom in SigAtom::ALL {
            if !mask_has(mask, atom) {
                continue;
            }
            let found = match atom {
                SigAtom::GptClean => sigs.iter().any(|s| {
                    matches!(
                        s,
                        ForeignSignature::Gpt {
                            disk_guid: Some(g),
                            ..
                        } if g == &tpl.disk_guid_str
                    )
                }),
                SigAtom::GptPrimarySig => sigs.iter().any(|s| {
                    matches!(
                        s,
                        ForeignSignature::Gpt {
                            primary: true,
                            disk_guid: None,
                            ..
                        }
                    )
                }),
                SigAtom::GptBackupSig => sigs.iter().any(|s| {
                    matches!(
                        s,
                        ForeignSignature::Gpt {
                            backup: true,
                            disk_guid: None,
                            ..
                        }
                    )
                }),
                _ => sigs.contains(&tpl.expected_sig(atom, md_off.unwrap_or(4096))),
            };
            assert!(
                found,
                "{ctx}: atom {atom:?} missing from probed signatures: {sigs:?}"
            );
        }
        if !mask_has_valid_gpt(mask) {
            let expected_len = mask.count_ones() as usize
                - usize::from(
                    mask_has(mask, SigAtom::GptPrimarySig) && mask_has(mask, SigAtom::GptBackupSig),
                );
            assert_eq!(
                sigs.len(),
                expected_len,
                "{ctx}: unexpected extra/missing signatures (sigs={sigs:?})"
            );
        }
        assert_eq!(
            DiskClass::from_sigs(sigs),
            DiskClass::from_mask(mask),
            "{ctx}: probed disk class diverged from atom mask class (sigs={sigs:?})"
        );
    }

    fn sample_seeded_triples<F: Fn(u32) -> bool>(
        rng: &mut rand_chacha::ChaCha8Rng,
        count: usize,
        filter: F,
    ) -> Vec<u32> {
        use rand::Rng;

        let n = SigAtom::ALL.len();
        let mut triples = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                for k in (j + 1)..n {
                    let mask =
                        SigAtom::ALL[i].bit() | SigAtom::ALL[j].bit() | SigAtom::ALL[k].bit();
                    if filter(mask) {
                        triples.push(mask);
                    }
                }
            }
        }
        let take = count.min(triples.len());
        for i in 0..take {
            let j = rng.random_range(i..triples.len());
            triples.swap(i, j);
        }
        triples.truncate(take);
        triples
    }

    fn expected_first_fs(sigs: &[ForeignSignature]) -> Option<FsSignature> {
        sigs.iter().find_map(|s| match s {
            ForeignSignature::Filesystem(fs) => Some(fs.clone()),
            _ => None,
        })
    }

    #[test]
    fn preflight_signature_cartesian_sweep() {
        use crate::disk::device::ReadOnly;
        use rand_chacha::ChaCha8Rng;
        use rand_chacha::rand_core::SeedableRng;

        const DEV_LEN: u64 = 4 << 20;
        const SEEDED_TRIPLES: usize = 64;
        const ROLES: [TargetRole; 3] = [
            TargetRole::DataAdd,
            TargetRole::Parity,
            TargetRole::DataReplace,
        ];
        const OPTS_GRID: [PreflightOpts; 4] = [
            PreflightOpts {
                adopt: false,
                force: false,
            },
            PreflightOpts {
                adopt: true,
                force: false,
            },
            PreflightOpts {
                adopt: false,
                force: true,
            },
            PreflightOpts {
                adopt: true,
                force: true,
            },
        ];

        let seed = sweep_seed();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let tpl = SweepTemplates::build();
        let disk = temp_disk(DEV_LEN);

        // Exhaustive 0-, 1-, and 2-signature bitmasks across all 19 SigAtoms (1 + 19 + 171 = 191).
        let mut base_masks = Vec::with_capacity(191);
        base_masks.push(0u32);
        for a in SigAtom::ALL {
            base_masks.push(a.bit());
        }
        for i in 0..SigAtom::ALL.len() {
            for j in (i + 1)..SigAtom::ALL.len() {
                base_masks.push(SigAtom::ALL[i].bit() | SigAtom::ALL[j].bit());
            }
        }
        assert_eq!(base_masks.len(), 191);

        let mut on_disk_cells = 0usize;
        let mut locked_cells = 0usize;
        let mut synthetic_cells = 0usize;

        // ---- Part A: Real on-disk probe + policy sweep (512 B & 4Kn) ----
        struct ExtraProbeCase {
            name: &'static str,
            class: DiskClass,
            expected_sig: Option<ForeignSignature>,
            write: fn(&File, u64),
        }
        let extra_cases: [ExtraProbeCase; 10] = [
            ExtraProbeCase {
                name: "legacy-mbr-zero-ptable",
                class: DiskClass::ForeignBlocker,
                expected_sig: Some(ForeignSignature::Mbr { protective: false }),
                write: |f, _| {
                    f.write_all_at(&[0x55, 0xAA], 510).unwrap();
                },
            },
            ExtraProbeCase {
                name: "lvm2-sec0",
                class: DiskClass::ForeignBlocker,
                expected_sig: Some(ForeignSignature::Lvm2Pv),
                write: |f, _| {
                    f.write_all_at(b"LABELONE", 0).unwrap();
                    f.write_all_at(b"LVM2 001", 24).unwrap();
                },
            },
            ExtraProbeCase {
                name: "lvm2-sec2",
                class: DiskClass::ForeignBlocker,
                expected_sig: Some(ForeignSignature::Lvm2Pv),
                write: |f, _| {
                    f.write_all_at(b"LABELONE", 1024).unwrap();
                    f.write_all_at(b"LVM2 001", 1024 + 24).unwrap();
                },
            },
            ExtraProbeCase {
                name: "lvm2-sec3-no-type-guard",
                class: DiskClass::Blank,
                expected_sig: None,
                write: |f, _| {
                    f.write_all_at(b"LABELONE", 1536).unwrap();
                },
            },
            ExtraProbeCase {
                name: "mdadm-v11-off0",
                class: DiskClass::ForeignBlocker,
                expected_sig: Some(ForeignSignature::Mdadm { offset: 0 }),
                write: |f, _| {
                    f.write_all_at(&0xA92B_4EFCu32.to_le_bytes(), 0).unwrap();
                    f.write_all_at(&1u32.to_le_bytes(), 4).unwrap();
                },
            },
            ExtraProbeCase {
                name: "mdadm-v11-bad-major-guard",
                class: DiskClass::Blank,
                expected_sig: None,
                write: |f, _| {
                    f.write_all_at(&0xA92B_4EFCu32.to_le_bytes(), 0).unwrap();
                    f.write_all_at(&0u32.to_le_bytes(), 4).unwrap();
                },
            },
            ExtraProbeCase {
                name: "mdadm-v10-tail",
                class: DiskClass::ForeignBlocker,
                expected_sig: Some(ForeignSignature::Mdadm {
                    offset: DEV_LEN - 8192,
                }),
                write: |f, _| {
                    let tail = DEV_LEN - 8192;
                    f.write_all_at(&0xA92B_4EFCu32.to_le_bytes(), tail).unwrap();
                    f.write_all_at(&1u32.to_le_bytes(), tail + 4).unwrap();
                },
            },
            ExtraProbeCase {
                name: "mdadm-v10-bad-major-guard",
                class: DiskClass::Blank,
                expected_sig: None,
                write: |f, _| {
                    let tail = DEV_LEN - 8192;
                    f.write_all_at(&0xA92B_4EFCu32.to_le_bytes(), tail).unwrap();
                    f.write_all_at(&2u32.to_le_bytes(), tail + 4).unwrap();
                },
            },
            ExtraProbeCase {
                name: "zfs-be-multi-txg",
                class: DiskClass::Adoptable,
                expected_sig: Some(ForeignSignature::Filesystem(FsSignature {
                    kind: FsKind::Zfs,
                    uuid: "9999aaaabbbbcccc".into(),
                })),
                write: |f, _| {
                    let base = 128 << 10;
                    f.write_all_at(&0x00BA_B10Cu64.to_le_bytes(), base).unwrap();
                    f.write_all_at(&10u64.to_le_bytes(), base + 16).unwrap();
                    f.write_all_at(&0x1111u64.to_le_bytes(), base + 24).unwrap();
                    let slot5 = base + 5 * 1024;
                    f.write_all_at(&0x00BA_B10Cu64.to_be_bytes(), slot5)
                        .unwrap();
                    f.write_all_at(&99u64.to_be_bytes(), slot5 + 16).unwrap();
                    f.write_all_at(&0x9999_AAAA_BBBB_CCCCu64.to_be_bytes(), slot5 + 24)
                        .unwrap();
                },
            },
            ExtraProbeCase {
                name: "gpt-wrong-lbs-boundary",
                class: DiskClass::Blank,
                expected_sig: None,
                write: |f, lbs| {
                    let other_lbs = if lbs == 512 { 4096 } else { 512 };
                    f.write_all_at(b"EFI PART", other_lbs).unwrap();
                },
            },
        ];

        for lbs in [512u64, 4096u64] {
            let triples = sample_seeded_triples(&mut rng, SEEDED_TRIPLES, |m| {
                is_physically_composable(m, lbs)
            });
            assert_eq!(triples.len(), SEEDED_TRIPLES);

            let composable_base: Vec<u32> = base_masks
                .iter()
                .copied()
                .filter(|&m| is_physically_composable(m, lbs))
                .collect();
            assert_eq!(composable_base.len(), 176);

            for mask in composable_base.into_iter().chain(triples) {
                let md_off = write_mask_to_disk(disk.as_file(), DEV_LEN, lbs, mask, &tpl);
                let sigs =
                    probe_foreign_signatures(disk.as_file(), DEV_LEN, lbs).unwrap_or_else(|e| {
                        panic!("probe failed (seed={seed:#x} lbs={lbs} mask={mask:#x}): {e:#}")
                    });
                let base_ctx = format!("on-disk(seed={seed:#x} lbs={lbs} mask={mask:#x})");
                assert_probed_contains_all_atoms(&sigs, mask, md_off, &tpl, &base_ctx);

                let summary = classify_signatures(&sigs);
                let class = DiskClass::from_mask(mask);
                let want_fs = expected_first_fs(&sigs);
                assert_eq!(summary.fs_sig, want_fs, "{base_ctx}: fs_sig mismatch");

                let inspected = synthetic_inspected(disk.path(), &sigs, &summary);
                let bits = mask.count_ones();
                for role in ROLES {
                    for opts in OPTS_GRID {
                        let expected = expected_policy(class, role, opts);
                        let cell_ctx = format!("{base_ctx} role={role:?} opts={opts:?}");
                        let assessment = assess_target_policy(&inspected, role, opts);
                        assert_policy_result(
                            assessment,
                            expected,
                            disk.path(),
                            class,
                            role,
                            opts,
                            &cell_ctx,
                        );
                        on_disk_cells += 1;

                        // Exercise full locked pipeline on blank + all 1-sig cells (512 B & 4Kn)
                        // and on every 512 B 2-sig DataAdd adopt/force cell.
                        let run_locked = bits <= 1
                            || (lbs == 512
                                && bits == 2
                                && role == TargetRole::DataAdd
                                && (opts.adopt ^ opts.force));
                        if run_locked {
                            let locked_res = if lbs == 512 {
                                preflight_and_lock::<ReadOnly>(disk.path(), role, opts)
                            } else {
                                let backing =
                                    open_exclusive_backing::<ReadOnly>(disk.path()).unwrap();
                                let mut synth = synthetic_inspected(disk.path(), &sigs, &summary);
                                synth.identity = backing.identity();
                                verify_locked_inspected(backing, synth, role, opts)
                            };
                            let action_res = locked_res.map(|verified| {
                                let rep = verified.report();
                                assert_eq!(rep.signatures, sigs, "{cell_ctx}: report sigs");
                                assert_eq!(rep.fs_sig, want_fs, "{cell_ctx}: report fs_sig");
                                rep.action
                            });
                            assert_outcome_result(
                                action_res,
                                expected,
                                disk.path(),
                                role,
                                &format!("locked-{cell_ctx}"),
                            );
                            locked_cells += 1;
                        }
                    }
                }
            }

            for case in &extra_cases {
                disk.as_file().set_len(0).unwrap();
                disk.as_file().set_len(DEV_LEN).unwrap();
                (case.write)(disk.as_file(), lbs);
                let sigs = probe_foreign_signatures(disk.as_file(), DEV_LEN, lbs).unwrap();
                let ctx = format!("extra(seed={seed:#x} lbs={lbs} case={})", case.name);
                let expected_sigs: Vec<ForeignSignature> =
                    case.expected_sig.iter().cloned().collect();
                assert_eq!(
                    sigs, expected_sigs,
                    "{ctx}: exact probed signatures mismatch"
                );
                assert_eq!(
                    DiskClass::from_sigs(&sigs),
                    case.class,
                    "{ctx}: unexpected DiskClass for sigs={sigs:?}"
                );
                let summary = classify_signatures(&sigs);
                let inspected = synthetic_inspected(disk.path(), &sigs, &summary);
                for role in ROLES {
                    for opts in OPTS_GRID {
                        let expected = expected_policy(case.class, role, opts);
                        let assessment = assess_target_policy(&inspected, role, opts);
                        assert_policy_result(
                            assessment,
                            expected,
                            disk.path(),
                            case.class,
                            role,
                            opts,
                            &format!("{ctx} role={role:?} opts={opts:?}"),
                        );
                        on_disk_cells += 1;
                    }
                }
            }
        }

        // ---- Part B: Zero-exclusion synthetic signature-vector sweep ----
        // Covers all 191 0-/1-/2-sig combinations (including physically overlapping
        // pairs like Xfs+Luks, LegacyMbr+ProtectiveMbr, DirectConfig+DirectIntent)
        // plus seeded 3-sig subsets.
        let synth_triples = sample_seeded_triples(&mut rng, SEEDED_TRIPLES, |_| true);
        assert_eq!(synth_triples.len(), SEEDED_TRIPLES);

        for mask in base_masks.into_iter().chain(synth_triples) {
            let sigs: Vec<ForeignSignature> = SigAtom::ALL
                .into_iter()
                .filter(|&a| mask_has(mask, a))
                .map(|a| tpl.expected_sig(a, DEV_LEN - 8192))
                .collect();
            let class = DiskClass::from_mask(mask);
            assert_eq!(DiskClass::from_sigs(&sigs), class);
            let summary = classify_signatures(&sigs);
            assert_eq!(summary.fs_sig, expected_first_fs(&sigs));
            let inspected = synthetic_inspected(disk.path(), &sigs, &summary);

            for role in ROLES {
                for opts in OPTS_GRID {
                    let expected = expected_policy(class, role, opts);
                    let assessment = assess_target_policy(&inspected, role, opts);
                    assert_policy_result(
                        assessment,
                        expected,
                        disk.path(),
                        class,
                        role,
                        opts,
                        &format!(
                            "synth(seed={seed:#x} mask={mask:#x} role={role:?} opts={opts:?})"
                        ),
                    );
                    synthetic_cells += 1;
                }
            }
        }

        // Exact cell-count guardrails:
        // Part A: 2 sector sizes * (176 base + 64 triples + 10 extra) * 12 = 6,000 on-disk cells
        // Locked: 2 * (20 * 12) + 156 * 2 = 792 full locked-pipeline cells
        // Part B: (191 base + 64 triples) * 12 = 3,060 zero-exclusion synthetic cells
        assert_eq!(on_disk_cells, 6_000);
        assert_eq!(locked_cells, 792);
        assert_eq!(synthetic_cells, 3_060);
    }

    #[test]
    fn probe_sealed_config_or_intent_propagates_read_and_slice_errors() {
        use std::fs::OpenOptions;

        let disk = temp_disk(64 << 10);

        // 1. Tiny windows (< PAGE_SIZE) cleanly return Ok(None).
        let ro_fdev = FileDev::open(disk.path(), false).unwrap();
        assert_eq!(
            probe_sealed_config_or_intent(disk.as_file(), 512, &ro_fdev, 0, 512).unwrap(),
            None
        );

        // 2. Out-of-bounds slice window propagates DevError::InvalidRange.
        assert!(
            probe_sealed_config_or_intent(disk.as_file(), 512, &ro_fdev, 1 << 20, CONFIG_MIN_BYTES)
                .is_err(),
            "out-of-bounds config slice must return Err instead of Ok(None)"
        );

        // 3. Unreadable fd (`O_WRONLY` -> EBADF) propagates read error from both config & intent paths.
        let wronly_a = OpenOptions::new().write(true).open(disk.path()).unwrap();
        let wronly_b = wronly_a.try_clone().unwrap();
        let wronly_fdev = FileDev::from_file_with_align(wronly_b, 512).unwrap();
        assert!(
            probe_sealed_config_or_intent(&wronly_a, 512, &wronly_fdev, 0, CONFIG_MIN_BYTES)
                .is_err(),
            "read error on config window must return Err instead of Ok(None)"
        );
        assert!(
            probe_sealed_config_or_intent(&wronly_a, 512, &wronly_fdev, 0, 4096).is_err(),
            "read error on single-page intent window must return Err instead of Ok(None)"
        );
    }

    #[test]
    fn ensure_not_pool_member_matches_payload_meta_intent_and_4kn_backup_gpt() {
        use crate::disk::gpt::{
            FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID_BYTES, GptPartition,
            LINUX_FILESYSTEM_TYPE_GUID_BYTES, generate_gpt_uuid, guid_to_gpt_bytes,
            write_gpt_layout,
        };
        use ferraid_core::meta::{
            ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, IntentPartUuid,
            MemberState, MetaPartUuid, PayloadPartUuid, PoolGuid, PoolName,
        };
        use ferraid_core::parity::{DataSlot, ParityKind};
        use std::os::unix::fs::FileExt;

        let d0_pu = PayloadPartUuid::from_bytes([0x11; 16]).unwrap();
        let d0_mu = MetaPartUuid::from_bytes([0x12; 16]).unwrap();
        let p0_pu = PayloadPartUuid::from_bytes([0x21; 16]).unwrap();
        let p0_mu = MetaPartUuid::from_bytes([0x22; 16]).unwrap();
        let p0_iu = IntentPartUuid::from_bytes([0x23; 16]).unwrap();
        let other_pu = Guid([0x99; 16]);

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid: PoolGuid::from_bytes([0xAA; 16]).unwrap(),
            array_name: PoolName::new("guardpool").unwrap(),
            granule_size: 4096,
            region_size: 65536,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 1,
            members: vec![
                MemberMeta::new_data(
                    d0_pu,
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    1 << 20,
                    Some(d0_mu),
                ),
                MemberMeta::new_parity(
                    p0_pu,
                    ParityKind::P,
                    MemberState::Ok,
                    1 << 20,
                    0,
                    Some(p0_mu),
                    Some(p0_iu),
                ),
            ],
            lineage: Vec::new(),
        };

        // Pure matcher covers payload, meta, intent, and unrelated UUIDs.
        assert_eq!(
            find_matching_pool_member(&[other_pu, d0_pu.as_guid()], &meta).map(|(m, k, g)| (
                m.label(),
                k,
                g
            )),
            Some(("data-0".into(), "payload", d0_pu.as_guid()))
        );
        assert_eq!(
            find_matching_pool_member(&[d0_mu.as_guid()], &meta).map(|(m, k, g)| (m.label(), k, g)),
            Some(("data-0".into(), "config metadata", d0_mu.as_guid()))
        );
        assert_eq!(
            find_matching_pool_member(&[p0_iu.as_guid()], &meta).map(|(m, k, g)| (m.label(), k, g)),
            Some(("parity-0".into(), "intent log", p0_iu.as_guid()))
        );
        assert!(find_matching_pool_member(&[other_pu], &meta).is_none());

        // On-disk 4096 B GPT image with primary header zeroed (Backup GPT only)
        // carrying a member's intent_part_uuid must still be rejected.
        let disk = temp_disk(4 << 20);
        write_gpt_layout(
            disk.as_file(),
            4 << 20,
            4096,
            generate_gpt_uuid().unwrap(),
            &[GptPartition {
                part_num: 1,
                type_guid: FERRAID_INTENT_TYPE_GUID_BYTES,
                part_uuid: guid_to_gpt_bytes(p0_iu.as_guid()),
                first_lba: (1 << 20) / 4096,
                last_lba: ((2 << 20) / 4096) - 1,
                attributes: 0,
                name: "intent".into(),
            }],
        )
        .unwrap();
        // Corrupt Primary GPT at LBA 1 (offset 4096) so Backup GPT fallback is exercised.
        disk.as_file().write_all_at(&[0u8; 4096], 4096).unwrap();
        let insp = open_inspect_backing(disk.path()).unwrap();
        let err = ensure_not_pool_member(disk.path(), insp.as_backing_ref(), &meta).unwrap_err();
        assert!(
            matches!(
                err.downcast_ref::<PlanError>(),
                Some(PlanError::PreFlightFailed(msg))
                    if msg.contains("intent log") && msg.contains("parity-0")
            ),
            "expected PreFlightFailed on backup 4Kn GPT intent UUID, got: {err:#}"
        );

        // Disk with only an unrelated GPT partition passes.
        let ok_disk = temp_disk(4 << 20);
        write_gpt_layout(
            ok_disk.as_file(),
            4 << 20,
            512,
            generate_gpt_uuid().unwrap(),
            &[GptPartition {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: guid_to_gpt_bytes(other_pu),
                first_lba: (1 << 20) / 512,
                last_lba: ((2 << 20) / 512) - 1,
                attributes: 0,
                name: "other".into(),
            }],
        )
        .unwrap();
        let ok_insp = open_inspect_backing(ok_disk.path()).unwrap();
        ensure_not_pool_member(ok_disk.path(), ok_insp.as_backing_ref(), &meta).unwrap();

        // Disk carrying a member's meta_part_uuid in Partition 2 is also rejected.
        let meta_disk = temp_disk(4 << 20);
        write_gpt_layout(
            meta_disk.as_file(),
            4 << 20,
            512,
            generate_gpt_uuid().unwrap(),
            &[GptPartition {
                part_num: 2,
                type_guid: FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: guid_to_gpt_bytes(p0_mu.as_guid()),
                first_lba: (1 << 20) / 512,
                last_lba: ((2 << 20) / 512) - 1,
                attributes: 0,
                name: "meta".into(),
            }],
        )
        .unwrap();
        let meta_insp = open_inspect_backing(meta_disk.path()).unwrap();
        let meta_err = ensure_not_pool_member(meta_disk.path(), meta_insp.as_backing_ref(), &meta)
            .unwrap_err();
        assert!(
            matches!(
                meta_err.downcast_ref::<PlanError>(),
                Some(PlanError::PreFlightFailed(msg))
                    if msg.contains("config metadata") && msg.contains("parity-0")
            ),
            "expected PreFlightFailed on meta_part_uuid, got: {meta_err:#}"
        );
    }
}
