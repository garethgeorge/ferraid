//! Strictly lockless read-only disk probing and pool grouping.
//!
//! Zero `flock`, zero `O_EXCL`, zero writes. Whole disks/images are sliced in
//! userspace via GPT headers (`try_read_gpt_any_lbs`); explicit kernel
//! partition leaves are inspected via sysfs without opening or locking their
//! parent whole disk.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::{DecodedConfigPage, read_best};
use ferraid_core::file_dev::FileDev;
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_core::intent::IntentLog;
use ferraid_core::meta::{ArrayMeta, Guid, MetaPartUuid};

use crate::disk::device::{
    BackingRef, DeviceKey, device_key_for, is_block_partition, lookup_kernel_partition_for_dev,
    open_inspect_backing, resolve_parent_dev_num, scan_whole_block_devices,
};
use crate::disk::gpt::{
    FERRAID_INTENT_TYPE_GUID, FERRAID_INTENT_TYPE_GUID_BYTES, FERRAID_META_TYPE_GUID,
    FERRAID_META_TYPE_GUID_BYTES, try_read_gpt_any_lbs,
};
use crate::disk::identity_bind::{CandidateDevice, DevNum, guid_eq};

/// Inspect a single opened [`BackingRef`] (GPT meta/intent partitions or
/// non-GPT raw/leaf container) and return all authenticated owning pool GUIDs
/// plus an optional pool name from any decoded `ConfigPage`.
pub fn inspect_device_pool_owners(
    backing: BackingRef<'_>,
) -> Result<(BTreeSet<Guid>, Option<String>)> {
    let mut guids = BTreeSet::new();
    let mut name: Option<String> = None;

    let fdev = backing.clone_file_dev()?;
    let mut probe_slice = |slice: &FileDev, is_meta: bool, is_intent: bool| {
        if is_meta
            && slice.len_bytes() >= CONFIG_MIN_BYTES
            && let Ok(Some(decoded)) = smol::block_on(read_best(slice, None))
        {
            guids.insert(decoded.meta.array_guid.as_guid());
            if name.is_none() {
                name = Some(decoded.meta.array_name.into_string());
            }
        }
        if is_intent && let Ok(intent) = smol::block_on(IntentLog::open(slice.clone())) {
            guids.insert(Guid::from_bytes(*intent.params().array_uuid()));
        }
    };

    let dev_len = backing.len_bytes();
    if let Some(gpt) = try_read_gpt_any_lbs(
        backing.as_file(),
        dev_len,
        u64::from(backing.logical_bs()),
        backing.is_block(),
    ) {
        for part in gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES) {
            let p_start = part.start_bytes(gpt.logical_bs);
            let p_len = part.len_bytes(gpt.logical_bs);
            if p_start.checked_add(p_len).is_some_and(|e| e <= dev_len)
                && let Ok(slice) = fdev.slice(p_start, p_len)
            {
                probe_slice(&slice, true, false);
            }
        }
        for part in gpt.find_by_type(&FERRAID_INTENT_TYPE_GUID_BYTES) {
            let p_start = part.start_bytes(gpt.logical_bs);
            let p_len = part.len_bytes(gpt.logical_bs);
            if p_start.checked_add(p_len).is_some_and(|e| e <= dev_len)
                && let Ok(slice) = fdev.slice(p_start, p_len)
            {
                probe_slice(&slice, false, true);
            }
        }
        return Ok((guids, name));
    }

    if backing.is_partition() {
        if let Some(id) = lookup_kernel_partition_for_dev(backing.dev_num()) {
            let is_meta = id
                .gpt_type_guid
                .eq_ignore_ascii_case(FERRAID_META_TYPE_GUID);
            let is_intent = id
                .gpt_type_guid
                .eq_ignore_ascii_case(FERRAID_INTENT_TYPE_GUID);
            probe_slice(&fdev, is_meta, is_intent);
        }
        return Ok((guids, name));
    }

    probe_slice(&fdev, true, true);
    Ok((guids, name))
}

/// How a [`ProbedSlice`] was obtained from its backing device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceOrigin {
    /// Virtually sliced from a whole disk/image using its UEFI GPT table.
    GptVirtual,
    /// Explicitly supplied Linux kernel block partition leaf node.
    KernelPartitionLeaf,
}

/// One non-metadata slice (payload partition or intent partition) discovered
/// on a [`ProbedDisk`].
#[derive(Debug, Clone)]
pub struct ProbedSlice {
    /// Whether this slice comes from a virtual GPT window or a kernel partition leaf.
    pub origin: SliceOrigin,
    /// Preserved absolute path (or canonical path for relative inputs) to the
    /// backing device or image file.
    pub path: PathBuf,
    /// Byte offset inside `path` where this slice starts.
    pub slice_off: u64,
    /// Logical byte length of this slice.
    pub slice_len: u64,
    /// GPT `UniquePartitionGUID`, if known.
    pub part_uuid: Option<Guid>,
    /// GPT `PartitionTypeGUID` (lowercase hyphenated), if known.
    pub gpt_type_guid: Option<String>,
    /// GPT `DiskGUID` (lowercase hyphenated), if known.
    pub disk_guid: Option<String>,
}

/// One probed `ConfigPage` container (GPT Partition 2 slice, kernel Partition 2
/// node, or raw `config.img`).
#[derive(Debug, Clone)]
pub struct ProbedConfigSlice {
    pub key: DeviceKey,
    pub path: PathBuf,
    pub slice_off: u64,
    pub slice_len: u64,
    pub dev_len_bytes: u64,
    pub part_uuid: Option<MetaPartUuid>,
    pub disk_guid: Option<String>,
    pub decoded: Option<DecodedConfigPage>,
}

impl ProbedConfigSlice {
    /// True when this replica spans the entire backing file/device `[0..len)`
    /// (raw `config.img` or kernel Partition 2 node) rather than an auto-sliced
    /// GPT Partition 2 inside a whole disk/image.
    pub(crate) fn is_whole_container(&self) -> bool {
        self.slice_off == 0 && self.slice_len == self.dev_len_bytes
    }
}

/// Read-only snapshot of one deduplicated disk, partition leaf, or image file.
///
/// Stores the real OS [`DevNum`] with NO synthetic `dev_num.1.wrapping_add(part_num)`
/// offsets so partitions never collide with real neighbor devices.
#[derive(Debug, Clone)]
pub struct ProbedDisk {
    pub key: DeviceKey,
    pub path: PathBuf,
    pub dev_num: DevNum,
    pub parent_dev_num: Option<DevNum>,
    pub dev_len_bytes: u64,
    pub logical_bs: u32,
    pub is_block: bool,
    pub is_partition: bool,
    pub disk_guid: Option<String>,
    /// Non-metadata slices (payload / intent / whole raw).
    pub slices: Vec<ProbedSlice>,
    /// Discovered `ConfigPage` containers (GPT Partition 2 / kernel P2 / raw `config.img`).
    pub config_slices: Vec<ProbedConfigSlice>,
}

impl ProbedDisk {
    /// Convert this disk's non-metadata slices into [`CandidateDevice`] values
    /// for [`crate::disk::identity_bind::bind_array_members`].
    pub(crate) fn to_bind_candidates(&self) -> Vec<CandidateDevice> {
        self.slices
            .iter()
            .map(|s| CandidateDevice {
                path: s.path.clone(),
                dev_len_bytes: s.slice_len,
                dev_num: self.dev_num,
                parent_dev_num: match s.origin {
                    SliceOrigin::GptVirtual => Some(self.dev_num),
                    SliceOrigin::KernelPartitionLeaf => self.parent_dev_num,
                },
                part_uuid: s.part_uuid,
                disk_guid: s.disk_guid.clone().or_else(|| self.disk_guid.clone()),
                gpt_type_guid: s.gpt_type_guid.clone(),
            })
            .collect()
    }
}

/// Options controlling [`probe_disks`] and [`probe_pools`].
#[derive(Debug, Clone, Default)]
pub struct ProbeOptions {
    /// Skip unreadable, unstatable, unsupported, or zero-size paths instead of failing.
    pub skip_unreadable: bool,
    /// Optional directory override used when `devices` is empty and
    /// `auto_scan_when_empty` is `true`. When `None`, enumerates whole block
    /// devices via [`scan_whole_block_devices`].
    pub scan_dir: Option<PathBuf>,
    /// When `true` and `devices` is empty, scan `scan_dir` (or `/sys/block`).
    pub auto_scan_when_empty: bool,
}

/// One pool grouped from readable on-disk `ConfigPage` replicas.
#[derive(Debug, Clone)]
pub struct ProbedPool {
    pub array_guid: Guid,
    pub meta: ArrayMeta,
    pub seqno: u64,
    pub epoch: u64,
    /// `(device_path, meta_part_uuid_opt)` for each discovered config replica.
    pub member_paths: Vec<(PathBuf, Option<Guid>)>,
}

fn read_scan_dir_entries(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("scan directory {}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .collect();
    entries.sort();
    Ok(entries
        .into_iter()
        .filter(|p| !is_block_partition(p))
        .collect())
}

fn dedup_input_paths(raw_paths: Vec<PathBuf>) -> Vec<PathBuf> {
    // Deduplicate by canonical DeviceKey (or canonical path when stat fails).
    let mut seen_keys: BTreeSet<DeviceKey> = BTreeSet::new();
    let mut seen_paths: BTreeSet<PathBuf> = BTreeSet::new();
    let mut out: Vec<PathBuf> = Vec::new();
    for path in raw_paths {
        let canon = match std::fs::canonicalize(&path) {
            Ok(c) => c,
            Err(_) => {
                if seen_paths.insert(path.clone()) {
                    out.push(path);
                }
                continue;
            }
        };
        let unique = match std::fs::metadata(&canon)
            .ok()
            .and_then(|md| device_key_for(&md))
        {
            Some((key, _, _)) => seen_keys.insert(key),
            None => seen_paths.insert(canon),
        };
        if unique {
            out.push(path);
        }
    }
    out
}

fn collect_input_paths(devices: &[PathBuf], opts: &ProbeOptions) -> Result<(Vec<PathBuf>, bool)> {
    let auto_scanned = opts.auto_scan_when_empty && devices.is_empty();
    if devices.is_empty() && !auto_scanned {
        return Ok((Vec::new(), false));
    }

    let raw_paths: Vec<PathBuf> = if !devices.is_empty() {
        devices.to_vec()
    } else if let Some(ref dir) = opts.scan_dir {
        match read_scan_dir_entries(dir) {
            Ok(entries) => entries,
            Err(e) if opts.skip_unreadable => {
                log::debug!("auto-scan: skipping unreadable scan dir: {e:#}");
                Vec::new()
            }
            Err(e) => return Err(e),
        }
    } else {
        scan_whole_block_devices()
    };

    Ok((dedup_input_paths(raw_paths), auto_scanned))
}

fn log_skip(auto_scanned: bool, msg: std::fmt::Arguments<'_>) {
    if auto_scanned {
        log::debug!("auto-scan: {msg}");
    } else {
        log::warn!("degraded probe: {msg}");
    }
}

/// Probe a single path strictly read-only via [`open_inspect_backing`].
/// Returns `Ok(None)` when skipped under `skip_unreadable`.
pub(crate) fn probe_one_path(
    path: &Path,
    skip_unreadable: bool,
    auto_scanned: bool,
) -> Result<Option<ProbedDisk>> {
    let canon = match std::fs::canonicalize(path) {
        Ok(c) => c,
        Err(e) if skip_unreadable => {
            log_skip(
                auto_scanned,
                format_args!("skipping unreadable path {}: {e}", path.display()),
            );
            return Ok(None);
        }
        Err(e) => return Err(e).with_context(|| format!("resolve {}", path.display())),
    };
    let display_path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        canon.clone()
    };
    let backing = match open_inspect_backing(&canon) {
        Ok(b) => b,
        Err(e) if skip_unreadable => {
            log_skip(
                auto_scanned,
                format_args!("skipping unreadable device {}: {e:#}", canon.display()),
            );
            return Ok(None);
        }
        Err(e) => return Err(e),
    };
    if backing.len_bytes() == 0 && skip_unreadable {
        log_skip(
            auto_scanned,
            format_args!("skipping zero-size device {}", canon.display()),
        );
        return Ok(None);
    }

    let key = backing.key();
    let dev_num = backing.dev_num();
    let is_block = backing.is_block();
    let is_partition = backing.is_partition();
    let dev_len = backing.len_bytes();
    let logical_bs = backing.logical_bs();

    // Branch 1 — Explicit kernel partition leaf: do NOT parse a GPT inside it
    // and do NOT open/lock its parent whole disk.
    if is_partition {
        let parent_dev_num = resolve_parent_dev_num(dev_num.0, dev_num.1);
        let (part_uuid, gpt_type_guid, disk_guid) = lookup_kernel_partition_for_dev(dev_num)
            .map(|id| {
                (
                    Some(id.part_uuid.as_guid()),
                    Some(id.gpt_type_guid),
                    Some(id.disk_guid),
                )
            })
            .unwrap_or((None, None, None));
        let fdev = match backing.into_file_dev() {
            Ok(d) => d,
            Err(e) if skip_unreadable => {
                log_skip(
                    auto_scanned,
                    format_args!("skipping {}: {e:#}", canon.display()),
                );
                return Ok(None);
            }
            Err(e) => return Err(e),
        };

        let mut slices = Vec::new();
        let mut config_slices = Vec::new();
        let is_meta = gpt_type_guid
            .as_deref()
            .is_some_and(|g| guid_eq(g, FERRAID_META_TYPE_GUID));
        if is_meta {
            let decoded = if dev_len >= CONFIG_MIN_BYTES {
                smol::block_on(read_best(&fdev, None)).unwrap_or_default()
            } else {
                None
            };
            config_slices.push(ProbedConfigSlice {
                key,
                path: display_path.clone(),
                slice_off: 0,
                slice_len: dev_len,
                dev_len_bytes: dev_len,
                part_uuid: part_uuid.and_then(MetaPartUuid::try_new),
                disk_guid: disk_guid.clone(),
                decoded,
            });
        } else {
            slices.push(ProbedSlice {
                origin: SliceOrigin::KernelPartitionLeaf,
                path: display_path.clone(),
                slice_off: 0,
                slice_len: dev_len,
                part_uuid,
                gpt_type_guid,
                disk_guid: disk_guid.clone(),
            });
        }

        return Ok(Some(ProbedDisk {
            key,
            path: display_path,
            dev_num,
            parent_dev_num,
            dev_len_bytes: dev_len,
            logical_bs,
            is_block,
            is_partition,
            disk_guid,
            slices,
            config_slices,
        }));
    }

    // Branch 2 — Whole disk / volume / `.img`.
    let gpt_opt = try_read_gpt_any_lbs(backing.as_file(), dev_len, u64::from(logical_bs), is_block);
    let fdev = match backing.into_file_dev() {
        Ok(d) => d,
        Err(e) if skip_unreadable => {
            log_skip(
                auto_scanned,
                format_args!("skipping {}: {e:#}", canon.display()),
            );
            return Ok(None);
        }
        Err(e) => return Err(e),
    };

    if let Some(gpt) = gpt_opt {
        let disk_guid_str = gpt.disk_guid_str();
        let lbs = gpt.logical_bs;
        let mut slices = Vec::new();
        let mut config_slices = Vec::new();
        let mut seen_meta_offs = BTreeSet::new();

        for part in &gpt.partitions {
            let p_start = part.start_bytes(lbs);
            let p_len = part.len_bytes(lbs);
            if p_start.checked_add(p_len).is_none_or(|end| end > dev_len) {
                continue;
            }
            if part.type_guid == FERRAID_META_TYPE_GUID_BYTES {
                if p_len < CONFIG_MIN_BYTES || !seen_meta_offs.insert(p_start) {
                    continue;
                }
                let decoded = fdev
                    .slice(p_start, p_len)
                    .ok()
                    .and_then(|s| smol::block_on(read_best(&s, None)).ok().flatten());
                config_slices.push(ProbedConfigSlice {
                    key,
                    path: display_path.clone(),
                    slice_off: p_start,
                    slice_len: p_len,
                    dev_len_bytes: dev_len,
                    part_uuid: part.meta_part_uuid(),
                    disk_guid: Some(disk_guid_str.clone()),
                    decoded,
                });
            } else {
                slices.push(ProbedSlice {
                    origin: SliceOrigin::GptVirtual,
                    path: display_path.clone(),
                    slice_off: p_start,
                    slice_len: p_len,
                    part_uuid: Some(part.part_uuid_guid()),
                    gpt_type_guid: Some(part.type_guid_str()),
                    disk_guid: Some(disk_guid_str.clone()),
                });
            }
        }

        return Ok(Some(ProbedDisk {
            key,
            path: display_path,
            dev_num,
            parent_dev_num: None,
            dev_len_bytes: dev_len,
            logical_bs,
            is_block,
            is_partition,
            disk_guid: Some(disk_guid_str),
            slices,
            config_slices,
        }));
    }

    // Branch 3 — No GPT (raw `config.img` or unpartitioned disk/image).
    let direct_decoded: Option<DecodedConfigPage> = if !is_block && dev_len >= CONFIG_MIN_BYTES {
        smol::block_on(read_best(&fdev, None)).unwrap_or_default()
    } else {
        None
    };
    let config_slices = if let Some(decoded) = direct_decoded {
        vec![ProbedConfigSlice {
            key,
            path: display_path.clone(),
            slice_off: 0,
            slice_len: dev_len,
            dev_len_bytes: dev_len,
            part_uuid: None,
            disk_guid: None,
            decoded: Some(decoded),
        }]
    } else {
        Vec::new()
    };

    Ok(Some(ProbedDisk {
        key,
        path: display_path,
        dev_num,
        parent_dev_num: None,
        dev_len_bytes: dev_len,
        logical_bs,
        is_block,
        is_partition,
        disk_guid: None,
        slices: Vec::new(),
        config_slices,
    }))
}

/// Strictly read-only inspection of `devices` (or `scan_dir` / `/sys/block`
/// when empty and `auto_scan_when_empty == true`).
pub(crate) fn probe_disks(devices: &[PathBuf], opts: &ProbeOptions) -> Result<Vec<ProbedDisk>> {
    let (input_paths, auto_scanned) = collect_input_paths(devices, opts)?;
    let mut disks = Vec::with_capacity(input_paths.len());
    for path in &input_paths {
        if let Some(disk) = probe_one_path(path, opts.skip_unreadable, auto_scanned)? {
            disks.push(disk);
        }
    }
    Ok(disks)
}

/// Group decoded on-disk `ConfigPage` replicas by `array_guid`, keeping each
/// pool's highest `(seqno, epoch)` [`ArrayMeta`].
pub(crate) fn group_probed_pools(disks: &[ProbedDisk]) -> BTreeMap<Guid, ProbedPool> {
    let mut pools: BTreeMap<Guid, ProbedPool> = BTreeMap::new();
    for disk in disks {
        for cfg in &disk.config_slices {
            let Some(ref decoded) = cfg.decoded else {
                continue;
            };
            let guid = decoded.meta.array_guid.as_guid();
            let entry = pools.entry(guid).or_insert_with(|| ProbedPool {
                array_guid: guid,
                meta: decoded.meta.clone(),
                seqno: decoded.seqno,
                epoch: decoded.epoch,
                member_paths: Vec::new(),
            });
            if crate::disk::select::is_newer_config_version(
                entry.seqno,
                entry.epoch,
                decoded.seqno,
                decoded.epoch,
            ) {
                entry.meta = decoded.meta.clone();
                entry.seqno = decoded.seqno;
                entry.epoch = decoded.epoch;
            }
            entry
                .member_paths
                .push((cfg.path.clone(), cfg.part_uuid.map(MetaPartUuid::as_guid)));
        }
    }
    pools
}

/// Probe `devices` read-only and group discovered `ConfigPage` replicas by pool GUID.
pub(crate) fn probe_pools(
    devices: &[PathBuf],
    opts: &ProbeOptions,
) -> Result<BTreeMap<Guid, ProbedPool>> {
    let disks = probe_disks(devices, opts)?;
    Ok(group_probed_pools(&disks))
}

/// Scan `scan_dir` (or `/sys/block` when `None`) and group all discovered
/// on-disk `ConfigPage` replicas by pool GUID in a single read-only pass.
pub fn probe_pools_in(scan_dir: Option<&Path>) -> Result<BTreeMap<Guid, ProbedPool>> {
    let input_paths = if let Some(dir) = scan_dir {
        dedup_input_paths(read_scan_dir_entries(dir)?)
    } else {
        dedup_input_paths(scan_whole_block_devices())
    };
    let mut disks = Vec::with_capacity(input_paths.len());
    for path in &input_paths {
        if let Some(disk) = probe_one_path(path, true, true)? {
            disks.push(disk);
        }
    }
    Ok(group_probed_pools(&disks))
}

/// Best-effort read-only config probe over explicit `devices`: returns the
/// `(array_guid, ArrayMeta)` of the highest `(seqno, epoch)` `ConfigPage` found.
pub fn probe_device_configs(devices: &[PathBuf]) -> Option<(Guid, ArrayMeta)> {
    let opts = ProbeOptions {
        skip_unreadable: true,
        ..ProbeOptions::default()
    };
    let pools = probe_pools(devices, &opts).ok()?;
    pools
        .into_iter()
        .max_by_key(|(_, p)| (p.seqno, p.epoch))
        .map(|(guid, p)| (guid, p.meta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::gpt::{generate_gpt_uuid, plan_member_gpt, write_gpt_layout};
    use crate::test_support::{make_sparse, tempdir};
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberRole,
        MemberState, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use std::fs::OpenOptions;

    fn guid(seed: u8) -> Guid {
        let mut b = [0u8; 16];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = seed.wrapping_mul(29).wrapping_add(i as u8);
        }
        Guid(b)
    }

    fn write_gpt_member_with_config(
        path: &Path,
        role: MemberRole,
        part_uuid: Guid,
        meta_uuid: Guid,
        meta: &ArrayMeta,
    ) {
        let disk_len: u64 = 20 << 20;
        let lbs: u64 = 512;
        make_sparse(path, disk_len);
        let mut planned =
            plan_member_gpt(disk_len, lbs, role, "ferraid-member", "tank", true, 0).unwrap();
        planned.payload.part_uuid = part_uuid.0;
        let meta_part = planned.meta.as_mut().unwrap();
        meta_part.part_uuid = meta_uuid.0;
        let p2_off = meta_part.start_bytes(lbs);
        let p2_len = meta_part.len_bytes(lbs);
        let parts = planned.partitions();
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        write_gpt_layout(&f, disk_len, lbs, generate_gpt_uuid().unwrap(), &parts).unwrap();
        let p2_dev = FileDev::from_file(f)
            .unwrap()
            .slice(p2_off, p2_len)
            .unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(
                p2_dev,
                ReplicaId::Disk(MetaPartUuid::try_from(meta_uuid).unwrap()),
            )],
            meta.clone(),
        ))
        .unwrap();
    }

    #[test]
    fn probe_disk_preserves_real_dev_num_and_groups_pools() {
        let tmp = tempdir();
        let d0_path = tmp.path().join("d0.img");
        let p0_path = tmp.path().join("p0.img");
        let d0_pu = guid(1);
        let d0_mu = guid(2);
        let p0_pu = guid(3);
        let p0_mu = guid(4);
        let pool_guid = guid(9);

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid: PoolGuid::try_from(pool_guid).unwrap(),
            array_name: PoolName::new("tank").unwrap(),
            granule_size: 4096,
            region_size: 1 << 20,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    ferraid_core::meta::PayloadPartUuid::try_from(d0_pu).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    16 << 20,
                    Some(MetaPartUuid::try_from(d0_mu).unwrap()),
                ),
                MemberMeta::new_parity(
                    ferraid_core::meta::PayloadPartUuid::try_from(p0_pu).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    16 << 20,
                    0,
                    Some(MetaPartUuid::try_from(p0_mu).unwrap()),
                    None,
                ),
            ],
            lineage: Vec::new(),
        };

        write_gpt_member_with_config(&d0_path, MemberRole::Data, d0_pu, d0_mu, &meta);
        write_gpt_member_with_config(&p0_path, MemberRole::Parity, p0_pu, p0_mu, &meta);

        let disks = probe_disks(
            &[d0_path.clone(), p0_path.clone()],
            &ProbeOptions::default(),
        )
        .unwrap();
        assert_eq!(disks.len(), 2);

        for disk in &disks {
            assert_eq!(disk.config_slices.len(), 1);
            assert!(!disk.config_slices[0].is_whole_container());
            assert_eq!(disk.slices.len(), 1);
            assert_eq!(disk.slices[0].origin, SliceOrigin::GptVirtual);

            // Every CandidateDevice keeps the REAL disk dev_num (no wrapping_add(part_num)).
            let cands = disk.to_bind_candidates();
            assert_eq!(cands.len(), 1);
            assert_eq!(cands[0].dev_num, disk.dev_num);
            assert_eq!(cands[0].parent_dev_num, Some(disk.dev_num));
        }

        let pools = group_probed_pools(&disks);
        assert_eq!(pools.len(), 1);
        let pool = pools.get(&pool_guid).unwrap();
        assert_eq!(pool.meta.array_name, "tank");
        assert_eq!(pool.member_paths.len(), 2);

        // Symlink deduplication keeps only one ProbedDisk per backing file.
        let link = tmp.path().join("d0_link.img");
        std::os::unix::fs::symlink(&d0_path, &link).unwrap();
        let deduped = probe_disks(&[d0_path, link], &ProbeOptions::default()).unwrap();
        assert_eq!(deduped.len(), 1);

        // probe_pools_in validates scan_dir and discovers both images.
        let scanned = probe_pools_in(Some(tmp.path())).unwrap();
        assert_eq!(scanned.len(), 1);
        let missing_err = probe_pools_in(Some(&tmp.path().join("missing"))).unwrap_err();
        let io_err = missing_err
            .chain()
            .find_map(|c| c.downcast_ref::<std::io::Error>())
            .expect("expected io::Error for missing scan_dir");
        assert_eq!(io_err.kind(), std::io::ErrorKind::NotFound);
    }

    #[test]
    fn probe_one_path_preserves_absolute_symlink_and_resolves_relative_paths() {
        let tmp = tempdir();
        let real_gpt = tmp.path().join("real.img");
        let alias_gpt = tmp.path().join("alias.img");
        let real_cfg = tmp.path().join("real_config.img");
        let alias_cfg = tmp.path().join("alias_config.img");
        let d0_pu = guid(11);
        let d0_mu = guid(12);
        let p0_pu = guid(13);
        let pool_guid = guid(19);

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid: PoolGuid::try_from(pool_guid).unwrap(),
            array_name: PoolName::new("symlinkpool").unwrap(),
            granule_size: 4096,
            region_size: 1 << 20,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    ferraid_core::meta::PayloadPartUuid::try_from(d0_pu).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    16 << 20,
                    Some(MetaPartUuid::try_from(d0_mu).unwrap()),
                ),
                MemberMeta::new_parity(
                    ferraid_core::meta::PayloadPartUuid::try_from(p0_pu).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    16 << 20,
                    0,
                    None,
                    None,
                ),
            ],
            lineage: Vec::new(),
        };

        write_gpt_member_with_config(&real_gpt, MemberRole::Data, d0_pu, d0_mu, &meta);
        std::os::unix::fs::symlink(&real_gpt, &alias_gpt).unwrap();

        // Raw config.img (Branch 3) via absolute symlink.
        make_sparse(&real_cfg, CONFIG_MIN_BYTES);
        let cfg_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&real_cfg)
            .unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::from_file(cfg_file).unwrap(), ReplicaId::Host(0))],
            meta,
        ))
        .unwrap();
        std::os::unix::fs::symlink(&real_cfg, &alias_cfg).unwrap();

        // 1. Absolute symlink to GPT disk preserves symlink path in ProbedDisk, ProbedSlice, and ProbedConfigSlice.
        let probed_gpt = probe_one_path(&alias_gpt, false, false).unwrap().unwrap();
        assert_eq!(probed_gpt.path, alias_gpt);
        assert_eq!(probed_gpt.slices.len(), 1);
        assert_eq!(probed_gpt.slices[0].path, alias_gpt);
        assert_eq!(probed_gpt.config_slices.len(), 1);
        assert_eq!(probed_gpt.config_slices[0].path, alias_gpt);

        // 2. Absolute symlink to raw config.img preserves symlink path in ProbedDisk and ProbedConfigSlice.
        let probed_cfg = probe_one_path(&alias_cfg, false, false).unwrap().unwrap();
        assert_eq!(probed_cfg.path, alias_cfg);
        assert_eq!(probed_cfg.config_slices.len(), 1);
        assert_eq!(probed_cfg.config_slices[0].path, alias_cfg);

        // 3. Relative path resolves to canonical absolute path without mutating process CWD.
        let canon_cwd = std::fs::canonicalize(".").unwrap();
        let canon_gpt = std::fs::canonicalize(&real_gpt).unwrap();
        let mut rel_gpt = PathBuf::new();
        for comp in canon_cwd.components() {
            if matches!(comp, std::path::Component::Normal(_)) {
                rel_gpt.push("..");
            }
        }
        for comp in alias_gpt.components() {
            if matches!(comp, std::path::Component::Normal(_)) {
                rel_gpt.push(comp);
            }
        }
        assert!(!rel_gpt.is_absolute());
        let probed_rel = probe_one_path(&rel_gpt, false, false).unwrap().unwrap();
        assert_eq!(probed_rel.path, canon_gpt);
        assert_eq!(probed_rel.slices[0].path, canon_gpt);
        assert_eq!(probed_rel.config_slices[0].path, canon_gpt);

        // 4. dedup_input_paths still deduplicates symlink + target by DeviceKey, keeping the first entry.
        assert_eq!(
            dedup_input_paths(vec![alias_gpt.clone(), real_gpt.clone()]),
            vec![alias_gpt.clone()]
        );
        assert_eq!(
            dedup_input_paths(vec![real_gpt.clone(), alias_gpt]),
            vec![real_gpt]
        );
    }
}
