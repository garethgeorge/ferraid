//! OFFLINE pool administration across [`MetadataMode::Gpt`] and
//! [`MetadataMode::External`]:
//!
//! - `open_pool` / `open_pool_in` — open a stopped pool in `Gpt` (symmetric
//!   Partition 2 across every member disk + `PosixHostConfigStore`) or
//!   `External` (`PosixHostConfigStore` with `disks = []`).
//! - `add_data_disks` / `add_data_disks_with_options` — grow a stopped pool
//!   with new data disks (symmetric GPT Partition 1 + Partition 2 or
//!   `--keep-existing-data` Partition 2 append in `Gpt`, joining Partition 2
//!   into `ConfigMirror`; zero-touch read-only binding in `External`).
//! - `remove_disk` / `remove_disk_with_options` / `remove_disk_with_wipe` —
//!   drop a parity member or a failed member, optionally wiping Partition 2
//!   metadata on `Gpt` disks and cleaning up trailing external `intent_p{j}.img`
//!   files when external intent logs are active.
//! - `import_pool` — foreign pool import: materializes local
//!   `PosixHostConfigStore` + `mirrors.conf` from surviving Partition 2
//!   replicas (even if all parity disks and `/var/lib/ferraid` were lost!) and
//!   bumps all parity epochs by default unless `--trust-existing-parity` is given.
//! - `rebind_disks` / `refresh_identity` — rebind or refresh changed
//!   `DataDiskIdentity` fields for stopped `External` pools.
//!
//! All offline verbs run only while no daemon serves the pool (synchronous
//! [`FileDev`] IO driven with `smol::block_on`) and strictly preserve the
//! crash-safety ordering invariant: every parity intent log is marked
//! ALL-DIRTY, durably, **before** any config commit that invalidates parity.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::{BLOCK_ALIGN, BlockDev};
use ferraid_core::config_store::{ConfigMirror, read_best};
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::file_dev::FileDev;
use ferraid_core::layout::{ArrayLayout, align_down};
use ferraid_core::meta::{
    ArrayMeta, DataDiskIdentity, Guid, MemberMeta, MemberRole, MemberState, MetadataMode,
};
use ferraid_core::meta_region::{
    FERRAID_META_TYPE_GUID, FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID,
    MEMBER_META_TAIL_BYTES, MetaGeometry, probe_anchor,
};

use crate::datapath::ublk::passthrough::backing_geometry;
use crate::storage::discovery::identity_bind::{
    BindPolicy, BindTier, CandidateDevice, bind_array_members, pair_member_meta_partition,
};
use crate::storage::discovery::{
    DEFAULT_PARTTYPEUUID_DIR, PoolLocality, ScanDirs, classify_pool_locality, scan_candidates_in,
    scan_gpt_meta_fast_path,
};
use crate::storage::gpt::{
    GptPartitionSpec, generate_gpt_uuid, plan_append_meta_partition, plan_member_gpt, read_gpt,
    reread_partition_table, write_gpt_layout,
};
use crate::storage::host_config::{
    CLEAN_STATE_FILENAME, PosixHostConfigStore, host_pools_dir, resolve_intent_log_dir,
    scan_host_configs, store_for_pool, write_mirrors_conf,
};
use crate::storage::member_format::{
    data_meta_geometry, ensure_external_intent_file, external_intent_path, format_parity_intent,
    generate_guid, geometry_from_anchor, intent_params_with_epoch, write_member_anchor_v2,
};
use crate::storage::pool_create::{
    DataInitMode, best_effort_udevadm_settle, collect_hw_ids, is_block_partition,
    lookup_kernel_partition_guids, open_locked_ro, open_locked_rw, probe_fs_signature_at_offset,
    probe_zero_touch_disk, try_read_gpt_any_lbs,
};
use crate::storage::preflight::{
    PreflightOpts, TargetRole, check_mounts_and_holders, dedup_canonical_devices,
    preflight_check_target,
};

/// A pool opened OFFLINE: the agreed config, its unified monomorphized
/// [`ConfigMirror`], located member handles, and held exclusive locks.
pub struct LocatedPool {
    /// The adopted (highest-seqno) config document.
    pub meta: ArrayMeta,
    /// Its committed seqno.
    pub seqno: u64,
    /// Unified monomorphized config mirror (`Gpt` uses Partition 2 windows on
    /// ALL active members — data and parity alike — plus `PosixHostConfigStore`;
    /// `External` uses `disks = []` + `PosixHostConfigStore`).
    pub mirror: ConfigMirror<WindowedDev<FileDev>, PosixHostConfigStore>,
    /// Located member disks by member GUID.
    pub disks: BTreeMap<Guid, LocatedDisk>,
    /// Whether this pool has a local `config.json` in `host_config_dir`.
    pub locality: PoolLocality,
    /// Host config base directory used when opening this pool.
    pub host_config_dir: Option<PathBuf>,
    /// Resolved external intent-log directory (`intent_p*.img`), if active
    /// (always `Some` for `External`, and `Some` for `Gpt` when `meta_dir.link`
    /// is configured; `None` for on-disk Parity Partition 2 intent logs).
    pub intent_log_dir: Option<PathBuf>,
    /// Exclusive `flock` handles kept alive for the lifetime of `LocatedPool`.
    _locks: Vec<File>,
}

/// One located member disk.
pub struct LocatedDisk {
    pub path: PathBuf,
    pub dev: FileDev,
    /// Partition 2 metadata container geometry (`Some` for every `Gpt` member
    /// — data and parity alike; `None` for `External`).
    pub geom: Option<MetaGeometry>,
    /// Metadata container `(dev, base_offset, len)` for on-disk config/intent IO.
    pub meta_dev: Option<(FileDev, u64, u64)>,
    /// Separate Partition 2 path when distinct from `path` (kernel partition nodes).
    pub meta_path: Option<PathBuf>,
    /// Payload byte offset inside `dev`.
    pub payload_offset: u64,
    /// Logical payload length in bytes.
    pub payload_len: u64,
}

impl LocatedDisk {
    /// Build a [`WindowedDev<FileDev>`] over this member's metadata container.
    fn meta_window(&self) -> Result<Option<(WindowedDev<FileDev>, MetaGeometry)>> {
        let (Some((mdev, base, len)), Some(geom)) = (&self.meta_dev, self.geom) else {
            return Ok(None);
        };
        let win = WindowedDev::new(mdev.clone(), *base, *len)
            .map_err(|e| anyhow::anyhow!("metadata window on {}: {e}", self.path.display()))?;
        Ok(Some((win, geom)))
    }

    /// Build a [`WindowedDev<FileDev>`] over this parity member's intent window.
    fn intent_window(&self) -> Result<WindowedDev<FileDev>> {
        let (Some((mdev, base, _len)), Some(geom)) = (&self.meta_dev, self.geom) else {
            bail!(
                "parity disk {} has no on-disk metadata geometry for intent log",
                self.path.display()
            );
        };
        let intent_off = base
            .checked_add(geom.usable())
            .ok_or_else(|| anyhow::anyhow!("intent window offset overflow"))?;
        let intent_len = geom.intent_window_len();
        WindowedDev::new(mdev.clone(), intent_off, intent_len)
            .map_err(|e| anyhow::anyhow!("intent window on {}: {e}", self.path.display()))
    }
}

/// Canonical deduplication key for offline inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum DevKey {
    Block(u32, u32),
    File(u64, u64),
}

fn dev_key_for(md: &std::fs::Metadata) -> Option<(DevKey, (u32, u32), bool)> {
    let ft = md.file_type();
    if ft.is_block_device() {
        let rdev = md.rdev();
        let maj = libc::major(rdev);
        let min = libc::minor(rdev);
        Some((DevKey::Block(maj, min), (maj, min), true))
    } else if ft.is_file() {
        let dev = md.dev();
        let ino = md.ino();
        let dev_num = (
            (dev as u32) ^ ((dev >> 32) as u32),
            (ino as u32) ^ ((ino >> 32) as u32),
        );
        Some((DevKey::File(dev, ino), dev_num, false))
    } else {
        None
    }
}

fn resolve_parent_dev_num(maj: u32, min: u32) -> Option<(u32, u32)> {
    let sys_node = PathBuf::from(format!("/sys/dev/block/{maj}:{min}"));
    if !sys_node.join("partition").exists() {
        return None;
    }
    let real_sys = std::fs::canonicalize(&sys_node).unwrap_or(sys_node);
    let raw = std::fs::read_to_string(real_sys.parent()?.join("dev")).ok()?;
    let (pmaj, pmin) = raw.trim().split_once(':')?;
    Some((pmaj.parse().ok()?, pmin.parse().ok()?))
}

fn lookup_kernel_part_type_and_guids(
    maj: u32,
    min: u32,
    parent: (u32, u32),
) -> Option<(String, String, String)> {
    let part_num: u32 = std::fs::read_to_string(format!("/sys/dev/block/{maj}:{min}/partition"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let uevent =
        std::fs::read_to_string(format!("/sys/dev/block/{}:{}/uevent", parent.0, parent.1)).ok()?;
    let devname = uevent
        .lines()
        .find_map(|l| l.strip_prefix("DEVNAME="))?
        .trim();
    let parent_file = File::open(PathBuf::from("/dev").join(devname)).ok()?;
    let pgeo = backing_geometry(&parent_file).ok()?;
    let plbs = 1u64 << pgeo.logical_bs_shift;
    let gpt = read_gpt(&parent_file, pgeo.size_bytes, plbs).ok()??;
    let part = gpt.partition(part_num)?;
    Some((
        part.part_uuid_str(),
        part.type_guid_str(),
        gpt.disk_guid_str(),
    ))
}

struct OfflineCandidateSource {
    key: DevKey,
    cand: CandidateDevice,
    slice_offset: u64,
    gpt_p1: Option<(u64, u64)>,
}

#[derive(Debug, Clone)]
struct OfflineGptSlice {
    part_num: u32,
    start: u64,
    len: u64,
    part_uuid: String,
    type_guid: String,
}

struct OfflineAnchorReplica {
    key: DevKey,
    path: PathBuf,
    anchor: ferraid_core::meta_region::Anchor,
    geom: MetaGeometry,
    meta_slice_off: u64,
    meta_slice_len: u64,
    meta_cand: CandidateDevice,
    /// All non-meta sibling partitions when the anchor came from a GPT
    /// Partition 2 inside a whole-disk / `.img` file (empty for kernel
    /// Partition 2 nodes).
    paired_gpt_parts: Vec<OfflineGptSlice>,
}

/// Strictly read-only inspection of `devices` (zero writes), handling symmetric
/// `Gpt` Partition 2 anchors (both kernel Partition 2 nodes and whole-disk /
/// `.img` GPT disks for data and parity alike) as well as zero-touch `External`
/// candidates.
fn inspect_offline_devices(
    devices: &[PathBuf],
    ignore_unreadable: bool,
) -> Result<(Vec<OfflineCandidateSource>, Vec<OfflineAnchorReplica>)> {
    let mut seen_keys: BTreeSet<DevKey> = BTreeSet::new();
    let mut seen_canon: BTreeSet<PathBuf> = BTreeSet::new();
    let mut unique_paths: Vec<PathBuf> = Vec::with_capacity(devices.len());
    for path in devices {
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
        let is_new = match std::fs::metadata(&canon)
            .ok()
            .and_then(|md| dev_key_for(&md))
        {
            Some((k, _, _)) => seen_keys.insert(k),
            None => seen_canon.insert(canon),
        };
        if is_new {
            unique_paths.push(path.clone());
        }
    }

    let mut parents_with_kernel_parts: BTreeSet<(u32, u32)> = BTreeSet::new();
    for path in &unique_paths {
        if let Ok(canon) = std::fs::canonicalize(path)
            && let Ok(md) = std::fs::metadata(&canon)
            && let Some((_, dev_num, true)) = dev_key_for(&md)
            && let Some(parent) = resolve_parent_dev_num(dev_num.0, dev_num.1)
        {
            parents_with_kernel_parts.insert(parent);
        }
    }

    let mut sources = Vec::new();
    let mut anchored = Vec::new();

    for path in &unique_paths {
        let canon = match std::fs::canonicalize(path) {
            Ok(c) => c,
            Err(_) if ignore_unreadable => continue,
            Err(e) => return Err(e).with_context(|| format!("resolve {}", path.display())),
        };
        let file = match File::open(&canon) {
            Ok(f) => f,
            Err(_) if ignore_unreadable => continue,
            Err(e) => return Err(e).with_context(|| format!("open {}", canon.display())),
        };
        let md = match file.metadata() {
            Ok(m) => m,
            Err(_) if ignore_unreadable => continue,
            Err(e) => return Err(e).with_context(|| format!("stat {}", canon.display())),
        };
        let Some((key, dev_num, is_block)) = dev_key_for(&md) else {
            if ignore_unreadable {
                continue;
            }
            bail!(
                "unsupported device type {} (expected block device or regular file)",
                canon.display()
            );
        };
        let geo = match backing_geometry(&file) {
            Ok(g) => g,
            Err(_) if ignore_unreadable => continue,
            Err(e) => return Err(e).with_context(|| format!("geometry {}", canon.display())),
        };
        let dev_len = geo.size_bytes;
        let logical_bs = 1u64 << geo.logical_bs_shift;
        let parent_dev_num = if is_block {
            resolve_parent_dev_num(dev_num.0, dev_num.1)
        } else {
            None
        };
        let hw_ids = if is_block {
            collect_hw_ids(&canon)
        } else {
            Vec::new()
        };
        let (part_uuid, gpt_type_guid, gpt_disk_guid) = if is_block
            && let Some(parent) = parent_dev_num
            && let Some((pu, tg, dg)) =
                lookup_kernel_part_type_and_guids(dev_num.0, dev_num.1, parent)
        {
            (Some(pu), Some(tg), Some(dg))
        } else {
            (None, None, None)
        };

        let fdev = match FileDev::open(&canon, false) {
            Ok(d) => d,
            Err(_) if ignore_unreadable => continue,
            Err(e) => return Err(e).with_context(|| format!("open {}", canon.display())),
        };
        let direct_anchor = match smol::block_on(probe_anchor(&fdev)) {
            Ok(a) => a,
            Err(_) if ignore_unreadable => continue,
            Err(e) => bail!("probe {}: {e}", canon.display()),
        };
        let fs_sig = probe_fs_signature_at_offset(&file, 0, dev_len, logical_bs)
            .ok()
            .flatten();

        if let Some(anchor) = direct_anchor
            && anchor.is_dedicated_partition()
        {
            let geom = match geometry_from_anchor(fdev.len_bytes(), &anchor) {
                Ok(g) => g,
                Err(_) if ignore_unreadable => continue,
                Err(e) => {
                    bail!(
                        "{}: anchor meta_len {} invalid: {e}",
                        canon.display(),
                        anchor.meta_len
                    );
                }
            };
            let cand = CandidateDevice {
                path: canon.clone(),
                dev_len_bytes: dev_len,
                dev_num,
                parent_dev_num,
                part_uuid,
                gpt_disk_guid,
                gpt_type_guid,
                hw_ids,
                fs_sig,
                anchor: Some(anchor),
            };
            anchored.push(OfflineAnchorReplica {
                key,
                path: canon.clone(),
                anchor,
                geom,
                meta_slice_off: 0,
                meta_slice_len: fdev.len_bytes(),
                meta_cand: cand.clone(),
                paired_gpt_parts: Vec::new(),
            });
            sources.push(OfflineCandidateSource {
                key,
                cand,
                slice_offset: 0,
                gpt_p1: None,
            });
            continue;
        }

        // Check for UEFI GPT on whole disk / regular `.img` file.
        let gpt_opt = if parent_dev_num.is_none() {
            try_read_gpt_any_lbs(&file, dev_len, logical_bs, is_block)
        } else {
            None
        };
        if let Some(gpt) = gpt_opt {
            let disk_guid_str = gpt.disk_guid_str();
            let lbs = gpt.logical_bs;
            let has_kernel_children = is_block && parents_with_kernel_parts.contains(&dev_num);

            // Check for symmetric GPT Partition 2 (data OR parity member).
            let mut found_gpt_meta = false;
            if !has_kernel_children {
                for p2 in gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES) {
                    let p2_start = p2.start_bytes(lbs);
                    let p2_len = p2.len_bytes(lbs);
                    let Some(p2_end) = p2_start.checked_add(p2_len) else {
                        continue;
                    };
                    if p2_end > fdev.len_bytes() {
                        continue;
                    }
                    let Ok(p2_win) = WindowedDev::new(&fdev, p2_start, p2_len) else {
                        continue;
                    };
                    if let Ok(Some(anchor)) = smol::block_on(probe_anchor(&p2_win))
                        && anchor.is_dedicated_partition()
                        && let Ok(geom) = geometry_from_anchor(p2_len, &anchor)
                    {
                        let mut paired_gpt_parts = Vec::new();
                        for part in &gpt.partitions {
                            if part.type_guid == FERRAID_META_TYPE_GUID_BYTES {
                                continue;
                            }
                            let p_start = part.start_bytes(lbs);
                            let p_len = part.len_bytes(lbs);
                            if p_start.checked_add(p_len).is_none_or(|e| e > dev_len) {
                                continue;
                            }
                            paired_gpt_parts.push(OfflineGptSlice {
                                part_num: part.part_num,
                                start: p_start,
                                len: p_len,
                                part_uuid: part.part_uuid_str(),
                                type_guid: part.type_guid_str(),
                            });
                        }
                        let meta_cand = CandidateDevice {
                            path: canon.clone(),
                            dev_len_bytes: p2_len,
                            dev_num: (dev_num.0, dev_num.1.wrapping_add(p2.part_num)),
                            parent_dev_num: Some(dev_num),
                            part_uuid: Some(p2.part_uuid_str()),
                            gpt_disk_guid: Some(disk_guid_str.clone()),
                            gpt_type_guid: Some(FERRAID_META_TYPE_GUID.to_ascii_lowercase()),
                            hw_ids: Vec::new(),
                            fs_sig: None,
                            anchor: Some(anchor),
                        };
                        anchored.push(OfflineAnchorReplica {
                            key,
                            path: canon.clone(),
                            anchor,
                            geom,
                            meta_slice_off: p2_start,
                            meta_slice_len: p2_len,
                            meta_cand,
                            paired_gpt_parts,
                        });
                        found_gpt_meta = true;
                    }
                }
            }
            if found_gpt_meta {
                continue;
            }

            // Non-anchored GPT disk/image (`External` mode or parent of kernel partitions).
            let gpt_p1 = gpt
                .partition(1)
                .map(|p1| (p1.start_bytes(lbs), p1.len_bytes(lbs)));
            sources.push(OfflineCandidateSource {
                key,
                cand: CandidateDevice {
                    path: canon.clone(),
                    dev_len_bytes: dev_len,
                    dev_num,
                    parent_dev_num: None,
                    part_uuid: None,
                    gpt_disk_guid: Some(disk_guid_str.clone()),
                    gpt_type_guid: None,
                    hw_ids,
                    fs_sig,
                    anchor: None,
                },
                slice_offset: 0,
                gpt_p1,
            });
            if !has_kernel_children {
                for part in &gpt.partitions {
                    let p_start = part.start_bytes(lbs);
                    let p_len = part.len_bytes(lbs);
                    let Some(p_end) = p_start.checked_add(p_len) else {
                        continue;
                    };
                    if p_end > dev_len {
                        continue;
                    }
                    let p_fs = probe_fs_signature_at_offset(&file, p_start, p_len, lbs)
                        .ok()
                        .flatten();
                    sources.push(OfflineCandidateSource {
                        key,
                        cand: CandidateDevice {
                            path: canon.clone(),
                            dev_len_bytes: p_len,
                            dev_num: (dev_num.0, dev_num.1.wrapping_add(part.part_num)),
                            parent_dev_num: Some(dev_num),
                            part_uuid: Some(part.part_uuid_str()),
                            gpt_disk_guid: Some(disk_guid_str.clone()),
                            gpt_type_guid: Some(part.type_guid_str()),
                            hw_ids: Vec::new(),
                            fs_sig: p_fs,
                            anchor: None,
                        },
                        slice_offset: p_start,
                        gpt_p1: Some((p_start, p_len)),
                    });
                }
            }
            continue;
        }

        // Plain unpartitioned device or kernel partition.
        sources.push(OfflineCandidateSource {
            key,
            cand: CandidateDevice {
                path: canon,
                dev_len_bytes: dev_len,
                dev_num,
                parent_dev_num,
                part_uuid,
                gpt_disk_guid,
                gpt_type_guid,
                hw_ids,
                fs_sig,
                anchor: None,
            },
            slice_offset: 0,
            gpt_p1: None,
        });
    }

    // Deduplicate anchored replicas by `disk_guid`, preferring direct kernel
    // Partition 2 nodes over whole-disk virtual slices if both appeared.
    let mut deduped: Vec<OfflineAnchorReplica> = Vec::with_capacity(anchored.len());
    let mut seen_guids: BTreeMap<Guid, usize> = BTreeMap::new();
    for rep in anchored {
        if let Some(&idx) = seen_guids.get(&rep.anchor.disk_guid) {
            if !deduped[idx].paired_gpt_parts.is_empty() && rep.paired_gpt_parts.is_empty() {
                deduped[idx] = rep;
            }
        } else {
            seen_guids.insert(rep.anchor.disk_guid, deduped.len());
            deduped.push(rep);
        }
    }

    Ok((sources, deduped))
}

fn select_offline_gpt_payload<'a>(
    parts: &'a [OfflineGptSlice],
    member: &MemberMeta,
) -> Option<&'a OfflineGptSlice> {
    if let Some(expected_pu) = member
        .identity
        .as_ref()
        .and_then(|id| id.part_uuid.as_deref())
        && let Some(p) = parts
            .iter()
            .find(|p| p.part_uuid.eq_ignore_ascii_case(expected_pu))
    {
        return Some(p);
    }
    if member.role == MemberRole::Parity {
        let parity_parts: Vec<&OfflineGptSlice> = parts
            .iter()
            .filter(|p| p.type_guid.eq_ignore_ascii_case(FERRAID_PARITY_TYPE_GUID))
            .collect();
        if parity_parts.len() == 1 {
            return Some(parity_parts[0]);
        }
    }
    parts
        .iter()
        .find(|p| p.part_num == 1)
        .or_else(|| (parts.len() == 1).then(|| &parts[0]))
}

fn matches_pool_spec(meta: &ArrayMeta, spec: &str) -> bool {
    if meta.array_name == spec || meta.array_guid.to_hex().eq_ignore_ascii_case(spec) {
        return true;
    }
    let lower = spec.to_ascii_lowercase();
    lower.len() >= 8
        && lower.len() <= 64
        && lower.bytes().all(|b| b.is_ascii_hexdigit())
        && meta.array_guid.to_hex().starts_with(&lower)
}

fn scan_default_system_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let dirs = ScanDirs::default();
    if let Some(ref d) = dirs.by_parttypeuuid
        && d.is_dir()
        && let Ok(cands) = scan_gpt_meta_fast_path(d)
    {
        for c in cands {
            paths.push(c.path);
        }
    }
    if let Some(ref d) = dirs.by_id
        && d.is_dir()
        && let Ok(cands) = scan_candidates_in(&ScanDirs {
            by_id: Some(d.clone()),
            by_partuuid: dirs.by_partuuid.filter(|p| p.is_dir()),
            by_parttypeuuid: dirs.by_parttypeuuid.filter(|p| p.is_dir()),
        })
    {
        for c in cands {
            paths.push(c.path);
        }
    }
    paths
}

fn open_pool_internal(
    pool: &str,
    devices: &[PathBuf],
    host_config_dir: Option<&Path>,
    bind_policy: BindPolicy,
    allow_bind_errors: bool,
) -> Result<LocatedPool> {
    let (sources, mut anchored) = if devices.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        inspect_offline_devices(devices, false)?
    };

    let host_base = host_pools_dir(host_config_dir);

    // If zero devices were passed, check if a local host config identifies a
    // Gpt pool and try fast-path scanning for its Partition 2 replicas.
    if devices.is_empty() {
        let host_configs = scan_host_configs(&host_base);
        let matching: Vec<_> = host_configs
            .iter()
            .filter(|(_, env)| matches_pool_spec(&env.meta, pool))
            .collect();
        if matching.len() == 1 && matching[0].1.meta.metadata_mode == MetadataMode::Gpt {
            let target_guid = matching[0].1.meta.array_guid;
            let ptype_dir = Path::new(DEFAULT_PARTTYPEUUID_DIR);
            if ptype_dir.is_dir()
                && let Ok(cands) = scan_gpt_meta_fast_path(ptype_dir)
            {
                let p2_paths: Vec<PathBuf> = cands
                    .into_iter()
                    .filter(|c| c.anchor.is_some_and(|a| a.array_guid == target_guid))
                    .map(|c| c.path)
                    .collect();
                if !p2_paths.is_empty()
                    && let Ok((_, found_anc)) = inspect_offline_devices(&p2_paths, true)
                {
                    anchored = found_anc;
                }
            }
        }
    }

    if !anchored.is_empty() {
        let array_guid = anchored[0].anchor.array_guid;
        if let Some(other) = anchored.iter().find(|a| a.anchor.array_guid != array_guid) {
            bail!(
                "the given devices belong to different arrays ({} carries {})",
                other.path.display(),
                other.anchor.array_guid
            );
        }
        return open_gpt_pool(pool, array_guid, sources, anchored, host_config_dir);
    }

    // Zero on-disk anchors: resolve from PosixHostConfigStore (`External` mode).
    let host_configs = scan_host_configs(&host_base);
    if host_configs.is_empty() {
        if devices.is_empty() {
            bail!(
                "no member devices given and no local host pool configs found under {}",
                host_base.display()
            );
        }
        bail!(
            "no ferraid member anchors found on given devices and no local host pool configs \
             under {}",
            host_base.display()
        );
    }

    let matches: Vec<_> = host_configs
        .iter()
        .filter(|(_, env)| matches_pool_spec(&env.meta, pool))
        .collect();
    let chosen = match matches.len() {
        1 => &matches[0].1,
        0 => {
            let avail: Vec<String> = host_configs
                .iter()
                .map(|(_, e)| {
                    format!(
                        "{} ({}…)",
                        e.meta.array_name,
                        &e.meta.array_guid.to_hex()[..12]
                    )
                })
                .collect();
            bail!(
                "no local host pool named '{pool}' under {}; available: {}",
                host_base.display(),
                avail.join(", ")
            );
        }
        n => bail!(
            "pool spec '{pool}' is ambiguous ({n} local host configs match); \
             pass the full 64-hex pool GUID"
        ),
    };

    let array_guid = chosen.meta.array_guid;
    ensure!(
        chosen.meta.metadata_mode == MetadataMode::External,
        "pool '{}' ({}) uses GPT metadata mode and requires member devices carrying Partition 2 \
         metadata; pass member devices with --device",
        chosen.meta.array_name,
        array_guid
    );

    let host_store = store_for_pool(host_config_dir, array_guid, &[])?;
    let intent_log_dir =
        resolve_intent_log_dir(MetadataMode::External, host_store.pool_dir(), None)?;

    let mirror = smol::block_on(
        ConfigMirror::<WindowedDev<FileDev>, PosixHostConfigStore>::read_agree_with_host(
            Vec::new(),
            host_store,
            Some(&array_guid),
            false,
        ),
    )
    .map_err(|e| anyhow::anyhow!("assemble host config for '{pool}': {e}"))?;
    smol::block_on(mirror.roll_forward())
        .map_err(|e| anyhow::anyhow!("roll forward host config: {e}"))?;

    let meta = mirror.current();
    let seqno = mirror.seqno();

    let mut disks = BTreeMap::new();
    let mut locks = Vec::new();
    if !sources.is_empty() {
        bind_offline_zero_touch_disks(
            &meta,
            &sources,
            bind_policy,
            allow_bind_errors,
            &mut disks,
            &mut locks,
        )?;
    }

    Ok(LocatedPool {
        meta,
        seqno,
        mirror,
        disks,
        locality: PoolLocality::Local,
        host_config_dir: host_config_dir.map(Path::to_path_buf),
        intent_log_dir,
        _locks: locks,
    })
}

fn open_gpt_pool(
    pool: &str,
    array_guid: Guid,
    sources: Vec<OfflineCandidateSource>,
    anchored: Vec<OfflineAnchorReplica>,
    host_config_dir: Option<&Path>,
) -> Result<LocatedPool> {
    let host_base = host_pools_dir(host_config_dir);
    let locality = classify_pool_locality(array_guid, &host_base);

    let mut locked_keys: BTreeMap<DevKey, FileDev> = BTreeMap::new();
    let mut locks: Vec<File> = Vec::new();
    let mut opened_meta: Vec<(OfflineAnchorReplica, FileDev)> = Vec::with_capacity(anchored.len());
    for rep in anchored {
        let fdev = if let Some(existing) = locked_keys.get(&rep.key) {
            existing.clone()
        } else {
            let lock_fd = open_locked_rw(&rep.path)?;
            let d = FileDev::open(&rep.path, true)
                .with_context(|| format!("open {}", rep.path.display()))?;
            locks.push(lock_fd);
            locked_keys.insert(rep.key, d.clone());
            d
        };
        opened_meta.push((rep, fdev));
    }

    let mut mirror_input = Vec::with_capacity(opened_meta.len());
    for (rep, dev) in &opened_meta {
        let win = WindowedDev::new(dev.clone(), rep.meta_slice_off, rep.meta_slice_len)
            .map_err(|e| anyhow::anyhow!("P2 window on {}: {e}", rep.path.display()))?;
        mirror_input.push((win, rep.geom));
    }

    // Read-only agreement BEFORE checking locality so a Foreign pool never
    // creates a local `config.json`.
    let host_store = if locality == PoolLocality::Local {
        store_for_pool(host_config_dir, array_guid, &[])?
    } else {
        PosixHostConfigStore::disabled()
    };

    let mut mirror = smol::block_on(
        ConfigMirror::<WindowedDev<FileDev>, PosixHostConfigStore>::read_agree_with_host(
            mirror_input,
            host_store,
            Some(&array_guid),
            false,
        ),
    )
    .map_err(|e| anyhow::anyhow!("assemble GPT config: {e}"))?;
    let meta = mirror.current();
    let seqno = mirror.seqno();

    if !matches_pool_spec(&meta, pool) {
        bail!(
            "the given devices belong to pool '{}', not '{pool}'",
            meta.array_name
        );
    }

    if locality == PoolLocality::Foreign {
        bail!(
            "pool '{}' ({}) is FOREIGN (no local host config in {}); \
             run `ferraidd import {}` before offline administration",
            meta.array_name,
            array_guid,
            host_base.display(),
            meta.array_name
        );
    }

    ensure!(
        meta.metadata_mode == MetadataMode::Gpt,
        "expected MetadataMode::Gpt for v2 dedicated anchors, found {:?}",
        meta.metadata_mode
    );

    // Retain ALL `MemberState::Ok` member Partition 2 replicas (BOTH data and parity!).
    let active_guids: BTreeSet<Guid> = meta
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok)
        .map(|m| m.guid)
        .collect();
    mirror.retain_disks(|i| active_guids.contains(&opened_meta[i].0.anchor.disk_guid));
    smol::block_on(mirror.roll_forward())
        .map_err(|e| anyhow::anyhow!("roll forward GPT config: {e}"))?;

    let intent_log_dir = resolve_intent_log_dir(MetadataMode::Gpt, mirror.host().pool_dir(), None)?;

    let mut disks: BTreeMap<Guid, LocatedDisk> = BTreeMap::new();
    let all_cands: Vec<CandidateDevice> = sources.iter().map(|s| s.cand.clone()).collect();

    // Populate LocatedDisk symmetrically for EVERY anchored member (data AND parity!).
    for (rep, mdev) in &opened_meta {
        let guid = rep.anchor.disk_guid;
        let Some(member) = meta.member(guid) else {
            continue;
        };
        if !rep.paired_gpt_parts.is_empty()
            && let Some(p1) = select_offline_gpt_payload(&rep.paired_gpt_parts, member)
        {
            disks.insert(
                guid,
                LocatedDisk {
                    path: rep.path.clone(),
                    dev: mdev.clone(),
                    geom: Some(rep.geom),
                    meta_dev: Some((mdev.clone(), rep.meta_slice_off, rep.meta_slice_len)),
                    meta_path: None,
                    payload_offset: p1.start.saturating_add(member.io_offset),
                    payload_len: member.effective_usable().min(p1.len),
                },
            );
        } else if let Ok(p1_cand) = pair_member_meta_partition(&all_cands, &rep.meta_cand, member) {
            let p1_dev = FileDev::open(&p1_cand.path, false)
                .with_context(|| format!("open paired P1 {}", p1_cand.path.display()))?;
            disks.insert(
                guid,
                LocatedDisk {
                    path: p1_cand.path.clone(),
                    dev: p1_dev,
                    geom: Some(rep.geom),
                    meta_dev: Some((mdev.clone(), rep.meta_slice_off, rep.meta_slice_len)),
                    meta_path: Some(rep.path.clone()),
                    payload_offset: member.io_offset,
                    payload_len: member.effective_usable(),
                },
            );
        } else {
            // Only Partition 2 was passed (sufficient for config/intent updates).
            disks.insert(
                guid,
                LocatedDisk {
                    path: rep.path.clone(),
                    dev: mdev.clone(),
                    geom: Some(rep.geom),
                    meta_dev: Some((mdev.clone(), rep.meta_slice_off, rep.meta_slice_len)),
                    meta_path: Some(rep.path.clone()),
                    payload_offset: 0,
                    payload_len: member.effective_usable(),
                },
            );
        }
    }

    Ok(LocatedPool {
        meta,
        seqno,
        mirror,
        disks,
        locality,
        host_config_dir: host_config_dir.map(Path::to_path_buf),
        intent_log_dir,
        _locks: locks,
    })
}

fn bind_offline_zero_touch_disks(
    meta: &ArrayMeta,
    sources: &[OfflineCandidateSource],
    bind_policy: BindPolicy,
    allow_bind_errors: bool,
    disks: &mut BTreeMap<Guid, LocatedDisk>,
    locks: &mut Vec<File>,
) -> Result<()> {
    let cands: Vec<CandidateDevice> = sources.iter().map(|s| s.cand.clone()).collect();
    let res = bind_array_members(meta, &cands, bind_policy);
    if !res.is_ok() && !allow_bind_errors {
        let msg = res
            .errors
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ");
        bail!(
            "member identity binding failed for '{}': {msg}",
            meta.array_name
        );
    }

    let mut locked_keys: BTreeSet<DevKey> = BTreeSet::new();
    for b in &res.bindings {
        if disks.contains_key(&b.member_guid) {
            continue;
        }
        let Some(member) = meta.member(b.member_guid) else {
            continue;
        };
        let Some(src) = sources
            .iter()
            .find(|s| s.cand.dev_num == b.candidate.dev_num && s.cand.path == b.candidate.path)
        else {
            continue;
        };
        if locked_keys.insert(src.key) {
            locks.push(open_locked_ro(&src.cand.path)?);
        }
        let dev = FileDev::open(&src.cand.path, false)
            .with_context(|| format!("open {} read-only", src.cand.path.display()))?;
        let payload_offset = if src.slice_offset > 0 {
            src.slice_offset.saturating_add(member.io_offset)
        } else if member.io_offset > 0 {
            member.io_offset
        } else if let Some((p1_start, p1_len)) = src.gpt_p1
            && p1_len >= member.effective_usable()
            && src.cand.fs_sig.is_none()
        {
            p1_start
        } else {
            0
        };
        disks.insert(
            b.member_guid,
            LocatedDisk {
                path: src.cand.path.clone(),
                dev,
                geom: None,
                meta_dev: None,
                meta_path: None,
                payload_offset,
                payload_len: member.effective_usable(),
            },
        );
    }
    Ok(())
}

/// Open `pool` offline from explicit member device paths using the default host
/// config directory (`host_config::host_pools_dir(None)`).
pub fn open_pool(pool: &str, devices: &[PathBuf]) -> Result<LocatedPool> {
    open_pool_in(pool, devices, None)
}

/// Open `pool` offline from explicit member device paths (or host config store
/// when `devices` is empty) with an optional `host_config_dir` override.
pub fn open_pool_in(
    pool: &str,
    devices: &[PathBuf],
    host_config_dir: Option<&Path>,
) -> Result<LocatedPool> {
    open_pool_internal(pool, devices, host_config_dir, BindPolicy::default(), false)
}

/// Require every config-bearing `state: ok` member (except `skip`, if given) to
/// be among the located disks:
/// - `Gpt`: every `Ok` member (data AND parity)
/// - `External`: zero on-disk config replicas required (host store is authority)
fn require_ok_members_present(lp: &LocatedPool, skip: Option<Guid>) -> Result<()> {
    for m in &lp.meta.members {
        if m.state != MemberState::Ok || Some(m.guid) == skip {
            continue;
        }
        let needed = match lp.meta.metadata_mode {
            MetadataMode::Gpt => true,
            MetadataMode::External => false,
        };
        if needed && !lp.disks.contains_key(&m.guid) {
            bail!(
                "member {} ({}) is not among the given/scanned devices; every ok config-bearing \
                 member must be attached for offline pool changes",
                m.name,
                m.guid
            );
        }
    }
    Ok(())
}

/// The mirror fan-out set for a commit: every located `state: ok`
/// config-bearing member, minus `exclude`, plus `extra`.
fn fanout_disks(
    lp: &LocatedPool,
    exclude: Option<Guid>,
    extra: Vec<(WindowedDev<FileDev>, MetaGeometry)>,
) -> Result<Vec<(WindowedDev<FileDev>, MetaGeometry)>> {
    let mut out: Vec<(WindowedDev<FileDev>, MetaGeometry)> = Vec::new();
    if lp.meta.metadata_mode == MetadataMode::Gpt {
        for m in &lp.meta.members {
            if m.state != MemberState::Ok || Some(m.guid) == exclude {
                continue;
            }
            if let Some(d) = lp.disks.get(&m.guid)
                && let Some(pair) = d.meta_window()?
            {
                out.push(pair);
            }
        }
    }
    out.extend(extra);
    Ok(out)
}

/// Recreate every `state: ok` parity member's intent log (except `exclude`, if
/// given) ALL-DIRTY with `parity_cover` at each parity member's own
/// `parity_epoch`. Callers MUST run this BEFORE their config commit.
fn mark_all_parity_dirty(
    lp: &LocatedPool,
    parity_cover: u64,
    exclude: Option<Guid>,
    override_meta_dir: Option<&Path>,
) -> Result<usize> {
    let uuid = lp.meta.array_guid.uuid16();
    let region_size = lp.meta.region_size;
    let mut rewritten = 0usize;

    let external_dir = resolve_intent_log_dir(
        lp.meta.metadata_mode,
        lp.mirror.host().pool_dir(),
        override_meta_dir.or(lp.intent_log_dir.as_deref()),
    )?;

    // Invalidate any clean_state.json so `--no-intent-bitmap` pools also resync.
    let clean_dir = external_dir
        .as_deref()
        .unwrap_or_else(|| lp.mirror.host().pool_dir());
    let _ = std::fs::remove_file(clean_dir.join(CLEAN_STATE_FILENAME));

    if let Some(meta_dir) = external_dir {
        let remaining_parity: Vec<&MemberMeta> = lp
            .meta
            .members_of(MemberRole::Parity)
            .filter(|m| Some(m.guid) != exclude)
            .collect();
        for (new_j, m) in remaining_parity.iter().enumerate() {
            if m.state != MemberState::Ok {
                continue;
            }
            let iparams = intent_params_with_epoch(uuid, region_size, parity_cover, m.parity_epoch);
            let ipath = external_intent_path(&meta_dir, new_j);
            ensure_external_intent_file(&ipath, iparams.device_len_required())?;
            let idev = FileDev::open(&ipath, true)
                .with_context(|| format!("open external intent {}", ipath.display()))?;
            smol::block_on(format_parity_intent(idev, &iparams))
                .with_context(|| format!("recreate external intent for {}", m.name))?;
            rewritten += 1;
        }
    } else {
        for m in lp.meta.members_of(MemberRole::Parity) {
            if m.state != MemberState::Ok || Some(m.guid) == exclude {
                continue;
            }
            let Some(d) = lp.disks.get(&m.guid) else {
                continue; // caught earlier by require_ok_members_present
            };
            let iparams = intent_params_with_epoch(uuid, region_size, parity_cover, m.parity_epoch);
            let window = d.intent_window()?;
            smol::block_on(format_parity_intent(window, &iparams))
                .with_context(|| format!("recreate intent log on {}", m.name))?;
            rewritten += 1;
        }
    }

    Ok(rewritten)
}

// ---- Offline `add` ---------------------------------------------------------

/// Options controlling [`add_data_disks_with_options`].
#[derive(Debug, Clone, Default)]
pub struct AddOptions {
    pub data_init: DataInitMode,
    pub force: bool,
    pub host_config_dir: Option<PathBuf>,
    pub meta_dir: Option<PathBuf>,
}

/// What [`add_data_disks`] / [`add_data_disks_with_options`] did, for the CLI
/// to print.
pub struct AddReport {
    /// `(member name, guid, path)` per added disk, in CLI order.
    pub added: Vec<(String, Guid, PathBuf)>,
    /// Parity disks whose intent logs were reset all-dirty.
    pub parity_marked: usize,
    /// Regions per parity disk that the next start will resync (all of them).
    pub regions_to_sync: u64,
    /// The committed config seqno.
    pub seqno: u64,
}

/// Convenience OFFLINE `add` wrapper.
pub fn add_data_disks(
    pool: &str,
    member_devices: &[PathBuf],
    new_data: &[PathBuf],
) -> Result<AddReport> {
    add_data_disks_with_options(pool, member_devices, new_data, &AddOptions::default())
}

/// OFFLINE `add`: append new data disks to `pool` across [`MetadataMode::Gpt`]
/// (symmetric Partition 1 + Partition 2 or `--keep-existing-data` Partition 2
/// append, joining Partition 2 into `ConfigMirror`) and
/// [`MetadataMode::External`] (zero-touch read-only binding).
pub fn add_data_disks_with_options(
    pool: &str,
    member_devices: &[PathBuf],
    new_data: &[PathBuf],
    opts: &AddOptions,
) -> Result<AddReport> {
    ensure!(!new_data.is_empty(), "no data disks given to add");
    ensure!(
        !(opts.data_init == DataInitMode::Adopt && opts.force),
        "--keep-existing-data and --force are mutually exclusive"
    );

    let mut lp = open_pool_in(pool, member_devices, opts.host_config_dir.as_deref())?;
    require_ok_members_present(&lp, None)?;

    if lp.meta.metadata_mode == MetadataMode::Gpt {
        ensure!(
            opts.data_init != DataInitMode::Raw,
            "unpartitioned raw data disks are not supported on --mode gpt pools; use a whole disk or a --mode external pool"
        );
    }

    for m in &lp.meta.members {
        if m.role == MemberRole::Data && m.state == MemberState::Failed {
            bail!(
                "data member {} ({}) is marked failed; replace or remove it before \
                 growing the array",
                m.name,
                m.guid
            );
        }
    }

    // Reject duplicate devices among `new_data` AND against existing members.
    let mut check_paths: Vec<PathBuf> = lp.disks.values().map(|d| d.path.clone()).collect();
    for d in lp.disks.values() {
        if let Some(ref mp) = d.meta_path {
            check_paths.push(mp.clone());
        }
    }
    for p in member_devices {
        let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        if !check_paths.iter().any(|existing| {
            std::fs::canonicalize(existing).unwrap_or_else(|_| existing.clone()) == canon
        }) {
            check_paths.push(p.clone());
        }
    }
    check_paths.extend(new_data.iter().cloned());
    dedup_canonical_devices(&check_paths)?;

    // Pre-flight check every new data disk BEFORE touching any disk.
    let pf_opts = PreflightOpts {
        adopt: opts.data_init == DataInitMode::Adopt,
        force: opts.force,
        raw: opts.data_init == DataInitMode::Raw,
        external_mode: lp.meta.metadata_mode == MetadataMode::External,
    };
    let mut pf_reports = Vec::with_capacity(new_data.len());
    for path in new_data {
        check_mounts_and_holders(path)?;
        let rep = preflight_check_target(path, TargetRole::DataAdd, pf_opts).map_err(|e| {
            let msg = format!("{e:#}");
            if msg.contains("existing Ferraid member anchor") {
                e.context(format!(
                    "{} already carries a ferraid member anchor; refusing to overwrite it",
                    path.display()
                ))
            } else {
                e
            }
        })?;
        pf_reports.push(rep);
    }

    let first_index = lp
        .meta
        .members_of(MemberRole::Data)
        .filter_map(|m| m.name.strip_prefix('d').and_then(|n| n.parse::<u64>().ok()))
        .max()
        .map(|n| n + 1)
        .unwrap_or_else(|| lp.meta.members_of(MemberRole::Data).count() as u64);

    let max_logical_bs = pf_reports.iter().map(|r| r.logical_bs).max().unwrap_or(512);
    let io_align = (BLOCK_ALIGN as u64).max(max_logical_bs).max(2);

    let n_data = lp.meta.members_of(MemberRole::Data).count() + new_data.len();
    let n_parity = lp.meta.members_of(MemberRole::Parity).count();
    let layout = ArrayLayout::new(
        lp.meta.granule_size,
        lp.meta.region_size,
        n_data as u32,
        n_parity as u32,
    )
    .map_err(|e| anyhow::anyhow!("invalid geometry after add: {e}"))?;

    match lp.meta.metadata_mode {
        MetadataMode::Gpt => {
            let label = format!("ferraid-data-{}", lp.meta.array_name);
            for path in new_data {
                ensure!(
                    !is_block_partition(path),
                    "{} is a partition node; GPT pools require whole disks (for symmetric \
                     Partition 1 + Partition 2)",
                    path.display()
                );
            }

            let mut new_locks = Vec::with_capacity(new_data.len());
            for path in new_data {
                new_locks.push(open_locked_rw(path)?);
            }

            struct NewGptPlan {
                specs: Vec<GptPartitionSpec>,
                disk_guid: [u8; 16],
                p1_part_num: u32,
                p1_start: u64,
                p1_len: u64,
                p2_geom: MetaGeometry,
                usable_bytes: u64,
                logical_bs: u64,
                dev_len: u64,
                probe_existing_fs: bool,
            }

            let mut plans = Vec::with_capacity(new_data.len());
            for (idx, (path, rep)) in new_data.iter().zip(pf_reports.iter()).enumerate() {
                match opts.data_init {
                    DataInitMode::Fresh => {
                        let specs = plan_member_gpt(
                            rep.dev_len,
                            rep.logical_bs,
                            MemberRole::Data,
                            &label,
                            &lp.meta.array_name,
                            MEMBER_META_TAIL_BYTES,
                        )
                        .with_context(|| format!("plan symmetric GPT for {}", path.display()))?;
                        let p1_start = specs[0].start_bytes(rep.logical_bs);
                        let p1_len = specs[0].len_bytes(rep.logical_bs);
                        let p2_len = specs[1].len_bytes(rep.logical_bs);
                        let usable_bytes = align_down(p1_len, BLOCK_ALIGN as u64);
                        ensure!(
                            usable_bytes > 0,
                            "{}: GPT Partition 1 ({p1_len} B) smaller than {BLOCK_ALIGN} B",
                            path.display()
                        );
                        let p2_geom = data_meta_geometry(p2_len).map_err(|e| {
                            anyhow::anyhow!(
                                "{}: Partition 2 ({p2_len} B) invalid: {e}",
                                path.display()
                            )
                        })?;
                        plans.push(NewGptPlan {
                            specs,
                            disk_guid: generate_gpt_uuid()?,
                            p1_part_num: 1,
                            p1_start,
                            p1_len,
                            p2_geom,
                            usable_bytes,
                            logical_bs: rep.logical_bs,
                            dev_len: rep.dev_len,
                            probe_existing_fs: false,
                        });
                    }
                    DataInitMode::Adopt => {
                        let Some(existing) = try_read_gpt_any_lbs(
                            &new_locks[idx],
                            rep.dev_len,
                            rep.logical_bs,
                            rep.is_block_device,
                        ) else {
                            bail!(
                                "{} does not contain a valid UEFI GPT (MBR/raw disks cannot host \
                                 a GPT metadata partition); use --mode external instead",
                                path.display()
                            );
                        };
                        let tl = existing.logical_bs;
                        let p1 = existing.partition(1).ok_or_else(|| {
                            anyhow::anyhow!(
                                "{} GPT has no Partition 1; --keep-existing-data requires Partition 1",
                                path.display()
                            )
                        })?;
                        let p1_start = p1.start_bytes(tl);
                        let p1_len = p1.len_bytes(tl);
                        let usable_bytes = align_down(p1_len, BLOCK_ALIGN as u64);
                        ensure!(
                            usable_bytes > 0,
                            "{}: Partition 1 ({p1_len} B) smaller than {BLOCK_ALIGN} B",
                            path.display()
                        );
                        let specs = plan_append_meta_partition(
                            &existing,
                            MEMBER_META_TAIL_BYTES,
                            &lp.meta.array_name,
                        )
                        .with_context(|| {
                            format!("plan Partition 2 append for {}", path.display())
                        })?;
                        let p2_spec = specs
                            .iter()
                            .find(|s| s.type_guid == FERRAID_META_TYPE_GUID_BYTES)
                            .ok_or_else(|| anyhow::anyhow!("planned append missing Partition 2"))?;
                        let p2_len = p2_spec.len_bytes(tl);
                        let p2_geom = data_meta_geometry(p2_len).map_err(|e| {
                            anyhow::anyhow!(
                                "{}: Partition 2 ({p2_len} B) invalid: {e}",
                                path.display()
                            )
                        })?;
                        plans.push(NewGptPlan {
                            specs,
                            disk_guid: existing.disk_guid,
                            p1_part_num: p1.part_num,
                            p1_start,
                            p1_len,
                            p2_geom,
                            usable_bytes,
                            logical_bs: tl,
                            dev_len: rep.dev_len,
                            probe_existing_fs: true,
                        });
                    }
                    DataInitMode::Raw => unreachable!("rejected above"),
                }
            }

            let data_usables: Vec<u64> = lp
                .meta
                .members_of(MemberRole::Data)
                .map(MemberMeta::effective_usable)
                .chain(plans.iter().map(|p| p.usable_bytes))
                .collect();
            let parity_cover = layout.required_parity_len_aligned(data_usables, io_align);
            for m in lp.meta.members_of(MemberRole::Parity) {
                if m.state != MemberState::Ok {
                    continue;
                }
                let usable = m.effective_usable();
                if usable < parity_cover {
                    bail!(
                        "parity member {} is too small for the grown array: {usable} usable bytes \
                         < required {parity_cover}; add a smaller data disk or replace the parity \
                         disk with a larger one first",
                        m.name
                    );
                }
            }

            // Materialize symmetric GPT P1+P2 + Data v2 Anchor on every new data disk,
            // and collect their Partition 2 windows to join into ConfigMirror!
            let array_guid = lp.meta.array_guid;
            let mut new_members = Vec::with_capacity(new_data.len());
            let mut added = Vec::with_capacity(new_data.len());
            let mut extra_mirror_disks: Vec<(WindowedDev<FileDev>, MetaGeometry)> =
                Vec::with_capacity(new_data.len());
            let mut wrote_block_gpt = false;

            for ((idx, next_index), (path, plan)) in
                (0..).zip(first_index..).zip(new_data.iter().zip(plans))
            {
                let guid = generate_guid()?;
                let mname = format!("d{next_index}");
                let tbl = write_gpt_layout(
                    &new_locks[idx],
                    plan.dev_len,
                    plan.logical_bs,
                    plan.disk_guid,
                    &plan.specs,
                )
                .with_context(|| format!("write GPT on {}", path.display()))?;
                if pf_reports[idx].is_block_device {
                    wrote_block_gpt = true;
                }
                if let Err(e) = reread_partition_table(&new_locks[idx]) {
                    log::debug!("BLKRRPART on {} skipped: {e:#}", path.display());
                }
                let p1 = tbl
                    .partition(plan.p1_part_num)
                    .ok_or_else(|| anyhow::anyhow!("written GPT missing Partition 1"))?;
                let p2 = tbl
                    .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
                    .into_iter()
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("written GPT missing Partition 2"))?;
                let p2_start = p2.start_bytes(plan.logical_bs);
                let p2_len = p2.len_bytes(plan.logical_bs);

                let fs_sig = if plan.probe_existing_fs {
                    probe_fs_signature_at_offset(
                        &new_locks[idx],
                        plan.p1_start,
                        plan.p1_len,
                        plan.logical_bs,
                    )?
                } else {
                    None
                };

                let fdev = FileDev::open(path, true)
                    .with_context(|| format!("open {}", path.display()))?;
                let p2_win = WindowedDev::new(fdev, p2_start, p2_len)
                    .map_err(|e| anyhow::anyhow!("P2 window on {}: {e}", path.display()))?;
                smol::block_on(write_member_anchor_v2(
                    &p2_win,
                    &plan.p2_geom,
                    array_guid,
                    guid,
                    MemberRole::Data,
                ))
                .map_err(|e| anyhow::anyhow!("write v2 anchor on {}: {e}", path.display()))?;

                extra_mirror_disks.push((p2_win, plan.p2_geom));
                added.push((mname.clone(), guid, path.clone()));
                new_members.push(MemberMeta {
                    guid,
                    name: mname,
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: plan.usable_bytes,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(plan.p2_geom),
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: plan.p1_len,
                        part_uuid: Some(p1.part_uuid_str()),
                        gpt_disk_guid: Some(tbl.disk_guid_str()),
                        hw_ids: Vec::new(),
                        fs_sig,
                        file_hint: None,
                    }),
                });
            }

            // Mark ALL Ok parity intent logs ALL-DIRTY BEFORE config commit.
            let parity_marked =
                mark_all_parity_dirty(&lp, parity_cover, None, opts.meta_dir.as_deref())?;
            let regions_to_sync = parity_cover.div_ceil(lp.meta.region_size).max(1);

            let fanout = fanout_disks(&lp, None, extra_mirror_disks)?;
            lp.mirror.set_disks(fanout);
            let seqno = smol::block_on(lp.mirror.update(|m| m.members.extend(new_members.clone())))
                .map_err(|e| anyhow::anyhow!("commit config update: {e}"))?;

            drop(new_locks);
            if wrote_block_gpt {
                best_effort_udevadm_settle();
            }
            Ok(AddReport {
                added,
                parity_marked,
                regions_to_sync,
                seqno,
            })
        }
        MetadataMode::External => {
            // Zero-touch: open strictly read-only, ZERO writes and ZERO GPT edits!
            let mut new_locks = Vec::with_capacity(new_data.len());
            for path in new_data {
                new_locks.push(open_locked_ro(path)?);
            }
            let probe_mode = if opts.data_init == DataInitMode::Raw {
                DataInitMode::Raw
            } else {
                DataInitMode::Adopt
            };

            let mut probes = Vec::with_capacity(new_data.len());
            for (idx, (path, rep)) in new_data.iter().zip(pf_reports.iter()).enumerate() {
                let mut probed = probe_zero_touch_disk(
                    path,
                    &new_locks[idx],
                    rep.dev_len,
                    rep.logical_bs,
                    rep.is_block_device,
                    probe_mode,
                )?;
                if opts.data_init == DataInitMode::Fresh {
                    probed.identity.fs_sig = None;
                }
                probes.push(probed);
            }

            let data_usables: Vec<u64> = lp
                .meta
                .members_of(MemberRole::Data)
                .map(MemberMeta::effective_usable)
                .chain(probes.iter().map(|p| p.usable_bytes))
                .collect();
            let parity_cover = layout.required_parity_len_aligned(data_usables, io_align);
            for m in lp.meta.members_of(MemberRole::Parity) {
                if m.state != MemberState::Ok {
                    continue;
                }
                let usable = m.effective_usable();
                if usable < parity_cover {
                    bail!(
                        "parity member {} is too small for the grown array: {usable} usable bytes \
                         < required {parity_cover}; add a smaller data disk or replace the parity \
                         disk with a larger one first",
                        m.name
                    );
                }
            }

            let mut new_members = Vec::with_capacity(new_data.len());
            let mut added = Vec::with_capacity(new_data.len());
            for (next_index, (path, probed)) in (first_index..).zip(new_data.iter().zip(probes)) {
                let guid = generate_guid()?;
                let mname = format!("d{next_index}");
                added.push((mname.clone(), guid, path.clone()));
                new_members.push(MemberMeta {
                    guid,
                    name: mname,
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: probed.usable_bytes,
                    io_offset: probed.io_offset,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(probed.identity),
                });
            }

            let parity_marked =
                mark_all_parity_dirty(&lp, parity_cover, None, opts.meta_dir.as_deref())?;
            let regions_to_sync = parity_cover.div_ceil(lp.meta.region_size).max(1);

            let fanout = fanout_disks(&lp, None, Vec::new())?;
            lp.mirror.set_disks(fanout);
            let seqno = smol::block_on(lp.mirror.update(|m| m.members.extend(new_members.clone())))
                .map_err(|e| anyhow::anyhow!("commit config update: {e}"))?;

            drop(new_locks);
            Ok(AddReport {
                added,
                parity_marked,
                regions_to_sync,
                seqno,
            })
        }
    }
}

// ---- Offline `remove` ------------------------------------------------------

/// Options controlling [`remove_disk_with_options`].
#[derive(Debug, Clone, Default)]
pub struct RemoveOptions {
    pub host_config_dir: Option<PathBuf>,
    pub meta_dir: Option<PathBuf>,
}

/// What [`remove_disk`] / [`remove_disk_with_options`] did, for the CLI to
/// print.
pub struct RemoveReport {
    /// The removed member (as it stood in the config).
    pub removed: MemberMeta,
    /// True when the removal changed N/P and all remaining parity was marked
    /// dirty (the next start performs a full resync).
    pub parity_resync: bool,
    /// The committed config seqno.
    pub seqno: u64,
    /// Pool metadata mode (helps CLI print accurate reuse guidance).
    pub metadata_mode: MetadataMode,
}

/// Convenience OFFLINE `remove` wrapper.
pub fn remove_disk(pool: &str, member_devices: &[PathBuf], spec: &str) -> Result<RemoveReport> {
    remove_disk_with_options(pool, member_devices, spec, &RemoveOptions::default())
}

/// OFFLINE `remove` with optional post-commit metadata wipe (`--wipe-metadata`).
pub fn remove_disk_with_wipe(
    pool: &str,
    member_devices: &[PathBuf],
    spec: &str,
    wipe: bool,
    opts: &RemoveOptions,
) -> Result<RemoveReport> {
    let mut removed_paths: Vec<PathBuf> = Vec::new();
    let report = remove_disk_inner(pool, member_devices, spec, opts, &mut removed_paths)?;
    if wipe && report.metadata_mode == MetadataMode::Gpt {
        for p in &removed_paths {
            let _ = wipe_member_metadata_at(p)
                .with_context(|| format!("wipe metadata on removed disk {}", p.display()))?;
        }
    }
    Ok(report)
}

/// OFFLINE `remove`: drop a parity member or a failed member from `pool`'s
/// config across [`MetadataMode::Gpt`] and [`MetadataMode::External`].
pub fn remove_disk_with_options(
    pool: &str,
    member_devices: &[PathBuf],
    spec: &str,
    opts: &RemoveOptions,
) -> Result<RemoveReport> {
    let mut ignored = Vec::new();
    remove_disk_inner(pool, member_devices, spec, opts, &mut ignored)
}

fn remove_disk_inner(
    pool: &str,
    member_devices: &[PathBuf],
    spec: &str,
    opts: &RemoveOptions,
    removed_paths_out: &mut Vec<PathBuf>,
) -> Result<RemoveReport> {
    let mut lp = open_pool_in(pool, member_devices, opts.host_config_dir.as_deref())?;
    let target = lp
        .meta
        .resolve_member_spec(spec)
        .map_err(|e| anyhow::anyhow!(e))?;
    if let Some(d) = lp.disks.get(&target.guid) {
        removed_paths_out.push(d.path.clone());
        if let Some(ref mp) = d.meta_path
            && mp != &d.path
        {
            removed_paths_out.push(mp.clone());
        }
    }

    if target.role == MemberRole::Data && target.state == MemberState::Ok {
        bail!(
            "member {} is an ok data member: removing it would orphan its data and \
             change the array geometry; only parity members or failed members may be \
             removed (fail it first if you accept losing its contents)",
            target.name
        );
    }
    let old_parity_count = lp.meta.members_of(MemberRole::Parity).count();
    let data_after = lp
        .meta
        .members_of(MemberRole::Data)
        .filter(|m| m.guid != target.guid)
        .count();
    let parity_after = lp
        .meta
        .members_of(MemberRole::Parity)
        .filter(|m| m.guid != target.guid)
        .count();
    ensure!(data_after >= 1, "cannot remove the last data member");
    ensure!(parity_after >= 1, "cannot remove the last parity member");

    require_ok_members_present(&lp, Some(target.guid))?;

    let parity_resync = true;
    {
        let data_usables: Vec<u64> = lp
            .meta
            .members_of(MemberRole::Data)
            .filter(|m| m.guid != target.guid)
            .map(MemberMeta::effective_usable)
            .collect();
        let layout = ArrayLayout::new(
            lp.meta.granule_size,
            lp.meta.region_size,
            data_after as u32,
            parity_after as u32,
        )
        .map_err(|e| anyhow::anyhow!("invalid geometry after remove: {e}"))?;
        let parity_cover = layout.required_parity_len_aligned(data_usables, BLOCK_ALIGN as u64);
        mark_all_parity_dirty(
            &lp,
            parity_cover,
            Some(target.guid),
            opts.meta_dir.as_deref(),
        )?;
    }

    let fanout = fanout_disks(&lp, Some(target.guid), Vec::new())?;
    lp.mirror.set_disks(fanout);
    let guid = target.guid;
    let metadata_mode = lp.meta.metadata_mode;
    let seqno = smol::block_on(lp.mirror.update(|m| {
        m.members.retain(|mm| mm.guid != guid);
        m.replacements.retain(|r| r.old != guid && r.new != guid);
    }))
    .map_err(|e| anyhow::anyhow!("commit config update: {e}"))?;

    // Remove now-unused trailing external `intent_p{j}.img` files AFTER commit
    // (applies to both `External` and `Gpt` with `--intent-log-dir`).
    if target.role == MemberRole::Parity
        && let Some(meta_dir) = resolve_intent_log_dir(
            metadata_mode,
            lp.mirror.host().pool_dir(),
            opts.meta_dir.as_deref().or(lp.intent_log_dir.as_deref()),
        )?
    {
        for stale_j in parity_after..old_parity_count {
            let ipath = external_intent_path(&meta_dir, stale_j);
            match std::fs::remove_file(&ipath) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    log::warn!(
                        "could not remove obsolete external intent file {}: {e}",
                        ipath.display()
                    );
                }
            }
        }
    }

    Ok(RemoveReport {
        removed: target,
        parity_resync,
        seqno,
        metadata_mode,
    })
}

// ---- Offline `import` ------------------------------------------------------

/// Summary of [`import_pool`], for the CLI to print.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub metadata_mode: MetadataMode,
    pub seqno: u64,
    pub assumed_clean: bool,
    pub epochs_bumped: usize,
    pub was_foreign: bool,
    pub config_path: PathBuf,
}

/// Import a foreign [`MetadataMode::Gpt`] pool onto this host from any
/// surviving Partition 2 replicas (data and/or parity alike):
/// - Refuses if the pool is running locally.
/// - Assembles `ConfigMirror<WindowedDev<FileDev>, PosixHostConfigStore>`
///   pointing at the local `PosixHostConfigStore`.
/// - Unless `assume_clean == true`, bumps every parity member's
///   `parity_epoch += 1` so stale `IntentLog` headers are fenced on first start.
/// - Commits `S+1` via 2PC across all active member Partition 2s + local
///   `config.json` (+ optional `mirrors.conf`).
pub fn import_pool(
    pool: &str,
    devices: &[PathBuf],
    assume_clean: bool,
    host_config_dir: Option<&Path>,
    config_mirrors: &[PathBuf],
) -> Result<ImportReport> {
    if let Some(sock) = pool_daemon_running(pool, &[]) {
        bail!(
            "pool '{pool}' is currently running (control socket {}); stop it before importing",
            sock.display()
        );
    }

    let scan_paths: Vec<PathBuf> = if devices.is_empty() {
        scan_default_system_paths()
    } else {
        devices.to_vec()
    };
    ensure!(
        !scan_paths.is_empty(),
        "no devices given and no candidate devices found under /dev/disk/by-*"
    );

    let (_sources, anchored) = inspect_offline_devices(&scan_paths, devices.is_empty())?;
    ensure!(
        !anchored.is_empty(),
        "no ferraid member anchors found to import pool '{pool}'"
    );

    let mut grouped: BTreeMap<Guid, Vec<OfflineAnchorReplica>> = BTreeMap::new();
    for rep in anchored {
        grouped.entry(rep.anchor.array_guid).or_default().push(rep);
    }

    let mut matched: Vec<(Guid, ArrayMeta, Vec<OfflineAnchorReplica>)> = Vec::new();
    let mut available: Vec<String> = Vec::new();
    for (guid, reps) in grouped {
        let mut best_meta: Option<(u64, ArrayMeta)> = None;
        for r in &reps {
            if let Ok(fdev) = FileDev::open(&r.path, false)
                && let Ok(win) = WindowedDev::new(fdev, r.meta_slice_off, r.meta_slice_len)
                && let Ok(Some(doc)) = smol::block_on(read_best(&win, &r.geom, Some(&guid)))
                && best_meta.as_ref().is_none_or(|(s, _)| doc.seqno > *s)
            {
                best_meta = Some((doc.seqno, doc.meta));
            }
        }
        match best_meta {
            Some((_, meta)) => {
                available.push(format!("{} ({}…)", meta.array_name, &guid.to_hex()[..12]));
                if matches_pool_spec(&meta, pool) {
                    matched.push((guid, meta, reps));
                }
            }
            None => {
                available.push(format!("<unreadable> ({}…)", &guid.to_hex()[..12]));
            }
        }
    }

    let (array_guid, probed_meta, reps) = match matched.len() {
        1 => matched.pop().expect("len checked"),
        0 => bail!(
            "no pool matching '{pool}' found on scanned devices; discovered: {}",
            available.join(", ")
        ),
        n => bail!(
            "pool spec '{pool}' is ambiguous ({n} arrays match); pass the full 64-hex pool GUID"
        ),
    };

    if let Some(sock) = pool_daemon_running(&probed_meta.array_name, &[]) {
        bail!(
            "pool '{}' is currently running (control socket {}); stop it before importing",
            probed_meta.array_name,
            sock.display()
        );
    }

    let host_base = host_pools_dir(host_config_dir);
    let was_foreign = classify_pool_locality(array_guid, &host_base) == PoolLocality::Foreign;

    let mut locked_devs: BTreeMap<DevKey, FileDev> = BTreeMap::new();
    let mut locks: Vec<File> = Vec::new();
    let mut opened: Vec<(OfflineAnchorReplica, FileDev)> = Vec::with_capacity(reps.len());
    for rep in reps {
        let fdev = if let Some(d) = locked_devs.get(&rep.key) {
            d.clone()
        } else {
            let lock_fd = open_locked_rw(&rep.path)?;
            let d = FileDev::open(&rep.path, true)
                .with_context(|| format!("open {}", rep.path.display()))?;
            locks.push(lock_fd);
            locked_devs.insert(rep.key, d.clone());
            d
        };
        opened.push((rep, fdev));
    }

    let mut replica_windows = Vec::with_capacity(opened.len());
    for (rep, fdev) in &opened {
        let win = WindowedDev::new(fdev.clone(), rep.meta_slice_off, rep.meta_slice_len)
            .map_err(|e| anyhow::anyhow!("metadata window on {}: {e}", rep.path.display()))?;
        replica_windows.push((win, rep.geom));
    }

    let host_store = store_for_pool(host_config_dir, array_guid, config_mirrors)?;
    let config_path = host_store.config_path();
    if !host_store.secondary_mirrors().is_empty() {
        write_mirrors_conf(host_store.pool_dir(), host_store.secondary_mirrors())?;
    }

    let mut mirror = smol::block_on(
        ConfigMirror::<WindowedDev<FileDev>, PosixHostConfigStore>::read_agree_with_host(
            replica_windows,
            host_store,
            Some(&array_guid),
            false,
        ),
    )
    .map_err(|e| anyhow::anyhow!("assemble config for import of '{pool}': {e}"))?;

    let agreed = mirror.current();
    // Retain ALL `MemberState::Ok` member Partition 2 replicas (data AND parity!).
    let active_guids: BTreeSet<Guid> = agreed
        .members
        .iter()
        .filter(|m| m.state == MemberState::Ok)
        .map(|m| m.guid)
        .collect();
    mirror.retain_disks(|i| active_guids.contains(&opened[i].0.anchor.disk_guid));

    let epochs_bumped = if !assume_clean {
        let mut preview = mirror.current();
        preview
            .bump_all_parity_epochs()
            .map_err(|e| anyhow::anyhow!("bump parity epochs for import: {e}"))?
    } else {
        0
    };

    let seqno = smol::block_on(mirror.update(|m| {
        if !assume_clean {
            let _ = m.bump_all_parity_epochs();
        }
    }))
    .map_err(|e| anyhow::anyhow!("commit imported pool config: {e}"))?;

    drop(locks);

    let final_meta = mirror.current();
    Ok(ImportReport {
        array_name: final_meta.array_name,
        array_guid: final_meta.array_guid,
        metadata_mode: final_meta.metadata_mode,
        seqno,
        assumed_clean: assume_clean,
        epochs_bumped,
        was_foreign,
        config_path,
    })
}

// ---- Offline `rebind` (manual recovery for External pools) -----------------

/// Summary of [`rebind_disks`] / [`rebind_disks_with_devices`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RebindReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub seqno: u64,
    pub rebound: Vec<(String, Guid, PathBuf)>,
}

/// Explicitly rebind member disk identities (`--map NAME=PATH`) on a stopped
/// [`MetadataMode::External`] pool.
pub fn rebind_disks(
    pool: &str,
    maps: &[(String, PathBuf)],
    host_config_dir: Option<&Path>,
    force: bool,
) -> Result<RebindReport> {
    rebind_disks_with_devices(pool, &[], maps, host_config_dir, force)
}

/// Like [`rebind_disks`], additionally accepting explicit `member_devices`.
pub fn rebind_disks_with_devices(
    pool: &str,
    member_devices: &[PathBuf],
    maps: &[(String, PathBuf)],
    host_config_dir: Option<&Path>,
    force: bool,
) -> Result<RebindReport> {
    ensure!(!maps.is_empty(), "at least one --map NAME=PATH is required");
    if let Some(sock) = pool_daemon_running(pool, &[]) {
        bail!(
            "pool '{pool}' is currently running (control socket {}); stop it before rebinding",
            sock.display()
        );
    }

    let map_paths: Vec<PathBuf> = maps.iter().map(|(_, p)| p.clone()).collect();
    dedup_canonical_devices(&map_paths)?;

    let lp = open_pool_internal(
        pool,
        member_devices,
        host_config_dir,
        BindPolicy {
            allow_grown: true,
            accept_fs_change: true,
            allow_cloned_disk: true,
        },
        true,
    )?;

    if let Some(sock) = pool_daemon_running(&lp.meta.array_name, &[]) {
        bail!(
            "pool '{}' is currently running (control socket {}); stop it before rebinding",
            lp.meta.array_name,
            sock.display()
        );
    }

    ensure!(
        lp.meta.metadata_mode == MetadataMode::External,
        "rebind is only supported for --mode external pools; --mode gpt pools bind every member \
         directly by its Partition 2 anchor"
    );

    let mut seen_guids = BTreeSet::new();
    let mut updates: Vec<(Guid, String, PathBuf, DataDiskIdentity)> =
        Vec::with_capacity(maps.len());
    let mut locks: Vec<File> = Vec::with_capacity(maps.len());

    for (spec, new_path) in maps {
        let member = lp
            .meta
            .resolve_member_spec(spec)
            .map_err(|e| anyhow::anyhow!(e))?;
        ensure!(
            seen_guids.insert(member.guid),
            "duplicate member '{}' ({}) in --map list",
            member.name,
            member.guid
        );

        let pf_opts = PreflightOpts {
            adopt: !force,
            raw: false,
            force,
            external_mode: true,
        };
        let rep =
            preflight_check_target(new_path, TargetRole::DataAdd, pf_opts).with_context(|| {
                format!(
                    "pre-flight check failed for rebind target {}",
                    new_path.display()
                )
            })?;

        let ro_lock = open_locked_ro(new_path)?;
        let fresh_id = probe_rebind_identity(
            new_path,
            &ro_lock,
            rep.dev_len,
            rep.logical_bs,
            rep.is_block_device,
            &member,
        )?;
        locks.push(ro_lock);

        let required_end = member
            .io_offset
            .checked_add(member.effective_usable())
            .ok_or_else(|| anyhow::anyhow!("member {} range overflow", member.name))?;
        ensure!(
            fresh_id.dev_len_bytes >= required_end,
            "rebind target {} for member '{}' is too small: {} bytes < required {} \
             (io_offset {} + usable {})",
            new_path.display(),
            member.name,
            fresh_id.dev_len_bytes,
            required_end,
            member.io_offset,
            member.effective_usable()
        );

        updates.push((member.guid, member.name, new_path.clone(), fresh_id));
    }

    let seqno = smol::block_on(lp.mirror.update(|m| {
        for (guid, _, _, fresh_id) in &updates {
            if let Some(mm) = m.members.iter_mut().find(|x| x.guid == *guid) {
                mm.identity = Some(fresh_id.clone());
            }
        }
    }))
    .map_err(|e| anyhow::anyhow!("commit rebound member identities: {e}"))?;

    drop(locks);

    Ok(RebindReport {
        array_name: lp.meta.array_name,
        array_guid: lp.meta.array_guid,
        seqno,
        rebound: updates
            .into_iter()
            .map(|(guid, name, path, _)| (name, guid, path))
            .collect(),
    })
}

fn probe_rebind_identity(
    path: &Path,
    file: &File,
    dev_len: u64,
    logical_bs: u64,
    is_block: bool,
    member: &MemberMeta,
) -> Result<DataDiskIdentity> {
    if member.io_offset == 0 {
        return Ok(probe_zero_touch_disk(
            path,
            file,
            dev_len,
            logical_bs,
            is_block,
            DataInitMode::Adopt,
        )?
        .identity);
    }

    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let hw_ids = collect_hw_ids(&canon);
    let (part_uuid, gpt_disk_guid) = if is_block && is_block_partition(&canon) {
        match lookup_kernel_partition_guids(&canon) {
            Some((pu, dg)) => (Some(pu), Some(dg)),
            None => (None, None),
        }
    } else if let Some(gpt) = try_read_gpt_any_lbs(file, dev_len, logical_bs, is_block) {
        (None, Some(gpt.disk_guid_str()))
    } else {
        (None, None)
    };
    let fs_sig = probe_fs_signature_at_offset(
        file,
        member.io_offset,
        member
            .effective_usable()
            .min(dev_len.saturating_sub(member.io_offset)),
        logical_bs,
    )?;
    let file_hint =
        if !is_block && part_uuid.is_none() && gpt_disk_guid.is_none() && hw_ids.is_empty() {
            Some(canon.display().to_string())
        } else {
            None
        };
    Ok(DataDiskIdentity {
        dev_len_bytes: dev_len,
        part_uuid,
        gpt_disk_guid,
        hw_ids,
        fs_sig,
        file_hint,
    })
}

// ---- Offline `refresh-id` (External mode) ----------------------------------

/// Summary of [`refresh_identity`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefreshReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub seqno: u64,
    pub committed: bool,
    pub refreshed: Vec<(String, Guid, BindTier, PathBuf)>,
}

/// Bind `devices` (or scanned system candidates when `devices` is empty) with
/// permissive refresh policy (`accept_fs_change`, `allow_cloned_disk`,
/// `allow_grown`), apply [`MemberBinding::apply_refresh`] to every member whose
/// `DataDiskIdentity` changed, and commit `S+1` via `ConfigMirror`.
pub fn refresh_identity(
    pool: &str,
    devices: &[PathBuf],
    host_config_dir: Option<&Path>,
) -> Result<RefreshReport> {
    if let Some(sock) = pool_daemon_running(pool, &[]) {
        bail!(
            "pool '{pool}' is currently running (control socket {}); stop it before refresh-id",
            sock.display()
        );
    }

    let policy = BindPolicy {
        allow_grown: true,
        accept_fs_change: true,
        allow_cloned_disk: true,
    };

    let lp = open_pool_internal(pool, devices, host_config_dir, policy, true)?;
    if let Some(sock) = pool_daemon_running(&lp.meta.array_name, &[]) {
        bail!(
            "pool '{}' is currently running (control socket {}); stop it before refresh-id",
            lp.meta.array_name,
            sock.display()
        );
    }

    ensure!(
        lp.meta.metadata_mode == MetadataMode::External,
        "refresh-id is only needed for --mode external pools; --mode gpt pools bind every member \
         directly by its Partition 2 anchor"
    );

    let candidate_paths: Vec<PathBuf> = if devices.is_empty() {
        scan_default_system_paths()
    } else {
        devices.to_vec()
    };
    let (sources, _) = inspect_offline_devices(&candidate_paths, devices.is_empty())?;
    let bind_cands: Vec<CandidateDevice> = sources
        .into_iter()
        .filter(|s| !s.cand.anchor.is_some_and(|a| a.is_dedicated_partition()))
        .map(|s| s.cand)
        .collect();

    let bind_res = bind_array_members(&lp.meta, &bind_cands, policy);
    if !bind_res.is_ok() {
        let msg = bind_res
            .errors
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("; ");
        bail!(
            "identity refresh binding failed for pool '{}': {msg}",
            lp.meta.array_name
        );
    }

    let mut changed_bindings = Vec::new();
    for b in &bind_res.bindings {
        if let Some(mm) = lp.meta.member(b.member_guid)
            && let Some(mut id_copy) = mm.identity.clone()
            && b.apply_refresh(&mut id_copy)
        {
            changed_bindings.push(b.clone());
        }
    }

    if changed_bindings.is_empty() {
        return Ok(RefreshReport {
            array_name: lp.meta.array_name,
            array_guid: lp.meta.array_guid,
            seqno: lp.seqno,
            committed: false,
            refreshed: Vec::new(),
        });
    }

    let seqno = smol::block_on(lp.mirror.update(|m| {
        for b in &changed_bindings {
            if let Some(mm) = m.members.iter_mut().find(|x| x.guid == b.member_guid)
                && let Some(ref mut id) = mm.identity
            {
                b.apply_refresh(id);
            }
        }
    }))
    .map_err(|e| anyhow::anyhow!("commit refreshed member identities: {e}"))?;

    Ok(RefreshReport {
        array_name: lp.meta.array_name,
        array_guid: lp.meta.array_guid,
        seqno,
        committed: true,
        refreshed: changed_bindings
            .into_iter()
            .map(|b| (b.member_name, b.member_guid, b.tier, b.candidate.path))
            .collect(),
    })
}

/// Summary of [`rename_pool_offline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenamePoolReport {
    pub old_name: String,
    pub new_name: String,
    pub array_guid: Guid,
    pub seqno: u64,
}

/// OFFLINE `pool rename`: rename a stopped pool across all config replicas.
pub fn rename_pool_offline(
    pool: &str,
    new_name: &str,
    member_devices: &[PathBuf],
    host_config_dir: Option<&Path>,
) -> Result<RenamePoolReport> {
    crate::storage::pool_lock::validate_safe_name(new_name).context("invalid new pool name")?;
    if let Some(sock) = pool_daemon_running(pool, &[]) {
        bail!(
            "pool '{pool}' is currently running (control socket {}); use online rename instead",
            sock.display()
        );
    }
    let mut lp = open_pool_in(pool, member_devices, host_config_dir)?;
    require_ok_members_present(&lp, None)?;
    let old_name = lp.meta.array_name.clone();
    if old_name == new_name {
        return Ok(RenamePoolReport {
            old_name,
            new_name: new_name.to_string(),
            array_guid: lp.meta.array_guid,
            seqno: lp.seqno,
        });
    }
    let fanout = fanout_disks(&lp, None, Vec::new())?;
    lp.mirror.set_disks(fanout);
    let target = new_name.to_string();
    let seqno = smol::block_on(lp.mirror.update(|m| {
        m.array_name = target.clone();
    }))
    .map_err(|e| anyhow::anyhow!("commit pool rename: {e}"))?;
    Ok(RenamePoolReport {
        old_name,
        new_name: new_name.to_string(),
        array_guid: lp.meta.array_guid,
        seqno,
    })
}

/// Summary of [`rename_disk_offline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenameDiskReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub old_name: String,
    pub new_name: String,
    pub member_guid: Guid,
    pub seqno: u64,
}

/// OFFLINE `disk rename`: rename a member disk in a stopped pool.
pub fn rename_disk_offline(
    pool: &str,
    disk: &str,
    new_name: &str,
    member_devices: &[PathBuf],
    host_config_dir: Option<&Path>,
) -> Result<RenameDiskReport> {
    crate::storage::pool_lock::validate_safe_name(new_name).context("invalid new disk name")?;
    if let Some(sock) = pool_daemon_running(pool, &[]) {
        bail!(
            "pool '{pool}' is currently running (control socket {}); use online rename instead",
            sock.display()
        );
    }
    let mut lp = open_pool_in(pool, member_devices, host_config_dir)?;
    require_ok_members_present(&lp, None)?;
    let target = lp
        .meta
        .resolve_member_spec(disk)
        .map_err(|e| anyhow::anyhow!(e))?;
    if lp
        .meta
        .members
        .iter()
        .any(|m| m.guid != target.guid && m.name == new_name)
    {
        bail!(
            "member name '{new_name}' is already in use in pool '{}'",
            lp.meta.array_name
        );
    }
    let fanout = fanout_disks(&lp, None, Vec::new())?;
    lp.mirror.set_disks(fanout);
    let mguid = target.guid;
    let new_label = new_name.to_string();
    let seqno = smol::block_on(lp.mirror.update(|m| {
        if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == mguid) {
            mm.name = new_label.clone();
        }
    }))
    .map_err(|e| anyhow::anyhow!("commit disk rename: {e}"))?;
    Ok(RenameDiskReport {
        array_name: lp.meta.array_name,
        array_guid: lp.meta.array_guid,
        old_name: target.name,
        new_name: new_name.to_string(),
        member_guid: mguid,
        seqno,
    })
}

/// Summary of [`recover_pool_offline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoverPoolReport {
    pub array_name: String,
    pub array_guid: Guid,
    pub prev_seqno: u64,
    pub new_seqno: u64,
    pub replicas_synced: usize,
}

/// OFFLINE `pool recover`: 2PC `ConfigMirror` roll-forward / replica resync
/// repair helper. Re-commits the highest valid config across all reachable
/// member Partition 2 replicas and the local host store at `seqno + 1` so torn
/// prepares and lagging mirrors converge cleanly.
pub fn recover_pool_offline(
    pool: &str,
    member_devices: &[PathBuf],
    host_config_dir: Option<&Path>,
) -> Result<RecoverPoolReport> {
    if let Some(sock) = pool_daemon_running(pool, &[]) {
        bail!(
            "pool '{pool}' is currently running (control socket {}); stop it before recovering config",
            sock.display()
        );
    }
    let mut lp = open_pool_in(pool, member_devices, host_config_dir)?;
    let prev_seqno = lp.seqno;
    let fanout = fanout_disks(&lp, None, Vec::new())?;
    let replica_count = fanout.len() + 1;
    lp.mirror.set_disks(fanout);
    let new_seqno = smol::block_on(lp.mirror.update(|_m| {}))
        .map_err(|e| anyhow::anyhow!("commit recovered config mirror: {e}"))?;
    Ok(RecoverPoolReport {
        array_name: lp.meta.array_name,
        array_guid: lp.meta.array_guid,
        prev_seqno,
        new_seqno,
        replicas_synced: replica_count,
    })
}

/// Summary of [`wipe_devices_for_pool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WipeReport {
    pub pool_name: String,
    pub pool_guid: Guid,
    pub wiped_devices: Vec<PathBuf>,
}

/// Erase ferraid Partition 2 metadata (anchor + config headers + intent header)
/// on a single device `path` (data or parity alike) once the caller holds an
/// exclusive lock and has already verified ownership.
pub fn wipe_member_metadata_at(path: &Path) -> Result<bool> {
    use ferraid_core::blockdev::AlignedBuf;
    let file = open_locked_rw(path)?;
    let geo = backing_geometry(&file)?;
    let len = geo.size_bytes;
    let lbs = 1u64 << geo.logical_bs_shift;
    let is_block = file.metadata()?.file_type().is_block_device();
    let mut wiped = false;

    let fdev = FileDev::open(path, true)?;
    let zero_page = AlignedBuf::new(ferraid_core::format::svp::PAGE_SIZE);

    // 1. Direct v2 dedicated Partition 2 anchor on `path` (kernel Partition 2 node).
    if let Ok(Some(anchor)) = smol::block_on(probe_anchor(&fdev))
        && anchor.is_dedicated_partition()
        && let Ok(geom) = geometry_from_anchor(len, &anchor)
    {
        smol::block_on(async {
            fdev.write_at(geom.anchor_off(), &zero_page).await?;
            for slot in 0u8..2 {
                let s = geom.config_slot(&fdev, slot)?;
                s.write_at(0, &zero_page).await?;
            }
            if geom.intent_window_len() >= ferraid_core::format::svp::PAGE_SIZE as u64 {
                fdev.write_at(0, &zero_page).await?;
            }
            fdev.flush().await
        })
        .map_err(|e| anyhow::anyhow!("zero metadata on {}: {e}", path.display()))?;
        wiped = true;
    }

    // 2. Whole-disk GPT containing a `FERRAID_META_TYPE_GUID` Partition 2 (data OR parity).
    if let Some(gpt) = try_read_gpt_any_lbs(&file, len, lbs, is_block) {
        for p2 in gpt.find_by_type(&FERRAID_META_TYPE_GUID_BYTES) {
            let p2_start = p2.start_bytes(gpt.logical_bs);
            let p2_len = p2.len_bytes(gpt.logical_bs);
            if p2_start.saturating_add(p2_len) <= len
                && let Ok(win) = WindowedDev::new(&fdev, p2_start, p2_len)
                && let Ok(Some(anchor)) = smol::block_on(probe_anchor(&win))
                && anchor.is_dedicated_partition()
                && let Ok(geom) = geometry_from_anchor(p2_len, &anchor)
            {
                smol::block_on(async {
                    win.write_at(geom.anchor_off(), &zero_page).await?;
                    for slot in 0u8..2 {
                        let s = geom.config_slot(&win, slot)?;
                        s.write_at(0, &zero_page).await?;
                    }
                    if geom.intent_window_len() >= ferraid_core::format::svp::PAGE_SIZE as u64 {
                        win.write_at(0, &zero_page).await?;
                    }
                    win.flush().await
                })
                .map_err(|e| anyhow::anyhow!("zero GPT P2 metadata on {}: {e}", path.display()))?;
                wiped = true;
            }
        }
    }

    Ok(wiped)
}

/// OFFLINE `disk wipe`: safely erase ferraid metadata anchors/config headers
/// from `devices` after proving exclusive `flock`, no active mounts/holders,
/// stopped pool state, and exact ownership match against `confirm_pool` (pool
/// name or GUID / >=4-char GUID prefix).
pub fn wipe_devices_for_pool(
    devices: &[PathBuf],
    confirm_pool: &str,
    host_config_dir: Option<&Path>,
    run_dir: Option<&Path>,
) -> Result<WipeReport> {
    ensure!(!devices.is_empty(), "at least one device path is required");
    ensure!(
        !confirm_pool.trim().is_empty(),
        "--confirm-pool <pool-or-guid> is required"
    );
    dedup_canonical_devices(devices)?;

    let effective_run_dir = crate::storage::pool_lock::resolve_run_dir(run_dir);
    if let Some(sock) = pool_daemon_running_in(confirm_pool, &effective_run_dir, &[]) {
        bail!(
            "pool '{confirm_pool}' is currently running (control socket {}); stop it before wiping disks",
            sock.display()
        );
    }

    let probe_lock = crate::storage::pool_lock::PoolLockGuard::acquire(None, devices)?;
    for d in devices {
        check_mounts_and_holders(d)
            .with_context(|| format!("mount/holder check on {}", d.display()))?;
    }

    let (_sources, anchored) = inspect_offline_devices(devices, false)?;
    ensure!(
        !anchored.is_empty(),
        "no ferraid metadata anchors found on the specified device(s)"
    );

    let host_base = host_pools_dir(host_config_dir);
    let host_configs = scan_host_configs(&host_base);
    let q_lower = confirm_pool.to_ascii_lowercase();
    let is_hex_prefix =
        confirm_pool.len() >= 4 && confirm_pool.bytes().all(|b| b.is_ascii_hexdigit());

    let mut matched_guid: Option<Guid> = None;
    let mut matched_name: Option<String> = None;

    for rep in &anchored {
        let g = rep.anchor.array_guid;
        let g_hex = g.to_hex();
        let mut pool_name = host_configs
            .iter()
            .find(|(_, env)| env.meta.array_guid == g)
            .map(|(_, env)| env.meta.array_name.clone());
        if pool_name.is_none()
            && let Ok(fdev) = FileDev::open(&rep.path, false)
            && let Ok(win) = WindowedDev::new(&fdev, rep.meta_slice_off, rep.meta_slice_len)
            && let Ok(Some(doc)) = smol::block_on(read_best(&win, &rep.geom, Some(&g)))
        {
            pool_name = Some(doc.meta.array_name);
        }

        let name_matches = pool_name.as_deref() == Some(confirm_pool);
        let guid_matches = g_hex == q_lower || (is_hex_prefix && g_hex.starts_with(&q_lower));
        ensure!(
            name_matches || guid_matches,
            "device {} belongs to pool '{}' (guid {}), which does not match --confirm-pool '{}'",
            rep.path.display(),
            pool_name.as_deref().unwrap_or("<unknown>"),
            g_hex,
            confirm_pool
        );

        if let Some(prev) = matched_guid {
            ensure!(
                prev == g,
                "devices belong to different pools ({} vs {}); wipe one pool at a time",
                prev,
                g
            );
        } else {
            matched_guid = Some(g);
            matched_name = pool_name;
        }
    }

    let pool_guid = matched_guid.expect("anchored is non-empty");
    let pool_name = matched_name.unwrap_or_else(|| confirm_pool.to_string());

    if let Some(sock) = pool_daemon_running_in(&pool_guid.to_hex(), &effective_run_dir, &[]) {
        bail!(
            "pool '{}' ({}) is currently running (control socket {}); stop it before wiping",
            pool_name,
            pool_guid,
            sock.display()
        );
    }

    let _pool_lock = crate::storage::pool_lock::PoolLockGuard::acquire(
        Some(&crate::storage::pool_lock::pool_lock_path(
            &effective_run_dir,
            pool_guid,
        )),
        &[],
    )?;
    drop(probe_lock);

    let mut wiped_devices = Vec::new();
    for d in devices {
        if wipe_member_metadata_at(d)? {
            wiped_devices.push(d.clone());
        }
    }
    ensure!(
        !wiped_devices.is_empty(),
        "no ferraid metadata was erased on any target device"
    );

    Ok(WipeReport {
        pool_name,
        pool_guid,
        wiped_devices,
    })
}

/// True when a daemon is already serving `pool` on any socket in `run_dir`
/// (`<run_dir>/pools/*/meta.json` + `pool.sock`), either conventional socket
/// path, or `extra`.
pub fn pool_daemon_running_in(pool: &str, run_dir: &Path, extra: &[&Path]) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = extra.iter().map(|p| p.to_path_buf()).collect();
    if let Ok(live_entries) = crate::storage::pool_lock::scan_runtime_pools(run_dir) {
        let q_lower = pool.to_ascii_lowercase();
        let is_hex_prefix = pool.len() >= 4 && pool.bytes().all(|b| b.is_ascii_hexdigit());
        for (dir, meta) in live_entries {
            if meta.pool_name == pool
                || meta.pool_guid.eq_ignore_ascii_case(pool)
                || (is_hex_prefix && meta.pool_guid.to_ascii_lowercase().starts_with(&q_lower))
            {
                candidates.push(dir.join(crate::storage::pool_lock::POOL_SOCK_FILENAME));
            }
        }
    }
    candidates.extend(crate::storage::pool_lock::candidate_sockets(pool));
    for sock in candidates {
        if matches!(
            crate::control::ipc::request(&sock, &ferraid_proto::rpc::RpcRequest::Ping),
            Ok(ferraid_proto::rpc::RpcResponse::Pong)
        ) {
            return Some(sock);
        }
    }
    None
}

/// True when a daemon is already serving `pool` on the default runtime dir or
/// either conventional socket path (offline verbs refuse to run then). `extra`
/// sockets are checked too.
pub fn pool_daemon_running(pool: &str, extra: &[&Path]) -> Option<PathBuf> {
    let run_dir = crate::storage::pool_lock::resolve_run_dir(None);
    pool_daemon_running_in(pool, &run_dir, extra)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::gpt::LINUX_FILESYSTEM_TYPE_GUID_BYTES;
    use crate::storage::member_format::open_parity_intent;
    use crate::storage::pool_create::{CreateOptions, format_pool_with_options};
    use ferraid_core::config_store::read_best;
    use ferraid_core::meta::{FsKind, FsSignature};
    use std::fs::OpenOptions;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!("ferraid_admin_{}_{}_{tag}", std::process::id(), id));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn make_disk(path: &Path, len: u64) {
        let f = std::fs::File::create(path).unwrap();
        f.set_len(len).unwrap();
    }

    fn open_p2_window(path: &Path, rw: bool) -> (WindowedDev<FileDev>, MetaGeometry) {
        let f = File::open(path).unwrap();
        let len = f.metadata().unwrap().len();
        let gpt = read_gpt(&f, len, 512).unwrap().expect("GPT present");
        let p2 = gpt
            .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
            .into_iter()
            .next()
            .expect("P2 present");
        let p2_start = p2.start_bytes(512);
        let p2_len = p2.len_bytes(512);
        let dev = FileDev::open(path, rw).unwrap();
        let win = WindowedDev::new(dev, p2_start, p2_len).unwrap();
        let anchor = smol::block_on(probe_anchor(&win)).unwrap().expect("anchor");
        let geom = geometry_from_anchor(p2_len, &anchor).unwrap();
        (win, geom)
    }

    const DISK_LEN: u64 = 20 << 20;
    const GRANULE: u64 = 4096;
    const REGION: u64 = 64 << 10;

    #[test]
    fn remove_parity_marks_remaining_parity_all_dirty() {
        let dir = TmpDir::new("rmparity");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let p0 = dir.join("p0.img");
        let p1 = dir.join("p1.img");
        for p in [&d0, &d1, &p0, &p1] {
            make_disk(p, DISK_LEN);
        }
        let created = format_pool_with_options(
            "tank",
            &[d0.clone(), d1.clone()],
            &[p0.clone(), p1.clone()],
            GRANULE,
            REGION,
            &CreateOptions {
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        // Mark p0 clean first.
        {
            let (p2_win, geom) = open_p2_window(&p0, true);
            let window = geom.intent_window(p2_win).unwrap();
            let intent = smol::block_on(open_parity_intent(
                window,
                created.array_guid.uuid16(),
                None,
            ))
            .unwrap()
            .expect("valid intent");
            let all: Vec<u64> = intent.dirty_regions();
            smol::block_on(intent.clear_dirty(&all)).unwrap();
            smol::block_on(intent.set_clean_shutdown()).unwrap();
            assert!(intent.was_clean_shutdown());
        }

        let rep = remove_disk_with_wipe(
            "tank",
            &[d0.clone(), d1.clone(), p0.clone(), p1.clone()],
            "p1",
            true,
            &RemoveOptions {
                host_config_dir: Some(pools_dir),
                meta_dir: None,
            },
        )
        .unwrap();
        assert_eq!(rep.removed.name, "p1");
        assert!(rep.parity_resync);
        assert_eq!(rep.metadata_mode, MetadataMode::Gpt);

        // Verify p1 Partition 2 anchor was wiped.
        let p1_f = File::open(&p1).unwrap();
        let p1_gpt = read_gpt(&p1_f, DISK_LEN, 512).unwrap().unwrap();
        let p1_p2 = p1_gpt
            .find_by_type(&FERRAID_META_TYPE_GUID_BYTES)
            .into_iter()
            .next()
            .unwrap();
        let p1_win = WindowedDev::new(
            FileDev::open(&p1, false).unwrap(),
            p1_p2.start_bytes(512),
            p1_p2.len_bytes(512),
        )
        .unwrap();
        assert!(smol::block_on(probe_anchor(&p1_win)).unwrap().is_none());

        // Verify remaining parity p0 intent log is ALL-DIRTY.
        let (p2_win, geom) = open_p2_window(&p0, false);
        let window = geom.intent_window(p2_win).unwrap();
        let intent = smol::block_on(open_parity_intent(
            window,
            created.array_guid.uuid16(),
            None,
        ))
        .unwrap()
        .expect("valid intent");
        assert!(!intent.was_clean_shutdown());
        assert_eq!(intent.dirty_regions().len() as u64, created.regions_to_sync);
    }

    #[test]
    fn remove_with_second_absent_failed_data_member_does_not_panic() {
        let dir = TmpDir::new("twofailed");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let d2 = dir.join("d2.img");
        let p0 = dir.join("p0.img");
        let p1 = dir.join("p1.img");
        for p in [&d0, &d1, &d2, &p0, &p1] {
            make_disk(p, DISK_LEN);
        }
        format_pool_with_options(
            "tank",
            &[d0.clone(), d1.clone(), d2.clone()],
            &[p0.clone(), p1.clone()],
            GRANULE,
            REGION,
            &CreateOptions {
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        {
            let mut lp = open_pool_in(
                "tank",
                &[d0.clone(), d1.clone(), d2.clone(), p0.clone(), p1.clone()],
                Some(&pools_dir),
            )
            .unwrap();
            let fanout = fanout_disks(&lp, None, Vec::new()).unwrap();
            lp.mirror.set_disks(fanout);
            smol::block_on(lp.mirror.update(|m| {
                for mm in &mut m.members {
                    if mm.name == "d1" || mm.name == "d2" {
                        mm.state = MemberState::Failed;
                    }
                }
            }))
            .unwrap();
        }

        let rep = remove_disk_with_options(
            "tank",
            &[d0.clone(), p0.clone(), p1.clone()],
            "d1",
            &RemoveOptions {
                host_config_dir: Some(pools_dir.clone()),
                meta_dir: None,
            },
        )
        .unwrap();
        assert_eq!(rep.removed.name, "d1");
        assert!(rep.parity_resync);

        let lp = open_pool_in("tank", &[d0, p0, p1], Some(&pools_dir)).unwrap();
        let names: Vec<&str> = lp.meta.members.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, vec!["d0", "d2", "p0", "p1"]);
    }

    #[test]
    fn open_pool_skips_roll_forward_on_failed_disk() {
        let dir = TmpDir::new("norollfailed");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let p0 = dir.join("p0.img");
        for p in [&d0, &d1, &p0] {
            make_disk(p, DISK_LEN);
        }
        let created = format_pool_with_options(
            "tank",
            &[d0.clone(), d1.clone()],
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        {
            let mut lp = open_pool_in(
                "tank",
                &[d0.clone(), d1.clone(), p0.clone()],
                Some(&pools_dir),
            )
            .unwrap();
            let d1_guid = lp
                .meta
                .members
                .iter()
                .find(|m| m.name == "d1")
                .unwrap()
                .guid;
            let fanout = fanout_disks(&lp, Some(d1_guid), Vec::new()).unwrap();
            lp.mirror.set_disks(fanout);
            let seq = smol::block_on(lp.mirror.update(|m| {
                for mm in &mut m.members {
                    if mm.guid == d1_guid {
                        mm.state = MemberState::Failed;
                    }
                }
            }))
            .unwrap();
            assert_eq!(seq, 2);
        }

        let lp = open_pool_in("tank", &[d0, d1.clone(), p0], Some(&pools_dir)).unwrap();
        assert_eq!(lp.seqno, 2);
        drop(lp);

        let (p2_win, geom) = open_p2_window(&d1, false);
        let doc = smol::block_on(read_best(&p2_win, &geom, Some(&created.array_guid)))
            .unwrap()
            .expect("d1 Partition 2 config still readable");
        assert_eq!(
            doc.seqno, 1,
            "Failed member d1 must NOT be rolled forward during open_pool"
        );
    }

    #[test]
    fn add_data_disks_rejects_duplicate_paths() {
        let dir = TmpDir::new("adddup");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        let d1 = dir.join("d1.img");
        for p in [&d0, &p0, &d1] {
            make_disk(p, DISK_LEN);
        }
        format_pool_with_options(
            "tank",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let opts = AddOptions {
            host_config_dir: Some(pools_dir),
            ..Default::default()
        };
        let err = add_data_disks_with_options(
            "tank",
            &[d0.clone(), p0.clone()],
            &[d1.clone(), d1],
            &opts,
        )
        .err()
        .expect("duplicate new_data must fail");
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );

        let err = add_data_disks_with_options(
            "tank",
            &[d0.clone(), p0],
            std::slice::from_ref(&d0),
            &opts,
        )
        .err()
        .expect("existing member as new_data must fail");
        assert!(
            format!("{err:#}").contains("duplicate device"),
            "got: {err:#}"
        );
    }

    #[test]
    fn import_pool_recovers_from_data_only_and_handles_assume_clean() {
        let dir = TmpDir::new("import_modes");
        let orig_host = dir.join("orig_host");
        let new_host_default = dir.join("new_host_default");
        let new_host_clean = dir.join("new_host_clean");
        let data_only_host = dir.join("data_only_host");
        let mirror_dir = dir.join("mirror_target");
        std::fs::create_dir_all(&mirror_dir).unwrap();

        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        make_disk(&d0, DISK_LEN);
        make_disk(&p0, DISK_LEN);

        let created = format_pool_with_options(
            "nomad",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(orig_host),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(
            classify_pool_locality(created.array_guid, &new_host_clean),
            PoolLocality::Foreign
        );
        assert!(open_pool_in("nomad", &[d0.clone(), p0.clone()], Some(&new_host_clean)).is_err());

        // 1. Import with `--trust-existing-parity` onto `new_host_clean`.
        let rep_clean = import_pool(
            "nomad",
            &[d0.clone(), p0.clone()],
            true,
            Some(&new_host_clean),
            std::slice::from_ref(&mirror_dir),
        )
        .unwrap();
        assert_eq!(rep_clean.array_name, "nomad");
        assert_eq!(rep_clean.array_guid, created.array_guid);
        assert!(rep_clean.was_foreign);
        assert!(rep_clean.assumed_clean);
        assert_eq!(rep_clean.epochs_bumped, 0);
        assert_eq!(rep_clean.seqno, 2);
        let env_clean =
            crate::storage::host_config::read_verified_config_file(&rep_clean.config_path).unwrap();
        assert_eq!(env_clean.meta.members[1].parity_epoch, 0);
        assert!(
            crate::storage::host_config::read_verified_config_file(
                &mirror_dir
                    .join(created.array_guid.to_hex())
                    .join("config.json")
            )
            .is_some()
        );

        // 2. Default import onto `new_host_default`: bumps parity_epoch 0 -> 1.
        let rep_def = import_pool(
            "nomad",
            &[d0.clone(), p0],
            false,
            Some(&new_host_default),
            &[],
        )
        .unwrap();
        assert_eq!(rep_def.epochs_bumped, 1);
        assert_eq!(rep_def.seqno, 3);
        let env_def =
            crate::storage::host_config::read_verified_config_file(&rep_def.config_path).unwrap();
        assert_eq!(env_def.meta.members[1].parity_epoch, 1);

        // 3. Import from DATA DISK ALONE (parity lost + no host config)!
        let rep_data = import_pool(
            "nomad",
            std::slice::from_ref(&d0),
            false,
            Some(&data_only_host),
            &[],
        )
        .unwrap();
        assert_eq!(rep_data.array_guid, created.array_guid);
        assert_eq!(rep_data.epochs_bumped, 1);
        assert_eq!(rep_data.seqno, 4);
    }

    #[test]
    fn rebind_disks_updates_identity_and_rejects_undersized_target() {
        let dir = TmpDir::new("rebind_test");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        let d0_moved = dir.join("d0_moved.img");
        let d0_tiny = dir.join("d0_tiny.img");
        let disk_len = 2u64 << 20;
        make_disk(&d0, disk_len);
        make_disk(&p0, disk_len);
        make_disk(&d0_moved, disk_len);
        make_disk(&d0_tiny, 512 << 10);

        let uuid_raw = [0x22u8; 16];
        {
            let f = OpenOptions::new().write(true).open(&d0_moved).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
            f.write_all_at(&uuid_raw, 32).unwrap();
            f.sync_data().unwrap();
        }

        format_pool_with_options(
            "extrebind",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::External,
                data_init: DataInitMode::Raw,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let err = rebind_disks(
            "extrebind",
            &[("d0".into(), d0_tiny)],
            Some(&pools_dir),
            false,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("too small"), "got: {err:#}");

        let rep = rebind_disks(
            "extrebind",
            &[("d0".into(), d0_moved.clone())],
            Some(&pools_dir),
            false,
        )
        .unwrap();
        assert_eq!(rep.seqno, 2);
        assert_eq!(rep.rebound.len(), 1);
        assert_eq!(rep.rebound[0].0, "d0");

        let lp = open_pool_in("extrebind", &[d0_moved, p0], Some(&pools_dir)).unwrap();
        let d0_id = lp.meta.members[0].identity.as_ref().unwrap();
        assert_eq!(
            d0_id.fs_sig,
            Some(FsSignature {
                kind: FsKind::Xfs,
                uuid: "22222222-2222-2222-2222-222222222222".into(),
            })
        );
    }

    #[test]
    fn refresh_identity_accepts_reformatted_fs_sig_and_commits_external() {
        let dir = TmpDir::new("refresh_id");
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        let disk_len = 4u64 << 20;
        make_disk(&d0, disk_len);
        make_disk(&p0, disk_len);

        // Give d0 a pre-existing GPT Partition 1 (External mode never modifies it).
        let p1_start = {
            let f = OpenOptions::new().read(true).write(true).open(&d0).unwrap();
            let spec = GptPartitionSpec {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: (1u64 << 20) / 512,
                last_lba: ((3u64 << 20) / 512) - 1,
                attributes: 0,
                name: "ext-d0".into(),
            };
            let dg = generate_gpt_uuid().unwrap();
            let tbl = write_gpt_layout(&f, disk_len, 512, dg, &[spec]).unwrap();
            tbl.partition(1).unwrap().start_bytes(512)
        };

        format_pool_with_options(
            "refpool",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::External,
                data_init: DataInitMode::Adopt,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        // Format XFS #1 inside d0's GPT Partition 1, then refresh-id (commits seqno 2).
        {
            let f = OpenOptions::new().write(true).open(&d0).unwrap();
            f.write_all_at(b"XFSB", p1_start).unwrap();
            f.write_all_at(&[0xAA; 16], p1_start + 32).unwrap();
            f.sync_data().unwrap();
        }
        let r1 = refresh_identity("refpool", &[d0.clone(), p0.clone()], Some(&pools_dir)).unwrap();
        assert!(r1.committed);
        assert_eq!(r1.seqno, 2);
        assert_eq!(r1.refreshed[0].0, "d0");

        // Reformat XFS #2 (different UUID -> Tier 2b): strict open refuses, refresh-id accepts!
        {
            let f = OpenOptions::new().write(true).open(&d0).unwrap();
            f.write_all_at(&[0xBB; 16], p1_start + 32).unwrap();
            f.sync_data().unwrap();
        }
        assert!(open_pool_in("refpool", &[d0.clone(), p0.clone()], Some(&pools_dir)).is_err());
        let r2 = refresh_identity("refpool", &[d0.clone(), p0.clone()], Some(&pools_dir)).unwrap();
        assert!(r2.committed);
        assert_eq!(r2.seqno, 3);
        assert_eq!(r2.refreshed[0].2, BindTier::Tier2bAcceptedFsChange);

        let lp = open_pool_in("refpool", &[d0, p0], Some(&pools_dir)).unwrap();
        assert_eq!(
            lp.meta.members[0].identity.as_ref().unwrap().fs_sig,
            Some(FsSignature {
                kind: FsKind::Xfs,
                uuid: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb".into(),
            })
        );
    }

    #[test]
    fn gpt_add_joins_p2_to_config_mirror_and_external_remove_cleans_intent() {
        let dir = TmpDir::new("v2_add_rm");
        let pools_dir = dir.join("pools");

        // 1. GPT `--keep-existing-data` add of d1: appends Partition 2 and joins ConfigMirror!
        let d0 = dir.join("gpt_d0.img");
        let d1 = dir.join("gpt_d1.img");
        let p0 = dir.join("gpt_p0.img");
        for p in [&d0, &d1, &p0] {
            make_disk(p, DISK_LEN);
        }
        // Give d1 a 2 MiB Partition 1 + XFS magic with 17 MiB free tail space.
        {
            let f = OpenOptions::new().read(true).write(true).open(&d1).unwrap();
            let spec = GptPartitionSpec {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: (1u64 << 20) / 512,
                last_lba: ((3u64 << 20) / 512) - 1,
                attributes: 0,
                name: "adopted-d1".into(),
            };
            let dg = generate_gpt_uuid().unwrap();
            let tbl = write_gpt_layout(&f, DISK_LEN, 512, dg, &[spec]).unwrap();
            let p1_start = tbl.partition(1).unwrap().start_bytes(512);
            f.write_all_at(b"XFSB", p1_start).unwrap();
            f.write_all_at(&[0x55; 16], p1_start + 32).unwrap();
            f.sync_data().unwrap();
        }
        let created = format_pool_with_options(
            "gptgrow",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let add_rep = add_data_disks_with_options(
            "gptgrow",
            &[d0, p0],
            std::slice::from_ref(&d1),
            &AddOptions {
                data_init: DataInitMode::Adopt,
                force: false,
                host_config_dir: Some(pools_dir.clone()),
                meta_dir: None,
            },
        )
        .unwrap();
        assert_eq!(add_rep.seqno, 2);
        assert_eq!(add_rep.parity_marked, 1);
        assert_eq!(add_rep.added[0].0, "d1");

        // Verify d1 now carries Partition 2 with v2 Data Anchor AND seqno 2 config!
        let (d1_p2, d1_geom) = open_p2_window(&d1, false);
        let doc = smol::block_on(read_best(&d1_p2, &d1_geom, Some(&created.array_guid)))
            .unwrap()
            .expect("d1 Partition 2 must carry committed config");
        assert_eq!(doc.seqno, 2);
        assert_eq!(doc.meta.members.len(), 3);

        // 2. External P=2 -> remove p1 cleans up obsolete `intent_p1.img`.
        let od0 = dir.join("ext_d0.img");
        let op0 = dir.join("ext_p0.img");
        let op1 = dir.join("ext_p1.img");
        for p in [&od0, &op0, &op1] {
            make_disk(p, 2u64 << 20);
        }
        let ext_created = format_pool_with_options(
            "extrm",
            std::slice::from_ref(&od0),
            &[op0.clone(), op1.clone()],
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::External,
                data_init: DataInitMode::Raw,
                host_config_dir: Some(pools_dir.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let pool_dir = pools_dir.join(ext_created.array_guid.to_hex());
        assert!(external_intent_path(&pool_dir, 0).is_file());
        assert!(external_intent_path(&pool_dir, 1).is_file());

        let rm_rep = remove_disk_with_options(
            "extrm",
            &[od0, op0, op1],
            "p1",
            &RemoveOptions {
                host_config_dir: Some(pools_dir),
                meta_dir: None,
            },
        )
        .unwrap();
        assert_eq!(rm_rep.removed.name, "p1");
        assert_eq!(rm_rep.metadata_mode, MetadataMode::External);
        assert!(external_intent_path(&pool_dir, 0).is_file());
        assert!(!external_intent_path(&pool_dir, 1).exists());
    }

    #[test]
    fn gpt_import_boot_resync_semantics() {
        let dir = TmpDir::new("gpt_import_boot");
        let orig_host = dir.join("orig_host");
        let clean_host = dir.join("clean_host");
        let fenced_host = dir.join("fenced_host");
        let d0 = dir.join("d0.img");
        let p0 = dir.join("p0.img");
        make_disk(&d0, DISK_LEN);
        make_disk(&p0, DISK_LEN);

        let created = format_pool_with_options(
            "traveler",
            std::slice::from_ref(&d0),
            std::slice::from_ref(&p0),
            GRANULE,
            REGION,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(orig_host.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        // Boot once on orig_host and settle cleanly so p0's IntentLog is CLEAN at epoch 0.
        {
            let boot = crate::datapath::coordinator::spawn_with_options(
                vec![d0.clone(), p0.clone()],
                crate::datapath::coordinator::StartOptions {
                    host_config_dir: Some(orig_host),
                    ..Default::default()
                },
            )
            .unwrap();
            let o = boot.waiter.wait().unwrap();
            assert!(!o.was_clean);
            boot.handle.settle().unwrap();
            boot.handle.shutdown();
            boot.join.join().unwrap().unwrap();
        }

        // Import with `--trust-existing-parity` onto `clean_host`: next boot is CLEAN.
        let rep_clean = import_pool(
            "traveler",
            &[d0.clone(), p0.clone()],
            true,
            Some(&clean_host),
            &[],
        )
        .unwrap();
        assert_eq!(rep_clean.epochs_bumped, 0);
        {
            let boot = crate::datapath::coordinator::spawn_with_options(
                vec![d0.clone(), p0.clone()],
                crate::datapath::coordinator::StartOptions {
                    host_config_dir: Some(clean_host),
                    ..Default::default()
                },
            )
            .unwrap();
            let o = boot.waiter.wait().unwrap();
            assert!(o.was_clean);
            assert_eq!(o.recovered_regions, 0);
            boot.handle.settle().unwrap();
            boot.handle.shutdown();
            boot.join.join().unwrap().unwrap();
        }

        // Default import onto `fenced_host`: bumps parity_epoch 0 -> 1 -> FULL resync.
        let rep_fenced = import_pool(
            "traveler",
            &[d0.clone(), p0.clone()],
            false,
            Some(&fenced_host),
            &[],
        )
        .unwrap();
        assert_eq!(rep_fenced.epochs_bumped, 1);
        {
            let boot = crate::datapath::coordinator::spawn_with_options(
                vec![d0, p0],
                crate::datapath::coordinator::StartOptions {
                    host_config_dir: Some(fenced_host),
                    ..Default::default()
                },
            )
            .unwrap();
            let o = boot.waiter.wait().unwrap();
            assert!(!o.was_clean && o.recovered_regions == created.regions_to_sync);
            boot.handle.settle().unwrap();
            boot.handle.shutdown();
            boot.join.join().unwrap().unwrap();
        }
    }
}
