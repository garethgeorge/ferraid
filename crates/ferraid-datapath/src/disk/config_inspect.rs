//! Lockless read-only resolution and inspection of A/B
//! [`ferraid_core::format::config_page::DecodedConfigPage`] replicas across equal
//! host `config.img` directories, raw partitions, and auto-sliced GPT Partition 2
//! containers.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use ferraid_core::format::config_page::{ConfigInspectReport, inspect_config_device};
use ferraid_core::meta::Guid;
use serde::Serialize;

use crate::disk::assemble::{MissingMember, find_missing_active_members_in_selected};
use crate::disk::device::open_inspect_backing;
use crate::disk::host_config::{CONFIG_IMG_FILENAME, find_raw_host_config_imgs, host_config_path};
use crate::disk::probe::{ScanConfig, probe_one_path};
use crate::disk::select::{PoolSelectError, SelectPoolOptions, select_pool};

/// Kind of `1 MiB` (`512 KiB` A/B slot) config container discovered for inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigReplicaKind {
    ConfigImg,
    GptMetaPartition,
    PartitionOrRaw,
}

impl ConfigReplicaKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ConfigImg => "config_img",
            Self::GptMetaPartition => "gpt_meta_partition",
            Self::PartitionOrRaw => "partition_or_raw",
        }
    }
}

/// Resolved location of one inspectable A/B `ConfigPage` replica.
#[derive(Debug, Clone)]
pub struct ConfigReplicaLocation {
    pub path: PathBuf,
    pub kind: ConfigReplicaKind,
    pub disk_guid: Option<String>,
    pub part_uuid: Option<Guid>,
    pub slice_offset: Option<u64>,
    pub slice_len: Option<u64>,
}

impl ConfigReplicaLocation {
    pub fn config_img(path: PathBuf) -> Self {
        Self {
            path,
            kind: ConfigReplicaKind::ConfigImg,
            disk_guid: None,
            part_uuid: None,
            slice_offset: None,
            slice_len: None,
        }
    }
}

fn is_path_shaped(target: &str) -> bool {
    target.contains('/')
        || target == "."
        || target == ".."
        || target.ends_with(".img")
        || target == CONFIG_IMG_FILENAME
}

fn classify_direct_replica_kind(path: &Path, is_block: bool) -> ConfigReplicaKind {
    let is_cfg_img = !is_block
        && path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == CONFIG_IMG_FILENAME);
    if is_cfg_img {
        ConfigReplicaKind::ConfigImg
    } else {
        ConfigReplicaKind::PartitionOrRaw
    }
}

fn resolve_direct_path(path: &Path) -> Result<Vec<ConfigReplicaLocation>> {
    if path.is_dir() {
        let cfg = host_config_path(path);
        if !cfg.is_file() {
            bail!(
                "directory '{}' does not contain {}",
                path.display(),
                CONFIG_IMG_FILENAME
            );
        }
        return Ok(vec![ConfigReplicaLocation::config_img(cfg)]);
    }

    // Reuse `probe_one_path` so whole-disk GPT slicing, regular files, and
    // kernel partition nodes share a single lockless probing implementation.
    let Some(disk) = probe_one_path(path, false)? else {
        let kind = classify_direct_replica_kind(path, false);
        return Ok(vec![ConfigReplicaLocation {
            path: path.to_path_buf(),
            kind,
            disk_guid: None,
            part_uuid: None,
            slice_offset: None,
            slice_len: None,
        }]);
    };
    if let Some(ref disk_guid) = disk.disk_guid {
        if disk.config_slices.is_empty() {
            bail!(
                "disk '{}' has a UEFI GPT partition table (disk GUID {disk_guid}) \
                 but no ferraid config partition (FERRAID_META_TYPE_GUID)",
                path.display()
            );
        }
        return Ok(disk
            .config_slices
            .into_iter()
            .map(|s| ConfigReplicaLocation {
                path: path.to_path_buf(),
                kind: ConfigReplicaKind::GptMetaPartition,
                disk_guid: s.disk_guid.or_else(|| Some(disk_guid.clone())),
                part_uuid: s.part_uuid.map(|u| u.as_guid()),
                slice_offset: Some(s.slice_off),
                slice_len: Some(s.slice_len),
            })
            .collect());
    }

    // Otherwise treat directly as raw `config.img` or a kernel Partition 2 block node.
    let kind = classify_direct_replica_kind(path, disk.is_block);
    Ok(vec![ConfigReplicaLocation {
        path: path.to_path_buf(),
        kind,
        disk_guid: None,
        part_uuid: None,
        slice_offset: None,
        slice_len: None,
    }])
}

/// Result of [`resolve_config_replica_locations`]: all discovered inspectable
/// replica locations plus any missing `MemberState::Ok` pool members (empty for
/// direct file/device targets).
#[derive(Debug, Clone)]
pub struct ResolvedConfigReplicas {
    pub locations: Vec<ConfigReplicaLocation>,
    pub pool_name: Option<String>,
    pub missing_members: Vec<MissingMember>,
}

/// Resolve `target` (either a filesystem/device path or a pool name/GUID
/// selector) into deduplicated, locklessly inspectable [`ConfigReplicaLocation`]s
/// plus any missing `MemberState::Ok` pool members.
///
/// For pool selectors, scans `/sys/block` UNION `scan.extra_dirs`, ordering the
/// existing host `config.img` replica first followed by on-disk Partition 2
/// replicas.
pub fn resolve_config_replica_locations(
    target: &str,
    scan: &ScanConfig,
    host_config_dir: Option<&Path>,
) -> Result<ResolvedConfigReplicas> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        bail!("inspect-config target must not be empty");
    }

    let direct = Path::new(trimmed);
    if is_path_shaped(trimmed) && direct.exists() {
        return Ok(ResolvedConfigReplicas {
            locations: resolve_direct_path(direct)?,
            pool_name: None,
            missing_members: Vec::new(),
        });
    }

    let selected = select_pool(
        trimmed,
        &SelectPoolOptions {
            host_config_dir: host_config_dir.map(Path::to_path_buf),
            include_host_configs: true,
            scan: scan.clone(),
        },
    );

    match selected {
        Ok(found) => {
            let mut locs = Vec::new();
            let mut seen: BTreeSet<(PathBuf, Option<u64>)> = BTreeSet::new();
            let mut push_unique = |loc: ConfigReplicaLocation| {
                let canon = std::fs::canonicalize(&loc.path).unwrap_or_else(|_| loc.path.clone());
                if seen.insert((canon, loc.slice_offset)) {
                    locs.push(loc);
                }
            };

            let missing_members =
                find_missing_active_members_in_selected(&found, &found.best_meta, scan, true);

            // Host `config.img` replica first, then on-disk replicas.
            if let Some(p) = found.host_config_path
                && p.is_file()
            {
                push_unique(ConfigReplicaLocation::config_img(p));
            }

            for rep in found.disk_config_slices {
                let whole = rep.is_whole_container();
                push_unique(ConfigReplicaLocation {
                    path: rep.path,
                    kind: if whole {
                        ConfigReplicaKind::PartitionOrRaw
                    } else {
                        ConfigReplicaKind::GptMetaPartition
                    },
                    disk_guid: rep.disk_guid,
                    part_uuid: rep.part_uuid.map(|u| u.as_guid()),
                    slice_offset: (!whole).then_some(rep.slice_off),
                    slice_len: (!whole).then_some(rep.slice_len),
                });
            }

            if locs.is_empty() {
                bail!("no config replicas or config.img found matching '{trimmed}'");
            }

            Ok(ResolvedConfigReplicas {
                locations: locs,
                pool_name: Some(found.best_meta.array_name.to_string()),
                missing_members,
            })
        }
        Err(e)
            if e.downcast_ref::<PoolSelectError>()
                .is_some_and(|pe| matches!(pe, PoolSelectError::NotFound(_))) =>
        {
            let raw = find_raw_host_config_imgs(host_config_dir, trimmed);
            if raw.is_empty() {
                bail!("no config replicas or config.img found matching '{trimmed}'");
            }
            Ok(ResolvedConfigReplicas {
                locations: raw
                    .into_iter()
                    .map(ConfigReplicaLocation::config_img)
                    .collect(),
                pool_name: None,
                missing_members: Vec::new(),
            })
        }
        Err(e) => Err(e),
    }
}

/// Strictly lockless read-only inspection of one [`ConfigReplicaLocation`].
/// Never acquires `LOCK_EX` so it succeeds safely against a live daemon.
pub fn inspect_config_location(loc: &ConfigReplicaLocation) -> Result<ConfigInspectReport> {
    let fdev = open_inspect_backing(&loc.path)
        .with_context(|| format!("open {} read-only", loc.path.display()))?
        .into_file_dev()?;
    match (loc.slice_offset, loc.slice_len) {
        (Some(off), Some(len)) => {
            let sliced = fdev.slice(off, len).with_context(|| {
                format!(
                    "slice {} [{off}..{}) for Partition 2 inspection",
                    loc.path.display(),
                    off.saturating_add(len)
                )
            })?;
            smol::block_on(inspect_config_device(&sliced))
        }
        _ => smol::block_on(inspect_config_device(&fdev)),
    }
    .with_context(|| format!("inspect config pages at {}", loc.path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::format::config_page::{CONFIG_MIN_BYTES, SlotInspectStatus};
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta,
        MemberState, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};

    use crate::disk::host_config::create_or_ensure_config_img;
    use crate::test_support::tempdir;

    fn guid(seed: u8) -> Guid {
        let mut b = [0u8; 16];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = seed.wrapping_mul(37).wrapping_add(i as u8);
        }
        Guid(b)
    }

    fn make_meta(pool_guid: Guid, pool_name: &str) -> ArrayMeta {
        ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::Host,
            array_guid: PoolGuid::try_from(pool_guid).unwrap(),
            array_name: PoolName::new(pool_name).unwrap(),
            region_size: 1 << 20,
            io_align: DEFAULT_IO_ALIGN,
            members: vec![
                MemberMeta::new_data(
                    ferraid_core::meta::PayloadPartUuid::try_from(guid(10)).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    16 << 20,
                    None,
                ),
                MemberMeta::new_parity(
                    ferraid_core::meta::PayloadPartUuid::try_from(guid(20)).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    16 << 20,
                    0,
                    None,
                    None,
                ),
            ],
        }
    }

    #[test]
    fn resolve_discovers_host_config_dir() {
        let tmp = tempdir();
        let host_dir = tmp.path().join("pools");
        let pool_guid = guid(5);

        let cfg = host_config_path(&host_dir.join(pool_guid.to_hex()));
        create_or_ensure_config_img(&cfg).unwrap();

        let meta = make_meta(pool_guid, "host-pool");
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&cfg, true).unwrap(), ReplicaId::Host(0))],
            meta,
        ))
        .unwrap();

        let resolved =
            resolve_config_replica_locations("host-pool", &ScanConfig::empty(), Some(&host_dir))
                .unwrap();
        let locs = resolved.locations;
        assert_eq!(locs.len(), 1);
        assert_eq!(locs[0].path, cfg);
        assert_eq!(locs[0].kind, ConfigReplicaKind::ConfigImg);
        assert_eq!(resolved.missing_members.len(), 2);

        let rep = inspect_config_location(&locs[0]).unwrap();
        assert!(matches!(rep.slots[0], SlotInspectStatus::Valid(_)));
    }

    #[test]
    fn corrupt_host_config_img_falls_back_by_guid_prefix_and_reports_mismatch() {
        let tmp = tempdir();
        let pools_base = tmp.path().join("pools");
        let pool_guid = Guid([
            0xca, 0xfe, 0xba, 0xbe, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a,
            0x0b, 0x0c,
        ]);
        let cfg = host_config_path(&pools_base.join(pool_guid.to_hex()));
        create_or_ensure_config_img(&cfg).unwrap();
        fs::write(&cfg, vec![0xAAu8; CONFIG_MIN_BYTES as usize]).unwrap();

        let locs =
            resolve_config_replica_locations("cafebabe", &ScanConfig::empty(), Some(&pools_base))
                .unwrap()
                .locations;
        assert_eq!(locs.len(), 1);
        assert_eq!(locs[0].path, cfg);
        assert_eq!(locs[0].kind, ConfigReplicaKind::ConfigImg);

        let rep = inspect_config_location(&locs[0]).unwrap();
        assert_eq!(rep.active_slot, None);
        assert!(matches!(rep.slots[0], SlotInspectStatus::Invalid { .. }));
        assert!(matches!(rep.slots[1], SlotInspectStatus::Invalid { .. }));
    }

    #[test]
    fn inspect_config_location_is_lockless_while_file_dev_lock_held() {
        let tmp = tempdir();
        let pools_base = tmp.path().join("pools");
        let pool_guid = guid(42);
        let cfg = host_config_path(&pools_base.join(pool_guid.to_hex()));
        create_or_ensure_config_img(&cfg).unwrap();

        let locked = FileDev::open_locked(&cfg).unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(locked.clone(), ReplicaId::Host(0))],
            make_meta(pool_guid, "locked-pool"),
        ))
        .unwrap();

        // Keep exclusive lock alive while running lockless resolution + inspection.
        let locs = resolve_config_replica_locations(
            cfg.to_str().unwrap(),
            &ScanConfig::empty(),
            Some(&pools_base),
        )
        .unwrap()
        .locations;
        assert_eq!(locs.len(), 1);
        let rep = inspect_config_location(&locs[0]).unwrap();
        assert!(rep.active_slot.is_some());
        assert!(matches!(
            rep.slots[rep.active_slot.unwrap()],
            SlotInspectStatus::Valid(ref d) if d.meta.array_name == "locked-pool"
        ));
        drop(locked);
    }

    #[test]
    fn bare_local_directory_does_not_hijack_pool_name_and_block_not_config_img() {
        assert!(!is_path_shaped("tank"));
        assert!(is_path_shaped("./tank"));
        assert!(is_path_shaped("../tank"));
        assert!(is_path_shaped("/dev/sda"));
        assert!(is_path_shaped("dir/file"));
        assert!(is_path_shaped("."));
        assert!(is_path_shaped(".."));
        assert!(is_path_shaped("disk.img"));
        assert!(is_path_shaped("config.img"));

        assert_eq!(
            classify_direct_replica_kind(Path::new("/dev/sdb2"), true),
            ConfigReplicaKind::PartitionOrRaw
        );
        assert_eq!(
            classify_direct_replica_kind(Path::new("/dev/config.img"), true),
            ConfigReplicaKind::PartitionOrRaw
        );
        assert_eq!(
            classify_direct_replica_kind(Path::new("/tmp/config.img"), false),
            ConfigReplicaKind::ConfigImg
        );
        assert_eq!(
            classify_direct_replica_kind(Path::new("/tmp/raw.bin"), false),
            ConfigReplicaKind::PartitionOrRaw
        );

        let local_dir_name = ["src", "crates"]
            .into_iter()
            .find(|name| Path::new(name).is_dir())
            .expect("expected existing bare directory in cwd");
        let tmp = tempdir();
        let pools_base = tmp.path().join("pools");
        let pool_guid = guid(77);
        let cfg = host_config_path(&pools_base.join(pool_guid.to_hex()));
        create_or_ensure_config_img(&cfg).unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&cfg, true).unwrap(), ReplicaId::Host(0))],
            make_meta(pool_guid, local_dir_name),
        ))
        .unwrap();

        let locs = resolve_config_replica_locations(
            local_dir_name,
            &ScanConfig::empty(),
            Some(&pools_base),
        )
        .unwrap()
        .locations;
        assert_eq!(locs.len(), 1);
        assert_eq!(locs[0].path, cfg);
        assert_eq!(locs[0].kind, ConfigReplicaKind::ConfigImg);
    }

    #[test]
    fn gpt_meta_partition_in_non_slot_2_reports_gpt_meta_partition_kind() {
        use crate::disk::gpt::{
            EFI_SYSTEM_TYPE_GUID_BYTES, GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES,
            generate_gpt_uuid, write_gpt_layout,
        };
        use crate::test_support::make_sparse;
        use std::fs::OpenOptions;

        let tmp = tempdir();
        let disk_path = tmp.path().join("non_slot2_meta.img");
        let dev_len = 16u64 << 20;
        let lbs = 512u64;
        make_sparse(&disk_path, dev_len);

        let esp_uuid = generate_gpt_uuid().unwrap();
        let data_uuid = generate_gpt_uuid().unwrap();
        let meta_uuid = generate_gpt_uuid().unwrap();
        let specs = vec![
            GptPartition {
                part_num: 1,
                type_guid: EFI_SYSTEM_TYPE_GUID_BYTES,
                part_uuid: esp_uuid,
                first_lba: (1 << 20) / lbs,
                last_lba: (2 << 20) / lbs - 1,
                attributes: 0,
                name: "esp".into(),
            },
            GptPartition {
                part_num: 3,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: data_uuid,
                first_lba: (2 << 20) / lbs,
                last_lba: (10 << 20) / lbs - 1,
                attributes: 0,
                name: "data".into(),
            },
            GptPartition {
                part_num: 4,
                type_guid: crate::disk::gpt::FERRAID_META_TYPE_GUID_BYTES,
                part_uuid: meta_uuid,
                first_lba: (10 << 20) / lbs,
                last_lba: (11 << 20) / lbs - 1,
                attributes: 0,
                name: "ferraid-meta-slot4".into(),
            },
        ];
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&disk_path)
            .unwrap();
        let tbl = write_gpt_layout(&f, dev_len, lbs, generate_gpt_uuid().unwrap(), &specs).unwrap();
        let meta_part = tbl
            .find_unique_by_type(&crate::disk::gpt::FERRAID_META_TYPE_GUID_BYTES)
            .unwrap();
        let meta_pu = meta_part.meta_part_uuid().unwrap();
        let slice = FileDev::from_file(f)
            .unwrap()
            .slice(meta_part.start_bytes(lbs), meta_part.len_bytes(lbs))
            .unwrap();
        let pool_guid = guid(88);
        smol::block_on(ConfigMirror::format(
            vec![(slice, ReplicaId::Disk(meta_pu))],
            make_meta(pool_guid, "slot4-pool"),
        ))
        .unwrap();

        let locs = resolve_config_replica_locations(
            disk_path.to_str().unwrap(),
            &ScanConfig::empty(),
            None,
        )
        .unwrap()
        .locations;
        assert_eq!(locs.len(), 1);
        assert_eq!(locs[0].kind, ConfigReplicaKind::GptMetaPartition);
        assert_eq!(locs[0].kind.as_str(), "gpt_meta_partition");
        assert_eq!(
            serde_json::to_string(&locs[0].kind).unwrap(),
            "\"gpt_meta_partition\""
        );
        assert_eq!(locs[0].part_uuid, Some(meta_pu.as_guid()));

        let rep = inspect_config_location(&locs[0]).unwrap();
        assert!(matches!(
            rep.slots[rep.active_slot.unwrap()],
            SlotInspectStatus::Valid(ref d) if d.meta.array_name == "slot4-pool"
        ));
    }

    #[test]
    fn resolve_direct_path_handles_directory_with_and_without_config_img() {
        let tmp = tempdir();
        let empty_dir = tmp.path().join("empty");
        fs::create_dir(&empty_dir).unwrap();
        let err = resolve_direct_path(&empty_dir).unwrap_err();
        assert!(
            format!("{err:#}").contains("does not contain config.img"),
            "unexpected error: {err:#}"
        );

        let with_cfg = tmp.path().join("with-cfg");
        let cfg_path = host_config_path(&with_cfg);
        create_or_ensure_config_img(&cfg_path).unwrap();
        let locs = resolve_direct_path(&with_cfg).unwrap();
        assert_eq!(locs.len(), 1);
        assert_eq!(locs[0].path, cfg_path);
        assert_eq!(locs[0].kind, ConfigReplicaKind::ConfigImg);
    }

    #[test]
    fn resolve_config_replica_locations_rejects_empty_gpt_without_meta_not_found_and_ambiguous() {
        use crate::disk::gpt::{
            GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES, generate_gpt_uuid, write_gpt_layout,
        };
        use crate::test_support::make_sparse;
        use std::fs::OpenOptions;

        // 1. ConfigReplicaKind::as_str covers all variants.
        assert_eq!(ConfigReplicaKind::ConfigImg.as_str(), "config_img");
        assert_eq!(
            ConfigReplicaKind::GptMetaPartition.as_str(),
            "gpt_meta_partition"
        );
        assert_eq!(
            ConfigReplicaKind::PartitionOrRaw.as_str(),
            "partition_or_raw"
        );

        // 2. Empty / whitespace target rejected.
        let err = resolve_config_replica_locations("   ", &ScanConfig::empty(), None).unwrap_err();
        assert!(
            format!("{err:#}").contains("must not be empty"),
            "got: {err:#}"
        );

        // 3. Direct UEFI GPT disk with NO FERRAID_META_TYPE_GUID partition rejected.
        let tmp = tempdir();
        let gpt_no_meta = tmp.path().join("no_meta.img");
        let dev_len = 8u64 << 20;
        let lbs = 512u64;
        make_sparse(&gpt_no_meta, dev_len);
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&gpt_no_meta)
            .unwrap();
        write_gpt_layout(
            &f,
            dev_len,
            lbs,
            generate_gpt_uuid().unwrap(),
            &[GptPartition {
                part_num: 1,
                type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
                part_uuid: generate_gpt_uuid().unwrap(),
                first_lba: (1 << 20) / lbs,
                last_lba: (4 << 20) / lbs - 1,
                attributes: 0,
                name: "plain-linux".into(),
            }],
        )
        .unwrap();
        drop(f);
        let err = resolve_config_replica_locations(
            gpt_no_meta.to_str().unwrap(),
            &ScanConfig::empty(),
            None,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("no ferraid config partition"),
            "got: {err:#}"
        );

        // 4. Direct raw non-GPT file resolves as PartitionOrRaw.
        let raw_path = tmp.path().join("raw.img");
        make_sparse(&raw_path, CONFIG_MIN_BYTES);
        let raw_locs = resolve_config_replica_locations(
            raw_path.to_str().unwrap(),
            &ScanConfig::empty(),
            None,
        )
        .unwrap()
        .locations;
        assert_eq!(raw_locs.len(), 1);
        assert_eq!(raw_locs[0].kind, ConfigReplicaKind::PartitionOrRaw);
        assert_eq!(raw_locs[0].slice_offset, None);

        // 5. Unknown selector with no matching raw host config.img fails cleanly.
        let pools_dir = tmp.path().join("pools");
        fs::create_dir_all(&pools_dir).unwrap();
        let err = resolve_config_replica_locations(
            "does-not-exist",
            &ScanConfig::empty(),
            Some(&pools_dir),
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("no config replicas or config.img found"),
            "got: {err:#}"
        );

        // 6. Ambiguous pool selector propagates PoolSelectError::Ambiguous (non-NotFound).
        let g1 = Guid([0xaa, 0xbb, 0x11, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        let g2 = Guid([0xaa, 0xbb, 0x11, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]);
        for (g, name) in [(g1, "p-one"), (g2, "p-two")] {
            let cfg = host_config_path(&pools_dir.join(g.to_hex()));
            create_or_ensure_config_img(&cfg).unwrap();
            smol::block_on(ConfigMirror::format(
                vec![(FileDev::open(&cfg, true).unwrap(), ReplicaId::Host(0))],
                make_meta(g, name),
            ))
            .unwrap();
        }
        let amb_err =
            resolve_config_replica_locations("aabb11", &ScanConfig::empty(), Some(&pools_dir))
                .unwrap_err();
        assert!(
            matches!(
                amb_err.downcast_ref::<PoolSelectError>(),
                Some(PoolSelectError::Ambiguous(_))
            ),
            "expected PoolSelectError::Ambiguous, got: {amb_err:#}"
        );
    }
}
