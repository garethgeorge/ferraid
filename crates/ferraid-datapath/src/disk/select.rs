//! Pool locality classification and 3-tier pool selector matching across
//! probed disks and equal host config directories.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::Result;
use ferraid_core::config_store::DecodedConfigPage;
use ferraid_core::meta::{ArrayMeta, Guid, MetaPartUuid};

use crate::disk::host_config::{
    host_config_paths_for_pool, normalized_hex_prefix, read_verified_config_img_for_pool,
    scan_host_configs_in_dirs,
};
use crate::disk::probe::{
    ProbeOptions, ProbedConfigSlice, ProbedDisk, probe_disks, probe_pools_in,
};

/// Host-side registration state for `array_guid` across configured equal host
/// config directories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolLocality {
    /// At least one configured host config directory carries an authenticated
    /// `config.img` matching `array_guid`.
    Local,
    /// Zero valid `config.img` replicas match `array_guid`, but at least one
    /// corrupt, zero-byte, or wrong-pool `config.img` file exists on disk.
    LocalCorrupt,
    /// No `config.img` exists for `array_guid` in any configured host config directory.
    Foreign,
}

/// Classify whether `array_guid` is registered locally in any equal directory
/// in `host_config_dirs` (falling back to `[default_host_pools_dir()]` when empty).
/// Authenticates candidate `config.img` files strictly read-only via
/// [`read_verified_config_img_for_pool`].
pub fn classify_pool_locality(array_guid: Guid, host_config_dirs: &[PathBuf]) -> PoolLocality {
    let mut saw_file = false;
    for path in host_config_paths_for_pool(host_config_dirs, array_guid) {
        if !path.is_file() {
            continue;
        }
        saw_file = true;
        if read_verified_config_img_for_pool(&path, array_guid).is_some() {
            return PoolLocality::Local;
        }
    }
    if saw_file {
        PoolLocality::LocalCorrupt
    } else {
        PoolLocality::Foreign
    }
}

/// Structured error returned by [`select_pool`] and [`locate_pool_devices`] so
/// callers can distinguish missing pools, ambiguity, mismatched devices,
/// foreign pools, and corrupt metadata via `downcast_ref::<PoolSelectError>()`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PoolSelectError {
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    Ambiguous(String),
    #[error("{0}")]
    PoolMismatch(String),
    #[error("{detail}")]
    ForeignPool {
        pool_name: String,
        pool_guid: Guid,
        detail: String,
    },
    #[error("{0}")]
    Corrupt(String),
}

/// Options governing [`select_pool`].
#[derive(Debug, Clone)]
pub struct SelectPoolOptions {
    /// Equal host config directories (defaults to `[default_host_pools_dir()]` when empty).
    pub host_config_dirs: Vec<PathBuf>,
    /// When `true`, include valid `config.img` entries from `host_config_dirs`.
    pub include_host_configs: bool,
    /// When `true`, reject on-disk config replicas belonging to any pool other
    /// than the matched pool (multi-pool disk set -> `Ambiguous`, wrong single
    /// pool -> `PoolMismatch`).
    pub reject_other_disk_pools: bool,
    /// Read-only disk probing options.
    pub probe: ProbeOptions,
}

impl Default for SelectPoolOptions {
    fn default() -> Self {
        Self {
            host_config_dirs: Vec::new(),
            include_host_configs: true,
            reject_other_disk_pools: false,
            probe: ProbeOptions::default(),
        }
    }
}

/// Result of Stage-1 read-only pool selection.
#[derive(Debug)]
pub struct SelectedPool {
    pub array_guid: Guid,
    pub best_meta: ArrayMeta,
    pub best_page: DecodedConfigPage,
    /// All probed disks (including non-config payload disks and spare candidates).
    pub disks: Vec<ProbedDisk>,
    /// On-disk `ConfigPage` slices belonging to `array_guid` (plus undecoded
    /// Partition 2 slices whose `part_uuid` is registered in `best_meta`).
    pub disk_config_slices: Vec<ProbedConfigSlice>,
    /// Candidate `<dir>/<array_guid>/config.img` paths across equal host dirs
    /// (empty when `include_host_configs == false`).
    pub host_config_paths: Vec<PathBuf>,
}

/// True when `(cand_seqno, cand_epoch)` is strictly newer than `(prev_seqno, prev_epoch)`.
pub(crate) const fn is_newer_config_version(
    prev_seqno: u64,
    prev_epoch: u64,
    cand_seqno: u64,
    cand_epoch: u64,
) -> bool {
    cand_seqno > prev_seqno || (cand_seqno == prev_seqno && cand_epoch > prev_epoch)
}

/// 3-tier pool selector matcher: exact `array_name` -> exact full GUID
/// (hex or dashed, ASCII case-insensitive) -> `>= 4`-char hex GUID prefix.
pub fn select_by_pool_selector<'a>(
    entries: impl IntoIterator<Item = (Guid, &'a str)>,
    selector: &str,
) -> Vec<(Guid, String)> {
    let all: Vec<(Guid, String)> = entries
        .into_iter()
        .map(|(g, name)| (g, name.to_string()))
        .collect();
    let by_name: Vec<(Guid, String)> = all
        .iter()
        .filter(|(_, name)| name == selector)
        .cloned()
        .collect();
    if !by_name.is_empty() {
        return by_name;
    }
    let q_lower = selector.to_ascii_lowercase();
    let by_exact_guid: Vec<(Guid, String)> = all
        .iter()
        .filter(|(g, _)| g.to_hex() == q_lower || g.to_string() == q_lower)
        .cloned()
        .collect();
    if !by_exact_guid.is_empty() {
        return by_exact_guid;
    }
    if let Some(prefix) = normalized_hex_prefix(selector) {
        return all
            .into_iter()
            .filter(|(g, _)| g.to_hex().starts_with(&prefix))
            .collect();
    }
    Vec::new()
}

/// Select exactly one pool matching required non-empty `selector` across
/// probed `devices` and (optionally) equal `opts.host_config_dirs`.
///
/// Always enforces 3-tier matching — never silently overrides a mismatched
/// selector with whatever pool happens to be on disk.
pub fn select_pool(
    selector: &str,
    devices: &[PathBuf],
    opts: &SelectPoolOptions,
) -> Result<SelectedPool> {
    let selector = selector.trim();
    if selector.is_empty() {
        return Err(PoolSelectError::NotFound("pool selector must not be empty".into()).into());
    }

    let disks = probe_disks(devices, &opts.probe)?;
    let host_configs = if opts.include_host_configs {
        scan_host_configs_in_dirs(&opts.host_config_dirs)
    } else {
        Vec::new()
    };

    let mut by_guid: BTreeMap<Guid, DecodedConfigPage> = BTreeMap::new();
    let mut disk_guids: BTreeSet<Guid> = BTreeSet::new();
    let mut consider = |page: &DecodedConfigPage| {
        let guid = page.meta.array_guid.as_guid();
        match by_guid.get(&guid) {
            Some(prev)
                if !is_newer_config_version(prev.seqno, prev.epoch, page.seqno, page.epoch) => {}
            _ => {
                by_guid.insert(guid, page.clone());
            }
        }
    };

    for disk in &disks {
        for cfg in &disk.config_slices {
            if let Some(ref d) = cfg.decoded {
                disk_guids.insert(d.meta.array_guid.as_guid());
                consider(d);
            }
        }
    }
    for (_, page) in &host_configs {
        consider(page);
    }

    if opts.reject_other_disk_pools && disk_guids.len() > 1 {
        let mut groups: BTreeMap<Guid, Vec<&Path>> = BTreeMap::new();
        for disk in &disks {
            for cfg in &disk.config_slices {
                if let Some(ref d) = cfg.decoded {
                    groups
                        .entry(d.meta.array_guid.as_guid())
                        .or_default()
                        .push(&cfg.path);
                }
            }
        }
        let mut msg = String::from("the given devices belong to different pools:");
        for (g, paths) in &groups {
            msg.push_str(&format!(
                "\n  pool {g}: {}",
                paths
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        return Err(PoolSelectError::Ambiguous(msg).into());
    }

    let matches = select_by_pool_selector(
        by_guid
            .iter()
            .map(|(g, p)| (*g, p.meta.array_name.as_str())),
        selector,
    );

    let (array_guid, best_page) = match matches.len() {
        1 => {
            let guid = matches[0].0;
            let page = by_guid.remove(&guid).expect("matched guid present");
            if opts.reject_other_disk_pools
                && let Some(&disk_guid) = disk_guids.iter().next()
                && disk_guid != guid
            {
                let disk_name = by_guid
                    .get(&disk_guid)
                    .map(|p| p.meta.array_name.as_str())
                    .unwrap_or("<unknown>");
                return Err(PoolSelectError::PoolMismatch(format!(
                    "the given devices belong to pool '{disk_name}' ({disk_guid}), not '{selector}'"
                ))
                .into());
            }
            (guid, page)
        }
        0 => {
            if opts.reject_other_disk_pools
                && disk_guids.len() == 1
                && let Some(&disk_guid) = disk_guids.iter().next()
                && let Some(disk_page) = by_guid.get(&disk_guid)
            {
                return Err(PoolSelectError::PoolMismatch(format!(
                    "the given devices belong to pool '{}' ({disk_guid}), not '{selector}'",
                    disk_page.meta.array_name
                ))
                .into());
            }
            if by_guid.is_empty() {
                return Err(PoolSelectError::NotFound(format!(
                    "no pool matching '{selector}' found"
                ))
                .into());
            }
            let available: Vec<String> = by_guid
                .iter()
                .map(|(g, p)| format!("{} ({}…)", p.meta.array_name, g.short_hex()))
                .collect();
            return Err(PoolSelectError::NotFound(format!(
                "no pool matching '{selector}' found; available pools: {}",
                available.join(", ")
            ))
            .into());
        }
        n => {
            let names: Vec<String> = matches
                .iter()
                .map(|(g, _)| format!("{}…", g.short_hex()))
                .collect();
            return Err(PoolSelectError::Ambiguous(format!(
                "pool selector '{selector}' is ambiguous across {n} pools ({})",
                names.join(", ")
            ))
            .into());
        }
    };

    let best_meta = best_page.meta.clone();
    let expected_meta_uuids: BTreeSet<MetaPartUuid> = best_meta
        .members
        .iter()
        .filter_map(|m| m.meta_part_uuid)
        .collect();
    let disk_config_slices: Vec<ProbedConfigSlice> = disks
        .iter()
        .flat_map(|d| d.config_slices.iter())
        .filter(|cfg| match &cfg.decoded {
            Some(d) => d.meta.array_guid.as_guid() == array_guid,
            None => cfg
                .part_uuid
                .is_some_and(|pu| expected_meta_uuids.contains(&pu)),
        })
        .cloned()
        .collect();

    let host_config_paths = if opts.include_host_configs {
        host_config_paths_for_pool(&opts.host_config_dirs, array_guid)
    } else {
        Vec::new()
    };

    Ok(SelectedPool {
        array_guid,
        best_meta,
        best_page,
        disks,
        disk_config_slices,
        host_config_paths,
    })
}

/// Member device paths for selector-addressed verbs: explicit `devices`, or
/// the scanned member set of the pool matching non-empty `selector`.
pub fn locate_pool_devices(
    selector: &str,
    devices: &[PathBuf],
    scan_dir: Option<&Path>,
) -> Result<Vec<PathBuf>> {
    let selector = selector.trim();
    if selector.is_empty() {
        return Err(PoolSelectError::NotFound("pool selector must not be empty".into()).into());
    }
    if !devices.is_empty() {
        return Ok(devices.to_vec());
    }
    let mut pools = probe_pools_in(scan_dir)?;
    let where_desc = scan_dir
        .map(|d| d.display().to_string())
        .unwrap_or_else(|| "/sys/block".to_string());
    if pools.is_empty() {
        return Err(PoolSelectError::NotFound(format!(
            "no pool named '{selector}' found (no ferraid members under {where_desc})"
        ))
        .into());
    }
    let matches = select_by_pool_selector(
        pools
            .iter()
            .map(|(guid, p)| (*guid, p.meta.array_name.as_str())),
        selector,
    );
    let guid = match matches.len() {
        1 => matches[0].0,
        0 => {
            let names: Vec<String> = pools
                .iter()
                .map(|(guid, p)| format!("{} ({}…)", p.meta.array_name, guid.short_hex()))
                .collect();
            return Err(PoolSelectError::NotFound(format!(
                "no pool named '{selector}' found under {where_desc}; available pools: {}",
                names.join(", ")
            ))
            .into());
        }
        n => {
            return Err(PoolSelectError::Ambiguous(format!(
                "pool selector '{selector}' is ambiguous across {n} pools ({}); \
                 pass the member devices explicitly with --device",
                matches
                    .iter()
                    .map(|(g, _)| format!("{}…", g.short_hex()))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
            .into());
        }
    };
    let pool = pools.remove(&guid).expect("matched guid present");
    let paths: Vec<PathBuf> = pool.member_paths.into_iter().map(|(p, _)| p).collect();
    log::info!(
        "scanned {where_desc}: found {} member device(s) for pool '{selector}'",
        paths.len()
    );
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::gpt::{generate_gpt_uuid, plan_member_gpt, write_gpt_layout};
    use crate::disk::host_config::{create_or_ensure_config_img, host_config_path};
    use crate::test_support::{make_sparse, tempdir};
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta, MemberState,
        PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use std::fs::OpenOptions;

    fn guid(seed: u8) -> Guid {
        let mut b = [0u8; 16];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = seed.wrapping_mul(17).wrapping_add(i as u8);
        }
        Guid(b)
    }

    fn make_meta(pool_guid: Guid, name: &str) -> ArrayMeta {
        ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: ConfigPlacement::All,
            array_guid: PoolGuid::try_from(pool_guid).unwrap(),
            array_name: PoolName::new(name).unwrap(),
            granule_size: 4096,
            region_size: 1 << 20,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    ferraid_core::meta::PayloadPartUuid::try_from(guid(1)).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    16 << 20,
                    Some(MetaPartUuid::try_from(guid(2)).unwrap()),
                ),
                MemberMeta::new_parity(
                    ferraid_core::meta::PayloadPartUuid::try_from(guid(3)).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    16 << 20,
                    0,
                    Some(MetaPartUuid::try_from(guid(4)).unwrap()),
                    None,
                ),
            ],
            lineage: Vec::new(),
        }
    }

    fn write_gpt_pool_disk(path: &Path, meta: &ArrayMeta, member_idx: usize) {
        let disk_len: u64 = 20 << 20;
        let lbs: u64 = 512;
        make_sparse(path, disk_len);
        let m = &meta.members[member_idx];
        let mut planned = plan_member_gpt(
            disk_len,
            lbs,
            m.role(),
            "ferraid-member",
            &meta.array_name,
            true,
            0,
        )
        .unwrap();
        planned.payload.part_uuid = *m.part_uuid.as_bytes();
        let meta_part = planned.meta.as_mut().unwrap();
        meta_part.part_uuid = *m.meta_part_uuid.unwrap().as_bytes();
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
            vec![(p2_dev, ReplicaId::Disk(m.meta_part_uuid.unwrap()))],
            meta.clone(),
        ))
        .unwrap();
    }

    #[test]
    fn classify_pool_locality_checks_all_equal_dirs() {
        let tmp = tempdir();
        let dir_a = tmp.path().join("a");
        let dir_b = tmp.path().join("b");
        let g = guid(42);
        let other_g = guid(99);

        // Multiple empty dirs must still be Foreign.
        assert_eq!(
            classify_pool_locality(g, &[dir_a.clone(), dir_b.clone()]),
            PoolLocality::Foreign
        );

        // A 0-byte `config.img` in dir_a must classify as LocalCorrupt (never Local).
        let cfg_a = host_config_path(&dir_a.join(g.to_hex()));
        std::fs::create_dir_all(cfg_a.parent().unwrap()).unwrap();
        std::fs::write(&cfg_a, b"").unwrap();
        assert_eq!(
            classify_pool_locality(g, &[dir_a.clone(), dir_b.clone()]),
            PoolLocality::LocalCorrupt
        );

        // A blank 8 KiB zero `config.img` in dir_b also stays LocalCorrupt.
        let cfg_b = host_config_path(&dir_b.join(g.to_hex()));
        create_or_ensure_config_img(&cfg_b).unwrap();
        assert_eq!(
            classify_pool_locality(g, &[dir_a.clone(), dir_b.clone()]),
            PoolLocality::LocalCorrupt
        );

        // A valid ConfigPage belonging to a DIFFERENT `array_guid` stays LocalCorrupt.
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&cfg_b, true).unwrap(), ReplicaId::Host(0))],
            make_meta(other_g, "other"),
        ))
        .unwrap();
        assert_eq!(
            classify_pool_locality(g, &[dir_a.clone(), dir_b.clone()]),
            PoolLocality::LocalCorrupt
        );

        // Valid authenticated ConfigPage matching `g` in dir_b makes the pool Local
        // even while dir_a still has a 0-byte file.
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&cfg_b, true).unwrap(), ReplicaId::Host(0))],
            make_meta(g, "target"),
        ))
        .unwrap();
        assert_eq!(
            classify_pool_locality(g, &[dir_a, dir_b]),
            PoolLocality::Local
        );
    }

    #[test]
    fn select_pool_enforces_selector_and_reject_other_disk_pools() {
        let tmp = tempdir();
        let host_a = tmp.path().join("host-a");
        let host_b = tmp.path().join("host-b");
        let d_alpha = tmp.path().join("alpha.img");
        let d_beta = tmp.path().join("beta.img");

        let g_alpha = guid(10);
        let g_beta = guid(20);
        let m_alpha = make_meta(g_alpha, "alpha");
        let m_beta = make_meta(g_beta, "beta");

        write_gpt_pool_disk(&d_alpha, &m_alpha, 0);
        write_gpt_pool_disk(&d_beta, &m_beta, 1);

        // Empty / whitespace selector always rejected.
        let opts = SelectPoolOptions {
            host_config_dirs: vec![host_a.clone(), host_b.clone()],
            include_host_configs: true,
            reject_other_disk_pools: false,
            probe: ProbeOptions::default(),
        };
        let empty_err = select_pool("", std::slice::from_ref(&d_alpha), &opts).unwrap_err();
        assert!(matches!(
            empty_err.downcast_ref::<PoolSelectError>(),
            Some(PoolSelectError::NotFound(msg)) if msg.contains("must not be empty")
        ));
        let ws_err = select_pool("  ", std::slice::from_ref(&d_alpha), &opts).unwrap_err();
        assert!(matches!(
            ws_err.downcast_ref::<PoolSelectError>(),
            Some(PoolSelectError::NotFound(msg)) if msg.contains("must not be empty")
        ));

        // Mismatched selector against single disk pool NEVER silently overrides.
        let err = select_pool("wrong-name", std::slice::from_ref(&d_alpha), &opts).unwrap_err();
        assert!(matches!(
            err.downcast_ref::<PoolSelectError>(),
            Some(PoolSelectError::NotFound(_))
        ));

        // With reject_other_disk_pools, single mismatched disk pool returns PoolMismatch.
        let strict = SelectPoolOptions {
            reject_other_disk_pools: true,
            ..opts.clone()
        };
        let err = select_pool("wrong-name", std::slice::from_ref(&d_alpha), &strict).unwrap_err();
        assert!(matches!(
            err.downcast_ref::<PoolSelectError>(),
            Some(PoolSelectError::PoolMismatch(_))
        ));

        // Multi-pool disk set: permissive picks alpha; strict errors Ambiguous.
        let picked = select_pool("alpha", &[d_alpha.clone(), d_beta.clone()], &opts).unwrap();
        assert_eq!(picked.array_guid, g_alpha);
        assert_eq!(picked.disk_config_slices.len(), 1);
        assert_eq!(picked.host_config_paths.len(), 2);

        let amb = select_pool("alpha", &[d_alpha.clone(), d_beta.clone()], &strict).unwrap_err();
        assert!(matches!(
            amb.downcast_ref::<PoolSelectError>(),
            Some(PoolSelectError::Ambiguous(_))
        ));

        // Host config in second equal dir resolves even when no disks are passed.
        let cfg_b = host_config_path(&host_b.join(g_beta.to_hex()));
        create_or_ensure_config_img(&cfg_b).unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&cfg_b, true).unwrap(), ReplicaId::Host(0))],
            m_beta,
        ))
        .unwrap();
        let from_host = select_pool(&g_beta.to_hex()[..8], &[], &opts).unwrap();
        assert_eq!(from_host.array_guid, g_beta);
        assert!(from_host.disk_config_slices.is_empty());

        // Host config matches alpha while passed disk is beta with reject_other_disk_pools=true
        // -> PoolMismatch (never silently opens beta or uses alpha host config against beta disk).
        let cfg_a = host_config_path(&host_a.join(g_alpha.to_hex()));
        create_or_ensure_config_img(&cfg_a).unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&cfg_a, true).unwrap(), ReplicaId::Host(0))],
            m_alpha,
        ))
        .unwrap();
        let mismatch = select_pool("alpha", std::slice::from_ref(&d_beta), &strict).unwrap_err();
        assert!(matches!(
            mismatch.downcast_ref::<PoolSelectError>(),
            Some(PoolSelectError::PoolMismatch(msg)) if msg.contains("beta") && msg.contains("alpha")
        ));

        // locate_pool_devices rejects empty selector with NotFound and matches by prefix.
        let loc_empty = locate_pool_devices("", &[], Some(tmp.path())).unwrap_err();
        assert!(matches!(
            loc_empty.downcast_ref::<PoolSelectError>(),
            Some(PoolSelectError::NotFound(msg)) if msg.contains("must not be empty")
        ));
        let located = locate_pool_devices(&g_alpha.to_hex()[..8], &[], Some(tmp.path())).unwrap();
        assert_eq!(located, vec![d_alpha]);
    }

    #[test]
    fn prop_select_by_pool_selector_precedence() {
        bolero::check!(name = "prop_select_by_pool_selector_precedence")
            .with_type::<(Vec<([u8; 16], u8)>, u8, bool, u8)>()
            .for_each(|(raw_entries, sel_kind, upper, raw_prefix_len)| {
                // Build unique non-zero GUIDs with bounded pool names (some deliberately
                // equal to hex prefixes/GUIDs of other pools to stress tier precedence).
                let mut seen = BTreeSet::new();
                let mut entries: Vec<(Guid, String)> = Vec::new();
                for (i, (bytes, name_tag)) in raw_entries.iter().take(6).enumerate() {
                    let mut b = *bytes;
                    if b.iter().all(|&x| x == 0) {
                        b[0] = (i as u8).saturating_add(1);
                    }
                    let g = Guid(b);
                    if !seen.insert(g) {
                        continue;
                    }
                    let name = match name_tag % 4 {
                        0 => format!("pool-{}", name_tag / 4),
                        1 => g.to_hex()[..8].to_string(),
                        2 if !entries.is_empty() => entries[0].0.to_hex()[..8].to_string(),
                        _ => format!("n{}", i),
                    };
                    entries.push((g, name));
                }
                if entries.is_empty() {
                    return;
                }
                let idx = (*sel_kind as usize / 4) % entries.len();
                let target_guid = entries[idx].0;
                let target_name = entries[idx].1.clone();
                let mut selector = match sel_kind % 4 {
                    0 => target_name,
                    1 => target_guid.to_hex(),
                    2 => target_guid.to_string(),
                    _ => {
                        let plen = 4 + (*raw_prefix_len as usize % 9);
                        target_guid.to_hex()[..plen].to_string()
                    }
                };
                if *upper && (sel_kind % 4) != 0 {
                    selector = selector.to_ascii_uppercase();
                }

                let borrowed: Vec<(Guid, &str)> =
                    entries.iter().map(|(g, n)| (*g, n.as_str())).collect();
                let got = select_by_pool_selector(borrowed, &selector);

                let exp_name: Vec<(Guid, String)> = entries
                    .iter()
                    .filter(|(_, n)| n == &selector)
                    .cloned()
                    .collect();
                if !exp_name.is_empty() {
                    assert_eq!(got, exp_name, "exact name tier must win");
                    return;
                }
                let q_lower = selector.to_ascii_lowercase();
                let exp_guid: Vec<(Guid, String)> = entries
                    .iter()
                    .filter(|(g, _)| g.to_hex() == q_lower || g.to_string() == q_lower)
                    .cloned()
                    .collect();
                if !exp_guid.is_empty() {
                    assert_eq!(got, exp_guid, "exact GUID tier must beat prefix tier");
                    return;
                }
                let exp_prefix: Vec<(Guid, String)> = normalized_hex_prefix(&selector)
                    .map(|pfx| {
                        entries
                            .iter()
                            .filter(|(g, _)| g.to_hex().starts_with(&pfx))
                            .cloned()
                            .collect()
                    })
                    .unwrap_or_default();
                assert_eq!(got, exp_prefix, "prefix tier mismatch");
            });
    }
}
