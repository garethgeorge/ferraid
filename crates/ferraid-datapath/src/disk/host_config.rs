//! Host-side 8 KiB `config.img` replica helpers and unprivileged offline pool
//! config scanning across equal host config directories.
//!
//! Layout and durability contract:
//! - Default base directory: `/var/lib/ferraid/pools` (`$FERRAID_VAR_DIR/pools`)
//! - Every host config directory is equal — no primary/secondary hierarchy and
//!   no per-pool peer config file indirection. Each holds `<dir>/<pool_guid_hex>/config.img`
//!   (`0750 root:ferraid-mon` dir, `0640 root:ferraid-mon` file).
//! - `config.img` is an 8 KiB dual-slot `ConfigPage` file (`CONFIG_MIN_BYTES`),
//!   identical in format to GPT Partition 2.
//! - Offline read-only discovery (`scan_host_configs`, `scan_host_configs_in_dirs`,
//!   `read_verified_config_img`) opens `config.img` via `open_inspect_backing`
//!   (never `LOCK_EX`) so it works concurrently against a running daemon.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt, fchown};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::{DecodedConfigPage, read_best};
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_core::meta::Guid;

use crate::disk::device::{InspectBacking, open_inspect_backing};
use crate::disk::fs_atomic::{ensure_dir_mode_with_group, fsync_dir, mon_group_gid};

/// Production base directory for host-side pool config replicas.
pub const DEFAULT_POOLS_DIR: &str = "/var/lib/ferraid/pools";

/// 8 KiB dual-slot `ConfigPage` file inside a pool directory.
pub const CONFIG_IMG_FILENAME: &str = "config.img";

/// Exact required byte size of a host `config.img` file (`8192` = 2 x 4 KiB slots).
pub const CONFIG_IMG_BYTES: u64 = CONFIG_MIN_BYTES;

/// Environment variable overriding the `/var/lib/ferraid` base directory
/// (`$FERRAID_VAR_DIR/pools`).
pub const FERRAID_VAR_DIR_ENV: &str = "FERRAID_VAR_DIR";

const DIR_MODE: u32 = 0o750;
const FILE_MODE: u32 = 0o640;

// ---- Host directory & config.img lifecycle ---------------------------------

fn default_host_pools_dir_inner(var_dir_env: Option<std::ffi::OsString>) -> PathBuf {
    if let Some(var_dir) = var_dir_env
        && !var_dir.is_empty()
    {
        return PathBuf::from(var_dir).join("pools");
    }
    PathBuf::from(DEFAULT_POOLS_DIR)
}

/// Resolve the default host pools base directory with precedence:
/// `$FERRAID_VAR_DIR/pools` -> [`DEFAULT_POOLS_DIR`].
pub fn default_host_pools_dir() -> PathBuf {
    default_host_pools_dir_inner(std::env::var_os(FERRAID_VAR_DIR_ENV))
}

/// Normalize and deduplicate equal host config directories preserving order.
/// When `dirs` is empty, returns `[default_host_pools_dir()]`.
pub fn resolve_host_config_dirs(dirs: &[PathBuf]) -> Vec<PathBuf> {
    if dirs.is_empty() {
        return vec![default_host_pools_dir()];
    }
    let mut out = Vec::with_capacity(dirs.len());
    for dir in dirs {
        let normalized: PathBuf = dir.components().collect();
        if !out.contains(&normalized) {
            out.push(normalized);
        }
    }
    out
}

/// Path to `config.img` inside `pool_dir`.
pub fn host_config_path(pool_dir: &Path) -> PathBuf {
    pool_dir.join(CONFIG_IMG_FILENAME)
}

/// Construct the deduplicated list of `<dir>/<pool_guid_hex>/config.img` paths
/// across equal `host_config_dirs` (falling back to `[default_host_pools_dir()]`
/// when empty).
pub fn host_config_paths_for_pool(host_config_dirs: &[PathBuf], pool_guid: Guid) -> Vec<PathBuf> {
    let hex = pool_guid.to_hex();
    resolve_host_config_dirs(host_config_dirs)
        .into_iter()
        .map(|dir| host_config_path(&dir.join(&hex)))
        .collect()
}

/// Effective root directory for daemon-owned intent files and `rebuild.state`.
/// Uses `override_dir` when supplied, otherwise falls back to the first entry
/// of `resolve_host_config_dirs(host_config_dirs)`.
pub fn effective_intent_dir(override_dir: Option<&Path>, host_config_dirs: &[PathBuf]) -> PathBuf {
    if let Some(dir) = override_dir {
        return dir.to_path_buf();
    }
    resolve_host_config_dirs(host_config_dirs)
        .into_iter()
        .next()
        .expect("resolve_host_config_dirs is non-empty")
}

/// Path to a parity member's daemon-owned host intent file:
/// `<intent_dir>/<pool_id>/intent_<member_id>.img`.
pub fn pool_intent_path(intent_dir: &Path, pool_id: &str, member_id: &str) -> PathBuf {
    intent_dir
        .join(pool_id)
        .join(format!("intent_{member_id}.img"))
}

/// Ensure the parent directory (`0750`, best-effort `ferraid-mon` group) and
/// 8 KiB `config.img` (`0640`, best-effort `ferraid-mon` group) exist and are
/// durably sized (`set_len(8192)` + `sync_all()` + `fsync_dir(parent)`) BEFORE
/// opening via `FileDev` / `UringDev`.
pub fn create_or_ensure_config_img(path: &Path) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow::anyhow!("config.img path has no parent: {}", path.display()))?;
    let gid = mon_group_gid();
    ensure_dir_mode_with_group(parent, DIR_MODE, gid)
        .with_context(|| format!("create config.img dir {}", parent.display()))?;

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
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW)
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
        bail!("host config path {} is not a regular file", path.display());
    }
    if let Some(gid) = gid
        && let Err(e) = fchown(&file, None, Some(gid))
    {
        log::debug!(
            "best-effort chgrp {} to gid {gid} failed: {e}",
            path.display()
        );
    }
    file.set_permissions(fs::Permissions::from_mode(FILE_MODE))
        .with_context(|| format!("chmod {:04o} {}", FILE_MODE, path.display()))?;

    let cur_len = meta.len();
    if cur_len != CONFIG_IMG_BYTES || created {
        if cur_len != CONFIG_IMG_BYTES {
            file.set_len(CONFIG_IMG_BYTES)
                .with_context(|| format!("set_len({CONFIG_IMG_BYTES}) on {}", path.display()))?;
        }
        file.sync_all()
            .with_context(|| format!("sync {}", path.display()))?;
        fsync_dir(parent)?;
    }
    Ok(())
}

// ---- Offline read-only discovery & selector matching -----------------------

/// Read and authenticate the best committed (or lone tentative) [`DecodedConfigPage`]
/// from a `config.img` file WITHOUT acquiring `LOCK_EX` (safe concurrently
/// against a running daemon).
pub fn read_verified_config_img(path: &Path) -> Option<DecodedConfigPage> {
    let dev = match open_inspect_backing(path).and_then(InspectBacking::into_file_dev) {
        Ok(d) => d,
        Err(e)
            if e.downcast_ref::<io::Error>()
                .is_some_and(|ioe| ioe.kind() == io::ErrorKind::NotFound) =>
        {
            return None;
        }
        Err(e) => {
            log::error!("failed to open host config {}: {e:#}", path.display());
            return None;
        }
    };
    if dev.len_bytes() < CONFIG_MIN_BYTES {
        log::debug!(
            "host config {} too small ({} B < {} B); ignoring",
            path.display(),
            dev.len_bytes(),
            CONFIG_MIN_BYTES
        );
        return None;
    }
    match smol::block_on(read_best(&dev, None)) {
        Ok(opt) => opt,
        Err(e) => {
            log::error!("failed to decode host config {}: {e}", path.display());
            None
        }
    }
}

/// Scan `<base_dir>/*/config.img` read-only and return every valid config sorted
/// deterministically by path.
pub fn scan_host_configs(base_dir: &Path) -> Vec<(PathBuf, DecodedConfigPage)> {
    let Ok(entries) = fs::read_dir(base_dir) else {
        return Vec::new();
    };
    let mut subdirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| p.is_dir())
        .collect();
    subdirs.sort();

    let mut out = Vec::new();
    for dir in subdirs {
        let cfg_path = host_config_path(&dir);
        if !cfg_path.is_file() {
            continue;
        }
        if let Some(page) = read_verified_config_img(&cfg_path) {
            out.push((cfg_path, page));
        }
    }
    out
}

/// Scan equal host config `dirs` (resolved via [`resolve_host_config_dirs`])
/// read-only and return one entry per discovered `array_guid`, picking the
/// highest `(seqno, epoch)` (breaking ties in favor of earlier entries in `dirs`).
pub fn scan_host_configs_in_dirs(dirs: &[PathBuf]) -> Vec<(PathBuf, DecodedConfigPage)> {
    let mut best_by_guid: BTreeMap<Guid, (PathBuf, DecodedConfigPage)> = BTreeMap::new();
    let mut consider = |cfg_path: PathBuf, page: DecodedConfigPage| {
        let guid = page.meta.array_guid.as_guid();
        match best_by_guid.get(&guid) {
            Some((_, prev)) if (prev.seqno, prev.epoch) >= (page.seqno, page.epoch) => {}
            _ => {
                best_by_guid.insert(guid, (cfg_path, page));
            }
        }
    };

    for dir in resolve_host_config_dirs(dirs) {
        for (cfg_path, page) in scan_host_configs(&dir) {
            consider(cfg_path, page);
        }
    }

    let mut out: Vec<(PathBuf, DecodedConfigPage)> = best_by_guid.into_values().collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Look up a single pool matching non-empty `selector` across equal host config
/// `dirs` (resolved via [`resolve_host_config_dirs`]) using 3-tier precedence:
/// exact pool name -> exact full GUID -> unique `>= 4`-char hex GUID prefix.
///
/// Never auto-picks a single pool when `selector` is empty or does not match.
pub fn lookup_host_pool(selector: &str, dirs: &[PathBuf]) -> Result<Option<DecodedConfigPage>> {
    let trimmed = selector.trim();
    if trimmed.is_empty() {
        bail!("pool selector must not be empty");
    }
    let configs = scan_host_configs_in_dirs(dirs);
    find_host_pool(&configs, trimmed).map(|opt| opt.cloned())
}

/// Find raw `<pool_guid>/config.img` files across equal `host_config_dirs`
/// whose directory name matches `selector` by exact full hex GUID or `>= 4`-char
/// hex prefix, even if both config slots are zeroed or corrupt. Deduplicated by
/// canonical path.
pub fn find_raw_host_config_imgs(host_config_dirs: &[PathBuf], selector: &str) -> Vec<PathBuf> {
    let trimmed = selector.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for dir in resolve_host_config_dirs(host_config_dirs) {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut subdirs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| p.is_dir())
            .collect();
        subdirs.sort();
        for subdir in subdirs {
            let Some(name) = subdir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if matches_pool_selector_hex(trimmed, "", name) {
                let cfg = host_config_path(&subdir);
                if cfg.is_file() {
                    let canon = fs::canonicalize(&cfg).unwrap_or_else(|_| cfg.clone());
                    if seen.insert(canon) {
                        out.push(cfg);
                    }
                }
            }
        }
    }
    out
}

pub(crate) fn normalized_hex_prefix(query: &str) -> Option<String> {
    if !query.is_ascii() {
        return None;
    }
    let stripped: String = query.chars().filter(|&c| c != '-').collect();
    if stripped.len() >= 4
        && stripped.len() <= 32
        && stripped.bytes().all(|b| b.is_ascii_hexdigit())
    {
        Some(stripped.to_ascii_lowercase())
    } else {
        None
    }
}

/// True if non-empty `query` matches a pool's exact name, exact full UUID/hex
/// GUID (case-insensitive), or a `>= 4`-character hex GUID prefix.
pub fn matches_pool_selector(query: &str, pool_name: &str, pool_guid: &Guid) -> bool {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return false;
    }
    if pool_name == trimmed || pool_guid.to_string().eq_ignore_ascii_case(trimmed) {
        return true;
    }
    matches_pool_selector_hex(trimmed, pool_name, &pool_guid.to_hex())
}

/// Like [`matches_pool_selector`], taking a pre-formatted 32-hex GUID string.
pub fn matches_pool_selector_hex(query: &str, pool_name: &str, pool_guid_hex: &str) -> bool {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return false;
    }
    if (!pool_name.is_empty() && pool_name == trimmed)
        || pool_guid_hex.eq_ignore_ascii_case(trimmed)
    {
        return true;
    }
    if let Some(q_hex) = normalized_hex_prefix(trimmed) {
        return pool_guid_hex.to_ascii_lowercase().starts_with(&q_hex);
    }
    false
}

/// Resolve a single host pool config matching non-empty `query` with precedence:
/// exact pool name -> exact full GUID -> unique `>= 4`-char hex GUID prefix.
///
/// Returns `Ok(None)` when no config matches, and `Err` on empty selector or
/// ambiguity.
pub fn find_host_pool<'a>(
    configs: &'a [(PathBuf, DecodedConfigPage)],
    query: &str,
) -> Result<Option<&'a DecodedConfigPage>> {
    let query = query.trim();
    if query.is_empty() {
        bail!("pool selector must not be empty");
    }

    let by_name: Vec<&DecodedConfigPage> = configs
        .iter()
        .map(|(_, p)| p)
        .filter(|p| p.meta.array_name == query)
        .collect();
    if by_name.len() == 1 {
        return Ok(Some(by_name[0]));
    }
    if by_name.len() > 1 {
        bail!("multiple host-registered pools named '{query}'; disambiguate by GUID prefix");
    }

    let q_lower = query.to_ascii_lowercase();
    if let Some((_, page)) = configs.iter().find(|(_, p)| {
        p.meta.array_guid.to_hex() == q_lower || p.meta.array_guid.to_string() == q_lower
    }) {
        return Ok(Some(page));
    }

    if let Some(prefix) = normalized_hex_prefix(query) {
        let hits: Vec<&DecodedConfigPage> = configs
            .iter()
            .map(|(_, p)| p)
            .filter(|p| p.meta.array_guid.to_hex().starts_with(&prefix))
            .collect();
        match hits.len() {
            1 => return Ok(Some(hits[0])),
            n if n > 1 => {
                let cands: Vec<String> = hits
                    .iter()
                    .map(|p| {
                        format!(
                            "{} ({})",
                            p.meta.array_name,
                            &p.meta.array_guid.to_hex()[..12]
                        )
                    })
                    .collect();
                bail!(
                    "ambiguous pool GUID prefix '{query}' matches {n} pools: {}",
                    cands.join(", ")
                );
            }
            _ => {}
        }
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::uring_dev::{UringDev, UringReactor};
    use crate::test_support::tempdir;
    use ferraid_core::blockdev::BlockDev;
    use ferraid_core::config_store::{ConfigMirror, ReplicaId};
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, ConfigPlacement, DEFAULT_IO_ALIGN, MemberMeta,
        MemberState, PartUuid, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};

    fn guid(seed: u8) -> Guid {
        let mut b = [0u8; 16];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = seed.wrapping_mul(31).wrapping_add(i as u8);
        }
        Guid(b)
    }

    fn make_meta(pool_guid: Guid, pool_name: &str, placement: ConfigPlacement) -> ArrayMeta {
        let p_has_cfg = placement != ConfigPlacement::Host;
        let d_has_cfg = placement == ConfigPlacement::All;
        ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: placement,
            array_guid: PoolGuid::try_from(pool_guid).unwrap(),
            array_name: PoolName::new(pool_name).unwrap(),
            granule_size: 64 << 10,
            region_size: 1 << 20,
            io_align: DEFAULT_IO_ALIGN,
            expected_host_replicas: 0,
            members: vec![
                MemberMeta::new_data(
                    PartUuid::try_from(guid(10)).unwrap(),
                    DataSlot::new(0).unwrap(),
                    MemberState::Ok,
                    16 << 20,
                    d_has_cfg.then(|| PartUuid::try_from(guid(11)).unwrap()),
                ),
                MemberMeta::new_parity(
                    PartUuid::try_from(guid(20)).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    16 << 20,
                    0,
                    p_has_cfg.then(|| PartUuid::try_from(guid(21)).unwrap()),
                    None,
                ),
            ],
            lineage: Vec::new(),
        }
    }

    #[test]
    fn resolve_host_config_dirs_defaults_and_dedups_preserving_order() {
        let a = PathBuf::from("/tmp/ferraid-a");
        let a_slash = PathBuf::from("/tmp/ferraid-a/");
        let b = PathBuf::from("/tmp/ferraid-b");

        assert_eq!(
            resolve_host_config_dirs(&[]),
            vec![default_host_pools_dir()]
        );
        assert_eq!(
            resolve_host_config_dirs(&[b.clone(), a.clone(), a_slash, b.clone()]),
            vec![b.clone(), a.clone()]
        );

        let g = guid(5);
        assert_eq!(
            host_config_paths_for_pool(&[a.clone(), b.clone(), a.clone()], g),
            vec![
                a.join(g.to_hex()).join(CONFIG_IMG_FILENAME),
                b.join(g.to_hex()).join(CONFIG_IMG_FILENAME),
            ]
        );
        assert_eq!(effective_intent_dir(None, &[b.clone(), a.clone()]), b);
        assert_eq!(
            effective_intent_dir(Some(Path::new("/mnt/intent")), &[b, a]),
            PathBuf::from("/mnt/intent")
        );
        assert_eq!(
            default_host_pools_dir_inner(Some("/custom/var".into())),
            PathBuf::from("/custom/var/pools")
        );
        assert_eq!(
            default_host_pools_dir_inner(None),
            PathBuf::from(DEFAULT_POOLS_DIR)
        );
    }

    #[test]
    fn create_or_ensure_config_img_roundtrip_and_offline_read_while_uring_locked() {
        let tmp = tempdir();
        let pool_guid = guid(7);
        let cfg_path = host_config_path(&tmp.path().join(pool_guid.to_hex()));

        create_or_ensure_config_img(&cfg_path).unwrap();
        let dir_mode = fs::metadata(cfg_path.parent().unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        let file_mode = fs::metadata(&cfg_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, DIR_MODE);
        assert_eq!(file_mode, FILE_MODE);
        assert_eq!(fs::metadata(&cfg_path).unwrap().len(), CONFIG_IMG_BYTES);

        let reactor = UringReactor::new(16).unwrap();
        let udev = UringDev::open(&cfg_path, reactor.clone()).unwrap();
        assert_eq!(udev.len_bytes(), CONFIG_IMG_BYTES);

        let meta = make_meta(pool_guid, "alpha", ConfigPlacement::Host);
        let exe = std::rc::Rc::new(smol::LocalExecutor::new());
        let cfg_path_async = cfg_path.clone();
        let seq = crate::coordinator::drive_to_completion(&exe, &reactor, async move {
            let mut mirror = ConfigMirror::format(vec![(udev, ReplicaId::Host(0))], meta.clone())
                .await
                .unwrap();
            let s2 = mirror
                .update(|m| {
                    m.array_name = PoolName::new("alpha-renamed").unwrap();
                })
                .await
                .unwrap();
            let decoded =
                read_verified_config_img(&cfg_path_async).expect("offline read under LOCK_EX");
            assert_eq!(decoded.seqno, s2);
            assert_eq!(decoded.meta.array_name, "alpha-renamed");
            s2
        })
        .unwrap();
        assert_eq!(seq, 2);

        create_or_ensure_config_img(&cfg_path).unwrap();
        let after = read_verified_config_img(&cfg_path).unwrap();
        assert_eq!(after.seqno, 2);
        assert_eq!(after.meta.array_name, "alpha-renamed");
    }

    #[test]
    fn corrupt_host_config_img_rejected_and_repaired_from_disk_replica() {
        let tmp = tempdir();
        let pools_base = tmp.path().join("pools");
        let p0_path = tmp.path().join("p0_meta.img");
        let pool_guid = guid(3);
        let meta = make_meta(pool_guid, "beta", ConfigPlacement::Parity);

        let p0_dev = FileDev::create_sized(&p0_path, 64 << 10).unwrap();
        let host_cfg = host_config_path(&pools_base.join(pool_guid.to_hex()));
        create_or_ensure_config_img(&host_cfg).unwrap();
        let h_dev = FileDev::open(&host_cfg, true).unwrap();

        let p0_meta_pu = meta.members[1].meta_part_uuid.unwrap();
        let _mirror = smol::block_on(ConfigMirror::format(
            vec![
                (p0_dev.clone(), ReplicaId::Disk(p0_meta_pu)),
                (h_dev.clone(), ReplicaId::Host(0)),
            ],
            meta,
        ))
        .unwrap();

        fs::write(&host_cfg, vec![0xDEu8; CONFIG_IMG_BYTES as usize]).unwrap();
        assert!(read_verified_config_img(&host_cfg).is_none());

        let expected_guid = PoolGuid::try_from(pool_guid).unwrap();
        let (reopened, report) = smol::block_on(ConfigMirror::assemble(
            vec![
                (p0_dev, ReplicaId::Disk(p0_meta_pu)),
                (h_dev, ReplicaId::Host(0)),
            ],
            Some(&expected_guid),
        ))
        .unwrap();
        assert_eq!(reopened.seqno(), 1);
        assert_eq!(reopened.current().array_name, "beta");
        assert_eq!(report.repropagated, vec![1]);
        let repaired = read_verified_config_img(&host_cfg).unwrap();
        assert_eq!(repaired.meta.array_name, "beta");
    }

    #[test]
    fn equal_dirs_scan_dedups_highest_seqno_and_enforces_selector() {
        let tmp = tempdir();
        let dir_a = tmp.path().join("host-a");
        let dir_b = tmp.path().join("host-b");

        let g1 = guid(11);
        let g2 = guid(12);
        let g_bad = guid(13);

        let p1_a = host_config_path(&dir_a.join(g1.to_hex()));
        let p1_b = host_config_path(&dir_b.join(g1.to_hex()));
        let p2_b = host_config_path(&dir_b.join(g2.to_hex()));
        for p in [&p1_a, &p1_b, &p2_b] {
            create_or_ensure_config_img(p).unwrap();
        }

        // seqno 1 on both dirs, then seqno 2 only on dir_b.
        let m1_mirror = smol::block_on(ConfigMirror::format(
            vec![
                (FileDev::open(&p1_a, true).unwrap(), ReplicaId::Host(0)),
                (FileDev::open(&p1_b, true).unwrap(), ReplicaId::Host(1)),
            ],
            make_meta(g1, "pool-one-old", ConfigPlacement::Host),
        ))
        .unwrap();
        assert_eq!(m1_mirror.seqno(), 1);
        drop(m1_mirror);

        let expected_g1 = PoolGuid::try_from(g1).unwrap();
        let mut dir_b_mirror = smol::block_on(ConfigMirror::assemble(
            vec![(FileDev::open(&p1_b, true).unwrap(), ReplicaId::Host(0))],
            Some(&expected_g1),
        ))
        .unwrap()
        .0;
        smol::block_on(dir_b_mirror.update(|m| {
            m.array_name = PoolName::new("pool-one-new").unwrap();
        }))
        .unwrap();

        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&p2_b, true).unwrap(), ReplicaId::Host(0))],
            make_meta(g2, "pool-two", ConfigPlacement::Host),
        ))
        .unwrap();

        // Corrupt third pool directory must be skipped cleanly.
        let bad_dir = dir_a.join(g_bad.to_hex());
        create_or_ensure_config_img(&host_config_path(&bad_dir)).unwrap();
        fs::write(host_config_path(&bad_dir), b"corrupt!").unwrap();

        let found = scan_host_configs_in_dirs(&[dir_a.clone(), dir_b.clone()]);
        assert_eq!(found.len(), 2);
        let found_g1 = found
            .iter()
            .find(|(_, p)| p.meta.array_guid.as_guid() == g1)
            .expect("g1 discovered");
        assert_eq!(found_g1.0, p1_b);
        assert_eq!(found_g1.1.seqno, 2);
        assert_eq!(found_g1.1.meta.array_name, "pool-one-new");

        // Equal dir scan finds pool-two in dir_b regardless of order.
        let dirs = [dir_a, dir_b];
        assert_eq!(
            lookup_host_pool("pool-two", &dirs)
                .unwrap()
                .unwrap()
                .meta
                .array_guid
                .as_guid(),
            g2
        );
        assert_eq!(
            lookup_host_pool(&g1.to_string(), &dirs)
                .unwrap()
                .unwrap()
                .meta
                .array_name,
            "pool-one-new"
        );
        assert_eq!(
            lookup_host_pool(&g1.to_hex()[..8], &dirs)
                .unwrap()
                .unwrap()
                .meta
                .array_guid
                .as_guid(),
            g1
        );

        // Empty / whitespace selector MUST error (no auto-pick-single-pool).
        assert!(lookup_host_pool("", &dirs).is_err());
        assert!(lookup_host_pool("   ", &dirs).is_err());
        assert!(!matches_pool_selector("", "", &g1));
        assert!(find_raw_host_config_imgs(&dirs, "").is_empty());
        assert!(scan_host_configs(&tmp.path().join("does_not_exist")).is_empty());
    }

    #[test]
    fn lookup_host_pool_three_tier_matching_and_ambiguity() {
        let tmp = tempdir();
        let dir_a = tmp.path().join("dir-a");
        let dir_b = tmp.path().join("dir-b");

        let g_a = Guid([
            0xab, 0xcd, 0x11, 0x22, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x01,
        ]);
        let g_b = Guid([
            0xab, 0xcd, 0x11, 0x22, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x02,
        ]);
        // Pool whose name equals g_a's hex prefix to verify name > guid > prefix precedence.
        let p_a = host_config_path(&dir_a.join(g_a.to_hex()));
        let p_b = host_config_path(&dir_b.join(g_b.to_hex()));
        for p in [&p_a, &p_b] {
            create_or_ensure_config_img(p).unwrap();
        }
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&p_a, true).unwrap(), ReplicaId::Host(0))],
            make_meta(g_a, "alpha", ConfigPlacement::Host),
        ))
        .unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&p_b, true).unwrap(), ReplicaId::Host(0))],
            make_meta(g_b, "abcd1122", ConfigPlacement::Host),
        ))
        .unwrap();

        let dirs = [dir_a, dir_b];
        // Tier 1: exact name wins even when it also matches both GUIDs as prefix.
        assert_eq!(
            lookup_host_pool("abcd1122", &dirs)
                .unwrap()
                .unwrap()
                .meta
                .array_guid
                .as_guid(),
            g_b
        );
        // Tier 2: exact full GUID (dashed or hex, case-insensitive).
        assert_eq!(
            lookup_host_pool(&g_a.to_string().to_ascii_uppercase(), &dirs)
                .unwrap()
                .unwrap()
                .meta
                .array_guid
                .as_guid(),
            g_a
        );
        // Tier 3: ambiguous prefix errors.
        let err = lookup_host_pool("abcd11", &dirs).expect_err("ambiguous prefix must error");
        assert!(format!("{err:#}").contains("ambiguous"), "got: {err:#}");
        // Single-pool directory still rejects empty selector.
        let single_dir = [p_a.parent().unwrap().parent().unwrap().to_path_buf()];
        assert!(lookup_host_pool("", &single_dir).is_err());
        assert!(
            lookup_host_pool("nonexistent", &single_dir)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn find_raw_host_config_imgs_matches_corrupt_config_by_prefix_and_dedups() {
        let tmp = tempdir();
        let dir_a = tmp.path().join("pools");
        let dir_link = tmp.path().join("pools_link");
        let g = Guid([
            0xde, 0xad, 0xbe, 0xef, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x00, 0x11,
            0x22, 0x33,
        ]);
        let cfg_path = host_config_path(&dir_a.join(g.to_hex()));
        create_or_ensure_config_img(&cfg_path).unwrap();
        fs::write(&cfg_path, vec![0xFFu8; CONFIG_IMG_BYTES as usize]).unwrap();
        assert!(read_verified_config_img(&cfg_path).is_none());

        std::os::unix::fs::symlink(&dir_a, &dir_link).unwrap();
        let found = find_raw_host_config_imgs(&[dir_a.clone(), dir_a, dir_link], "dead-beef");
        assert_eq!(found, vec![cfg_path]);
    }

    #[test]
    fn scan_host_configs_in_dirs_ignores_legacy_flat_config_img() {
        let tmp = tempdir();
        let dir = tmp.path().join("pools");
        let g = guid(91);
        let flat_cfg = host_config_path(&dir);
        create_or_ensure_config_img(&flat_cfg).unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&flat_cfg, true).unwrap(), ReplicaId::Host(0))],
            make_meta(g, "legacy-flat", ConfigPlacement::Host),
        ))
        .unwrap();

        assert!(scan_host_configs_in_dirs(&[dir]).is_empty());
    }
}
