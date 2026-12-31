//! Host-side `1 MiB` `config.img` replica helpers and unprivileged offline pool
//! config scanning in the host config directory.
//!
//! Layout and durability contract:
//! - Default base directory: `/var/lib/ferraid/pools` (`$FERRAID_VAR_DIR/pools`),
//!   overridable by a single optional `--host-config-dir <DIR>`.
//! - Each pool holds `<dir>/<pool_guid_hex>/config.img` (`0750 root:ferraid-mon`
//!   dir, `0640 root:ferraid-mon` file).
//! - `config.img` is a `1 MiB` dual-slot (`512 KiB` A/B) config file
//!   (`CONFIG_MIN_BYTES`), identical in format to GPT Partition 2.
//! - Offline read-only discovery (`scan_host_configs`, `read_verified_config_img`)
//!   opens `config.img` via `open_inspect_backing` (never `LOCK_EX`) so it works
//!   concurrently against a running daemon.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use ferraid_core::blockdev::BlockDev;
use ferraid_core::config_store::{DecodedConfigPage, read_best_lockless};
use ferraid_core::format::config_page::CONFIG_MIN_BYTES;
use ferraid_core::meta::{Guid, PoolGuid, PoolName};

use crate::disk::device::{InspectBacking, is_not_found, open_inspect_backing};
use crate::disk::fs_atomic::{EnsureFileResult, ensure_sized_regular_file, mon_group_gid};
use crate::disk::select::select_by_pool_selector;

/// Production base directory for host-side pool config replicas.
pub const DEFAULT_POOLS_DIR: &str = "/var/lib/ferraid/pools";

/// `1 MiB` dual-slot `Config` file inside a pool directory (`CONFIG_MIN_BYTES`).
pub const CONFIG_IMG_FILENAME: &str = "config.img";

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

/// Normalize optional host config directory, falling back to
/// [`default_host_pools_dir`] when `None`.
pub fn resolve_host_config_dir(dir: Option<&Path>) -> PathBuf {
    match dir {
        Some(d) => d.components().collect(),
        None => default_host_pools_dir(),
    }
}

/// Path to `config.img` inside `pool_dir`.
pub fn host_config_path(pool_dir: &Path) -> PathBuf {
    pool_dir.join(CONFIG_IMG_FILENAME)
}

/// Construct `<dir>/<pool_guid_hex>/config.img` for `pool_guid` in the resolved
/// host config directory.
pub fn host_config_path_for_pool(host_config_dir: Option<&Path>, pool_guid: Guid) -> PathBuf {
    host_config_path(&resolve_host_config_dir(host_config_dir).join(pool_guid.to_hex()))
}

/// Effective root directory for daemon-owned intent files and `checkpoints.state`.
/// Uses `override_dir` when supplied, otherwise falls back to
/// `resolve_host_config_dir(host_config_dir)`.
pub fn effective_intent_dir(
    override_dir: Option<&Path>,
    host_config_dir: Option<&Path>,
) -> PathBuf {
    if let Some(dir) = override_dir {
        return dir.to_path_buf();
    }
    resolve_host_config_dir(host_config_dir)
}

/// Path to a parity member's daemon-owned host intent file:
/// `<intent_dir>/<pool_id>/intent_<member_id>.img`.
pub fn pool_intent_path(intent_dir: &Path, pool_id: &str, member_id: &str) -> PathBuf {
    intent_dir
        .join(pool_id)
        .join(format!("intent_{member_id}.img"))
}

/// Ensure the parent directory (`0750`, best-effort `ferraid-mon` group) and
/// `>= 1 MiB` `config.img` (`0640`, best-effort `ferraid-mon` group) exist and
/// are preallocated (never truncating larger existing files) BEFORE opening
/// via `FileDev` / `UringDev`.
pub fn create_or_ensure_config_img(path: &Path) -> Result<EnsureFileResult> {
    let _parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow::anyhow!("config.img path has no parent: {}", path.display()))?;
    let gid = mon_group_gid();
    ensure_sized_regular_file(path, CONFIG_MIN_BYTES, FILE_MODE, DIR_MODE, gid, gid, true)
        .with_context(|| format!("ensure host config.img {}", path.display()))
}

/// Read and authenticate `path` as a `config.img` belonging to `expected_guid`
/// (strictly lockless, returning `None` for the all-zero GUID).
pub fn read_verified_config_img_for_pool(
    path: &Path,
    expected_guid: Guid,
) -> Option<DecodedConfigPage> {
    let expect = PoolGuid::try_from(expected_guid).ok()?;
    read_verified_config_img_inner(path, Some(&expect))
}

/// Return the [`PoolGuid`] of any existing local pool in `host_dir` whose
/// `array_name` matches `name`, ignoring `exclude_guid` when provided.
pub fn find_host_pool_name_collision(
    host_dir: &Path,
    name: &PoolName,
    exclude_guid: Option<PoolGuid>,
) -> Option<PoolGuid> {
    scan_host_configs(host_dir)
        .into_iter()
        .find(|(_, page)| {
            page.meta.array_name == *name && Some(page.meta.array_guid) != exclude_guid
        })
        .map(|(_, page)| page.meta.array_guid)
}

// ---- Offline read-only discovery & selector matching -----------------------

fn read_verified_config_img_inner(
    path: &Path,
    expect_guid: Option<&PoolGuid>,
) -> Option<DecodedConfigPage> {
    let dev = match open_inspect_backing(path).and_then(InspectBacking::into_file_dev) {
        Ok(d) => d,
        Err(e) if is_not_found(&e) => return None,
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
    match smol::block_on(read_best_lockless(&dev, expect_guid)) {
        Ok(opt) => opt,
        Err(e) => {
            log::error!("failed to decode host config {}: {e}", path.display());
            None
        }
    }
}

/// Read and authenticate the best valid [`DecodedConfigPage`] from a
/// `config.img` file WITHOUT acquiring `LOCK_EX` (safe concurrently against a
/// running daemon).
pub fn read_verified_config_img(path: &Path) -> Option<DecodedConfigPage> {
    read_verified_config_img_inner(path, None)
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

/// Look up a single pool matching non-empty `selector` in the resolved host
/// config directory using 3-tier precedence:
/// exact pool name -> exact full GUID -> unique `>= 4`-char hex GUID prefix.
///
/// Never auto-picks a single pool when `selector` is empty or does not match.
pub fn lookup_host_pool(
    selector: &str,
    host_config_dir: Option<&Path>,
) -> Result<Option<DecodedConfigPage>> {
    let trimmed = selector.trim();
    if trimmed.is_empty() {
        bail!("pool selector must not be empty");
    }
    let dir = resolve_host_config_dir(host_config_dir);
    let configs = scan_host_configs(&dir);
    find_host_pool(&configs, trimmed).map(|opt| opt.cloned())
}

/// Find raw `<pool_guid>/config.img` files in the resolved host config
/// directory whose directory name matches `selector` by exact full hex GUID or
/// `>= 4`-char hex prefix, even if both config slots are zeroed or corrupt.
pub fn find_raw_host_config_imgs(host_config_dir: Option<&Path>, selector: &str) -> Vec<PathBuf> {
    let trimmed = selector.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let dir = resolve_host_config_dir(host_config_dir);
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut subdirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| p.is_dir())
        .collect();
    subdirs.sort();

    let mut out = Vec::new();
    for subdir in subdirs {
        let Some(name) = subdir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if matches_pool_selector_hex(trimmed, "", name) {
            let cfg = host_config_path(&subdir);
            if cfg.is_file() {
                out.push(cfg);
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
        return pool_guid_hex
            .get(..q_hex.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(&q_hex));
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

    let matches = select_by_pool_selector(
        configs
            .iter()
            .map(|(_, p)| (p.meta.array_guid.as_guid(), p.meta.array_name.as_str())),
        query,
    );
    match matches.as_slice() {
        [] => Ok(None),
        [(guid, _)] => Ok(configs
            .iter()
            .find(|(_, p)| p.meta.array_guid.as_guid() == *guid)
            .map(|(_, p)| p)),
        many => {
            if many.iter().all(|(g, _)| *g == many[0].0) {
                let guid = many[0].0;
                return Ok(configs
                    .iter()
                    .find(|(_, p)| p.meta.array_guid.as_guid() == guid)
                    .map(|(_, p)| p));
            }
            if many.iter().all(|(_, name)| name == query) {
                return Err(crate::disk::select::PoolSelectError::Ambiguous(format!(
                    "multiple host-registered pools named '{query}'; disambiguate by GUID prefix"
                ))
                .into());
            }
            let cands: Vec<String> = many
                .iter()
                .map(|(g, name)| format!("{name} ({})", g.short_hex()))
                .collect();
            Err(crate::disk::select::PoolSelectError::Ambiguous(format!(
                "ambiguous pool GUID prefix '{query}' matches {} pools: {}",
                many.len(),
                cands.join(", ")
            ))
            .into())
        }
    }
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
        MemberState, PoolGuid, PoolName,
    };
    use ferraid_core::parity::{DataSlot, ParityKind};
    use std::os::unix::fs::PermissionsExt;

    fn guid(seed: u8) -> Guid {
        let mut b = [0u8; 16];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = seed.wrapping_mul(31).wrapping_add(i as u8);
        }
        Guid(b)
    }

    fn make_meta(pool_guid: Guid, pool_name: &str, placement: ConfigPlacement) -> ArrayMeta {
        let has_cfg = placement.has_disk_config();
        ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            config_placement: placement,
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
                    has_cfg.then(|| ferraid_core::meta::MetaPartUuid::try_from(guid(11)).unwrap()),
                ),
                MemberMeta::new_parity(
                    ferraid_core::meta::PayloadPartUuid::try_from(guid(20)).unwrap(),
                    ParityKind::P,
                    MemberState::Ok,
                    16 << 20,
                    0,
                    has_cfg.then(|| ferraid_core::meta::MetaPartUuid::try_from(guid(21)).unwrap()),
                    None,
                ),
            ],
        }
    }

    #[test]
    fn resolve_host_config_dir_defaults_and_normalizes() {
        let a = PathBuf::from("/tmp/ferraid-a");
        let a_slash = PathBuf::from("/tmp/ferraid-a/");

        assert_eq!(resolve_host_config_dir(None), default_host_pools_dir());
        assert_eq!(resolve_host_config_dir(Some(&a_slash)), a);

        let g = guid(5);
        assert_eq!(
            host_config_path_for_pool(Some(&a), g),
            a.join(g.to_hex()).join(CONFIG_IMG_FILENAME),
        );
        assert_eq!(effective_intent_dir(None, Some(&a)), a);
        assert_eq!(
            effective_intent_dir(Some(Path::new("/mnt/intent")), Some(&a)),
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
        assert_eq!(fs::metadata(&cfg_path).unwrap().len(), CONFIG_MIN_BYTES);

        let reactor = UringReactor::new(16).unwrap();
        let udev = UringDev::open(&cfg_path, reactor.clone()).unwrap();
        assert_eq!(udev.len_bytes(), CONFIG_MIN_BYTES);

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
        let meta = make_meta(pool_guid, "beta", ConfigPlacement::OnDisk);

        let p0_dev = FileDev::create_sized(&p0_path, CONFIG_MIN_BYTES).unwrap();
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

        fs::write(&host_cfg, vec![0xDEu8; CONFIG_MIN_BYTES as usize]).unwrap();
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
    fn scan_and_lookup_host_pool_enforces_selector_and_skips_corrupt() {
        let tmp = tempdir();
        let dir = tmp.path().join("pools");

        let g1 = guid(11);
        let g2 = guid(12);
        let g_bad = guid(13);

        let p1 = host_config_path(&dir.join(g1.to_hex()));
        let p2 = host_config_path(&dir.join(g2.to_hex()));
        for p in [&p1, &p2] {
            create_or_ensure_config_img(p).unwrap();
        }
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&p1, true).unwrap(), ReplicaId::Host(0))],
            make_meta(g1, "pool-one", ConfigPlacement::Host),
        ))
        .unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&p2, true).unwrap(), ReplicaId::Host(0))],
            make_meta(g2, "pool-two", ConfigPlacement::Host),
        ))
        .unwrap();

        // Corrupt third pool directory must be skipped cleanly.
        let bad_dir = dir.join(g_bad.to_hex());
        create_or_ensure_config_img(&host_config_path(&bad_dir)).unwrap();
        fs::write(host_config_path(&bad_dir), b"corrupt!").unwrap();

        let found = scan_host_configs(&dir);
        assert_eq!(found.len(), 2);

        assert_eq!(
            lookup_host_pool("pool-two", Some(&dir))
                .unwrap()
                .unwrap()
                .meta
                .array_guid
                .as_guid(),
            g2
        );
        assert_eq!(
            lookup_host_pool(&g1.to_string(), Some(&dir))
                .unwrap()
                .unwrap()
                .meta
                .array_name,
            "pool-one"
        );
        assert_eq!(
            lookup_host_pool(&g1.to_hex()[..8], Some(&dir))
                .unwrap()
                .unwrap()
                .meta
                .array_guid
                .as_guid(),
            g1
        );

        // Empty / whitespace selector MUST error (no auto-pick-single-pool).
        let empty_err = lookup_host_pool("", Some(&dir)).unwrap_err();
        assert!(
            format!("{empty_err:#}").contains("must not be empty"),
            "got: {empty_err:#}"
        );
        let ws_err = lookup_host_pool("   ", Some(&dir)).unwrap_err();
        assert!(
            format!("{ws_err:#}").contains("must not be empty"),
            "got: {ws_err:#}"
        );
        assert!(!matches_pool_selector("", "", &g1));
        assert!(find_raw_host_config_imgs(Some(&dir), "").is_empty());
        assert!(scan_host_configs(&tmp.path().join("does_not_exist")).is_empty());
    }

    #[test]
    fn lookup_host_pool_three_tier_matching_and_ambiguity() {
        let tmp = tempdir();
        let dir = tmp.path().join("pools");

        let g_a = Guid([
            0xab, 0xcd, 0x11, 0x22, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x01,
        ]);
        let g_b = Guid([
            0xab, 0xcd, 0x11, 0x22, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x02,
        ]);
        // Pool whose name equals g_a's hex prefix to verify name > guid > prefix precedence.
        let p_a = host_config_path(&dir.join(g_a.to_hex()));
        let p_b = host_config_path(&dir.join(g_b.to_hex()));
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

        // Tier 1: exact name wins even when it also matches both GUIDs as prefix.
        assert_eq!(
            lookup_host_pool("abcd1122", Some(&dir))
                .unwrap()
                .unwrap()
                .meta
                .array_guid
                .as_guid(),
            g_b
        );
        // Tier 2: exact full GUID (dashed or hex, case-insensitive).
        assert_eq!(
            lookup_host_pool(&g_a.to_string().to_ascii_uppercase(), Some(&dir))
                .unwrap()
                .unwrap()
                .meta
                .array_guid
                .as_guid(),
            g_a
        );
        // Tier 3: ambiguous prefix errors.
        let err = lookup_host_pool("abcd11", Some(&dir)).expect_err("ambiguous prefix must error");
        assert!(format!("{err:#}").contains("ambiguous"), "got: {err:#}");
        assert!(
            lookup_host_pool("nonexistent", Some(&dir))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn find_raw_host_config_imgs_matches_corrupt_config_by_prefix() {
        let tmp = tempdir();
        let dir = tmp.path().join("pools");
        let g = Guid([
            0xde, 0xad, 0xbe, 0xef, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x00, 0x11,
            0x22, 0x33,
        ]);
        let cfg_path = host_config_path(&dir.join(g.to_hex()));
        create_or_ensure_config_img(&cfg_path).unwrap();
        fs::write(&cfg_path, vec![0xFFu8; CONFIG_MIN_BYTES as usize]).unwrap();
        assert!(read_verified_config_img(&cfg_path).is_none());

        let found = find_raw_host_config_imgs(Some(&dir), "dead-beef");
        assert_eq!(found, vec![cfg_path]);
    }

    #[test]
    fn scan_host_configs_ignores_legacy_flat_config_img() {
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

        assert!(scan_host_configs(&dir).is_empty());
    }

    #[test]
    fn read_verified_config_img_for_pool_filters_by_guid_per_slot_and_rejects_zero() {
        use ferraid_core::config_store::write_slot;
        use ferraid_core::meta::Hash128;

        let tmp = tempdir();
        let g_a = guid(51);
        let g_b = guid(52);
        let cfg = host_config_path(&tmp.path().join(g_a.to_hex()));
        create_or_ensure_config_img(&cfg).unwrap();

        let dev = FileDev::open(&cfg, true).unwrap();
        let meta_a = make_meta(g_a, "pool-a", ConfigPlacement::Host);
        let meta_b = make_meta(g_b, "pool-b", ConfigPlacement::Host);
        // Slot 0 = pool A at seqno 2; Slot 1 = pool B at higher seqno 10.
        smol::block_on(async {
            write_slot(&dev, 0, 2, 2, Hash128::ZERO, &meta_a)
                .await
                .unwrap();
            write_slot(&dev, 1, 10, 10, Hash128::ZERO, &meta_b)
                .await
                .unwrap();
        });
        drop(dev);

        // Zero GUID always returns None.
        assert!(read_verified_config_img_for_pool(&cfg, Guid::ZERO).is_none());
        // Direct per-slot expect_guid finds pool A in slot 0 despite pool B having seqno 10 in slot 1.
        let found_a = read_verified_config_img_for_pool(&cfg, g_a)
            .expect("must find pool A slot despite higher-seqno pool B in other slot");
        assert_eq!(found_a.meta.array_guid.as_guid(), g_a);
        assert_eq!(found_a.seqno, 2);
        let found_b = read_verified_config_img_for_pool(&cfg, g_b).unwrap();
        assert_eq!(found_b.meta.array_guid.as_guid(), g_b);
        assert_eq!(found_b.seqno, 10);
    }

    #[test]
    fn read_verified_config_img_raw_scan_and_find_host_pool_edge_cases() {
        let tmp = tempdir();
        let dir = tmp.path().join("pools");
        fs::create_dir_all(&dir).unwrap();

        // 1. read_verified_config_img handles missing file, non-file (directory),
        //    and undersized regular file cleanly as None.
        assert!(read_verified_config_img(&dir.join("missing.img")).is_none());
        assert!(read_verified_config_img(&dir).is_none());
        let tiny = tmp.path().join("tiny.img");
        fs::write(&tiny, b"short").unwrap();
        assert!(read_verified_config_img(&tiny).is_none());

        // 2. find_raw_host_config_imgs handles missing base dir, non-matching subdir,
        //    matching subdir without config.img, and non-ASCII queries.
        assert!(
            find_raw_host_config_imgs(Some(&tmp.path().join("no-such-dir")), "abcd").is_empty()
        );
        assert_eq!(normalized_hex_prefix("héllo"), None);
        let empty_match_dir = dir.join("abcd0000111122223333444455556666");
        fs::create_dir_all(&empty_match_dir).unwrap();
        let other_dir = dir.join("99990000111122223333444455556666");
        fs::create_dir_all(&other_dir).unwrap();
        fs::write(host_config_path(&other_dir), b"x").unwrap();
        assert!(find_raw_host_config_imgs(Some(&dir), "abcd").is_empty());
        assert_eq!(
            find_raw_host_config_imgs(Some(&dir), "9999"),
            vec![host_config_path(&other_dir)]
        );

        // 3. find_host_pool: empty selector, duplicate-GUID dedup, duplicate-name ambiguity,
        //    and find_host_pool_name_collision with/without exclude_guid.
        let g1 = guid(61);
        let g2 = guid(62);
        let p1 = host_config_path(&dir.join(g1.to_hex()));
        let p2 = host_config_path(&dir.join(g2.to_hex()));
        create_or_ensure_config_img(&p1).unwrap();
        create_or_ensure_config_img(&p2).unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&p1, true).unwrap(), ReplicaId::Host(0))],
            make_meta(g1, "dupname", ConfigPlacement::Host),
        ))
        .unwrap();
        smol::block_on(ConfigMirror::format(
            vec![(FileDev::open(&p2, true).unwrap(), ReplicaId::Host(0))],
            make_meta(g2, "dupname", ConfigPlacement::Host),
        ))
        .unwrap();

        let page1 = read_verified_config_img(&p1).unwrap();
        let page2 = read_verified_config_img(&p2).unwrap();

        // Empty query rejected directly by find_host_pool.
        assert!(find_host_pool(&[], "  ").is_err());

        // Duplicate entries for the exact same pool GUID deduplicate to Ok(Some).
        let dup_same_guid = vec![(p1.clone(), page1.clone()), (p1.clone(), page1.clone())];
        let deduped = find_host_pool(&dup_same_guid, "dupname").unwrap().unwrap();
        assert_eq!(deduped.meta.array_guid.as_guid(), g1);

        // Two distinct GUIDs sharing the same pool name produce Ambiguous error.
        let same_name = vec![(p1, page1), (p2, page2)];
        let err = find_host_pool(&same_name, "dupname")
            .expect_err("duplicate pool name across distinct GUIDs must error");
        assert!(
            matches!(
                err.downcast_ref::<crate::disk::select::PoolSelectError>(),
                Some(crate::disk::select::PoolSelectError::Ambiguous(msg))
                    if msg.contains("multiple host-registered pools named 'dupname'")
            ),
            "unexpected error: {err:#}"
        );

        // find_host_pool_name_collision respects exclude_guid.
        let name = PoolName::new("dupname").unwrap();
        let pg1 = PoolGuid::try_from(g1).unwrap();
        let pg2 = PoolGuid::try_from(g2).unwrap();
        assert!(find_host_pool_name_collision(&dir, &name, None).is_some());
        assert_eq!(
            find_host_pool_name_collision(&dir, &name, Some(pg1)),
            Some(pg2)
        );
        let unique = PoolName::new("no-collision").unwrap();
        assert_eq!(find_host_pool_name_collision(&dir, &unique, None), None);
    }
}
