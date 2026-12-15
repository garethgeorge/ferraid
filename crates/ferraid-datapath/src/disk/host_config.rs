//! POSIX [`HostConfigStore`] implementation (`PosixHostConfigStore`), peer backup
//! directory list (`mirrors.conf`), and unprivileged pool config scanning.
//!
//! Layout and durability contract:
//! - Default per-pool directory: `/var/lib/ferraid/pools/<pool_guid_hex>/` (`0750 root:ferraid-mon`)
//! - Additional peer backup directories: `<peer_dir>/<pool_guid_hex>/` (same 2PC layout)
//! - Atomic crash-safe files (`0640 root:ferraid-mon`) in every peer directory:
//!   - `config.json` (`CommitPhase::Committed`)
//!   - `config.tentative.json` (`CommitPhase::Tentative`, present only during 2PC Phase 1)
//!   - `mirrors.conf` (host-local additional peer backup base directories in entry 0's pool dir)
//! - All [`HostConfigStore`] operations execute through [`unblock_with_timeout`] so
//!   stalled or dead mountpoints fail cleanly with `ETIMEDOUT` instead of wedging
//!   the single-threaded coordinator reactor.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use ferraid_core::blockdev::DevError;
use ferraid_core::config_store::{CommitPhase, ConfigEnvelope, HostConfigStore};
use ferraid_core::meta::{Guid, MetadataMode};

use crate::disk::fs_atomic::{
    atomic_write_with_group, ensure_dir_mode_with_group, mon_group_gid, remove_file_synced,
};
use crate::offload::{OffloadError, unblock_with_timeout};

/// Production base directory for host-side pool config replicas.
pub const DEFAULT_POOLS_DIR: &str = "/var/lib/ferraid/pools";

/// Committed `ConfigEnvelope` filename inside a pool directory.
pub const CONFIG_FILENAME: &str = "config.json";

/// Phase-1 tentative `ConfigEnvelope` filename inside a pool directory.
pub const TENTATIVE_FILENAME: &str = "config.tentative.json";

/// Host-local peer backup directory list inside the primary pool directory.
pub const MIRRORS_CONF_FILENAME: &str = "mirrors.conf";

/// Optional pointer file inside `<pool_dir>` naming an operator-configured
/// `--intent-log-dir` for external intent logs (supported uniformly in both
/// [`MetadataMode::Gpt`] and [`MetadataMode::External`]).
pub const META_DIR_LINK_FILENAME: &str = "meta_dir.link";

/// Environment variable overriding the `/var/lib/ferraid` base directory
/// (`$FERRAID_VAR_DIR/pools`).
pub const FERRAID_VAR_DIR_ENV: &str = "FERRAID_VAR_DIR";

/// Default bounded timeout for offloaded POSIX host-config operations.
pub const DEFAULT_IO_TIMEOUT: Duration = Duration::from_secs(5);

const DIR_MODE: u32 = 0o750;
const FILE_MODE: u32 = 0o640;

/// Single-directory POSIX filesystem-backed [`HostConfigStore`] replica for one pool.
///
/// Stores pretty-printed, self-verifying [`ConfigEnvelope`] JSON files under
/// `<base_dir>/<pool_guid_hex>/` using atomic `tmp -> fchmod -> sync_data ->
/// rename -> fsync(dir)` updates. Every [`HostConfigStore`] operation runs off the
/// caller thread via [`unblock_with_timeout`] so a wedged mountpoint times out
/// cleanly as a transient `DevError` instead of stalling the reactor.
#[derive(Debug, Clone)]
pub struct PosixHostConfigStore {
    pool_dir: PathBuf,
    io_timeout: Duration,
}

impl PosixHostConfigStore {
    /// Store under `host_pools_dir(None)/<pool_guid_hex>/`.
    pub fn new(pool_guid: Guid) -> Self {
        Self::in_base_dir(host_pools_dir(None), pool_guid)
    }

    /// Store under `<base_dir>/<pool_guid_hex>/`.
    pub fn in_base_dir(base_dir: impl AsRef<Path>, pool_guid: Guid) -> Self {
        Self::from_pool_dir(base_dir.as_ref().join(pool_guid.to_hex()))
    }

    /// Store directly at an explicit per-pool directory `pool_dir`.
    pub fn from_pool_dir(pool_dir: impl Into<PathBuf>) -> Self {
        Self {
            pool_dir: pool_dir.into(),
            io_timeout: DEFAULT_IO_TIMEOUT,
        }
    }

    /// Override the offloaded POSIX IO timeout in tests.
    #[cfg(test)]
    pub(crate) fn with_io_timeout(mut self, timeout: Duration) -> Self {
        self.io_timeout = timeout;
        self
    }

    /// The per-pool directory `<base_dir>/<pool_guid_hex>/`.
    pub fn pool_dir(&self) -> &Path {
        &self.pool_dir
    }

    /// Path to `config.json` inside `pool_dir`.
    pub fn config_path(&self) -> PathBuf {
        self.pool_dir.join(CONFIG_FILENAME)
    }

    /// Path to `config.tentative.json` inside `pool_dir`.
    pub fn tentative_path(&self) -> PathBuf {
        self.pool_dir.join(TENTATIVE_FILENAME)
    }

    async fn run_io<F, R>(&self, f: F) -> Result<R, DevError>
    where
        F: FnOnce() -> Result<R, DevError> + Send + 'static,
        R: Send + 'static,
    {
        match unblock_with_timeout(self.io_timeout, f).await {
            Ok(res) => res,
            Err(err) => Err(map_offload_err(err)),
        }
    }
}

impl HostConfigStore for PosixHostConfigStore {
    async fn read_committed(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        let path = self.config_path();
        self.run_io(move || read_envelope_file(&path, CommitPhase::Committed))
            .await
    }

    async fn read_tentative(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        let path = self.tentative_path();
        self.run_io(move || read_envelope_file(&path, CommitPhase::Tentative))
            .await
    }

    async fn write_tentative(&self, env: &ConfigEnvelope) -> Result<(), DevError> {
        let bytes = serialize_envelope_pretty(env)?;
        let pool_dir = self.pool_dir.clone();
        self.run_io(move || write_tentative_sync(&pool_dir, &bytes))
            .await
    }

    async fn commit(&self, env: &ConfigEnvelope) -> Result<(), DevError> {
        let bytes = serialize_envelope_pretty(env)?;
        let pool_dir = self.pool_dir.clone();
        let tent = self.tentative_path();
        self.run_io(move || write_commit_sync(&pool_dir, &tent, &bytes))
            .await
    }

    async fn discard_tentative(&self) -> Result<(), DevError> {
        let tent = self.tentative_path();
        self.run_io(move || discard_tentative_sync(&tent)).await
    }
}

fn write_tentative_sync(pool_dir: &Path, bytes: &[u8]) -> Result<(), DevError> {
    let gid = mon_group_gid();
    ensure_dir_mode_with_group(pool_dir, DIR_MODE, gid).map_err(map_anyhow_err)?;
    atomic_write_with_group(&pool_dir.join(TENTATIVE_FILENAME), bytes, FILE_MODE, gid)
        .map_err(map_anyhow_err)
}

fn write_commit_sync(pool_dir: &Path, tentative_path: &Path, bytes: &[u8]) -> Result<(), DevError> {
    let gid = mon_group_gid();
    ensure_dir_mode_with_group(pool_dir, DIR_MODE, gid).map_err(map_anyhow_err)?;
    atomic_write_with_group(&pool_dir.join(CONFIG_FILENAME), bytes, FILE_MODE, gid)
        .map_err(map_anyhow_err)?;
    remove_file_synced(tentative_path)
        .map(|_| ())
        .map_err(map_anyhow_err)
}

fn discard_tentative_sync(tentative_path: &Path) -> Result<(), DevError> {
    remove_file_synced(tentative_path)
        .map(|_| ())
        .map_err(map_anyhow_err)
}

fn map_offload_err(err: OffloadError) -> DevError {
    match err {
        OffloadError::TimedOut(_) => DevError::Io {
            errno: libc::ETIMEDOUT,
            transient: true,
        },
        OffloadError::Panicked => DevError::Io {
            errno: libc::EIO,
            transient: false,
        },
    }
}

// ---- Host directory and pool store construction helpers --------------------

fn host_pools_dir_inner(
    override_dir: Option<&Path>,
    var_dir_env: Option<std::ffi::OsString>,
) -> PathBuf {
    if let Some(dir) = override_dir {
        return dir.to_path_buf();
    }
    if let Some(var_dir) = var_dir_env
        && !var_dir.is_empty()
    {
        return PathBuf::from(var_dir).join("pools");
    }
    PathBuf::from(DEFAULT_POOLS_DIR)
}

/// Resolve the host pools base directory with precedence:
/// `override_dir` -> `$FERRAID_VAR_DIR/pools` -> [`DEFAULT_POOLS_DIR`].
pub fn host_pools_dir(override_dir: Option<&Path>) -> PathBuf {
    host_pools_dir_inner(override_dir, std::env::var_os(FERRAID_VAR_DIR_ENV))
}

/// Resolve a peer config directory to `<dir>/<pool_guid_hex>`, or `<dir>` as-is
/// if its final path component already matches `<pool_guid_hex>`.
pub fn resolve_peer_pool_dir(dir: &Path, pool_guid: Guid) -> PathBuf {
    let pool_hex = pool_guid.to_hex();
    let normalized: PathBuf = dir.components().collect();
    if normalized
        .file_name()
        .is_some_and(|name| name.to_string_lossy().eq_ignore_ascii_case(&pool_hex))
    {
        normalized
    } else {
        normalized.join(pool_hex)
    }
}

/// Construct the uniform list of [`PosixHostConfigStore`] peer replicas for `pool_guid`.
///
/// Entry 0 is always the primary store under `host_pools_dir(base_dir)/<pool_guid_hex>/`.
/// Remaining entries come from `<primary_pool_dir>/mirrors.conf` followed by `extra_dirs`,
/// each resolved via [`resolve_peer_pool_dir`] and deduplicated by `pool_dir`.
pub fn host_stores_for_pool(
    base_dir: Option<&Path>,
    pool_guid: Guid,
    extra_dirs: &[PathBuf],
) -> Result<Vec<PosixHostConfigStore>> {
    let pools_base = host_pools_dir(base_dir);
    let primary_dir: PathBuf = pools_base.join(pool_guid.to_hex()).components().collect();
    let conf_dirs = read_mirrors_conf(&primary_dir)?;

    let mut seen = vec![primary_dir.clone()];
    let mut stores = vec![PosixHostConfigStore::from_pool_dir(primary_dir)];

    for dir in conf_dirs.iter().chain(extra_dirs.iter()) {
        let peer_dir = resolve_peer_pool_dir(dir, pool_guid);
        if !seen.contains(&peer_dir) {
            seen.push(peer_dir.clone());
            stores.push(PosixHostConfigStore::from_pool_dir(peer_dir));
        }
    }
    Ok(stores)
}

/// Read `<pool_dir>/meta_dir.link` if present and non-empty (supported
/// uniformly in both [`MetadataMode::Gpt`] and [`MetadataMode::External`]).
pub fn read_meta_dir_link(pool_dir: &Path) -> Result<Option<PathBuf>> {
    let link_file = pool_dir.join(META_DIR_LINK_FILENAME);
    match fs::read_to_string(&link_file) {
        Ok(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(PathBuf::from(trimmed)))
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("read {}", link_file.display())),
    }
}

/// Atomically persist `<pool_dir>/meta_dir.link` naming an operator-configured
/// `--intent-log-dir` (uniformly for both [`MetadataMode::Gpt`] and
/// [`MetadataMode::External`]).
pub fn write_meta_dir_link(pool_dir: &Path, meta_dir: &Path) -> Result<()> {
    let gid = mon_group_gid();
    ensure_dir_mode_with_group(pool_dir, DIR_MODE, gid)
        .with_context(|| format!("create pool dir {}", pool_dir.display()))?;
    let s = meta_dir.to_str().ok_or_else(|| {
        anyhow::anyhow!("intent-log-dir is not valid UTF-8: {}", meta_dir.display())
    })?;
    let trimmed = s.trim();
    ensure!(
        !trimmed.is_empty() && !trimmed.contains('\n') && !trimmed.contains('\r'),
        "invalid intent-log-dir path: {s:?}"
    );
    let content = format!("{trimmed}\n");
    let link_path = pool_dir.join(META_DIR_LINK_FILENAME);
    atomic_write_with_group(&link_path, content.as_bytes(), FILE_MODE, gid)
        .with_context(|| format!("write {}", link_path.display()))
}

/// Resolve the external intent-log directory for `mode`:
/// - `override_meta_dir` (`Some`) -> `Some(override)` in BOTH `Gpt` and `External`
/// - `<pool_dir>/meta_dir.link` (`Some`) -> `Some(linked)` in BOTH `Gpt` and `External`
/// - Otherwise: `None` in `MetadataMode::Gpt` (intent logs live on Parity Partition 2),
///   `Some(pool_dir)` in `MetadataMode::External`.
pub fn resolve_intent_log_dir(
    mode: MetadataMode,
    pool_dir: &Path,
    override_meta_dir: Option<&Path>,
) -> Result<Option<PathBuf>> {
    if let Some(dir) = override_meta_dir {
        return Ok(Some(dir.to_path_buf()));
    }
    if let Some(linked) = read_meta_dir_link(pool_dir)? {
        return Ok(Some(linked));
    }
    match mode {
        MetadataMode::Gpt => Ok(None),
        MetadataMode::External => Ok(Some(pool_dir.to_path_buf())),
    }
}

// ---- Pool config discovery scan & mirrors.conf helpers ------------------

/// Read and verify a single `ConfigEnvelope` file (`CommitPhase::Committed`).
/// Returns `None` (with `log::error!`) if missing, unreadable, or corrupt.
pub fn read_verified_config_file(path: &Path) -> Option<ConfigEnvelope> {
    match read_envelope_file(path, CommitPhase::Committed) {
        Ok(opt) => opt,
        Err(e) => {
            log::error!("failed to read host config {}: {e}", path.display());
            None
        }
    }
}

/// Scan `<base_dir>/*/config.json` and return every valid committed
/// `(config_json_path, ConfigEnvelope)` sorted deterministically by path.
///
/// Corrupt or unreadable pool configs are logged and skipped so one damaged
/// entry never blocks listing other pools (used by unprivileged `status` / discovery).
pub fn scan_host_configs(base_dir: &Path) -> Vec<(PathBuf, ConfigEnvelope)> {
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
        let cfg_path = dir.join(CONFIG_FILENAME);
        if !cfg_path.is_file() {
            continue;
        }
        if let Some(env) = read_verified_config_file(&cfg_path) {
            out.push((cfg_path, env));
        }
    }
    out
}

/// Scan `dirs` (each treated as either a `<base_dir>` containing `<pool_guid>/config.json`
/// subdirectories or a direct `<pool_dir>` containing `config.json`) and return one
/// entry per discovered `array_guid`, picking the highest `(seqno, epoch)` (breaking ties
/// in favor of earlier entries in `dirs`).
pub fn scan_host_configs_in_dirs(dirs: &[PathBuf]) -> Vec<(PathBuf, ConfigEnvelope)> {
    let mut best_by_guid: BTreeMap<Guid, (PathBuf, ConfigEnvelope)> = BTreeMap::new();
    let mut consider = |cfg_path: PathBuf, env: ConfigEnvelope| {
        let guid = env.meta.array_guid;
        match best_by_guid.get(&guid) {
            Some((_, prev)) if (prev.seqno, prev.epoch) >= (env.seqno, env.epoch) => {}
            _ => {
                best_by_guid.insert(guid, (cfg_path, env));
            }
        }
    };

    for dir in dirs {
        let direct = dir.join(CONFIG_FILENAME);
        if direct.is_file()
            && let Some(env) = read_verified_config_file(&direct)
        {
            consider(direct, env);
        }
        for (cfg_path, env) in scan_host_configs(dir) {
            consider(cfg_path, env);
        }
    }

    let mut out: Vec<(PathBuf, ConfigEnvelope)> = best_by_guid.into_values().collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// True if `query` matches a pool's exact name, exact full 64-hex GUID
/// (case-insensitive), or a `>= 4`-character hex GUID prefix.
pub fn matches_pool_selector(query: &str, pool_name: &str, pool_guid: &Guid) -> bool {
    matches_pool_selector_hex(query, pool_name, &pool_guid.to_hex())
}

/// Like [`matches_pool_selector`], taking a pre-formatted 64-hex GUID string
/// (useful for `RuntimeMeta` where `pool_guid` is stored as hex).
pub fn matches_pool_selector_hex(query: &str, pool_name: &str, pool_guid_hex: &str) -> bool {
    if pool_name == query || pool_guid_hex.eq_ignore_ascii_case(query) {
        return true;
    }
    if query.len() >= 4 && query.len() <= 64 && query.bytes().all(|b| b.is_ascii_hexdigit()) {
        let q_lower = query.to_ascii_lowercase();
        return pool_guid_hex.to_ascii_lowercase().starts_with(&q_lower);
    }
    false
}

/// Resolve a single host pool config matching `query` with precedence:
/// exact pool name -> exact full GUID -> unique `>= 4`-char hex GUID prefix.
///
/// Returns `Ok(None)` when no config matches, and `Err` on ambiguity.
pub fn find_host_pool<'a>(
    configs: &'a [(PathBuf, ConfigEnvelope)],
    query: &str,
) -> Result<Option<&'a ConfigEnvelope>> {
    let by_name: Vec<&ConfigEnvelope> = configs
        .iter()
        .map(|(_, e)| e)
        .filter(|e| e.meta.array_name == query)
        .collect();
    if by_name.len() == 1 {
        return Ok(Some(by_name[0]));
    }
    if by_name.len() > 1 {
        bail!("multiple host-registered pools named '{query}'; disambiguate by GUID prefix");
    }

    let q_lower = query.to_ascii_lowercase();
    if let Some((_, env)) = configs
        .iter()
        .find(|(_, e)| e.meta.array_guid.to_hex() == q_lower)
    {
        return Ok(Some(env));
    }

    if query.len() >= 4 && query.len() <= 64 && query.bytes().all(|b| b.is_ascii_hexdigit()) {
        let hits: Vec<&ConfigEnvelope> = configs
            .iter()
            .map(|(_, e)| e)
            .filter(|e| e.meta.array_guid.to_hex().starts_with(&q_lower))
            .collect();
        match hits.len() {
            1 => return Ok(Some(hits[0])),
            n if n > 1 => {
                let cands: Vec<String> = hits
                    .iter()
                    .map(|e| {
                        format!(
                            "{} ({})",
                            e.meta.array_name,
                            &e.meta.array_guid.to_hex()[..12]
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

/// Read host-local peer backup base directories from `<pool_dir>/mirrors.conf`.
///
/// Returns `Ok(Vec::new())` if `mirrors.conf` does not exist. Blank lines and
/// `#`-prefixed comment lines are ignored; duplicate paths are deduplicated
/// preserving order.
pub fn read_mirrors_conf(pool_dir: &Path) -> Result<Vec<PathBuf>> {
    let path = pool_dir.join(MIRRORS_CONF_FILENAME);
    let content = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    let mut out = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let pb = PathBuf::from(trimmed);
        if !out.contains(&pb) {
            out.push(pb);
        }
    }
    Ok(out)
}

/// Atomically persist host-local peer config directories into
/// `<pool_dir>/mirrors.conf` (`0640`).
pub fn write_mirrors_conf(pool_dir: &Path, mirrors: &[PathBuf]) -> Result<()> {
    let gid = mon_group_gid();
    ensure_dir_mode_with_group(pool_dir, DIR_MODE, gid)
        .with_context(|| format!("create pool dir {}", pool_dir.display()))?;
    let mut buf = String::from("# Ferraid host-local peer config backup directories\n");
    for m in mirrors {
        let s = m
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("mirror path is not valid UTF-8: {}", m.display()))?;
        let trimmed = s.trim();
        ensure!(
            !trimmed.is_empty() && !trimmed.contains('\n') && !trimmed.contains('\r'),
            "invalid mirror path in mirrors.conf: {s:?}"
        );
        buf.push_str(trimmed);
        buf.push('\n');
    }
    let conf_path = pool_dir.join(MIRRORS_CONF_FILENAME);
    atomic_write_with_group(&conf_path, buf.as_bytes(), FILE_MODE, gid)
        .with_context(|| format!("write {}", conf_path.display()))
}

// ---- Low-level POSIX durability & verification helpers -------------------

fn map_io_err(e: io::Error) -> DevError {
    DevError::Io {
        errno: e.raw_os_error().unwrap_or(libc::EIO),
        transient: false,
    }
}

fn map_anyhow_err(e: anyhow::Error) -> DevError {
    let errno = e
        .chain()
        .find_map(|cause| {
            cause
                .downcast_ref::<io::Error>()
                .and_then(|io| io.raw_os_error())
        })
        .unwrap_or(libc::EIO);
    DevError::Io {
        errno,
        transient: false,
    }
}

fn serialize_envelope_pretty(env: &ConfigEnvelope) -> Result<Vec<u8>, DevError> {
    let mut bytes = serde_json::to_vec_pretty(env).map_err(|_| DevError::Io {
        errno: libc::EINVAL,
        transient: false,
    })?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn read_envelope_file(
    path: &Path,
    expected_phase: CommitPhase,
) -> Result<Option<ConfigEnvelope>, DevError> {
    let data = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(map_io_err(e)),
    };

    let env: ConfigEnvelope = match serde_json::from_slice(&data) {
        Ok(v) => v,
        Err(e) => {
            log::error!(
                "corrupt host config JSON at {}: {e}; ignoring",
                path.display()
            );
            return Ok(None);
        }
    };

    if env.phase != expected_phase {
        log::error!(
            "host config {} has phase {:?}, expected {:?}; ignoring",
            path.display(),
            env.phase,
            expected_phase
        );
        return Ok(None);
    }

    if let Err(reason) = env.verify_detailed() {
        log::error!("host config {} invalid: {reason}; ignoring", path.display());
        return Ok(None);
    }

    Ok(Some(env))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::tempdir;
    use ferraid_core::config_store::ConfigMirror;
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_VERSION, ArrayMeta, DataDiskIdentity, Hash128, MemberMeta, MemberRole,
        MemberState, MetadataMode, ParityScheme,
    };
    use ferraid_core::meta_region::{MetaGeometry, MetaParams};
    use std::os::unix::fs::PermissionsExt;
    use std::sync::Arc;

    fn guid(seed: u8) -> Guid {
        let mut b = [0u8; 32];
        for (i, slot) in b.iter_mut().enumerate() {
            *slot = seed.wrapping_mul(31).wrapping_add(i as u8);
        }
        Guid(b)
    }

    fn make_v2_parity_meta(
        pool_guid: Guid,
        pool_name: &str,
        part2_len: u64,
    ) -> (ArrayMeta, MetaGeometry) {
        let usable = 16 << 20;
        let region_size = 1 << 20;
        let params = MetaParams {
            config_slot_bytes: 16 << 10,
        };
        let d_geom = MetaGeometry::for_data(part2_len, params).unwrap();
        let p_geom = MetaGeometry::for_parity(part2_len, usable, region_size, params).unwrap();
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::Gpt,
            parity_scheme: ParityScheme::Native,
            array_guid: pool_guid,
            array_name: pool_name.to_string(),
            granule_size: 64 << 10,
            region_size,
            members: vec![
                MemberMeta {
                    guid: guid(10),
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: usable,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(d_geom),
                    identity: Some(DataDiskIdentity::from_part_uuid(
                        "11111111-1111-4111-8111-111111111111",
                    )),
                },
                MemberMeta {
                    guid: guid(20),
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: usable,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(p_geom),
                    identity: None,
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        meta.validate().unwrap();
        (meta, p_geom)
    }

    fn make_external_meta(pool_guid: Guid, pool_name: &str) -> ArrayMeta {
        let usable = 16 << 20;
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_VERSION,
            metadata_mode: MetadataMode::External,
            parity_scheme: ParityScheme::Native,
            array_guid: pool_guid,
            array_name: pool_name.to_string(),
            granule_size: 64 << 10,
            region_size: 1 << 20,
            members: vec![
                MemberMeta {
                    guid: guid(10),
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: usable,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(DataDiskIdentity::from_part_uuid(
                        "11111111-1111-4111-8111-111111111111",
                    )),
                },
                MemberMeta {
                    guid: guid(20),
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: usable,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(DataDiskIdentity::from_part_uuid(
                        "22222222-2222-4222-8222-222222222222",
                    )),
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        meta.validate().unwrap();
        meta
    }

    #[test]
    fn config_mirror_2pc_roundtrip_and_permissions() {
        let tmp = tempdir();
        let pools_base = tmp.path().join("pools");
        let p0_path = tmp.path().join("p0_meta.img");
        let part2_len = 256 << 10;
        let pool_guid = guid(1);
        let (meta, geom) = make_v2_parity_meta(pool_guid, "tank", part2_len);

        let dev = FileDev::create_sized(&p0_path, part2_len).unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid);

        let mirror = smol::block_on(ConfigMirror::format(
            vec![(dev.clone(), geom)],
            vec![store.clone()],
            meta,
        ))
        .unwrap();
        assert_eq!(mirror.seqno(), 1);
        assert!(store.config_path().is_file());
        assert!(!store.tentative_path().exists());

        let dir_mode = fs::metadata(store.pool_dir()).unwrap().permissions().mode() & 0o777;
        let file_mode = fs::metadata(store.config_path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, DIR_MODE);
        assert_eq!(file_mode, FILE_MODE);

        let new_seq = smol::block_on(mirror.update(|m| {
            m.array_name = "tank-renamed".into();
        }))
        .unwrap();
        assert_eq!(new_seq, 2);
        assert!(!store.tentative_path().exists());

        let (reopened, report) = smol::block_on(ConfigMirror::assemble(
            vec![(dev, geom)],
            vec![store.clone()],
            Some(&pool_guid),
        ))
        .unwrap();
        assert_eq!(reopened.seqno(), 2);
        assert_eq!(reopened.current().array_name, "tank-renamed");
        assert!(report.hosts_repropagated.is_empty());
        assert!(!report.tentative_discarded);
        assert!(!report.tentative_rolled_forward);

        let env = smol::block_on(store.read_committed()).unwrap().unwrap();
        assert_eq!(env.seqno, 2);
        assert_eq!(env.phase, CommitPhase::Committed);
        assert!(env.verify());
    }

    #[test]
    fn tentative_crash_and_discard_in_2pc() {
        let tmp = tempdir();
        let pools_base = tmp.path().join("pools");
        let d0_path = tmp.path().join("d0_meta.img");
        let p0_path = tmp.path().join("p0_meta.img");
        let part2_len = 256 << 10;
        let pool_guid = guid(2);
        let (meta, p_geom) = make_v2_parity_meta(pool_guid, "alpha", part2_len);
        let d_geom = meta.members[0].tail_geom.unwrap();

        let d0_dev = FileDev::create_sized(&d0_path, part2_len).unwrap();
        let p0_dev = FileDev::create_sized(&p0_path, part2_len).unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid);

        let _mirror = smol::block_on(ConfigMirror::format(
            vec![(d0_dev.clone(), d_geom), (p0_dev.clone(), p_geom)],
            vec![store.clone()],
            meta.clone(),
        ))
        .unwrap();

        let committed1 = smol::block_on(store.read_committed()).unwrap().unwrap();
        let mut meta2 = meta;
        meta2.array_name = "alpha-aborted".into();
        let tent_env =
            ConfigEnvelope::new(2, 10, CommitPhase::Tentative, committed1.blob_hash, meta2)
                .unwrap();
        smol::block_on(store.write_tentative(&tent_env)).unwrap();
        assert!(store.tentative_path().is_file());
        let tent_mode = fs::metadata(store.tentative_path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(tent_mode, FILE_MODE);
        assert_eq!(
            smol::block_on(store.read_tentative()).unwrap().as_ref(),
            Some(&tent_env)
        );

        let (reopened, report) = smol::block_on(ConfigMirror::assemble(
            vec![(d0_dev, d_geom), (p0_dev, p_geom)],
            vec![store.clone()],
            Some(&pool_guid),
        ))
        .unwrap();
        assert_eq!(reopened.seqno(), 1);
        assert_eq!(reopened.current().array_name, "alpha");
        assert!(report.tentative_discarded);
        assert!(!store.tentative_path().exists());

        smol::block_on(store.discard_tentative()).unwrap();
    }

    #[test]
    fn corrupt_config_json_rejected_and_repaired_from_parity() {
        let tmp = tempdir();
        let pools_base = tmp.path().join("pools");
        let p0_path = tmp.path().join("p0_meta.img");
        let part2_len = 256 << 10;
        let pool_guid = guid(3);
        let (meta, geom) = make_v2_parity_meta(pool_guid, "beta", part2_len);

        let dev = FileDev::create_sized(&p0_path, part2_len).unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid);
        let _mirror = smol::block_on(ConfigMirror::format(
            vec![(dev.clone(), geom)],
            vec![store.clone()],
            meta,
        ))
        .unwrap();

        fs::write(store.config_path(), b"{ not valid json").unwrap();
        assert!(smol::block_on(store.read_committed()).unwrap().is_none());

        let env = ConfigEnvelope::new(
            1,
            1,
            CommitPhase::Committed,
            Hash128::ZERO,
            make_v2_parity_meta(pool_guid, "beta", part2_len).0,
        )
        .unwrap();
        let mut tampered = env.clone();
        tampered.meta.array_name = "evil-tamper".into();
        fs::write(
            store.config_path(),
            serde_json::to_vec_pretty(&tampered).unwrap(),
        )
        .unwrap();
        assert!(smol::block_on(store.read_committed()).unwrap().is_none());

        let mut bad_env_hash = env.clone();
        bad_env_hash.envelope_hash.0[0] ^= 0xFF;
        fs::write(
            store.config_path(),
            serde_json::to_vec_pretty(&bad_env_hash).unwrap(),
        )
        .unwrap();
        assert!(smol::block_on(store.read_committed()).unwrap().is_none());

        let wrong_phase = ConfigEnvelope::new(
            1,
            1,
            CommitPhase::Tentative,
            Hash128::ZERO,
            make_v2_parity_meta(pool_guid, "beta", part2_len).0,
        )
        .unwrap();
        fs::write(
            store.config_path(),
            serde_json::to_vec_pretty(&wrong_phase).unwrap(),
        )
        .unwrap();
        assert!(smol::block_on(store.read_committed()).unwrap().is_none());

        let (reopened, report) = smol::block_on(ConfigMirror::assemble(
            vec![(dev, geom)],
            vec![store.clone()],
            Some(&pool_guid),
        ))
        .unwrap();
        assert_eq!(reopened.seqno(), 1);
        assert_eq!(reopened.current().array_name, "beta");
        assert_eq!(report.hosts_repropagated, vec![0]);
        let repaired = smol::block_on(store.read_committed()).unwrap().unwrap();
        assert_eq!(repaired.meta.array_name, "beta");
    }

    #[test]
    fn always_async_io_and_timeout_behavior() {
        let tmp = tempdir();
        let pools_base = tmp.path().join("pools");
        let pool_guid = guid(4);
        let meta = make_external_meta(pool_guid, "async-pool");
        let env = ConfigEnvelope::new(1, 1, CommitPhase::Committed, Hash128::ZERO, meta).unwrap();

        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid);
        smol::block_on(store.write_tentative(&env)).unwrap();
        smol::block_on(store.commit(&env)).unwrap();
        assert_eq!(
            smol::block_on(store.read_committed()).unwrap(),
            Some(env.clone())
        );
        assert!(smol::block_on(store.read_tentative()).unwrap().is_none());

        // Zero timeout on an offloaded operation fails cleanly with transient ETIMEDOUT.
        let zero_timeout = store.clone().with_io_timeout(Duration::ZERO);
        let err = smol::block_on(zero_timeout.commit(&env)).unwrap_err();
        assert!(matches!(
            err,
            DevError::Io {
                errno,
                transient: true,
            } if errno == libc::ETIMEDOUT
        ));

        // Direct timeout mapping preserves transient ETIMEDOUT semantics.
        assert_eq!(
            map_offload_err(OffloadError::TimedOut(Duration::from_millis(5))),
            DevError::Io {
                errno: libc::ETIMEDOUT,
                transient: true,
            }
        );
        assert_eq!(
            map_offload_err(OffloadError::Panicked),
            DevError::Io {
                errno: libc::EIO,
                transient: false,
            }
        );
    }

    #[test]
    fn scan_host_configs_in_dirs_dedups_highest_seqno_and_mirrors_conf() {
        let tmp = tempdir();
        let pools_base = tmp.path().join("pools");
        let peer_base = tmp.path().join("backup");

        let g1 = guid(11);
        let g2 = guid(12);
        let g_bad = guid(13);

        let (m1_old, _) = make_v2_parity_meta(g1, "pool-one-old", 256 << 10);
        let (m1_new, _) = make_v2_parity_meta(g1, "pool-one-new", 256 << 10);
        let (m2, _) = make_v2_parity_meta(g2, "pool-two", 256 << 10);
        let e1_old =
            ConfigEnvelope::new(1, 1, CommitPhase::Committed, Hash128::ZERO, m1_old).unwrap();
        let e1_new =
            ConfigEnvelope::new(2, 3, CommitPhase::Committed, Hash128::ZERO, m1_new).unwrap();
        let e2 = ConfigEnvelope::new(3, 5, CommitPhase::Committed, Hash128::ZERO, m2).unwrap();

        let s1_primary = PosixHostConfigStore::in_base_dir(&pools_base, g1);
        let s1_peer = PosixHostConfigStore::in_base_dir(&peer_base, g1);
        let s2 = PosixHostConfigStore::in_base_dir(&pools_base, g2);
        smol::block_on(s1_primary.commit(&e1_old)).unwrap();
        smol::block_on(s1_peer.commit(&e1_new)).unwrap();
        smol::block_on(s2.commit(&e2)).unwrap();

        // Corrupt third pool directory must be skipped, not abort scan.
        let bad_dir = pools_base.join(g_bad.to_hex());
        fs::create_dir_all(&bad_dir).unwrap();
        fs::write(bad_dir.join(CONFIG_FILENAME), b"corrupt!").unwrap();

        let single = scan_host_configs(&pools_base);
        assert_eq!(single.len(), 2);

        // Multi-dir scan picks the higher (seqno, epoch) replica from peer_base for g1.
        let found = scan_host_configs_in_dirs(&[pools_base.clone(), peer_base.clone()]);
        assert_eq!(found.len(), 2);
        let found_g1 = found
            .iter()
            .find(|(_, e)| e.meta.array_guid == g1)
            .expect("g1 discovered");
        assert_eq!(found_g1.1, e1_new);
        assert_eq!(found_g1.0, s1_peer.config_path());

        // Direct pool_dir scan also discovers pools.
        let direct_found = scan_host_configs_in_dirs(&[s1_peer.pool_dir().to_path_buf()]);
        assert_eq!(direct_found.len(), 1);
        assert_eq!(direct_found[0].1, e1_new);

        assert!(scan_host_configs(&tmp.path().join("does_not_exist")).is_empty());

        // mirrors.conf round-trip (dedup and skipping missing).
        let targets = vec![
            PathBuf::from("/boot/ferraid"),
            PathBuf::from("/mnt/usb/cfg"),
        ];
        write_mirrors_conf(s1_primary.pool_dir(), &targets).unwrap();
        assert_eq!(read_mirrors_conf(s1_primary.pool_dir()).unwrap(), targets);
        assert!(read_mirrors_conf(s2.pool_dir()).unwrap().is_empty());
    }

    #[test]
    fn host_pools_dir_precedence_and_peer_store_resolution() {
        assert_eq!(
            host_pools_dir_inner(Some(Path::new("/custom/pools")), Some("/env/var".into())),
            PathBuf::from("/custom/pools")
        );
        assert_eq!(
            host_pools_dir_inner(None, Some("/env/var".into())),
            PathBuf::from("/env/var/pools")
        );
        assert_eq!(
            host_pools_dir_inner(None, Some("".into())),
            PathBuf::from(DEFAULT_POOLS_DIR)
        );
        assert_eq!(
            host_pools_dir_inner(None, None),
            PathBuf::from(DEFAULT_POOLS_DIR)
        );

        let tmp = tempdir();
        let pools_base = tmp.path().join("pools");
        let m1 = tmp.path().join("mirror1");
        let m2 = tmp.path().join("mirror2");
        let g = guid(22);
        let pool_hex = g.to_hex();
        let m2_direct = m2.join(&pool_hex);

        // Both base dirs and pre-suffixed `<dir>/<pool_guid>/` resolve to the same peer dir.
        assert_eq!(resolve_peer_pool_dir(&m1, g), m1.join(&pool_hex));
        assert_eq!(resolve_peer_pool_dir(&m2_direct, g), m2_direct);
        let trailing_slash = PathBuf::from(format!("{}/", m2_direct.display()));
        assert_eq!(resolve_peer_pool_dir(&trailing_slash, g), m2_direct);

        let primary_dir = pools_base.join(&pool_hex);
        write_mirrors_conf(&primary_dir, std::slice::from_ref(&m1)).unwrap();

        let stores = host_stores_for_pool(
            Some(&pools_base),
            g,
            &[
                pools_base.clone(),
                m1.clone(),
                m2.clone(),
                m2_direct.clone(),
            ],
        )
        .unwrap();
        let dirs: Vec<&Path> = stores.iter().map(PosixHostConfigStore::pool_dir).collect();
        assert_eq!(
            dirs,
            vec![
                primary_dir.as_path(),
                m1.join(&pool_hex).as_path(),
                m2_direct.as_path(),
            ]
        );
    }

    #[test]
    fn multi_peer_2pc_recovery_when_primary_wiped() {
        let tmp = tempdir();
        let pools_base = tmp.path().join("pools");
        let peer_base = tmp.path().join("backup_mirror");
        fs::create_dir_all(&peer_base).unwrap();

        let pool_guid = guid(33);
        let meta = make_external_meta(pool_guid, "ext-tank");
        let primary_dir = pools_base.join(pool_guid.to_hex());
        write_mirrors_conf(&primary_dir, std::slice::from_ref(&peer_base)).unwrap();

        let stores = host_stores_for_pool(Some(&pools_base), pool_guid, &[]).unwrap();
        assert_eq!(stores.len(), 2);

        // Format and commit seqno 2 across both uniform peer host replicas (0 disks).
        let mirror = smol::block_on(ConfigMirror::<FileDev, PosixHostConfigStore>::format(
            vec![],
            stores.clone(),
            meta,
        ))
        .unwrap();
        let seq2 = smol::block_on(mirror.update(|m| m.array_name = "ext-tank-v2".into())).unwrap();
        assert_eq!(seq2, 2);
        assert_eq!(
            smol::block_on(stores[0].read_committed())
                .unwrap()
                .unwrap()
                .meta
                .array_name,
            "ext-tank-v2"
        );
        assert_eq!(
            smol::block_on(stores[1].read_committed())
                .unwrap()
                .unwrap()
                .meta
                .array_name,
            "ext-tank-v2"
        );

        // Wipe the entire primary directory (simulating /var/lib/ferraid loss).
        fs::remove_dir_all(&primary_dir).unwrap();
        assert!(!stores[0].config_path().exists());

        // Discovery across [pools_base, peer_base] still finds the pool from backup_mirror.
        let discovered = scan_host_configs_in_dirs(&[pools_base.clone(), peer_base.clone()]);
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].1.seqno, 2);
        assert_eq!(discovered[0].1.meta.array_name, "ext-tank-v2");

        // Re-assembling with extra_dirs = [peer_base] boots from peer 1 and repropagates peer 0!
        let boot_stores = host_stores_for_pool(
            Some(&pools_base),
            pool_guid,
            std::slice::from_ref(&peer_base),
        )
        .unwrap();
        let (reopened, report) =
            smol::block_on(ConfigMirror::<FileDev, PosixHostConfigStore>::assemble(
                vec![],
                boot_stores.clone(),
                Some(&pool_guid),
            ))
            .unwrap();
        assert_eq!(reopened.seqno(), 2);
        assert_eq!(reopened.current().array_name, "ext-tank-v2");
        assert_eq!(report.hosts_repropagated, vec![0]);

        let healed = smol::block_on(boot_stores[0].read_committed())
            .unwrap()
            .unwrap();
        assert_eq!(healed.seqno, 2);
        assert_eq!(healed.meta.array_name, "ext-tank-v2");
    }

    #[test]
    fn resolve_intent_log_dir_honors_override_link_and_pool_dir() {
        let tmp = tempdir();
        let pool_dir = tmp.path().join("pool");
        fs::create_dir_all(&pool_dir).unwrap();
        assert_eq!(
            resolve_intent_log_dir(MetadataMode::External, &pool_dir, None).unwrap(),
            Some(pool_dir.clone())
        );
        assert_eq!(
            resolve_intent_log_dir(MetadataMode::Gpt, &pool_dir, None).unwrap(),
            None
        );

        let custom_intent = tmp.path().join("nvme_intent");
        write_meta_dir_link(&pool_dir, &custom_intent).unwrap();
        assert_eq!(
            resolve_intent_log_dir(MetadataMode::Gpt, &pool_dir, None).unwrap(),
            Some(custom_intent.clone())
        );
        assert_eq!(
            resolve_intent_log_dir(MetadataMode::External, &pool_dir, None).unwrap(),
            Some(custom_intent)
        );

        let explicit = tmp.path().join("override_meta");
        assert_eq!(
            resolve_intent_log_dir(MetadataMode::Gpt, &pool_dir, Some(&explicit)).unwrap(),
            Some(explicit.clone())
        );
        assert_eq!(
            resolve_intent_log_dir(MetadataMode::External, &pool_dir, Some(&explicit)).unwrap(),
            Some(explicit)
        );
    }

    #[test]
    fn concurrent_atomic_writes_preserve_file_mode() {
        let tmp = tempdir();
        let dir = Arc::new(tmp.path().to_path_buf());
        let file_path = dir.join(CONFIG_FILENAME);

        let mut threads = Vec::new();
        for t in 0..8usize {
            let p = file_path.clone();
            threads.push(std::thread::spawn(move || {
                for iter in 0..25usize {
                    let payload = format!("{{\"thread\":{t},\"iter\":{iter}}}\n");
                    atomic_write_with_group(&p, payload.as_bytes(), FILE_MODE, mon_group_gid())
                        .unwrap();
                }
            }));
        }
        for th in threads {
            th.join().unwrap();
        }
        let final_bytes = fs::read(&file_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&final_bytes).unwrap();
        assert!(parsed.get("thread").is_some());
        let mode = fs::metadata(&file_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, FILE_MODE);
    }

    fn make_committed_env(
        pool_guid: Guid,
        seqno: u64,
        name: &str,
        parent_hash: Hash128,
    ) -> ConfigEnvelope {
        let (meta, _) = make_v2_parity_meta(pool_guid, name, 256 << 10);
        ConfigEnvelope::new(seqno, seqno, CommitPhase::Committed, parent_hash, meta).unwrap()
    }

    #[test]
    fn matches_pool_selector_and_find_host_pool_cover_name_guid_and_prefix() {
        let g1 = Guid([0xab; 32]);
        let mut g2_bytes = [0xab; 32];
        g2_bytes[31] = 0xcd;
        let g2 = Guid(g2_bytes);
        let g3 = Guid([0x12; 32]);

        assert!(matches_pool_selector("tank", "tank", &g1));
        assert!(matches_pool_selector(
            &g1.to_hex().to_uppercase(),
            "tank",
            &g1
        ));
        assert!(matches_pool_selector("abab", "tank", &g1));
        assert!(!matches_pool_selector("aba", "tank", &g1));
        assert!(!matches_pool_selector("other", "tank", &g1));

        let configs = vec![
            (
                PathBuf::from("/a"),
                make_committed_env(g1, 1, "tank", Hash128::ZERO),
            ),
            (
                PathBuf::from("/b"),
                make_committed_env(g2, 1, "vault", Hash128::ZERO),
            ),
            (
                PathBuf::from("/c"),
                make_committed_env(g3, 1, "media", Hash128::ZERO),
            ),
        ];
        assert_eq!(
            find_host_pool(&configs, "vault")
                .unwrap()
                .unwrap()
                .meta
                .array_guid,
            g2
        );
        assert_eq!(
            find_host_pool(&configs, &g1.to_hex())
                .unwrap()
                .unwrap()
                .meta
                .array_guid,
            g1
        );
        assert_eq!(
            find_host_pool(&configs, "1212")
                .unwrap()
                .unwrap()
                .meta
                .array_guid,
            g3
        );
        assert!(find_host_pool(&configs, "abab").is_err());
        assert!(find_host_pool(&configs, "nope").unwrap().is_none());
    }
}
