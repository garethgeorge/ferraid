//! POSIX [`HostConfigStore`] implementation (`PosixHostConfigStore`), host-local
//! secondary mirror fan-out (`mirrors.conf`), and Ring-1 pool config scanning.
//!
//! Implements Design 01 §2.3 & §3.1–§3.2:
//! - Default per-pool directory: `/var/lib/ferraid/pools/<pool_guid_hex>/` (`0750 root:ferraid-mon`)
//! - Atomic crash-safe files (`0640 root:ferraid-mon`):
//!   - `config.json` (`CommitPhase::Committed`)
//!   - `config.tentative.json` (`CommitPhase::Tentative`, present only during 2PC Phase 1)
//!   - `mirrors.conf` (host-local secondary mirror targets, never stored in portable `ArrayMeta`)
//! - Best-effort atomic fan-out to configured secondary mirrors during `commit()`,
//!   recording non-fatal [`MirrorReport`] status.

use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::io::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, ensure};
use ferraid_common::blockdev::DevError;
use ferraid_common::config_store::{
    CommitPhase, ConfigEnvelope, HostConfigStore, canonical_meta_hash,
};
use ferraid_common::meta::Guid;

/// Production base directory for host-side pool config replicas.
pub const DEFAULT_POOLS_DIR: &str = "/var/lib/ferraid/pools";

/// Unprivileged Ring-1 monitoring group granted read access (`0640` / `0750`).
pub const FERRAID_MON_GROUP: &str = "ferraid-mon";

/// Committed `ConfigEnvelope` filename inside a pool directory.
pub const CONFIG_FILENAME: &str = "config.json";
const CONFIG_TMP_FILENAME: &str = "config.tmp";

/// Phase-1 tentative `ConfigEnvelope` filename inside a pool directory.
pub const TENTATIVE_FILENAME: &str = "config.tentative.json";
const TENTATIVE_TMP_FILENAME: &str = "config.tentative.tmp";

/// Host-local secondary mirror target list inside a pool directory.
pub const MIRRORS_CONF_FILENAME: &str = "mirrors.conf";

const DIR_MODE: u32 = 0o750;
const FILE_MODE: u32 = 0o640;

/// Outcome of the most recent secondary-mirror fan-out performed by
/// [`PosixHostConfigStore::commit`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MirrorReport {
    /// Total secondary mirror targets configured.
    pub configured: usize,
    /// Number of secondary mirror targets updated successfully.
    pub reachable: usize,
    /// Targets that failed to update, with human-readable error strings.
    /// Secondary mirror failures are non-fatal to the primary commit.
    pub failed: Vec<(PathBuf, String)>,
}

/// POSIX filesystem-backed [`HostConfigStore`] for one pool.
///
/// Stores pretty-printed, self-verifying [`ConfigEnvelope`] JSON files under
/// `<base_dir>/<pool_guid_hex>/` using atomic `tmp -> fchmod -> sync_data ->
/// rename -> fsync(dir)` updates and optional best-effort fan-out to
/// secondary mirror paths.
#[derive(Debug, Clone)]
pub struct PosixHostConfigStore {
    pool_dir: PathBuf,
    secondary_mirrors: Vec<PathBuf>,
    last_mirror_report: Arc<Mutex<MirrorReport>>,
}

impl PosixHostConfigStore {
    /// Construct a store at the default production path
    /// `/var/lib/ferraid/pools/<pool_guid_hex>/`.
    pub fn new(pool_guid: Guid) -> Self {
        Self::in_base_dir(DEFAULT_POOLS_DIR, pool_guid)
    }

    /// Construct a store under a custom base directory (`<base_dir>/<pool_guid_hex>/`).
    pub fn in_base_dir(base_dir: impl AsRef<Path>, pool_guid: Guid) -> Self {
        let pool_dir = base_dir.as_ref().join(pool_guid.to_hex());
        Self::from_pool_dir(pool_dir)
    }

    /// Construct a store directly from a pool directory path.
    pub fn from_pool_dir(pool_dir: impl Into<PathBuf>) -> Self {
        Self {
            pool_dir: pool_dir.into(),
            secondary_mirrors: Vec::new(),
            last_mirror_report: Arc::new(Mutex::new(MirrorReport::default())),
        }
    }

    /// Configure explicit secondary mirror targets for atomic best-effort fan-out
    /// on every `commit()`.
    pub fn with_secondary_mirrors(mut self, mirrors: Vec<PathBuf>) -> Self {
        self.secondary_mirrors = mirrors;
        self
    }

    /// Load secondary mirror targets from `<pool_dir>/mirrors.conf` if present.
    pub fn with_mirrors_from_conf(mut self) -> Result<Self> {
        self.secondary_mirrors = read_mirrors_conf(&self.pool_dir)?;
        Ok(self)
    }

    /// Directory holding this pool's `config.json` and `config.tentative.json`.
    pub fn pool_dir(&self) -> &Path {
        &self.pool_dir
    }

    /// Full path to `config.json`.
    pub fn config_path(&self) -> PathBuf {
        self.pool_dir.join(CONFIG_FILENAME)
    }

    /// Full path to `config.tentative.json`.
    pub fn tentative_path(&self) -> PathBuf {
        self.pool_dir.join(TENTATIVE_FILENAME)
    }

    /// Configured secondary mirror targets.
    pub fn secondary_mirrors(&self) -> &[PathBuf] {
        &self.secondary_mirrors
    }

    /// Replace the configured secondary mirror targets in memory.
    pub fn set_secondary_mirrors(&mut self, mirrors: Vec<PathBuf>) {
        self.secondary_mirrors = mirrors;
    }

    /// Report from the most recent `commit()` secondary-mirror fan-out.
    pub fn last_mirror_report(&self) -> MirrorReport {
        self.last_mirror_report
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn fan_out_mirrors(&self, env: &ConfigEnvelope, pretty_bytes: &[u8]) {
        let mut report = MirrorReport {
            configured: self.secondary_mirrors.len(),
            reachable: 0,
            failed: Vec::new(),
        };
        let pool_hex = env.meta.array_guid.to_hex();

        for target in &self.secondary_mirrors {
            match write_secondary_mirror(target, &pool_hex, pretty_bytes) {
                Ok(()) => {
                    report.reachable += 1;
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    log::warn!(
                        "secondary config mirror {} failed (non-fatal): {msg}",
                        target.display()
                    );
                    report.failed.push((target.clone(), msg));
                }
            }
        }

        if let Ok(mut guard) = self.last_mirror_report.lock() {
            *guard = report;
        }
    }
}

impl HostConfigStore for PosixHostConfigStore {
    async fn read_committed(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        read_envelope_file(&self.config_path(), CommitPhase::Committed)
    }

    async fn read_tentative(&self) -> Result<Option<ConfigEnvelope>, DevError> {
        read_envelope_file(&self.tentative_path(), CommitPhase::Tentative)
    }

    async fn write_tentative(&self, env: &ConfigEnvelope) -> Result<(), DevError> {
        ensure_dir_mode(&self.pool_dir, DIR_MODE).map_err(map_io_err)?;
        let bytes = serialize_envelope_pretty(env)?;
        atomic_write_in_dir(
            &self.pool_dir,
            TENTATIVE_TMP_FILENAME,
            TENTATIVE_FILENAME,
            &bytes,
        )
        .map_err(map_io_err)
    }

    async fn commit(&self, env: &ConfigEnvelope) -> Result<(), DevError> {
        ensure_dir_mode(&self.pool_dir, DIR_MODE).map_err(map_io_err)?;
        let bytes = serialize_envelope_pretty(env)?;
        atomic_write_in_dir(&self.pool_dir, CONFIG_TMP_FILENAME, CONFIG_FILENAME, &bytes)
            .map_err(map_io_err)?;

        // Remove staged tentative file (ignore ENOENT) and durably sync directory.
        let tent = self.tentative_path();
        match fs::remove_file(&tent) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(map_io_err(e)),
        }
        fsync_dir(&self.pool_dir).map_err(map_io_err)?;

        // Best-effort atomic fan-out to configured secondary mirrors.
        self.fan_out_mirrors(env, &bytes);
        Ok(())
    }

    async fn discard_tentative(&self) -> Result<(), DevError> {
        let tent = self.tentative_path();
        match fs::remove_file(&tent) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(map_io_err(e)),
        }
        fsync_dir(&self.pool_dir).map_err(map_io_err)
    }
}

// ---- Ring-1 discovery scan & mirrors.conf helpers ------------------------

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
/// entry never blocks listing other pools (used by Ring-1 `status` / discovery).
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

/// Read host-local secondary mirror targets from `<pool_dir>/mirrors.conf`.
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

/// Atomically persist host-local secondary mirror targets into
/// `<pool_dir>/mirrors.conf` (`0640`).
pub fn write_mirrors_conf(pool_dir: &Path, mirrors: &[PathBuf]) -> Result<()> {
    ensure_dir_mode(pool_dir, DIR_MODE)
        .with_context(|| format!("create pool dir {}", pool_dir.display()))?;
    let mut buf = String::from("# Ferraid host-local secondary config mirror targets\n");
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
    atomic_write_in_dir(
        pool_dir,
        "mirrors.conf.tmp",
        MIRRORS_CONF_FILENAME,
        buf.as_bytes(),
    )
    .with_context(|| format!("write {}", pool_dir.join(MIRRORS_CONF_FILENAME).display()))
}

// ---- Low-level POSIX durability & verification helpers -------------------

fn map_io_err(e: io::Error) -> DevError {
    DevError::Io {
        errno: e.raw_os_error().unwrap_or(libc::EIO),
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

    let expected_env_hash = ConfigEnvelope::compute_envelope_hash(
        env.format_version,
        env.seqno,
        env.epoch,
        env.phase,
        env.parent_hash,
        env.blob_hash,
    );
    if env.envelope_hash != expected_env_hash {
        log::error!(
            "host config {} failed envelope_hash check (stored {}, computed {}); ignoring",
            path.display(),
            env.envelope_hash,
            expected_env_hash
        );
        return Ok(None);
    }

    if env.format_version != env.meta.format_version {
        log::error!(
            "host config {} format_version mismatch (envelope {}, meta {}); ignoring",
            path.display(),
            env.format_version,
            env.meta.format_version
        );
        return Ok(None);
    }

    match canonical_meta_hash(&env.meta) {
        Ok(computed) if computed == env.blob_hash => {}
        Ok(computed) => {
            log::error!(
                "host config {} failed canonical blob_hash check (stored {}, computed {}); ignoring",
                path.display(),
                env.blob_hash,
                computed
            );
            return Ok(None);
        }
        Err(e) => {
            log::error!(
                "host config {} failed canonical meta hashing: {e}; ignoring",
                path.display()
            );
            return Ok(None);
        }
    }

    if let Err(e) = env.meta.validate() {
        log::error!(
            "host config {} failed ArrayMeta::validate(): {e}; ignoring",
            path.display()
        );
        return Ok(None);
    }

    Ok(Some(env))
}

fn ensure_dir_mode(dir: &Path, mode: u32) -> io::Result<()> {
    let existed = dir.exists();
    fs::create_dir_all(dir)?;
    fs::set_permissions(dir, fs::Permissions::from_mode(mode))?;
    if let Ok(dir_fd) = File::open(dir) {
        try_fchown_mon_group(dir_fd.as_raw_fd());
        if !existed {
            let _ = dir_fd.sync_all();
        }
    }
    if !existed
        && let Some(parent) = dir.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = fsync_dir(parent);
    }
    Ok(())
}

fn atomic_write_in_dir(
    dir: &Path,
    tmp_name: &str,
    final_name: &str,
    bytes: &[u8],
) -> io::Result<()> {
    let tmp_path = dir.join(tmp_name);
    let final_path = dir.join(final_name);

    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(FILE_MODE)
        .open(&tmp_path)?;

    let fd = file.as_raw_fd();
    // Explicit fchmod overrides any restrictive process umask.
    // Safety: valid open fd.
    if unsafe { libc::fchmod(fd, FILE_MODE as libc::mode_t) } != 0 {
        return Err(io::Error::last_os_error());
    }
    try_fchown_mon_group(fd);

    file.write_all(bytes)?;
    file.sync_data()?;
    drop(file);

    fs::rename(&tmp_path, &final_path)?;
    fsync_dir(dir)?;
    Ok(())
}

/// Write a secondary mirror copy atomically:
/// - If `target` is an existing directory (e.g. `/boot/ferraid`), writes
///   `<target>/<pool_guid_hex>/config.json` (creating `<pool_guid_hex>/` if needed).
/// - If `target` is an explicit `.json` file path (e.g. `/mnt/data0/.ferraid-<guid>.config.json`),
///   requires its parent directory to already exist (so an unmounted mountpoint
///   fails cleanly instead of creating stray local directories) and writes atomically.
/// - If `target` does not exist and is not a `.json` file path, fails with `NotFound`.
fn write_secondary_mirror(target: &Path, pool_hex: &str, bytes: &[u8]) -> Result<()> {
    if target.is_dir() {
        let pool_subdir = target.join(pool_hex);
        ensure_dir_mode(&pool_subdir, DIR_MODE)
            .with_context(|| format!("prepare mirror pool dir {}", pool_subdir.display()))?;
        atomic_write_in_dir(&pool_subdir, CONFIG_TMP_FILENAME, CONFIG_FILENAME, bytes)
            .with_context(|| format!("atomic write mirror in {}", pool_subdir.display()))?;
        return Ok(());
    }

    let is_json_file = target
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        || target.is_file();
    if !is_json_file {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("mirror directory does not exist: {}", target.display()),
        )
        .into());
    }

    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow::anyhow!("mirror path has no parent dir: {}", target.display()))?;
    ensure!(
        parent.is_dir(),
        "mirror parent directory does not exist: {}",
        parent.display()
    );
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow::anyhow!("invalid mirror filename: {}", target.display()))?;
    let tmp_name = format!(".{file_name}.tmp");
    atomic_write_in_dir(parent, &tmp_name, file_name, bytes)
        .with_context(|| format!("atomic write mirror {}", target.display()))?;
    Ok(())
}

fn fsync_dir(dir: &Path) -> io::Result<()> {
    let f = File::open(dir)?;
    f.sync_all()
}

fn try_fchown_mon_group(fd: RawFd) {
    // Only attempt chgrp when running as root; non-fatal in unprivileged tests.
    // Safety: geteuid has no preconditions.
    if unsafe { libc::geteuid() } != 0 {
        return;
    }
    let Some(gid) = lookup_group_gid(FERRAID_MON_GROUP) else {
        return;
    };
    // Safety: valid fd; uid = uid_t::MAX (-1) leaves owner unchanged.
    let rc = unsafe { libc::fchown(fd, libc::uid_t::MAX, gid) };
    if rc != 0 {
        log::debug!(
            "best-effort fchown group '{FERRAID_MON_GROUP}' failed: {}",
            io::Error::last_os_error()
        );
    }
}

fn lookup_group_gid(name: &str) -> Option<libc::gid_t> {
    let c_name = CString::new(name).ok()?;
    let mut grp: libc::group = unsafe { std::mem::zeroed() };
    let mut result: *mut libc::group = std::ptr::null_mut();
    let mut buf = vec![0u8; 4096];
    // Safety: thread-safe getgrnam_r with valid NUL-terminated name and scratch buffer.
    let rc = unsafe {
        libc::getgrnam_r(
            c_name.as_ptr(),
            &mut grp,
            buf.as_mut_ptr().cast::<libc::c_char>(),
            buf.len(),
            &mut result,
        )
    };
    if rc == 0 && !result.is_null() {
        Some(grp.gr_gid)
    } else {
        None
    }
}

// ---- Tests ---------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_common::config_store::ConfigMirror;
    use ferraid_common::file_dev::FileDev;
    use ferraid_common::meta::{
        ARRAY_META_FORMAT_V2, ArrayMeta, DataDiskIdentity, Hash128, MemberMeta, MemberRole,
        MemberState, MetadataMode, ParityScheme,
    };
    use ferraid_common::meta_region::{MetaGeometry, MetaParams};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!("ferraid_hc_{}_{}_{tag}", std::process::id(), id));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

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
            reserve_bytes: part2_len,
            config_slot_bytes: 16 << 10,
        };
        let p_geom =
            MetaGeometry::dedicated_partition(part2_len, usable, region_size, params).unwrap();
        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_V2,
            metadata_mode: MetadataMode::ParityMeta,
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
                    tail_geom: None,
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: usable,
                        part_uuid: Some("11111111-1111-4111-8111-111111111111".into()),
                        gpt_disk_guid: None,
                        hw_ids: vec!["ata-TEST_DATA_0".into()],
                        fs_sig: None,
                        file_hint: None,
                    }),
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

    #[test]
    fn config_mirror_2pc_roundtrip_and_permissions() {
        let tmp = TmpDir::new("2pc_rt");
        let pools_base = tmp.path.join("pools");
        let p0_path = tmp.path.join("p0_meta.img");
        let part2_len = 256 << 10;
        let pool_guid = guid(1);
        let (meta, geom) = make_v2_parity_meta(pool_guid, "tank", part2_len);

        let dev = FileDev::create_sized(&p0_path, part2_len).unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid);

        // Format seqno 1 across FileDev + PosixHostConfigStore.
        let mirror = smol::block_on(ConfigMirror::format_with_host(
            vec![(dev.clone(), geom)],
            store.clone(),
            meta.clone(),
        ))
        .unwrap();
        assert_eq!(mirror.seqno(), 1);
        assert!(store.config_path().is_file());
        assert!(!store.tentative_path().exists());

        // Verify directory mode 0750 and file mode 0640.
        let dir_mode = fs::metadata(store.pool_dir()).unwrap().permissions().mode() & 0o777;
        let file_mode = fs::metadata(store.config_path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, DIR_MODE);
        assert_eq!(file_mode, FILE_MODE);

        // 2PC update -> seqno 2.
        let new_seq = smol::block_on(mirror.update(|m| {
            m.array_name = "tank-renamed".into();
        }))
        .unwrap();
        assert_eq!(new_seq, 2);
        assert!(!store.tentative_path().exists());

        // Reassemble cleanly from disk + host store.
        let (reopened, report) = smol::block_on(ConfigMirror::assemble_with_host(
            vec![(dev, geom)],
            store.clone(),
            Some(&pool_guid),
            false,
        ))
        .unwrap();
        assert_eq!(reopened.seqno(), 2);
        assert_eq!(reopened.current().array_name, "tank-renamed");
        assert!(!report.host_repropagated);
        assert!(!report.tentative_discarded);
        assert!(!report.tentative_rolled_forward);

        // Host config itself reads & verifies cleanly.
        let env = smol::block_on(store.read_committed()).unwrap().unwrap();
        assert_eq!(env.seqno, 2);
        assert_eq!(env.phase, CommitPhase::Committed);
        assert!(env.verify());
    }

    #[test]
    fn tentative_crash_and_discard_in_2pc() {
        let tmp = TmpDir::new("tentative");
        let pools_base = tmp.path.join("pools");
        let p0_path = tmp.path.join("p0_meta.img");
        let part2_len = 256 << 10;
        let pool_guid = guid(2);
        let (meta, geom) = make_v2_parity_meta(pool_guid, "alpha", part2_len);

        let dev = FileDev::create_sized(&p0_path, part2_len).unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid);

        let _mirror = smol::block_on(ConfigMirror::format_with_host(
            vec![(dev.clone(), geom)],
            store.clone(),
            meta.clone(),
        ))
        .unwrap();

        // Simulate a Phase-1 crash where host wrote config.tentative.json at seqno 2,
        // while Committed(1) remains intact on both parity disk and host.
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

        // Assembly with all members of meta_1 present must discard Tentative(2)
        // and clean up config.tentative.json on roll_forward (Doc 1 §3.5 Row 2).
        let (reopened, report) = smol::block_on(ConfigMirror::assemble_with_host(
            vec![(dev, geom)],
            store.clone(),
            Some(&pool_guid),
            false,
        ))
        .unwrap();
        assert_eq!(reopened.seqno(), 1);
        assert_eq!(reopened.current().array_name, "alpha");
        assert!(report.tentative_discarded);
        assert!(!store.tentative_path().exists());

        // Calling discard_tentative when already absent is a clean no-op.
        smol::block_on(store.discard_tentative()).unwrap();
    }

    #[test]
    fn corrupt_config_json_rejected_and_repaired_from_parity() {
        let tmp = TmpDir::new("corrupt");
        let pools_base = tmp.path.join("pools");
        let p0_path = tmp.path.join("p0_meta.img");
        let part2_len = 256 << 10;
        let pool_guid = guid(3);
        let (meta, geom) = make_v2_parity_meta(pool_guid, "beta", part2_len);

        let dev = FileDev::create_sized(&p0_path, part2_len).unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid);
        let _mirror = smol::block_on(ConfigMirror::format_with_host(
            vec![(dev.clone(), geom)],
            store.clone(),
            meta,
        ))
        .unwrap();

        // Case 1: unparseable JSON -> Ok(None).
        fs::write(store.config_path(), b"{ not valid json").unwrap();
        assert!(smol::block_on(store.read_committed()).unwrap().is_none());

        // Case 2: valid JSON, tampered array_name (breaks blob_hash) -> Ok(None).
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

        // Case 3: tampered envelope_hash -> Ok(None).
        let mut bad_env_hash = env.clone();
        bad_env_hash.envelope_hash.0[0] ^= 0xFF;
        fs::write(
            store.config_path(),
            serde_json::to_vec_pretty(&bad_env_hash).unwrap(),
        )
        .unwrap();
        assert!(smol::block_on(store.read_committed()).unwrap().is_none());

        // Case 4: wrong phase (Tentative written into config.json) -> Ok(None).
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

        // Parity disk takes over during assemble_with_host and repairs config.json!
        let (reopened, report) = smol::block_on(ConfigMirror::assemble_with_host(
            vec![(dev, geom)],
            store.clone(),
            Some(&pool_guid),
            false,
        ))
        .unwrap();
        assert_eq!(reopened.seqno(), 1);
        assert_eq!(reopened.current().array_name, "beta");
        assert!(report.host_repropagated);
        let repaired = smol::block_on(store.read_committed()).unwrap().unwrap();
        assert_eq!(repaired.meta.array_name, "beta");
    }

    #[test]
    fn secondary_mirror_fanout_and_unreachable_non_fatal() {
        let tmp = TmpDir::new("mirrors");
        let pools_base = tmp.path.join("pools");
        let mirror_dir = tmp.path.join("boot_ferraid");
        let mirror_file_dir = tmp.path.join("mounted_data0");
        fs::create_dir_all(&mirror_dir).unwrap();
        fs::create_dir_all(&mirror_file_dir).unwrap();

        let pool_guid = guid(4);
        let explicit_file =
            mirror_file_dir.join(format!(".ferraid-{}.config.json", pool_guid.to_hex()));
        let missing_dir = tmp.path.join("unplugged_usb_stick");
        let missing_file = tmp.path.join("unplugged_usb_2/config.json");

        let (meta, _) = make_v2_parity_meta(pool_guid, "gamma", 256 << 10);
        let env = ConfigEnvelope::new(1, 1, CommitPhase::Committed, Hash128::ZERO, meta).unwrap();

        let store = PosixHostConfigStore::in_base_dir(&pools_base, pool_guid)
            .with_secondary_mirrors(vec![
                mirror_dir.clone(),
                explicit_file.clone(),
                missing_dir.clone(),
                missing_file.clone(),
            ]);

        // Primary commit MUST succeed even though 2 of 4 mirrors are unreachable.
        smol::block_on(store.commit(&env)).unwrap();

        let report = store.last_mirror_report();
        assert_eq!(report.configured, 4);
        assert_eq!(report.reachable, 2);
        assert_eq!(report.failed.len(), 2);
        assert_eq!(report.failed[0].0, missing_dir);
        assert_eq!(report.failed[1].0, missing_file);

        // Both reachable mirrors hold exact verified copies.
        let dir_copy =
            read_verified_config_file(&mirror_dir.join(pool_guid.to_hex()).join(CONFIG_FILENAME))
                .expect("dir mirror valid");
        let file_copy = read_verified_config_file(&explicit_file).expect("file mirror valid");
        assert_eq!(dir_copy, env);
        assert_eq!(file_copy, env);

        // scan_host_configs also discovers the directory mirror cleanly.
        let scanned_mirror = scan_host_configs(&mirror_dir);
        assert_eq!(scanned_mirror.len(), 1);
        assert_eq!(scanned_mirror[0].1, env);
    }

    #[test]
    fn scan_host_configs_and_mirrors_conf_roundtrip() {
        let tmp = TmpDir::new("scan");
        let pools_base = tmp.path.join("pools");

        let g1 = guid(11);
        let g2 = guid(12);
        let g_bad = guid(13);

        let (m1, _) = make_v2_parity_meta(g1, "pool-one", 256 << 10);
        let (m2, _) = make_v2_parity_meta(g2, "pool-two", 256 << 10);
        let e1 = ConfigEnvelope::new(1, 1, CommitPhase::Committed, Hash128::ZERO, m1).unwrap();
        let e2 = ConfigEnvelope::new(3, 5, CommitPhase::Committed, Hash128::ZERO, m2).unwrap();

        let s1 = PosixHostConfigStore::in_base_dir(&pools_base, g1);
        let s2 = PosixHostConfigStore::in_base_dir(&pools_base, g2);
        smol::block_on(s1.commit(&e1)).unwrap();
        smol::block_on(s2.commit(&e2)).unwrap();

        // Corrupt third pool directory must be skipped, not abort scan.
        let bad_dir = pools_base.join(g_bad.to_hex());
        fs::create_dir_all(&bad_dir).unwrap();
        fs::write(bad_dir.join(CONFIG_FILENAME), b"corrupt!").unwrap();

        let found = scan_host_configs(&pools_base);
        assert_eq!(found.len(), 2);
        let names: Vec<&str> = found
            .iter()
            .map(|(_, e)| e.meta.array_name.as_str())
            .collect();
        assert!(names.contains(&"pool-one"));
        assert!(names.contains(&"pool-two"));

        // Nonexistent base dir returns empty Vec.
        assert!(scan_host_configs(&tmp.path.join("does_not_exist")).is_empty());

        // mirrors.conf round-trip (comments, blanks, dedup).
        let targets = vec![
            PathBuf::from("/boot/ferraid"),
            PathBuf::from("/mnt/usb/config.json"),
        ];
        write_mirrors_conf(s1.pool_dir(), &targets).unwrap();
        assert_eq!(read_mirrors_conf(s1.pool_dir()).unwrap(), targets);

        // Reload via with_mirrors_from_conf.
        let loaded = PosixHostConfigStore::in_base_dir(&pools_base, g1)
            .with_mirrors_from_conf()
            .unwrap();
        assert_eq!(loaded.secondary_mirrors(), targets.as_slice());

        // Missing mirrors.conf reads as empty.
        assert!(read_mirrors_conf(s2.pool_dir()).unwrap().is_empty());
    }
}
