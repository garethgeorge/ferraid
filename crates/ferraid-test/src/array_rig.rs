//! Array conformance test rig: build a complete, throwaway ferraid array under
//! `/var/tmp` (backing files + SSD metadata + JSON config), format it with
//! [`create_cmd::create_array`], and start/stop it through
//! [`array_target::start_array`].
//!
//! The rig owns its scratch directory: backing files survive an intentional
//! stop/restart within a single test (only the `ArrayHandle` is torn down by
//! `stop`, never the files), and everything is removed best-effort when the rig
//! drops. Files live on a real on-disk filesystem (`/var/tmp`), never tmpfs,
//! because ublk backing IO / `O_DIRECT` fail on tmpfs.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ferraid_common::config::{ArrayConfig, DiskSpec, VerifyModeCfg};
use ferraid_common::layout::{DEFAULT_GRANULE_SIZE, DEFAULT_REGION_SIZE};
use ferraidd::array_target::{self, ArrayHandle};
use ferraidd::create_cmd;

/// A formatted, ready-to-start throwaway array plus the paths needed to inspect
/// or eject its members afterwards.
pub struct ArrayRig {
    /// Owns the scratch directory; its `Drop` removes every backing/metadata
    /// file. Held (not `_`-discarded at construction) so cleanup runs on rig
    /// drop, after any `ArrayHandle` has been stopped.
    _dir: tempfile::TempDir,
    /// The array configuration this rig created and formatted.
    pub config: ArrayConfig,
    /// Path to the saved JSON config (what `ferraidd start --config` consumes).
    pub config_path: PathBuf,
    /// Backing file for each data disk, in config order.
    pub data_paths: Vec<PathBuf>,
    /// Backing file for each parity disk, in config order.
    pub parity_paths: Vec<PathBuf>,
}

impl ArrayRig {
    /// Build and format an array with the given data-disk byte sizes and
    /// `parity_count` parity disks. Each parity disk is sized to the largest
    /// data disk rounded up to a granule (the minimum `create_array` accepts).
    pub fn create(data_sizes: &[u64], parity_count: usize) -> Result<Self> {
        anyhow::ensure!(!data_sizes.is_empty(), "rig needs at least one data disk");
        anyhow::ensure!(parity_count >= 1, "rig needs at least one parity disk");

        // /var/tmp is a real fs (unlike tmpfs-backed /tmp), so ublk/O_DIRECT
        // work against files placed here.
        let dir = tempfile::Builder::new()
            .prefix("ferraid-arr-")
            .tempdir_in("/var/tmp")
            .context("create array scratch dir under /var/tmp")?;

        // Data backing files.
        let mut data_paths = Vec::with_capacity(data_sizes.len());
        let mut data_specs = Vec::with_capacity(data_sizes.len());
        for (i, &size) in data_sizes.iter().enumerate() {
            let p = dir.path().join(format!("data{i}.img"));
            create_sized_file(&p, size).with_context(|| format!("create data disk {i}"))?;
            data_specs.push(DiskSpec::new(i.to_string(), &p));
            data_paths.push(p);
        }

        // Parity as large as the biggest data disk, granule-aligned.
        let max_data = data_sizes.iter().copied().max().unwrap_or(0);
        let parity_size = max_data
            .div_ceil(DEFAULT_GRANULE_SIZE)
            .max(1)
            .saturating_mul(DEFAULT_GRANULE_SIZE);
        let mut parity_paths = Vec::with_capacity(parity_count);
        let mut parity_specs = Vec::with_capacity(parity_count);
        for i in 0..parity_count {
            let p = dir.path().join(format!("parity{i}.img"));
            create_sized_file(&p, parity_size)
                .with_context(|| format!("create parity disk {i}"))?;
            parity_specs.push(DiskSpec::new(format!("p{i}"), &p));
            parity_paths.push(p);
        }

        let config = ArrayConfig {
            array_uuid: create_cmd::generate_uuid(),
            array_name: "rig".to_string(),
            granule_size: DEFAULT_GRANULE_SIZE,
            region_size: DEFAULT_REGION_SIZE,
            verify: VerifyModeCfg::default(),
            data_disks: data_specs,
            parity_disks: parity_specs,
            blocksum_path: dir.path().join("blocksum.bin"),
            intent_path: dir.path().join("intent.bin"),
            control_socket: dir.path().join("ctl.sock"),
        };
        config
            .validate()
            .map_err(|e| anyhow::anyhow!("rig config invalid: {e}"))?;

        let config_path = dir.path().join("config.json");
        config.save(&config_path).context("save rig config")?;

        // Format the SSD metadata (writes nothing to the data disks).
        create_cmd::create_array(&config_path).context("create_array (format metadata)")?;

        Ok(Self {
            _dir: dir,
            config,
            config_path,
            data_paths,
            parity_paths,
        })
    }

    /// Convenience: data-disk sizes given in MiB.
    pub fn create_mb(data_mb: &[u64], parity_count: usize) -> Result<Self> {
        let sizes: Vec<u64> = data_mb.iter().map(|m| m << 20).collect();
        Self::create(&sizes, parity_count)
    }

    /// Assemble and start the array in-process (runs crash recovery first).
    /// The returned [`ArrayHandle`]'s `stop` performs a clean shutdown; its
    /// `Drop` tears the ublk devices down regardless.
    pub fn start(&self) -> Result<ArrayHandle> {
        array_target::start_array(&self.config)
    }

    /// The control socket path the daemon binds (for child-process IPC checks).
    pub fn control_socket(&self) -> &Path {
        &self.config.control_socket
    }

    /// The backing file behind data disk `i` (for eject / direct inspection).
    pub fn data_backing(&self, i: usize) -> &Path {
        &self.data_paths[i]
    }

    /// Create a fresh, zeroed spare backing file the size of data disk `i`
    /// (for `replace`). It lives in the rig's scratch dir so it is removed on
    /// rig drop. Returns its path.
    pub fn make_spare(&self, like_data: usize) -> Result<PathBuf> {
        let size = std::fs::metadata(&self.data_paths[like_data])
            .with_context(|| format!("stat data backing {like_data}"))?
            .len();
        let p = self._dir.path().join(format!("spare_data{like_data}.img"));
        create_sized_file(&p, size)
            .with_context(|| format!("create spare for data {like_data}"))?;
        Ok(p)
    }
}

/// Create (or truncate) a regular file and size it to exactly `len` bytes.
fn create_sized_file(path: &Path, len: u64) -> Result<()> {
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .with_context(|| format!("create {}", path.display()))?;
    f.set_len(len)
        .with_context(|| format!("size {} to {len} bytes", path.display()))?;
    Ok(())
}
