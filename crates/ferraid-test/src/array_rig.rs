//! Array conformance test rig: build a complete, throwaway ferraid pool under
//! `/var/tmp` (backing files carrying their own on-disk identity), format it
//! with [`pool_create::format_pool`], and start/stop it through
//! [`array_target::start_array`] with an explicit device list — exactly what
//! `ferraid pool create <pool>` / `ferraid up <pool> --foreground --device ...`
//! do. Rig pools are always named "rig".
//!
//! The rig owns its scratch directory: backing files survive an intentional
//! stop/restart within a single test (only the `ArrayHandle` is torn down by
//! `stop`, never the files), and everything is removed best-effort when the rig
//! drops. Files live on a real on-disk filesystem (`/var/tmp`), never tmpfs,
//! because ublk backing IO / `O_DIRECT` fail on tmpfs.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ferraid_control::admin::pool_create::{self, CreateOptions, DataInitMode};
use ferraid_core::layout::{DEFAULT_GRANULE_SIZE, align_up};
use ferraid_core::meta::{Guid, MetadataMode};
use ferraid_core::meta_region::{MEMBER_META_TAIL_BYTES, MetaGeometry, MetaParams};
use ferraid_datapath::coordinator::StartOptions;
use ferraid_datapath::ublk::array_target::{self, ArrayHandle};

/// Region size for rig arrays. `DEFAULT_REGION_SIZE` is 1 GiB; 64 MiB keeps
/// rig arrays small while still exercising multi-region intent tracking.
pub const RIG_REGION_SIZE: u64 = 64 << 20;

/// Start offset of GPT Partition 1 (payload) on symmetric `MetadataMode::Gpt`
/// member disks formatted by [`ArrayRig`] (1 MiB alignment).
pub const GPT_PAYLOAD_OFFSET: u64 = 1 << 20;

/// Symmetric GPT overhead per member disk in `MetadataMode::Gpt`:
/// 1 MiB primary GPT head alignment + 16 MiB Partition 2 (`FERRAID_META_TYPE_GUID`)
/// + 1 MiB backup GPT tail alignment = 18 MiB.
pub const GPT_OVERHEAD_BYTES: u64 = (2 << 20) + MEMBER_META_TAIL_BYTES;

/// Backing-file length for a desired USABLE (Partition 1 / vdev-visible) size
/// under symmetric `MetadataMode::Gpt`: `align_up(usable, 1 MiB) + 18 MiB`.
/// Equal-sized data and parity disks get identical Partition 1 and Partition 2
/// bounds.
pub fn data_backing_len(usable: u64) -> u64 {
    align_up(usable.max(1 << 20), 1 << 20) + GPT_OVERHEAD_BYTES
}

/// Parity backing-file length for a given parity cover under symmetric
/// `MetadataMode::Gpt`: identical to [`data_backing_len`] after verifying
/// Partition 2 (`MEMBER_META_TAIL_BYTES`) fits the intent window for
/// `(pcover, region_size)`.
pub fn parity_backing_len(pcover: u64, region_size: u64) -> u64 {
    let aligned_cover = align_up(pcover.max(1 << 20), 1 << 20);
    MetaGeometry::for_parity(
        MEMBER_META_TAIL_BYTES,
        aligned_cover,
        region_size,
        MetaParams::default(),
    )
    .expect("16 MiB Partition 2 fits rig parity intent log");
    aligned_cover + GPT_OVERHEAD_BYTES
}

/// A formatted, ready-to-start throwaway array plus the paths needed to inspect
/// or eject its members afterwards.
pub struct ArrayRig {
    /// Owns the scratch directory; its `Drop` removes every backing file.
    /// Held (not `_`-discarded at construction) so cleanup runs on rig
    /// drop, after any `ArrayHandle` has been stopped.
    _dir: tempfile::TempDir,
    /// Short `/tmp/fr-XXXXXX` runtime dir so `<run_dir>/pools/<64-hex>/admin.sock`
    /// stays strictly below Linux's 108-byte `SUN_LEN` Unix socket limit.
    _run_dir: tempfile::TempDir,
    /// Isolated per-rig host config store directory (`<dir>/pools`).
    pub host_config_dir: PathBuf,
    /// The pool's array GUID (from the format report).
    pub array_guid: Guid,
    /// Backing file for each data disk, in member order (d0, d1, ...).
    pub data_paths: Vec<PathBuf>,
    /// Backing file for each parity disk, in member order (p0, p1, ...).
    pub parity_paths: Vec<PathBuf>,
    /// Standardized runtime directory (`--run-dir`) for child-daemon runs.
    pub run_dir: PathBuf,
    /// Admin control socket path (`<run_dir>/pools/<guid>/admin.sock`) for child-daemon runs.
    pub socket: PathBuf,
    /// Monitor socket path (`<run_dir>/pools/<guid>/mon.sock`) for child-daemon runs.
    pub mon_socket: PathBuf,
}

impl ArrayRig {
    /// Build and format a symmetric `MetadataMode::Gpt` array whose data vdevs
    /// expose the given USABLE byte sizes, with `parity_count` parity disks.
    /// Every member disk gets Partition 1 (payload) + 16 MiB Partition 2
    /// (Anchor v2 + 2PC ConfigMirror, plus IntentLog on parity), paired with
    /// an isolated per-rig `host_config_dir` under `<scratch>/pools`.
    pub fn create(data_sizes: &[u64], parity_count: usize) -> Result<Self> {
        anyhow::ensure!(!data_sizes.is_empty(), "rig needs at least one data disk");
        anyhow::ensure!(parity_count >= 1, "rig needs at least one parity disk");

        // Real on-disk scratch (not tmpfs) so ublk/O_DIRECT work; see
        // crate::scratch_base for the rationale.
        let dir = tempfile::Builder::new()
            .prefix("ferraid-arr-")
            .tempdir_in(crate::scratch_base())
            .context("create array scratch dir under scratch_base")?;

        let host_config_dir = dir.path().join("pools");
        std::fs::create_dir_all(&host_config_dir)
            .context("create per-rig host_config_dir under scratch dir")?;

        // Data backing files: usable Partition 1 + 18 MiB GPT overhead.
        let mut data_paths = Vec::with_capacity(data_sizes.len());
        for (i, &size) in data_sizes.iter().enumerate() {
            let p = dir.path().join(format!("data{i}.img"));
            create_sized_file(&p, data_backing_len(size))
                .with_context(|| format!("create data disk {i}"))?;
            data_paths.push(p);
        }

        // Parity backing files: cover the largest data Partition 1 + 18 MiB GPT overhead.
        let max_data = data_sizes.iter().copied().max().unwrap_or(0);
        let pcover = max_data
            .div_ceil(DEFAULT_GRANULE_SIZE)
            .max(1)
            .saturating_mul(DEFAULT_GRANULE_SIZE);
        let parity_size = parity_backing_len(pcover, RIG_REGION_SIZE);
        let mut parity_paths = Vec::with_capacity(parity_count);
        for i in 0..parity_count {
            let p = dir.path().join(format!("parity{i}.img"));
            create_sized_file(&p, parity_size)
                .with_context(|| format!("create parity disk {i}"))?;
            parity_paths.push(p);
        }

        let report = pool_create::format_pool_with_options(
            "rig",
            &data_paths,
            &parity_paths,
            DEFAULT_GRANULE_SIZE,
            RIG_REGION_SIZE,
            &CreateOptions {
                metadata_mode: MetadataMode::Gpt,
                data_init: DataInitMode::Fresh,
                host_config_dir: Some(host_config_dir.clone()),
                ..Default::default()
            },
        )
        .context("format_pool_with_options (symmetric Gpt)")?;

        let run_dir_guard = tempfile::Builder::new()
            .prefix("fr-")
            .tempdir_in("/tmp")
            .context("create short rig run_dir under /tmp")?;
        let run_dir = run_dir_guard.path().to_path_buf();
        let socket =
            ferraid_datapath::disk::pool_lock::admin_sock_path(&run_dir, report.array_guid);
        let mon_socket =
            ferraid_datapath::disk::pool_lock::mon_sock_path(&run_dir, report.array_guid);
        Ok(Self {
            _dir: dir,
            _run_dir: run_dir_guard,
            host_config_dir,
            array_guid: report.array_guid,
            data_paths,
            parity_paths,
            run_dir,
            socket,
            mon_socket,
        })
    }

    /// Convenience: usable data-disk sizes given in MiB.
    pub fn create_mb(data_mb: &[u64], parity_count: usize) -> Result<Self> {
        let sizes: Vec<u64> = data_mb.iter().map(|m| m << 20).collect();
        Self::create(&sizes, parity_count)
    }

    /// Every member device path, data disks then parity disks — what
    /// `ferraid up rig --foreground --device ...` (and [`start`](Self::start))
    /// consume.
    pub fn device_paths(&self) -> Vec<PathBuf> {
        self.data_paths
            .iter()
            .chain(self.parity_paths.iter())
            .cloned()
            .collect()
    }

    /// Per-rig isolated host config store directory (`<scratch>/pools`).
    pub fn host_config_dir(&self) -> &Path {
        &self.host_config_dir
    }

    /// Assemble and start the array in-process (runs crash recovery first).
    /// The returned [`ArrayHandle`]'s `stop` performs a clean shutdown; its
    /// `Drop` tears the ublk devices down regardless.
    pub fn start(&self) -> Result<ArrayHandle> {
        self.start_with_devices(&self.device_paths())
    }

    /// Assemble and start the array in-process over a caller-chosen device
    /// list (e.g. after swapping in a spare or omitting a failed disk) using
    /// this rig's isolated `host_config_dir`.
    pub fn start_with_devices(&self, devices: &[PathBuf]) -> Result<ArrayHandle> {
        array_target::start_array_with_options(
            devices,
            StartOptions {
                host_config_dir: Some(self.host_config_dir.clone()),
                ..Default::default()
            },
        )
    }

    /// Standardized runtime directory (`--run-dir`) for child-daemon runs.
    pub fn run_dir(&self) -> &Path {
        &self.run_dir
    }

    /// The admin control socket path (`<run_dir>/pools/<guid>/admin.sock`) for
    /// child-daemon runs (for IPC checks; the in-process [`start`](Self::start)
    /// does not serve RPC).
    pub fn control_socket(&self) -> &Path {
        &self.socket
    }

    /// The read-only monitor socket path (`<run_dir>/pools/<guid>/mon.sock`)
    /// for child-daemon runs.
    pub fn mon_socket(&self) -> &Path {
        &self.mon_socket
    }

    /// The backing file behind data disk `i` (for eject / direct inspection).
    pub fn data_backing(&self, i: usize) -> &Path {
        &self.data_paths[i]
    }

    /// Create a fresh, zeroed spare backing file the size of data disk `i`'s
    /// backing file (usable + tail reserve, for `replace`). It lives in the
    /// rig's scratch dir so it is removed on rig drop. Returns its path.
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
pub fn create_sized_file(path: &Path, len: u64) -> Result<()> {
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
