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
use ferraid_core::layout::DEFAULT_GRANULE_SIZE;
use ferraid_core::meta::Guid;
use ferraid_core::meta_region::{META_RESERVE_BYTES, MetaGeometry, MetaParams};
use ferraid_engine::datapath::ublk::array_target::{self, ArrayHandle};
use ferraid_engine::storage::pool_create;

/// Region size for rig arrays. `DEFAULT_REGION_SIZE` is 1 GiB, and
/// `MetaGeometry` requires a parity disk to keep at least one region of
/// usable space below its tail metadata region — far larger than the
/// MiB-scale disks conformance tests use. 64 MiB (the pre-M2 default) keeps
/// rig arrays small while still exercising multi-region intent tracking.
pub const RIG_REGION_SIZE: u64 = 64 << 20;

/// Parity backing-file length for a given parity cover: `pcover` plus the
/// production tail metadata reserve ([`META_RESERVE_BYTES`]) plus slack; the
/// files are sparse, so the fixed reserve costs no real bytes. `MetaGeometry`
/// confirms the length actually leaves `pcover` usable bytes.
pub fn parity_backing_len(pcover: u64, region_size: u64) -> u64 {
    let mut len = pcover + META_RESERVE_BYTES + (8 << 20);
    loop {
        if let Ok(g) = MetaGeometry::parity(len, region_size, MetaParams::default())
            && g.usable() >= pcover
        {
            return len;
        }
        len += 1 << 20;
    }
}

/// Data backing-file length for a desired USABLE (vdev-visible) size: the
/// usable area plus the fixed tail metadata reserve ([`META_RESERVE_BYTES`])
/// every data disk carries (anchor + config slots; sparse-backed).
pub fn data_backing_len(usable: u64) -> u64 {
    usable + META_RESERVE_BYTES
}

/// A formatted, ready-to-start throwaway array plus the paths needed to inspect
/// or eject its members afterwards.
pub struct ArrayRig {
    /// Owns the scratch directory; its `Drop` removes every backing file.
    /// Held (not `_`-discarded at construction) so cleanup runs on rig
    /// drop, after any `ArrayHandle` has been stopped.
    _dir: tempfile::TempDir,
    /// Short `/tmp/fr-XXXXXX` runtime dir so `<run_dir>/pools/<64-hex>/pool.sock`
    /// stays strictly below Linux's 108-byte `SUN_LEN` Unix socket limit.
    _run_dir: tempfile::TempDir,
    /// The pool's array GUID (from the format report).
    pub array_guid: Guid,
    /// Backing file for each data disk, in member order (d0, d1, ...).
    pub data_paths: Vec<PathBuf>,
    /// Backing file for each parity disk, in member order (p0, p1, ...).
    pub parity_paths: Vec<PathBuf>,
    /// Standardized runtime directory (`--run-dir`) for child-daemon runs.
    pub run_dir: PathBuf,
    /// Control socket path (`<run_dir>/pools/<guid>/pool.sock`) for child-daemon runs.
    pub socket: PathBuf,
}

impl ArrayRig {
    /// Build and format an array whose data vdevs expose the given USABLE
    /// byte sizes, with `parity_count` parity disks. Each data backing file
    /// is the usable size plus the fixed tail metadata reserve; each parity
    /// disk is sized to the largest usable data length rounded up to a
    /// granule PLUS the tail metadata reserve that holds the disk's own
    /// write-intent log (the minimum `format_pool` accepts).
    pub fn create(data_sizes: &[u64], parity_count: usize) -> Result<Self> {
        anyhow::ensure!(!data_sizes.is_empty(), "rig needs at least one data disk");
        anyhow::ensure!(parity_count >= 1, "rig needs at least one parity disk");

        // Real on-disk scratch (not tmpfs) so ublk/O_DIRECT work; see
        // crate::scratch_base for the rationale.
        let dir = tempfile::Builder::new()
            .prefix("ferraid-arr-")
            .tempdir_in(crate::scratch_base())
            .context("create array scratch dir under scratch_base")?;

        // Data backing files: usable size + the fixed tail reserve.
        let mut data_paths = Vec::with_capacity(data_sizes.len());
        for (i, &size) in data_sizes.iter().enumerate() {
            let p = dir.path().join(format!("data{i}.img"));
            create_sized_file(&p, data_backing_len(size))
                .with_context(|| format!("create data disk {i}"))?;
            data_paths.push(p);
        }

        // Parity must cover the biggest USABLE data length (granule-aligned)
        // PLUS its own tail metadata region (which carries that disk's
        // intent log).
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

        // Format the pool: anchors + mirrored config on every member, and
        // each parity disk's tail intent log (writes nothing to the data
        // AREAS). This marks EVERY intent region dirty, so the FIRST `start`
        // performs the initial parity sync (boots was_clean=false with
        // recovered_regions == regions_to_sync); only subsequent clean
        // restarts boot clean. Members are named d0, d1, ... / p0, p1, ...
        let report = pool_create::format_pool(
            "rig",
            &data_paths,
            &parity_paths,
            DEFAULT_GRANULE_SIZE,
            RIG_REGION_SIZE,
        )
        .context("format_pool (stamp identity + format metadata)")?;

        let run_dir_guard = tempfile::Builder::new()
            .prefix("fr-")
            .tempdir_in("/tmp")
            .context("create short rig run_dir under /tmp")?;
        let run_dir = run_dir_guard.path().to_path_buf();
        let socket =
            ferraid_engine::storage::pool_lock::pool_sock_path(&run_dir, report.array_guid);
        Ok(Self {
            _dir: dir,
            _run_dir: run_dir_guard,
            array_guid: report.array_guid,
            data_paths,
            parity_paths,
            run_dir,
            socket,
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

    /// Assemble and start the array in-process (runs crash recovery first).
    /// The returned [`ArrayHandle`]'s `stop` performs a clean shutdown; its
    /// `Drop` tears the ublk devices down regardless.
    pub fn start(&self) -> Result<ArrayHandle> {
        array_target::start_array(&self.device_paths())
    }

    /// Standardized runtime directory (`--run-dir`) for child-daemon runs.
    pub fn run_dir(&self) -> &Path {
        &self.run_dir
    }

    /// The control socket path (`<run_dir>/pools/<guid>/pool.sock`) for
    /// child-daemon runs (for IPC checks; the in-process [`start`](Self::start)
    /// does not serve RPC).
    pub fn control_socket(&self) -> &Path {
        &self.socket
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
