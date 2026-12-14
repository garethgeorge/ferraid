use anyhow::{Context, Result};
use ferraid_engine::datapath::ublk::passthrough::{PassthroughConfig, PassthroughDevice};
use ferraid_engine::datapath::ublk::ramdisk::{RamdiskConfig, RamdiskDevice};
use std::path::PathBuf;

/// A block device that is live and ready for I/O.
pub struct LiveDevice {
    pub path: PathBuf,
}

/// Trait for creating a block device and running a closure while it is live.
///
/// This is the primary extensibility point: future implementations can provide
/// RAID arrays, error-injecting devices, etc.
/// Closure run against a live device by [`DeviceProvider::with_device`].
pub type DeviceFn = Box<dyn FnOnce(&LiveDevice) -> Result<()> + Send + Sync>;

pub trait DeviceProvider {
    fn with_device(&self, f: DeviceFn) -> Result<()>;
}

/// Provides a ramdisk-backed ublk block device.
pub struct RamdiskProvider {
    pub config: RamdiskConfig,
}

impl DeviceProvider for RamdiskProvider {
    fn with_device(&self, f: DeviceFn) -> Result<()> {
        let dev = RamdiskDevice::create(&self.config)?;
        let device = LiveDevice {
            path: dev.bdev_path(),
        };

        let result = f(&device);

        // Always tear down the device, even if the test failed.
        if let Err(e) = dev.shutdown() {
            log::error!("failed to shut down ramdisk after test: {}", e);
        }

        result
    }
}

/// Provides a pass-through ublk block device backed by a regular file.
///
/// The backing file is passed through 1:1: the block device contents are
/// byte-identical to the file, and guest FLUSH maps to `fdatasync`. The
/// backing file must NOT live on tmpfs (O_DIRECT fails there), so it is
/// created under `/var/tmp` by default.
pub struct PassthroughProvider {
    /// Size of the backing file, in mebibytes.
    pub size_mb: u64,
    /// Open the backing store with O_DIRECT (bypass the page cache).
    pub direct_io: bool,
    /// Explicit backing file path. When set, the caller owns the file's
    /// lifetime: it survives `with_device`, enabling post-shutdown inspection
    /// of the backing store (used by the durability smoke test). When `None`,
    /// a throwaway file under `/var/tmp` is created and removed on teardown.
    pub backing_path: Option<PathBuf>,
}

impl Default for PassthroughProvider {
    fn default() -> Self {
        Self {
            size_mb: 64,
            direct_io: true,
            backing_path: None,
        }
    }
}

impl PassthroughProvider {
    /// Create a provider with a throwaway backing file of the given size.
    pub fn new(size_mb: u64) -> Self {
        Self {
            size_mb,
            ..Default::default()
        }
    }
}

impl DeviceProvider for PassthroughProvider {
    fn with_device(&self, f: DeviceFn) -> Result<()> {
        // Hold the scratch directory (if any) for the whole scope so its
        // cleanup runs last, after the device has been shut down.
        let mut _tmpdir: Option<tempfile::TempDir> = None;
        let backing_path = match &self.backing_path {
            Some(p) => p.clone(),
            None => {
                // Real on-disk scratch (not tmpfs) so O_DIRECT works; see
                // crate::scratch_base for the rationale.
                let dir = tempfile::Builder::new()
                    .prefix("ferraid-pt-")
                    .tempdir_in(crate::scratch_base())
                    .context("create passthrough backing dir under scratch_base")?;
                let p = dir.path().join("backing.img");
                _tmpdir = Some(dir);
                p
            }
        };

        // Create and size the backing file before bringing up the device.
        {
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&backing_path)
                .with_context(|| format!("create backing file {}", backing_path.display()))?;
            file.set_len(self.size_mb << 20)
                .context("size passthrough backing file")?;
        }

        let mut config = PassthroughConfig::new(&backing_path);
        config.direct_io = self.direct_io;

        let dev = PassthroughDevice::create(&config)?;
        let device = LiveDevice {
            path: dev.bdev_path(),
        };

        let result = f(&device);

        // Always tear down the device, even if the test failed.
        if let Err(e) = dev.shutdown() {
            log::error!("failed to shut down passthrough device after test: {}", e);
        }

        result
    }
}
