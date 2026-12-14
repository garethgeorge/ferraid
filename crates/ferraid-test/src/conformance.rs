use anyhow::Result;
use ferraid_engine::datapath::ublk::ramdisk::RamdiskConfig;

use crate::device::{DeviceProvider, RamdiskProvider};
use crate::fs::{self, FsType};
use crate::workload::{self, WorkloadConfig};

/// Configuration for running a full conformance test.
pub struct ConformanceTestConfig {
    pub fs_type: FsType,
    pub workload: WorkloadConfig,
    pub ramdisk: RamdiskConfig,
}

impl Default for ConformanceTestConfig {
    fn default() -> Self {
        Self {
            fs_type: FsType::Ext4,
            workload: WorkloadConfig::default(),
            ramdisk: RamdiskConfig::default(),
        }
    }
}

/// Run the full conformance test with a ramdisk backend.
pub fn run_conformance_test(config: ConformanceTestConfig) -> Result<()> {
    let provider = RamdiskProvider {
        config: config.ramdisk,
    };
    run_conformance_test_with_provider(&provider, config.fs_type, &config.workload)
}

/// Run the full conformance test with any device provider.
pub fn run_conformance_test_with_provider(
    provider: &dyn DeviceProvider,
    fs_type: FsType,
    workload_config: &WorkloadConfig,
) -> Result<()> {
    let workload_config = workload_config.clone();
    provider.with_device(Box::new(move |device| {
        // Create filesystem
        fs::mkfs(&device.path, fs_type)?;

        // Create temp mount point
        let mount_dir = tempfile::tempdir()?;

        // Mount (MountGuard ensures cleanup on error/panic)
        let guard = fs::mount(&device.path, mount_dir.path())?;

        // Run randomized IO workload
        let result = workload::run_workload(guard.path(), &workload_config)?;

        log::info!(
            "Conformance test passed: {} files, {} bytes written, {} verified",
            result.files_written,
            result.bytes_written,
            result.files_verified,
        );

        // Explicit unmount before device teardown
        guard.unmount()?;

        Ok(())
    }))
}
