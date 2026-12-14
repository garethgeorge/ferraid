use ferraid_engine::datapath::ublk::ramdisk::RamdiskConfig;
use ferraid_test::conformance::{ConformanceTestConfig, run_conformance_test};
use ferraid_test::fs::FsType;
use ferraid_test::workload::WorkloadConfig;

#[test]
#[ignore] // Requires root + ublk_drv; run with: just conformance
fn conformance_ext4_default() {
    env_logger::try_init().ok();
    let config = ConformanceTestConfig {
        fs_type: FsType::Ext4,
        ..Default::default()
    };
    run_conformance_test(config).unwrap();
}

#[test]
#[ignore]
fn conformance_xfs_default() {
    env_logger::try_init().ok();
    let config = ConformanceTestConfig {
        fs_type: FsType::Xfs,
        ramdisk: RamdiskConfig { size_mb: 512 }, // XFS requires >300MB
        ..Default::default()
    };
    run_conformance_test(config).unwrap();
}

#[test]
#[ignore]
fn conformance_ext4_large_files() {
    env_logger::try_init().ok();
    let config = ConformanceTestConfig {
        fs_type: FsType::Ext4,
        workload: WorkloadConfig {
            num_files: 10,
            min_file_size: 512 * 1024,
            max_file_size: 4 * 1024 * 1024,
            ..Default::default()
        },
        ramdisk: RamdiskConfig { size_mb: 64 },
    };
    run_conformance_test(config).unwrap();
}
