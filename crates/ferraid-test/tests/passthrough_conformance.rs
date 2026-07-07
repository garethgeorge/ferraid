use anyhow::Context;
use ferraid_test::conformance::run_conformance_test_with_provider;
use ferraid_test::device::{DeviceProvider, PassthroughProvider};
use ferraid_test::fs::FsType;
use ferraid_test::workload::WorkloadConfig;
use std::io::{Read, Seek, SeekFrom, Write};

#[test]
#[ignore] // Requires root + ublk_drv; run with: just conformance passthrough
fn passthrough_ext4_default() {
    env_logger::try_init().ok();
    let provider = PassthroughProvider {
        size_mb: 64,
        direct_io: true,
        backing_path: None,
    };
    run_conformance_test_with_provider(&provider, FsType::Ext4, &WorkloadConfig::default())
        .unwrap();
}

#[test]
#[ignore]
fn passthrough_xfs_default() {
    env_logger::try_init().ok();
    let provider = PassthroughProvider {
        size_mb: 512, // XFS requires >300MB
        direct_io: true,
        backing_path: None,
    };
    run_conformance_test_with_provider(&provider, FsType::Xfs, &WorkloadConfig::default()).unwrap();
}

#[test]
#[ignore]
fn passthrough_ext4_buffered() {
    env_logger::try_init().ok();
    let provider = PassthroughProvider {
        size_mb: 64,
        direct_io: false, // exercise the buffered (page-cache) backing path
        backing_path: None,
    };
    run_conformance_test_with_provider(&provider, FsType::Ext4, &WorkloadConfig::default())
        .unwrap();
}

/// Proves the pass-through is truly 1:1 and that guest FLUSH reaches the
/// backing store: write a recognizable marker straight to the raw block
/// device (no filesystem), sync, shut the device down, then confirm the
/// marker bytes are present at the same offset in the backing *file*.
#[test]
#[ignore]
fn passthrough_durability_smoke() {
    env_logger::try_init().ok();

    const MARKER_OFFSET: u64 = 8 * 1024 * 1024; // 8 MiB
    const MARKER_LEN: usize = 1024 * 1024; // 1 MiB

    // Backing file on real on-disk scratch (not tmpfs — O_DIRECT needs it; see
    // ferraid_test::scratch_base). Kept alive in this scope so it survives
    // device shutdown for read-back.
    let backing = tempfile::Builder::new()
        .prefix("ferraid-pt-dur-")
        .suffix(".img")
        .tempfile_in(ferraid_test::scratch_base())
        .expect("create backing file under scratch_base");
    let backing_path = backing.path().to_path_buf();

    // A recognizable, non-trivial pattern.
    let marker: Vec<u8> = (0..MARKER_LEN).map(|i| (i as u8) ^ 0xA5).collect();
    let marker_for_closure = marker.clone();

    let provider = PassthroughProvider {
        size_mb: 64,
        direct_io: true,
        backing_path: Some(backing_path.clone()),
    };

    provider
        .with_device(Box::new(move |device| {
            // Write straight to the raw block device using ordinary buffered
            // writes, then sync_all(): that fsync becomes a ublk FLUSH, which
            // the pass-through maps to fdatasync on the backing file.
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .open(&device.path)
                .with_context(|| format!("open {}", device.path.display()))?;
            f.seek(SeekFrom::Start(MARKER_OFFSET))?;
            f.write_all(&marker_for_closure)?;
            f.sync_all()
                .context("sync_all on ublk device (issues FLUSH)")?;
            Ok(())
        }))
        .expect("passthrough durability closure failed");

    // Device is shut down; read the backing file directly and check the marker.
    let mut backing_file =
        std::fs::File::open(&backing_path).expect("reopen backing file after shutdown");
    backing_file
        .seek(SeekFrom::Start(MARKER_OFFSET))
        .expect("seek backing file");
    let mut got = vec![0u8; MARKER_LEN];
    backing_file
        .read_exact(&mut got)
        .expect("read marker region from backing file");

    assert!(
        got == marker,
        "marker bytes not found intact in backing file at offset {MARKER_OFFSET}: \
         pass-through or FLUSH did not reach the backing store"
    );
}
