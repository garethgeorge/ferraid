//! Milestone M7 (degraded reads + rebuild) and M8 (scrub + repair) VM
//! conformance tests, driven through the in-process array API.
//!
//! Every test here is `#[ignore]` and requires root + ublk_drv; run them in the
//! Lima VM with:
//!
//! ```text
//! just conformance degraded_scrub
//! ```
//!
//! which expands to `sudo -E cargo test -p ferraid-test -- --ignored degraded_scrub`.
//!
//! Both tests use [`ArrayRig`] → `start_array` and drive Fail/Replace/Scrub via
//! the `ArrayHandle` helpers (which round-trip through the coordinator mailbox,
//! exactly as the daemon's control RPC does).

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_core::array::DiskHealth;
use ferraid_core::disk_ref::DiskRef;
use ferraid_datapath::ublk::array_target::ArrayHandle;
use ferraid_test::array_rig::{ArrayRig, GPT_PAYLOAD_OFFSET};
use ferraid_test::fs::{self, FsType};
use ferraid_test::workload::{self, WorkloadConfig};

/// Size for a data disk that must hold a real XFS filesystem (this xfsprogs
/// refuses to make a filesystem smaller than 300 MB).
const FS_DISK_MB: u64 = 400;
/// Size for a data disk exercised only at the device level (raw markers). Kept
/// small so rebuild/scrub over its granules is quick.
const RAW_DISK_MB: u64 = 64;
/// Marker offset — granule-aligned (64 KiB granule), inside region 0.
const MARK_OFF: u64 = 8 * 1024 * 1024;
/// Marker length — 2 whole 64 KiB granules.
const MARK_LEN: usize = 128 * 1024;

/// A modest workload (few small files) — fast, and well within a 64 MiB fs.
fn small_workload(seed: u64) -> WorkloadConfig {
    WorkloadConfig {
        seed,
        num_files: 20,
        min_file_size: 1,
        max_file_size: 128 * 1024,
    }
}

/// A deterministic marker byte pattern (never all-zero).
fn marker(salt: u8) -> Vec<u8> {
    (0..MARK_LEN).map(|i| (i as u8) ^ salt ^ 0xA5).collect()
}

/// Write `data` at `off` to a raw block device and FLUSH it (sync_all issues a
/// ublk FLUSH → array flush of data + parity, so the bytes are durable).
fn write_marker(dev: &Path, off: u64, data: &[u8]) -> Result<()> {
    let mut f = OpenOptions::new()
        .write(true)
        .open(dev)
        .with_context(|| format!("open {} for marker write", dev.display()))?;
    f.seek(SeekFrom::Start(off)).context("seek")?;
    f.write_all(data).context("write marker")?;
    f.sync_all().context("sync_all (issues FLUSH)")?;
    Ok(())
}

/// Read `len` bytes at `off` from a raw block device.
fn read_dev(dev: &Path, off: u64, len: usize) -> Result<Vec<u8>> {
    let mut f = File::open(dev).with_context(|| format!("open {}", dev.display()))?;
    f.seek(SeekFrom::Start(off)).context("seek")?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).context("read")?;
    Ok(buf)
}

/// Read `len` bytes at `off` from a regular file (backing-file inspection).
fn read_file_region(path: &Path, off: u64, len: usize) -> Result<Vec<u8>> {
    read_dev(path, off, len)
}

/// Invalidate a block device's buffer cache so the next read genuinely reaches
/// the array (rather than returning bytes cached before we failed the disk).
fn flush_bufs(dev: &Path) -> Result<()> {
    let status = Command::new("blockdev")
        .arg("--flushbufs")
        .arg(dev)
        .status()
        .context("run blockdev --flushbufs")?;
    anyhow::ensure!(
        status.success(),
        "blockdev --flushbufs failed on {}",
        dev.display()
    );
    Ok(())
}

/// Poll status until member `disk` is Healthy again (rebuild complete), or fail.
fn wait_rebuild_done(handle: &ArrayHandle, disk: DiskRef, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        let snap = handle.status().context("status during rebuild")?;
        let health = snap
            .members
            .iter()
            .find(|m| m.dref == disk)
            .map(|m| m.health);
        if health == Some(DiskHealth::Healthy) {
            return Ok(());
        }
        anyhow::ensure!(
            Instant::now() < deadline,
            "rebuild of {disk:?} did not finish in time (health={health:?}, rebuild={:?})",
            snap.op(ferraid_core::array::OpKind::Rebuild)
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// M7: fail a data disk mid-life, prove the surviving fs still verifies and the
/// failed disk's bytes still read back (reconstructed), then replace + rebuild,
/// scrub clean, and confirm the rebuilt spare holds the original bytes.
#[test]
#[ignore]
fn degraded_scrub_read_and_rebuild() {
    env_logger::try_init().ok();

    // vdev0 (data 0) carries the XFS filesystem; vdev1 (data 1) is exercised
    // raw and is the disk we fail + rebuild.
    let rig = ArrayRig::create_mb(&[FS_DISK_MB, RAW_DISK_MB], 1).expect("create rig");
    let handle = rig.start().expect("start array");
    let vdevs: Vec<std::path::PathBuf> =
        handle.vdevs().iter().map(|v| v.bdev_path.clone()).collect();
    assert_eq!(vdevs.len(), 2, "expected 2 vdevs");
    let dev1 = DiskRef::Data(1);

    // vdev0: a real XFS filesystem with a verifiable workload.
    let wl = small_workload(0xD1);
    {
        fs::mkfs(&vdevs[0], FsType::Xfs).expect("mkfs vdev0");
        let md = tempfile::tempdir().unwrap();
        let guard = fs::mount(&vdevs[0], md.path()).expect("mount vdev0");
        workload::run_workload(guard.path(), &wl).expect("workload vdev0");
        guard.unmount().expect("unmount vdev0");
    }

    // vdev1: a known marker written straight to the device (no fs), durable.
    let mark = marker(0x11);
    write_marker(&vdevs[1], MARK_OFF, &mark).expect("write marker to vdev1");
    // Baseline: the healthy device returns it.
    assert_eq!(
        read_dev(&vdevs[1], MARK_OFF, MARK_LEN).expect("baseline read vdev1"),
        mark,
        "healthy vdev1 must return the marker"
    );

    // Fail data disk 1 (by its config member name).
    handle.fail("d1").expect("fail data disk 1");
    {
        let snap = handle.status().expect("status after fail");
        let h1 = snap
            .members
            .iter()
            .find(|m| m.dref == dev1)
            .map(|m| m.health);
        assert_eq!(h1, Some(DiskHealth::Failed), "d1 should be Failed");
    }

    // vdev0's filesystem must still verify (d0 healthy, parity healthy).
    {
        let md = tempfile::tempdir().unwrap();
        let guard = fs::mount(&vdevs[0], md.path()).expect("remount vdev0 degraded");
        let n = workload::verify_workload(guard.path(), &wl).expect("verify vdev0 degraded");
        assert_eq!(
            n, wl.num_files,
            "all vdev0 files must verify while d1 is failed"
        );
        guard.unmount().expect("unmount vdev0");
    }

    // Degraded read: vdev1's marker must reconstruct from d0 + parity. Drop the
    // buffer cache first so the read really goes through the array.
    flush_bufs(&vdevs[1]).expect("flushbufs vdev1");
    assert_eq!(
        read_dev(&vdevs[1], MARK_OFF, MARK_LEN).expect("degraded read vdev1"),
        mark,
        "degraded vdev1 must reconstruct the marker"
    );
    {
        let snap = handle.status().expect("status after degraded read");
        assert!(
            snap.stats.degraded_reads >= 1,
            "expected >=1 degraded read, got {}",
            snap.stats.degraded_reads
        );
        assert!(
            snap.stats.reconstructed_granules >= 1,
            "expected reconstructed granules, got {}",
            snap.stats.reconstructed_granules
        );
    }

    // Replace d1 with a fresh backing file and let the rebuild run.
    let spare = rig.make_spare(1).expect("make spare");
    handle.replace("d1", &spare).expect("replace d1");
    wait_rebuild_done(&handle, dev1, Duration::from_secs(120)).expect("rebuild completes");

    // A full scrub of the now-healthy array must complete and find every
    // stripe codeword-consistent (nothing for it to rewrite).
    let summary = handle.scrub().expect("scrub");
    let report = summary.scrub_report().unwrap();
    assert!(report.progress.total > 0, "scrub covered no granules");
    assert_eq!(
        report.repaired_parity, 0,
        "scrub after rebuild must find the array consistent, got {summary:?}"
    );

    handle.stop().expect("clean stop");

    // Device-level rebuild proof: the replacement backing file now holds the
    // reconstructed marker — identical to the original d1 backing file's
    // pre-fail content over the marker region.
    let orig = read_file_region(rig.data_backing(1), GPT_PAYLOAD_OFFSET + MARK_OFF, MARK_LEN)
        .expect("read orig d1");
    let rebuilt =
        read_file_region(&spare, GPT_PAYLOAD_OFFSET + MARK_OFF, MARK_LEN).expect("read spare");
    assert_eq!(orig, mark, "original d1 backing must still hold the marker");
    assert_eq!(
        rebuilt, mark,
        "rebuilt spare must hold the reconstructed marker"
    );
}

/// M8: corrupt a data backing file behind ferraid's back, then scrub — the
/// codeword mismatch must be detected and parity REWRITTEN from the (now
/// corrupt) data, which is adopted as truth. The corrupted bytes stay.
///
/// Policy change: no content hashes — data disks are always trusted; silent
/// data corruption is adopted, not repaired. (UNRAID-style scrub: parity is
/// the only thing ever rewritten.)
#[test]
#[ignore]
fn degraded_scrub_adopts_backing_corruption() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[RAW_DISK_MB, RAW_DISK_MB], 1).expect("create rig");

    // Phase 1: write a known marker to BOTH data vdevs at the same offset (so
    // the marker stripe has real, non-zero content on every member), then
    // clean stop so parity is durable.
    let mark0 = marker(0x20);
    let mark1 = marker(0x21);
    {
        let handle = rig.start().expect("start #1");
        let vdevs: Vec<std::path::PathBuf> =
            handle.vdevs().iter().map(|v| v.bdev_path.clone()).collect();
        write_marker(&vdevs[0], MARK_OFF, &mark0).expect("marker vdev0");
        write_marker(&vdevs[1], MARK_OFF, &mark1).expect("marker vdev1");
        handle.stop().expect("clean stop #1");
    }

    // Corrupt data disk 0's backing file in place, at the marker offset. The
    // parity still describes the original bytes, so the stripe is now
    // codeword-inconsistent — silent corruption the scrub must catch.
    let garbage: Vec<u8> = (0..MARK_LEN)
        .map(|i| (i as u8).wrapping_mul(31) ^ 0x7E)
        .collect();
    {
        assert_ne!(garbage, mark0, "garbage must differ from the marker");
        let mut f = OpenOptions::new()
            .write(true)
            .open(rig.data_backing(0))
            .expect("open d0 backing for corruption");
        f.seek(SeekFrom::Start(GPT_PAYLOAD_OFFSET + MARK_OFF))
            .expect("seek");
        f.write_all(&garbage).expect("write garbage");
        f.sync_all().expect("sync corruption");
    }

    // Phase 2: restart (clean recovery), scrub, verify the adoption semantics.
    let handle = rig.start().expect("start #2");
    assert!(handle.was_clean, "clean-stopped array must recover clean");
    let vdevs: Vec<std::path::PathBuf> =
        handle.vdevs().iter().map(|v| v.bdev_path.clone()).collect();

    let summary = handle.scrub().expect("scrub");
    let report = summary.scrub_report().unwrap();
    assert!(
        report.repaired_parity >= 1,
        "scrub must rewrite parity for >=1 inconsistent stripe, got {summary:?}"
    );
    assert!(
        !report.repairs.items.is_empty(),
        "the summary must say WHERE it repaired parity, got {summary:?}"
    );

    // The CORRUPTED bytes are served through vdev0: the data was adopted as
    // truth, never restored from parity.
    flush_bufs(&vdevs[0]).expect("flushbufs vdev0");
    assert_eq!(
        read_dev(&vdevs[0], MARK_OFF, MARK_LEN).expect("read vdev0 after scrub"),
        garbage,
        "vdev0 must serve the adopted (corrupted) bytes after scrub"
    );

    // A second scrub finds the array fully consistent (parity now matches the
    // adopted data).
    let summary2 = handle.scrub().expect("second scrub");
    assert_eq!(
        summary2.scrub_report().unwrap().repaired_parity,
        0,
        "second scrub must find the array consistent, got {summary2:?}"
    );

    handle.stop().expect("clean stop #2");

    // Device-level proof: the corruption REMAINS in the backing file (adopted,
    // not repaired in place).
    let adopted = read_file_region(rig.data_backing(0), GPT_PAYLOAD_OFFSET + MARK_OFF, MARK_LEN)
        .expect("read d0 backing");
    assert_eq!(
        adopted, garbage,
        "d0 backing file must still hold the corrupted (adopted) bytes"
    );
}
