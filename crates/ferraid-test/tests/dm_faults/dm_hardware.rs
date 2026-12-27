//! Hardware-failure device-mapper conformance tests (`#[ignore]`; root + ublk +
//! device-mapper inside the NixOS KVM VM):
//!
//! 1. [`dm_log_writes_reordered_and_torn_xfs_ext4_crash_consistency`] — records
//!    all 3 backing disks (`d0` XFS, `d1` ext4, `p0` parity) through
//!    `dm-log-writes`, crashes with `SIGKILL` before `IdleClear`, and replays
//!    four crash-state cuts (`ExactBarrier`, `ReorderedSuffix`,
//!    `RandomSubsetOutOfOrder`, `RandomSubsetWithTorn512B`), verifying per-disk
//!    post-cut coverage, unclean recovery, clean journal replay +
//!    `xfs_repair -n` / `e2fsck -fn`, exact SHA-256 survival of every committed
//!    file, and zero parity mismatches (`verify_assert_zero`).
//! 2. [`dm_log_writes_4kn_crash_consistency`] — exercises the same
//!    `dm-log-writes` power-loss suite on native 4Kn (`4096`-byte logical sector)
//!    backing devices (`LoopDev::attach_4k` + `DmLogWrites::create_4k`) across
//!    `ExactBarrier` and `RandomSubsetWithTorn512B`.
//! 3. [`dm_gpt_adopt_crash_consistency_via_log_writes`] — records
//!    `ferraid pool create --keep-existing-data` (default on-disk placement)
//!    onto a pre-populated XFS GPT disk through `dm-log-writes`, proving
//!    strict zero-touch on `d0` (zero writes/discards logged to `d0`,
//!    byte-for-byte identical image, single-partition GPT unchanged with no
//!    Partition 2 appended, `data-0` recorded with `meta_part_uuid = None`
//!    while `parity-0` carries Partition 2), and verifying Partition 1 mounts
//!    cleanly via the kernel EFI parser with `adopted.bin` verbatim.
//! 4. [`dm_hung_drive_liveness_and_timeout_degrade`] — suspends a data disk
//!    (`d1`) and a parity disk (`p0`) via `dmsetup suspend --noflush --nolockfs`
//!    to simulate a hung drive / SCSI timeout, proving sibling write/read
//!    liveness while stalled, transient stall recovery, and clean EIO degrade
//!    with seamless degraded R/W failover, reconstruction, and follow-up
//!    degraded writes.
//! 5. [`dm_multidisk_high_qd_uring_backpressure`] — drives 48 concurrent
//!    `O_DIRECT` threads (8 disjoint 1 MiB lanes per vdev across a 6 data + 2
//!    parity `P = 2` array) concurrently with `RpcRequest::Scrub { verify_only:
//!    true }`, asserting 0 guest I/O errors, 0 disk failures, verbatim shadow
//!    verification across all 48 lanes, and final `verify_assert_zero`.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use ferraid_control::control::ipc;
use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::meta::{ConfigPlacement, MemberRole, MemberState};
use ferraid_datapath::disk::gpt::{
    FERRAID_META_TYPE_GUID_BYTES, GptPartition, LINUX_FILESYSTEM_TYPE_GUID_BYTES,
    generate_gpt_uuid, read_gpt, write_gpt_layout,
};
use ferraid_datapath::disk::host_config::{CONFIG_IMG_FILENAME, read_verified_config_img};
use ferraid_proto::rpc::{RpcRequest, RpcResponse};
use ferraid_test::array_rig::{create_sized_file, data_backing_len};
use ferraid_test::fs::{
    self, FsType, XfsMount, e2fsck_check, force_unmount, mkfs, mount_ro, mount_ro_norecovery,
    xfs_repair_check,
};
use ferraid_test::harness::{
    DaemonChild, DaemonOpts, DmDevice, LoopDev, blockdev_getsz, cli_with_var_dir,
    create_short_run_dir, dm_target_available, ferraid_binary, file_sha256_hex, os, rpc_status,
    status_member_health, unique_name, verify_assert_zero, wait_devices_gone, wait_for_ping,
    wait_status,
};
use ferraid_test::log_writes::{
    CrashMode, DmLogWrites, LogEntryKind, ParsedLog, copy_sparse, count_volatile_epochs,
    replay_crash_state,
};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

const MARKER_LEN: usize = 64 * 1024; // 64 KiB (4 KiB-aligned)
const OFF_4M: u64 = 4 << 20;
const OFF_16M: u64 = 16 << 20;
const OFF_20M: u64 = 20 << 20;

// ---------------------------------------------------------------------------
// Shared local helpers
// ---------------------------------------------------------------------------

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    std::fs::create_dir_all(dst).with_context(|| format!("create dir {}", dst.display()))?;
    for entry in std::fs::read_dir(src).with_context(|| format!("read dir {}", src.display()))? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        let ft = entry.file_type()?;
        if ft.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else if ft.is_file() {
            std::fs::copy(&src_path, &dst_path).with_context(|| {
                format!("copy {} -> {}", src_path.display(), dst_path.display())
            })?;
        }
    }
    Ok(())
}

/// Deterministic payload varying across every 512 B sector so torn writes and
/// misdirected sectors are immediately detectable.
fn deterministic_payload(tag: u8, seq: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let sector = (i / 512) as u8;
            let byte = (i % 251) as u8;
            tag.wrapping_mul(31)
                .wrapping_add(seq.wrapping_mul(17))
                .wrapping_add(sector.wrapping_mul(7))
                ^ byte
        })
        .collect()
}

/// Create `dir/<name>`, write `data`, `fsync` the file and its parent directory,
/// and return `(name, sha256_hex)`.
fn write_committed_file(dir: &Path, name: &str, data: &[u8]) -> Result<(String, String)> {
    let path = dir.join(name);
    {
        let mut f =
            File::create(&path).with_context(|| format!("create committed {}", path.display()))?;
        f.write_all(data)
            .with_context(|| format!("write committed {}", path.display()))?;
        f.sync_all()
            .with_context(|| format!("fsync committed {}", path.display()))?;
    }
    File::open(dir)
        .with_context(|| format!("open dir {} for fsync", dir.display()))?
        .sync_all()
        .with_context(|| format!("fsync dir {}", dir.display()))?;
    let digest = file_sha256_hex(&path)?;
    Ok((name.to_string(), digest))
}

fn odirect_write_all(f: &File, buf: &[u8], off: u64) -> Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        match f.write_at(&buf[done..], off + done as u64) {
            Ok(0) => bail!(
                "unexpected 0-byte O_DIRECT write at {:#x}",
                off + done as u64
            ),
            Ok(n) => done += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("O_DIRECT write_at {:#x}", off + done as u64));
            }
        }
    }
    Ok(())
}

fn odirect_read_exact(f: &File, buf: &mut [u8], off: u64) -> Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        match f.read_at(&mut buf[done..], off + done as u64) {
            Ok(0) => bail!(
                "unexpected EOF on O_DIRECT read at {:#x}",
                off + done as u64
            ),
            Ok(n) => done += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("O_DIRECT read_at {:#x}", off + done as u64));
            }
        }
    }
    Ok(())
}

/// Open a raw block device read-write with `O_DIRECT` so tests can keep fds
/// open across suspended-device windows without triggering udev `watch`
/// (`IN_CLOSE_WRITE`) or blocking in `bdev_open()` on `disk->open_mutex`.
fn open_odirect_rw(dev: &Path) -> Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_DIRECT)
        .open(dev)
        .with_context(|| format!("open {} O_DIRECT read-write", dev.display()))
}

/// Write a 4 KiB-aligned marker directly to an already-open `O_DIRECT` block
/// device fd and flush via `sync_data()`.
fn write_odirect_marker(f: &File, off: u64, data: &[u8]) -> Result<()> {
    let mut aligned = AlignedBuf::new(data.len());
    aligned.as_mut_slice().copy_from_slice(data);
    odirect_write_all(f, aligned.as_slice(), off)
        .with_context(|| format!("O_DIRECT write_at {off:#x}"))?;
    f.sync_data()
        .with_context(|| format!("O_DIRECT sync_data after write at {off:#x}"))
}

/// Read `len` bytes at `off` from an already-open `O_DIRECT` block device fd,
/// bypassing the Linux page cache without calling `BLKFLSBUF`.
fn read_odirect_marker(f: &File, off: u64, len: usize) -> Result<Vec<u8>> {
    let mut aligned = AlignedBuf::new(len);
    odirect_read_exact(f, aligned.as_mut_slice(), off)
        .with_context(|| format!("O_DIRECT read_at {off:#x}"))?;
    Ok(aligned.as_slice().to_vec())
}

fn wait_member_inflight(sock: &Path, label: &str, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        let info = rpc_status(sock)?;
        let member = info.status.members.iter().find(|m| m.label() == label);
        if member.is_some_and(|m| m.metrics.inflight > 0) {
            return Ok(());
        }
        ensure!(
            Instant::now() < deadline,
            "timed out waiting for {label} metrics.inflight > 0 (member={member:?})"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn wait_member_health(
    sock: &Path,
    label: &str,
    expected: DiskHealth,
    timeout: Duration,
) -> Result<()> {
    wait_status(
        sock,
        &format!("{label} health == {expected:?}"),
        timeout,
        |info| status_member_health(info, label) == Some(expected),
    )
    .map(|_| ())
}

fn member_dev_reads(sock: &Path, label: &str) -> Result<u64> {
    let info = rpc_status(sock)?;
    info.status
        .members
        .iter()
        .find(|m| m.label() == label)
        .map(|m| m.metrics.dev_reads)
        .with_context(|| format!("member {label} not found in status"))
}

// ---------------------------------------------------------------------------
// Tests 1 & 2: dm-log-writes XFS + ext4 crash consistency (512 B & 4Kn)
// ---------------------------------------------------------------------------

fn run_log_writes_crash_suite(use_4kn: bool, modes: &[CrashMode]) -> Result<()> {
    env_logger::try_init().ok();
    ensure!(
        dm_target_available("log-writes"),
        "dm-log-writes target unavailable in this kernel"
    );

    let prefix = if use_4kn {
        "ferraid-logwrites-4k-"
    } else {
        "ferraid-logwrites-"
    };
    let pool_name = if use_4kn { "lwpool4k" } else { "lwpool" };
    let attach_loop = |img: &Path| -> Result<LoopDev> {
        if use_4kn {
            LoopDev::attach_4k(img, false)
        } else {
            LoopDev::attach_raw(img)
        }
    };
    let create_lw = |name: &str, backing: &Path, log: &Path| -> Result<DmLogWrites> {
        if use_4kn {
            DmLogWrites::create_4k(name, backing, log)
        } else {
            DmLogWrites::create(name, backing, log)
        }
    };

    let scratch = tempfile::Builder::new()
        .prefix(prefix)
        .tempdir_in(ferraid_test::scratch_base())
        .context("create scratch dir under scratch_base")?;
    let binary = ferraid_binary()?;

    let var_dir = scratch.path().join("var");
    let host_dir = var_dir.join("pools");
    std::fs::create_dir_all(&host_dir)?;

    let d0_img = scratch.path().join("d0.img");
    let d1_img = scratch.path().join("d1.img");
    let p0_img = scratch.path().join("p0.img");
    create_sized_file(&d0_img, 330 << 20)?;
    create_sized_file(&d1_img, 74 << 20)?;
    create_sized_file(&p0_img, 330 << 20)?;

    let mut xfs_expected: Vec<(String, String)> = Vec::new();
    let mut ext4_expected: Vec<(String, String)> = Vec::new();

    // ---- Bootstrap phase (plain LoopDevs, no dm-log-writes yet) ------------
    {
        let boot_run_dir = create_short_run_dir()?;
        let l_d0 = attach_loop(&d0_img)?;
        let l_d1 = attach_loop(&d1_img)?;
        let l_p0 = attach_loop(&p0_img)?;
        let boot_devs = vec![
            l_d0.path().to_path_buf(),
            l_d1.path().to_path_buf(),
            l_p0.path().to_path_buf(),
        ];

        cli_with_var_dir(
            &binary,
            &var_dir,
            &[
                os("pool"),
                os("create"),
                os(pool_name),
                os("--yes"),
                os("--data"),
                boot_devs[0].as_os_str(),
                os("--data"),
                boot_devs[1].as_os_str(),
                os("--parity"),
                boot_devs[2].as_os_str(),
                os("--run-dir"),
                boot_run_dir.path().as_os_str(),
            ],
        )?;

        let daemon = DaemonChild::spawn(DaemonOpts {
            var_dir: Some(&var_dir),
            ..DaemonOpts::new(
                &binary,
                pool_name,
                &boot_devs,
                boot_run_dir.path(),
                &host_dir,
                2,
            )
        })?;
        let sock = daemon
            .socket_path
            .clone()
            .context("bootstrap daemon missing control socket")?;
        wait_for_ping(&sock, Duration::from_secs(30))?;

        let v0 = PathBuf::from(&daemon.vdev_paths[0]);
        let v1 = PathBuf::from(&daemon.vdev_paths[1]);
        mkfs(&v0, FsType::Xfs)?;
        mkfs(&v1, FsType::Ext4)?;

        let boot_mp_xfs = scratch.path().join("boot_mp_xfs");
        let boot_mp_ext4 = scratch.path().join("boot_mp_ext4");
        std::fs::create_dir_all(&boot_mp_ext4)?;

        let m_xfs = XfsMount::mount_retry(&v0, boot_mp_xfs, Duration::from_secs(30))?;
        let m_ext4 = fs::mount(&v1, &boot_mp_ext4)?;

        xfs_expected.push(write_committed_file(
            m_xfs.path(),
            "base_xfs.bin",
            &deterministic_payload(0xA1, 0, 256 * 1024),
        )?);
        ext4_expected.push(write_committed_file(
            m_ext4.path(),
            "base_ext4.bin",
            &deterministic_payload(0xB2, 0, 256 * 1024),
        )?);

        m_xfs.unmount()?;
        m_ext4.unmount()?;

        let dev_ids = daemon.dev_ids();
        daemon.stop()?;
        wait_devices_gone(&dev_ids, Duration::from_secs(15));
        // l_d0, l_d1, l_p0 detach on scope exit before snapshotting .base images.
    }

    let d0_base = scratch.path().join("d0.base");
    let d1_base = scratch.path().join("d1.base");
    let p0_base = scratch.path().join("p0.base");
    copy_sparse(&d0_img, &d0_base).context("snapshot d0.base")?;
    copy_sparse(&d1_img, &d1_base).context("snapshot d1.base")?;
    copy_sparse(&p0_img, &p0_base).context("snapshot p0.base")?;

    // ---- Record phase (all 3 disks wrapped in DmLogWrites) -----------------
    let d0_log = scratch.path().join("d0.log");
    let d1_log = scratch.path().join("d1.log");
    let p0_log = scratch.path().join("p0.log");
    create_sized_file(&d0_log, 64 << 20)?;
    create_sized_file(&d1_log, 64 << 20)?;
    create_sized_file(&p0_log, 64 << 20)?;

    let var_crash_snapshot = scratch.path().join("var_crash_snapshot");

    let (d0_log_path, d1_log_path, p0_log_path) = {
        let lw_d0 = create_lw(&unique_name("lw_d0"), &d0_img, &d0_log)?;
        let lw_d1 = create_lw(&unique_name("lw_d1"), &d1_img, &d1_log)?;
        let lw_p0 = create_lw(&unique_name("lw_p0"), &p0_img, &p0_log)?;
        let rec_devs = vec![
            lw_d0.path().to_path_buf(),
            lw_d1.path().to_path_buf(),
            lw_p0.path().to_path_buf(),
        ];

        {
            let rec_run_dir = create_short_run_dir()?;
            let mut daemon = DaemonChild::spawn(DaemonOpts {
                var_dir: Some(&var_dir),
                ..DaemonOpts::new(
                    &binary,
                    pool_name,
                    &rec_devs,
                    rec_run_dir.path(),
                    &host_dir,
                    2,
                )
            })?;
            let sock = daemon
                .socket_path
                .clone()
                .context("record daemon missing control socket")?;
            wait_for_ping(&sock, Duration::from_secs(30))?;

            let v0 = PathBuf::from(&daemon.vdev_paths[0]);
            let v1 = PathBuf::from(&daemon.vdev_paths[1]);

            let rec_mp_xfs = scratch.path().join("rec_mp_xfs");
            let rec_mp_ext4 = scratch.path().join("rec_mp_ext4");
            std::fs::create_dir_all(&rec_mp_ext4)?;

            let m_xfs = XfsMount::mount_retry(&v0, rec_mp_xfs.clone(), Duration::from_secs(30))?;
            let m_ext4 = fs::mount(&v1, &rec_mp_ext4)?;

            // 4 committed transactions on both XFS and ext4.
            for tx in 0u8..4 {
                let name = format!("tx_{tx:02}.bin");
                xfs_expected.push(write_committed_file(
                    m_xfs.path(),
                    &name,
                    &deterministic_payload(0xC3, tx, 128 * 1024),
                )?);
                ext4_expected.push(write_committed_file(
                    m_ext4.path(),
                    &name,
                    &deterministic_payload(0xD4, tx, 128 * 1024),
                )?);
            }

            // Durable barrier mark on all 3 dm-log-writes targets.
            lw_d0.mark("committed")?;
            lw_d1.mark("committed")?;
            lw_p0.mark("committed")?;

            // Trailing un-fsynced dirty files (disjoint names, no sync_all) +
            // one trailing fsynced file per fs so all 3 disks have real post-mark
            // writes in their dm-log-writes logs.
            for i in 0u8..8 {
                let name = format!("dirty_{i}.bin");
                let mut fx = File::create(m_xfs.path().join(&name))?;
                fx.write_all(&deterministic_payload(0xE5, i, 128 * 1024))?;
                let mut fe = File::create(m_ext4.path().join(&name))?;
                fe.write_all(&deterministic_payload(0xF6, i, 128 * 1024))?;
            }
            {
                let mut fx = File::create(m_xfs.path().join("late_xfs.bin"))?;
                fx.write_all(&deterministic_payload(0x77, 1, 128 * 1024))?;
                fx.sync_all()?;

                let mut fe = File::create(m_ext4.path().join("late_ext4.bin"))?;
                fe.write_all(&deterministic_payload(0x88, 1, 128 * 1024))?;
                fe.sync_all()?;
            }

            // CoreSnapshot publishes on the coordinator's periodic tick (~1s);
            // wait briefly so a fast record phase observes dirty_regions > 0.
            wait_status(
                &sock,
                "dirty_regions > 0 before crash (intent log must retain dirty regions)",
                Duration::from_secs(3),
                |info| info.status.dirty_regions > 0,
            )?;

            let dev_ids = daemon.dev_ids();
            std::mem::forget(m_xfs);
            std::mem::forget(m_ext4);
            daemon.kill9();
            drop(daemon);
            force_unmount(&rec_mp_xfs);
            force_unmount(&rec_mp_ext4);
            wait_devices_gone(&dev_ids, Duration::from_secs(15));
        }

        copy_dir_recursive(&var_dir, &var_crash_snapshot)?;
        (lw_d0.finish()?, lw_d1.finish()?, lw_p0.finish()?)
    };

    // Backing images are no longer needed once dm-log-writes logs are finalized;
    // unlink them before replay iterations to keep peak scratch usage bounded.
    for img in [&d0_img, &d1_img, &p0_img] {
        std::fs::remove_file(img)
            .with_context(|| format!("remove record backing image {}", img.display()))?;
    }

    // ---- Replay & verify phase ---------------------------------------------
    let log_d0 = ParsedLog::parse(&d0_log_path)?;
    let log_d1 = ParsedLog::parse(&d1_log_path)?;
    let log_p0 = ParsedLog::parse(&p0_log_path)?;

    let mut cut_indices = [0usize; 3];
    for (slot, (name, log)) in [("d0", &log_d0), ("d1", &log_d1), ("p0", &log_p0)]
        .into_iter()
        .enumerate()
    {
        if use_4kn {
            ensure!(
                log.superblock().sectorsize == 4096,
                "{name} 4Kn dm-log-writes log expected sectorsize == 4096, got {}",
                log.superblock().sectorsize
            );
        }
        let cut_idx = log.find_mark("committed").with_context(|| {
            format!(
                "{name} dm-log-writes log missing 'committed' mark (total entries={})",
                log.entries().len()
            )
        })?;
        let post_data_ops = log.entries()[cut_idx..]
            .iter()
            .filter(|e| matches!(e.kind, LogEntryKind::Write { .. } | LogEntryKind::Discard))
            .count();
        ensure!(
            post_data_ops >= 1,
            "{name} log has 0 post-mark write/discard entries (total={}, cut_idx={cut_idx}, post_entries={})",
            log.entries().len(),
            log.entries().len() - cut_idx,
        );
        let post_epochs = count_volatile_epochs(log, cut_idx)?;
        ensure!(
            post_epochs >= 1,
            "{name} log has 0 post-mark volatile epochs (total={}, cut_idx={cut_idx}, post_data_ops={post_data_ops})",
            log.entries().len(),
        );
        log::info!(
            "dm-log-writes (4kn={use_4kn}) {name}: sectorsize={}, total={} entries, cut_idx={cut_idx}, post_data_ops={post_data_ops}, post_epochs={post_epochs}",
            log.superblock().sectorsize,
            log.entries().len()
        );
        cut_indices[slot] = cut_idx;
    }

    for (idx, &mode) in modes.iter().enumerate() {
        // Declared before LoopDevs and DaemonChild so replay_dir drops LAST
        // (after daemon stops and rl_d0/rl_d1/rl_p0 detach), reclaiming each
        // iteration's replay disk images before starting the next mode.
        let replay_dir = tempfile::Builder::new()
            .prefix(&format!("replay_{idx}_"))
            .tempdir_in(scratch.path())
            .context("create per-iteration replay dir")?;
        let replay_var = replay_dir.path().join("var");
        let replay_host_dir = replay_var.join("pools");
        copy_dir_recursive(&var_crash_snapshot, &replay_var)?;
        let run_dir = create_short_run_dir()?;

        let r_d0 = replay_dir.path().join("replay_d0.img");
        let r_d1 = replay_dir.path().join("replay_d1.img");
        let r_p0 = replay_dir.path().join("replay_p0.img");

        let disk_specs = [
            ("d0", &d0_base, &r_d0, &log_d0, cut_indices[0]),
            ("d1", &d1_base, &r_d1, &log_d1, cut_indices[1]),
            ("p0", &p0_base, &r_p0, &log_p0, cut_indices[2]),
        ];
        let mut total_post_dropped = 0usize;
        let mut total_post_torn = 0usize;
        for (d_idx, (disk_name, base, out, log, cut_idx)) in disk_specs.into_iter().enumerate() {
            let seed = 0xCAFE_0000_0000_0000u64
                ^ (u64::from(use_4kn) << 16)
                ^ ((idx as u64) << 8)
                ^ (d_idx as u64);
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let stats = replay_crash_state(base, out, log, cut_idx, mode, &mut rng)?;
            log::info!("replay (4kn={use_4kn}) {mode:?} {disk_name}: {stats:?}");
            match mode {
                CrashMode::ExactBarrier => {
                    ensure!(
                        stats.post_cut_dropped > 0,
                        "replay (4kn={use_4kn}) {mode:?} {disk_name}: expected post_cut_dropped > 0, got {stats:?}"
                    );
                }
                CrashMode::ReorderedSuffix
                | CrashMode::RandomSubsetOutOfOrder
                | CrashMode::RandomSubsetWithTorn512B => {
                    ensure!(
                        stats.post_cut_applied > 0 || stats.post_cut_dropped > 0,
                        "replay (4kn={use_4kn}) {mode:?} {disk_name}: expected post_cut_applied > 0 || post_cut_dropped > 0, got {stats:?}"
                    );
                }
            }
            total_post_dropped += stats.post_cut_dropped;
            total_post_torn += stats.post_cut_torn_writes;
        }
        if matches!(
            mode,
            CrashMode::ReorderedSuffix | CrashMode::RandomSubsetOutOfOrder
        ) {
            ensure!(
                total_post_dropped > 0,
                "{mode:?} replay (4kn={use_4kn}) expected total post_cut_dropped > 0 across the 3 disks"
            );
        }
        if mode == CrashMode::RandomSubsetWithTorn512B {
            ensure!(
                total_post_torn > 0,
                "RandomSubsetWithTorn512B replay (4kn={use_4kn}) expected total post_cut_torn_writes > 0 across the 3 disks"
            );
        }

        // Loop devices drop AFTER daemon inside this iteration.
        let rl_d0 = attach_loop(&r_d0)?;
        let rl_d1 = attach_loop(&r_d1)?;
        let rl_p0 = attach_loop(&r_p0)?;
        let replay_devs = vec![
            rl_d0.path().to_path_buf(),
            rl_d1.path().to_path_buf(),
            rl_p0.path().to_path_buf(),
        ];

        let daemon = DaemonChild::spawn(DaemonOpts {
            var_dir: Some(&replay_var),
            ..DaemonOpts::new(
                &binary,
                pool_name,
                &replay_devs,
                run_dir.path(),
                &replay_host_dir,
                2,
            )
        })?;
        let sock = daemon
            .socket_path
            .clone()
            .context("replay daemon missing control socket")?;
        wait_for_ping(&sock, Duration::from_secs(30))?;

        let info = rpc_status(&sock)?;
        let rec_job = info
            .status
            .last_job(OpKind::Recovery)
            .with_context(|| format!("replay {mode:?}: expected completed Recovery job"))?;
        ensure!(
            rec_job.ok(),
            "replay {mode:?}: Recovery job did not succeed: {rec_job:?}"
        );
        let rec = rec_job.recovery_report().with_context(|| {
            format!("replay {mode:?}: Recovery job missing RecoveryReport: {rec_job:?}")
        })?;
        ensure!(
            !rec.was_clean && rec.progress.total > 0,
            "replay {mode:?}: expected unclean recovery with dirty regions (was_clean={}, progress={:?})",
            rec.was_clean,
            rec.progress
        );

        let v0 = PathBuf::from(&daemon.vdev_paths[0]);
        let v1 = PathBuf::from(&daemon.vdev_paths[1]);
        let mp_xfs = replay_dir.path().join("mp_xfs");
        let mp_ext4 = replay_dir.path().join("mp_ext4");
        std::fs::create_dir_all(&mp_ext4)?;

        // Mount & cleanly unmount once to replay XFS/ext4 journals before fsck.
        {
            let mx = XfsMount::mount_retry(&v0, mp_xfs.clone(), Duration::from_secs(30))?;
            let me = fs::mount(&v1, &mp_ext4)?;
            mx.unmount()?;
            me.unmount()?;
        }

        xfs_repair_check(&v0)
            .with_context(|| format!("replay (4kn={use_4kn}) {mode:?}: xfs_repair -n"))?;
        e2fsck_check(&v1)
            .with_context(|| format!("replay (4kn={use_4kn}) {mode:?}: e2fsck -fn"))?;

        // Mount RO and assert every committed base_* + tx_00..tx_03 file matches SHA-256.
        {
            let mx = mount_ro_norecovery(&v0, &mp_xfs)?;
            let me = mount_ro(&v1, &mp_ext4)?;

            for (name, expected_sha) in &xfs_expected {
                let p = mx.path().join(name);
                ensure!(
                    p.exists(),
                    "replay (4kn={use_4kn}) {mode:?}: committed XFS file {name} missing"
                );
                let actual = file_sha256_hex(&p)?;
                ensure!(
                    actual == *expected_sha,
                    "replay (4kn={use_4kn}) {mode:?}: XFS file {name} SHA-256 mismatch (got {actual}, expected {expected_sha})"
                );
            }
            for (name, expected_sha) in &ext4_expected {
                let p = me.path().join(name);
                ensure!(
                    p.exists(),
                    "replay (4kn={use_4kn}) {mode:?}: committed ext4 file {name} missing"
                );
                let actual = file_sha256_hex(&p)?;
                ensure!(
                    actual == *expected_sha,
                    "replay (4kn={use_4kn}) {mode:?}: ext4 file {name} SHA-256 mismatch (got {actual}, expected {expected_sha})"
                );
            }

            me.unmount()?;
            mx.unmount()?;
        }

        verify_assert_zero(
            &sock,
            &format!("log-writes (4kn={use_4kn}) replay {mode:?}"),
        )?;

        let replay_dev_ids = daemon.dev_ids();
        daemon.stop()?;
        wait_devices_gone(&replay_dev_ids, Duration::from_secs(15));
    }

    Ok(())
}

#[test]
#[ignore]
fn dm_log_writes_reordered_and_torn_xfs_ext4_crash_consistency() -> Result<()> {
    run_log_writes_crash_suite(
        false,
        &[
            CrashMode::ExactBarrier,
            CrashMode::ReorderedSuffix,
            CrashMode::RandomSubsetOutOfOrder,
            CrashMode::RandomSubsetWithTorn512B,
        ],
    )
}

#[test]
#[ignore]
fn dm_log_writes_4kn_crash_consistency() -> Result<()> {
    run_log_writes_crash_suite(
        true,
        &[CrashMode::ExactBarrier, CrashMode::RandomSubsetWithTorn512B],
    )
}

// ---------------------------------------------------------------------------
// Test 3: GPT --keep-existing-data strict zero-touch verification via dm-log-writes
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn dm_gpt_adopt_crash_consistency_via_log_writes() -> Result<()> {
    env_logger::try_init().ok();
    ensure!(
        dm_target_available("log-writes"),
        "dm-log-writes target unavailable in this kernel"
    );

    let scratch = tempfile::Builder::new()
        .prefix("ferraid-gpt-adopt-lw-")
        .tempdir_in(ferraid_test::scratch_base())
        .context("create scratch dir under scratch_base")?;
    let binary = ferraid_binary()?;

    let var_dir = scratch.path().join("var");
    let host_dir = var_dir.join("pools");
    std::fs::create_dir_all(&host_dir)?;

    let disk_bytes: u64 = 330 << 20;
    let lbs: u64 = 512;
    let d0_img = scratch.path().join("d0.img");
    let p0_img = scratch.path().join("p0.img");
    create_sized_file(&d0_img, disk_bytes)?;
    create_sized_file(&p0_img, disk_bytes)?;

    // Single GPT Partition 1 leaving >= 4 MiB trailing free space so we also
    // prove Option 3B strictly never appends Partition 2 even when space exists.
    let p1_start: u64 = 1 << 20;
    let backup_end = (disk_bytes / lbs - 34) * lbs;
    let p1_end = ((backup_end - (4 << 20)) / (1 << 20)) * (1 << 20);
    ensure!(p1_end > p1_start, "disk too small for single partition");
    let p1_spec = GptPartition {
        part_num: 1,
        type_guid: LINUX_FILESYSTEM_TYPE_GUID_BYTES,
        part_uuid: generate_gpt_uuid()?,
        first_lba: p1_start / lbs,
        last_lba: p1_end / lbs - 1,
        attributes: 0,
        name: "existing-xfs".to_string(),
    };
    {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&d0_img)
            .with_context(|| format!("open {} for initial GPT write", d0_img.display()))?;
        write_gpt_layout(&f, disk_bytes, lbs, generate_gpt_uuid()?, &[p1_spec])?;
    }

    // Format Partition 1 as XFS, populate committed `adopted.bin`, unmount & detach.
    let expected_sha = {
        let loop_d0 = LoopDev::attach_partscan(&d0_img)?;
        let p1_dev = loop_d0.wait_part(1)?;
        mkfs(&p1_dev, FsType::Xfs)?;

        let mp = scratch.path().join("adopt_init_mp");
        let mnt = XfsMount::mount_retry(&p1_dev, mp, Duration::from_secs(30))?;
        let (_, sha) = write_committed_file(
            mnt.path(),
            "adopted.bin",
            &deterministic_payload(0x9A, 1, 256 * 1024),
        )?;
        mnt.unmount()?;
        sha
    };

    let d0_base = scratch.path().join("d0.base");
    copy_sparse(&d0_img, &d0_base).context("snapshot d0.base before adoption")?;
    let d0_base_sha = file_sha256_hex(&d0_base)?;

    let (orig_disk_guid, orig_p1_lbas, orig_p1_uuid) = {
        let f = File::open(&d0_base)
            .with_context(|| format!("open {} for read_gpt", d0_base.display()))?;
        let table = read_gpt(&f, disk_bytes, lbs)?
            .context("expected valid GPT on d0.base before adoption")?;
        let p1 = table
            .partitions
            .iter()
            .find(|p| p.part_num == 1)
            .context("d0.base GPT missing Partition 1")?;
        (table.disk_guid, (p1.first_lba, p1.last_lba), p1.part_uuid)
    };

    // Record `ferraid pool create --keep-existing-data` (default on-disk placement) on d0.
    let d0_log = scratch.path().join("d0_adopt.log");
    create_sized_file(&d0_log, 64 << 20)?;

    let d0_log_path = {
        let run_dir = create_short_run_dir()?;
        let lw_d0 = DmLogWrites::create(&unique_name("lw_adopt_d0"), &d0_img, &d0_log)?;
        let l_p0 = LoopDev::attach_raw(&p0_img)?;

        cli_with_var_dir(
            &binary,
            &var_dir,
            &[
                os("pool"),
                os("create"),
                os("adoptpool"),
                os("--yes"),
                os("--keep-existing-data"),
                os("--data"),
                lw_d0.path().as_os_str(),
                os("--parity"),
                l_p0.path().as_os_str(),
                os("--run-dir"),
                run_dir.path().as_os_str(),
            ],
        )?;

        drop(l_p0);
        lw_d0.finish()?
    };

    let log = ParsedLog::parse(&d0_log_path)?;
    let mutating_entries: Vec<_> = log
        .entries()
        .iter()
        .filter(|e| matches!(e.kind, LogEntryKind::Write { .. } | LogEntryKind::Discard))
        .collect();
    log::info!(
        "dm-log-writes GPT adopt (zero-touch): total={} entries, mutating={}",
        log.entries().len(),
        mutating_entries.len()
    );
    ensure!(
        mutating_entries.is_empty(),
        "zero-touch --keep-existing-data must issue ZERO writes/discards to adopted data disk d0, observed {} mutating log entries (total entries={})",
        mutating_entries.len(),
        log.entries().len()
    );

    // Adopted disk image must be byte-for-byte identical to pre-adoption snapshot.
    let d0_after_sha = file_sha256_hex(&d0_img)?;
    ensure!(
        d0_after_sha == d0_base_sha,
        "adopted data disk d0 bytes changed (after={d0_after_sha}, before={d0_base_sha})"
    );

    // GPT on d0 must still have ONLY Partition 1 (no Partition 2 appended).
    {
        let f = File::open(&d0_img)
            .with_context(|| format!("open {} for post-adopt read_gpt", d0_img.display()))?;
        let table = read_gpt(&f, disk_bytes, lbs)?
            .context("expected valid GPT on d0 after zero-touch adoption")?;
        ensure!(
            table.disk_guid == orig_disk_guid,
            "adopted data disk DiskGUID changed"
        );
        ensure!(
            table.partitions.len() == 1,
            "zero-touch adopted disk must still have exactly 1 partition, got {}",
            table.partitions.len()
        );
        ensure!(
            table.find_by_type(&FERRAID_META_TYPE_GUID_BYTES).is_empty(),
            "zero-touch adopted disk must NOT have Partition 2 appended"
        );
        let p1 = &table.partitions[0];
        ensure!(
            p1.part_num == 1 && (p1.first_lba, p1.last_lba) == orig_p1_lbas,
            "Partition 1 LBA range changed"
        );
        ensure!(p1.part_uuid == orig_p1_uuid, "Partition 1 PARTUUID changed");
    }

    // Host config.img must record OnDisk placement with data-0 meta_part_uuid=None
    // and parity-0 meta_part_uuid=Some(_).
    let pool_dir = std::fs::read_dir(&host_dir)?
        .filter_map(|e| e.ok())
        .find(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .context("missing pool subdir under host_dir")?
        .path();
    let cfg = read_verified_config_img(&pool_dir.join(CONFIG_IMG_FILENAME))
        .context("verified host config.img missing after adoption")?;
    ensure!(
        cfg.meta.config_placement == ConfigPlacement::OnDisk,
        "expected ConfigPlacement::OnDisk, got {:?}",
        cfg.meta.config_placement
    );
    let data0 = cfg
        .meta
        .members
        .iter()
        .find(|m| m.role() == MemberRole::Data)
        .context("missing data member in host config")?;
    let parity0 = cfg
        .meta
        .members
        .iter()
        .find(|m| m.role() == MemberRole::Parity)
        .context("missing parity member in host config")?;
    ensure!(
        data0.meta_part_uuid.is_none(),
        "zero-touch adopted data-0 must have meta_part_uuid == None, got {:?}",
        data0.meta_part_uuid
    );
    ensure!(
        parity0.meta_part_uuid.is_some(),
        "parity-0 must carry Partition 2 ConfigPage under ConfigPlacement::OnDisk"
    );

    // Exercise the real Linux kernel EFI partition parser and RO XFS mount on d0.
    let rl = LoopDev::attach_partscan(&d0_img).context("attach_partscan post-adopt d0")?;
    let p1_dev = rl
        .wait_part(1)
        .context("kernel EFI parser did not expose Partition 1")?;
    let mp = scratch.path().join("adopt_verify_mp");
    std::fs::create_dir_all(&mp)?;
    {
        let mnt = mount_ro_norecovery(&p1_dev, &mp).context("mount_ro_norecovery p1")?;
        let adopted = mnt.path().join("adopted.bin");
        ensure!(adopted.exists(), "adopted.bin missing on Partition 1");
        let actual_sha = file_sha256_hex(&adopted)?;
        ensure!(
            actual_sha == expected_sha,
            "adopted.bin SHA-256 mismatch (got {actual_sha}, expected {expected_sha})"
        );
        mnt.unmount()?;
    }
    drop(rl);

    Ok(())
}

// ---------------------------------------------------------------------------
// Test 4: Hung drive liveness & SCSI-timeout-to-EIO degrade
// ---------------------------------------------------------------------------

/// 3-disk (2 data + 1 parity) 64 MiB usable array fronted by `DmDevice::linear`
/// over raw loop devices under `scratch_base()`.
///
/// Rust drops struct fields in declaration order (top -> bottom), guaranteeing
/// `DmDevice`s are removed before underlying `LoopDev`s detach and before the
/// scratch directory is deleted.
struct DmLinearArray {
    dm_d0: DmDevice,
    dm_d1: DmDevice,
    dm_p0: DmDevice,
    s_d1: u64,
    s_p0: u64,
    _l_d0: LoopDev,
    _l_d1: LoopDev,
    _l_p0: LoopDev,
    run_dir: tempfile::TempDir,
    _scratch: tempfile::TempDir,
    var_dir: PathBuf,
    host_dir: PathBuf,
    pool_name: String,
    binary: PathBuf,
}

impl DmLinearArray {
    fn create(pool_name: &str) -> Result<Self> {
        let scratch = tempfile::Builder::new()
            .prefix(&format!("ferraid-{pool_name}-"))
            .tempdir_in(ferraid_test::scratch_base())
            .context("create scratch dir under scratch_base")?;
        let run_dir = create_short_run_dir()?;
        let var_dir = scratch.path().join("var");
        let host_dir = var_dir.join("pools");
        std::fs::create_dir_all(&host_dir)?;
        let binary = ferraid_binary()?;

        let backing_bytes = data_backing_len(64 << 20);
        let d0_img = scratch.path().join("d0.img");
        let d1_img = scratch.path().join("d1.img");
        let p0_img = scratch.path().join("p0.img");
        create_sized_file(&d0_img, backing_bytes)?;
        create_sized_file(&d1_img, backing_bytes)?;
        create_sized_file(&p0_img, backing_bytes)?;

        let l_d0 = LoopDev::attach_raw(&d0_img)?;
        let l_d1 = LoopDev::attach_raw(&d1_img)?;
        let l_p0 = LoopDev::attach_raw(&p0_img)?;
        let s_d0 = blockdev_getsz(l_d0.path())?;
        let s_d1 = blockdev_getsz(l_d1.path())?;
        let s_p0 = blockdev_getsz(l_p0.path())?;

        let dm_d0 = DmDevice::linear(&unique_name(&format!("{pool_name}_d0")), l_d0.path(), s_d0)?;
        let dm_d1 = DmDevice::linear(&unique_name(&format!("{pool_name}_d1")), l_d1.path(), s_d1)?;
        let dm_p0 = DmDevice::linear(&unique_name(&format!("{pool_name}_p0")), l_p0.path(), s_p0)?;

        let d0_path = dm_d0.path();
        let d1_path = dm_d1.path();
        let p0_path = dm_p0.path();
        cli_with_var_dir(
            &binary,
            &var_dir,
            &[
                os("pool"),
                os("create"),
                os(pool_name),
                os("--yes"),
                os("--data"),
                d0_path.as_os_str(),
                os("--data"),
                d1_path.as_os_str(),
                os("--parity"),
                p0_path.as_os_str(),
                os("--run-dir"),
                run_dir.path().as_os_str(),
            ],
        )?;

        Ok(Self {
            dm_d0,
            dm_d1,
            dm_p0,
            s_d1,
            s_p0,
            _l_d0: l_d0,
            _l_d1: l_d1,
            _l_p0: l_p0,
            run_dir,
            _scratch: scratch,
            var_dir,
            host_dir,
            pool_name: pool_name.to_string(),
            binary,
        })
    }

    fn spawn_daemon(&self) -> Result<DaemonChild> {
        let devices = vec![self.dm_d0.path(), self.dm_d1.path(), self.dm_p0.path()];
        DaemonChild::spawn(DaemonOpts {
            var_dir: Some(&self.var_dir),
            ..DaemonOpts::new(
                &self.binary,
                &self.pool_name,
                &devices,
                self.run_dir.path(),
                &self.host_dir,
                2,
            )
        })
    }
}

#[test]
#[ignore]
fn dm_hung_drive_liveness_and_timeout_degrade() -> Result<()> {
    env_logger::try_init().ok();
    ensure!(
        dm_target_available("linear") && dm_target_available("error"),
        "dm-linear or dm-error target unavailable in this kernel"
    );

    // =======================================================================
    // Part 1: Hung Data Disk (d1) — transient stall recovery + EIO degrade
    // =======================================================================
    {
        let arr = DmLinearArray::create("hung1")?;
        let daemon = arr.spawn_daemon()?;
        let sock = daemon
            .socket_path
            .clone()
            .context("hung1 daemon missing control socket")?;
        wait_for_ping(&sock, Duration::from_secs(30))?;

        let vdev0 = PathBuf::from(&daemon.vdev_paths[0]);
        let vdev1 = PathBuf::from(&daemon.vdev_paths[1]);

        // Pre-open O_DIRECT fds before any writes or dm-suspend windows, and
        // write suspended markers at OFF_4M (never LBA 0): closing an O_RDWR fd
        // triggers udev's `OPTIONS+="watch"` (`IN_CLOSE_WRITE`), spawning
        // `(udev-synth)` which holds `disk->open_mutex` while probing sector 0.
        // If a suspended write held `RangeLock[0..64 KiB)`, `(udev-synth)` would
        // deadlock against any subsequent `open("/dev/ublkb*")` from the test.
        let f_v0 = open_odirect_rw(&vdev0)?;
        let f_v1 = open_odirect_rw(&vdev1)?;

        let orig_d0_4 = deterministic_payload(0x10, 0, MARKER_LEN);
        let orig_d1_4 = deterministic_payload(0x11, 0, MARKER_LEN);
        let orig_d0_16 = deterministic_payload(0x12, 16, MARKER_LEN);
        let orig_d1_16 = deterministic_payload(0x13, 16, MARKER_LEN);
        write_odirect_marker(&f_v0, OFF_4M, &orig_d0_4)?;
        write_odirect_marker(&f_v1, OFF_4M, &orig_d1_4)?;
        write_odirect_marker(&f_v0, OFF_16M, &orig_d0_16)?;
        write_odirect_marker(&f_v1, OFF_16M, &orig_d1_16)?;

        let stall_rec_d1_4 = deterministic_payload(0x21, 1, MARKER_LEN);

        // ---- Subcase 1a: transient stall recovery --------------------------
        {
            // CRITICAL: DmSuspendGuard declared innermost (strictly after
            // DaemonChild), and thread launched with std::thread::spawn (never
            // thread::scope around DmSuspendGuard) so unwind resumes dm_d1 first.
            let guard = arr.dm_d1.suspend_noflush_nolockfs(arr.s_d1)?;

            let (tx, rx) = mpsc::channel::<Result<()>>();
            let f_v1_clone = f_v1.try_clone()?;
            let payload = stall_rec_d1_4.clone();
            let writer = std::thread::spawn(move || {
                let _ = tx.send(write_odirect_marker(&f_v1_clone, OFF_4M, &payload));
            });

            wait_member_inflight(&sock, "data-1", Duration::from_secs(10))?;

            ensure!(
                rx.try_recv().is_err(),
                "Subcase 1a: vdev1 write unexpectedly completed before sibling check while dm_d1 suspended"
            );
            let t0 = Instant::now();
            for i in 0u64..5 {
                let off = OFF_16M + i * (MARKER_LEN as u64);
                let pat = deterministic_payload(0x30, i as u8, MARKER_LEN);
                write_odirect_marker(&f_v0, off, &pat)?;
                let got = read_odirect_marker(&f_v0, off, MARKER_LEN)?;
                ensure!(
                    got == pat,
                    "Subcase 1a: sibling vdev0 mismatch at offset {off:#x}"
                );
            }
            let elapsed = t0.elapsed();
            ensure!(
                elapsed < Duration::from_secs(5),
                "Subcase 1a: sibling vdev0 5x write+read took {elapsed:?} (>= 5s) while dm_d1 hung"
            );
            ensure!(
                rx.try_recv().is_err(),
                "Subcase 1a: vdev1 write unexpectedly completed after sibling check while dm_d1 suspended"
            );

            guard.resume()?;
            rx.recv_timeout(Duration::from_secs(15))
                .context("Subcase 1a: vdev1 write did not finish after dm_d1 resume")??;
            let _ = writer.join();

            let got = read_odirect_marker(&f_v1, OFF_4M, MARKER_LEN)?;
            ensure!(
                got == stall_rec_d1_4,
                "Subcase 1a: vdev1 at 4 MiB did not match stall_rec_d1_4 after transient stall recovery"
            );
            verify_assert_zero(&sock, "post-transient-stall")?;
        }

        // ---- Subcase 1b: SCSI-timeout-to-EIO degrade + degraded R/W failover --
        {
            let failover_d1_4 = deterministic_payload(0x41, 2, MARKER_LEN);
            let sib_v0_20 = deterministic_payload(0x42, 20, MARKER_LEN);
            let followup_d1_20 = deterministic_payload(0x43, 21, MARKER_LEN);

            let guard = arr.dm_d1.suspend_noflush_nolockfs(arr.s_d1)?;

            let (tx, rx) = mpsc::channel::<Result<()>>();
            let f_v1_clone = f_v1.try_clone()?;
            let payload = failover_d1_4.clone();
            let writer = std::thread::spawn(move || {
                let _ = tx.send(write_odirect_marker(&f_v1_clone, OFF_4M, &payload));
            });

            wait_member_inflight(&sock, "data-1", Duration::from_secs(10))?;

            ensure!(
                rx.try_recv().is_err(),
                "Subcase 1b: in-flight vdev1 write finished before vdev0 liveness check"
            );
            let t0 = Instant::now();
            write_odirect_marker(&f_v0, OFF_20M, &sib_v0_20)?;
            let got_v0 = read_odirect_marker(&f_v0, OFF_20M, MARKER_LEN)?;
            ensure!(
                got_v0 == sib_v0_20,
                "Subcase 1b: sibling vdev0 mismatch at 20 MiB"
            );
            ensure!(
                t0.elapsed() < Duration::from_secs(5),
                "Subcase 1b: sibling vdev0 at 20 MiB took {:?} (>= 5s)",
                t0.elapsed()
            );
            ensure!(
                rx.try_recv().is_err(),
                "Subcase 1b: in-flight vdev1 write finished before dm-error reload"
            );

            guard.reload_error_and_resume()?;

            // Under degraded R/W, a fatal EIO on hung data-1 fails data-1 and
            // seamlessly fails over the in-flight write to degraded
            // reconstruct-write into healthy parity-0 (zero guest EIO).
            rx.recv_timeout(Duration::from_secs(15))
                .context("Subcase 1b: vdev1 write did not finish after dm-error")??;
            let _ = writer.join();

            wait_member_health(&sock, "data-1", DiskHealth::Failed, Duration::from_secs(15))?;

            let got_v1 = read_odirect_marker(&f_v1, OFF_4M, MARKER_LEN)?;
            ensure!(
                got_v1 == failover_d1_4,
                "Subcase 1b: reconstructed vdev1 at 4 MiB must equal seamlessly failed-over failover_d1_4"
            );

            // Follow-up degraded write + read on failed vdev1 must also succeed.
            write_odirect_marker(&f_v1, OFF_20M, &followup_d1_20)?;
            ensure!(
                read_odirect_marker(&f_v1, OFF_20M, MARKER_LEN)? == followup_d1_20,
                "Subcase 1b: degraded follow-up write/read on vdev1 at 20 MiB mismatch"
            );

            let st = rpc_status(&sock)?;
            ensure!(
                status_member_health(&st, "data-0") == Some(DiskHealth::Healthy),
                "Subcase 1b: data-0 must remain Healthy, got {:?}",
                status_member_health(&st, "data-0")
            );
            let got_v0_after = read_odirect_marker(&f_v0, OFF_20M, MARKER_LEN)?;
            ensure!(
                got_v0_after == sib_v0_20,
                "Subcase 1b: vdev0 at 20 MiB must remain readable after data-1 degrade"
            );
        }

        drop(f_v0);
        drop(f_v1);
        let dev_ids = daemon.dev_ids();
        daemon.stop()?;
        wait_devices_gone(&dev_ids, Duration::from_secs(15));
    }

    // =======================================================================
    // Part 2: Hung Parity Disk (p0) on a fresh 64 MiB 3-disk array
    // =======================================================================
    {
        let arr = DmLinearArray::create("hung2")?;
        let daemon = arr.spawn_daemon()?;
        let sock = daemon
            .socket_path
            .clone()
            .context("hung2 daemon missing control socket")?;
        wait_for_ping(&sock, Duration::from_secs(30))?;

        let vdev0 = PathBuf::from(&daemon.vdev_paths[0]);
        let vdev1 = PathBuf::from(&daemon.vdev_paths[1]);
        let f_v0 = open_odirect_rw(&vdev0)?;
        let f_v1 = open_odirect_rw(&vdev1)?;

        let orig_v0_4 = deterministic_payload(0x50, 0, MARKER_LEN);
        let orig_v0_16 = deterministic_payload(0x51, 16, MARKER_LEN);
        let orig_v1_4 = deterministic_payload(0x52, 0, MARKER_LEN);
        let orig_v1_16 = deterministic_payload(0x53, 16, MARKER_LEN);
        write_odirect_marker(&f_v0, OFF_4M, &orig_v0_4)?;
        write_odirect_marker(&f_v0, OFF_16M, &orig_v0_16)?;
        write_odirect_marker(&f_v1, OFF_4M, &orig_v1_4)?;
        write_odirect_marker(&f_v1, OFF_16M, &orig_v1_16)?;

        let degraded_v0_4 = deterministic_payload(0x61, 1, MARKER_LEN);
        let followup_v0_20 = deterministic_payload(0x62, 20, MARKER_LEN);
        let followup_v1_20 = deterministic_payload(0x63, 20, MARKER_LEN);

        {
            // CRITICAL: DmSuspendGuard innermost (after DaemonChild).
            let guard = arr.dm_p0.suspend_noflush_nolockfs(arr.s_p0)?;

            let (tx, rx) = mpsc::channel::<Result<()>>();
            let f_v0_clone = f_v0.try_clone()?;
            let payload = degraded_v0_4.clone();
            let writer = std::thread::spawn(move || {
                let _ = tx.send(write_odirect_marker(&f_v0_clone, OFF_4M, &payload));
            });

            wait_member_inflight(&sock, "parity-0", Duration::from_secs(10))?;

            ensure!(
                rx.try_recv().is_err(),
                "Part 2: vdev0 write unexpectedly completed before read liveness check while dm_p0 suspended"
            );
            let d0_reads_before = member_dev_reads(&sock, "data-0")?;
            let t0 = Instant::now();

            // Read both vdevs over the pre-opened O_DIRECT fds (no open/close
            // during dm-suspend, no BLKFLSBUF contention with active write).
            let got_v0_16 = read_odirect_marker(&f_v0, OFF_16M, MARKER_LEN)?;
            ensure!(
                got_v0_16 == orig_v0_16,
                "Part 2: vdev0 read at 16 MiB mismatch while dm_p0 suspended"
            );
            ensure!(
                read_odirect_marker(&f_v1, OFF_4M, MARKER_LEN)? == orig_v1_4,
                "Part 2: vdev1 read at 4 MiB mismatch while dm_p0 suspended"
            );
            ensure!(
                read_odirect_marker(&f_v1, OFF_16M, MARKER_LEN)? == orig_v1_16,
                "Part 2: vdev1 read at 16 MiB mismatch while dm_p0 suspended"
            );

            let elapsed = t0.elapsed();
            ensure!(
                elapsed < Duration::from_secs(5),
                "Part 2: read liveness while dm_p0 suspended took {elapsed:?} (>= 5s)"
            );
            // CoreSnapshot publishes on the coordinator's periodic tick (~1s),
            // so poll briefly for the updated dev_reads counter.
            let reads_deadline = Instant::now() + Duration::from_secs(3);
            let mut d0_reads_after = member_dev_reads(&sock, "data-0")?;
            while d0_reads_after <= d0_reads_before && Instant::now() < reads_deadline {
                std::thread::sleep(Duration::from_millis(50));
                d0_reads_after = member_dev_reads(&sock, "data-0")?;
            }
            ensure!(
                d0_reads_after > d0_reads_before,
                "Part 2: vdev0 read at 16 MiB did not hit backing data-0 ({d0_reads_before} -> {d0_reads_after})"
            );
            ensure!(
                rx.try_recv().is_err(),
                "Part 2: vdev0 write unexpectedly completed after read liveness check while dm_p0 suspended"
            );

            guard.reload_error_and_resume()?;

            rx.recv_timeout(Duration::from_secs(15))
                .context("Part 2: vdev0 write did not finish after dm_p0 dm-error")??;
            let _ = writer.join();

            wait_member_health(
                &sock,
                "parity-0",
                DiskHealth::Failed,
                Duration::from_secs(15),
            )?;

            let got_v0_4 = read_odirect_marker(&f_v0, OFF_4M, MARKER_LEN)?;
            ensure!(
                got_v0_4 == degraded_v0_4,
                "Part 2: vdev0 at 4 MiB must equal degraded_v0_4 after parity-0 degrade"
            );

            // Follow-up degraded writes + reads on both vdev0 and vdev1.
            write_odirect_marker(&f_v0, OFF_20M, &followup_v0_20)?;
            ensure!(
                read_odirect_marker(&f_v0, OFF_20M, MARKER_LEN)? == followup_v0_20,
                "Part 2: degraded follow-up write/read on vdev0 at 20 MiB mismatch"
            );
            write_odirect_marker(&f_v1, OFF_20M, &followup_v1_20)?;
            ensure!(
                read_odirect_marker(&f_v1, OFF_20M, MARKER_LEN)? == followup_v1_20,
                "Part 2: degraded follow-up write/read on vdev1 at 20 MiB mismatch"
            );
        }

        drop(f_v0);
        drop(f_v1);
        let dev_ids = daemon.dev_ids();
        daemon.stop()?;
        wait_devices_gone(&dev_ids, Duration::from_secs(15));
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Test 5: 6 data + 2 parity high-QD io_uring backpressure & concurrent verify
// ---------------------------------------------------------------------------

struct StopWorkersOnDrop(Arc<AtomicBool>);

impl Drop for StopWorkersOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct LaneOutcome {
    vdev_idx: usize,
    lane_idx: usize,
    ops: usize,
    shadow: Vec<u8>,
}

/// Stress a 6-data + 2-parity (`P = 2`) pool with 48 concurrent synchronous
/// `O_DIRECT` workers alongside repeated read-only `Verify` sweeps.
///
/// Note: with `COORDINATOR_RING_DEPTH = 512`, 48 QD=1 threads stay below SQ
/// saturation; SQ/CQ overflow draining is tested deterministically by the
/// `io::uring_dev` unit tests.
#[test]
#[ignore]
fn dm_multidisk_high_qd_uring_backpressure() -> Result<()> {
    env_logger::try_init().ok();

    const NUM_DATA: usize = 6;
    const NUM_PARITY: usize = 2;
    const TOTAL_DISKS: usize = NUM_DATA + NUM_PARITY;
    const LANES_PER_VDEV: usize = 8;
    const TOTAL_THREADS: usize = NUM_DATA * LANES_PER_VDEV;
    const LANE_BYTES: usize = 1 << 20;
    const BLOCK_BYTES: usize = 4096;
    const LANE_BLOCKS: usize = LANE_BYTES / BLOCK_BYTES;
    const MAX_IO_BLOCKS: usize = 16; // 64 KiB max aligned O_DIRECT I/O
    const MIN_OPS_TARGET: usize = 25;

    let scratch = tempfile::Builder::new()
        .prefix("ferraid-high-qd-")
        .tempdir_in(ferraid_test::scratch_base())
        .context("create scratch dir under scratch_base")?;
    let run_dir = create_short_run_dir()?;
    let var_dir = scratch.path().join("var");
    let host_dir = var_dir.join("pools");
    std::fs::create_dir_all(&host_dir)?;
    let binary = ferraid_binary()?;

    let mut loops = Vec::with_capacity(TOTAL_DISKS);
    for i in 0..NUM_DATA {
        let img = scratch.path().join(format!("d{i}.img"));
        create_sized_file(&img, 64 << 20)?;
        loops.push(LoopDev::attach_raw(&img)?);
    }
    for i in 0..NUM_PARITY {
        let img = scratch.path().join(format!("p{i}.img"));
        create_sized_file(&img, 64 << 20)?;
        loops.push(LoopDev::attach_raw(&img)?);
    }

    let devices: Vec<PathBuf> = loops.iter().map(|l| l.path().to_path_buf()).collect();
    let mut create_args: Vec<&std::ffi::OsStr> =
        vec![os("pool"), os("create"), os("hqdpool"), os("--yes")];
    for d in &devices[..NUM_DATA] {
        create_args.push(os("--data"));
        create_args.push(d.as_os_str());
    }
    for p in &devices[NUM_DATA..] {
        create_args.push(os("--parity"));
        create_args.push(p.as_os_str());
    }
    create_args.push(os("--run-dir"));
    create_args.push(run_dir.path().as_os_str());
    cli_with_var_dir(&binary, &var_dir, &create_args)?;

    let daemon = DaemonChild::spawn(DaemonOpts {
        var_dir: Some(&var_dir),
        ..DaemonOpts::new(
            &binary,
            "hqdpool",
            &devices,
            run_dir.path(),
            &host_dir,
            NUM_DATA,
        )
    })?;
    let sock = daemon
        .socket_path
        .clone()
        .context("hqdpool daemon missing control socket")?;
    wait_for_ping(&sock, Duration::from_secs(30))?;
    ensure!(
        daemon.vdev_paths.len() == NUM_DATA,
        "expected {NUM_DATA} vdevs, got {:?}",
        daemon.vdev_paths
    );

    let go = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let worker_failed = Arc::new(AtomicBool::new(false));
    let reached_min = Arc::new(AtomicUsize::new(0));
    let _stop_guard = StopWorkersOnDrop(Arc::clone(&stop));

    let mut handles = Vec::with_capacity(TOTAL_THREADS);
    for (vdev_idx, vdev_path_str) in daemon.vdev_paths.iter().enumerate() {
        let vdev_path = PathBuf::from(vdev_path_str);
        for lane_idx in 0..LANES_PER_VDEV {
            let vdev_path = vdev_path.clone();
            let go = Arc::clone(&go);
            let stop = Arc::clone(&stop);
            let worker_failed = Arc::clone(&worker_failed);
            let reached_min = Arc::clone(&reached_min);
            let handle = std::thread::spawn(move || -> Result<LaneOutcome> {
                let res = (|| -> Result<LaneOutcome> {
                    let f = OpenOptions::new()
                        .read(true)
                        .write(true)
                        .custom_flags(libc::O_DIRECT)
                        .open(&vdev_path)
                        .with_context(|| {
                            format!(
                                "vdev{vdev_idx}/lane{lane_idx}: open {} O_DIRECT",
                                vdev_path.display()
                            )
                        })?;

                    let lane_base = (lane_idx as u64) * (LANE_BYTES as u64);
                    let mut shadow = vec![0u8; LANE_BYTES];
                    let mut io_buf = AlignedBuf::new(MAX_IO_BLOCKS * BLOCK_BYTES);
                    let seed =
                        0x4851_4400_0000_0000u64 ^ ((vdev_idx as u64) << 16) ^ (lane_idx as u64);
                    let mut rng = ChaCha8Rng::seed_from_u64(seed);

                    while !go.load(Ordering::Acquire) && !stop.load(Ordering::Acquire) {
                        std::thread::yield_now();
                    }

                    let mut ops = 0usize;
                    let mut writes_since_flush = 0usize;
                    let mut notified_min = false;

                    while !stop.load(Ordering::Acquire) {
                        let len_blocks = rng.random_range(1..=MAX_IO_BLOCKS);
                        let off_blocks = rng.random_range(0..=(LANE_BLOCKS - len_blocks));
                        let rel_off = off_blocks * BLOCK_BYTES;
                        let len = len_blocks * BLOCK_BYTES;
                        let dev_off = lane_base + rel_off as u64;
                        let action = rng.random_range(0u32..100);

                        if action < 60 {
                            let slice = &mut io_buf.as_mut_slice()[..len];
                            rng.fill_bytes(slice);
                            odirect_write_all(&f, slice, dev_off).with_context(|| {
                                format!(
                                    "vdev{vdev_idx}/lane{lane_idx}: write op={ops} off={dev_off:#x} len={len}"
                                )
                            })?;
                            shadow[rel_off..rel_off + len].copy_from_slice(slice);
                            writes_since_flush += 1;
                            if writes_since_flush >= 8 {
                                f.sync_data().with_context(|| {
                                    format!(
                                        "vdev{vdev_idx}/lane{lane_idx}: periodic sync_data op={ops}"
                                    )
                                })?;
                                writes_since_flush = 0;
                            }
                        } else if action < 90 {
                            let slice = &mut io_buf.as_mut_slice()[..len];
                            odirect_read_exact(&f, slice, dev_off).with_context(|| {
                                format!(
                                    "vdev{vdev_idx}/lane{lane_idx}: read op={ops} off={dev_off:#x} len={len}"
                                )
                            })?;
                            ensure!(
                                slice == &shadow[rel_off..rel_off + len],
                                "vdev{vdev_idx}/lane{lane_idx}: live read mismatch at op={ops} off={dev_off:#x} len={len}"
                            );
                        } else {
                            f.sync_data().with_context(|| {
                                format!("vdev{vdev_idx}/lane{lane_idx}: sync_data op={ops}")
                            })?;
                            writes_since_flush = 0;
                        }

                        ops += 1;
                        if !notified_min && ops >= MIN_OPS_TARGET {
                            notified_min = true;
                            reached_min.fetch_add(1, Ordering::AcqRel);
                        }
                    }

                    f.sync_data().with_context(|| {
                        format!("vdev{vdev_idx}/lane{lane_idx}: final sync_data")
                    })?;

                    Ok(LaneOutcome {
                        vdev_idx,
                        lane_idx,
                        ops,
                        shadow,
                    })
                })();
                if res.is_err() {
                    worker_failed.store(true, Ordering::Release);
                }
                res
            });
            handles.push((vdev_idx, lane_idx, handle));
        }
    }

    // Release all 48 O_DIRECT workers simultaneously and run concurrent read-only
    // verify sweeps against live traffic.
    go.store(true, Ordering::Release);

    let storm_start = Instant::now();
    let min_storm = Duration::from_secs(4);
    let hard_deadline = Instant::now() + Duration::from_secs(120);
    let mut concurrent_verifies = 0usize;

    let storm_rpc_res: Result<()> = (|| {
        while (concurrent_verifies == 0
            || storm_start.elapsed() < min_storm
            || reached_min.load(Ordering::Acquire) < TOTAL_THREADS)
            && !worker_failed.load(Ordering::Acquire)
        {
            ensure!(
                Instant::now() < hard_deadline,
                "high-QD storm timed out (concurrent_verifies={concurrent_verifies}, reached_min={}/{TOTAL_THREADS})",
                reached_min.load(Ordering::Acquire)
            );
            let prev_verify = rpc_status(&sock)?.status.last_job(OpKind::Verify).cloned();
            if prev_verify.is_some() {
                // Ensure `finished_at_unix_ms` advances if the next verify completes within 1 ms.
                std::thread::sleep(Duration::from_millis(2));
            }
            match ipc::request(&sock, &RpcRequest::Scrub { verify_only: true })
                .context("launch concurrent verify during high-QD storm")?
            {
                RpcResponse::Ok | RpcResponse::Accepted { .. } => {}
                RpcResponse::Error { message, .. } if message.contains("recover") => {
                    std::thread::sleep(Duration::from_millis(100));
                    continue;
                }
                RpcResponse::Conflict(_) => {
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                }
                other => bail!("concurrent verify rejected during high-QD storm: {other:?}"),
            }

            loop {
                ensure!(
                    Instant::now() < hard_deadline,
                    "timed out waiting for concurrent verify #{concurrent_verifies}"
                );
                let info = rpc_status(&sock)?;
                ensure!(
                    info.status.stats.disks_failed == 0,
                    "disk failed during high-QD storm: {:?}",
                    info.status.members
                );
                if worker_failed.load(Ordering::Acquire) {
                    break;
                }
                if info.status.op(OpKind::Verify).is_none()
                    && let Some(job) = info.status.last_job(OpKind::Verify)
                    && prev_verify.as_ref() != Some(job)
                {
                    ensure!(
                        job.ok(),
                        "concurrent verify #{concurrent_verifies} failed: {job:?}"
                    );
                    let report = job.verify_report().with_context(|| {
                        format!(
                            "concurrent verify #{concurrent_verifies} missing VerifyReport: {job:?}"
                        )
                    })?;
                    ensure!(
                        report.mismatched_bytes == 0,
                        "concurrent verify #{concurrent_verifies} found {} mismatched bytes: {job:?}",
                        report.mismatched_bytes
                    );
                    concurrent_verifies += 1;
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        Ok(())
    })();

    // Always stop and join EVERY worker thread before checking errors or stopping
    // the daemon so no open /dev/ublkb* handles linger on error paths.
    stop.store(true, Ordering::Release);
    let mut outcomes = Vec::with_capacity(TOTAL_THREADS);
    let mut worker_errors = Vec::new();
    for (vdev_idx, lane_idx, h) in handles {
        match h.join() {
            Ok(Ok(outcome)) => outcomes.push(outcome),
            Ok(Err(e)) => worker_errors.push(format!("vdev{vdev_idx}/lane{lane_idx}: {e:#}")),
            Err(_) => worker_errors.push(format!("vdev{vdev_idx}/lane{lane_idx}: thread panicked")),
        }
    }

    ensure!(
        worker_errors.is_empty(),
        "high-QD storm had {} guest I/O error(s) across {TOTAL_THREADS} threads:\n{}",
        worker_errors.len(),
        worker_errors.join("\n")
    );
    storm_rpc_res?;

    let mut total_ops = 0usize;
    let mut min_ops = usize::MAX;
    for outcome in &outcomes {
        ensure!(
            outcome.ops >= MIN_OPS_TARGET,
            "vdev{}/lane{} completed only {} ops (< {MIN_OPS_TARGET})",
            outcome.vdev_idx,
            outcome.lane_idx,
            outcome.ops
        );
        total_ops += outcome.ops;
        min_ops = min_ops.min(outcome.ops);
    }
    log::info!(
        "high-QD storm complete: {TOTAL_THREADS} threads, total_ops={total_ops}, min_ops={min_ops}, concurrent_verifies={concurrent_verifies}, elapsed={:?}",
        storm_start.elapsed()
    );

    // Assert zero disk failures and every member Healthy + Ok.
    let info = rpc_status(&sock)?;
    ensure!(
        info.status.stats.disks_failed == 0,
        "expected 0 disk failures after high-QD storm, got {}",
        info.status.stats.disks_failed
    );
    ensure!(
        info.status.members.len() == TOTAL_DISKS,
        "expected {TOTAL_DISKS} members, got {}",
        info.status.members.len()
    );
    for m in &info.status.members {
        ensure!(
            m.health == DiskHealth::Healthy && m.state == MemberState::Ok,
            "member {} degraded after high-QD storm: health={:?}, state={:?}",
            m.label(),
            m.health,
            m.state
        );
    }

    // Post-storm verbatim full-lane verification across all 48 lanes via O_DIRECT.
    let vdev_files: Vec<File> = daemon
        .vdev_paths
        .iter()
        .map(|p| {
            OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(p)
                .with_context(|| format!("open {p} O_DIRECT for post-storm verify"))
        })
        .collect::<Result<Vec<_>>>()?;
    let chunk_bytes = MAX_IO_BLOCKS * BLOCK_BYTES;
    let mut verify_buf = AlignedBuf::new(chunk_bytes);
    for outcome in &outcomes {
        let f = &vdev_files[outcome.vdev_idx];
        let lane_base = (outcome.lane_idx as u64) * (LANE_BYTES as u64);
        for off in (0..LANE_BYTES).step_by(chunk_bytes) {
            let slice = verify_buf.as_mut_slice();
            odirect_read_exact(f, slice, lane_base + off as u64).with_context(|| {
                format!(
                    "post-storm read vdev{}/lane{} at {:#x}",
                    outcome.vdev_idx,
                    outcome.lane_idx,
                    lane_base + off as u64
                )
            })?;
            ensure!(
                slice == &outcome.shadow[off..off + chunk_bytes],
                "post-storm full-lane mismatch on vdev{}/lane{} at lane offset {off:#x}",
                outcome.vdev_idx,
                outcome.lane_idx
            );
        }
    }
    drop(vdev_files);

    verify_assert_zero(&sock, "post-high-qd-stress")?;

    let dev_ids = daemon.dev_ids();
    daemon.stop()?;
    wait_devices_gone(&dev_ids, Duration::from_secs(15));
    Ok(())
}
