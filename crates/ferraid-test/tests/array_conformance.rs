//! Milestone M6 VM conformance tests for the ublk array shell.
//!
//! Every test here is `#[ignore]` and requires root + ublk_drv; run them in the
//! Lima VM with:
//!
//! ```text
//! just conformance array
//! ```
//!
//! which expands to `sudo -E cargo test -p ferraid-test -- --ignored array`.
//!
//! The tests drive the in-process array API ([`ArrayRig`] → `start_array`)
//! except [`array_unclean_restart_recovers`], which spawns the real `ferraidd`
//! daemon binary so it can be `kill -9`ed for an honest crash-recovery test.
//!
//! Cleanup discipline: in-process arrays tear their ublk devices down via
//! `ArrayHandle::{stop, drop}`; mounts are RAII `MountGuard`s that unmount on
//! drop; the crash test relies on the kernel deleting a vdev when its server
//! process dies (no `UBLK_F_USER_RECOVERY`), and additionally waits for the
//! device nodes to vanish. A leaked device would break later tests, so every
//! failure path drops through a guard.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_common::rpc::{RpcRequest, RpcResponse};
use ferraid_test::array_rig::ArrayRig;
use ferraid_test::fs::{self, FsType};
use ferraid_test::workload::{self, WorkloadConfig};
use ferraidd::ipc;

/// Format XFS on `dev`, mount it, run the randomized workload, then unmount.
/// The `MountGuard` unmounts even if the workload panics.
fn exercise_vdev(dev: &Path, wl: &WorkloadConfig) -> Result<()> {
    fs::mkfs(dev, FsType::Xfs)?;
    let mount_dir = tempfile::tempdir().context("mount point")?;
    let guard = fs::mount(dev, mount_dir.path())?;
    let res = workload::run_workload(guard.path(), wl)?;
    log::info!(
        "vdev {}: {} files, {} bytes written, {} verified",
        dev.display(),
        res.files_written,
        res.bytes_written,
        res.files_verified
    );
    guard.unmount()?;
    Ok(())
}

/// 2 data disks (450 MiB + 400 MiB) + 1 parity: mkfs.xfs + mount + workload on
/// BOTH vdevs concurrently, then a clean stop. Exercises the cross-vdev
/// same-offset write contention that the coordinator serializes.
#[test]
#[ignore]
fn array_xfs_multidev() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[450, 400], 1).expect("create rig");
    let handle = rig.start().expect("start array");
    let vdevs: Vec<PathBuf> = handle.vdevs().iter().map(|v| v.bdev_path.clone()).collect();
    assert_eq!(vdevs.len(), 2, "expected 2 vdevs");

    // Run a workload on each vdev on its own thread; scope guarantees both
    // join (and thus unmount) before we touch `handle` again.
    std::thread::scope(|scope| {
        let workers: Vec<_> = vdevs
            .iter()
            .enumerate()
            .map(|(i, path)| {
                scope.spawn(move || {
                    let wl = WorkloadConfig {
                        seed: 42 + i as u64,
                        ..Default::default()
                    };
                    exercise_vdev(path, &wl)
                })
            })
            .collect();
        for w in workers {
            w.join()
                .expect("workload thread panicked")
                .expect("workload failed");
        }
    });

    handle.stop().expect("clean stop");
}

/// Same rig across two phases: write + verify with a clean stop, then restart
/// (which must report a clean recovery) and re-verify the identical workload
/// checksums, then clean stop again.
///
/// Note the first start is NOT clean: create marks every intent region dirty,
/// so boot #1 performs the initial parity sync. Only the post-clean-stop
/// restart is expected to boot clean.
#[test]
#[ignore]
fn array_restart_reverify() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[450, 400], 1).expect("create rig");
    let wls = [
        WorkloadConfig {
            seed: 7,
            ..Default::default()
        },
        WorkloadConfig {
            seed: 8,
            ..Default::default()
        },
    ];

    // Phase 1: the FIRST start of a fresh array runs the initial parity sync
    // (create marks all regions dirty), so it must NOT report clean; then
    // write + verify both vdevs; clean stop.
    {
        let handle = rig.start().expect("start #1");
        assert!(
            !handle.was_clean,
            "fresh array's first start must run the initial parity sync (was_clean=false)"
        );
        assert!(
            handle.recovered_regions > 0,
            "initial sync should recover (sync) >0 regions, got {}",
            handle.recovered_regions
        );
        let vdevs: Vec<PathBuf> = handle.vdevs().iter().map(|v| v.bdev_path.clone()).collect();
        for (i, path) in vdevs.iter().enumerate() {
            fs::mkfs(path, FsType::Xfs).expect("mkfs");
            let md = tempfile::tempdir().unwrap();
            let guard = fs::mount(path, md.path()).expect("mount");
            workload::run_workload(guard.path(), &wls[i]).expect("workload");
            guard.unmount().expect("unmount");
        }
        handle.stop().expect("clean stop #1");
    }

    // Phase 2: restart must recover clean (nothing dirty), then re-verify.
    {
        let handle = rig.start().expect("start #2");
        assert!(
            handle.was_clean,
            "clean-stopped array must recover clean (was_clean=false)"
        );
        assert_eq!(
            handle.recovered_regions, 0,
            "clean restart should recover 0 regions, got {}",
            handle.recovered_regions
        );
        let vdevs: Vec<PathBuf> = handle.vdevs().iter().map(|v| v.bdev_path.clone()).collect();
        for (i, path) in vdevs.iter().enumerate() {
            let md = tempfile::tempdir().unwrap();
            let guard = fs::mount(path, md.path()).expect("remount");
            let n = workload::verify_workload(guard.path(), &wls[i]).expect("re-verify");
            assert_eq!(
                n, wls[i].num_files,
                "all files must re-verify after restart"
            );
            guard.unmount().expect("unmount");
        }
        handle.stop().expect("clean stop #2");
    }
}

/// After a clean stop, mount ONE data-disk backing file directly (loop, ro) and
/// verify the workload checksums. This is the headline pass-through property:
/// an ejected data disk is a plain XFS filesystem with the exact bytes, no
/// ferraid metadata required.
#[test]
#[ignore]
fn array_eject_readable() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create_mb(&[450, 400], 1).expect("create rig");
    let wl = WorkloadConfig {
        seed: 99,
        ..Default::default()
    };

    // Write a filesystem + workload onto data disk 0, then stop cleanly.
    {
        let handle = rig.start().expect("start");
        let dev0 = handle.vdevs()[0].bdev_path.clone();
        fs::mkfs(&dev0, FsType::Xfs).expect("mkfs");
        let md = tempfile::tempdir().unwrap();
        let guard = fs::mount(&dev0, md.path()).expect("mount");
        workload::run_workload(guard.path(), &wl).expect("workload");
        guard.unmount().expect("unmount");
        handle.stop().expect("clean stop");
    }

    // Eject: mount the data-disk backing FILE directly, read-only via loop.
    let backing = rig.data_backing(0).to_path_buf();
    let md = tempfile::tempdir().unwrap();
    let guard =
        fs::mount_loop_ro(&backing, md.path()).expect("loop-mount data backing file as plain XFS");
    let n = workload::verify_workload(guard.path(), &wl).expect("verify ejected files");
    assert_eq!(
        n, wl.num_files,
        "all workload files must be readable directly from the ejected disk"
    );
    guard.unmount().expect("unmount loop");
}

/// End-to-end real crash recovery: spawn the `ferraidd` daemon binary, write +
/// sync a durable marker straight to a vdev block device, assert a live
/// `Status` RPC (2 healthy vdevs — the M6 IPC surface), then `kill -9` the
/// daemon. Re-assemble the array in-process and require a non-clean boot with
/// `recovered_regions > 0`, and prove the synced marker survives.
#[test]
#[ignore]
fn array_unclean_restart_recovers() {
    env_logger::try_init().ok();

    // 128 MiB data disks: the marker lands in region 0, so exactly one 64 MiB
    // region needs recovering — quick, but genuinely non-clean. (The daemon's
    // FIRST start below additionally performs the initial parity sync of all
    // regions before it reports its vdevs; that is invisible to this test.)
    let rig = ArrayRig::create_mb(&[128, 128], 1).expect("create rig");
    let binary = ferraidd_binary().expect("locate/build ferraidd binary");

    const MARK_OFF: u64 = 8 * 1024 * 1024; // 8 MiB (granule-aligned)
    const MARK_LEN: usize = 1024 * 1024; // 1 MiB
    let marker: Vec<u8> = (0..MARK_LEN).map(|i| (i as u8) ^ 0x5A).collect();

    // Phase 1: run the real daemon and crash it.
    let mut daemon = DaemonChild::spawn(&binary, &rig.device_paths(), rig.control_socket(), 2)
        .expect("spawn daemon");
    let dev_ids: Vec<i32> = daemon
        .vdev_paths
        .iter()
        .filter_map(|p| dev_id_from_path(p))
        .collect();
    assert_eq!(
        dev_ids.len(),
        2,
        "expected 2 vdev ids, parsed {:?}",
        daemon.vdev_paths
    );

    // Write the marker straight to the first vdev block device and FLUSH it
    // (sync_all -> ublk FLUSH -> fdatasync of data + parity). After this the
    // bytes are durable and the covering region is marked dirty in the intent
    // log — but NOT cleared, because we never settle before crashing.
    {
        let dev0 = &daemon.vdev_paths[0];
        let mut f = OpenOptions::new()
            .write(true)
            .open(dev0)
            .with_context(|| format!("open vdev {dev0}"))
            .expect("open vdev for marker write");
        f.seek(SeekFrom::Start(MARK_OFF)).expect("seek");
        f.write_all(&marker).expect("write marker");
        f.sync_all().expect("sync_all (issues FLUSH)");
    }

    // M6 IPC surface: Ping + Status against the daemon's control socket while
    // it is live. Status must report 2 healthy vdevs.
    wait_for_ping(rig.control_socket(), Duration::from_secs(15)).expect("daemon answered ping");
    match ipc::request(rig.control_socket(), &RpcRequest::Status).expect("status rpc") {
        RpcResponse::Status(info) => {
            assert_eq!(info.state, "healthy", "array should be healthy");
            assert_eq!(info.vdevs.len(), 2, "status should report 2 vdevs");
            assert!(
                info.stats.writes >= 1,
                "status should reflect the marker write, got {} writes",
                info.stats.writes
            );
        }
        other => panic!("expected Status, got {other:?}"),
    }

    // Crash: SIGKILL the daemon (no clean settle). Then reap it and wait for the
    // kernel to auto-delete the orphaned vdevs (no USER_RECOVERY set).
    daemon.kill9().expect("kill daemon");
    wait_devices_gone(&dev_ids, Duration::from_secs(10));

    // Phase 2: in-process re-assembly must run crash recovery.
    let handle = rig.start().expect("in-process restart after crash");
    assert!(!handle.was_clean, "post-crash boot must NOT report clean");
    assert!(
        handle.recovered_regions > 0,
        "expected >0 recovered regions after crash, got {}",
        handle.recovered_regions
    );

    // The synced marker must survive and read back through the recovered vdev.
    let dev0 = handle.vdevs()[0].bdev_path.clone();
    let mut got = vec![0u8; MARK_LEN];
    {
        let mut f = File::open(&dev0).expect("open recovered vdev");
        f.seek(SeekFrom::Start(MARK_OFF))
            .expect("seek recovered vdev");
        f.read_exact(&mut got)
            .expect("read marker from recovered vdev");
    }
    assert!(
        got == marker,
        "marker bytes were not intact after crash recovery"
    );

    handle.stop().expect("clean stop after recovery");
}

// ---------------------------------------------------------------------------
// Child-daemon helpers (used only by array_unclean_restart_recovers)
// ---------------------------------------------------------------------------

/// A running `ferraidd start` child, plus the vdev block-device paths parsed
/// from its stdout. `Drop` kills and reaps the child so a panicking test never
/// leaks the daemon.
struct DaemonChild {
    child: Child,
    vdev_paths: Vec<String>,
}

impl DaemonChild {
    /// Spawn `binary start <pool> --device <p>... --socket <sock>` and wait
    /// (bounded) until it prints `num_vdevs` vdev lines on stdout. The rig
    /// formats its pools with the name "rig".
    fn spawn(binary: &Path, devices: &[PathBuf], socket: &Path, num_vdevs: usize) -> Result<Self> {
        let mut cmd = Command::new(binary);
        cmd.arg("start").arg("rig");
        for d in devices {
            cmd.arg("--device").arg(d);
        }
        let mut child = cmd
            .arg("--socket")
            .arg(socket)
            .env("RUST_LOG", "info")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("spawn daemon {}", binary.display()))?;

        // Forward the daemon's stderr (its logs) to the test log in the
        // background so failures are diagnosable.
        if let Some(stderr) = child.stderr.take() {
            std::thread::spawn(move || {
                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                    log::info!("[daemon stderr] {line}");
                }
            });
        }

        // Parse vdev paths from stdout on a reader thread; the main thread waits
        // on a channel so we can bound the wait.
        let stdout = child.stdout.take().context("child stdout missing")?;
        let (tx, rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                log::info!("[daemon stdout] {line}");
                if let Some(p) = parse_vdev_path(&line) {
                    let _ = tx.send(p);
                }
            }
        });

        let mut vdev_paths = Vec::with_capacity(num_vdevs);
        let deadline = Instant::now() + Duration::from_secs(60);
        while vdev_paths.len() < num_vdevs {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .context("timed out waiting for daemon to report vdevs")?;
            match rx.recv_timeout(remaining) {
                Ok(p) => vdev_paths.push(p),
                Err(_) => anyhow::bail!(
                    "daemon did not report {num_vdevs} vdevs in time (got {})",
                    vdev_paths.len()
                ),
            }
        }
        Ok(Self { child, vdev_paths })
    }

    /// SIGKILL the child and reap it (`Child::kill` sends SIGKILL on Unix).
    fn kill9(&mut self) -> Result<()> {
        let _ = self.child.kill();
        let _ = self.child.wait();
        Ok(())
    }
}

impl Drop for DaemonChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Extract the first `/dev/ublkbN` token from a daemon stdout line, if any.
fn parse_vdev_path(line: &str) -> Option<String> {
    let idx = line.find("/dev/ublkb")?;
    let rest = &line[idx..];
    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

/// Parse the numeric device id out of a `/dev/ublkbN` path.
fn dev_id_from_path(path: &str) -> Option<i32> {
    path.strip_prefix("/dev/ublkb")?.parse().ok()
}

/// Locate the built `ferraidd` binary. `cargo test -p ferraid-test` does not
/// build ferraidd's *bin* target (only its lib), so fall back to building it
/// into an isolated target dir (a separate `CARGO_TARGET_DIR` avoids any lock
/// contention with the outer `cargo test`).
fn ferraidd_binary() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("current_exe")?;
    // target/<profile>/deps/<test-exe>  ->  target/<profile>/ferraidd
    if let Some(target_bin) = exe
        .parent()
        .and_then(|p| p.parent())
        .map(|d| d.join("ferraidd"))
        && target_bin.exists()
    {
        return Ok(target_bin);
    }

    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let out = std::env::temp_dir().join("ferraid_test_ferraidd_target");
    log::info!(
        "ferraidd binary not prebuilt; building into {}",
        out.display()
    );
    let status = Command::new(&cargo)
        .args(["build", "--bin", "ferraidd"])
        .env("CARGO_TARGET_DIR", &out)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status()
        .context("run cargo build --bin ferraidd")?;
    anyhow::ensure!(status.success(), "cargo build --bin ferraidd failed");
    let bin = out.join("debug").join("ferraidd");
    anyhow::ensure!(
        bin.exists(),
        "ferraidd missing after build: {}",
        bin.display()
    );
    Ok(bin)
}

/// Poll the control socket with `Ping` until it answers `Pong` or `timeout`.
fn wait_for_ping(sock: &Path, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        match ipc::request(sock, &RpcRequest::Ping) {
            Ok(RpcResponse::Pong) => return Ok(()),
            Ok(other) => anyhow::bail!("unexpected ping reply: {other:?}"),
            Err(_) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => return Err(e).context("daemon never answered ping"),
        }
    }
}

/// Best-effort: wait for the given `/dev/ublkbN` nodes to disappear after the
/// owning daemon was killed (the kernel deletes them since no recovery flag is
/// set). Logs a warning if any linger — a leak, but not fatal to assertions.
fn wait_devices_gone(dev_ids: &[i32], timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        let lingering: Vec<i32> = dev_ids
            .iter()
            .copied()
            .filter(|id| Path::new(&format!("/dev/ublkb{id}")).exists())
            .collect();
        if lingering.is_empty() {
            return;
        }
        if Instant::now() >= deadline {
            log::warn!(
                "ublk devices still present after daemon kill: {lingering:?} \
                 (kernel auto-teardown did not complete in time)"
            );
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}
