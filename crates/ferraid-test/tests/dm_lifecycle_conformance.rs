//! Nightly-tier daemon-LIFECYCLE conformance stories: three timing-dependent
//! scenarios that a wall-clock simulation cannot reach, driven against the real
//! `ferraidd` binary over real ublk devices (so `kill -9` is an honest crash).
//! All three are `dm_`-prefixed to route them to the nightly `just
//! conformance-faults` tier alongside `dm_soak_random_walk` (they share its
//! `DaemonChild`-with-socket-cleanup, whitespace-tolerant status parsing, and
//! durable-marker patterns).
//!
//! ```text
//! just conformance-faults          # the whole dm_ nightly set
//! just conformance dm_mounted      # test 1 only
//! just conformance dm_kill9_during # test 2 only
//! just conformance dm_clear_idle   # test 3 only
//! ```
//!
//! The three tests pin, in order:
//!
//! 1. [`dm_mounted_xfs_daemon_crash_story`] — crash behind a mounted XFS:
//!    `kill -9` behind a mounted XFS shuts the filesystem down; recovery is
//!    umount + restart (new device ids) + remount, and every flushed byte
//!    survives (a regression guard for that story BEFORE `UBLK_F_USER_RECOVERY`
//!    changes it, and for the write-back-vdev flush fix, commit 8736bb5).
//! 2. [`dm_kill9_during_initial_recovery`] — a `kill -9` *during* a multi-second
//!    parity resync re-runs recovery to completion on the next start
//!    (`clean=false`), leaves no write hole (`scrub` finds nothing), and does
//!    not lose a pre-crash durable marker; plus the `stop`-mid-recovery leg
//!    (abort cleanly, the next start redoes the resync).
//! 3. [`dm_clear_idle_ticker`] — the 2 s ticker + 10 s dwell settlement
//!    (`coordinator::{TICK_MS, DWELL_MS}`) clears a write-idle
//!    dirty region, so a `kill -9` after the array has gone idle recovers
//!    (near-)nothing — bounded crash recovery after idle.
//!
//! Every resource is RAII-owned: the daemon child kills and removes its socket
//! on drop; mounts force-unmount (lazy + retries) on drop; the rig's scratch dir
//! drops last. A panicking test leaks no daemon, socket, or mount.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ferraid_control::control::ipc;
use ferraid_core::array::OpKind;
use ferraid_proto::rpc::{RpcRequest, RpcResponse, StatusInfo};
use ferraid_proto::status::ArrayState;
use ferraid_test::array_rig::{ArrayRig, create_sized_file, data_backing_len};
use ferraid_test::fs::{self, FsType};
use ferraid_test::workload::{self, WorkloadConfig};

/// Rig pools are always named "rig" (see `ArrayRig`).
const POOL: &str = "rig";

fn stop_via_events(socket: &Path, timeout_ms: u64) -> Result<()> {
    let mut cursor = match ipc::request(
        socket,
        &RpcRequest::Events {
            since_seq: None,
            limit: Some(0),
            wait_ms: None,
        },
    ) {
        Ok(RpcResponse::Events { latest_seq, .. }) => Some(latest_seq),
        _ => None,
    };

    match ipc::request(
        socket,
        &RpcRequest::Stop {
            force: false,
            timeout_ms,
        },
    )
    .context("stop rpc")?
    {
        RpcResponse::Accepted { .. } | RpcResponse::Ok => {}
        other => anyhow::bail!("stop must be accepted, got {other:?}"),
    }

    let client = ipc::IpcClient::new(socket);
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.saturating_add(5_000));
    loop {
        anyhow::ensure!(
            Instant::now() < deadline,
            "timed out waiting for StopPhaseKind::Complete on {}",
            socket.display()
        );
        match client.events(cursor, None, Some(250)) {
            Ok(reply) => {
                for ev in &reply.events {
                    match &ev.kind {
                        ferraid_proto::status::EventKind::StopPhase {
                            phase: ferraid_proto::status::StopPhaseKind::Complete,
                            ..
                        } => return Ok(()),
                        ferraid_proto::status::EventKind::StopFailed { error } => {
                            anyhow::bail!("stop failed: {error}");
                        }
                        _ => {}
                    }
                }
                let max_seq = reply.events.last().map_or(0, |e| e.seq);
                cursor = Some(cursor.unwrap_or(0).max(reply.latest_seq).max(max_seq));
            }
            Err(e)
                if e.chain().any(|c| {
                    c.downcast_ref::<std::io::Error>().is_some_and(|ioe| {
                        matches!(
                            ioe.kind(),
                            std::io::ErrorKind::ConnectionRefused
                                | std::io::ErrorKind::NotFound
                                | std::io::ErrorKind::BrokenPipe
                                | std::io::ErrorKind::UnexpectedEof
                                | std::io::ErrorKind::ConnectionReset
                        )
                    })
                }) =>
            {
                return Ok(());
            }
            Err(e) => anyhow::bail!("poll events during stop failed: {e:#}"),
        }
    }
}

// ===========================================================================
// Shared plumbing (mirrors dm_soak_conformance / array_conformance; integration
// test files are separate crates and cannot share helpers, so the kill-safe
// bits are duplicated here deliberately).
// ===========================================================================

/// Locate the built `ferraid` binary, or build it into an isolated target dir
/// (`cargo test -p ferraid-test` builds ferraidd's lib, not its bin).
fn ferraid_binary() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("FERRAID_BIN")
        && !p.is_empty()
    {
        let path = PathBuf::from(p);
        anyhow::ensure!(
            path.is_file(),
            "FERRAID_BIN points to missing binary: {}",
            path.display()
        );
        return Ok(path);
    }
    let exe = std::env::current_exe().context("current_exe")?;
    if let Some(target_bin) = exe
        .parent()
        .and_then(|p| p.parent())
        .map(|d| d.join("ferraid"))
        && target_bin.exists()
    {
        return Ok(target_bin);
    }
    if let Some(parent) = exe.parent() {
        for anc in parent.ancestors() {
            if anc.file_name().and_then(|n| n.to_str()) == Some("build") {
                if let Some(target_bin) = anc.parent().map(|d| d.join("ferraid"))
                    && target_bin.exists()
                {
                    return Ok(target_bin);
                }
                break;
            }
        }
    }
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let out = std::env::temp_dir().join("ferraid_test_ferraid_target");
    log::info!(
        "ferraid binary not prebuilt; building into {}",
        out.display()
    );
    let status = Command::new(&cargo)
        .args(["build", "-p", "ferraid-cli", "--bin", "ferraid"])
        .env("CARGO_TARGET_DIR", &out)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status()
        .context("run cargo build -p ferraid-cli --bin ferraid")?;
    anyhow::ensure!(
        status.success(),
        "cargo build -p ferraid-cli --bin ferraid failed"
    );
    let bin = out.join("debug").join("ferraid");
    anyhow::ensure!(
        bin.exists(),
        "ferraid missing after build: {}",
        bin.display()
    );
    Ok(bin)
}

/// Forward a child's stdout/stderr to the test log, teeing stdout lines to a
/// channel so a caller can watch for the online/vdev banner.
fn pipe_child_output(child: &mut Child) -> mpsc::Receiver<String> {
    if let Some(stderr) = child.stderr.take() {
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                log::info!("[daemon stderr] {line}");
            }
        });
    }
    let (tx, rx) = mpsc::channel::<String>();
    if let Some(stdout) = child.stdout.take() {
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                log::info!("[daemon stdout] {line}");
                let _ = tx.send(line);
            }
        });
    }
    rx
}

fn spawn_start(
    binary: &Path,
    devices: &[PathBuf],
    run_dir: &Path,
    var_dir: &Path,
) -> Result<Child> {
    let host_config_dir = var_dir.join("pools");
    let mut cmd = Command::new(binary);
    cmd.arg("up")
        .arg(POOL)
        .arg("--foreground")
        .arg("--run-dir")
        .arg(run_dir)
        .arg("--host-config-dir")
        .arg(&host_config_dir);
    for d in devices {
        cmd.arg("--device").arg(d);
    }
    cmd.env("FERRAID_VAR_DIR", var_dir)
        .env("RUST_LOG", "info")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("spawn {} up --foreground", binary.display()))
}

fn cleanup_quiesced_in_run_dir(run_dir: &Path) {
    if let Ok(entries) = ferraid_datapath::disk::pool_lock::scan_runtime_pools(run_dir) {
        for (dir, _) in entries {
            let upath = dir.join(ferraid_datapath::disk::pool_lock::UBLK_JSON_FILENAME);
            if let Ok(Some(table)) = ferraid_datapath::disk::pool_lock::read_ublk_table(&upath) {
                let _ = ferraid_datapath::ublk::array_target::force_delete_quiesced_vdevs(&table);
                let _ = ferraid_datapath::disk::pool_lock::remove_ublk_table(&upath);
            }
        }
    }
}

/// A `ferraid up --foreground` child driven to the point where its ublk vdevs
/// exist (recovery/initial-sync completed): captures the "online" banner and
/// every `/dev/ublkbN` node it published.
struct DaemonChild {
    child: Child,
    online_line: String,
    vdev_paths: Vec<String>,
    run_dir: PathBuf,
    socket_path: PathBuf,
}

impl DaemonChild {
    fn spawn(
        binary: &Path,
        devices: &[PathBuf],
        run_dir: &Path,
        var_dir: &Path,
        socket: &Path,
        num_vdevs: usize,
    ) -> Result<Self> {
        let mut child = spawn_start(binary, devices, run_dir, var_dir)?;
        let rx = pipe_child_output(&mut child);
        let mut me = Self {
            child,
            online_line: String::new(),
            vdev_paths: Vec::with_capacity(num_vdevs),
            run_dir: run_dir.to_path_buf(),
            socket_path: socket.to_path_buf(),
        };
        let deadline = Instant::now() + Duration::from_secs(600);
        while me.vdev_paths.len() < num_vdevs || me.online_line.is_empty() {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .with_context(|| {
                    format!(
                        "daemon did not report {num_vdevs} vdevs + online banner in time (got {})",
                        me.vdev_paths.len()
                    )
                })?;
            match rx.recv_timeout(remaining) {
                Ok(line) => {
                    if line.contains("' online (") {
                        me.online_line = line;
                    } else if let Some(p) = parse_vdev_path(&line) {
                        me.vdev_paths.push(p);
                    }
                }
                Err(_) => anyhow::bail!(
                    "daemon stdout closed before reporting {num_vdevs} vdevs (got {})",
                    me.vdev_paths.len()
                ),
            }
        }
        Ok(me)
    }

    fn vdev(&self, i: usize) -> &str {
        &self.vdev_paths[i]
    }

    fn dev_ids(&self) -> Vec<i32> {
        self.vdev_paths
            .iter()
            .filter_map(|p| dev_id_from_path(p))
            .collect()
    }

    fn kill9(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        cleanup_quiesced_in_run_dir(&self.run_dir);
    }

    /// Clean stop via single-reply `Stop` + `Events` polling, then reap the process (bounded).
    fn stop(mut self, socket: &Path) -> Result<()> {
        stop_via_events(socket, 60_000).context("stop rpc")?;
        self.wait_exit(Duration::from_secs(60))
    }

    fn wait_exit(&mut self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            match self.child.try_wait().context("try_wait daemon")? {
                Some(_) => return Ok(()),
                None => {
                    anyhow::ensure!(Instant::now() < deadline, "daemon did not exit after stop");
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }
    }
}

impl Drop for DaemonChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        cleanup_quiesced_in_run_dir(&self.run_dir);
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

/// A `ferraid up --foreground` child parked while recovery is still running.
struct RecoveringDaemon {
    child: Child,
    run_dir: PathBuf,
    socket_path: PathBuf,
}

impl RecoveringDaemon {
    fn spawn(
        binary: &Path,
        devices: &[PathBuf],
        run_dir: &Path,
        var_dir: &Path,
        socket: &Path,
    ) -> Result<Self> {
        let mut child = spawn_start(binary, devices, run_dir, var_dir)?;
        let _ = pipe_child_output(&mut child); // drain pipes; we watch via RPC
        Ok(Self {
            child,
            run_dir: run_dir.to_path_buf(),
            socket_path: socket.to_path_buf(),
        })
    }

    fn kill9(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        cleanup_quiesced_in_run_dir(&self.run_dir);
    }

    fn wait_exit(&mut self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            match self
                .child
                .try_wait()
                .context("try_wait recovering daemon")?
            {
                Some(_) => return Ok(()),
                None => {
                    anyhow::ensure!(
                        Instant::now() < deadline,
                        "daemon did not exit after stop-during-recovery"
                    );
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }
    }
}

impl Drop for RecoveringDaemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        cleanup_quiesced_in_run_dir(&self.run_dir);
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

fn parse_vdev_path(line: &str) -> Option<String> {
    let idx = line.find("/dev/ublkb")?;
    let rest = &line[idx..];
    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

fn dev_id_from_path(path: &str) -> Option<i32> {
    path.strip_prefix("/dev/ublkb")?.parse().ok()
}

/// Best-effort wait for killed vdev nodes to vanish (kernel auto-delete; no
/// USER_RECOVERY). Lingering nodes are logged, not fatal.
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
            log::warn!("ublk devices still present after daemon exit: {lingering:?}");
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn wait_for_ping(sock: &Path, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        match ipc::request(sock, &RpcRequest::Ping) {
            Ok(RpcResponse::Pong) => return Ok(()),
            Ok(other) => anyhow::bail!("unexpected ping reply: {other:?}"),
            Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(100)),
            Err(e) => return Err(e).context("daemon never answered ping"),
        }
    }
}

fn rpc_status(sock: &Path) -> Result<StatusInfo> {
    match ipc::request(sock, &RpcRequest::Status).context("status rpc")? {
        RpcResponse::Status(info) => Ok(info),
        RpcResponse::Error { message, .. } => anyhow::bail!("status error: {message}"),
        other => anyhow::bail!("unexpected status reply: {other:?}"),
    }
}

/// Poll `Status` until `pred` holds (bounded).
fn wait_status(
    sock: &Path,
    what: &str,
    timeout: Duration,
    pred: impl Fn(&StatusInfo) -> bool,
) -> Result<StatusInfo> {
    let deadline = Instant::now() + timeout;
    loop {
        let info = rpc_status(sock)?;
        if pred(&info) {
            return Ok(info);
        }
        anyhow::ensure!(
            Instant::now() < deadline,
            "timed out waiting for {what} (state {:?}, dirty {}, ops {:?})",
            info.status.state,
            info.status.dirty_regions,
            info.status.ops
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Kick a scrub and require it to repair no parity (invariant: post-recovery /
/// settled state has no open write hole). A `recovering` rejection is retried.
fn scrub_assert_zero(sock: &Path, why: &str) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        match ipc::request(sock, &RpcRequest::Scrub { verify_only: false }).context("scrub rpc")? {
            RpcResponse::Ok | RpcResponse::Accepted { .. } => break,
            RpcResponse::Error { message, .. } if message.contains("recover") => {
                anyhow::ensure!(Instant::now() < deadline, "scrub never accepted: {message}");
                std::thread::sleep(Duration::from_millis(200));
            }
            other => anyhow::bail!("scrub kick-off must reply Accepted/Ok, got {other:?}"),
        }
    }
    wait_status(sock, "scrub completion", Duration::from_secs(300), |i| {
        i.status.op(OpKind::Scrub).is_none()
    })?;
    let info = wait_status(sock, "scrub summary", Duration::from_secs(15), |i| {
        i.status.last_job(OpKind::Scrub).is_some()
    })?;
    let last = info.status.last_job(OpKind::Scrub).unwrap();
    let report = last.scrub_report().unwrap();
    log::info!(
        "scrub ({why}): {} granules, {} clean, {} repaired, {} ms",
        report.progress.total,
        report.clean,
        report.repaired_parity,
        last.duration_ms
    );
    anyhow::ensure!(
        report.repaired_parity == 0,
        "write hole: scrub ({why}) repaired {} parity granules — {last:?}",
        report.repaired_parity
    );
    Ok(())
}

/// Write `data` at `off` to a raw block device and FLUSH (`sync_all` → ublk
/// FLUSH → array flush of data + parity), so the bytes are durable.
fn write_durable_marker(dev: &Path, off: u64, data: &[u8]) -> Result<()> {
    let mut f = OpenOptions::new()
        .write(true)
        .open(dev)
        .with_context(|| format!("open {} for marker write", dev.display()))?;
    f.seek(SeekFrom::Start(off)).context("seek")?;
    f.write_all(data).context("write marker")?;
    f.sync_all().context("sync_all (issues FLUSH)")?;
    Ok(())
}

/// Read `len` bytes at `off` from a vdev block device, dropping the buffer
/// cache first so the read genuinely reaches the array (not stale page cache).
fn read_marker_flushed(dev: &Path, off: u64, len: usize) -> Result<Vec<u8>> {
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
    let mut f = File::open(dev).with_context(|| format!("open {}", dev.display()))?;
    f.seek(SeekFrom::Start(off)).context("seek")?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).context("read")?;
    Ok(buf)
}

/// Run the ferraidd CLI (offline verbs), returning combined output; `Err`
/// carries the output on a non-zero exit.
fn cli(binary: &Path, var_dir: &Path, args: &[&std::ffi::OsStr]) -> Result<String> {
    let host_config_dir = var_dir.join("pools");
    let out = Command::new(binary)
        .arg("--host-config-dir")
        .arg(&host_config_dir)
        .args(args)
        .env("FERRAID_VAR_DIR", var_dir)
        .env("RUST_LOG", "info")
        .output()
        .with_context(|| format!("run ferraidd {args:?}"))?;
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    anyhow::ensure!(
        out.status.success(),
        "ferraidd {args:?} failed ({}):\n{text}",
        out.status
    );
    Ok(text)
}

fn os(s: &str) -> &std::ffi::OsStr {
    std::ffi::OsStr::new(s)
}

/// An XFS mount that force-unmounts (plain → lazy, retried) on drop, so a
/// panicking test — or a mount left dead by a `kill -9`'d daemon — never leaks.
struct XfsMount {
    dir: PathBuf,
    active: bool,
}

impl XfsMount {
    /// Mount `dev` at a private mount dir, retrying on the transient
    /// duplicate-UUID window a `kill -9`'d XFS instance leaves behind.
    /// Falls back to `-o nouuid` once the deadline nears.
    fn mount_retry(dev: &Path, dir: PathBuf, timeout: Duration) -> Result<Self> {
        std::fs::create_dir_all(&dir).with_context(|| format!("mkdir {}", dir.display()))?;
        let deadline = Instant::now() + timeout;
        loop {
            let near_deadline = deadline
                .checked_duration_since(Instant::now())
                .is_none_or(|r| r < Duration::from_secs(5));
            let out = if near_deadline {
                Command::new("mount")
                    .arg("-o")
                    .arg("nouuid")
                    .arg(dev)
                    .arg(&dir)
                    .output()
            } else {
                Command::new("mount").arg(dev).arg(&dir).output()
            }
            .context("run mount")?;
            if out.status.success() {
                return Ok(Self { dir, active: true });
            }
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            if Instant::now() >= deadline {
                anyhow::bail!("mount {} at {} failed: {err}", dev.display(), dir.display());
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    }

    fn path(&self) -> &Path {
        &self.dir
    }

    /// Force-unmount (plain, then lazy), bounded. Idempotent.
    fn force_unmount(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if Command::new("umount")
                .arg(&self.dir)
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
            {
                return;
            }
            // Lazy detach handles a dead mount whose backing vdev is gone.
            if Command::new("umount")
                .arg("-l")
                .arg(&self.dir)
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
            {
                return;
            }
            if Instant::now() >= deadline {
                log::warn!("failed to unmount {}", self.dir.display());
                return;
            }
            std::thread::sleep(Duration::from_millis(300));
        }
    }
}

impl Drop for XfsMount {
    fn drop(&mut self) {
        self.force_unmount();
    }
}

// ===========================================================================
// Test 1: daemon crash behind a mounted XFS.
// ===========================================================================

/// `kill -9` of the daemon behind a mounted, actively-used XFS: the mount
/// dies (IO errors / log shutdown), umount + a restart onto NEW device ids +
/// remount recovers it, and every flushed byte survives the crash. Pins the
/// pre-`UBLK_F_USER_RECOVERY` crash-recovery path and write-back-vdev flush
/// durability: the synced workload must re-verify fully after the remount.
#[test]
#[ignore] // root + ublk_drv; nightly (timing): just conformance dm_mounted
fn dm_mounted_xfs_daemon_crash_story() {
    env_logger::try_init().ok();

    // One data vdev sized for XFS (mkfs.xfs refuses < 300 MB).
    let rig = ArrayRig::create_mb(&[512], 1).expect("create rig");
    let binary = ferraid_binary().expect("locate/build ferraid");
    let run_dir = rig.run_dir().to_path_buf();
    let socket = rig.control_socket().to_path_buf();
    let devices = rig.device_paths();
    let scratch = rig.data_backing(0).parent().unwrap().to_path_buf();
    let var_dir = rig.host_config_dir().parent().unwrap().to_path_buf();

    let wl = WorkloadConfig {
        seed: 0xF00D,
        num_files: 40,
        min_file_size: 1,
        max_file_size: 256 * 1024,
    };

    // ---- Phase 1: pool up, mkfs + mount + workload (which fsyncs) ----------
    let mut daemon = DaemonChild::spawn(&binary, &devices, &run_dir, &var_dir, &socket, 1)
        .expect("spawn daemon #1");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #1");
    let vdev1 = PathBuf::from(daemon.vdev(0).to_string());
    let dev_ids1 = daemon.dev_ids();

    fs::mkfs(&vdev1, FsType::Xfs).expect("mkfs.xfs");
    // The live mount that the kill will shut down. `run_workload` writes +
    // `sync`s (durable through the write-back vdev, commit 8736bb5) + reads
    // back, all through this mount.
    let mount_live =
        XfsMount::mount_retry(&vdev1, scratch.join("mnt_live"), Duration::from_secs(15))
            .expect("mount #1");
    let res = workload::run_workload(mount_live.path(), &wl).expect("workload");
    log::info!(
        "workload: {} files, {} bytes, {} verified",
        res.files_written,
        res.bytes_written,
        res.files_verified
    );

    // ---- Phase 2: kill -9 the daemon behind the live mount -----------------
    log::info!("kill -9 the daemon behind the live XFS mount");
    daemon.kill9();
    drop(daemon);
    wait_devices_gone(&dev_ids1, Duration::from_secs(15));

    // The mount must go dead: a write to it must start erroring within a
    // bounded window (XFS shuts its log down once the vdev is gone).
    let dead_by = Instant::now() + Duration::from_secs(30);
    let mut saw_eio = false;
    while Instant::now() < dead_by {
        let r = (|| -> std::io::Result<()> {
            let mut f = File::create(mount_live.path().join("post_crash_probe"))?;
            f.write_all(b"dead?")?;
            f.sync_all()
        })();
        if r.is_err() {
            saw_eio = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    assert!(
        saw_eio,
        "the mounted XFS must go dead (IO error) after the daemon behind it was killed"
    );

    // Force-unmount the dead mount (plain umount may say busy; lazy detaches).
    drop(mount_live);

    // ---- Phase 3: restart (new device ids) + remount SAME filesystem -------
    let daemon2 = DaemonChild::spawn(&binary, &devices, &run_dir, &var_dir, &socket, 1)
        .expect("spawn daemon #2");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #2");
    let vdev2 = PathBuf::from(daemon2.vdev(0).to_string());
    log::info!("restarted daemon exposes {}", vdev2.display());

    // Remount the SAME filesystem from the NEW vdev path. Bounded retries: the
    // old lazily-unmounted XFS instance may briefly still hold the UUID.
    let mount2 = XfsMount::mount_retry(&vdev2, scratch.join("mnt_b"), Duration::from_secs(45))
        .expect("remount after restart");

    // Every flushed byte survives: the synced workload re-verifies fully.
    let n = workload::verify_workload(mount2.path(), &wl).expect("verify after remount");
    assert_eq!(
        n, wl.num_files,
        "all synced workload files must survive the crash + remount"
    );

    drop(mount2);
    daemon2.stop(&socket).expect("clean stop");
}

// ===========================================================================
// Test 2: kill -9 (and stop) DURING a multi-second parity resync.
// ===========================================================================

/// Usable size of each data member. Sized so a full parity resync takes well
/// over the ~3 s needed for the mid-recovery kill/stop window to be reliably
/// observable, without making this nightly test a time hog: at 1 GiB the resync
/// runs ~9 s in the VM (measured; 2 GiB gave ~18-25 s, 10x the needed margin
/// but ~2x the wall time). Sparse-backed, so real disk usage stays low. Tune up
/// if a slower VM ever shrinks the window below ~3 s.
const REC_USABLE: u64 = 1 << 30; // 1 GiB
const REC_MARK_OFF: u64 = 8 * 1024 * 1024; // 8 MiB (granule-aligned, region 0)
const REC_MARK_LEN: usize = 256 * 1024; // 256 KiB

/// Poll until a parity resync is genuinely in flight (`state == "recovering"`
/// with the recovery op's cursor past 0) — the window in which a `kill -9` or
/// `stop` lands mid-recovery.
fn wait_recovering(sock: &Path, timeout: Duration) -> Result<()> {
    wait_status(sock, "recovery in flight", timeout, |i| {
        i.status.state == ArrayState::Recovering
            && i.status
                .op(OpKind::Recovery)
                .is_some_and(|o| o.progress().cursor > 0)
    })
    .map(|_| ())
}

/// Offline `add` a fresh, zeroed data member (changes N → marks all parity
/// dirty → the next `start` runs a full parity resync). Returns the new member
/// backing path (appended to the device list for subsequent starts).
fn offline_add_data(
    binary: &Path,
    run_dir: &Path,
    var_dir: &Path,
    existing: &[PathBuf],
    new_file: &Path,
) -> Result<()> {
    create_sized_file(new_file, data_backing_len(REC_USABLE)).context("create added member")?;
    let mut args: Vec<&std::ffi::OsStr> = vec![
        os("disk"),
        os("add"),
        os(POOL),
        os("--data"),
        new_file.as_os_str(),
        os("--run-dir"),
        run_dir.as_os_str(),
        os("--yes"),
    ];
    for dev in existing {
        args.push(os("--device"));
        args.push(dev.as_os_str());
    }
    let out = cli(binary, var_dir, &args)?;
    anyhow::ensure!(
        out.contains("added data disk"),
        "offline add output unexpected:\n{out}"
    );
    Ok(())
}

/// A `kill -9` during a multi-second initial/post-grow parity resync re-runs
/// recovery to completion on the next start (`clean=false`), closes the write
/// hole (a post-recovery scrub repairs nothing), and preserves a durable
/// marker written before the crash. Also exercises the `stop`-mid-recovery leg:
/// the daemon aborts cleanly and the next start redoes the resync.
///
/// A pre-first-start marker is impossible (no vdevs exist before a completed
/// start), so the marker is written during a healthy phase (start #1's initial
/// sync completes → write + flush → clean stop), then all regions are re-dirtied
/// by an offline `add` to manufacture the multi-second resync to interrupt.
#[test]
#[ignore] // root + ublk_drv; nightly (timing): just conformance dm_kill9_during
fn dm_kill9_during_initial_recovery() {
    env_logger::try_init().ok();

    let rig = ArrayRig::create(&[REC_USABLE, REC_USABLE], 1).expect("create rig");
    let binary = ferraid_binary().expect("locate/build ferraid");
    let run_dir = rig.run_dir().to_path_buf();
    let socket = rig.control_socket().to_path_buf();
    let scratch = rig.data_backing(0).parent().unwrap().to_path_buf();
    let var_dir = rig.host_config_dir().parent().unwrap().to_path_buf();
    let marker: Vec<u8> = (0..REC_MARK_LEN).map(|i| (i as u8) ^ 0x6B).collect();

    // Running device list (data members then parity); grows with each add.
    let mut devices = rig.device_paths();
    let mut num_vdevs = rig.data_paths.len();

    // ---- Phase 1: start #1 completes the initial sync; write marker; stop --
    {
        let daemon = DaemonChild::spawn(&binary, &devices, &run_dir, &var_dir, &socket, num_vdevs)
            .expect("start #1");
        wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #1");
        assert!(
            daemon.online_line.contains("clean=false"),
            "first start runs the initial parity sync (clean=false): {}",
            daemon.online_line
        );
        write_durable_marker(Path::new(daemon.vdev(0)), REC_MARK_OFF, &marker)
            .expect("write durable marker through vdev0");
        daemon.stop(&socket).expect("clean stop #1");
    }

    // ---- Re-dirty every region so start #2 runs a multi-second resync ------
    let added = scratch.join("added_kill.img");
    offline_add_data(&binary, &run_dir, &var_dir, &devices, &added)
        .expect("offline add for resync");
    devices.push(added);
    // add appends the new member AFTER the data disks but the daemon's device
    // list is data-then-parity; rebuild it so parity stays last.
    devices = reorder_data_then_parity(&rig, &devices);
    num_vdevs += 1;

    // ---- Phase 2: kill -9 MID-recovery, then restart to completion ---------
    {
        let mut rec = RecoveringDaemon::spawn(&binary, &devices, &run_dir, &var_dir, &socket)
            .expect("start #2");
        wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #2");
        wait_recovering(&socket, Duration::from_secs(120)).expect("observe resync in flight");
        log::info!("kill -9 mid parity resync");
        rec.kill9();
        drop(rec); // frees the control socket for the restart
    }

    let daemon3 = DaemonChild::spawn(&binary, &devices, &run_dir, &var_dir, &socket, num_vdevs)
        .expect("restart #3");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #3");
    assert!(
        daemon3.online_line.contains("clean=false"),
        "recovery must re-run to completion after a mid-recovery kill (clean=false): {}",
        daemon3.online_line
    );
    let info = rpc_status(&socket).expect("status #3");
    let rec = info
        .status
        .last_job(OpKind::Recovery)
        .and_then(|j| j.recovery_report())
        .expect("a completed recovery must be recorded");
    assert!(!rec.was_clean, "post-kill recovery is not clean");
    assert!(
        rec.progress.cursor > 0,
        "the re-run recovery must actually resync regions, got {}",
        rec.progress.cursor
    );

    // No write hole survived recovery, and the pre-crash marker is intact.
    scrub_assert_zero(&socket, "after mid-recovery kill").expect("scrub finds no repairs");
    assert_eq!(
        read_marker_flushed(Path::new(daemon3.vdev(0)), REC_MARK_OFF, REC_MARK_LEN)
            .expect("read marker #3"),
        marker,
        "the durable marker must survive the crash + re-run recovery"
    );
    daemon3.stop(&socket).expect("clean stop #3");

    // ---- Phase 3: the stop-mid-recovery leg (fresh full resync) ------------
    let added2 = scratch.join("added_stop.img");
    offline_add_data(&binary, &run_dir, &var_dir, &devices, &added2)
        .expect("offline add for stop-leg resync");
    devices.push(added2);
    devices = reorder_data_then_parity(&rig, &devices);
    num_vdevs += 1;

    {
        let mut rec = RecoveringDaemon::spawn(&binary, &devices, &run_dir, &var_dir, &socket)
            .expect("start #4");
        wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #4");
        wait_recovering(&socket, Duration::from_secs(120)).expect("observe resync #4");
        log::info!("stop mid parity resync");
        stop_via_events(&socket, 60_000).expect("stop rpc");
        rec.wait_exit(Duration::from_secs(60))
            .expect("daemon aborts recovery and exits cleanly");
        drop(rec);
    }

    // The next start redoes the aborted resync to completion.
    let daemon5 = DaemonChild::spawn(&binary, &devices, &run_dir, &var_dir, &socket, num_vdevs)
        .expect("restart #5");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #5");
    assert!(
        daemon5.online_line.contains("clean=false"),
        "recovery must redo the aborted resync (clean=false): {}",
        daemon5.online_line
    );
    scrub_assert_zero(&socket, "after mid-recovery stop").expect("scrub finds no repairs #5");
    assert_eq!(
        read_marker_flushed(Path::new(daemon5.vdev(0)), REC_MARK_OFF, REC_MARK_LEN)
            .expect("read marker #5"),
        marker,
        "the durable marker must survive the stop + redo recovery"
    );
    daemon5.stop(&socket).expect("clean stop #5");
}

/// Rebuild a device list as (all data-member backings, in their existing
/// order) then (all parity backings), so a data file appended by offline `add`
/// (pushed onto the tail of `current`, after the parity entries) is moved back
/// ahead of parity — keeping the daemon's `--device` list data-then-parity.
fn reorder_data_then_parity(rig: &ArrayRig, current: &[PathBuf]) -> Vec<PathBuf> {
    let parity: Vec<PathBuf> = rig.parity_paths.clone();
    let mut data: Vec<PathBuf> = current
        .iter()
        .filter(|p| !parity.contains(p))
        .cloned()
        .collect();
    data.extend(parity);
    data
}

// ===========================================================================
// Test 3: the 2 s ticker + 10 s dwell clears write-idle dirty regions.
// ===========================================================================

const DWELL_MARK_OFF: u64 = 8 * 1024 * 1024; // 8 MiB (granule-aligned, region 0)
const DWELL_MARK_LEN: usize = 256 * 1024; // 256 KiB

/// The dwell-based settlement path (`coordinator::{TICK_MS = 2 s, DWELL_MS =
/// 10 s}`) is unreachable by the wall-clock-free simulator. Here:
/// write + flush a marker → `dirty_regions >= 1`; wait past tick + dwell →
/// `dirty_regions == 0` (the region cleared once write-idle); then `kill -9` →
/// restart → recovery had (near-)nothing to do (`regions_recovered == 0`) — the
/// payoff of dwell-clearing: bounded crash recovery after idle. The marker
/// still verifies.
#[test]
#[ignore] // root + ublk_drv; nightly (timing): just conformance dm_clear_idle
fn dm_clear_idle_ticker() {
    env_logger::try_init().ok();

    // 64 MiB data member: the marker lands in region 0; raw markers only, so no
    // XFS-minimum-size constraint applies.
    let rig = ArrayRig::create_mb(&[64], 1).expect("create rig");
    let binary = ferraid_binary().expect("locate/build ferraid");
    let run_dir = rig.run_dir().to_path_buf();
    let socket = rig.control_socket().to_path_buf();
    let devices = rig.device_paths();
    let var_dir = rig.host_config_dir().parent().unwrap().to_path_buf();
    let marker: Vec<u8> = (0..DWELL_MARK_LEN).map(|i| (i as u8) ^ 0x2D).collect();

    // Start #1 completes the initial sync and installs the ticker.
    let daemon =
        DaemonChild::spawn(&binary, &devices, &run_dir, &var_dir, &socket, 1).expect("start #1");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #1");
    let dev_ids = daemon.dev_ids();

    // A write dirties the covering region.
    write_durable_marker(Path::new(daemon.vdev(0)), DWELL_MARK_OFF, &marker)
        .expect("write durable marker");
    let dirtied = wait_status(
        &socket,
        "dirty region after write",
        Duration::from_secs(15),
        |i| i.status.dirty_regions >= 1,
    )
    .expect("marker write must dirty a region");
    log::info!(
        "post-write dirty_regions = {}",
        dirtied.status.dirty_regions
    );

    // Wait past tick (2 s) + dwell (10 s): the write-idle region must clear.
    let settled = wait_status(
        &socket,
        "dwell-clear of the idle region",
        Duration::from_secs(30),
        |i| i.status.dirty_regions == 0,
    )
    .expect("the write-idle region must clear within tick + dwell");
    log::info!(
        "post-dwell dirty_regions = {}",
        settled.status.dirty_regions
    );

    // Now crash: recovery should have (near-)nothing to do — the dirty bit was
    // durably cleared before the crash.
    log::info!("kill -9 after the array settled");
    let mut daemon = daemon;
    daemon.kill9();
    drop(daemon);
    wait_devices_gone(&dev_ids, Duration::from_secs(15));

    let daemon2 =
        DaemonChild::spawn(&binary, &devices, &run_dir, &var_dir, &socket, 1).expect("restart #2");
    wait_for_ping(&socket, Duration::from_secs(60)).expect("ping #2");
    let info = rpc_status(&socket).expect("status #2");
    let rec = info
        .status
        .last_job(OpKind::Recovery)
        .and_then(|j| j.recovery_report())
        .expect("a completed recovery must be recorded");
    assert_eq!(
        rec.progress.cursor, 0,
        "dwell-cleared idle regions ⇒ bounded crash recovery: expected 0 regions recovered, got {} \
         (online: {})",
        rec.progress.cursor, daemon2.online_line
    );

    // The flushed marker still verifies through the recovered vdev.
    assert_eq!(
        read_marker_flushed(Path::new(daemon2.vdev(0)), DWELL_MARK_OFF, DWELL_MARK_LEN)
            .expect("read marker #2"),
        marker,
        "the flushed marker must survive an idle-then-crash cycle"
    );
    daemon2.stop(&socket).expect("clean stop");
}
