//! Shared root-conformance test helpers: quiesced-ublk cleanup, IPC ping /
//! rebuild / device-teardown waiters, RAII loopback & device-mapper devices,
//! child-daemon supervision, and raw block-device marker helpers.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use ferraid_control::control::ipc;
use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::disk_ref::DiskRef;
use ferraid_datapath::disk::pool_lock;
use ferraid_datapath::ublk::array_target::{self, ArrayHandle};
use ferraid_proto::rpc::{ConfirmFlags, PlanAction, RpcRequest, RpcResponse, StatusInfo};
use ferraid_proto::status::{CompletedJob, EventKind, JobOutcome, StopPhaseKind};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// Binary discovery, short run dirs & CLI wrappers
// ---------------------------------------------------------------------------

/// Maximum Unix domain socket path length enforced for conformance fixtures,
/// strictly below Linux's 108-byte `sockaddr_un.sun_path` limit (107 + NUL).
pub const MAX_SAFE_SOCK_PATH_LEN: usize = 99;

pub fn is_executable_file(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
        .unwrap_or(false)
}

pub fn workspace_target_profile_dir_from(exe: &Path) -> Option<PathBuf> {
    let parent = exe.parent()?;
    if matches!(
        parent.file_name().and_then(|n| n.to_str()),
        Some("deps" | "out")
    ) {
        parent.parent().map(Path::to_path_buf)
    } else {
        Some(parent.to_path_buf())
    }
}

/// Candidate directories where workspace binaries (`ferraid`) may live relative
/// to a test executable `exe` (handles classic `target/<profile>/deps/<exe>`
/// and Cargo 1.100.1+ `target/<profile>/build/<pkg>/<hash>/out/<exe>`).
pub fn workspace_binary_search_dirs(exe: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(primary) = workspace_target_profile_dir_from(exe) {
        dirs.push(primary);
    }
    if let Some(parent) = exe.parent() {
        for anc in parent.ancestors() {
            if anc.file_name().and_then(|n| n.to_str()) == Some("build") {
                if let Some(profile_dir) = anc.parent().map(Path::to_path_buf)
                    && !dirs.contains(&profile_dir)
                {
                    dirs.push(profile_dir);
                }
                break;
            }
        }
    }
    dirs
}

pub fn find_workspace_binary_with(
    env_override: Option<&std::ffi::OsStr>,
    exe: Option<&Path>,
    pkg: &str,
    bin: &str,
    env_var: &str,
) -> Result<PathBuf> {
    if let Some(p) = env_override
        && !p.is_empty()
    {
        let path = PathBuf::from(p);
        ensure!(
            is_executable_file(&path),
            "{env_var} points to missing or non-executable binary {}",
            path.display()
        );
        return Ok(path);
    }

    let search_dirs: Vec<PathBuf> = exe.map(workspace_binary_search_dirs).unwrap_or_default();

    for dir in &search_dirs {
        let candidate = dir.join(bin);
        if is_executable_file(&candidate) {
            return Ok(candidate);
        }
    }

    if let Some(profile_dir) = search_dirs.last() {
        let is_release = profile_dir
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "release");
        let mut build = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
        build.args(["build", "-p", pkg, "--bin", bin]);
        if is_release {
            build.arg("--release");
        }
        let status = build
            .status()
            .with_context(|| format!("failed to build {pkg}/{bin} via cargo"))?;
        ensure!(status.success(), "cargo build -p {pkg} --bin {bin} failed");
        for dir in &search_dirs {
            let candidate = dir.join(bin);
            if is_executable_file(&candidate) {
                return Ok(candidate);
            }
        }
    }

    bail!(
        "could not locate '{bin}' binary (set {env_var} or build with `cargo build -p {pkg} --bin {bin}`)"
    )
}

pub fn find_workspace_binary(env_var: &str, pkg: &str, bin: &str) -> Result<PathBuf> {
    let env_override = std::env::var_os(env_var);
    let exe = std::env::current_exe().ok();
    find_workspace_binary_with(env_override.as_deref(), exe.as_deref(), pkg, bin, env_var)
}

/// Locate (or build on demand) the workspace `ferraid` binary.
pub fn ferraid_binary() -> Result<PathBuf> {
    find_workspace_binary("FERRAID_BIN", "ferraid-cli", "ferraid")
}

/// Create a short `/tmp/fr-XXXXXX` runtime directory (`0o755`) so
/// `<run_dir>/pools/<32-hex>/admin.sock` stays strictly below Linux's 108-byte
/// `SUN_LEN` limit and is removed automatically on `Drop`.
pub fn create_short_run_dir() -> Result<tempfile::TempDir> {
    let dir = tempfile::Builder::new()
        .prefix("fr-")
        .tempdir_in("/tmp")
        .context("create short run_dir under /tmp")?;
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o755))?;
    let worst_case_sock = dir
        .path()
        .join("pools")
        .join("0".repeat(32))
        .join("admin.sock");
    ensure!(
        worst_case_sock.as_os_str().len() <= MAX_SAFE_SOCK_PATH_LEN,
        "short run_dir socket path {} ({} bytes) exceeds safe SUN_LEN bound ({MAX_SAFE_SOCK_PATH_LEN})",
        worst_case_sock.display(),
        worst_case_sock.as_os_str().len(),
    );
    Ok(dir)
}

pub fn os(s: &str) -> &std::ffi::OsStr {
    std::ffi::OsStr::new(s)
}

/// Run the `ferraid` binary with `args`, returning `(exit_code, stdout, combined)`.
pub fn cli_run(binary: &Path, args: &[&std::ffi::OsStr]) -> Result<(Option<i32>, String, String)> {
    let out = Command::new(binary)
        .args(args)
        .env("RUST_LOG", "info")
        .output()
        .with_context(|| format!("run ferraid {args:?}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let combined = format!("{stdout}{}", String::from_utf8_lossy(&out.stderr));
    Ok((out.status.code(), stdout, combined))
}

/// Run the `ferraid` binary with `args`, returning combined stdout+stderr;
/// fails with full output on non-zero exit.
pub fn cli_ok(binary: &Path, args: &[&std::ffi::OsStr]) -> Result<String> {
    let (code, _, combined) = cli_run(binary, args)?;
    ensure!(
        code == Some(0),
        "ferraid {args:?} failed (code {code:?}):\n{combined}"
    );
    Ok(combined)
}

/// Run the `ferraid` CLI (offline verbs) scoped to `var_dir` (`--host-config-dir <var_dir>/pools`
/// + `FERRAID_VAR_DIR=<var_dir>`), returning combined stdout+stderr.
pub fn cli_with_var_dir(
    binary: &Path,
    var_dir: &Path,
    args: &[&std::ffi::OsStr],
) -> Result<String> {
    let host_config_dir = var_dir.join("pools");
    let out = Command::new(binary)
        .arg("--host-config-dir")
        .arg(&host_config_dir)
        .args(args)
        .env("FERRAID_VAR_DIR", var_dir)
        .env("RUST_LOG", "info")
        .output()
        .with_context(|| format!("run ferraid {args:?}"))?;
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    ensure!(
        out.status.success(),
        "ferraid {args:?} failed ({}):\n{text}",
        out.status
    );
    Ok(text)
}

/// Run an arbitrary command, requiring success; returns its trimmed stdout.
pub fn run_cmd_stdout(cmd: &mut Command) -> Result<String> {
    let out = cmd
        .output()
        .with_context(|| format!("failed to execute {cmd:?}"))?;
    ensure!(
        out.status.success(),
        "{cmd:?} failed (code {:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Execute an online admin action (`PreviewPlan -> Execute`), accepting `Ok` or `Accepted`.
pub fn admin_plan_exec(sock: &Path, action: PlanAction) -> Result<()> {
    match ipc::plan_and_execute(sock, action.clone(), ConfirmFlags::default())
        .with_context(|| format!("{action:?} plan+exec"))?
    {
        RpcResponse::Ok | RpcResponse::Accepted { .. } => Ok(()),
        RpcResponse::Error { message, .. } => bail!("{action:?} rejected: {message}"),
        RpcResponse::Conflict(reason) => bail!("{action:?} conflict: {reason:?}"),
        other => bail!("unexpected reply to {action:?}: {other:?}"),
    }
}

fn run_consistency_sweep(sock: &Path, verify_only: bool) -> Result<CompletedJob> {
    let (label, kind) = if verify_only {
        ("verify", OpKind::Verify)
    } else {
        ("scrub", OpKind::Scrub)
    };
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        match ipc::request(sock, &RpcRequest::Scrub { verify_only })
            .with_context(|| format!("{label} rpc"))?
        {
            RpcResponse::Ok | RpcResponse::Accepted { .. } => break,
            RpcResponse::Error { message, .. } if message.contains("resync") => {
                ensure!(
                    Instant::now() < deadline,
                    "{label} never accepted: {message}"
                );
                std::thread::sleep(Duration::from_millis(200));
            }
            other => bail!("{label} kick-off must reply Accepted/Ok, got {other:?}"),
        }
    }
    wait_status(
        sock,
        &format!("{label} completion"),
        Duration::from_secs(300),
        |i| i.status.op(kind).is_none(),
    )?;
    let info = wait_status(
        sock,
        &format!("{label} summary"),
        Duration::from_secs(15),
        |i| i.status.last_job(kind).is_some(),
    )?;
    Ok(info.status.last_job(kind).unwrap().clone())
}

/// Kick a scrub and assert it repairs zero parity chunks (retries while recovering).
pub fn scrub_assert_zero(sock: &Path, why: &str) -> Result<()> {
    let last = run_consistency_sweep(sock, false)?;
    ensure!(last.ok(), "scrub ({why}) did not succeed: {last:?}");
    let report = last
        .scrub_report()
        .with_context(|| format!("scrub ({why}) produced unexpected job outcome: {last:?}"))?;
    log::info!(
        "scrub ({why}): {} bytes, {} clean bytes, {} repaired chunks, {} ms",
        report.progress.total,
        report.clean_bytes,
        report.repaired_parity,
        last.duration_ms
    );
    ensure!(
        report.repaired_parity == 0,
        "write hole: scrub ({why}) repaired {} parity chunks — {last:?}",
        report.repaired_parity
    );
    Ok(())
}

/// Kick a read-only verify (`scrub --verify-only`) and assert it observes zero
/// mismatched bytes (retries while recovering).
pub fn verify_assert_zero(sock: &Path, why: &str) -> Result<()> {
    let last = run_consistency_sweep(sock, true)?;
    ensure!(last.ok(), "verify ({why}) did not succeed: {last:?}");
    let JobOutcome::Verify { report } = &last.outcome else {
        bail!("verify ({why}) produced unexpected job outcome: {last:?}");
    };
    log::info!(
        "verify ({why}): {} bytes, {} clean bytes, {} mismatched bytes, {} ms",
        report.progress.total,
        report.clean_bytes,
        report.mismatched_bytes,
        last.duration_ms
    );
    ensure!(
        report.mismatched_bytes == 0,
        "parity mismatch: verify ({why}) found {} mismatched bytes — {last:?}",
        report.mismatched_bytes
    );
    Ok(())
}

/// Health of member named `label` in a [`StatusInfo`] snapshot.
pub fn status_member_health(info: &StatusInfo, label: &str) -> Option<DiskHealth> {
    info.status
        .members
        .iter()
        .find(|m| m.label() == label)
        .map(|m| m.health)
}

/// Health of member `disk` queried from a live [`ArrayHandle`].
pub fn handle_member_health(handle: &ArrayHandle, disk: DiskRef) -> Option<DiskHealth> {
    handle
        .status()
        .ok()?
        .members
        .iter()
        .find(|m| m.dref == disk)
        .map(|m| m.health)
}

/// Streamed SHA-256 digest of a regular file or backing device.
pub fn file_sha256(path: &Path) -> Result<[u8; 32]> {
    let mut f = File::open(path).with_context(|| format!("open {} for sha256", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f
            .read(&mut buf)
            .with_context(|| format!("read {} for sha256", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().into())
}

/// Lowercase hex-encoded SHA-256 digest of a regular file or backing device.
pub fn file_sha256_hex(path: &Path) -> Result<String> {
    let digest = file_sha256(path)?;
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

/// Create a fresh zeroed spare file sized identically to `existing`, placed
/// alongside `existing` under `name`.
pub fn make_spare_like(existing: &Path, name: &str) -> Result<PathBuf> {
    let len = std::fs::metadata(existing)
        .with_context(|| format!("stat {}", existing.display()))?
        .len();
    let p = existing
        .parent()
        .context("backing file has no parent dir")?
        .join(name);
    crate::array_rig::create_sized_file(&p, len)?;
    Ok(p)
}

/// Poll for kernel partition node `<loop_path>p<part_num>` to appear (optionally
/// calling `udevadm settle` first).
pub fn wait_part_node(loop_path: &Path, part_num: u32, settle: bool) -> Result<PathBuf> {
    let part = PathBuf::from(format!("{}p{part_num}", loop_path.display()));
    if settle {
        let _ = Command::new("udevadm").arg("settle").status();
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while !part.exists() {
        if Instant::now() >= deadline {
            bail!(
                "partition node {} did not appear for {}",
                part.display(),
                loop_path.display()
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(part)
}

/// Best-effort cleanup of any quiesced ublk devices recorded in `run_dir` after
/// a simulated crash or killed daemon child.
pub fn cleanup_quiesced_in_run_dir(run_dir: &Path) {
    if let Ok(entries) = pool_lock::scan_runtime_pools(run_dir) {
        for (dir, _) in entries {
            let lock_path = dir.join(pool_lock::POOL_LOCK_FILENAME);
            let upath = dir.join(pool_lock::UBLK_JSON_FILENAME);
            if let Ok(lock) = pool_lock::PoolLockGuard::acquire(&lock_path)
                && let Ok(Some(table)) = pool_lock::read_ublk_table(&upath)
            {
                let _ = array_target::force_delete_quiesced_vdevs(&table, &lock);
                let _ = pool_lock::remove_ublk_table(&upath);
            }
        }
    }
}

/// Fetch the daemon's current `StatusInfo` over IPC.
pub fn rpc_status(sock: &Path) -> Result<StatusInfo> {
    match ipc::request(sock, &RpcRequest::Status).context("status rpc")? {
        RpcResponse::Status(info) => Ok(info),
        RpcResponse::Error { message, .. } => bail!("status error: {message}"),
        other => bail!("unexpected status reply: {other:?}"),
    }
}

/// Poll `Status` until `pred` holds (bounded). Status errors fail fast.
pub fn wait_status(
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
        ensure!(
            Instant::now() < deadline,
            "timed out waiting for {what} (state {:?}, dirty {}, ops {:?})",
            info.status.state,
            info.status.dirty_regions,
            info.status.ops
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Poll the control socket with `Ping` until it answers `Pong` or `timeout`.
pub fn wait_for_ping(sock: &Path, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        match ipc::request(sock, &RpcRequest::Ping) {
            Ok(RpcResponse::Pong) => return Ok(()),
            Ok(other) => bail!("unexpected ping reply: {other:?}"),
            Err(_) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => return Err(e).context("daemon never answered ping"),
        }
    }
}

/// Best-effort wait for `/dev/ublkbN` nodes to disappear after daemon exit or
/// kill. Lingering nodes are logged as a warning rather than panicking.
pub fn wait_devices_gone(dev_ids: &[i32], timeout: Duration) {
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
                "ublk devices still present after daemon exit: {lingering:?} \
                 (kernel auto-teardown did not complete in time)"
            );
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Poll status until member `disk` is `Healthy` again AND the active rebuild
/// (`OpKind::Rebuild` for data disks, `OpKind::SyncParity` for parity disks)
/// has retired (so `last_job(expected_op)` is already populated).
pub fn wait_rebuild_done(handle: &ArrayHandle, disk: DiskRef, timeout: Duration) -> Result<()> {
    let expected_op = match disk {
        DiskRef::Data(_) => OpKind::Rebuild,
        DiskRef::Parity(_) => OpKind::SyncParity,
    };
    let deadline = Instant::now() + timeout;
    loop {
        let snap = handle.status().context("status during rebuild")?;
        let health = snap
            .members
            .iter()
            .find(|m| m.dref == disk)
            .map(|m| m.health);
        if health == Some(DiskHealth::Healthy) && snap.op(expected_op).is_none() {
            return Ok(());
        }
        ensure!(
            Instant::now() < deadline,
            "{expected_op:?} of {disk:?} did not finish within {timeout:?} (health={health:?}, op={:?})",
            snap.op(expected_op)
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Poll daemon RPC status until no `op` is active and `last_job(op)` is
/// populated, returning that [`ferraid_proto::status::CompletedJob`].
pub fn wait_rpc_op_done(
    sock: &Path,
    op: OpKind,
    timeout: Duration,
) -> Result<ferraid_proto::status::CompletedJob> {
    let deadline = Instant::now() + timeout;
    loop {
        let st = rpc_status(sock).context("status during RPC op")?;
        if st.status.op(op).is_none()
            && let Some(last) = st.status.last_job(op)
        {
            return Ok(last.clone());
        }
        ensure!(
            Instant::now() < deadline,
            "RPC {op:?} did not finish within {timeout:?}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// RAII loopback block device (`losetup --find --show [--partscan]`), detached
/// with retries on drop so panics never leak loop nodes.
pub struct LoopDev {
    path: PathBuf,
}

impl LoopDev {
    pub fn attach(backing: &Path, partscan: bool) -> Result<Self> {
        Self::attach_with_sector_size(backing, partscan, None)
    }

    pub fn attach_with_sector_size(
        backing: &Path,
        partscan: bool,
        sector_size: Option<u32>,
    ) -> Result<Self> {
        let mut cmd = Command::new("losetup");
        cmd.arg("--find").arg("--show");
        if partscan {
            cmd.arg("--partscan");
        }
        if let Some(bs) = sector_size {
            cmd.arg("--sector-size").arg(bs.to_string());
        }
        cmd.arg(backing);
        let out = cmd
            .output()
            .with_context(|| format!("failed to execute {cmd:?}"))?;
        ensure!(
            out.status.success(),
            "losetup failed (code {:?}):\nstdout: {}\nstderr: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
        ensure!(!raw.is_empty(), "losetup returned empty device path");
        let _ = Command::new("udevadm")
            .args(["settle", "--timeout=5"])
            .status();
        Ok(Self {
            path: PathBuf::from(raw),
        })
    }

    pub fn attach_partscan(backing: &Path) -> Result<Self> {
        Self::attach(backing, true)
    }

    pub fn attach_raw(backing: &Path) -> Result<Self> {
        Self::attach(backing, false)
    }

    pub fn attach_4k(backing: &Path, partscan: bool) -> Result<Self> {
        Self::attach_with_sector_size(backing, partscan, Some(4096))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Wait for kernel partition node `<loop>p<n>` to appear after `--partscan`.
    pub fn wait_part(&self, part_num: u32) -> Result<PathBuf> {
        wait_part_node(&self.path, part_num, true)
    }
}

impl Drop for LoopDev {
    fn drop(&mut self) {
        for _ in 0..15 {
            let ok = Command::new("losetup")
                .arg("-d")
                .arg(&self.path)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        log::warn!("failed to detach loop device {}", self.path.display());
    }
}

// ---------------------------------------------------------------------------
// Device-mapper helpers
// ---------------------------------------------------------------------------

/// A process-unique device-mapper name.
pub fn unique_name(prefix: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{prefix}-{}-{nanos}", std::process::id())
}

/// Whether device-mapper target `name` is usable: try to load its module, then
/// check the kernel's registered target list.
pub fn dm_target_available(name: &str) -> bool {
    let _ = Command::new("modprobe").arg(format!("dm-{name}")).status();
    match Command::new("dmsetup").arg("targets").output() {
        Ok(out) => String::from_utf8_lossy(&out.stdout)
            .lines()
            .any(|l| l.split_whitespace().next() == Some(name)),
        Err(_) => false,
    }
}

/// The 512-byte sector count of a block device (`blockdev --getsz`).
pub fn blockdev_getsz(dev: &Path) -> Result<u64> {
    let s = run_cmd_stdout(Command::new("blockdev").arg("--getsz").arg(dev))?;
    s.parse::<u64>()
        .with_context(|| format!("parse sector count {s:?}"))
}

/// Device-mapper `dm-flakey` table string that immediately drops all writes
/// while reporting success (simulating sudden power-loss cutoff).
pub fn dm_flakey_drop_writes_table(backing: &Path, sectors: u64) -> String {
    format!(
        "0 {sectors} flakey {} 0 0 1 1 drop_writes",
        backing.display()
    )
}

/// RAII device-mapper device: `dmsetup create` on construct, `dmsetup remove
/// --retry` on drop (retried, since udev may hold it momentarily).
pub struct DmDevice {
    name: String,
}

impl DmDevice {
    pub fn create(name: &str, table: &str) -> Result<Self> {
        let out = Command::new("dmsetup")
            .arg("create")
            .arg(name)
            .arg("--table")
            .arg(table)
            .output()
            .context("spawn dmsetup create")?;
        ensure!(
            out.status.success(),
            "dmsetup create {name} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let dev = Self {
            name: name.to_string(),
        };
        let node = dev.path();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !node.exists() {
            ensure!(
                Instant::now() < deadline,
                "dm node {} did not appear",
                node.display()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        Ok(dev)
    }

    pub fn path(&self) -> PathBuf {
        PathBuf::from(format!("/dev/mapper/{}", self.name))
    }

    pub fn linear(name: &str, backing: &Path, sectors: u64) -> Result<Self> {
        Self::create(name, &format!("0 {sectors} linear {} 0", backing.display()))
    }

    pub fn delay(
        name: &str,
        backing: &Path,
        sectors: u64,
        read_ms: u32,
        write_ms: u32,
    ) -> Result<Self> {
        ensure!(
            dm_target_available("delay"),
            "dm-delay target is not available in this kernel"
        );
        Self::create(
            name,
            &format!(
                "0 {sectors} delay {} 0 {read_ms} {} 0 {write_ms}",
                backing.display(),
                backing.display()
            ),
        )
    }

    /// Replace the device's table (suspend -> reload -> resume). Works both
    /// offline and while a daemon holds the device open under live IO.
    ///
    /// Retried: `dmsetup suspend`'s flush can consume a ONE-SHOT stale
    /// writeback error latched on the bdev mapping during a previous
    /// error-table window ("lost async page write" sets `AS_EIO`, and the
    /// first flusher to sample it eats an EIO once). A failed attempt is
    /// unfrozen with a best-effort `resume` before retrying.
    pub fn reload(&self, table: &str) -> Result<()> {
        let mut last = None;
        for attempt in 0..5 {
            if attempt > 0 {
                let _ = Command::new("dmsetup")
                    .args(["resume", self.name.as_str()])
                    .status();
                std::thread::sleep(Duration::from_millis(300));
            }
            match self.reload_once(table) {
                Ok(()) => return Ok(()),
                Err(e) => {
                    log::warn!("dm reload attempt {} failed: {e:#}", attempt + 1);
                    last = Some(e);
                }
            }
        }
        let _ = Command::new("dmsetup")
            .args(["resume", self.name.as_str()])
            .status();
        Err(last.unwrap().context("dm reload failed after retries"))
    }

    fn reload_once(&self, table: &str) -> Result<()> {
        for args in [
            vec!["suspend", self.name.as_str()],
            vec!["reload", self.name.as_str(), "--table", table],
            vec!["resume", self.name.as_str()],
        ] {
            let out = Command::new("dmsetup")
                .args(&args)
                .output()
                .with_context(|| format!("spawn dmsetup {args:?}"))?;
            ensure!(
                out.status.success(),
                "dmsetup {args:?} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Ok(())
    }

    /// Load an inactive table (`dmsetup reload <name> --table <table>`) without
    /// suspending or resuming the device.
    pub fn reload_table_only(&self, table: &str) -> Result<()> {
        let out = Command::new("dmsetup")
            .args(["reload", self.name.as_str(), "--table", table])
            .output()
            .with_context(|| format!("spawn dmsetup reload {}", self.name))?;
        ensure!(
            out.status.success(),
            "dmsetup reload {} failed: {}",
            self.name,
            String::from_utf8_lossy(&out.stderr)
        );
        Ok(())
    }

    /// Suspend the device with `--noflush --nolockfs` and return an RAII guard
    /// that guarantees the device is never left suspended on drop.
    pub fn suspend_noflush_nolockfs(&self, sectors: u64) -> Result<DmSuspendGuard<'_>> {
        let out = Command::new("dmsetup")
            .args(["suspend", "--noflush", "--nolockfs", self.name.as_str()])
            .output()
            .with_context(|| format!("spawn dmsetup suspend --noflush --nolockfs {}", self.name))?;
        ensure!(
            out.status.success(),
            "dmsetup suspend --noflush --nolockfs {} failed: {}",
            self.name,
            String::from_utf8_lossy(&out.stderr)
        );
        Ok(DmSuspendGuard {
            dm: self,
            sectors,
            armed: true,
        })
    }

    /// Send a `dmsetup message` to the target (sector 0).
    pub fn message(&self, msg: &str) -> Result<()> {
        let out = Command::new("dmsetup")
            .arg("message")
            .arg(&self.name)
            .arg("0")
            .args(msg.split_whitespace())
            .output()
            .context("spawn dmsetup message")?;
        ensure!(
            out.status.success(),
            "dmsetup message {msg:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Ok(())
    }
}

/// RAII guard for a [`DmDevice`] suspended via [`DmDevice::suspend_noflush_nolockfs`].
///
/// If dropped while still armed (e.g. during panic unwind), best-effort reloads
/// an `error` table and resumes the device so outer `DaemonChild` / `ArrayHandle`
/// drops never deadlock in kernel D-state waiting on suspended I/O.
pub struct DmSuspendGuard<'a> {
    dm: &'a DmDevice,
    sectors: u64,
    armed: bool,
}

impl DmSuspendGuard<'_> {
    /// Resume the suspended device and disarm the guard on success.
    pub fn resume(mut self) -> Result<()> {
        let out = Command::new("dmsetup")
            .args(["resume", self.dm.name.as_str()])
            .output()
            .with_context(|| format!("spawn dmsetup resume {}", self.dm.name))?;
        ensure!(
            out.status.success(),
            "dmsetup resume {} failed: {}",
            self.dm.name,
            String::from_utf8_lossy(&out.stderr)
        );
        self.armed = false;
        Ok(())
    }

    /// Reload an all-`error` table, resume the device, and disarm the guard on success.
    pub fn reload_error_and_resume(mut self) -> Result<()> {
        let table = format!("0 {} error", self.sectors);
        self.dm.reload_table_only(&table)?;
        let out = Command::new("dmsetup")
            .args(["resume", self.dm.name.as_str()])
            .output()
            .with_context(|| format!("spawn dmsetup resume {}", self.dm.name))?;
        ensure!(
            out.status.success(),
            "dmsetup resume {} failed: {}",
            self.dm.name,
            String::from_utf8_lossy(&out.stderr)
        );
        self.armed = false;
        Ok(())
    }
}

impl Drop for DmSuspendGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        let table = format!("0 {} error", self.sectors);
        let _ = Command::new("dmsetup")
            .args(["reload", self.dm.name.as_str(), "--table", &table])
            .status();
        let _ = Command::new("dmsetup")
            .args(["resume", self.dm.name.as_str()])
            .status();
    }
}

impl Drop for DmDevice {
    fn drop(&mut self) {
        for _ in 0..20 {
            let ok = Command::new("dmsetup")
                .arg("remove")
                .arg("--retry")
                .arg(&self.name)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        log::warn!("failed to remove dm device {}", self.name);
    }
}

// ---------------------------------------------------------------------------
// Child-daemon supervision & stdout parsing
// ---------------------------------------------------------------------------

/// Extract the first `/dev/ublkbN` token from a daemon stdout line, if any.
pub fn parse_vdev_path(line: &str) -> Option<String> {
    let idx = line.find("/dev/ublkb")?;
    let rest = &line[idx..];
    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

/// Parse the numeric device id out of a `/dev/ublkbN` path.
pub fn dev_id_from_path(path: impl AsRef<Path>) -> Option<i32> {
    path.as_ref()
        .to_str()?
        .strip_prefix("/dev/ublkb")?
        .parse()
        .ok()
}

/// Forward a child's stdout/stderr to the test log, teeing stdout lines to a
/// channel so a caller can watch for the online/vdev banner.
pub fn pipe_child_output(child: &mut Child) -> mpsc::Receiver<String> {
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

/// Clean stop via single-reply `Stop` + `Events` polling until
/// `StopPhaseKind::Complete` or socket disconnect.
pub fn stop_via_events(socket: &Path, timeout_ms: u64) -> Result<()> {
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
        other => bail!("stop must be accepted, got {other:?}"),
    }

    let client = ipc::IpcClient::new(socket);
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.saturating_add(5_000));
    loop {
        ensure!(
            Instant::now() < deadline,
            "timed out waiting for StopPhaseKind::Complete on {}",
            socket.display()
        );
        match client.events(cursor, None, Some(250)) {
            Ok(reply) => {
                for ev in &reply.events {
                    match &ev.kind {
                        EventKind::StopPhase {
                            phase: StopPhaseKind::Complete,
                            ..
                        } => return Ok(()),
                        EventKind::StopFailed { error } => {
                            bail!("stop failed: {error}");
                        }
                        _ => {}
                    }
                }
                let max_seq = reply.events.last().map_or(0, |e| e.seq);
                cursor = Some(cursor.unwrap_or(0).max(reply.latest_seq).max(max_seq));
            }
            Err(e) if e.is_disconnected() => return Ok(()),
            Err(e) => bail!("poll events during stop failed: {e}"),
        }
    }
}

/// A running `ferraid up --foreground` child, capturing its online banner,
/// published `/dev/ublkbN` vdev paths, and control socket path. `Drop` kills
/// and reaps the child, cleans up quiesced ublk devices in `run_dir`, and
/// unlinks the socket file so panicking tests never leak resources.
pub struct DaemonChild {
    pub child: Child,
    pub online_line: String,
    pub vdev_paths: Vec<String>,
    pub run_dir: PathBuf,
    pub socket_path: Option<PathBuf>,
    leave_quiesced_on_drop: bool,
}

/// Configuration for [`DaemonChild::spawn`].
pub struct DaemonOpts<'a> {
    pub binary: &'a Path,
    pub pool: &'a str,
    pub scan_dir: Option<&'a Path>,
    pub extra_scan_dirs: &'a [PathBuf],
    pub run_dir: &'a Path,
    pub host_config_dir: &'a Path,
    pub extra_args: &'a [&'a str],
    pub var_dir: Option<&'a Path>,
    pub fallback_socket: Option<PathBuf>,
    pub num_vdevs: usize,
    pub require_online: bool,
    pub require_socket: bool,
    pub timeout: Duration,
}

impl<'a> DaemonOpts<'a> {
    /// Default options for `ferraid up <pool> --foreground` expecting an online
    /// pool and control socket within 120 s.
    pub fn new(
        binary: &'a Path,
        pool: &'a str,
        scan_dir: Option<&'a Path>,
        run_dir: &'a Path,
        host_config_dir: &'a Path,
        num_vdevs: usize,
    ) -> Self {
        Self {
            binary,
            pool,
            scan_dir,
            extra_scan_dirs: &[],
            run_dir,
            host_config_dir,
            extra_args: &[],
            var_dir: None,
            fallback_socket: None,
            num_vdevs,
            require_online: true,
            require_socket: true,
            timeout: Duration::from_secs(120),
        }
    }
}

impl DaemonChild {
    pub fn spawn(opts: DaemonOpts<'_>) -> Result<Self> {
        let mut cmd = Command::new(opts.binary);
        cmd.arg("up").arg(opts.pool).arg("--foreground");
        if let Some(scan_dir) = opts.scan_dir {
            cmd.arg("--scan-dir").arg(scan_dir);
        }
        for dir in opts.extra_scan_dirs {
            cmd.arg("--scan-dir").arg(dir);
        }
        cmd.arg("--run-dir")
            .arg(opts.run_dir)
            .arg("--host-config-dir")
            .arg(opts.host_config_dir);
        for extra in opts.extra_args {
            cmd.arg(extra);
        }
        if let Some(var_dir) = opts.var_dir {
            cmd.env("FERRAID_VAR_DIR", var_dir);
        }
        Self::spawn_cmd(
            cmd,
            opts.run_dir.to_path_buf(),
            opts.fallback_socket,
            opts.num_vdevs,
            opts.require_online,
            opts.require_socket,
            opts.timeout,
        )
    }

    pub fn spawn_cmd(
        mut cmd: Command,
        run_dir: PathBuf,
        fallback_socket: Option<PathBuf>,
        num_vdevs: usize,
        require_online: bool,
        require_socket: bool,
        timeout: Duration,
    ) -> Result<Self> {
        let mut child = cmd
            .env("RUST_LOG", "info")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("spawn ferraid up --foreground")?;

        let rx = pipe_child_output(&mut child);
        let mut me = Self {
            child,
            online_line: String::new(),
            vdev_paths: Vec::with_capacity(num_vdevs),
            run_dir,
            socket_path: fallback_socket,
            leave_quiesced_on_drop: false,
        };
        let mut saw_socket = !require_socket;
        let deadline = Instant::now() + timeout;
        while me.vdev_paths.len() < num_vdevs
            || (require_online && me.online_line.is_empty())
            || !saw_socket
        {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .with_context(|| {
                    format!(
                        "daemon did not become ready in time (vdevs={}/{num_vdevs}, online={}, socket={saw_socket})",
                        me.vdev_paths.len(),
                        !me.online_line.is_empty()
                    )
                })?;
            match rx.recv_timeout(remaining) {
                Ok(line) => {
                    if line.contains("' online") {
                        me.online_line = line;
                    } else if let Some(p) = line.strip_prefix("control socket: ") {
                        me.socket_path = Some(PathBuf::from(p.trim()));
                        saw_socket = true;
                    } else if let Some(p) = parse_vdev_path(&line) {
                        me.vdev_paths.push(p);
                    }
                }
                Err(_) => bail!(
                    "daemon stdout closed before becoming ready (vdevs={}/{num_vdevs}, online={}, socket={saw_socket})",
                    me.vdev_paths.len(),
                    !me.online_line.is_empty()
                ),
            }
        }
        Ok(me)
    }

    pub fn vdev(&self, i: usize) -> &str {
        &self.vdev_paths[i]
    }

    pub fn dev_ids(&self) -> Vec<i32> {
        self.vdev_paths
            .iter()
            .filter_map(dev_id_from_path)
            .collect()
    }

    /// SIGKILL and reap the child, tearing down any quiesced ublk devices left
    /// in `run_dir` so crash/restart tests start cleanly.
    pub fn kill9(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        cleanup_quiesced_in_run_dir(&self.run_dir);
    }

    /// SIGKILL and reap the child WITHOUT deleting quiesced ublk devices or
    /// `ublk.json`, so the caller can exercise `UBLK_F_USER_RECOVERY` on
    /// restart. Callers must ensure cleanup on error (e.g., via a drop guard).
    pub fn kill9_preserve_quiesced(&mut self) {
        self.leave_quiesced_on_drop = true;
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    /// Clean stop via single-reply `Stop` + `Events` polling, then reap (bounded).
    pub fn stop(self) -> Result<()> {
        let socket = self
            .socket_path
            .as_deref()
            .context("daemon has no socket_path")?;
        stop_via_events(socket, 60_000).context("stop rpc")?;
        self.wait_exit(Duration::from_secs(60))
    }

    pub fn wait_exit(mut self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = self.child.try_wait().context("try_wait daemon")? {
                ensure!(
                    status.success(),
                    "daemon exited with non-zero status during clean stop: {status}"
                );
                return Ok(());
            }
            if Instant::now() >= deadline {
                let _ = self.child.kill();
                let _ = self.child.wait();
                bail!("daemon did not exit after stop");
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

impl Drop for DaemonChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if !self.leave_quiesced_on_drop {
            cleanup_quiesced_in_run_dir(&self.run_dir);
        }
        if let Some(p) = &self.socket_path {
            let _ = std::fs::remove_file(p);
        }
    }
}

// ---------------------------------------------------------------------------
// Raw block-device & marker helpers
// ---------------------------------------------------------------------------

/// Invalidate a block device's buffer cache so the next read genuinely reaches
/// the array rather than returning stale page-cache bytes.
pub fn flush_bufs(dev: &Path) -> Result<()> {
    let status = Command::new("blockdev")
        .arg("--flushbufs")
        .arg(dev)
        .status()
        .context("run blockdev --flushbufs")?;
    ensure!(
        status.success(),
        "blockdev --flushbufs failed on {}",
        dev.display()
    );
    Ok(())
}

/// Write `data` at `off` to a raw block device and FLUSH (`sync_all` -> ublk
/// FLUSH -> array flush of data + parity), so the bytes are durable.
pub fn write_marker(dev: &Path, off: u64, data: &[u8]) -> Result<()> {
    let mut f = OpenOptions::new()
        .write(true)
        .open(dev)
        .with_context(|| format!("open {} for marker write", dev.display()))?;
    f.seek(SeekFrom::Start(off)).context("seek")?;
    f.write_all(data).context("write marker")?;
    f.sync_all().context("sync_all (issues FLUSH)")?;
    Ok(())
}

/// Read `len` bytes at `off` from a raw block device or regular file.
pub fn read_dev(dev: &Path, off: u64, len: usize) -> Result<Vec<u8>> {
    let mut f = File::open(dev).with_context(|| format!("open {}", dev.display()))?;
    f.seek(SeekFrom::Start(off)).context("seek")?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).context("read")?;
    Ok(buf)
}

/// Drop the buffer cache on `dev`, then read `len` bytes at `off`.
pub fn read_marker_flushed(dev: &Path, off: u64, len: usize) -> Result<Vec<u8>> {
    flush_bufs(dev)?;
    read_dev(dev, off, len)
}
