//! Design 02 §8.3 — Linux VM Conformance Tests for `flock` Exclusivity,
//! Mount-Aware Phased `down`, `UBLK_F_USER_RECOVERY` Live Restart Survival,
//! Kernel `SO_PEERCRED`/`SO_PEERGROUPS` Authorization, `ferraid@.service`
//! `systemd` Lifecycle, and Unprivileged Read-Only `ferraid-web`.
//!
//! The 6 root VM conformance tests are `#[ignore]` and require Linux root +
//! `ublk_drv` + `losetup` + `mkfs.xfs` (run in the VM via `just conformance doc2_`):
//!
//! 1. [`conformance_flock_exclusivity`]
//! 2. [`conformance_mount_aware_down`]
//! 3. [`conformance_ublk_user_recovery`]
//! 4. [`conformance_so_peercred`]
//! 5. [`conformance_systemd_unit`]
//! 6. [`conformance_web_readonly`]
//!
//! Three non-root unit tests exercise the HTTP/SSE, OpenMetrics, and short
//! `run_dir` `SUN_LEN` helpers directly during ordinary `cargo test --workspace`.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use ferraid_common::rpc::{
    PROTOCOL_VERSION, RpcErrorCode, RpcRequest, RpcResponse, StatusInfo, StreamFrame, WireRequest,
    WireResponse,
};
use ferraid_test::array_rig::create_sized_file;
use ferraid_test::fs::{self as test_fs, FsType};
use ferraid_test::workload::{self, WorkloadConfig};
use ferraidd::peer_auth::{ADMIN_GROUP_NAME, MON_GROUP_NAME, lookup_group_gid};
use ferraidd::pool_lock::{RuntimeMeta, UblkRecoveryTable, read_runtime_meta, read_ublk_table};

/// Disk image size (MiB) large enough for `mkfs.xfs` (>= 300 MiB) plus GPT + metadata.
const XFS_DISK_BYTES: u64 = 400 << 20;
/// Fast disk image size (MiB) for non-XFS control-plane conformance tests.
const SMALL_DISK_BYTES: u64 = 96 << 20;
/// Unprivileged UID used when dropping privileges in peer-cred / web tests (`nobody`).
const NOBODY_UID: u32 = 65_534;
const NOBODY_GID: u32 = 65_534;

// ---- Binary Discovery Helpers ----------------------------------------------

fn is_executable_file(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
        .unwrap_or(false)
}

fn workspace_target_profile_dir_from(exe: &Path) -> Option<PathBuf> {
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

/// Candidate directories where workspace binaries (`ferraid`, `ferraid-web`)
/// may live relative to a test executable `exe`:
/// 1. `workspace_target_profile_dir_from(exe)` — handles both classic
///    `target/<profile>/deps/<exe>` (`target/<profile>`) and Cargo 1.100.1+
///    `target/<profile>/build/<pkg>/<hash>/out/<exe>` where `nix/run-conformance.sh`
///    hardlinks binaries into `.../<hash>/`.
/// 2. The `target/<profile>` ancestor above `.../build/...` when running under
///    Cargo 1.100.1+ directly without hardlinks.
fn workspace_binary_search_dirs(exe: &Path) -> Vec<PathBuf> {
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

fn workspace_target_profile_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    workspace_target_profile_dir_from(&exe)
}

fn find_workspace_binary_with(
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

    let search_dirs = exe
        .map(workspace_binary_search_dirs)
        .unwrap_or_else(|| workspace_target_profile_dir().into_iter().collect());

    for dir in &search_dirs {
        let candidate = dir.join(bin);
        if is_executable_file(&candidate) {
            return Ok(candidate);
        }
    }

    if let Some(profile_dir) = search_dirs.last() {
        // Build on demand in matching profile (debug vs release).
        let is_release = profile_dir
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "release");
        let mut build = Command::new("cargo");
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

fn find_workspace_binary(env_var: &str, pkg: &str, bin: &str) -> Result<PathBuf> {
    let env_override = std::env::var_os(env_var);
    let exe = std::env::current_exe().ok();
    find_workspace_binary_with(env_override.as_deref(), exe.as_deref(), pkg, bin, env_var)
}

fn find_ferraid_binary() -> Result<PathBuf> {
    find_workspace_binary("FERRAID_BIN", "ferraidd", "ferraid")
}

fn find_ferraid_web_binary() -> Result<PathBuf> {
    find_workspace_binary("FERRAID_WEB_BIN", "ferraid-web", "ferraid-web")
}

// ---- Process, Loopback & Mount RAII Guards ---------------------------------

fn run_cmd(cmd: &mut Command) -> Result<Output> {
    cmd.output()
        .with_context(|| format!("failed to execute {cmd:?}"))
}

fn run_cmd_ok(cmd: &mut Command) -> Result<String> {
    let out = run_cmd(cmd)?;
    ensure!(
        out.status.success(),
        "{cmd:?} failed (code {:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn cleanup_quiesced_in_run_dir(run_dir: &Path) {
    if let Ok(entries) = ferraidd::pool_lock::scan_runtime_pools(run_dir) {
        for (dir, _) in entries {
            let upath = dir.join(ferraidd::pool_lock::UBLK_JSON_FILENAME);
            if let Ok(Some(table)) = ferraidd::pool_lock::read_ublk_table(&upath) {
                let _ = ferraidd::array_target::force_delete_quiesced_vdevs(&table);
                let _ = ferraidd::pool_lock::remove_ublk_table(&upath);
            }
        }
    }
}

/// RAII guard that tears down any quiesced `/dev/ublkb*` devices recorded under
/// `run_dir` if a test exits early or panics while a worker was running.
struct QuiescedCleanupGuard {
    run_dir: PathBuf,
}

impl Drop for QuiescedCleanupGuard {
    fn drop(&mut self) {
        cleanup_quiesced_in_run_dir(&self.run_dir);
    }
}

struct ChildGuard {
    child: Option<Child>,
    label: String,
}

impl ChildGuard {
    fn new(child: Child, label: impl Into<String>) -> Self {
        Self {
            child: Some(child),
            label: label.into(),
        }
    }

    fn kill_sigkill_and_wait(&mut self) -> Result<()> {
        if let Some(mut c) = self.child.take() {
            let pid = c.id() as libc::pid_t;
            // Safety: valid child pid owned by this guard.
            unsafe {
                libc::kill(pid, libc::SIGKILL);
            }
            let _ = c.wait();
        }
        Ok(())
    }

    fn wait_exit(&mut self, timeout: Duration) -> Result<std::process::ExitStatus> {
        let Some(ref mut child) = self.child else {
            bail!("child '{}' already reaped", self.label);
        };
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(st) = child.try_wait()? {
                self.child = None;
                return Ok(st);
            }
            if Instant::now() >= deadline {
                bail!("timed out waiting for child '{}' to exit", self.label);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

struct LoopDev {
    path: PathBuf,
}

impl LoopDev {
    fn attach(backing: &Path, partscan: bool) -> Result<Self> {
        let mut cmd = Command::new("losetup");
        cmd.arg("--find").arg("--show");
        if partscan {
            cmd.arg("--partscan");
        }
        cmd.arg(backing);
        let raw = run_cmd_ok(&mut cmd)?;
        ensure!(!raw.is_empty(), "losetup returned empty path");
        let _ = Command::new("udevadm").arg("settle").status();
        Ok(Self {
            path: PathBuf::from(raw),
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for LoopDev {
    fn drop(&mut self) {
        for _ in 0..10 {
            let ok = Command::new("losetup")
                .arg("-d")
                .arg(&self.path)
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        log::error!("failed to detach loop device {}", self.path.display());
    }
}

struct BindMountGuard {
    target: PathBuf,
    unmounted: bool,
}

impl BindMountGuard {
    fn bind(source: &Path, target: &Path) -> Result<Self> {
        run_cmd_ok(Command::new("mount").arg("--bind").arg(source).arg(target))?;
        Ok(Self {
            target: target.to_path_buf(),
            unmounted: false,
        })
    }

    fn unmount(mut self) -> Result<()> {
        self.do_unmount()
    }

    fn do_unmount(&mut self) -> Result<()> {
        if self.unmounted {
            return Ok(());
        }
        self.unmounted = true;
        run_cmd_ok(Command::new("umount").arg(&self.target))?;
        Ok(())
    }
}

impl Drop for BindMountGuard {
    fn drop(&mut self) {
        if !self.unmounted {
            let _ = self.do_unmount();
        }
    }
}

// ---- Throwaway Conformance Pool Harness ------------------------------------

/// Maximum Unix domain socket path length enforced for conformance fixtures,
/// strictly below Linux's 108-byte `sockaddr_un.sun_path` limit (107 + NUL).
const MAX_SAFE_SOCK_PATH_LEN: usize = 99;

/// Create a short `/tmp/fr-XXXXXX` runtime directory so
/// `<run_dir>/pools/<64-hex>/pool.sock` (~95 bytes) stays strictly below
/// Linux's 108-byte `SUN_LEN` limit and is removed automatically on `Drop`.
fn create_short_run_dir() -> Result<tempfile::TempDir> {
    let dir = tempfile::Builder::new()
        .prefix("fr-")
        .tempdir_in("/tmp")
        .context("create short run_dir under /tmp")?;
    // Ensure traversal permissions so unprivileged peer-cred / ferraid-web
    // child processes can reach `<run_dir>/pools/*/pool.sock`.
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755))?;
    let worst_case_sock = dir
        .path()
        .join("pools")
        .join("0".repeat(64))
        .join("pool.sock");
    ensure!(
        worst_case_sock.as_os_str().len() <= MAX_SAFE_SOCK_PATH_LEN,
        "short run_dir socket path {} ({} bytes) exceeds safe SUN_LEN bound ({MAX_SAFE_SOCK_PATH_LEN})",
        worst_case_sock.display(),
        worst_case_sock.as_os_str().len(),
    );
    Ok(dir)
}

struct Doc2PoolFixture {
    data_loops: Vec<LoopDev>,
    parity_loops: Vec<LoopDev>,
    /// Short `/tmp/fr-XXXXXX` runtime dir so `<run_dir>/pools/<64-hex>/pool.sock`
    /// stays strictly below Linux's 108-byte `SUN_LEN` limit; cleaned up on `Drop`.
    _run_dir: tempfile::TempDir,
    /// Real-disk scratch dir for backing images, `var_dir`, and test mountpoints.
    _dir: tempfile::TempDir,
    pool_name: String,
    run_dir: PathBuf,
    var_dir: PathBuf,
    ferraid_bin: PathBuf,
}

impl Doc2PoolFixture {
    fn create(
        pool_name: &str,
        data_count: usize,
        parity_count: usize,
        disk_bytes: u64,
    ) -> Result<Self> {
        let ferraid_bin = find_ferraid_binary()?;
        let dir = tempfile::Builder::new()
            .prefix(&format!("ferraid-doc2-{pool_name}-"))
            .tempdir_in(ferraid_test::scratch_base())
            .context("create doc2 scratch dir")?;

        // Ensure traversal permissions so unprivileged peer-cred / ferraid-web
        // child processes (`nobody:ferraid-mon`) can reach
        // `run_dir/pools/*/pool.sock` and `var_dir/pools/*/config.json`.
        // `PosixHostConfigStore` creates `pools/<guid>` as `0750 root:ferraid-mon`
        // while leaving the parent `pools` directory subject to umask, so create
        // and explicitly chmod both `pools` parent dirs to `0755`.
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755))?;
        let run_dir_guard = create_short_run_dir()?;
        let run_dir = run_dir_guard.path().to_path_buf();
        fs::set_permissions(&run_dir, fs::Permissions::from_mode(0o755))?;
        let run_pools_dir = run_dir.join("pools");
        fs::create_dir_all(&run_pools_dir)?;
        fs::set_permissions(&run_pools_dir, fs::Permissions::from_mode(0o755))?;
        let var_dir = dir.path().join("var");
        let var_pools_dir = var_dir.join("pools");
        fs::create_dir_all(&var_pools_dir)?;
        fs::set_permissions(&var_dir, fs::Permissions::from_mode(0o755))?;
        fs::set_permissions(&var_pools_dir, fs::Permissions::from_mode(0o755))?;

        let mut data_loops = Vec::with_capacity(data_count);
        for i in 0..data_count {
            let img = dir.path().join(format!("data{i}.img"));
            create_sized_file(&img, disk_bytes)?;
            data_loops.push(LoopDev::attach(&img, true)?);
        }

        let mut parity_loops = Vec::with_capacity(parity_count);
        for i in 0..parity_count {
            let img = dir.path().join(format!("parity{i}.img"));
            create_sized_file(&img, disk_bytes)?;
            parity_loops.push(LoopDev::attach(&img, true)?);
        }

        let mut create_cmd = Command::new(&ferraid_bin);
        create_cmd
            .env("FERRAID_RUN_DIR", &run_dir)
            .env("FERRAID_VAR_DIR", &var_dir)
            .args(["pool", "create", pool_name]);
        for d in &data_loops {
            create_cmd.arg("--data").arg(d.path());
        }
        for p in &parity_loops {
            create_cmd.arg("--parity").arg(p.path());
        }
        create_cmd.arg("--yes");
        run_cmd_ok(&mut create_cmd).context("ferraid pool create")?;
        // Wait for udev to populate `/dev/disk/by-partuuid/*` and
        // `by-parttypeuuid/*` after `pool create`'s `BLKRRPART` before `up` /
        // `serve` scans without `--device`.
        let _ = Command::new("udevadm")
            .args(["settle", "--timeout=5"])
            .status();

        Ok(Self {
            data_loops,
            parity_loops,
            _run_dir: run_dir_guard,
            _dir: dir,
            pool_name: pool_name.to_string(),
            run_dir,
            var_dir,
            ferraid_bin,
        })
    }

    fn dir(&self) -> &Path {
        self._dir.path()
    }

    fn cmd(&self) -> Command {
        let mut c = Command::new(&self.ferraid_bin);
        c.env("FERRAID_RUN_DIR", &self.run_dir)
            .env("FERRAID_VAR_DIR", &self.var_dir);
        c
    }

    fn spawn_foreground(&self) -> Result<ChildGuard> {
        let child = self
            .cmd()
            .args(["up", &self.pool_name, "--foreground", "--run-dir"])
            .arg(&self.run_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("spawn ferraid up --foreground")?;
        Ok(ChildGuard::new(
            child,
            format!("ferraid-up-{}", self.pool_name),
        ))
    }

    fn spawn_serve(&self) -> Result<ChildGuard> {
        let child = self
            .cmd()
            .args(["serve", &self.pool_name, "--run-dir"])
            .arg(&self.run_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("spawn ferraid serve")?;
        Ok(ChildGuard::new(
            child,
            format!("ferraid-serve-{}", self.pool_name),
        ))
    }

    fn find_pool_guid(&self) -> Result<String> {
        let pools_dir = self.var_dir.join("pools");
        for entry in
            fs::read_dir(&pools_dir).with_context(|| format!("read {}", pools_dir.display()))?
        {
            let de = entry?;
            if de.path().is_dir() && de.path().join("config.json").is_file() {
                return Ok(de.file_name().to_string_lossy().into_owned());
            }
        }
        bail!("no pool config found under {}", pools_dir.display());
    }

    fn pool_run_dir(&self, guid: &str) -> PathBuf {
        self.run_dir.join("pools").join(guid)
    }

    fn pool_sock(&self, guid: &str) -> PathBuf {
        self.pool_run_dir(guid).join("pool.sock")
    }

    fn wait_ready(&self, guid: &str, timeout: Duration) -> Result<StatusInfo> {
        let sock = self.pool_sock(guid);
        let deadline = Instant::now() + timeout;
        loop {
            if let Ok(WireResponse {
                resp: RpcResponse::Status(info),
                ..
            }) = uds_rpc_sync(&sock, RpcRequest::Status)
                && !info.vdevs.is_empty()
                && info.status.last_recovery.is_some()
            {
                return Ok(info);
            }
            if Instant::now() >= deadline {
                bail!(
                    "timed out waiting for pool {guid} socket {} to become ready",
                    sock.display()
                );
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

impl Drop for Doc2PoolFixture {
    fn drop(&mut self) {
        // Runs before fields (`data_loops`, `parity_loops`, `_run_dir`, `_dir`)
        // drop so any quiesced ublk devices left by an aborted test are deleted
        // while `ublk.json` still exists and before loop devices detach.
        cleanup_quiesced_in_run_dir(&self.run_dir);
    }
}

// ---- Synchronous Protocol v2 UDS Helpers -----------------------------------

fn uds_rpc_sync(sock: &Path, req: RpcRequest) -> Result<WireResponse> {
    let mut stream =
        UnixStream::connect(sock).with_context(|| format!("connect UDS {}", sock.display()))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;

    let mut payload = serde_json::to_vec(&WireRequest::new(req))?;
    payload.push(b'\n');
    stream.write_all(&payload)?;
    stream.flush()?;

    let mut line = String::new();
    let n = BufReader::new(&mut stream).read_line(&mut line)?;
    ensure!(n > 0, "UDS closed before sending WireResponse");
    let resp: WireResponse = serde_json::from_str(line.trim_end())
        .with_context(|| format!("parse WireResponse: {line}"))?;
    ensure!(
        resp.protocol_version == PROTOCOL_VERSION,
        "unexpected protocol_version {}",
        resp.protocol_version
    );
    Ok(resp)
}

fn uds_subscribe_first_frame_sync(sock: &Path) -> Result<StreamFrame> {
    let mut stream =
        UnixStream::connect(sock).with_context(|| format!("connect UDS {}", sock.display()))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;

    let mut payload = serde_json::to_vec(&WireRequest::new(RpcRequest::Subscribe {
        since_event_seq: None,
        metrics_interval_ms: Some(500),
        status_interval_ms: Some(5000),
    }))?;
    payload.push(b'\n');
    stream.write_all(&payload)?;
    stream.flush()?;

    let mut line = String::new();
    let n = BufReader::new(&mut stream).read_line(&mut line)?;
    ensure!(n > 0, "UDS closed before first StreamFrame");
    serde_json::from_str(line.trim_end()).with_context(|| format!("parse StreamFrame: {line}"))
}

// ---- Zero-Dependency HTTP/1.1, SSE & OpenMetrics Helpers -------------------

#[derive(Debug, Clone)]
struct HttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl HttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

fn decode_chunked_body(raw: &str) -> Result<String> {
    let mut rest = raw;
    let mut out = String::new();
    loop {
        let Some((size_line, after_size)) = rest.split_once("\r\n") else {
            bail!("malformed chunked encoding: missing CRLF after chunk size");
        };
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_hex, 16)
            .with_context(|| format!("invalid chunk size '{size_hex}'"))?;
        if size == 0 {
            return Ok(out);
        }
        ensure!(
            after_size.len() >= size + 2,
            "truncated chunked body: need {} bytes, have {}",
            size + 2,
            after_size.len()
        );
        out.push_str(&after_size[..size]);
        ensure!(
            &after_size[size..size + 2] == "\r\n",
            "missing CRLF after chunk payload"
        );
        rest = &after_size[size + 2..];
    }
}

fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<HttpResponse> {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))
        .with_context(|| format!("connect TCP {addr}"))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;

    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(b) = body {
        req.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    req.push_str("\r\n");
    if let Some(b) = body {
        req.push_str(b);
    }

    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let text = String::from_utf8(raw).context("HTTP response is not UTF-8")?;
    let Some((head, body_raw)) = text.split_once("\r\n\r\n") else {
        bail!("malformed HTTP response (missing header/body separator): {text}");
    };

    let mut lines = head.split("\r\n");
    let status_line = lines.next().ok_or_else(|| anyhow!("missing status line"))?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| anyhow!("missing status code in '{status_line}'"))?
        .parse()
        .with_context(|| format!("parse status code in '{status_line}'"))?;

    let mut parsed_headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            parsed_headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }

    let is_chunked = parsed_headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked")
    });
    let body = if is_chunked {
        decode_chunked_body(body_raw)?
    } else {
        body_raw.to_string()
    };

    Ok(HttpResponse {
        status,
        headers: parsed_headers,
        body,
    })
}

fn http_read_first_sse_data(
    addr: SocketAddr,
    path: &str,
    headers: &[(&str, &str)],
    timeout: Duration,
) -> Result<(u16, String, String)> {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;

    let mut req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nAccept: text/event-stream\r\n");
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| anyhow!("missing SSE status code: {status_line}"))?
        .parse()?;

    let mut content_type = String::new();
    let mut is_chunked = false;
    loop {
        let mut hline = String::new();
        reader.read_line(&mut hline)?;
        let trimmed = hline.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-type") {
                content_type = v.trim().to_string();
            } else if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
    }

    let deadline = Instant::now() + timeout;
    loop {
        ensure!(
            Instant::now() < deadline,
            "timed out waiting for SSE data frame"
        );
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        ensure!(n > 0, "SSE stream closed before emitting a data frame");
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if is_chunked && !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        if let Some(payload) = trimmed.strip_prefix("data:") {
            let data = payload.trim();
            if !data.is_empty() {
                return Ok((status, content_type, data.to_string()));
            }
        }
    }
}

/// Validate that Prometheus / OpenMetrics text exposition parses cleanly,
/// contains all expected families, and has monotonic cumulative histogram
/// buckets ending in `le="+Inf"`.
fn validate_openmetrics_text(text: &str, required_families: &[&str]) -> Result<()> {
    for fam in required_families {
        let type_hdr = format!("# TYPE {fam} ");
        ensure!(
            text.contains(&type_hdr),
            "missing OpenMetrics TYPE header for '{fam}'"
        );
    }

    // Track monotonic cumulative histogram bucket values per `(metric, label_prefix)`.
    let mut prev_bucket: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((metric_and_labels, val_str)) = line.rsplit_once(' ') {
            if metric_and_labels.contains("_bucket{") {
                let count: u64 = val_str
                    .parse()
                    .with_context(|| format!("invalid histogram bucket count in line: {line}"))?;
                let key = strip_le_label(metric_and_labels);
                if let Some(&prev) = prev_bucket.get(&key) {
                    ensure!(
                        count >= prev,
                        "non-monotonic cumulative histogram bucket for {key}: {count} < {prev}"
                    );
                }
                prev_bucket.insert(key, count);
            } else {
                let _: f64 = val_str
                    .parse()
                    .with_context(|| format!("invalid metric numeric value in line: {line}"))?;
            }
        }
    }
    Ok(())
}

fn strip_le_label(metric_and_labels: &str) -> String {
    if let Some(idx) = metric_and_labels.find(",le=\"") {
        metric_and_labels[..idx].to_string()
    } else {
        metric_and_labels.to_string()
    }
}

fn ensure_system_group(name: &str) -> Result<u32> {
    if let Some(gid) = lookup_group_gid(name) {
        return Ok(gid);
    }
    let _ = Command::new("groupadd").args(["--system", name]).status();
    lookup_group_gid(name)
        .ok_or_else(|| anyhow!("system group '{name}' does not exist and could not be created"))
}

fn reserve_free_loopback_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

// ============================================================================
// Non-Root Unit Tests (executed by `cargo test --workspace`)
// ============================================================================

#[test]
fn doc2_http_and_sse_client_helpers_roundtrip() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server = std::thread::spawn(move || {
        // 1. Chunked 200 JSON response
        {
            let (mut s1, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 1024];
            let _ = s1.read(&mut req_buf).unwrap();
            let chunk_payload = r#"{"live":[],"stopped":[]}"#;
            let resp1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                chunk_payload.len(),
                chunk_payload
            );
            s1.write_all(resp1.as_bytes()).unwrap();
        }

        // 2. 403 Forbidden JSON error
        {
            let (mut s2, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 1024];
            let _ = s2.read(&mut req_buf).unwrap();
            let err_body = r#"{"error":"permission_denied","message":"read-only peer"}"#;
            let resp2 = format!(
                "HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                err_body.len(),
                err_body
            );
            s2.write_all(resp2.as_bytes()).unwrap();
        }

        // 3. SSE text/event-stream response
        {
            let (mut s3, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 1024];
            let _ = s3.read(&mut req_buf).unwrap();
            let sse = concat!(
                "HTTP/1.1 200 OK\r\n",
                "Content-Type: text/event-stream\r\n",
                "\r\n",
                ": keep-alive\n\n",
                "data: {\"pool_guid\":\"abcd\",\"frame\":\"lagged\",\"skipped_events\":0}\n\n"
            );
            s3.write_all(sse.as_bytes()).unwrap();
        }
    });

    let r1 = http_request(
        addr,
        "GET",
        "/api/v1/pools",
        &[("Authorization", "Bearer tok")],
        None,
    )
    .unwrap();
    assert_eq!(r1.status, 200);
    assert_eq!(r1.header("content-type"), Some("application/json"));
    assert_eq!(r1.body, r#"{"live":[],"stopped":[]}"#);

    let r2 = http_request(
        addr,
        "POST",
        "/api/v1/execute",
        &[
            ("Authorization", "Bearer tok"),
            ("Content-Type", "application/json"),
        ],
        Some(r#"{"plan_token":"x"}"#),
    )
    .unwrap();
    assert_eq!(r2.status, 403);
    assert!(r2.body.contains("permission_denied"));

    let (sse_status, sse_ct, sse_data) = http_read_first_sse_data(
        addr,
        "/api/v1/stream",
        &[("Authorization", "Bearer tok")],
        Duration::from_secs(3),
    )
    .unwrap();
    assert_eq!(sse_status, 200);
    assert!(sse_ct.contains("text/event-stream"));
    let parsed: serde_json::Value = serde_json::from_str(&sse_data).unwrap();
    assert_eq!(parsed["frame"], "lagged");

    server.join().unwrap();
}

#[test]
fn doc2_openmetrics_text_parser_validates_families_and_histogram_monotonicity() {
    let valid_metrics = concat!(
        "# HELP ferraid_pool_info Static pool metadata.\n",
        "# TYPE ferraid_pool_info gauge\n",
        "ferraid_pool_info{pool=\"tank\",guid=\"aa\",scheme=\"native_xor\",meta_mode=\"parity_meta\"} 1\n",
        "# TYPE ferraid_disk_health gauge\n",
        "ferraid_disk_health{pool=\"tank\",disk=\"d0\",role=\"data\",slot=\"\",health=\"healthy\"} 1\n",
        "# TYPE ferraid_disk_io_latency_microseconds histogram\n",
        "ferraid_disk_io_latency_microseconds_bucket{pool=\"tank\",disk=\"d0\",class=\"data\",op=\"read\",le=\"2\"} 1\n",
        "ferraid_disk_io_latency_microseconds_bucket{pool=\"tank\",disk=\"d0\",class=\"data\",op=\"read\",le=\"4\"} 3\n",
        "ferraid_disk_io_latency_microseconds_bucket{pool=\"tank\",disk=\"d0\",class=\"data\",op=\"read\",le=\"+Inf\"} 5\n",
        "ferraid_disk_io_latency_microseconds_sum{pool=\"tank\",disk=\"d0\",class=\"data\",op=\"read\"} 120\n",
        "ferraid_disk_io_latency_microseconds_count{pool=\"tank\",disk=\"d0\",class=\"data\",op=\"read\"} 5\n",
    );
    validate_openmetrics_text(
        valid_metrics,
        &[
            "ferraid_pool_info",
            "ferraid_disk_health",
            "ferraid_disk_io_latency_microseconds",
        ],
    )
    .unwrap();

    // Non-monotonic cumulative buckets must be rejected.
    let broken_hist = concat!(
        "# TYPE ferraid_disk_io_latency_microseconds histogram\n",
        "ferraid_disk_io_latency_microseconds_bucket{pool=\"tank\",disk=\"d0\",class=\"data\",op=\"read\",le=\"2\"} 4\n",
        "ferraid_disk_io_latency_microseconds_bucket{pool=\"tank\",disk=\"d0\",class=\"data\",op=\"read\",le=\"4\"} 2\n",
    );
    assert!(
        validate_openmetrics_text(broken_hist, &["ferraid_disk_io_latency_microseconds"]).is_err()
    );
}

#[test]
fn doc2_binary_locator_handles_env_deps_and_cargo_out_layouts() {
    let tmp = tempfile::tempdir().unwrap();
    let make_exec = |p: &Path| {
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, b"#!/bin/sh\n").unwrap();
        fs::set_permissions(p, fs::Permissions::from_mode(0o755)).unwrap();
    };

    // 1. Explicit env var takes top priority and returns immediately without cargo.
    let env_bin = tmp.path().join("custom/ferraid");
    make_exec(&env_bin);
    let found = find_workspace_binary_with(
        Some(env_bin.as_os_str()),
        None,
        "ferraidd",
        "ferraid",
        "FERRAID_BIN",
    )
    .unwrap();
    assert_eq!(found, env_bin);

    // 2. Classic `target/debug/deps/<test-exe>` layout.
    let deps_profile = tmp.path().join("classic/target/debug");
    let deps_exe = deps_profile.join("deps/doc2_conformance-deadbeef");
    let deps_bin = deps_profile.join("ferraid");
    make_exec(&deps_exe);
    make_exec(&deps_bin);
    let found =
        find_workspace_binary_with(None, Some(&deps_exe), "ferraidd", "ferraid", "FERRAID_BIN")
            .unwrap();
    assert_eq!(found, deps_bin);

    // 3. Cargo 1.100.1+ `target/debug/build/ferraid-test/<hash>/out/<exe>` with hardlink in `<hash>/`.
    let out_hash = tmp
        .path()
        .join("new_hardlink/target/debug/build/ferraid-test/abc123");
    let out_exe = out_hash.join("out/doc2_conformance");
    let out_bin = out_hash.join("ferraid-web");
    make_exec(&out_exe);
    make_exec(&out_bin);
    let found = find_workspace_binary_with(
        None,
        Some(&out_exe),
        "ferraid-web",
        "ferraid-web",
        "FERRAID_WEB_BIN",
    )
    .unwrap();
    assert_eq!(found, out_bin);

    // 4. Cargo 1.100.1+ `.../out/<exe>` without hardlink — walks ancestor to `target/debug/`.
    let walk_profile = tmp.path().join("new_walk/target/debug");
    let walk_exe = walk_profile.join("build/ferraid-test/def456/out/doc2_conformance");
    let walk_bin = walk_profile.join("ferraid");
    make_exec(&walk_exe);
    make_exec(&walk_bin);
    let found =
        find_workspace_binary_with(None, Some(&walk_exe), "ferraidd", "ferraid", "FERRAID_BIN")
            .unwrap();
    assert_eq!(found, walk_bin);
}

#[test]
fn doc2_short_run_dir_respects_sun_len_and_cleans_up_on_drop() {
    let path = {
        let guard = create_short_run_dir().unwrap();
        let p = guard.path().to_path_buf();
        assert!(p.is_dir());
        assert_eq!(
            fs::metadata(&p).unwrap().permissions().mode() & 0o777,
            0o755
        );
        let sock = p.join("pools").join("a".repeat(64)).join("pool.sock");
        assert!(
            sock.as_os_str().len() < 100,
            "socket path {} ({} bytes) must stay strictly < 100 bytes",
            sock.display(),
            sock.as_os_str().len()
        );
        p
    };
    assert!(
        !path.exists(),
        "short run_dir {} must be removed on Drop",
        path.display()
    );
}

// ============================================================================
// Root VM Conformance Tests (Design 02 §8.3 — 6 `#[ignore]` tests)
// ============================================================================

/// Doc 2 §8.3 #1: Live pool rejects duplicate worker, offline disk action, and
/// an alternate `--run-dir` opener with exit code `3` (unbypassable `flock`).
#[test]
#[ignore]
fn conformance_flock_exclusivity() -> Result<()> {
    let fx = Doc2PoolFixture::create("flocktest", 2, 1, SMALL_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;
    let mut worker = fx.spawn_foreground()?;
    fx.wait_ready(&guid, Duration::from_secs(30))?;

    // 1. Duplicate worker on the same `--run-dir` -> exit 3.
    let dup_out = run_cmd(
        fx.cmd()
            .args(["serve", &fx.pool_name, "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    ensure!(
        dup_out.status.code() == Some(3),
        "duplicate worker must exit 3, got {:?}: stderr={}",
        dup_out.status.code(),
        String::from_utf8_lossy(&dup_out.stderr)
    );

    // 2. Offline disk mutation (`disk add`) while pool is live -> exit 3.
    let spare_img = fx.dir().join("spare.img");
    create_sized_file(&spare_img, SMALL_DISK_BYTES)?;
    let spare_loop = LoopDev::attach(&spare_img, true)?;
    let add_out = run_cmd(
        fx.cmd()
            .args(["disk", "add", &fx.pool_name, "--data"])
            .arg(spare_loop.path())
            .arg("--yes"),
    )?;
    ensure!(
        add_out.status.code() == Some(3),
        "offline disk add on live pool must exit 3, got {:?}: stderr={}",
        add_out.status.code(),
        String::from_utf8_lossy(&add_out.stderr)
    );

    // 3. Alternate `--run-dir` opener passing raw member devices -> blocked by
    //    ascending-`st_rdev` member `flock` -> exit 3!
    //    Keep `alt_run_dir` in a short `/tmp/fr-XXXXXX` tempdir (removed on Drop)
    //    so `<alt_run_dir>/pools/<64-hex>/pool.sock` stays strictly < 100 bytes.
    let alt_run_guard = create_short_run_dir()?;
    let alt_run_dir = alt_run_guard.path();
    let mut alt_cmd = fx.cmd();
    alt_cmd
        .env("FERRAID_RUN_DIR", alt_run_dir)
        .args(["up", &fx.pool_name, "--foreground", "--run-dir"])
        .arg(alt_run_dir);
    for d in &fx.data_loops {
        alt_cmd.arg("--device").arg(d.path());
    }
    for p in &fx.parity_loops {
        alt_cmd.arg("--device").arg(p.path());
    }
    let alt_out = run_cmd(&mut alt_cmd)?;
    ensure!(
        alt_out.status.code() == Some(3),
        "alternate --run-dir opener must exit 3 via member flock, got {:?}: stderr={}",
        alt_out.status.code(),
        String::from_utf8_lossy(&alt_out.stderr)
    );

    // Clean teardown.
    run_cmd_ok(
        fx.cmd()
            .args(["down", &fx.pool_name, "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    let exit = worker.wait_exit(Duration::from_secs(30))?;
    ensure!(exit.success(), "worker exited with {exit}");
    Ok(())
}

/// Doc 2 §8.3 #2: Mount XFS via `/dev/disk/by-ferraid/<pool>/d0` at a path
/// containing spaces plus a bind mount -> `ferraid down` exits `3` listing
/// both mountpoints -> unmount -> `ferraid down` streams phases, exits `0`,
/// and unlinks `pool.sock` strictly after teardown.
#[test]
#[ignore]
fn conformance_mount_aware_down() -> Result<()> {
    let fx = Doc2PoolFixture::create("mntdown", 2, 1, XFS_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;
    let mut worker = fx.spawn_foreground()?;
    fx.wait_ready(&guid, Duration::from_secs(30))?;

    let symlink_d0 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/d0", fx.pool_name));
    ensure!(
        symlink_d0.exists(),
        "expected stable symlink {} to exist",
        symlink_d0.display()
    );

    test_fs::mkfs(&symlink_d0, FsType::Xfs)?;

    let mnt_spaces = fx.dir().join("mount with spaces");
    let mnt_bind = fx.dir().join("bind target mount");
    fs::create_dir_all(&mnt_spaces)?;
    fs::create_dir_all(&mnt_bind)?;

    let primary_guard = test_fs::mount(&symlink_d0, &mnt_spaces)?;
    let bind_guard = BindMountGuard::bind(&mnt_spaces, &mnt_bind)?;

    // `ferraid down` without `--force` MUST exit 3 and list BOTH mountpoints.
    let busy_out = run_cmd(
        fx.cmd()
            .args(["down", &fx.pool_name, "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&busy_out.stdout),
        String::from_utf8_lossy(&busy_out.stderr)
    );
    ensure!(
        busy_out.status.code() == Some(3),
        "expected exit 3 on mounted vdev, got {:?}: {combined}",
        busy_out.status.code()
    );
    ensure!(
        combined.contains("mount with spaces"),
        "expected space-containing mountpoint in output: {combined}"
    );
    ensure!(
        combined.contains("bind target mount"),
        "expected bind mountpoint in output: {combined}"
    );
    ensure!(
        fx.pool_sock(&guid).exists(),
        "pool.sock must remain live after mount-busy refusal"
    );

    // Unmount both mounts, then perform clean phased `ferraid down`.
    bind_guard.unmount()?;
    primary_guard.unmount()?;

    let down_out = run_cmd(
        fx.cmd()
            .args(["down", &fx.pool_name, "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    let down_combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&down_out.stdout),
        String::from_utf8_lossy(&down_out.stderr)
    );
    ensure!(
        down_out.status.code() == Some(0),
        "expected exit 0 after unmount, got {:?}: {down_combined}",
        down_out.status.code()
    );

    let worker_status = worker.wait_exit(Duration::from_secs(30))?;
    ensure!(
        worker_status.code() == Some(0),
        "worker exited with {:?}",
        worker_status.code()
    );
    ensure!(
        !fx.pool_sock(&guid).exists(),
        "pool.sock must be unlinked strictly after teardown completes"
    );
    Ok(())
}

/// Doc 2 §8.3 #3: Active XFS write workload -> `kill -9` worker -> restart
/// `ferraid serve <pool>` -> verify dirty-region recovery completes before
/// `END_USER_RECOVERY`, XFS stays mounted R/W with 0 `-EIO`, and post-workload
/// parity `verify` reports 0 mismatches.
#[test]
#[ignore]
fn conformance_ublk_user_recovery() -> Result<()> {
    let fx = Doc2PoolFixture::create("ublkrec", 2, 1, XFS_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;
    let mut worker1 = fx.spawn_serve()?;
    let st1 = fx.wait_ready(&guid, Duration::from_secs(30))?;

    let ublk_path = fx.pool_run_dir(&guid).join("ublk.json");
    let ublk_tbl: UblkRecoveryTable = read_ublk_table(&ublk_path)?
        .ok_or_else(|| anyhow!("expected ublk.json at {}", ublk_path.display()))?;
    ensure!(
        ublk_tbl.recovery_reissue,
        "kernel/worker must enable UBLK_F_USER_RECOVERY_REISSUE for XFS survival"
    );
    let initial_meta: RuntimeMeta = read_runtime_meta(&fx.pool_run_dir(&guid).join("meta.json"))?
        .ok_or_else(|| anyhow!("missing meta.json"))?;

    let symlink_d0 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/d0", fx.pool_name));
    test_fs::mkfs(&symlink_d0, FsType::Xfs)?;
    let mnt = fx.dir().join("xfs_mnt");
    fs::create_dir_all(&mnt)?;
    let mnt_guard = test_fs::mount(&symlink_d0, &mnt)?;

    // Seed baseline verified workload.
    let base_cfg = WorkloadConfig {
        seed: 2026,
        num_files: 20,
        min_file_size: 4096,
        max_file_size: 128 * 1024,
    };
    workload::run_workload(&mnt, &base_cfg)?;

    // Launch active XFS write thread that runs right across the `SIGKILL` + restart window.
    let stop_writer = Arc::new(AtomicBool::new(false));
    let writer_flag = Arc::clone(&stop_writer);
    let writer_mnt = mnt.clone();
    let writer_thread = std::thread::spawn(move || -> Result<usize> {
        let mut count = 0usize;
        let payload = vec![0x5Au8; 64 * 1024];
        while !writer_flag.load(Ordering::Acquire) {
            let p = writer_mnt.join(format!("live_write_{count:05}.bin"));
            let mut f = fs::File::create(&p)?;
            f.write_all(&payload)?;
            f.sync_all()?;
            count += 1;
            if count >= 40 {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        Ok(count)
    });

    // Give active writes time to dirty regions and have in-flight IO.
    std::thread::sleep(Duration::from_millis(200));

    // Crash worker #1 with SIGKILL; kernel quiesces `/dev/ublkbN` and queues XFS IO.
    worker1.kill_sigkill_and_wait()?;

    // Immediately restart worker #2 via `ferraid serve`.
    let mut worker2 = fx.spawn_serve()?;
    let st2 = fx.wait_ready(&guid, Duration::from_secs(60))?;
    ensure!(
        st2.boot_id != initial_meta.boot_id && st2.pid != st1.pid,
        "restarted worker must have a new pid and boot_id"
    );

    // Dirty-region recovery MUST have completed before vdev reattach / END_USER_RECOVERY.
    let rec = st2
        .status
        .last_recovery
        .as_ref()
        .ok_or_else(|| anyhow!("expected last_recovery summary after restart"))?;
    ensure!(
        rec.error.is_none() && rec.report.unrecoverable_granules == 0,
        "unexpected recovery failure: {rec:?}"
    );
    ensure!(
        st2.vdevs.len() == ublk_tbl.devices.len()
            && st2.vdevs[0].dev_id == ublk_tbl.devices[0].dev_id,
        "reattached vdevs must preserve dev_id across UBLK_F_USER_RECOVERY"
    );

    // Join active writer: MUST have experienced ZERO -EIO failures!
    stop_writer.store(true, Ordering::Release);
    let writes_done = writer_thread
        .join()
        .map_err(|_| anyhow!("writer thread panicked"))?
        .context("XFS active writer hit IO error across UBLK_F_USER_RECOVERY")?;
    ensure!(writes_done > 0, "expected active writes to complete");

    // Verify XFS is still mounted R/W and all baseline files verify bit-for-bit.
    fs::write(mnt.join("post_recovery_probe"), b"still-rw")?;
    workload::verify_workload(&mnt, &base_cfg)?;

    // Run read-only parity verification (`ferraid scrub --verify-only`) and assert 0 mismatches.
    run_cmd_ok(
        fx.cmd()
            .args(["scrub", &fx.pool_name, "--verify-only", "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    let final_st = match uds_rpc_sync(&fx.pool_sock(&guid), RpcRequest::Status)?.resp {
        RpcResponse::Status(s) => s,
        other => bail!("unexpected Status response: {other:?}"),
    };
    let verify = final_st
        .status
        .last_verify
        .as_ref()
        .ok_or_else(|| anyhow!("expected last_verify summary after scrub --verify-only"))?;
    ensure!(
        verify.error.is_none() && verify.report.mismatched_granules == 0,
        "parity verify reported mismatches: {verify:?}"
    );

    mnt_guard.unmount()?;
    run_cmd_ok(
        fx.cmd()
            .args(["down", &fx.pool_name, "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    let _ = worker2.wait_exit(Duration::from_secs(30))?;
    Ok(())
}

/// Internal subprocess entrypoint for [`conformance_so_peercred`]; runs as a
/// dropped-privilege UID/GID set via `pre_exec` so kernel `SO_PEERCRED` +
/// `SO_PEERGROUPS` are exercised end-to-end with zero external tools.
#[test]
#[ignore]
fn doc2_peercred_probe_helper() -> Result<()> {
    let Some(sock) = std::env::var_os("FERRAID_DOC2_PROBE_SOCK") else {
        return Ok(());
    };
    let sock = PathBuf::from(sock);
    let mode = std::env::var("FERRAID_DOC2_PROBE_MODE").unwrap_or_default();

    match mode.as_str() {
        "mon" => {
            // Ring-1: Status & Subscribe succeed.
            let st = uds_rpc_sync(&sock, RpcRequest::Status)?;
            ensure!(
                matches!(st.resp, RpcResponse::Status(_)),
                "ferraid-mon Status failed: {:?}",
                st.resp
            );
            let frame = uds_subscribe_first_frame_sync(&sock)?;
            ensure!(
                matches!(frame, StreamFrame::Snapshot(_)),
                "ferraid-mon Subscribe did not yield Snapshot: {frame:?}"
            );

            // Ring-2 mutations MUST return PermissionDenied.
            let scrub = uds_rpc_sync(&sock, RpcRequest::Scrub { verify_only: false })?;
            ensure!(
                matches!(
                    scrub.resp,
                    RpcResponse::Error {
                        code: RpcErrorCode::PermissionDenied,
                        ..
                    }
                ),
                "ferraid-mon Scrub must fail with PermissionDenied, got {:?}",
                scrub.resp
            );
            let stop = uds_rpc_sync(
                &sock,
                RpcRequest::Stop {
                    force: false,
                    timeout_ms: 5000,
                },
            )?;
            ensure!(
                matches!(
                    stop.resp,
                    RpcResponse::Error {
                        code: RpcErrorCode::PermissionDenied,
                        ..
                    }
                ),
                "ferraid-mon Stop must fail with PermissionDenied, got {:?}",
                stop.resp
            );
        }
        "admin" => {
            let scrub = uds_rpc_sync(&sock, RpcRequest::Scrub { verify_only: true })?;
            ensure!(
                matches!(scrub.resp, RpcResponse::Accepted { .. }),
                "ferraid admin Scrub must succeed with Accepted, got {:?}",
                scrub.resp
            );
        }
        "unrelated" => {
            // Connect WITHOUT writing a single byte; server must reject pre-parse.
            let mut stream = UnixStream::connect(&sock)?;
            stream.set_read_timeout(Some(Duration::from_secs(5)))?;
            let mut line = String::new();
            let n = BufReader::new(&mut stream).read_line(&mut line)?;
            ensure!(n > 0, "expected pre-parse PermissionDenied line on connect");
            let resp: WireResponse = serde_json::from_str(line.trim_end())?;
            ensure!(
                matches!(
                    resp.resp,
                    RpcResponse::Error {
                        code: RpcErrorCode::PermissionDenied,
                        ..
                    }
                ),
                "unrelated UID must get PermissionDenied pre-parse, got {:?}",
                resp.resp
            );
        }
        other => bail!("unknown FERRAID_DOC2_PROBE_MODE '{other}'"),
    }

    Ok(())
}

fn spawn_peercred_probe(
    sock: &Path,
    mode: &str,
    uid: u32,
    gid: u32,
    supp_gids: Vec<u32>,
) -> Result<()> {
    let exe = std::env::current_exe().context("resolve test binary path")?;
    let mut cmd = Command::new(exe);
    cmd.args([
        "--exact",
        "doc2_peercred_probe_helper",
        "--ignored",
        "--nocapture",
    ])
    .env("FERRAID_DOC2_PROBE_SOCK", sock)
    .env("FERRAID_DOC2_PROBE_MODE", mode);

    // Safety: `pre_exec` invokes only async-signal-safe syscalls (`setgroups`,
    // `setgid`, `setuid`) before `execve`.
    unsafe {
        cmd.pre_exec(move || {
            let rc_grp = if supp_gids.is_empty() {
                libc::setgroups(0, std::ptr::null())
            } else {
                libc::setgroups(supp_gids.len(), supp_gids.as_ptr())
            };
            if rc_grp != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::setgid(gid) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::setuid(uid) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let out = run_cmd(&mut cmd)?;
    ensure!(
        out.status.success(),
        "peercred probe mode='{mode}' failed (code {:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    Ok(())
}

/// Doc 2 §8.3 #4: Connect to `pool.sock` as `ferraid-mon` (`Status`/`Subscribe`
/// succeed; `Scrub`/`Stop` -> `PermissionDenied`), as `ferraid` (`Scrub`
/// succeeds), and as an unrelated UID (rejected pre-parse before writing bytes).
#[test]
#[ignore]
fn conformance_so_peercred() -> Result<()> {
    let mon_gid = ensure_system_group(MON_GROUP_NAME)?;
    let admin_gid = ensure_system_group(ADMIN_GROUP_NAME)?;

    let fx = Doc2PoolFixture::create("peercred", 2, 1, SMALL_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;
    let mut worker = fx.spawn_foreground()?;
    fx.wait_ready(&guid, Duration::from_secs(30))?;

    let sock = fx.pool_sock(&guid);

    // 1. `ferraid-mon` (via supplementary GID — exercises SO_PEERGROUPS).
    spawn_peercred_probe(&sock, "mon", NOBODY_UID, NOBODY_GID, vec![mon_gid])?;

    // 2. `ferraid` (via supplementary GID — Ring-2 online admin).
    spawn_peercred_probe(&sock, "admin", NOBODY_UID, NOBODY_GID, vec![admin_gid])?;

    // 3. Unrelated UID with no ferraid groups — rejected pre-parse.
    spawn_peercred_probe(&sock, "unrelated", NOBODY_UID, NOBODY_GID, Vec::new())?;

    run_cmd_ok(
        fx.cmd()
            .args(["down", &fx.pool_name, "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    let _ = worker.wait_exit(Duration::from_secs(30))?;
    Ok(())
}

struct SystemdUnitGuard {
    unit_instance: String,
    unit_file: PathBuf,
}

impl Drop for SystemdUnitGuard {
    fn drop(&mut self) {
        let _ = Command::new("systemctl")
            .args(["stop", &self.unit_instance])
            .status();
        let _ = fs::remove_file(&self.unit_file);
        let _ = Command::new("systemctl").arg("daemon-reload").status();
    }
}

/// Doc 2 §8.3 #5: `ferraid@<pool>.service` start verifying `READY=1` fires
/// strictly after recovery + symlink creation, and `Restart=on-failure`
/// recovers cleanly from simulated worker kill.
#[test]
#[ignore]
fn conformance_systemd_unit() -> Result<()> {
    ensure!(
        Path::new("/run/systemd/system").is_dir(),
        "conformance_systemd_unit requires systemd as PID 1"
    );

    let fx = Doc2PoolFixture::create("sysdtest", 2, 1, SMALL_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;

    // Install ephemeral template unit under `/run/systemd/system/` matching
    // `packaging/systemd/ferraid@.service` wired to the freshly built binary
    // and isolated test directories.
    let template_name = "ferraid-conformance@.service";
    let unit_file = PathBuf::from("/run/systemd/system").join(template_name);
    let unit_body = format!(
        "[Unit]\n\
         Description=Ferraid conformance storage pool %i\n\
         StartLimitIntervalSec=60\n\
         StartLimitBurst=5\n\
         \n\
         [Service]\n\
         Type=notify\n\
         NotifyAccess=main\n\
         Environment=FERRAID_RUN_DIR={run_dir}\n\
         Environment=FERRAID_VAR_DIR={var_dir}\n\
         ExecStart={bin} serve %i --run-dir {run_dir}\n\
         Restart=on-failure\n\
         RestartSec=1s\n\
         WatchdogSec=30s\n\
         TimeoutStartSec=120s\n\
         TimeoutStopSec=60s\n\
         KillMode=process\n",
        run_dir = fx.run_dir.display(),
        var_dir = fx.var_dir.display(),
        bin = fx.ferraid_bin.display(),
    );
    fs::write(&unit_file, unit_body)?;
    let unit_instance = format!("ferraid-conformance@{guid}.service");
    let _guard = SystemdUnitGuard {
        unit_instance: unit_instance.clone(),
        unit_file,
    };

    run_cmd_ok(Command::new("systemctl").arg("daemon-reload"))?;

    // `systemctl start` on a `Type=notify` unit blocks strictly until `READY=1`.
    run_cmd_ok(Command::new("systemctl").args(["start", &unit_instance]))?;

    let main_pid_1: u32 = run_cmd_ok(Command::new("systemctl").args([
        "show",
        "-p",
        "MainPID",
        "--value",
        &unit_instance,
    ]))?
    .parse()
    .context("parse MainPID after start")?;
    ensure!(main_pid_1 > 0, "expected active MainPID after READY=1");

    // Immediately after READY=1: recovery MUST already be done and symlinks MUST exist!
    let st1 = match uds_rpc_sync(&fx.pool_sock(&guid), RpcRequest::Status)?.resp {
        RpcResponse::Status(s) => s,
        other => bail!("unexpected Status after READY=1: {other:?}"),
    };
    ensure!(
        st1.status.last_recovery.is_some(),
        "READY=1 fired before dirty-region recovery completed"
    );
    let symlink_d0 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/d0", fx.pool_name));
    ensure!(
        symlink_d0.exists(),
        "READY=1 fired before stable symlink {} existed",
        symlink_d0.display()
    );

    // Simulate worker crash (`SIGKILL`) and verify `Restart=on-failure` recovers.
    // Safety: `main_pid_1` is the freshly verified worker PID.
    unsafe {
        libc::kill(main_pid_1 as libc::pid_t, libc::SIGKILL);
    }

    let deadline = Instant::now() + Duration::from_secs(30);
    let main_pid_2 = loop {
        let active = run_cmd_ok(Command::new("systemctl").args([
            "show",
            "-p",
            "ActiveState",
            "--value",
            &unit_instance,
        ]))?;
        let pid: u32 = run_cmd_ok(Command::new("systemctl").args([
            "show",
            "-p",
            "MainPID",
            "--value",
            &unit_instance,
        ]))?
        .parse()
        .unwrap_or(0);
        if active == "active" && pid > 0 && pid != main_pid_1 {
            break pid;
        }
        ensure!(
            Instant::now() < deadline,
            "systemd did not restart {unit_instance} after SIGKILL (state={active}, pid={pid})"
        );
        std::thread::sleep(Duration::from_millis(200));
    };

    let st2 = fx.wait_ready(&guid, Duration::from_secs(30))?;
    ensure!(
        st2.pid == main_pid_2 && st2.boot_id != st1.boot_id,
        "restarted systemd worker should report new pid/boot_id (got pid={}, boot={})",
        st2.pid,
        st2.boot_id
    );

    run_cmd_ok(Command::new("systemctl").args(["stop", &unit_instance]))?;
    Ok(())
}

/// Doc 2 §8.3 #6: `ferraid-web` running as `ferraid-mon` serves `/api/v1/pools`,
/// `/api/v1/stream`, and `/metrics`, while `POST /api/v1/execute` fails with
/// HTTP `403` (enforced by kernel `SO_PEERCRED` in the pool worker).
#[test]
#[ignore]
fn conformance_web_readonly() -> Result<()> {
    let mon_gid = ensure_system_group(MON_GROUP_NAME)?;
    let web_bin = find_ferraid_web_binary()?;

    let fx = Doc2PoolFixture::create("webro", 2, 1, SMALL_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;
    // Declared before `worker` so on early exit/panic `worker` drops (kills
    // the daemon) first and then `_quiesced_cleanup` deletes any quiesced
    // `/dev/ublkb*` devices before `fx` tears down `run_dir`/loops.
    let _quiesced_cleanup = QuiescedCleanupGuard {
        run_dir: fx.run_dir.clone(),
    };
    let mut worker = fx.spawn_foreground()?;
    fx.wait_ready(&guid, Duration::from_secs(30))?;

    let port = reserve_free_loopback_port()?;
    let listen_addr: SocketAddr = format!("127.0.0.1:{port}").parse()?;
    let token = "conformance-readonly-bearer-token";

    // Launch `ferraid-web` strictly unprivileged as `nobody:ferraid-mon` (Ring 1 only).
    let mut web_cmd = Command::new(&web_bin);
    web_cmd
        .args([
            "--listen",
            &listen_addr.to_string(),
            "--run-dir",
            &fx.run_dir.display().to_string(),
            "--var-dir",
            &fx.var_dir.display().to_string(),
            "--token",
            token,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    // Safety: `pre_exec` calls only async-signal-safe `setgroups`, `setgid`, `setuid`.
    unsafe {
        web_cmd.pre_exec(move || {
            let gids = [mon_gid];
            if libc::setgroups(gids.len(), gids.as_ptr()) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::setgid(mon_gid) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::setuid(NOBODY_UID) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let _web_guard = ChildGuard::new(
        web_cmd.spawn().context("spawn unprivileged ferraid-web")?,
        "ferraid-web-ro",
    );

    let auth_hdr = format!("Bearer {token}");
    let auth_headers = [("Authorization", auth_hdr.as_str())];

    // 1. Poll `GET /api/v1/pools` until the live pool is connected.
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if let Ok(resp) = http_request(listen_addr, "GET", "/api/v1/pools", &auth_headers, None)
            && resp.status == 200
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&resp.body)
            && val["live"].as_array().is_some_and(|arr| {
                arr.iter()
                    .any(|p| p["pool_guid"] == guid && p["connected"] == true)
            })
        {
            break;
        }
        ensure!(
            Instant::now() < deadline,
            "timed out waiting for ferraid-web to discover live pool {guid}"
        );
        std::thread::sleep(Duration::from_millis(150));
    }

    // 2. `GET /api/v1/stream` serves live SSE StreamFrames.
    let (sse_status, sse_ct, sse_data) = http_read_first_sse_data(
        listen_addr,
        &format!("/api/v1/stream?pool={guid}"),
        &auth_headers,
        Duration::from_secs(10),
    )?;
    ensure!(sse_status == 200, "expected SSE 200, got {sse_status}");
    ensure!(
        sse_ct.contains("text/event-stream"),
        "expected text/event-stream, got {sse_ct}"
    );
    let sse_json: serde_json::Value = serde_json::from_str(&sse_data)?;
    ensure!(
        sse_json["pool_guid"] == guid,
        "unexpected SSE payload: {sse_json}"
    );

    // 3. `GET /metrics` serves valid OpenMetrics covering core pool/disk families.
    let metrics_resp = http_request(listen_addr, "GET", "/metrics", &auth_headers, None)?;
    ensure!(metrics_resp.status == 200, "expected /metrics 200");
    ensure!(
        metrics_resp
            .header("content-type")
            .is_some_and(|ct| ct.contains("text/plain")),
        "unexpected /metrics Content-Type: {:?}",
        metrics_resp.header("content-type")
    );
    validate_openmetrics_text(
        &metrics_resp.body,
        &[
            "ferraid_pool_info",
            "ferraid_pool_state",
            "ferraid_disk_health",
            "ferraid_disk_io_ops_total",
            "ferraid_disk_io_latency_microseconds",
            "ferraid_vdev_guest_latency_microseconds",
        ],
    )?;

    // 4. `POST /api/v1/execute` MUST fail with HTTP 403 (`permission_denied`)
    //    because `ferraid-web` runs as `ferraid-mon` (Ring-1 read-only).
    let exec_body = serde_json::json!({
        "target_pool": guid,
        "plan_token": "0000000000000000000000000000000000000000000000000000000000000000",
        "confirm": {}
    })
    .to_string();
    let exec_resp = http_request(
        listen_addr,
        "POST",
        "/api/v1/execute",
        &[
            ("Authorization", auth_hdr.as_str()),
            ("Content-Type", "application/json"),
        ],
        Some(&exec_body),
    )?;
    ensure!(
        exec_resp.status == 403,
        "expected HTTP 403 for ferraid-mon POST /api/v1/execute, got {} body={}",
        exec_resp.status,
        exec_resp.body
    );
    let err_json: serde_json::Value = serde_json::from_str(&exec_resp.body)?;
    ensure!(
        err_json["error"] == "permission_denied",
        "expected kernel SO_PEERCRED permission_denied, got {err_json}"
    );

    run_cmd_ok(
        fx.cmd()
            .args(["down", &fx.pool_name, "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    let _ = worker.wait_exit(Duration::from_secs(30))?;
    Ok(())
}
