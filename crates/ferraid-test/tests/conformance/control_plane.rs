//! Control-Plane Linux VM Conformance Tests: `flock` Exclusivity, Mount-Aware
//! Phased `down`, `UBLK_F_USER_RECOVERY` Live Restart Survival, Two-Socket
//! Authorization (`admin.sock` + `mon.sock`), and `ferraid@.service`
//! `systemd` Lifecycle.
//!
//! The 9 root VM conformance tests are `#[ignore]` and require Linux root +
//! `ublk_drv` + `losetup` + `mkfs.xfs` (run in the VM via `just conformance`):
//!
//! 1. [`conformance_flock_exclusivity`]
//! 2. [`conformance_mount_aware_down`]
//! 3. [`conformance_ublk_user_recovery`]
//! 4. [`conformance_ublk_user_recovery_after_data_replace`]
//! 5. [`conformance_offline_admin_refuses_orphaned_ublk_until_force_down`]
//! 6. [`conformance_ublk_stale_recovery_fallback`]
//! 7. [`conformance_two_socket_auth`]
//! 8. [`conformance_systemd_unit`]
//! 9. [`live_daemon_o_excl_blocks_child_partition_mount_and_post_stop_mount_sees_xfs_data`]
//!
//! Non-root unit tests exercise the binary locator, short `run_dir` `SUN_LEN`
//! helpers, and two-socket permissions / `Observer` role enforcement directly
//! during ordinary `cargo test --workspace`.

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use ferraid_core::array::OpKind;
use ferraid_datapath::disk::fs_atomic::{MON_GROUP_NAME, lookup_group_gid};
use ferraid_datapath::disk::pool_lock::{
    RuntimeMeta, UblkRecoveryTable, read_runtime_meta, read_ublk_table,
};
use ferraid_proto::rpc::{
    PROTOCOL_VERSION, RpcErrorCode, RpcRequest, RpcResponse, StatusInfo, WireRequest, WireResponse,
};
use ferraid_proto::status::{ArrayEvent, EventKind};
use ferraid_test::array_rig::create_sized_file;
use ferraid_test::fs::{self as test_fs, FsType};
use ferraid_test::harness::{LoopDev, cleanup_quiesced_in_run_dir};
use ferraid_test::workload::{self, WorkloadConfig};

/// Disk image size (MiB) large enough for `mkfs.xfs` (>= 300 MiB) plus GPT + metadata.
const XFS_DISK_BYTES: u64 = 400 << 20;
/// Fast disk image size (MiB) for non-XFS control-plane conformance tests.
const SMALL_DISK_BYTES: u64 = 96 << 20;
/// Unprivileged UID used when dropping privileges in peer-cred tests (`nobody`).
const NOBODY_UID: u32 = 65_534;
const NOBODY_GID: u32 = 65_534;

// ---- Binary Discovery & CLI Helpers (shared in `ferraid_test::harness`) ---

fn run_cmd(cmd: &mut Command) -> Result<Output> {
    cmd.output()
        .with_context(|| format!("failed to execute {cmd:?}"))
}

use ferraid_test::harness::{
    create_short_run_dir, ferraid_binary as find_ferraid_binary, find_workspace_binary_with,
    run_cmd_stdout as run_cmd_ok, wait_part_node,
};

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

    fn try_wait_with_output(
        &mut self,
    ) -> Result<Option<(std::process::ExitStatus, String, String)>> {
        let Some(ref mut child) = self.child else {
            return Ok(None);
        };
        if child.try_wait()?.is_some() {
            let c = self.child.take().unwrap();
            let output = c.wait_with_output()?;
            return Ok(Some((
                output.status,
                String::from_utf8_lossy(&output.stdout).into_owned(),
                String::from_utf8_lossy(&output.stderr).into_owned(),
            )));
        }
        Ok(None)
    }

    fn kill_and_capture_output(&mut self) -> (String, String) {
        let Some(mut c) = self.child.take() else {
            return (String::new(), String::new());
        };
        let _ = c.kill();
        match c.wait_with_output() {
            Ok(output) => (
                String::from_utf8_lossy(&output.stdout).into_owned(),
                String::from_utf8_lossy(&output.stderr).into_owned(),
            ),
            Err(_) => (String::new(), String::new()),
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

// ---- Throwaway Conformance Pool Harness ------------------------------------

struct Doc2PoolFixture {
    data_loops: Vec<LoopDev>,
    parity_loops: Vec<LoopDev>,
    /// Short `/tmp/fr-XXXXXX` runtime dir so `<run_dir>/pools/<32-hex>/admin.sock`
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
        let data_sizes = vec![disk_bytes; data_count];
        let parity_sizes = vec![disk_bytes; parity_count];
        Self::create_with_sizes(pool_name, &data_sizes, &parity_sizes)
    }

    fn create_with_sizes(
        pool_name: &str,
        data_sizes: &[u64],
        parity_sizes: &[u64],
    ) -> Result<Self> {
        let ferraid_bin = find_ferraid_binary()?;
        let dir = tempfile::Builder::new()
            .prefix(&format!("ferraid-doc2-{pool_name}-"))
            .tempdir_in(ferraid_test::scratch_base())
            .context("create doc2 scratch dir")?;

        // Ensure traversal permissions so unprivileged `nobody:ferraid-mon`
        // child processes can reach `run_dir/pools/*/mon.sock` and
        // `var_dir/pools/*/config.img`. `create_or_ensure_config_img` and
        // `ensure_pool_run_dir` create `pools/<guid>` as `0750 root:ferraid-mon`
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

        let mut data_loops = Vec::with_capacity(data_sizes.len());
        for (i, &size) in data_sizes.iter().enumerate() {
            let img = dir.path().join(format!("data{i}.img"));
            create_sized_file(&img, size)?;
            data_loops.push(LoopDev::attach(&img, true)?);
        }

        let mut parity_loops = Vec::with_capacity(parity_sizes.len());
        for (i, &size) in parity_sizes.iter().enumerate() {
            let img = dir.path().join(format!("parity{i}.img"));
            create_sized_file(&img, size)?;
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
        let guid = self.find_pool_guid()?;
        let child = self
            .cmd()
            .args(["serve", &guid, "--run-dir"])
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
            if de.path().is_dir() && de.path().join("config.img").is_file() {
                return Ok(de.file_name().to_string_lossy().into_owned());
            }
        }
        bail!("no pool config found under {}", pools_dir.display());
    }

    fn pool_run_dir(&self, guid: &str) -> PathBuf {
        self.run_dir.join("pools").join(guid)
    }

    fn admin_sock(&self, guid: &str) -> PathBuf {
        self.pool_run_dir(guid).join("admin.sock")
    }

    fn mon_sock(&self, guid: &str) -> PathBuf {
        self.pool_run_dir(guid).join("mon.sock")
    }

    fn wait_ready(&self, guid: &str, timeout: Duration) -> Result<StatusInfo> {
        let sock = self.admin_sock(guid);
        let deadline = Instant::now() + timeout;
        loop {
            if let Ok(WireResponse {
                resp: RpcResponse::Status(info),
                ..
            }) = uds_rpc_sync(&sock, RpcRequest::Status)
                && !info.vdevs.is_empty()
                && info.status.last_job(OpKind::Resync).is_some()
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

    fn wait_ready_worker(
        &self,
        guid: &str,
        worker: &mut ChildGuard,
        timeout: Duration,
    ) -> Result<StatusInfo> {
        let sock = self.admin_sock(guid);
        let deadline = Instant::now() + timeout;
        loop {
            if let Ok(WireResponse {
                resp: RpcResponse::Status(info),
                ..
            }) = uds_rpc_sync(&sock, RpcRequest::Status)
                && !info.vdevs.is_empty()
                && info.status.last_job(OpKind::Resync).is_some()
            {
                return Ok(info);
            }
            if let Some((st, out, err)) = worker.try_wait_with_output()? {
                bail!(
                    "worker '{}' exited early ({st}) before pool {guid} became ready\nstdout:\n{out}\nstderr:\n{err}",
                    worker.label
                );
            }
            if Instant::now() >= deadline {
                let (out, err) = worker.kill_and_capture_output();
                bail!(
                    "timed out waiting for pool {guid} socket {} to become ready\nstdout:\n{out}\nstderr:\n{err}",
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

// ---- System Group Helper ---------------------------------------------------

fn ensure_system_group(name: &str) -> Result<u32> {
    if let Some(gid) = lookup_group_gid(name) {
        return Ok(gid);
    }
    let _ = Command::new("groupadd").args(["--system", name]).status();
    lookup_group_gid(name)
        .ok_or_else(|| anyhow!("system group '{name}' does not exist and could not be created"))
}

// ============================================================================
// Non-Root Unit Tests (executed by `cargo test --workspace`)
// ============================================================================

#[test]
fn binary_locator_handles_env_deps_and_cargo_out_layouts() {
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
        "ferraid-cli",
        "ferraid",
        "FERRAID_BIN",
    )
    .unwrap();
    assert_eq!(found, env_bin);

    // 2. Classic `target/debug/deps/<test-exe>` layout.
    let deps_profile = tmp.path().join("classic/target/debug");
    let deps_exe = deps_profile.join("deps/control_plane_conformance-deadbeef");
    let deps_bin = deps_profile.join("ferraid");
    make_exec(&deps_exe);
    make_exec(&deps_bin);
    let found = find_workspace_binary_with(
        None,
        Some(&deps_exe),
        "ferraid-cli",
        "ferraid",
        "FERRAID_BIN",
    )
    .unwrap();
    assert_eq!(found, deps_bin);

    // 3. Cargo 1.100.1+ `target/debug/build/ferraid-test/<hash>/out/<exe>` with hardlink in `<hash>/`.
    let out_hash = tmp
        .path()
        .join("new_hardlink/target/debug/build/ferraid-test/abc123");
    let out_exe = out_hash.join("out/control_plane_conformance");
    let out_bin = out_hash.join("ferraid");
    make_exec(&out_exe);
    make_exec(&out_bin);
    let found = find_workspace_binary_with(
        None,
        Some(&out_exe),
        "ferraid-cli",
        "ferraid",
        "FERRAID_BIN",
    )
    .unwrap();
    assert_eq!(found, out_bin);

    // 4. Cargo 1.100.1+ `.../out/<exe>` without hardlink — walks ancestor to `target/debug/`.
    let walk_profile = tmp.path().join("new_walk/target/debug");
    let walk_exe = walk_profile.join("build/ferraid-test/def456/out/control_plane_conformance");
    let walk_bin = walk_profile.join("ferraid");
    make_exec(&walk_exe);
    make_exec(&walk_bin);
    let found = find_workspace_binary_with(
        None,
        Some(&walk_exe),
        "ferraid-cli",
        "ferraid",
        "FERRAID_BIN",
    )
    .unwrap();
    assert_eq!(found, walk_bin);
}

#[test]
fn short_run_dir_respects_sun_len_and_cleans_up_on_drop() {
    let path = {
        let guard = create_short_run_dir().unwrap();
        let p = guard.path().to_path_buf();
        assert!(p.is_dir());
        assert_eq!(
            fs::metadata(&p).unwrap().permissions().mode() & 0o777,
            0o755
        );
        let sock = p.join("pools").join("a".repeat(64)).join("admin.sock");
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

#[test]
fn two_socket_permissions_and_observer_enforcement() {
    use ferraid_control::control::ipc::{self, HandlerAction, IpcHandler, SocketRole};
    use ferraid_core::array::{ArrayStats, OpUnit};
    use ferraid_core::meta::{ConfigPlacement, Guid};
    use ferraid_proto::status::{ArrayStatus, MetadataStatus};

    struct RoleCheckHandler;
    impl IpcHandler for RoleCheckHandler {
        fn handle(&self, role: SocketRole, req: RpcRequest) -> HandlerAction {
            if !role.allows(&req) {
                return HandlerAction::Reply(RpcResponse::Error {
                    code: RpcErrorCode::PermissionDenied,
                    message: "operation requires admin socket access".into(),
                });
            }
            let reply = match req {
                RpcRequest::Ping => RpcResponse::Pong,
                RpcRequest::Status => RpcResponse::Status(StatusInfo {
                    version: "0.1.0".into(),
                    pid: std::process::id(),
                    boot_id: 1,
                    uptime_ms: 1_000,
                    status: ArrayStatus {
                        array_name: "authpool".into(),
                        array_guid: Guid([0x55; 16]),
                        config_seqno: 1,
                        state: ferraid_proto::status::ArrayState::Healthy,
                        stats: ArrayStats::default(),
                        dirty_regions: 0,
                        members: Vec::new(),
                        ops: Vec::new(),
                        recent_jobs: Vec::new(),
                        region_size: 65536,
                        parity_cover: 1 << 20,
                        metadata: MetadataStatus {
                            config_placement: ConfigPlacement::Host,
                            disk_copies: 0,
                            host_config_paths: vec!["/var/lib/ferraid/pools/55/config.img".into()],
                            intent_dir: Some("/tmp/i".into()),
                        },
                        read_only: false,
                        intent_degraded_members: Vec::new(),
                        warnings: Vec::new(),
                    },
                    disk_os: Vec::new(),
                    vdevs: Vec::new(),
                    recent_events: Vec::new(),
                    last_sweep: None,
                }),
                RpcRequest::Events { .. } => RpcResponse::Events {
                    events: Vec::new(),
                    latest_seq: 0,
                    missed: 0,
                    boot_id: 1,
                },
                RpcRequest::Scrub { .. } => RpcResponse::Accepted {
                    job: Some(ferraid_proto::rpc::JobHandle::new(OpKind::Scrub, 1, 2)),
                },
                RpcRequest::Stop { .. } => RpcResponse::Accepted { job: None },
                _ => RpcResponse::Ok,
            };
            HandlerAction::Reply(reply)
        }
    }

    let run_dir = create_short_run_dir().unwrap();

    // 1. Without monitor group GID -> admin.sock is 0600, mon.sock falls back to 0600.
    let admin_no_grp = run_dir.path().join("a1.sock");
    let mon_no_grp = run_dir.path().join("m1.sock");
    let srv_no_grp =
        ipc::serve(&admin_no_grp, Some((&mon_no_grp, None)), RoleCheckHandler).unwrap();
    assert_eq!(
        fs::metadata(&admin_no_grp).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(
        fs::metadata(&mon_no_grp).unwrap().permissions().mode() & 0o777,
        0o600
    );
    srv_no_grp.shutdown().unwrap();

    // 2. With reachable group GID (current egid) -> admin.sock is 0600, mon.sock is 0660,
    //    and Observer role allows Ping/Status/Events while denying mutating RPCs.
    let admin_sock = run_dir.path().join("a2.sock");
    let mon_sock = run_dir.path().join("m2.sock");
    let current_gid = unsafe { libc::getegid() };
    let srv = ipc::serve(
        &admin_sock,
        Some((&mon_sock, Some(current_gid))),
        RoleCheckHandler,
    )
    .unwrap();
    assert_eq!(
        fs::metadata(&admin_sock).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let mon_meta = fs::metadata(&mon_sock).unwrap();
    assert_eq!(mon_meta.permissions().mode() & 0o777, 0o660);
    assert_eq!(mon_meta.gid(), current_gid);

    // Observer socket: Ping, Status, Events succeed.
    assert!(matches!(
        uds_rpc_sync(&mon_sock, RpcRequest::Ping).unwrap().resp,
        RpcResponse::Pong
    ));
    assert!(matches!(
        uds_rpc_sync(&mon_sock, RpcRequest::Status).unwrap().resp,
        RpcResponse::Status(_)
    ));
    assert!(matches!(
        uds_rpc_sync(
            &mon_sock,
            RpcRequest::Events {
                since_seq: None,
                limit: Some(5),
                wait_ms: None,
            }
        )
        .unwrap()
        .resp,
        RpcResponse::Events { .. }
    ));

    // Observer socket: mutating RPCs fail with PermissionDenied.
    assert!(matches!(
        uds_rpc_sync(&mon_sock, RpcRequest::Scrub { verify_only: false })
            .unwrap()
            .resp,
        RpcResponse::Error {
            code: RpcErrorCode::PermissionDenied,
            ..
        }
    ));
    assert!(matches!(
        uds_rpc_sync(
            &mon_sock,
            RpcRequest::Stop {
                force: false,
                timeout_ms: 5000,
            }
        )
        .unwrap()
        .resp,
        RpcResponse::Error {
            code: RpcErrorCode::PermissionDenied,
            ..
        }
    ));

    // Admin socket: mutations succeed.
    assert!(matches!(
        uds_rpc_sync(&admin_sock, RpcRequest::Scrub { verify_only: false })
            .unwrap()
            .resp,
        RpcResponse::Accepted { .. }
    ));

    let _ = OpUnit::Bytes;
    srv.shutdown().unwrap();
}

// ============================================================================
// Root VM Conformance Tests (11 `#[ignore]` tests + 1 subprocess probe helper)
// ============================================================================

/// Live pool rejects duplicate worker, offline disk action, and an alternate
/// `--run-dir` opener with exit code `3` (unbypassable `flock`).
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
            .args(["serve", &guid, "--run-dir"])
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

    // 3. Alternate `--run-dir` opener auto-scanning the member loop devices ->
    //    blocked by ascending-`st_rdev` member `flock` -> exit 3!
    //    Keep `alt_run_dir` in a short `/tmp/fr-XXXXXX` tempdir (removed on Drop)
    //    so `<alt_run_dir>/pools/<32-hex>/admin.sock` stays strictly < 100 bytes.
    let alt_run_guard = create_short_run_dir()?;
    let alt_run_dir = alt_run_guard.path();
    let mut alt_cmd = fx.cmd();
    alt_cmd
        .env("FERRAID_RUN_DIR", alt_run_dir)
        .args(["up", &fx.pool_name, "--foreground", "--run-dir"])
        .arg(alt_run_dir);
    let alt_out = run_cmd(&mut alt_cmd)?;
    ensure!(
        alt_out.status.code() == Some(3),
        "alternate --run-dir opener must exit 3 via member flock, got {:?}: stderr={}",
        alt_out.status.code(),
        String::from_utf8_lossy(&alt_out.stderr)
    );

    // Clean teardown.
    stop_pool_cleanly(&fx, &mut worker)?;
    Ok(())
}

/// Mount XFS via `/dev/disk/by-ferraid/<pool>/data-0` at a path containing spaces
/// plus a bind mount -> `ferraid down` exits `3` listing both mountpoints ->
/// unmount -> `ferraid down` emits StopPhase events, exits `0`, and unlinks
/// `admin.sock`/`mon.sock` strictly after teardown.
#[test]
#[ignore]
fn conformance_mount_aware_down() -> Result<()> {
    let fx = Doc2PoolFixture::create("mntdown", 2, 1, XFS_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;
    let mut worker = fx.spawn_foreground()?;
    fx.wait_ready(&guid, Duration::from_secs(30))?;

    let symlink_d0 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/data-0", fx.pool_name));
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
    let bind_guard = test_fs::bind_mount(&mnt_spaces, &mnt_bind)?;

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
        fx.admin_sock(&guid).exists() && fx.mon_sock(&guid).exists(),
        "admin.sock and mon.sock must remain live after mount-busy refusal"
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
        !fx.admin_sock(&guid).exists() && !fx.mon_sock(&guid).exists(),
        "admin.sock and mon.sock must be unlinked strictly after teardown completes"
    );
    Ok(())
}

/// Active XFS write workload -> `kill -9` worker -> restart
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

    let symlink_d0 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/data-0", fx.pool_name));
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
    let writer_progress = Arc::new((
        std::sync::Mutex::new((0usize, false)),
        std::sync::Condvar::new(),
    ));
    let progress_tx = Arc::clone(&writer_progress);
    let writer_mnt = mnt.clone();
    let writer_thread = std::thread::spawn(move || -> Result<usize> {
        struct DoneGuard(Arc<(std::sync::Mutex<(usize, bool)>, std::sync::Condvar)>);
        impl Drop for DoneGuard {
            fn drop(&mut self) {
                let mut st = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
                st.1 = true;
                self.0.1.notify_all();
            }
        }
        let _done = DoneGuard(Arc::clone(&progress_tx));
        let mut count = 0usize;
        let payload = vec![0x5Au8; 64 * 1024];
        while !writer_flag.load(Ordering::Acquire) {
            let p = writer_mnt.join(format!("live_write_{count:05}.bin"));
            let mut f = fs::File::create(&p)?;
            f.write_all(&payload)?;
            f.sync_all()?;
            count += 1;
            {
                let mut st = progress_tx.0.lock().unwrap_or_else(|e| e.into_inner());
                st.0 = count;
                progress_tx.1.notify_all();
            }
            if count >= 40 {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        Ok(count)
    });

    // Wait until the writer has completed several synced writes (or exited).
    {
        let (lock, cvar) = &*writer_progress;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let (st, _) = cvar
            .wait_timeout_while(guard, Duration::from_secs(10), |s| s.0 < 4 && !s.1)
            .unwrap_or_else(|e| e.into_inner());
        ensure!(
            st.0 > 0,
            "active XFS writer made no progress before SIGKILL (exited={})",
            st.1
        );
    }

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
        .last_job(OpKind::Resync)
        .ok_or_else(|| anyhow!("expected recovery outcome after restart"))?;
    ensure!(
        rec.ok()
            && rec
                .recovery_report()
                .is_some_and(|r| r.unrecoverable_bytes == 0),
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
    run_verify_zero_mismatches(&fx, &guid)?;

    mnt_guard.unmount()?;
    stop_pool_cleanly(&fx, &mut worker2)?;
    Ok(())
}

/// Online data AND parity disk `replace` leave v2 `ublk.json` completely
/// unchanged so a subsequent `SIGKILL` while XFS is mounted seamlessly
/// reattaches via `UBLK_F_USER_RECOVERY` with identical `dev_id`s, zero `-EIO`,
/// zero fallback warnings, and 0 parity mismatches.
#[test]
#[ignore]
fn conformance_ublk_user_recovery_after_data_replace() -> Result<()> {
    let fx = Doc2PoolFixture::create("ublkrep", 2, 1, XFS_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;
    let mut worker1 = fx.spawn_serve()?;
    let st1 = fx.wait_ready(&guid, Duration::from_secs(30))?;

    let is_hex_hash_32 =
        |h: &str| h.len() == 32 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    let ublk_path = fx.pool_run_dir(&guid).join("ublk.json");
    let ublk_tbl1: UblkRecoveryTable = read_ublk_table(&ublk_path)?
        .ok_or_else(|| anyhow!("expected ublk.json at {}", ublk_path.display()))?;
    ensure!(
        ublk_tbl1.schema_version == ferraid_datapath::disk::pool_lock::UBLK_TABLE_SCHEMA_VERSION,
        "expected v3 ublk.json schema, got {}",
        ublk_tbl1.schema_version
    );
    ensure!(
        ublk_tbl1.pool_guid == guid,
        "expected ublk.json pool_guid {guid}, got {}",
        ublk_tbl1.pool_guid
    );
    ensure!(
        ublk_tbl1.recovery_reissue,
        "kernel/worker must enable UBLK_F_USER_RECOVERY_REISSUE"
    );
    ensure!(
        is_hex_hash_32(&ublk_tbl1.config_hash),
        "expected 32 lowercase hex chars in ublk.json config_hash, got {:?}",
        ublk_tbl1.config_hash
    );
    let initial_meta: RuntimeMeta = read_runtime_meta(&fx.pool_run_dir(&guid).join("meta.json"))?
        .ok_or_else(|| anyhow!("missing meta.json"))?;

    let symlink_d0 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/data-0", fx.pool_name));
    test_fs::mkfs(&symlink_d0, FsType::Xfs)?;
    let mnt = fx.dir().join("xfs_mnt");
    fs::create_dir_all(&mnt)?;
    let mnt_guard = test_fs::mount(&symlink_d0, &mnt)?;

    let base_cfg = WorkloadConfig {
        seed: 2027,
        num_files: 16,
        min_file_size: 4096,
        max_file_size: 128 * 1024,
    };
    workload::run_workload(&mnt, &base_cfg)?;
    mnt_guard.unmount()?;

    // Fail and replace data-0 online with a fresh spare loop device.
    run_cmd_ok(
        fx.cmd()
            .args(["disk", "fail", &fx.pool_name, "data-0", "--run-dir"])
            .arg(&fx.run_dir)
            .arg("--yes"),
    )?;
    let spare_img = fx.dir().join("spare0.img");
    create_sized_file(&spare_img, XFS_DISK_BYTES)?;
    let _spare_loop = LoopDev::attach(&spare_img, true)?;
    run_cmd_ok(
        fx.cmd()
            .args(["disk", "replace", &fx.pool_name, "data-0"])
            .arg(_spare_loop.path())
            .args(["--run-dir"])
            .arg(&fx.run_dir)
            .arg("--yes"),
    )?;

    // Confirm `ublk.json` keeps identical logical devices while centrally
    // updating `config_hash` across online data replace.
    let ublk_tbl2: UblkRecoveryTable = read_ublk_table(&ublk_path)?
        .ok_or_else(|| anyhow!("expected ublk.json at {}", ublk_path.display()))?;
    ensure!(
        ublk_tbl2.schema_version == ublk_tbl1.schema_version
            && ublk_tbl2.pool_guid == ublk_tbl1.pool_guid
            && ublk_tbl2.recovery_reissue == ublk_tbl1.recovery_reissue
            && ublk_tbl2.devices == ublk_tbl1.devices
            && ublk_tbl2.config_hash != ublk_tbl1.config_hash
            && is_hex_hash_32(&ublk_tbl2.config_hash),
        "ublk.json must keep schema/pool_guid/recovery_reissue/devices unchanged and update config_hash after data replace: before={ublk_tbl1:?} after={ublk_tbl2:?}"
    );

    // Remount data-0 R/W, verify pre-replace data, write post-replace marker.
    let mnt_guard2 = test_fs::mount(&symlink_d0, &mnt)?;
    workload::verify_workload(&mnt, &base_cfg)?;
    {
        let mut f = fs::File::create(mnt.join("post_replace_probe"))?;
        f.write_all(b"after-replace")?;
        f.sync_all()?;
    }

    // Fail and replace parity-0 online while data-0 stays mounted R/W.
    run_cmd_ok(
        fx.cmd()
            .args(["disk", "fail", &fx.pool_name, "parity-0", "--run-dir"])
            .arg(&fx.run_dir)
            .arg("--yes"),
    )?;
    let spare_p_img = fx.dir().join("spare_p0.img");
    create_sized_file(&spare_p_img, XFS_DISK_BYTES)?;
    let _spare_p_loop = LoopDev::attach(&spare_p_img, true)?;
    run_cmd_ok(
        fx.cmd()
            .args(["disk", "replace", &fx.pool_name, "parity-0"])
            .arg(_spare_p_loop.path())
            .args(["--run-dir"])
            .arg(&fx.run_dir)
            .arg("--yes"),
    )?;
    {
        let mut f = fs::File::create(mnt.join("post_parity_replace_probe"))?;
        f.write_all(b"after-parity-replace")?;
        f.sync_all()?;
    }

    // Confirm `ublk.json` keeps identical logical devices while centrally
    // updating `config_hash` across parity replace.
    let ublk_tbl3: UblkRecoveryTable = read_ublk_table(&ublk_path)?
        .ok_or_else(|| anyhow!("expected ublk.json at {}", ublk_path.display()))?;
    ensure!(
        ublk_tbl3.schema_version == ublk_tbl1.schema_version
            && ublk_tbl3.pool_guid == ublk_tbl1.pool_guid
            && ublk_tbl3.recovery_reissue == ublk_tbl1.recovery_reissue
            && ublk_tbl3.devices == ublk_tbl1.devices
            && ublk_tbl3.config_hash != ublk_tbl2.config_hash
            && is_hex_hash_32(&ublk_tbl3.config_hash),
        "ublk.json must keep schema/pool_guid/recovery_reissue/devices unchanged and update config_hash after parity replace: before={ublk_tbl2:?} after={ublk_tbl3:?}"
    );

    // Crash worker #1 while XFS stays mounted R/W, then restart worker #2.
    worker1.kill_sigkill_and_wait()?;
    let mut worker2 = fx.spawn_serve()?;
    let st2 = fx.wait_ready(&guid, Duration::from_secs(60))?;
    ensure!(
        st2.boot_id != initial_meta.boot_id && st2.pid != st1.pid,
        "restarted worker must have a new pid and boot_id"
    );
    ensure!(
        st2.vdevs.len() == ublk_tbl1.devices.len()
            && st2.vdevs[0].dev_id == ublk_tbl1.devices[0].dev_id
            && st2.vdevs[1].dev_id == ublk_tbl1.devices[1].dev_id,
        "reattached vdevs must preserve dev_id after data+parity replace + SIGKILL"
    );
    let events: Vec<ArrayEvent> = match uds_rpc_sync(
        &fx.admin_sock(&guid),
        RpcRequest::Events {
            since_seq: None,
            limit: None,
            wait_ms: None,
        },
    )?
    .resp
    {
        RpcResponse::Events { events, .. } => events,
        other => bail!("unexpected Events response: {other:?}"),
    };
    ensure!(
        events.iter().any(|ev| matches!(
            ev.kind,
            EventKind::WorkerRecovered { reattached_vdevs } if reattached_vdevs == ublk_tbl1.devices.len()
        )),
        "expected WorkerRecovered event with reattached_vdevs={}, got: {events:?}",
        ublk_tbl1.devices.len()
    );
    ensure!(
        !events.iter().any(|ev| matches!(
            &ev.kind,
            EventKind::ConfigMirrorDegraded { detail }
                if detail.contains("ublk.json")
                    || detail.contains("stale/partial")
                    || detail.contains("user-recovery")
        )),
        "unexpected ublk recovery fallback warning in events: {events:?}"
    );

    // Confirm mounted XFS survived seamlessly with zero -EIO and parity is clean.
    ensure!(
        fs::read(mnt.join("post_replace_probe"))? == b"after-replace",
        "post_replace_probe mismatch after UBLK_F_USER_RECOVERY"
    );
    ensure!(
        fs::read(mnt.join("post_parity_replace_probe"))? == b"after-parity-replace",
        "post_parity_replace_probe mismatch after UBLK_F_USER_RECOVERY"
    );
    fs::write(mnt.join("post_recovery_probe"), b"still-rw")?;
    workload::verify_workload(&mnt, &base_cfg)?;

    run_verify_zero_mismatches(&fx, &guid)?;

    mnt_guard2.unmount()?;
    stop_pool_cleanly(&fx, &mut worker2)?;
    Ok(())
}

/// Offline mutating CLI verbs (`disk remove`, `pool rename`, `disk add`) refuse
/// with exit code 3 while orphaned quiesced ublk devices remain in `ublk.json`
/// after `SIGKILL`, until `ferraid down <pool> --force` clears them.
#[test]
#[ignore]
fn conformance_offline_admin_refuses_orphaned_ublk_until_force_down() -> Result<()> {
    let fx = Doc2PoolFixture::create("offguard", 2, 2, SMALL_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;
    let spare_img = fx.dir().join("spare_add.img");
    create_sized_file(&spare_img, SMALL_DISK_BYTES)?;
    let spare_loop = LoopDev::attach(&spare_img, true)?;

    let mut worker1 = fx.spawn_serve()?;
    fx.wait_ready(&guid, Duration::from_secs(30))?;

    let ublk_path = fx.pool_run_dir(&guid).join("ublk.json");
    let ublk_bytes = fs::read(&ublk_path)?;
    let ublk_tbl: UblkRecoveryTable = read_ublk_table(&ublk_path)?
        .ok_or_else(|| anyhow!("expected ublk.json at {}", ublk_path.display()))?;
    let mut guard = QuiescedVdevsGuard {
        lock_path: fx.pool_run_dir(&guid).join("pool.lock"),
        table: Some(ublk_tbl.clone()),
    };

    // Crash worker leaving quiesced /dev/ublkb* + ublk.json behind.
    worker1.kill_sigkill_and_wait()?;
    ensure!(ublk_path.exists(), "ublk.json must remain after SIGKILL");
    for d in &ublk_tbl.devices {
        ensure!(
            Path::new(&format!("/dev/ublkb{}", d.dev_id)).exists(),
            "expected quiesced /dev/ublkb{} to remain after SIGKILL",
            d.dev_id
        );
    }

    // All offline mutations must refuse with exit code 3 and leave ublk.json intact.
    let cases: Vec<(&str, Vec<std::ffi::OsString>)> = vec![
        (
            "disk remove",
            vec![
                "disk".into(),
                "remove".into(),
                fx.pool_name.clone().into(),
                "parity-0".into(),
                "--run-dir".into(),
                fx.run_dir.clone().into_os_string(),
                "--yes".into(),
            ],
        ),
        (
            "pool rename",
            vec![
                "pool".into(),
                "rename".into(),
                fx.pool_name.clone().into(),
                "offguard2".into(),
                "--run-dir".into(),
                fx.run_dir.clone().into_os_string(),
                "--yes".into(),
            ],
        ),
        (
            "disk add",
            vec![
                "disk".into(),
                "add".into(),
                fx.pool_name.clone().into(),
                "--data".into(),
                spare_loop.path().as_os_str().to_os_string(),
                "--run-dir".into(),
                fx.run_dir.clone().into_os_string(),
                "--yes".into(),
            ],
        ),
    ];
    for (label, args) in cases {
        let out = run_cmd(fx.cmd().args(&args))?;
        ensure!(
            out.status.code() == Some(3),
            "offline '{label}' must exit 3 with orphaned ublk.json, got {:?}:\nstdout: {}\nstderr: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        ensure!(
            fs::read(&ublk_path)? == ublk_bytes,
            "offline '{label}' must leave ublk.json untouched"
        );
    }

    // `ferraid down --force` tears down orphaned quiesced devices and removes ublk.json.
    run_cmd_ok(
        fx.cmd()
            .args(["down", &fx.pool_name, "--force", "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    guard.disarm();
    ensure!(
        !ublk_path.exists(),
        "ublk.json must be removed by `ferraid down --force`"
    );

    // Offline `pool rename` now succeeds and the renamed pool boots cleanly.
    run_cmd_ok(
        fx.cmd()
            .args(["pool", "rename", &fx.pool_name, "offguard2", "--run-dir"])
            .arg(&fx.run_dir)
            .arg("--yes"),
    )?;
    let mut worker2 = fx.spawn_serve()?;
    let st2 = fx.wait_ready(&guid, Duration::from_secs(30))?;
    ensure!(
        st2.status.array_name == "offguard2",
        "expected renamed pool 'offguard2', got '{}'",
        st2.status.array_name
    );

    run_cmd_ok(
        fx.cmd()
            .args(["down", "offguard2", "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    let _ = worker2.wait_exit(Duration::from_secs(30))?;
    Ok(())
}

/// Ensures any quiesced ublk devices recorded in a captured table are deleted on
/// early failure even if a restarted worker fails before `attach_or_recover_vdevs`
/// and removes `meta.json` (which `Doc2PoolFixture::Drop` relies on via `scan_runtime_pools`).
struct QuiescedVdevsGuard {
    lock_path: PathBuf,
    table: Option<UblkRecoveryTable>,
}

impl QuiescedVdevsGuard {
    fn disarm(&mut self) {
        self.table = None;
    }
}

impl Drop for QuiescedVdevsGuard {
    fn drop(&mut self) {
        if let Some(ref table) = self.table
            && let Ok(lock) =
                ferraid_datapath::disk::pool_lock::PoolLockGuard::acquire(&self.lock_path)
        {
            let _ = ferraid_datapath::ublk::array_target::force_delete_quiesced_vdevs(table, &lock);
        }
    }
}

fn assert_config_mirror_degraded_event(sock: &Path, required_substrings: &[&str]) -> Result<()> {
    let events: Vec<ArrayEvent> = match uds_rpc_sync(
        sock,
        RpcRequest::Events {
            since_seq: None,
            limit: None,
            wait_ms: None,
        },
    )?
    .resp
    {
        RpcResponse::Events { events, .. } => events,
        other => bail!("unexpected Events response: {other:?}"),
    };
    let found = events.iter().any(|ev| {
        matches!(
            &ev.kind,
            EventKind::ConfigMirrorDegraded { detail }
                if required_substrings.iter().all(|s| detail.contains(s))
        )
    });
    ensure!(
        found,
        "expected ConfigMirrorDegraded event containing {required_substrings:?}, got events: {events:?}"
    );
    Ok(())
}

fn verify_vdev_symlinks_rw(pool_name: &str, members: &[&str], salt: u8) -> Result<()> {
    const PROBE_OFFSET: u64 = 1 << 20;
    const PROBE_LEN: usize = 4096;

    for (idx, member) in members.iter().enumerate() {
        let symlink = PathBuf::from(format!("/dev/disk/by-ferraid/{pool_name}/{member}"));
        ensure!(
            symlink.exists(),
            "expected stable symlink {} to exist",
            symlink.display()
        );

        let payload: Vec<u8> = (0..PROBE_LEN)
            .map(|i| (i as u8) ^ salt ^ (idx as u8).wrapping_mul(0x3D))
            .collect();
        {
            let mut f = OpenOptions::new()
                .write(true)
                .open(&symlink)
                .with_context(|| format!("open {} for probe write", symlink.display()))?;
            f.seek(SeekFrom::Start(PROBE_OFFSET))?;
            f.write_all(&payload)?;
            f.sync_all()?;
        }

        run_cmd_ok(Command::new("blockdev").arg("--flushbufs").arg(&symlink))?;

        let mut got = vec![0u8; PROBE_LEN];
        {
            let mut f = fs::File::open(&symlink)
                .with_context(|| format!("open {} for probe read", symlink.display()))?;
            f.seek(SeekFrom::Start(PROBE_OFFSET))?;
            f.read_exact(&mut got)?;
        }
        ensure!(
            got == payload,
            "vdev probe read-back mismatch on {}",
            symlink.display()
        );
    }
    Ok(())
}

fn run_verify_zero_mismatches(fx: &Doc2PoolFixture, guid: &str) -> Result<()> {
    run_cmd_ok(
        fx.cmd()
            .args(["scrub", &fx.pool_name, "--verify-only", "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    let final_st = match uds_rpc_sync(&fx.admin_sock(guid), RpcRequest::Status)?.resp {
        RpcResponse::Status(s) => s,
        other => bail!("unexpected Status response: {other:?}"),
    };
    let verify = final_st
        .status
        .last_job(OpKind::Verify)
        .ok_or_else(|| anyhow!("expected verify outcome after scrub --verify-only"))?;
    ensure!(
        verify.ok()
            && verify
                .verify_report()
                .is_some_and(|r| r.mismatched_bytes == 0),
        "parity verify reported mismatches: {verify:?}"
    );
    Ok(())
}

fn systemctl_show_prop(unit_instance: &str, prop: &str) -> Result<String> {
    run_cmd_ok(Command::new("systemctl").args(["show", "-p", prop, "--value", unit_instance]))
}

fn stop_pool_cleanly(fx: &Doc2PoolFixture, worker: &mut ChildGuard) -> Result<()> {
    run_cmd_ok(
        fx.cmd()
            .args(["down", &fx.pool_name, "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    let status = worker.wait_exit(Duration::from_secs(30))?;
    ensure!(
        status.success(),
        "worker '{}' exited with {status}",
        worker.label
    );
    Ok(())
}

/// Stale/partial and corrupt `ublk.json` fallback in `UBLK_F_USER_RECOVERY`:
/// deleting one quiesced vdev out-of-band forces cleanup of the remaining
/// orphaned quiesced vdev + stale `ublk.json` + `ConfigMirrorDegraded` event
/// before falling back to fresh vdevs; corrupt `ublk.json` syntax similarly
/// emits `ConfigMirrorDegraded` and falls back to working fresh vdevs.
#[test]
#[ignore]
fn conformance_ublk_stale_recovery_fallback() -> Result<()> {
    let fx = Doc2PoolFixture::create("ublkstale", 2, 1, SMALL_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;

    // 1. Initial serve: wait ready and confirm `ublk.json` records 2 data vdevs.
    let mut worker1 = fx.spawn_serve()?;
    let st1 = fx.wait_ready(&guid, Duration::from_secs(30))?;
    ensure!(
        st1.vdevs.len() == 2,
        "expected 2 vdevs on initial serve, got {}",
        st1.vdevs.len()
    );

    let ublk_path = fx.pool_run_dir(&guid).join("ublk.json");
    let tbl: UblkRecoveryTable = read_ublk_table(&ublk_path)?
        .ok_or_else(|| anyhow!("expected ublk.json at {}", ublk_path.display()))?;
    ensure!(
        tbl.devices.len() == 2,
        "expected 2 devices in ublk.json, got {}",
        tbl.devices.len()
    );

    // 2. Kill worker1 with SIGKILL so both kernel ublk devices enter `UBLK_S_DEV_QUIESCED`.
    let lock_path = fx
        .pool_run_dir(&guid)
        .join(ferraid_datapath::disk::pool_lock::POOL_LOCK_FILENAME);
    let mut orphaned_guard = QuiescedVdevsGuard {
        lock_path: lock_path.clone(),
        table: Some(tbl.clone()),
    };
    worker1.kill_sigkill_and_wait()?;

    // 3. Delete ONLY the second quiesced vdev (`devices[1]`), leaving `devices[0]`
    //    quiesced while `ublk.json` on disk still lists both `[devices[0], devices[1]]`.
    let partial_delete_tbl = UblkRecoveryTable {
        schema_version: tbl.schema_version,
        pool_guid: tbl.pool_guid.clone(),
        config_hash: tbl.config_hash.clone(),
        recovery_reissue: tbl.recovery_reissue,
        devices: vec![tbl.devices[1].clone()],
    };
    let (deleted, deleted_again) = {
        let lock = ferraid_datapath::disk::pool_lock::PoolLockGuard::acquire(&lock_path)?;
        let first = ferraid_datapath::ublk::array_target::force_delete_quiesced_vdevs_checked(
            &partial_delete_tbl,
            &lock,
        )?;
        // Repeating on the already-deleted dev_id exercises ENODEV/ENOENT
        // idempotency inside `force_delete_quiesced_vdevs_checked`.
        let second = ferraid_datapath::ublk::array_target::force_delete_quiesced_vdevs_checked(
            &partial_delete_tbl,
            &lock,
        )?;
        (first, second)
    };
    ensure!(
        deleted == 1 && deleted_again == 0,
        "expected force_delete_quiesced_vdevs_checked to delete 1 quiesced vdev (dev_id={}) then 0 on ENODEV retry, got ({deleted}, {deleted_again})",
        tbl.devices[1].dev_id
    );
    ensure!(
        ublk_path.exists(),
        "expected stale ublk.json to remain on disk at {}",
        ublk_path.display()
    );

    // 4. Restart `ferraid serve` (`worker2`): `probe_quiesced_vdev` fails on the
    //    missing `devices[1]`, triggering `stale_table_to_clean`, deleting orphaned
    //    `devices[0]`, removing stale `ublk.json`, emitting `ConfigMirrorDegraded`,
    //    and falling back to fresh vdevs.
    let mut worker2 = fx.spawn_serve()?;
    let st2 = fx.wait_ready(&guid, Duration::from_secs(60))?;
    orphaned_guard.disarm();
    ensure!(
        st2.pid != st1.pid && st2.boot_id != st1.boot_id,
        "restarted worker2 must have a new pid and boot_id"
    );
    ensure!(
        st2.vdevs.len() == 2,
        "expected 2 fresh vdevs after stale ublk.json fallback, got {}",
        st2.vdevs.len()
    );

    // 5. Verify `ConfigMirrorDegraded` mentions `"stale/partial ublk.json"` and
    //    cleaned 1 orphaned device, verify refreshed `ublk.json` and `d0`/`d1`,
    //    and shut down cleanly with `ferraid down`.
    assert_config_mirror_degraded_event(
        &fx.admin_sock(&guid),
        &["stale/partial ublk.json", "cleaned 1 orphaned device(s)"],
    )?;
    let tbl2: UblkRecoveryTable = read_ublk_table(&ublk_path)?
        .ok_or_else(|| anyhow!("expected refreshed ublk.json at {}", ublk_path.display()))?;
    ensure!(
        tbl2.devices.len() == 2,
        "expected 2 devices in refreshed ublk.json, got {}",
        tbl2.devices.len()
    );
    verify_vdev_symlinks_rw(&fx.pool_name, &["data-0", "data-1"], 0x31)?;
    stop_pool_cleanly(&fx, &mut worker2)?;
    ensure!(
        !ublk_path.exists(),
        "clean ferraid down should remove {}",
        ublk_path.display()
    );

    // 6. Write corrupt `ublk.json` syntax while stopped, restart `ferraid serve`
    //    (`worker3`), assert `ConfigMirrorDegraded` mentions `"corrupt ublk.json"`,
    //    verify `d0` & `d1` work, and shut down cleanly with `ferraid down`.
    if let Some(parent) = ublk_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&ublk_path, b"{corrupt-json")?;

    let mut worker3 = fx.spawn_serve()?;
    let st3 = fx.wait_ready(&guid, Duration::from_secs(60))?;
    ensure!(
        st3.pid != st2.pid && st3.boot_id != st2.boot_id,
        "restarted worker3 must have a new pid and boot_id"
    );
    ensure!(
        st3.vdevs.len() == 2,
        "expected 2 fresh vdevs after corrupt ublk.json fallback, got {}",
        st3.vdevs.len()
    );
    assert_config_mirror_degraded_event(&fx.admin_sock(&guid), &["corrupt ublk.json"])?;
    verify_vdev_symlinks_rw(&fx.pool_name, &["data-0", "data-1"], 0x62)?;
    stop_pool_cleanly(&fx, &mut worker3)?;
    Ok(())
}

/// Internal subprocess entrypoint for [`conformance_two_socket_auth`]; runs as
/// a dropped-privilege UID/GID set via `pre_exec` so filesystem permissions on
/// `admin.sock` (`0600`) and `mon.sock` (`0660 root:ferraid-mon`), plus
/// `Observer` role enforcement, are exercised end-to-end with zero external tools.
#[test]
#[ignore]
fn socket_auth_probe_helper() -> Result<()> {
    let Some(admin_sock) = std::env::var_os("FERRAID_DOC2_ADMIN_SOCK") else {
        return Ok(());
    };
    let Some(mon_sock) = std::env::var_os("FERRAID_DOC2_MON_SOCK") else {
        return Ok(());
    };
    let admin_sock = PathBuf::from(admin_sock);
    let mon_sock = PathBuf::from(mon_sock);
    let mode = std::env::var("FERRAID_DOC2_PROBE_MODE").unwrap_or_default();

    let assert_connect_denied = |sock: &Path, label: &str| -> Result<()> {
        match UnixStream::connect(sock) {
            Err(e) if e.kind() == ErrorKind::PermissionDenied => Ok(()),
            Err(e) => bail!(
                "{label}: expected PermissionDenied connecting to {}, got {e}",
                sock.display()
            ),
            Ok(_) => bail!("{label}: unexpected connect success on {}", sock.display()),
        }
    };

    match mode.as_str() {
        "observer" => {
            // Observer persona (`nobody:ferraid-mon`):
            // - `admin.sock` (0600) MUST deny connect at OS layer.
            assert_connect_denied(&admin_sock, "observer admin.sock")?;
            // - `mon.sock` (0660 root:ferraid-mon): Ping, Status & Events succeed.
            let ping = uds_rpc_sync(&mon_sock, RpcRequest::Ping)?;
            ensure!(
                matches!(ping.resp, RpcResponse::Pong),
                "observer Ping failed: {:?}",
                ping.resp
            );
            let st = uds_rpc_sync(&mon_sock, RpcRequest::Status)?;
            ensure!(
                matches!(st.resp, RpcResponse::Status(_)),
                "observer Status failed: {:?}",
                st.resp
            );
            let ev = uds_rpc_sync(
                &mon_sock,
                RpcRequest::Events {
                    since_seq: None,
                    limit: Some(10),
                    wait_ms: None,
                },
            )?;
            ensure!(
                matches!(ev.resp, RpcResponse::Events { .. }),
                "observer Events failed: {:?}",
                ev.resp
            );

            // Mutating RPCs on `mon.sock` MUST return PermissionDenied for Observer peers.
            let scrub = uds_rpc_sync(&mon_sock, RpcRequest::Scrub { verify_only: false })?;
            ensure!(
                matches!(
                    scrub.resp,
                    RpcResponse::Error {
                        code: RpcErrorCode::PermissionDenied,
                        ..
                    }
                ),
                "observer Scrub must fail with PermissionDenied, got {:?}",
                scrub.resp
            );
            let stop = uds_rpc_sync(
                &mon_sock,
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
                "observer Stop must fail with PermissionDenied, got {:?}",
                stop.resp
            );
        }
        "admin" => {
            // Admin persona (`root` / uid 0): reads and mutations succeed on `admin.sock`.
            let st = uds_rpc_sync(&admin_sock, RpcRequest::Status)?;
            ensure!(
                matches!(st.resp, RpcResponse::Status(_)),
                "root Admin Status failed: {:?}",
                st.resp
            );
            let scrub = uds_rpc_sync(&admin_sock, RpcRequest::Scrub { verify_only: true })?;
            ensure!(
                matches!(scrub.resp, RpcResponse::Accepted { .. }),
                "root Admin Scrub must succeed with Accepted, got {:?}",
                scrub.resp
            );
        }
        "unrelated" => {
            // Unprivileged user without `ferraid-mon` membership is denied on BOTH sockets.
            assert_connect_denied(&admin_sock, "unrelated admin.sock")?;
            assert_connect_denied(&mon_sock, "unrelated mon.sock")?;
        }
        other => bail!("unknown FERRAID_DOC2_PROBE_MODE '{other}'"),
    }

    Ok(())
}

fn spawn_socket_auth_probe(
    admin_sock: &Path,
    mon_sock: &Path,
    mode: &str,
    uid: u32,
    gid: u32,
    supp_gids: Vec<u32>,
) -> Result<()> {
    let exe = std::env::current_exe().context("resolve test binary path")?;
    let exact = module_path!()
        .split_once("::")
        .map_or("socket_auth_probe_helper".to_string(), |(_, rest)| {
            format!("{rest}::socket_auth_probe_helper")
        });
    let mut cmd = Command::new(exe);
    cmd.args(["--exact", &exact, "--ignored", "--nocapture"])
        .env("FERRAID_DOC2_ADMIN_SOCK", admin_sock)
        .env("FERRAID_DOC2_MON_SOCK", mon_sock)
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
        "two-socket auth probe mode='{mode}' failed (code {:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    Ok(())
}

/// Verify two-socket permissions (`admin.sock` = `0600 root`,
/// `mon.sock` = `0660 root:ferraid-mon`) and RPC enforcement across `root`
/// (Admin), `nobody:ferraid-mon` (Observer on `mon.sock`, denied on `admin.sock`),
/// and `nobody:nogroup` (denied on both sockets).
#[test]
#[ignore]
fn conformance_two_socket_auth() -> Result<()> {
    let mon_gid = ensure_system_group(MON_GROUP_NAME)?;

    let fx = Doc2PoolFixture::create("sockauth", 2, 1, SMALL_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;
    let mut worker = fx.spawn_foreground()?;
    fx.wait_ready(&guid, Duration::from_secs(30))?;

    let admin_sock = fx.admin_sock(&guid);
    let mon_sock = fx.mon_sock(&guid);

    let admin_meta = fs::metadata(&admin_sock)?;
    ensure!(
        admin_meta.permissions().mode() & 0o777 == 0o600 && admin_meta.uid() == 0,
        "admin.sock must be 0600 owned by root, got {:o} uid={}",
        admin_meta.permissions().mode() & 0o777,
        admin_meta.uid(),
    );
    let mon_meta = fs::metadata(&mon_sock)?;
    ensure!(
        mon_meta.permissions().mode() & 0o777 == 0o660
            && mon_meta.uid() == 0
            && mon_meta.gid() == mon_gid,
        "mon.sock must be 0660 root:{MON_GROUP_NAME} (gid {mon_gid}), got {:o} uid={} gid={}",
        mon_meta.permissions().mode() & 0o777,
        mon_meta.uid(),
        mon_meta.gid(),
    );

    // 1. `root` (uid == 0) -> Admin on `admin.sock`: reads and mutations succeed.
    spawn_socket_auth_probe(&admin_sock, &mon_sock, "admin", 0, 0, Vec::new())?;

    // 2. `nobody:ferraid-mon` -> denied on `admin.sock`, Observer on `mon.sock`.
    spawn_socket_auth_probe(
        &admin_sock,
        &mon_sock,
        "observer",
        NOBODY_UID,
        NOBODY_GID,
        vec![mon_gid],
    )?;

    // 3. `nobody:nogroup` -> denied on BOTH `admin.sock` and `mon.sock`.
    spawn_socket_auth_probe(
        &admin_sock,
        &mon_sock,
        "unrelated",
        NOBODY_UID,
        NOBODY_GID,
        Vec::new(),
    )?;

    stop_pool_cleanly(&fx, &mut worker)?;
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

/// `ferraid@<pool>.service` start verifying `READY=1` fires strictly after
/// recovery + symlink creation, and `Restart=on-failure` recovers cleanly from
/// simulated worker kill.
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

    let main_pid_1: u32 = systemctl_show_prop(&unit_instance, "MainPID")?
        .parse()
        .context("parse MainPID after start")?;
    ensure!(main_pid_1 > 0, "expected active MainPID after READY=1");

    // Immediately after READY=1: recovery MUST already be done and symlinks MUST exist!
    let st1 = match uds_rpc_sync(&fx.admin_sock(&guid), RpcRequest::Status)?.resp {
        RpcResponse::Status(s) => s,
        other => bail!("unexpected Status after READY=1: {other:?}"),
    };
    ensure!(
        st1.status.last_job(OpKind::Resync).is_some(),
        "READY=1 fired before dirty-region recovery completed"
    );
    let symlink_d0 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/data-0", fx.pool_name));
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
        let active = systemctl_show_prop(&unit_instance, "ActiveState")?;
        let pid: u32 = systemctl_show_prop(&unit_instance, "MainPID")?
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

/// Systemd `WatchdogSec=5s` kill/restart when the worker is `SIGSTOP`ped
/// (wedged coordinator stops answering `CoordHandle::heartbeat`), preserving
/// an active XFS mount via `UBLK_F_USER_RECOVERY`.
#[test]
#[ignore]
fn conformance_systemd_watchdog_wedged_restart() -> Result<()> {
    ensure!(
        Path::new("/run/systemd/system").is_dir(),
        "conformance_systemd_watchdog_wedged_restart requires systemd as PID 1"
    );

    let fx = Doc2PoolFixture::create("wdtest", 2, 1, 400 << 20)?;
    let guid = fx.find_pool_guid()?;

    let template_name = "ferraid-wd-conformance@.service";
    let unit_file = PathBuf::from("/run/systemd/system").join(template_name);
    let unit_body = format!(
        "[Unit]\n\
         Description=Ferraid watchdog conformance pool %i\n\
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
         WatchdogSec=5s\n\
         TimeoutStartSec=120s\n\
         TimeoutStopSec=3s\n\
         KillMode=process\n",
        run_dir = fx.run_dir.display(),
        var_dir = fx.var_dir.display(),
        bin = fx.ferraid_bin.display(),
    );
    fs::write(&unit_file, unit_body)?;
    let unit_instance = format!("ferraid-wd-conformance@{guid}.service");
    let _guard = SystemdUnitGuard {
        unit_instance: unit_instance.clone(),
        unit_file,
    };

    run_cmd_ok(Command::new("systemctl").arg("daemon-reload"))?;
    run_cmd_ok(Command::new("systemctl").args(["start", &unit_instance]))?;

    let main_pid_1: u32 = systemctl_show_prop(&unit_instance, "MainPID")?
        .parse()
        .context("parse MainPID #1")?;
    let st1 = fx.wait_ready(&guid, Duration::from_secs(30))?;
    let dev_ids: Vec<i32> = st1.vdevs.iter().map(|v| v.dev_id).collect();

    let symlink_d0 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/data-0", fx.pool_name));
    ferraid_test::fs::mkfs(&symlink_d0, ferraid_test::fs::FsType::Xfs)?;
    let mp = tempfile::tempdir()?;
    let mnt = ferraid_test::fs::mount(&symlink_d0, mp.path())?;
    let marker_path = mp.path().join("watchdog.bin");
    let marker_bytes = vec![0x7Au8; 64 * 1024];
    {
        let mut f = fs::File::create(&marker_path)?;
        f.write_all(&marker_bytes)?;
        f.sync_all()?;
    }

    // Freeze the worker completely; TimeoutStopSec=3s guarantees SIGKILL follows
    // WatchdogSec=5s SIGABRT instead of stalling for 60s.
    unsafe {
        libc::kill(main_pid_1 as libc::pid_t, libc::SIGSTOP);
    }

    let deadline = Instant::now() + Duration::from_secs(35);
    let main_pid_2 = loop {
        let active = systemctl_show_prop(&unit_instance, "ActiveState")?;
        let pid: u32 = systemctl_show_prop(&unit_instance, "MainPID")?
            .parse()
            .unwrap_or(0);
        let restarts: u32 = systemctl_show_prop(&unit_instance, "NRestarts")?
            .parse()
            .unwrap_or(0);
        if active == "active" && pid > 0 && pid != main_pid_1 && restarts >= 1 {
            break pid;
        }
        ensure!(
            Instant::now() < deadline,
            "systemd watchdog did not restart {unit_instance} (state={active}, pid={pid}, restarts={restarts})"
        );
        std::thread::sleep(Duration::from_millis(250));
    };

    let st2 = fx.wait_ready(&guid, Duration::from_secs(30))?;
    ensure!(st2.pid == main_pid_2 && st2.boot_id != st1.boot_id);
    assert_eq!(fs::read(&marker_path)?, marker_bytes);
    mnt.unmount()?;
    run_cmd_ok(Command::new("systemctl").args(["stop", &unit_instance]))?;
    ferraid_test::harness::wait_devices_gone(&dev_ids, Duration::from_secs(15));
    Ok(())
}

/// Stopping a `ferraid serve` systemd unit mid-recovery (`systemctl start --no-block`
/// followed by `systemctl stop` while `ArrayState::Resyncing`) exits cleanly
/// with zero leaked `/dev/ublkb*` and lets the next start complete recovery.
#[test]
#[ignore]
fn conformance_stop_during_boot_recovery() -> Result<()> {
    use ferraid_datapath::disk::pool_lock::{admin_sock_path, meta_json_path};
    use ferraid_proto::status::ArrayState;
    use ferraid_test::harness::{
        DmDevice, blockdev_getsz, dm_target_available, read_dev, unique_name, wait_devices_gone,
        write_marker,
    };

    ensure!(
        Path::new("/run/systemd/system").is_dir(),
        "conformance_stop_during_boot_recovery requires systemd as PID 1"
    );
    ensure!(
        dm_target_available("delay"),
        "dm-delay target unavailable in this kernel"
    );

    let binary = find_ferraid_binary()?;
    let scratch = tempfile::Builder::new()
        .prefix("ferraid-stopboot-")
        .tempdir_in(ferraid_test::scratch_base())?;
    let run_dir_guard = create_short_run_dir()?;
    let run_dir = run_dir_guard.path().to_path_buf();
    let var_dir = scratch.path().join("var");
    let host_dir = var_dir.join("pools");
    fs::create_dir_all(&host_dir)?;

    let d0_img = scratch.path().join("d0.img");
    let p0_img = scratch.path().join("p0.img");
    create_sized_file(&d0_img, 64 << 20)?;
    create_sized_file(&p0_img, 64 << 20)?;
    let l_d0 = LoopDev::attach_raw(&d0_img)?;
    let l_p0 = LoopDev::attach_raw(&p0_img)?;
    let p0_sectors = blockdev_getsz(l_p0.path())?;
    let dm_p0 = DmDevice::linear(&unique_name("stopboot_p0"), l_p0.path(), p0_sectors)?;
    let lin_p0 = format!("0 {p0_sectors} linear {} 0", l_p0.path().display());
    let delay_p0 = format!(
        "0 {p0_sectors} delay {} 0 0 {} 0 100",
        l_p0.path().display(),
        l_p0.path().display()
    );

    let mut create_cmd = Command::new(&binary);
    create_cmd
        .env("FERRAID_RUN_DIR", &run_dir)
        .env("FERRAID_VAR_DIR", &var_dir)
        .args([
            "pool",
            "create",
            "stopboot",
            "--yes",
            "--region-size",
            "65536",
            "--data",
            l_d0.path().to_str().unwrap(),
            "--parity",
            dm_p0.path().to_str().unwrap(),
            "--host-config-dir",
            host_dir.to_str().unwrap(),
            "--run-dir",
            run_dir.to_str().unwrap(),
        ]);
    run_cmd_ok(&mut create_cmd)?;

    let guid_hex = fs::read_dir(&host_dir)?
        .flatten()
        .find_map(|e| e.file_name().into_string().ok())
        .context("find stopboot pool guid")?;
    let guid = ferraid_core::meta::Guid::parse(&guid_hex).context("parse guid")?;

    let unit_file = PathBuf::from("/run/systemd/system/ferraid-stopboot-conformance@.service");
    let unit_body = format!(
        "[Unit]\n\
         Description=Ferraid stop-during-boot conformance %i\n\
         [Service]\n\
         Type=notify\n\
         NotifyAccess=main\n\
         Environment=FERRAID_RUN_DIR={run_dir}\n\
         Environment=FERRAID_VAR_DIR={var_dir}\n\
         ExecStart={bin} serve %i --run-dir {run_dir}\n\
         TimeoutStartSec=120s\n\
         TimeoutStopSec=30s\n\
         KillMode=process\n",
        run_dir = run_dir.display(),
        var_dir = var_dir.display(),
        bin = binary.display(),
    );
    fs::write(&unit_file, unit_body)?;
    let unit_instance = format!("ferraid-stopboot-conformance@{guid_hex}.service");
    let _guard = SystemdUnitGuard {
        unit_instance: unit_instance.clone(),
        unit_file,
    };
    run_cmd_ok(Command::new("systemctl").arg("daemon-reload"))?;

    // First boot: dirty multiple regions, SIGKILL worker so recovery is required.
    run_cmd_ok(Command::new("systemctl").args(["start", &unit_instance]))?;
    let pid1: u32 = systemctl_show_prop(&unit_instance, "MainPID")?.parse()?;
    let vdev0 = PathBuf::from("/dev/disk/by-ferraid/stopboot/data-0");
    let mark = vec![0x33u8; 4096];
    for r in 0..24u64 {
        write_marker(&vdev0, r * 65536, &mark)?;
    }
    let st_pre = match uds_rpc_sync(&admin_sock_path(&run_dir, guid), RpcRequest::Status)?.resp {
        RpcResponse::Status(s) => s,
        other => bail!("unexpected Status: {other:?}"),
    };
    let dev_ids: Vec<i32> = st_pre.vdevs.iter().map(|v| v.dev_id).collect();
    unsafe {
        libc::kill(pid1 as libc::pid_t, libc::SIGKILL);
    }
    let _ = Command::new("systemctl")
        .args(["stop", &unit_instance])
        .status();
    cleanup_quiesced_in_run_dir(&run_dir);
    wait_devices_gone(&dev_ids, Duration::from_secs(15));

    // Pace parity writes during recovery so `ArrayState::Resyncing` is observable.
    dm_p0.reload(&delay_p0)?;
    run_cmd_ok(Command::new("systemctl").args(["start", "--no-block", &unit_instance]))?;

    let admin_sock = admin_sock_path(&run_dir, guid);
    let rec_deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Ok(reply) = uds_rpc_sync(&admin_sock, RpcRequest::Status)
            && let RpcResponse::Status(s) = reply.resp
            && (s.status.state == ArrayState::Resyncing || s.status.op(OpKind::Resync).is_some())
        {
            break;
        }
        ensure!(
            Instant::now() < rec_deadline,
            "did not observe ArrayState::Resyncing"
        );
        std::thread::sleep(Duration::from_millis(50));
    }

    // Stop cleanly mid-recovery; verify clean exit + unlinked sockets/meta + no leaked ublkb.
    run_cmd_ok(Command::new("systemctl").args(["stop", &unit_instance]))?;
    ensure!(
        !admin_sock.exists(),
        "admin.sock leaked after stop-during-boot"
    );
    ensure!(
        !meta_json_path(&run_dir, guid).exists(),
        "meta.json leaked after stop-during-boot"
    );
    wait_devices_gone(&dev_ids, Duration::from_secs(10));

    // Heal DM and verify full restart finishes recovery and preserves markers.
    dm_p0.reload(&lin_p0)?;
    run_cmd_ok(Command::new("systemctl").args(["start", &unit_instance]))?;
    let st_post = match uds_rpc_sync(&admin_sock, RpcRequest::Status)?.resp {
        RpcResponse::Status(s) => s,
        other => bail!("unexpected post-recovery Status: {other:?}"),
    };
    ensure!(st_post.status.last_job(OpKind::Resync).is_some());
    assert_eq!(read_dev(&vdev0, 0, 4096)?, mark);
    ferraid_test::harness::scrub_assert_zero(&admin_sock, "stop-during-boot recovery")?;
    run_cmd_ok(Command::new("systemctl").args(["stop", &unit_instance]))?;
    Ok(())
}

fn wait_loop_part(loop_path: &Path, part_num: u32) -> Result<PathBuf> {
    wait_part_node(loop_path, part_num, false)
}

/// While the daemon holds whole-disk members with `O_DIRECT | O_EXCL`, direct
/// mounting of child partition `p1` must fail as busy; after a clean stop,
/// immediately mounting `p1` (with no `drop_caches` or `blockdev --flushbufs`)
/// must see the exact fsynced XFS data written through the ublk vdev.
#[test]
#[ignore]
fn live_daemon_o_excl_blocks_child_partition_mount_and_post_stop_mount_sees_xfs_data() -> Result<()>
{
    let fx = Doc2PoolFixture::create("oexcltest", 2, 1, XFS_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;
    let mut worker = fx.spawn_foreground()?;
    fx.wait_ready(&guid, Duration::from_secs(30))?;

    let symlink_data0 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/data-0", fx.pool_name));
    ensure!(
        symlink_data0.exists(),
        "expected stable symlink {} to exist",
        symlink_data0.display()
    );

    test_fs::mkfs(&symlink_data0, FsType::Xfs)?;

    let mnt_vdev = fx.dir().join("vdev_xfs_mnt");
    let mnt_direct = fx.dir().join("direct_p1_mnt");
    fs::create_dir_all(&mnt_vdev)?;
    fs::create_dir_all(&mnt_direct)?;

    let payload_name = "o-excl-persistence.bin";
    let payload: Vec<u8> = (0u32..(256 * 1024))
        .map(|i| (i.wrapping_mul(31).wrapping_add(17) & 0xff) as u8)
        .collect();

    let vdev_guard = test_fs::mount(&symlink_data0, &mnt_vdev)?;
    {
        let mut f = fs::File::create(mnt_vdev.join(payload_name))
            .context("create payload file on mounted ublk XFS vdev")?;
        f.write_all(&payload)
            .context("write payload file on mounted ublk XFS vdev")?;
        f.sync_all()
            .context("fsync payload file on mounted ublk XFS vdev")?;
    }
    vdev_guard.unmount()?;

    // While the daemon is still running, mounting the kernel child partition
    // directly MUST fail because the daemon holds the whole disk with O_EXCL.
    let p1_dev = wait_loop_part(fx.data_loops[0].path(), 1)?;
    let busy_mount = run_cmd(Command::new("mount").arg(&p1_dev).arg(&mnt_direct))?;
    let stdout = String::from_utf8_lossy(&busy_mount.stdout);
    let stderr = String::from_utf8_lossy(&busy_mount.stderr);
    if busy_mount.status.success() {
        let _ = Command::new("umount").arg(&mnt_direct).status();
        bail!(
            "direct mount of {} succeeded while daemon held whole disk {} with O_EXCL\nstdout: {stdout}\nstderr: {stderr}",
            p1_dev.display(),
            fx.data_loops[0].path().display(),
        );
    }
    let stderr_lower = stderr.to_ascii_lowercase();
    ensure!(
        stderr_lower.contains("busy")
            || stderr_lower.contains("already mounted")
            || stderr_lower.contains("ebusy")
            || stderr_lower.contains("can't open blockdev"),
        "expected direct mount of {} to fail with busy/already-mounted/EBUSY/can't open blockdev, got status {:?}:\nstdout: {stdout}\nstderr: {stderr}",
        p1_dev.display(),
        busy_mount.status.code(),
    );

    stop_pool_cleanly(&fx, &mut worker)?;

    // Immediately mount child partition p1 directly with no `drop_caches` or
    // `blockdev --flushbufs`, proving O_DIRECT avoided stale page-cache data.
    let direct_guard = test_fs::mount(&p1_dev, &mnt_direct)?;
    let read_back = fs::read(mnt_direct.join(payload_name))
        .context("read payload from directly mounted child partition after daemon stop")?;
    ensure!(
        read_back == payload,
        "direct child-partition read-back mismatch ({} bytes vs {} bytes expected)",
        read_back.len(),
        payload.len(),
    );
    direct_guard.unmount()?;
    Ok(())
}

/// End-to-end KVM VM conformance for growing a pool with a larger `--data` disk
/// over non-zero garbage pre-filled in `parity-0`'s upper tail:
/// 1. Existing mounted ext4 on `data-0` serves immediately while `data-1` is
///    withheld during online background `Clear` (Payload + ParityTail).
/// 2. Background `Clear` zeroes `data-1` AND `parity-0`'s garbage tail, promotes
///    `data-1` (`Clearing -> Ok`), and late-attaches `/dev/disk/by-ferraid/<pool>/data-1`.
/// 3. `mkfs.ext4` + mount + I/O spanning into `data-1`'s grown tail + `verify`
///    passes with 0 mismatches!
#[test]
#[ignore]
fn conformance_online_clear_grow_over_nonzero_parity_tail_and_late_attach() -> Result<()> {
    use ferraid_core::array::DiskHealth;
    use ferraid_core::meta::{MemberRole, MemberState};
    use ferraid_datapath::disk::host_config::{CONFIG_IMG_FILENAME, read_verified_config_img};
    use ferraid_datapath::disk::member_format::find_member_gpt_layout;
    use std::os::unix::fs::FileExt;

    let small_bytes = SMALL_DISK_BYTES; // 96 MiB
    let large_bytes = 160u64 << 20; // 160 MiB
    let fx = Doc2PoolFixture::create_with_sizes("cleargrow", &[small_bytes], &[large_bytes])?;
    let guid = fx.find_pool_guid()?;

    // 1. Boot, format ext4 on data-0, write verified workload, unmount, stop cleanly.
    let base_cfg = WorkloadConfig {
        seed: 2029,
        num_files: 16,
        min_file_size: 4096,
        max_file_size: 128 * 1024,
    };
    let symlink_d0 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/data-0", fx.pool_name));
    let symlink_d1 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/data-1", fx.pool_name));
    let mnt_d0 = fx.dir().join("mnt_d0");
    let mnt_d1 = fx.dir().join("mnt_d1");
    fs::create_dir_all(&mnt_d0)?;
    fs::create_dir_all(&mnt_d1)?;
    {
        let mut w1 = fx.spawn_serve()?;
        fx.wait_ready(&guid, Duration::from_secs(30))?;
        test_fs::mkfs(&symlink_d0, FsType::Ext4)?;
        let g0 = test_fs::mount(&symlink_d0, &mnt_d0)?;
        workload::run_workload(&mnt_d0, &base_cfg)?;
        g0.unmount()?;
        stop_pool_cleanly(&fx, &mut w1)?;
    }

    // 2. Pre-fill parity-0's upper tail [old_parity_cover .. parity_payload_len)
    //    directly on the parity loop device with explicit 0xA5 non-zero garbage.
    let cfg_img = fx
        .var_dir
        .join("pools")
        .join(&guid)
        .join(CONFIG_IMG_FILENAME);
    let old_cover = read_verified_config_img(&cfg_img)
        .ok_or_else(|| anyhow!("missing verified config.img at {}", cfg_img.display()))?
        .meta
        .parity_cover();
    let p0_layout = find_member_gpt_layout(fx.parity_loops[0].path())?
        .ok_or_else(|| anyhow!("missing GPT layout on parity-0"))?;
    ensure!(
        p0_layout.payload_len > old_cover,
        "parity-0 payload_len ({}) must exceed old_cover ({old_cover})",
        p0_layout.payload_len
    );
    {
        let p0_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(fx.parity_loops[0].path())
            .context("open parity-0 loop device to pre-fill tail garbage")?;
        let chunk = vec![0xA5u8; 1 << 20];
        let mut written = 0u64;
        let tail_len = p0_layout.payload_len - old_cover;
        while written < tail_len {
            let n = ((tail_len - written) as usize).min(chunk.len());
            p0_file.write_all_at(&chunk[..n], p0_layout.payload_start + old_cover + written)?;
            written += n as u64;
        }
        p0_file.sync_all()?;
        let mut check = vec![0u8; 4096];
        p0_file.read_exact_at(&mut check, p0_layout.payload_start + old_cover)?;
        ensure!(
            check.iter().all(|&b| b == 0xA5),
            "parity tail pre-fill failed"
        );
    }

    // 3. Offline `ferraid disk add --data` with a larger 160 MiB disk (also
    //    containing non-zero bytes inside payload) using default online `Clear`.
    let new_d1_img = fx.dir().join("data1_large.img");
    create_sized_file(&new_d1_img, large_bytes)?;
    let new_d1_loop = LoopDev::attach(&new_d1_img, true)?;
    {
        let f = OpenOptions::new().write(true).open(new_d1_loop.path())?;
        // Write non-zero bytes past GPT/FS signature offsets so blank probe passes
        // and Clear must actually zero the payload.
        f.write_all_at(&vec![0x5Cu8; 1 << 20], 4 << 20)?;
        f.sync_all()?;
    }
    let add_out = run_cmd_ok(
        fx.cmd()
            .args(["disk", "add", &fx.pool_name, "--data"])
            .arg(new_d1_loop.path())
            .args(["--run-dir"])
            .arg(&fx.run_dir)
            .arg("--yes"),
    )?;
    ensure!(
        add_out.contains("added data disk data-1") && add_out.contains("committed as clearing"),
        "unexpected disk add output:\n{add_out}"
    );

    // 4. Start pool: data-0 serves immediately with clean=true; mount data-0 R/W
    //    and issue live I/O while data-1 clears and late-attaches!
    let mut w2 = fx.spawn_serve()?;
    let st_boot = fx.wait_ready(&guid, Duration::from_secs(30))?;
    ensure!(
        st_boot
            .status
            .last_job(OpKind::Resync)
            .and_then(|j| j.recovery_report())
            .is_some_and(|r| r.was_clean),
        "growing with online Clearing must boot clean (0 blocking parity recovery)"
    );
    let g0 = test_fs::mount(&symlink_d0, &mnt_d0)?;
    workload::verify_workload(&mnt_d0, &base_cfg)?;
    {
        let mut f = fs::File::create(mnt_d0.join("live_during_clear.bin"))?;
        f.write_all(b"served-immediately-while-clearing")?;
        f.sync_all()?;
    }

    // 5. Wait for background `Clear` to complete and `data-1` to late-attach.
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let st = match uds_rpc_sync(&fx.admin_sock(&guid), RpcRequest::Status)?.resp {
            RpcResponse::Status(s) => s,
            other => bail!("unexpected Status: {other:?}"),
        };
        let all_ok = st
            .status
            .members
            .iter()
            .filter(|m| m.role == MemberRole::Data)
            .all(|m| m.state == MemberState::Ok && m.health == DiskHealth::Healthy);
        if all_ok
            && st.vdevs.len() == 2
            && st.status.op(OpKind::Clear).is_none()
            && symlink_d1.exists()
        {
            break;
        }
        ensure!(
            Instant::now() < deadline,
            "timed out waiting for data-1 clear + late-attach: {st:?}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }

    // Confirm `ublk.json` now records BOTH data-0 and data-1 in numeric slot order.
    let ublk_tbl: UblkRecoveryTable =
        read_ublk_table(&fx.pool_run_dir(&guid).join("ublk.json"))?
            .ok_or_else(|| anyhow!("missing ublk.json after late-attach"))?;
    let labels: Vec<&str> = ublk_tbl.devices.iter().map(|d| d.label.as_str()).collect();
    ensure!(
        labels == vec!["data-0", "data-1"],
        "ublk.json must list [data-0, data-1] in slot order, got {labels:?}"
    );

    // 6. `mkfs.ext4` on late-attached `data-1`, mount it, write workload + a
    //    file large enough to populate blocks past `old_cover`, and assert
    //    `ferraid scrub --verify-only` reports 0 mismatches!
    test_fs::mkfs(&symlink_d1, FsType::Ext4)?;
    let g1 = test_fs::mount(&symlink_d1, &mnt_d1)?;
    let grown_cfg = WorkloadConfig {
        seed: 2030,
        num_files: 16,
        min_file_size: 4096,
        max_file_size: 128 * 1024,
    };
    workload::run_workload(&mnt_d1, &grown_cfg)?;
    {
        // Write 110 MiB to force allocations well into [old_cover..160 MiB).
        let mut f = fs::File::create(mnt_d1.join("tail_span.bin"))?;
        let block = vec![0x6Du8; 1 << 20];
        for _ in 0..110 {
            f.write_all(&block)?;
        }
        f.sync_all()?;
    }

    run_verify_zero_mismatches(&fx, &guid)?;
    workload::verify_workload(&mnt_d0, &base_cfg)?;
    workload::verify_workload(&mnt_d1, &grown_cfg)?;

    g1.unmount()?;
    g0.unmount()?;
    stop_pool_cleanly(&fx, &mut w2)?;
    Ok(())
}

/// End-to-end KVM VM conformance for `ferraid disk add --parity` (P -> P+Q):
/// instant online boot (`clean=true`), mounted ext4 serves immediately while
/// background `SyncParity` fills `parity-1` (`Q`), `verify` reports 0 mismatches,
/// and newly synced `Q` accurately reconstructs `data-0` when `data-0` + `parity-0`
/// are both failed!
#[test]
#[ignore]
fn conformance_online_parity_add_sync_and_verify() -> Result<()> {
    use ferraid_core::array::DiskHealth;
    use ferraid_core::meta::{MemberRole, MemberState};
    use std::os::unix::fs::FileExt;

    let fx = Doc2PoolFixture::create("syncqvm", 2, 1, SMALL_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;
    let symlink_d0 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/data-0", fx.pool_name));
    let mnt_d0 = fx.dir().join("mnt_d0");
    fs::create_dir_all(&mnt_d0)?;
    let base_cfg = WorkloadConfig {
        seed: 2031,
        num_files: 16,
        min_file_size: 4096,
        max_file_size: 128 * 1024,
    };

    // 1. Seed ext4 workload on data-0 and stop cleanly.
    {
        let mut w1 = fx.spawn_serve()?;
        fx.wait_ready(&guid, Duration::from_secs(30))?;
        test_fs::mkfs(&symlink_d0, FsType::Ext4)?;
        let g0 = test_fs::mount(&symlink_d0, &mnt_d0)?;
        workload::run_workload(&mnt_d0, &base_cfg)?;
        g0.unmount()?;
        stop_pool_cleanly(&fx, &mut w1)?;
    }

    // 2. Offline `ferraid disk add --parity` with a fresh Q disk pre-filled with
    //    non-zero bytes past GPT headers.
    let q_img = fx.dir().join("parity1_q.img");
    create_sized_file(&q_img, SMALL_DISK_BYTES)?;
    let q_loop = LoopDev::attach(&q_img, true)?;
    {
        let f = OpenOptions::new().write(true).open(q_loop.path())?;
        f.write_all_at(&vec![0xE3u8; 1 << 20], 4 << 20)?;
        f.sync_all()?;
    }
    run_cmd_ok(
        fx.cmd()
            .args(["disk", "add", &fx.pool_name, "--parity"])
            .arg(q_loop.path())
            .args(["--run-dir"])
            .arg(&fx.run_dir)
            .arg("--yes"),
    )?;

    // 3. Boot: must come online immediately (`clean=true`), serving mounted ext4
    //    while background `SyncParity` populates Q!
    let mut w2 = fx.spawn_serve()?;
    let st_boot = fx.wait_ready(&guid, Duration::from_secs(30))?;
    ensure!(
        st_boot
            .status
            .last_job(OpKind::Resync)
            .and_then(|j| j.recovery_report())
            .is_some_and(|r| r.was_clean),
        "adding --parity must boot clean (0 blocking boot recovery)"
    );
    let g0 = test_fs::mount(&symlink_d0, &mnt_d0)?;
    workload::verify_workload(&mnt_d0, &base_cfg)?;
    {
        let mut f = fs::File::create(mnt_d0.join("during_sync_q.bin"))?;
        f.write_all(b"written-while-q-syncing")?;
        f.sync_all()?;
    }

    // 4. Wait for background `SyncParity` to promote `parity-1` -> `Ok` + `Healthy`.
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let st = match uds_rpc_sync(&fx.admin_sock(&guid), RpcRequest::Status)?.resp {
            RpcResponse::Status(s) => s,
            other => bail!("unexpected Status: {other:?}"),
        };
        let parities_ok = st
            .status
            .members
            .iter()
            .filter(|m| m.role == MemberRole::Parity)
            .filter(|m| m.state == MemberState::Ok && m.health == DiskHealth::Healthy)
            .count();
        if parities_ok == 2 && st.status.op(OpKind::SyncParity).is_none() {
            break;
        }
        ensure!(
            Instant::now() < deadline,
            "timed out waiting for SyncParity to finish: {st:?}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }

    // 5. Full `verify` reports 0 mismatches.
    run_verify_zero_mismatches(&fx, &guid)?;
    g0.unmount()?;

    // 6. Fail BOTH `data-0` AND `parity-0` online, then remount `data-0` R/O
    //    (with drop_caches) proving newly synced `Q` alone reconstructs all data!
    run_cmd_ok(
        fx.cmd()
            .args(["disk", "fail", &fx.pool_name, "data-0", "--run-dir"])
            .arg(&fx.run_dir)
            .arg("--yes"),
    )?;
    run_cmd_ok(
        fx.cmd()
            .args(["disk", "fail", &fx.pool_name, "parity-0", "--run-dir"])
            .arg(&fx.run_dir)
            .arg("--yes"),
    )?;
    let _ = fs::write("/proc/sys/vm/drop_caches", b"3\n");
    let g0_ro = test_fs::mount_ro(&symlink_d0, &mnt_d0)?;
    workload::verify_workload(&mnt_d0, &base_cfg)?;
    ensure!(
        fs::read(mnt_d0.join("during_sync_q.bin"))? == b"written-while-q-syncing",
        "file written during SyncParity must reconstruct via Q alone"
    );
    g0_ro.unmount()?;
    stop_pool_cleanly(&fx, &mut w2)?;
    Ok(())
}

/// `UBLK_F_USER_RECOVERY` daemon restart BOTH *during* online `Clear` (with
/// middle slot `data-1` withheld while `data-0` and `data-2` stay exposed and
/// `data-0` stays mounted R/W under active writes) AND *after* `data-1`
/// late-attaches (both `data-0` and `data-1` mounted R/W, zero `-EIO`,
/// identical `dev_id`s, numeric-slot-ordered `ublk.json`, 0 verify mismatches).
#[test]
#[ignore]
fn conformance_ublk_user_recovery_during_clear_and_after_late_attach() -> Result<()> {
    use ferraid_core::array::DiskHealth;
    use ferraid_core::meta::{MemberRole, MemberState};
    use ferraid_test::harness::{DmDevice, blockdev_getsz, dm_target_available, unique_name};

    ensure!(
        dm_target_available("delay"),
        "dm-delay target unavailable in this kernel"
    );

    // 1. Create a 3D + 1P pool, populate ext4 on data-0, fail & remove middle
    //    slot `data-1` so `data-0` and `data-2` stay active while slot 1 is free.
    let fx = Doc2PoolFixture::create("ublkclr", 3, 1, SMALL_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;
    let symlink_d0 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/data-0", fx.pool_name));
    let symlink_d1 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/data-1", fx.pool_name));
    let symlink_d2 = PathBuf::from(format!("/dev/disk/by-ferraid/{}/data-2", fx.pool_name));
    let mnt_d0 = fx.dir().join("mnt_d0");
    let mnt_d1 = fx.dir().join("mnt_d1");
    fs::create_dir_all(&mnt_d0)?;
    fs::create_dir_all(&mnt_d1)?;

    let base_cfg = WorkloadConfig {
        seed: 2032,
        num_files: 16,
        min_file_size: 4096,
        max_file_size: 128 * 1024,
    };
    {
        let mut w0 = fx.spawn_serve()?;
        fx.wait_ready(&guid, Duration::from_secs(30))?;
        test_fs::mkfs(&symlink_d0, FsType::Ext4)?;
        let g0 = test_fs::mount(&symlink_d0, &mnt_d0)?;
        workload::run_workload(&mnt_d0, &base_cfg)?;
        g0.unmount()?;
        run_cmd_ok(
            fx.cmd()
                .args(["disk", "fail", &fx.pool_name, "data-1", "--run-dir"])
                .arg(&fx.run_dir)
                .arg("--yes"),
        )?;
        stop_pool_cleanly(&fx, &mut w0)?;
    }
    run_cmd_ok(
        fx.cmd()
            .args(["disk", "remove", &fx.pool_name, "data-1", "--run-dir"])
            .arg(&fx.run_dir)
            .arg("--yes"),
    )?;
    // Re-sync parity cleanly across [data-0, data-2] so adding Clearing data-1 boots clean.
    {
        let mut w_resync = fx.spawn_serve()?;
        fx.wait_ready(&guid, Duration::from_secs(60))?;
        stop_pool_cleanly(&fx, &mut w_resync)?;
    }

    // 2. Attach a fresh backing disk for middle slot `data-1` wrapped in a
    //    `DmDevice` (`linear` during `disk add`, switched to `delay` so `Clear`
    //    stays reliably in flight across SIGKILL #1).
    let d1_img = fx.dir().join("data1_clear.img");
    create_sized_file(&d1_img, SMALL_DISK_BYTES)?;
    let l_d1 = LoopDev::attach_raw(&d1_img)?;
    let d1_sectors = blockdev_getsz(l_d1.path())?;
    let dm_d1 = DmDevice::linear(&unique_name("ublkclr_d1"), l_d1.path(), d1_sectors)?;
    let lin_d1 = format!("0 {d1_sectors} linear {} 0", l_d1.path().display());
    let delay_d1 = format!(
        "0 {d1_sectors} delay {} 0 0 {} 0 40",
        l_d1.path().display(),
        l_d1.path().display()
    );

    let add_out = run_cmd_ok(
        fx.cmd()
            .args(["disk", "add", &fx.pool_name, "--data"])
            .arg(dm_d1.path())
            .args(["--run-dir"])
            .arg(&fx.run_dir)
            .arg("--yes"),
    )?;
    ensure!(
        add_out.contains("added data disk data-1") && add_out.contains("committed as clearing"),
        "expected middle slot data-1 committed as clearing:\n{add_out}"
    );

    // Throttle writes to `data-1` so `Clear` is guaranteed in flight across SIGKILL #1.
    dm_d1.reload(&delay_d1)?;

    let ublk_path = fx.pool_run_dir(&guid).join("ublk.json");
    // On any early `?`, force-delete quiesced ublk devices BEFORE `MountGuard::drop`
    // unmounts `g0`/`g1` (preventing kernel D-state `umount` hangs if a restart fails),
    // and keep `active_worker` alive until mounts are unmounted.
    struct QuiescedCleanupGuard(Option<PathBuf>);
    impl Drop for QuiescedCleanupGuard {
        fn drop(&mut self) {
            if let Some(ref run_dir) = self.0 {
                cleanup_quiesced_in_run_dir(run_dir);
            }
        }
    }
    let mut active_worker: Option<ChildGuard> = Some(fx.spawn_serve()?);
    let st1 = fx.wait_ready_worker(
        &guid,
        active_worker.as_mut().unwrap(),
        Duration::from_secs(30),
    )?;
    ensure!(
        st1.vdevs.len() == 2 && st1.status.op(OpKind::Clear).is_some(),
        "expected 2 exposed vdevs (data-0, data-2) with Clear in flight, got: {st1:?}"
    );
    ensure!(
        symlink_d0.exists() && symlink_d2.exists() && !symlink_d1.exists(),
        "data-0 and data-2 must exist while Clearing middle slot data-1 is withheld"
    );

    let tbl_during: UblkRecoveryTable =
        read_ublk_table(&ublk_path)?.ok_or_else(|| anyhow!("missing ublk.json during Clear"))?;
    ensure!(
        tbl_during.recovery_reissue,
        "kernel/worker must enable UBLK_F_USER_RECOVERY_REISSUE"
    );
    let labels_during: Vec<&str> = tbl_during
        .devices
        .iter()
        .map(|d| d.label.as_str())
        .collect();
    ensure!(
        labels_during == vec!["data-0", "data-2"],
        "ublk.json during Clear must list only [data-0, data-2], got {labels_during:?}"
    );

    // 3. Mount `data-0` R/W with active writes, then SIGKILL worker #1 DURING Clear!
    let g0 = test_fs::mount(&symlink_d0, &mnt_d0)?;
    let mut abort_cleanup = QuiescedCleanupGuard(Some(fx.run_dir.clone()));
    {
        let mut f = fs::File::create(mnt_d0.join("before_sigkill_during_clear.bin"))?;
        f.write_all(b"live-before-clear-sigkill")?;
        f.sync_all()?;
    }

    active_worker.take().unwrap().kill_sigkill_and_wait()?;
    active_worker = Some(fx.spawn_serve()?);
    let st2 = fx.wait_ready_worker(
        &guid,
        active_worker.as_mut().unwrap(),
        Duration::from_secs(60),
    )?;
    ensure!(st2.pid != st1.pid && st2.boot_id != st1.boot_id);
    ensure!(
        st2.vdevs.len() == 2
            && tbl_during.devices.iter().all(|d| {
                st2.vdevs
                    .iter()
                    .any(|v| v.label == d.label && v.dev_id == d.dev_id)
            }),
        "UBLK_F_USER_RECOVERY during Clear must preserve [data-0, data-2] dev_ids: vdevs={:?} table={:?}",
        st2.vdevs,
        tbl_during.devices
    );
    ensure!(
        !symlink_d1.exists() && st2.status.op(OpKind::Clear).is_some(),
        "middle slot data-1 must remain withheld while Clear resumes after SIGKILL"
    );
    {
        let events: Vec<ArrayEvent> = match uds_rpc_sync(
            &fx.admin_sock(&guid),
            RpcRequest::Events {
                since_seq: None,
                limit: None,
                wait_ms: None,
            },
        )?
        .resp
        {
            RpcResponse::Events { events, .. } => events,
            other => bail!("unexpected Events: {other:?}"),
        };
        ensure!(
            events.iter().any(|ev| matches!(
                ev.kind,
                EventKind::WorkerRecovered {
                    reattached_vdevs: 2
                }
            )),
            "expected WorkerRecovered(2) during Clear, got: {events:?}"
        );
    }
    // Mounted `data-0` must still be R/W with zero -EIO!
    {
        let mut f = fs::File::create(mnt_d0.join("after_sigkill_during_clear.bin"))?;
        f.write_all(b"survived-sigkill-during-clear")?;
        f.sync_all()?;
    }

    // 4. Remove delay so Clear finishes rapidly and middle slot `data-1` late-attaches!
    dm_d1.reload(&lin_d1)?;
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let st = match uds_rpc_sync(&fx.admin_sock(&guid), RpcRequest::Status)?.resp {
            RpcResponse::Status(s) => s,
            other => bail!("unexpected Status: {other:?}"),
        };
        let data_ok = st
            .status
            .members
            .iter()
            .filter(|m| m.role == MemberRole::Data)
            .filter(|m| m.state == MemberState::Ok && m.health == DiskHealth::Healthy)
            .count();
        if data_ok == 3
            && st.vdevs.len() == 3
            && st.status.op(OpKind::Clear).is_none()
            && symlink_d1.exists()
        {
            break;
        }
        ensure!(
            Instant::now() < deadline,
            "timed out waiting for data-1 late-attach: {st:?}"
        );
        std::thread::sleep(Duration::from_millis(100));
    }

    let tbl_after: UblkRecoveryTable = read_ublk_table(&ublk_path)?
        .ok_or_else(|| anyhow!("missing ublk.json after late-attach"))?;
    let labels_after: Vec<&str> = tbl_after.devices.iter().map(|d| d.label.as_str()).collect();
    ensure!(
        labels_after == vec!["data-0", "data-1", "data-2"],
        "ublk.json after middle-slot late-attach must be numerically sorted [data-0, data-1, data-2], got {labels_after:?}"
    );
    ensure!(
        tbl_after.config_hash != tbl_during.config_hash,
        "ublk.json config_hash must advance after Clearing -> Ok late-attach"
    );

    // 5. Format & mount late-attached `data-1` R/W, then SIGKILL worker #2 AFTER
    //    late-attach while BOTH `data-0` and `data-1` are mounted R/W!
    test_fs::mkfs(&symlink_d1, FsType::Ext4)?;
    let g1 = test_fs::mount(&symlink_d1, &mnt_d1)?;
    // Move `abort_cleanup` to drop BEFORE `g1` and `g0` on unwind.
    let mut abort_cleanup2 = QuiescedCleanupGuard(abort_cleanup.0.take());
    let d1_cfg = WorkloadConfig {
        seed: 2033,
        num_files: 12,
        min_file_size: 4096,
        max_file_size: 64 * 1024,
    };
    workload::run_workload(&mnt_d1, &d1_cfg)?;

    active_worker.take().unwrap().kill_sigkill_and_wait()?;
    active_worker = Some(fx.spawn_serve()?);
    let st3 = fx.wait_ready_worker(
        &guid,
        active_worker.as_mut().unwrap(),
        Duration::from_secs(60),
    )?;
    ensure!(st3.pid != st2.pid && st3.boot_id != st2.boot_id);
    ensure!(
        st3.vdevs.len() == 3
            && tbl_after.devices.iter().all(|d| {
                st3.vdevs
                    .iter()
                    .any(|v| v.label == d.label && v.dev_id == d.dev_id)
            }),
        "UBLK_F_USER_RECOVERY after late-attach must preserve all 3 dev_ids: vdevs={:?} table={:?}",
        st3.vdevs,
        tbl_after.devices
    );
    {
        let events: Vec<ArrayEvent> = match uds_rpc_sync(
            &fx.admin_sock(&guid),
            RpcRequest::Events {
                since_seq: None,
                limit: None,
                wait_ms: None,
            },
        )?
        .resp
        {
            RpcResponse::Events { events, .. } => events,
            other => bail!("unexpected Events: {other:?}"),
        };
        ensure!(
            events.iter().any(|ev| matches!(
                ev.kind,
                EventKind::WorkerRecovered {
                    reattached_vdevs: 3
                }
            )),
            "expected WorkerRecovered(3) after late-attach, got: {events:?}"
        );
        ensure!(
            !events.iter().any(|ev| matches!(
                &ev.kind,
                EventKind::ConfigMirrorDegraded { detail }
                    if detail.contains("ublk.json")
                        || detail.contains("stale/partial")
                        || detail.contains("user-recovery")
            )),
            "unexpected ublk recovery fallback warning after late-attach: {events:?}"
        );
    }

    // Both mounted filesystems survived R/W with zero -EIO!
    fs::write(mnt_d0.join("post_second_recovery.bin"), b"d0-ok")?;
    fs::write(mnt_d1.join("post_second_recovery.bin"), b"d1-ok")?;
    workload::verify_workload(&mnt_d0, &base_cfg)?;
    workload::verify_workload(&mnt_d1, &d1_cfg)?;
    ensure!(
        fs::read(mnt_d0.join("before_sigkill_during_clear.bin"))? == b"live-before-clear-sigkill"
            && fs::read(mnt_d0.join("after_sigkill_during_clear.bin"))?
                == b"survived-sigkill-during-clear"
    );

    run_verify_zero_mismatches(&fx, &guid)?;

    abort_cleanup2.0 = None;
    g1.unmount()?;
    g0.unmount()?;
    stop_pool_cleanly(&fx, active_worker.as_mut().unwrap())?;
    Ok(())
}

/// Live kernel `/dev/ublkb*` bounds, unsupported-op (`BLKDISCARD`), and
/// `--read-only` (`EROFS`) enforcement:
/// 1. On a live R/W vdev: verify last-block read/write, clean EOF / error at
///    past-EOF bounds, and `BLKDISCARD` ioctl rejection (`EINVAL` / `EOPNOTSUPP`)
///    without crashing, hanging, or corrupting the queue.
/// 2. Restart the pool `--read-only`: verify `/sys/block/ublkb*/ro == 1`,
///    existing data reads back bit-for-bit, and raw writes return `EROFS`.
#[test]
#[ignore]
fn conformance_ublk_read_only_and_bounds_discard_rejection() -> Result<()> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;

    use ferraid_test::harness::{blockdev_getsz, flush_bufs, read_dev, write_marker};

    const BLKDISCARD: libc::c_ulong = 0x1277;

    let fx = Doc2PoolFixture::create("ublkro", 2, 1, SMALL_DISK_BYTES)?;
    let guid = fx.find_pool_guid()?;

    let mid_off = 1u64 << 20;
    let post_off = 2u64 << 20;
    let m_mid: Vec<u8> = (0..4096usize).map(|i| (i as u8) ^ 0x41).collect();
    let m_post: Vec<u8> = (0..4096usize).map(|i| (i as u8) ^ 0x72).collect();
    let m_tail: Vec<u8> = (0..4096usize).map(|i| (i as u8) ^ 0x9C).collect();

    // 1. Live R/W vdev: valid boundary I/O, past-EOF rejection, and BLKDISCARD rejection.
    let dev_bytes = {
        let mut w_rw = fx.spawn_serve()?;
        let st_rw = fx.wait_ready_worker(&guid, &mut w_rw, Duration::from_secs(30))?;
        ensure!(
            !st_rw.status.read_only && !st_rw.vdevs.is_empty(),
            "expected live R/W vdevs, got: {st_rw:?}"
        );
        let vdev0 = PathBuf::from(format!("/dev/ublkb{}", st_rw.vdevs[0].dev_id));
        let dev_bytes = blockdev_getsz(&vdev0)? * 512;
        ensure!(
            dev_bytes >= (4 << 20) && dev_bytes.is_multiple_of(4096),
            "unexpected vdev0 size {dev_bytes} bytes on {}",
            vdev0.display()
        );
        let tail_off = dev_bytes - 4096;

        write_marker(&vdev0, mid_off, &m_mid)?;
        write_marker(&vdev0, tail_off, &m_tail)?;
        flush_bufs(&vdev0)?;
        ensure!(
            read_dev(&vdev0, mid_off, m_mid.len())? == m_mid,
            "mid-vdev marker read-back mismatch"
        );
        ensure!(
            read_dev(&vdev0, tail_off, m_tail.len())? == m_tail,
            "last-block marker read-back mismatch"
        );

        // Bounds checks right at EOF: read returns 0 bytes; write fails cleanly.
        let mut oob_buf = [0u8; 4096];
        let oob_read = fs::File::open(&vdev0)?.read_at(&mut oob_buf, dev_bytes)?;
        ensure!(
            oob_read == 0,
            "read at EOF offset {dev_bytes} on {} must return 0 bytes, got {oob_read}",
            vdev0.display()
        );
        let oob_write = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&vdev0)?
            .write_all_at(&[0xCCu8; 4096], dev_bytes);
        ensure!(
            oob_write.is_err(),
            "write at EOF offset {dev_bytes} on {} must fail",
            vdev0.display()
        );

        // Unsupported BLKDISCARD ioctl must return EINVAL or EOPNOTSUPP without
        // hanging or crashing the ublk queue or erasing existing data.
        {
            let f_rw = OpenOptions::new().read(true).write(true).open(&vdev0)?;
            let range: [u64; 2] = [mid_off, 64 << 10];
            let rc = unsafe { libc::ioctl(f_rw.as_raw_fd(), BLKDISCARD as _, range.as_ptr()) };
            let discard_err = std::io::Error::last_os_error();
            ensure!(
                rc == -1
                    && matches!(
                        discard_err.raw_os_error(),
                        Some(libc::EINVAL | libc::EOPNOTSUPP)
                    ),
                "BLKDISCARD on {} must fail with EINVAL or EOPNOTSUPP, got rc={rc}, err={discard_err:?}",
                vdev0.display()
            );
        }

        // Queue stays live and healthy after rejected bounds/BLKDISCARD ops.
        write_marker(&vdev0, post_off, &m_post)?;
        flush_bufs(&vdev0)?;
        ensure!(
            read_dev(&vdev0, mid_off, m_mid.len())? == m_mid,
            "mid-vdev marker must survive rejected BLKDISCARD"
        );
        ensure!(
            read_dev(&vdev0, post_off, m_post.len())? == m_post,
            "post-discard write must read back intact"
        );
        ensure!(
            read_dev(&vdev0, tail_off, m_tail.len())? == m_tail,
            "tail marker must remain intact after rejected BLKDISCARD"
        );
        run_verify_zero_mismatches(&fx, &guid)?;
        stop_pool_cleanly(&fx, &mut w_rw)?;
        dev_bytes
    };

    // 2. Restart `--read-only`: verify kernel RO flag, clean read-back, and EROFS on write.
    {
        let child = fx
            .cmd()
            .args(["serve", &guid, "--read-only", "--run-dir"])
            .arg(&fx.run_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("spawn ferraid serve --read-only")?;
        let mut w_ro = ChildGuard::new(child, format!("ferraid-serve-ro-{}", fx.pool_name));
        let st_ro = fx.wait_ready_worker(&guid, &mut w_ro, Duration::from_secs(30))?;
        ensure!(
            st_ro.status.read_only && !st_ro.vdevs.is_empty(),
            "expected live --read-only vdevs, got: {st_ro:?}"
        );
        let dev_id = st_ro.vdevs[0].dev_id;
        let vdev0_ro = PathBuf::from(format!("/dev/ublkb{dev_id}"));
        let ro_sysfs = fs::read_to_string(format!("/sys/block/ublkb{dev_id}/ro"))
            .with_context(|| format!("read /sys/block/ublkb{dev_id}/ro"))?;
        ensure!(
            ro_sysfs.trim() == "1",
            "expected /sys/block/ublkb{dev_id}/ro == 1, got {:?}",
            ro_sysfs.trim()
        );

        let tail_off = dev_bytes - 4096;
        ensure!(
            read_dev(&vdev0_ro, mid_off, m_mid.len())? == m_mid
                && read_dev(&vdev0_ro, post_off, m_post.len())? == m_post
                && read_dev(&vdev0_ro, tail_off, m_tail.len())? == m_tail,
            "all pre-written markers must read back intact on --read-only vdev"
        );

        const BLKROSET: libc::c_ulong = 0x125d;

        let ro_write_err = OpenOptions::new()
            .write(true)
            .open(&vdev0_ro)
            .and_then(|mut f| {
                f.seek(SeekFrom::Start(mid_off))?;
                f.write_all(&[0xEEu8; 4096])?;
                f.sync_all()
            })
            .expect_err("raw write to --read-only ublk vdev must fail");
        ensure!(
            matches!(ro_write_err.raw_os_error(), Some(libc::EROFS | libc::EPERM)),
            "expected EROFS or EPERM writing to --read-only vdev {}, got {ro_write_err:?} (errno={:?})",
            vdev0_ro.display(),
            ro_write_err.raw_os_error()
        );

        // Even if root attempts `BLKROSET(0)` to clear the bdev soft-RO flag,
        // writes must still be rejected (either by kernel GD_READ_ONLY or by
        // VdQueueHandler::handle_io's userspace -EROFS defense-in-depth).
        {
            let f_ro = fs::File::open(&vdev0_ro)?;
            let zero: libc::c_int = 0;
            let _ = unsafe { libc::ioctl(f_ro.as_raw_fd(), BLKROSET as _, &zero) };
            let bypass_attempt =
                OpenOptions::new()
                    .write(true)
                    .open(&vdev0_ro)
                    .and_then(|mut f| {
                        f.seek(SeekFrom::Start(mid_off))?;
                        f.write_all(&[0xEEu8; 4096])?;
                        f.sync_all()
                    });
            ensure!(
                bypass_attempt.is_err(),
                "write after BLKROSET(0) on --read-only vdev {} must still fail",
                vdev0_ro.display()
            );
        }

        // Confirm queue remains responsive for reads after rejected write.
        ensure!(
            read_dev(&vdev0_ro, mid_off, m_mid.len())? == m_mid,
            "mid-vdev marker must remain readable and unchanged after EROFS write attempt"
        );
        stop_pool_cleanly(&fx, &mut w_ro)?;
    }
    Ok(())
}
