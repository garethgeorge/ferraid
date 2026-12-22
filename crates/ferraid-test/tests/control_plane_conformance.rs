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
                && info.status.last_job(OpKind::Recovery).is_some()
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
fn doc2_short_run_dir_respects_sun_len_and_cleans_up_on_drop() {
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
fn doc2_two_socket_permissions_and_observer_enforcement() {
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
                        granule_size: 4096,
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
                }),
                RpcRequest::Events { .. } => RpcResponse::Events {
                    events: Vec::new(),
                    latest_seq: 0,
                    missed: 0,
                    boot_id: 1,
                },
                RpcRequest::Scrub { .. } => RpcResponse::Accepted {
                    job: Some(OpKind::Scrub),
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

    let _ = OpUnit::Granules;
    srv.shutdown().unwrap();
}

// ============================================================================
// Root VM Conformance Tests (7 `#[ignore]` tests)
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

    // 3. Alternate `--run-dir` opener passing raw member devices -> blocked by
    //    ascending-`st_rdev` member `flock` -> exit 3!
    //    Keep `alt_run_dir` in a short `/tmp/fr-XXXXXX` tempdir (removed on Drop)
    //    so `<alt_run_dir>/pools/<32-hex>/admin.sock` stays strictly < 100 bytes.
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
        .last_job(OpKind::Recovery)
        .ok_or_else(|| anyhow!("expected recovery outcome after restart"))?;
    ensure!(
        rec.ok()
            && rec
                .recovery_report()
                .is_some_and(|r| r.unrecoverable_granules == 0),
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
    let final_st = match uds_rpc_sync(&fx.admin_sock(&guid), RpcRequest::Status)?.resp {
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
                .is_some_and(|r| r.mismatched_granules == 0),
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

    let ublk_path = fx.pool_run_dir(&guid).join("ublk.json");
    let ublk_bytes1 = fs::read(&ublk_path)?;
    let ublk_tbl1: UblkRecoveryTable = read_ublk_table(&ublk_path)?
        .ok_or_else(|| anyhow!("expected ublk.json at {}", ublk_path.display()))?;
    ensure!(
        ublk_tbl1.schema_version == ferraid_datapath::disk::pool_lock::UBLK_TABLE_SCHEMA_VERSION,
        "expected v2 ublk.json schema, got {}",
        ublk_tbl1.schema_version
    );
    ensure!(
        ublk_tbl1.recovery_reissue,
        "kernel/worker must enable UBLK_F_USER_RECOVERY_REISSUE"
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

    // Confirm `ublk.json` is completely unchanged across online data replace.
    let ublk_bytes2 = fs::read(&ublk_path)?;
    let ublk_tbl2: UblkRecoveryTable = read_ublk_table(&ublk_path)?
        .ok_or_else(|| anyhow!("expected ublk.json at {}", ublk_path.display()))?;
    ensure!(
        ublk_tbl2 == ublk_tbl1 && ublk_bytes2 == ublk_bytes1,
        "ublk.json must remain completely unchanged after data replace: before={ublk_tbl1:?} after={ublk_tbl2:?}"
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

    // Confirm `ublk.json` is still completely unchanged across parity replace.
    let ublk_bytes3 = fs::read(&ublk_path)?;
    let ublk_tbl3: UblkRecoveryTable = read_ublk_table(&ublk_path)?
        .ok_or_else(|| anyhow!("expected ublk.json at {}", ublk_path.display()))?;
    ensure!(
        ublk_tbl3 == ublk_tbl1 && ublk_bytes3 == ublk_bytes1,
        "ublk.json must remain completely unchanged after parity replace: before={ublk_tbl1:?} after={ublk_tbl3:?}"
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

    run_cmd_ok(
        fx.cmd()
            .args(["scrub", &fx.pool_name, "--verify-only", "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    let final_st = match uds_rpc_sync(&fx.admin_sock(&guid), RpcRequest::Status)?.resp {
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
                .is_some_and(|r| r.mismatched_granules == 0),
        "parity verify reported mismatches: {verify:?}"
    );

    mnt_guard2.unmount()?;
    run_cmd_ok(
        fx.cmd()
            .args(["down", &fx.pool_name, "--run-dir"])
            .arg(&fx.run_dir),
    )?;
    let _ = worker2.wait_exit(Duration::from_secs(30))?;
    Ok(())
}

/// Offline mutating CLI verbs (`disk remove`, `pool rename`, `disk add`) refuse
/// with exit code 3 while orphaned quiesced ublk devices remain in `ublk.json`
/// after `SIGKILL`, until `ferraid down <pool> --force` clears them.
#[test]
#[ignore]
fn conformance_offline_admin_refuses_orphaned_ublk_until_force_down() -> Result<()> {
    let fx = Doc2PoolFixture::create("offguard", 2, 1, SMALL_DISK_BYTES)?;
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
        recovery_reissue: tbl.recovery_reissue,
        devices: vec![tbl.devices[1].clone()],
    };
    let deleted = {
        let lock = ferraid_datapath::disk::pool_lock::PoolLockGuard::acquire(&lock_path)?;
        ferraid_datapath::ublk::array_target::force_delete_quiesced_vdevs(
            &partial_delete_tbl,
            &lock,
        )
    };
    ensure!(
        deleted == 1,
        "expected force_delete_quiesced_vdevs to delete 1 quiesced vdev (dev_id={}), got {deleted}",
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
fn doc2_socket_auth_probe_helper() -> Result<()> {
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
    let mut cmd = Command::new(exe);
    cmd.args([
        "--exact",
        "doc2_socket_auth_probe_helper",
        "--ignored",
        "--nocapture",
    ])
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
    let st1 = match uds_rpc_sync(&fx.admin_sock(&guid), RpcRequest::Status)?.resp {
        RpcResponse::Status(s) => s,
        other => bail!("unexpected Status after READY=1: {other:?}"),
    };
    ensure!(
        st1.status.last_job(OpKind::Recovery).is_some(),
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

    let main_pid_1: u32 = run_cmd_ok(Command::new("systemctl").args([
        "show",
        "-p",
        "MainPID",
        "--value",
        &unit_instance,
    ]))?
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
        let restarts: u32 = run_cmd_ok(Command::new("systemctl").args([
            "show",
            "-p",
            "NRestarts",
            "--value",
            &unit_instance,
        ]))?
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
/// followed by `systemctl stop` while `ArrayState::Recovering`) exits cleanly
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
        "0 {p0_sectors} delay {} 0 0 {} 0 15",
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
            "--granule-size",
            "4096",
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
         ExecStart={bin} serve %i --run-dir {run_dir} --device {d0} --device {p0}\n\
         TimeoutStartSec=120s\n\
         TimeoutStopSec=30s\n\
         KillMode=process\n",
        run_dir = run_dir.display(),
        var_dir = var_dir.display(),
        bin = binary.display(),
        d0 = l_d0.path().display(),
        p0 = dm_p0.path().display(),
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
    let pid1: u32 = run_cmd_ok(Command::new("systemctl").args([
        "show",
        "-p",
        "MainPID",
        "--value",
        &unit_instance,
    ]))?
    .parse()?;
    let vdev0 = PathBuf::from("/dev/disk/by-ferraid/stopboot/data-0");
    let mark = vec![0x33u8; 4096];
    for r in 0..8u64 {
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

    // Pace parity writes during recovery so `ArrayState::Recovering` is observable.
    dm_p0.reload(&delay_p0)?;
    run_cmd_ok(Command::new("systemctl").args(["start", "--no-block", &unit_instance]))?;

    let admin_sock = admin_sock_path(&run_dir, guid);
    let rec_deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Ok(reply) = uds_rpc_sync(&admin_sock, RpcRequest::Status)
            && let RpcResponse::Status(s) = reply.resp
            && (s.status.state == ArrayState::Recovering || s.status.op(OpKind::Recovery).is_some())
        {
            break;
        }
        ensure!(
            Instant::now() < rec_deadline,
            "did not observe ArrayState::Recovering"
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
    ensure!(st_post.status.last_job(OpKind::Recovery).is_some());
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
