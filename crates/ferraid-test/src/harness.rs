//! Shared root-conformance test helpers: quiesced-ublk cleanup, IPC ping /
//! rebuild / device-teardown waiters, and RAII loopback block devices.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use ferraid_control::control::ipc;
use ferraid_core::array::{DiskHealth, OpKind};
use ferraid_core::disk_ref::DiskRef;
use ferraid_datapath::disk::pool_lock;
use ferraid_datapath::ublk::array_target::{self, ArrayHandle};
use ferraid_proto::rpc::{RpcRequest, RpcResponse};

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

/// Poll status until member `disk` is `Healthy` again AND the active `Rebuild`
/// op has retired (so `last_job(OpKind::Rebuild)` is already populated).
pub fn wait_rebuild_done(handle: &ArrayHandle, disk: DiskRef, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        let snap = handle.status().context("status during rebuild")?;
        let health = snap
            .members
            .iter()
            .find(|m| m.dref == disk)
            .map(|m| m.health);
        if health == Some(DiskHealth::Healthy) && snap.op(OpKind::Rebuild).is_none() {
            return Ok(());
        }
        ensure!(
            Instant::now() < deadline,
            "rebuild of {disk:?} did not finish within {timeout:?} (health={health:?}, rebuild={:?})",
            snap.op(OpKind::Rebuild)
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// RAII loopback block device (`losetup --find --show [--partscan]`), detached
/// with retries on drop so panics never leak loop nodes.
pub struct LoopDev {
    path: PathBuf,
}

impl LoopDev {
    pub fn attach(backing: &Path, partscan: bool) -> Result<Self> {
        let mut cmd = Command::new("losetup");
        cmd.arg("--find").arg("--show");
        if partscan {
            cmd.arg("--partscan");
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
        if partscan {
            let _ = Command::new("udevadm")
                .args(["settle", "--timeout=5"])
                .status();
        }
        Ok(Self {
            path: PathBuf::from(raw),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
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
