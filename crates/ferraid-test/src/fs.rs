use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

/// Supported filesystem types for conformance testing.
#[derive(Debug, Clone, Copy)]
pub enum FsType {
    Ext4,
    Xfs,
}

impl FsType {
    fn mkfs_command(&self) -> &'static str {
        match self {
            FsType::Ext4 => "mkfs.ext4",
            FsType::Xfs => "mkfs.xfs",
        }
    }
}

impl std::fmt::Display for FsType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FsType::Ext4 => write!(f, "ext4"),
            FsType::Xfs => write!(f, "xfs"),
        }
    }
}

/// Create a filesystem on the given block device.
pub fn mkfs(device: &Path, fs_type: FsType) -> Result<()> {
    log::info!("Creating {} filesystem on {}", fs_type, device.display());

    let output = Command::new(fs_type.mkfs_command())
        .arg(device)
        .output()
        .with_context(|| format!("failed to run {}", fs_type.mkfs_command()))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("{} failed: {}", fs_type.mkfs_command(), stderr);
    }

    Ok(())
}

/// RAII guard that unmounts a filesystem on drop.
pub struct MountGuard {
    mount_point: PathBuf,
    unmounted: bool,
}

impl MountGuard {
    /// Returns the mount point path.
    pub fn path(&self) -> &Path {
        &self.mount_point
    }

    /// Explicitly unmount the filesystem.
    pub fn unmount(mut self) -> Result<()> {
        self.do_unmount()
    }

    fn do_unmount(&mut self) -> Result<()> {
        if self.unmounted {
            return Ok(());
        }

        log::info!("Unmounting {}", self.mount_point.display());

        let output = Command::new("umount")
            .arg(&self.mount_point)
            .output()
            .context("failed to run umount")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::bail!("umount failed: {}", stderr);
        }

        self.unmounted = true;
        Ok(())
    }
}

impl Drop for MountGuard {
    fn drop(&mut self) {
        if !self.unmounted
            && let Err(e) = self.do_unmount()
        {
            log::warn!(
                "Clean unmount of {} failed on drop ({e}); falling back to force_unmount",
                self.mount_point.display()
            );
            self.unmounted = true;
            force_unmount(&self.mount_point);
        }
    }
}

fn run_mount(args: &[&std::ffi::OsStr], mount_point: &Path, label: &str) -> Result<MountGuard> {
    let output = Command::new("mount")
        .args(args)
        .output()
        .with_context(|| format!("failed to run mount ({label})"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("{label} failed: {}", stderr);
    }

    Ok(MountGuard {
        mount_point: mount_point.to_path_buf(),
        unmounted: false,
    })
}

/// Mount a block device at the given mount point. Returns a MountGuard
/// that will unmount on drop.
pub fn mount(device: &Path, mount_point: &Path) -> Result<MountGuard> {
    log::info!("Mounting {} at {}", device.display(), mount_point.display());
    run_mount(
        &[device.as_os_str(), mount_point.as_os_str()],
        mount_point,
        "mount",
    )
}

/// Mount a filesystem *image file* read-only via a loop device.
///
/// Mount a byte slice `[offset .. offset + sizelimit)` of a partitioned disk
/// image read-only via a loop device (e.g. GPT Partition 1 of an ejected
/// `ConfigPlacement::{All, Parity}` data disk).
pub fn mount_loop_ro_slice(
    image: &Path,
    mount_point: &Path,
    offset: u64,
    sizelimit: u64,
) -> Result<MountGuard> {
    log::info!(
        "Loop-mounting {} [{}..+{}) read-only at {}",
        image.display(),
        offset,
        sizelimit,
        mount_point.display()
    );
    let opts = format!("loop,ro,norecovery,offset={offset},sizelimit={sizelimit}");
    run_mount(
        &[
            "-o".as_ref(),
            opts.as_ref(),
            image.as_os_str(),
            mount_point.as_os_str(),
        ],
        mount_point,
        "loop slice mount",
    )
}

/// Mount a block device read-only (`mount -o ro`). Returns a [`MountGuard`]
/// that unmounts on drop.
pub fn mount_ro(device: &Path, mount_point: &Path) -> Result<MountGuard> {
    log::info!(
        "Mounting {} read-only at {}",
        device.display(),
        mount_point.display()
    );
    run_mount(
        &[
            "-o".as_ref(),
            "ro".as_ref(),
            device.as_os_str(),
            mount_point.as_os_str(),
        ],
        mount_point,
        "mount -o ro",
    )
}

/// Mount a block device read-only with `norecovery,nouuid` so cleanly-unmounted
/// or post-crash XFS devices can be mounted without writing to the XFS log or
/// colliding with a draining prior mount's UUID.
pub fn mount_ro_norecovery(device: &Path, mount_point: &Path) -> Result<MountGuard> {
    log::info!(
        "Mounting {} read-only (norecovery,nouuid) at {}",
        device.display(),
        mount_point.display()
    );
    run_mount(
        &[
            "-o".as_ref(),
            "ro,norecovery,nouuid".as_ref(),
            device.as_os_str(),
            mount_point.as_os_str(),
        ],
        mount_point,
        "mount -o ro,norecovery,nouuid",
    )
}

/// Bind-mount `source` at `target`. Returns a [`MountGuard`] that unmounts on drop.
pub fn bind_mount(source: &Path, target: &Path) -> Result<MountGuard> {
    log::info!("Bind-mounting {} at {}", source.display(), target.display());
    run_mount(
        &["--bind".as_ref(), source.as_os_str(), target.as_os_str()],
        target,
        "mount --bind",
    )
}

/// Verify an unmounted XFS device with `xfs_repair -n`.
pub fn xfs_repair_check(dev: &Path) -> Result<()> {
    let out = Command::new("xfs_repair")
        .arg("-n")
        .arg(dev)
        .output()
        .with_context(|| format!("failed to run xfs_repair -n {}", dev.display()))?;
    anyhow::ensure!(
        out.status.success(),
        "xfs_repair -n {} failed (code {:?}):\nstdout: {}\nstderr: {}",
        dev.display(),
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    Ok(())
}

/// Verify an unmounted ext4 device with `e2fsck -fn`.
pub fn e2fsck_check(dev: &Path) -> Result<()> {
    let out = Command::new("e2fsck")
        .args(["-fn"])
        .arg(dev)
        .output()
        .with_context(|| format!("failed to run e2fsck -fn {}", dev.display()))?;
    anyhow::ensure!(
        out.status.success(),
        "e2fsck -fn {} failed (code {:?}):\nstdout: {}\nstderr: {}",
        dev.display(),
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    Ok(())
}

/// Best-effort force unmount (`umount`, falling back to `umount -l` with
/// bounded 30 s retries) for filesystems left behind by a `SIGKILL`'d daemon
/// or during unwind cleanup.
pub fn force_unmount(dir: &Path) {
    let deadline = Instant::now() + Duration::from_secs(30);
    // Give transient mount busy refs (e.g. ext4 journal abort) a brief window
    // to drain via plain `umount` before falling back to lazy detach (`-l`).
    let lazy_after = Instant::now() + Duration::from_millis(500);
    loop {
        if Command::new("umount")
            .arg(dir)
            .status()
            .is_ok_and(|s| s.success())
        {
            return;
        }
        // Lazy detach handles a dead mount whose backing vdev is gone.
        if Instant::now() >= lazy_after
            && Command::new("umount")
                .arg("-l")
                .arg(dir)
                .status()
                .is_ok_and(|s| s.success())
        {
            return;
        }
        if Instant::now() >= deadline {
            log::warn!("failed to unmount {}", dir.display());
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// An XFS mount that force-unmounts (plain -> lazy, retried) on drop, so a
/// panicking test — or a mount left dead by a `kill -9`'d daemon — never leaks.
pub struct XfsMount {
    dir: PathBuf,
    active: bool,
}

impl XfsMount {
    /// Mount `dev` at a private mount dir, retrying on the transient
    /// duplicate-UUID window a `kill -9`'d XFS instance leaves behind.
    /// Falls back to `-o nouuid` once the deadline nears.
    pub fn mount_retry(dev: &Path, dir: PathBuf, timeout: Duration) -> Result<Self> {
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

    /// Returns the mount point path.
    pub fn path(&self) -> &Path {
        &self.dir
    }

    /// Explicitly unmount cleanly (does not fall back to lazy unmount). On
    /// error, `Drop` still performs a best-effort force unmount so the mount
    /// does not leak.
    pub fn unmount(mut self) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        let out = Command::new("umount")
            .arg(&self.dir)
            .output()
            .context("failed to run umount")?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            anyhow::bail!("umount {} failed: {}", self.dir.display(), stderr.trim());
        }
        self.active = false;
        Ok(())
    }

    /// Force-unmount (plain, then lazy), bounded. Idempotent.
    pub fn force_unmount(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        force_unmount(&self.dir);
    }
}

impl Drop for XfsMount {
    fn drop(&mut self) {
        self.force_unmount();
    }
}
