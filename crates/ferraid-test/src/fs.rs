use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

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
        self.unmounted = true;

        log::info!("Unmounting {}", self.mount_point.display());

        let output = Command::new("umount")
            .arg(&self.mount_point)
            .output()
            .context("failed to run umount")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::bail!("umount failed: {}", stderr);
        }

        Ok(())
    }
}

impl Drop for MountGuard {
    fn drop(&mut self) {
        if !self.unmounted
            && let Err(e) = self.do_unmount()
        {
            log::error!("Failed to unmount on drop: {e}");
        }
    }
}

/// Mount a block device at the given mount point. Returns a MountGuard
/// that will unmount on drop.
pub fn mount(device: &Path, mount_point: &Path) -> Result<MountGuard> {
    log::info!("Mounting {} at {}", device.display(), mount_point.display());

    let output = Command::new("mount")
        .arg(device)
        .arg(mount_point)
        .output()
        .context("failed to run mount")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("mount failed: {}", stderr);
    }

    Ok(MountGuard {
        mount_point: mount_point.to_path_buf(),
        unmounted: false,
    })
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
    let output = Command::new("mount")
        .arg("-o")
        .arg(&opts)
        .arg(image)
        .arg(mount_point)
        .output()
        .context("failed to run mount -o loop,ro,offset=...,sizelimit=...")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("loop slice mount failed: {}", stderr);
    }

    Ok(MountGuard {
        mount_point: mount_point.to_path_buf(),
        unmounted: false,
    })
}

/// Mount a block device read-only with `norecovery` so cleanly-unmounted XFS
/// devices can be mounted without writing to the XFS log.
pub fn mount_ro_norecovery(device: &Path, mount_point: &Path) -> Result<MountGuard> {
    log::info!(
        "Mounting {} read-only (norecovery) at {}",
        device.display(),
        mount_point.display()
    );

    let output = Command::new("mount")
        .arg("-o")
        .arg("ro,norecovery")
        .arg(device)
        .arg(mount_point)
        .output()
        .context("failed to run mount -o ro,norecovery")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("mount -o ro,norecovery failed: {}", stderr);
    }

    Ok(MountGuard {
        mount_point: mount_point.to_path_buf(),
        unmounted: false,
    })
}

/// Bind-mount `source` at `target`. Returns a [`MountGuard`] that unmounts on drop.
pub fn bind_mount(source: &Path, target: &Path) -> Result<MountGuard> {
    log::info!("Bind-mounting {} at {}", source.display(), target.display());

    let output = Command::new("mount")
        .arg("--bind")
        .arg(source)
        .arg(target)
        .output()
        .context("failed to run mount --bind")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("mount --bind failed: {}", stderr);
    }

    Ok(MountGuard {
        mount_point: target.to_path_buf(),
        unmounted: false,
    })
}
