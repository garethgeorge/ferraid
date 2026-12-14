pub mod metered_dev;
pub mod uring_dev;

use std::fs::File;
use std::os::unix::fs::FileTypeExt;
use std::os::unix::io::AsRawFd;

use anyhow::{Context, Result};

// Backing-store geometry ioctls (linux/fs.h).
const BLKGETSIZE64: libc::c_ulong = 0x8008_1272; // _IOR(0x12, 114, u64)
const BLKSSZGET: libc::c_ulong = 0x1268; // _IO(0x12, 104), reads c_int
const BLKPBSZGET: libc::c_ulong = 0x127b; // _IO(0x12, 123), reads c_uint

/// Size and block-size geometry of a backing file or block device.
pub struct BackingGeometry {
    pub size_bytes: u64,
    pub logical_bs_shift: u8,
    pub physical_bs_shift: u8,
}

/// Query total byte length and logical/physical block-size shifts for a
/// regular file or Linux block device.
pub fn backing_geometry(file: &File) -> Result<BackingGeometry> {
    let meta = file.metadata().context("stat backing store")?;
    let ft = meta.file_type();
    if ft.is_block_device() {
        let fd = file.as_raw_fd();
        let mut size: u64 = 0;
        let mut lbs: libc::c_int = 0;
        let mut pbs: libc::c_uint = 0;
        // Safety: standard read-style ioctls with correctly-sized out params.
        unsafe {
            if libc::ioctl(fd, BLKGETSIZE64, &mut size as *mut u64) != 0
                || libc::ioctl(fd, BLKSSZGET, &mut lbs as *mut libc::c_int) != 0
                || libc::ioctl(fd, BLKPBSZGET, &mut pbs as *mut libc::c_uint) != 0
            {
                return Err(std::io::Error::last_os_error()).context("block device ioctl");
            }
        }
        Ok(BackingGeometry {
            size_bytes: size,
            logical_bs_shift: (lbs as u32).trailing_zeros() as u8,
            physical_bs_shift: pbs.trailing_zeros() as u8,
        })
    } else if ft.is_file() {
        Ok(BackingGeometry {
            // Expose whole 512-byte sectors only.
            size_bytes: meta.len() & !511,
            logical_bs_shift: 9,
            physical_bs_shift: 12,
        })
    } else {
        anyhow::bail!("unsupported backing store type (need regular file or block device)")
    }
}
