pub(crate) mod mem_budget;
pub mod metered_dev;
pub mod uring_dev;

use std::fs::File;
use std::os::unix::fs::FileTypeExt;
use std::os::unix::io::AsRawFd;

use anyhow::{Context, Result};

// Backing-store geometry ioctls (linux/fs.h).
const BLKGETSIZE64: libc::Ioctl = 0x8008_1272_u32 as libc::Ioctl; // _IOR(0x12, 114, u64)
const BLKSSZGET: libc::Ioctl = 0x1268; // _IO(0x12, 104), reads c_int
const BLKPBSZGET: libc::Ioctl = 0x127b; // _IO(0x12, 123), reads c_uint

/// Validated size and block-size geometry of a backing file or block device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackingGeometry {
    pub size_bytes: u64,
    pub logical_bs: u32,
    pub physical_bs: u32,
    pub logical_bs_shift: u8,
    pub physical_bs_shift: u8,
}

/// Validate raw Linux block-device geometry ioctl values.
///
/// `raw_lbs` must be a power of two in `512..=65536`. An invalid `raw_pbs`
/// (`0`, `< lbs`, or non-power-of-two) falls back safely to `lbs`.
pub fn validate_block_geometry(
    size_bytes: u64,
    raw_lbs: libc::c_int,
    raw_pbs: libc::c_uint,
) -> Result<BackingGeometry> {
    let lbs = u32::try_from(raw_lbs)
        .ok()
        .filter(|&v| (512..=65536).contains(&v) && v.is_power_of_two())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "invalid block device logical block size {raw_lbs} (expected power of two in 512..=65536)"
            )
        })?;
    let pbs = if raw_pbs >= lbs && raw_pbs.is_power_of_two() {
        raw_pbs
    } else {
        lbs
    };
    Ok(BackingGeometry {
        size_bytes,
        logical_bs: lbs,
        physical_bs: pbs,
        logical_bs_shift: lbs.trailing_zeros() as u8,
        physical_bs_shift: pbs.trailing_zeros() as u8,
    })
}

/// Query total byte length and validated logical/physical block-size geometry
/// for a regular file or Linux block device.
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
        validate_block_geometry(size, lbs, pbs)
    } else if ft.is_file() {
        Ok(BackingGeometry {
            // Expose whole 512-byte sectors only.
            size_bytes: meta.len() & !511,
            logical_bs: 512,
            physical_bs: 4096,
            logical_bs_shift: 9,
            physical_bs_shift: 12,
        })
    } else {
        anyhow::bail!("unsupported backing store type (need regular file or block device)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_block_geometry_rejects_invalid_lbs_without_panic() {
        for bad_lbs in [-4096, -1, 0, 1, 256, 300, 513, 3072, 131_072] {
            let err = validate_block_geometry(16 << 20, bad_lbs, 4096)
                .expect_err(&format!("lbs={bad_lbs} must fail"));
            assert!(
                err.to_string().contains("logical block size"),
                "unexpected error for lbs={bad_lbs}: {err:#}"
            );
        }
    }

    #[test]
    fn validate_block_geometry_accepts_valid_lbs_and_falls_back_invalid_pbs() {
        // 512 / 512
        let g = validate_block_geometry(1 << 20, 512, 512).unwrap();
        assert_eq!(g.logical_bs, 512);
        assert_eq!(g.physical_bs, 512);
        assert_eq!(g.logical_bs_shift, 9);
        assert_eq!(g.physical_bs_shift, 9);
        assert_eq!(1u32 << g.logical_bs_shift, g.logical_bs);
        assert_eq!(1u32 << g.physical_bs_shift, g.physical_bs);

        // 512 / 4096 (512e)
        let g = validate_block_geometry(1 << 20, 512, 4096).unwrap();
        assert_eq!(g.logical_bs, 512);
        assert_eq!(g.physical_bs, 4096);
        assert_eq!(g.logical_bs_shift, 9);
        assert_eq!(g.physical_bs_shift, 12);

        // 4096 / 4096 (4Kn)
        let g = validate_block_geometry(1 << 20, 4096, 4096).unwrap();
        assert_eq!(g.logical_bs, 4096);
        assert_eq!(g.physical_bs, 4096);
        assert_eq!(g.logical_bs_shift, 12);
        assert_eq!(g.physical_bs_shift, 12);

        // Upper valid bound: 65536 / 65536
        let g = validate_block_geometry(1 << 20, 65536, 65536).unwrap();
        assert_eq!(g.logical_bs, 65536);
        assert_eq!(g.physical_bs, 65536);
        assert_eq!(g.logical_bs_shift, 16);
        assert_eq!(g.physical_bs_shift, 16);

        // pbs = 0 falls back to lbs
        let g = validate_block_geometry(1 << 20, 4096, 0).unwrap();
        assert_eq!(g.logical_bs, 4096);
        assert_eq!(g.physical_bs, 4096);
        assert_eq!(g.logical_bs_shift, 12);
        assert_eq!(g.physical_bs_shift, 12);

        // pbs < lbs falls back to lbs
        let g = validate_block_geometry(1 << 20, 4096, 512).unwrap();
        assert_eq!(g.logical_bs, 4096);
        assert_eq!(g.physical_bs, 4096);
        assert_eq!(g.logical_bs_shift, 12);
        assert_eq!(g.physical_bs_shift, 12);

        // non-power-of-two pbs falls back to lbs
        let g = validate_block_geometry(1 << 20, 512, 3000).unwrap();
        assert_eq!(g.logical_bs, 512);
        assert_eq!(g.physical_bs, 512);
        assert_eq!(g.logical_bs_shift, 9);
        assert_eq!(g.physical_bs_shift, 9);
    }

    #[test]
    fn backing_geometry_regular_file_masks_size_and_sets_defaults() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.as_file().set_len(4096 + 123).unwrap();
        let g = backing_geometry(tmp.as_file()).unwrap();
        assert_eq!(g.size_bytes, 4096);
        assert_eq!(g.logical_bs, 512);
        assert_eq!(g.physical_bs, 4096);
        assert_eq!(g.logical_bs_shift, 9);
        assert_eq!(g.physical_bs_shift, 12);
    }
}
