//! Single-disk ublk pass-through target.
//!
//! Exposes a backing file or block device 1:1 as `/dev/ublkbN`, forwarding
//! READ/WRITE/FLUSH to the backing store via SQEs submitted on the same
//! thread-local io_uring that serves the ublk commands (libublk's loop
//! target pattern). This is the building block for ferraid data disks: the
//! device contents are byte-identical to the backing store, so a backing
//! disk always mounts normally outside the array.

use anyhow::{Context, Result};
use io_uring::{opcode, squeue, types};
use libublk::ctrl::UblkCtrl;
use libublk::io::{UblkDev, UblkQueue};
use libublk::uring_async::ublk_submit_sqe_async;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::rc::Rc;
use std::thread::JoinHandle;

use crate::disk::device::{ReadWrite, open_exclusive_backing};
use crate::io::backing_geometry;

/// Fixed-file slot of the backing store on the queue ring. Slot 0 is always
/// the ublk char device; `tgt_init` registers the backing fd right after it.
const BACKING_FIXED_SLOT: u32 = 1;

#[derive(Clone)]
pub struct PassthroughConfig {
    pub backing_path: PathBuf,
    /// Open the backing store with O_DIRECT (bypass page cache). Reads and
    /// writes from ublk are always logical-block aligned, which satisfies
    /// O_DIRECT's alignment rules as long as the exposed logical block size
    /// matches the backing store's.
    pub direct_io: bool,
    pub queue_depth: u16,
}

impl PassthroughConfig {
    pub fn new(backing_path: impl Into<PathBuf>) -> Self {
        Self {
            backing_path: backing_path.into(),
            direct_io: true,
            queue_depth: 128,
        }
    }
}

/// Build the backing-store SQE for one ublk op. Returns `None` for
/// unsupported ops (discard is deliberately not advertised in v1).
fn make_backing_sqe(op: u32, off: u64, bytes: u32, buf_addr: *mut u8) -> Option<squeue::Entry> {
    let sqe = match op {
        libublk::sys::UBLK_IO_OP_READ => {
            opcode::Read::new(types::Fixed(BACKING_FIXED_SLOT), buf_addr, bytes)
                .offset(off)
                .build()
        }
        libublk::sys::UBLK_IO_OP_WRITE => {
            opcode::Write::new(types::Fixed(BACKING_FIXED_SLOT), buf_addr, bytes)
                .offset(off)
                .build()
        }
        // FLUSH must be a real durability barrier: fdatasync semantics.
        // (libublk's loop example uses SyncFileRange, which does not flush
        // the device write cache and with zero flags is even a no-op.)
        libublk::sys::UBLK_IO_OP_FLUSH => opcode::Fsync::new(types::Fixed(BACKING_FIXED_SLOT))
            .flags(types::FsyncFlags::DATASYNC)
            .build(),
        _ => return None,
    };
    Some(sqe.flags(squeue::Flags::FIXED_FILE))
}

async fn pt_handle_io(q: &UblkQueue<'_>, tag: u16, io_slice: &mut [u8]) -> i32 {
    let (op, off, bytes) = super::decode_ublk_iod(q.get_iod(tag));

    if bytes > io_slice.len() as u64 {
        return -libc::EINVAL;
    }
    let Ok(bytes_u32) = u32::try_from(bytes) else {
        return -libc::EINVAL;
    };

    // Bounded retry on EAGAIN, mirroring the libublk loop target.
    for _ in 0..4 {
        let Some(sqe) = make_backing_sqe(op, off, bytes_u32, io_slice.as_mut_ptr()) else {
            log::warn!("unsupported ublk op: {}", op);
            return -libc::EINVAL;
        };
        let res = ublk_submit_sqe_async(sqe, libublk::UblkUringData::Target as u64)
            .await
            .unwrap_or(-libc::EIO);
        if res != -libc::EAGAIN {
            return res;
        }
    }
    -libc::EAGAIN
}

struct PtQueueHandler;

impl super::UblkIoHandler for PtQueueHandler {
    async fn handle_io(&self, q: &UblkQueue<'_>, tag: u16, io_buf: &mut [u8]) -> i32 {
        pt_handle_io(q, tag, io_buf).await
    }
}

/// A running pass-through ublk device backed by a dedicated thread.
///
/// Same lifecycle shape as [`crate::ublk::ramdisk::RamdiskDevice`]: `create` blocks
/// until the device is online; `shutdown` (or drop) kills the device and
/// joins the thread.
pub struct PassthroughDevice {
    dev_id: i32,
    thread: Option<JoinHandle<()>>,
}

impl PassthroughDevice {
    pub fn create(config: &PassthroughConfig) -> Result<Self> {
        let config = config.clone();
        let spec = super::UblkSpawnSpec {
            thread_name: "ferraid-pt".into(),
            dev_name: "ferraid_pt",
            queue_depth: config.queue_depth,
            mode: super::UblkCtrlMode::FreshBasic,
        };
        let ((dev_id, _), thread) = super::spawn_ublk_device(
            spec,
            move || {
                let backing = if config.direct_io {
                    open_exclusive_backing::<ReadWrite>(&config.backing_path)
                        .with_context(|| {
                            format!("open backing store {}", config.backing_path.display())
                        })?
                        .into_file()
                } else {
                    // Explicit buffered-IO mode (`--buffered`): test/benchmark-only path.
                    std::fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .custom_flags(libc::O_CLOEXEC)
                        .open(&config.backing_path)
                        .with_context(|| {
                            format!(
                                "open buffered backing store {}",
                                config.backing_path.display()
                            )
                        })?
                };

                let geo = backing_geometry(&backing)?;
                anyhow::ensure!(
                    geo.size_bytes >= 1 << 20,
                    "backing store smaller than 1 MiB"
                );
                let backing_fd = backing.as_raw_fd();

                let tgt_init = move |dev: &mut UblkDev| {
                    let tgt = &mut dev.tgt;
                    let nr_fds = tgt.nr_fds;
                    tgt.fds[nr_fds as usize] = backing_fd;
                    tgt.nr_fds = nr_fds + 1;

                    tgt.dev_size = geo.size_bytes;
                    tgt.params = super::basic_ublk_params(
                        geo.size_bytes,
                        dev.dev_info.max_io_buf_bytes,
                        geo.logical_bs_shift,
                        geo.physical_bs_shift,
                        12,
                        0,
                    );
                    Ok(())
                };

                Ok(super::PreparedUblkTarget {
                    tgt_init,
                    guard: backing,
                })
            },
            |_, _| {},
            |qid, dev: &UblkDev| {
                super::run_ublk_queue(qid, dev, "pt_io_task", Rc::new(PtQueueHandler))
            },
            |ctrl, dev_id, _| {
                log::info!("passthrough device {} started", dev_id);
                ctrl.dump();
            },
        )?;

        log::info!("passthrough device {} is online", dev_id);

        Ok(Self {
            dev_id,
            thread: Some(thread),
        })
    }

    pub fn dev_id(&self) -> i32 {
        self.dev_id
    }

    /// Path to the block device (e.g. `/dev/ublkbN`).
    pub fn bdev_path(&self) -> PathBuf {
        PathBuf::from(format!("/dev/ublkb{}", self.dev_id))
    }

    /// Shut down the device and join the background thread.
    pub fn shutdown(mut self) -> Result<()> {
        self.do_shutdown()
    }

    fn do_shutdown(&mut self) -> Result<()> {
        if let Some(thread) = self.thread.take() {
            log::info!("shutting down passthrough device {}", self.dev_id);
            let ctrl = UblkCtrl::new_simple(self.dev_id)?;
            ctrl.kill_dev()?;
            thread
                .join()
                .map_err(|_| anyhow::anyhow!("passthrough thread panicked"))?;
            // Best-effort retry if the thread's pre-drop delete failed transiently (harmless -ENODEV otherwise).
            let _ = super::del_dev_async_with_fallback(&ctrl, self.dev_id);
        }
        Ok(())
    }
}

impl Drop for PassthroughDevice {
    fn drop(&mut self) {
        if let Err(e) = self.do_shutdown() {
            log::error!("error during passthrough drop: {}", e);
        }
    }
}
