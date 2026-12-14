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
use libublk::helpers::IoBuf;
use libublk::io::{UblkDev, UblkQueue};
use libublk::uring_async::ublk_submit_sqe_async;
use libublk::{BufDesc, UblkError, UblkFlags};
use std::fs::File;
use std::os::unix::fs::FileTypeExt;
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc;
use std::thread::JoinHandle;

// Backing-store geometry ioctls (linux/fs.h).
const BLKGETSIZE64: libc::c_ulong = 0x8008_1272; // _IOR(0x12, 114, u64)
const BLKSSZGET: libc::c_ulong = 0x1268; // _IO(0x12, 104), reads c_int
const BLKPBSZGET: libc::c_ulong = 0x127b; // _IO(0x12, 123), reads c_uint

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

/// Size and block-size geometry of the backing store.
pub(crate) struct BackingGeometry {
    pub(crate) size_bytes: u64,
    pub(crate) logical_bs_shift: u8,
    pub(crate) physical_bs_shift: u8,
}

pub(crate) fn backing_geometry(file: &File) -> Result<BackingGeometry> {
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
    let iod = q.get_iod(tag);
    let op = iod.op_flags & 0xff;
    let off = iod.start_sector << 9;
    let bytes = iod.nr_sectors << 9;

    if bytes as usize > io_slice.len() {
        return -libc::EINVAL;
    }

    // Bounded retry on EAGAIN, mirroring the libublk loop target.
    for _ in 0..4 {
        let Some(sqe) = make_backing_sqe(op, off, bytes, io_slice.as_mut_ptr()) else {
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

async fn pt_io_task(q: &UblkQueue<'_>, tag: u16) -> Result<(), UblkError> {
    let mut buf = IoBuf::<u8>::new(q.dev.dev_info.max_io_buf_bytes as usize);

    q.submit_io_prep_cmd(tag, BufDesc::Slice(buf.as_slice()), 0, Some(&buf))
        .await?;

    loop {
        let res = pt_handle_io(q, tag, buf.as_mut_slice()).await;
        q.submit_io_commit_cmd(tag, BufDesc::Slice(buf.as_slice()), res)
            .await?;
    }
}

fn pt_queue_fn(qid: u16, dev: &UblkDev) {
    let depth = dev.dev_info.queue_depth;
    let q_rc = Rc::new(UblkQueue::new(qid, dev).unwrap());
    let exe_rc = Rc::new(smol::LocalExecutor::new());
    let exe = exe_rc.clone();
    let mut f_vec = Vec::new();

    for tag in 0..depth {
        let q = q_rc.clone();
        f_vec.push(exe.spawn(async move {
            match pt_io_task(&q, tag).await {
                Err(UblkError::QueueIsDown) | Ok(_) => {}
                Err(e) => log::error!("pt_io_task failed for tag {}: {}", tag, e),
            }
        }));
    }

    smol::block_on(exe_rc.run(async move {
        let run_ops = || while exe.try_tick() {};
        let done = || f_vec.iter().all(|task| task.is_finished());

        if let Err(e) = libublk::wait_and_handle_io_events(&q_rc, Some(20), run_ops, done).await {
            log::error!("wait_and_handle_io_events failed: {}", e);
        }
    }));
}

/// A running pass-through ublk device backed by a dedicated thread.
///
/// Same lifecycle shape as [`crate::datapath::ublk::ramdisk::RamdiskDevice`]: `create` blocks
/// until the device is online; `shutdown` (or drop) kills the device and
/// joins the thread.
pub struct PassthroughDevice {
    dev_id: i32,
    thread: Option<JoinHandle<()>>,
}

impl PassthroughDevice {
    pub fn create(config: &PassthroughConfig) -> Result<Self> {
        let config = config.clone();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<i32, String>>();

        let thread = std::thread::spawn(move || {
            let ready_err = ready_tx.clone();
            if let Err(e) = Self::run(config, ready_tx) {
                log::error!("passthrough device failed: {:#}", e);
                let _ = ready_err.send(Err(format!("{:#}", e)));
            }
        });

        let dev_id = ready_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("passthrough thread died before device was ready"))?
            .map_err(|e| anyhow::anyhow!(e))?;

        log::info!("passthrough device {} is online", dev_id);

        Ok(Self {
            dev_id,
            thread: Some(thread),
        })
    }

    fn run(config: PassthroughConfig, ready_tx: mpsc::Sender<Result<i32, String>>) -> Result<()> {
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true).write(true);
        if config.direct_io {
            use std::os::unix::fs::OpenOptionsExt;
            opts.custom_flags(libc::O_DIRECT);
        }
        let backing = opts
            .open(&config.backing_path)
            .with_context(|| format!("open backing store {}", config.backing_path.display()))?;

        let geo = backing_geometry(&backing)?;
        anyhow::ensure!(
            geo.size_bytes >= 1 << 20,
            "backing store smaller than 1 MiB"
        );
        let backing_fd = backing.as_raw_fd();

        let ctrl = libublk::ctrl::UblkCtrlBuilder::default()
            .name("ferraid_pt")
            .id(-1)
            .nr_queues(1u16)
            .depth(config.queue_depth)
            .dev_flags(UblkFlags::UBLK_DEV_F_ADD_DEV)
            .build()
            .context("build ublk control device")?;

        let tgt_init = move |dev: &mut UblkDev| {
            let tgt = &mut dev.tgt;
            let nr_fds = tgt.nr_fds;
            tgt.fds[nr_fds as usize] = backing_fd;
            tgt.nr_fds = nr_fds + 1;

            tgt.dev_size = geo.size_bytes;
            tgt.params = libublk::sys::ublk_params {
                types: libublk::sys::UBLK_PARAM_TYPE_BASIC,
                basic: libublk::sys::ublk_param_basic {
                    // Volatile-cache attr: without it the kernel treats the
                    // device as write-through and never forwards guest
                    // flushes, so the FLUSH -> fdatasync path (and the
                    // durability smoke's premise) is unreachable. See the
                    // matching comment in array_target.rs.
                    attrs: libublk::sys::UBLK_ATTR_VOLATILE_CACHE,
                    logical_bs_shift: geo.logical_bs_shift,
                    physical_bs_shift: geo.physical_bs_shift,
                    io_opt_shift: 12,
                    io_min_shift: geo.logical_bs_shift,
                    max_sectors: dev.dev_info.max_io_buf_bytes >> 9,
                    dev_sectors: geo.size_bytes >> 9,
                    ..Default::default()
                },
                ..Default::default()
            };
            Ok(())
        };

        let device_fn = move |ctrl: &UblkCtrl| {
            let dev_id = ctrl.dev_info().dev_id as i32;
            log::info!("passthrough device {} started", dev_id);
            ctrl.dump();
            let _ = ready_tx.send(Ok(dev_id));
        };

        ctrl.run_target(
            tgt_init,
            |qid, dev: &UblkDev| pt_queue_fn(qid, dev),
            device_fn,
        )
        .context("run_target")?;

        // Keep the backing file open (and its fd valid) for the entire
        // device lifetime; run_target only returns at shutdown.
        drop(backing);
        Ok(())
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
