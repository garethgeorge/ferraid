use anyhow::Result;
use libublk::ctrl::UblkCtrl;
use libublk::helpers::IoBuf;
use libublk::io::{UblkDev, UblkQueue};
use libublk::{BufDesc, UblkError, UblkFlags};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc;
use std::thread::JoinHandle;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SendPtr(*mut u8);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[derive(Clone)]
pub struct RamdiskConfig {
    pub size_mb: u64,
}

impl Default for RamdiskConfig {
    fn default() -> Self {
        Self { size_mb: 32 }
    }
}

// ---------------------------------------------------------------------------
// I/O handling
// ---------------------------------------------------------------------------

fn checked_io_range(
    start_sector: u64,
    nr_sectors: u32,
    storage_len: usize,
) -> Option<(usize, usize, usize, i32)> {
    let off = start_sector
        .checked_mul(512)
        .and_then(|v| usize::try_from(v).ok())?;
    let bytes = u64::from(nr_sectors)
        .checked_mul(512)
        .and_then(|v| usize::try_from(v).ok())?;
    let res_len = i32::try_from(bytes).ok()?;
    let end = off.checked_add(bytes)?;
    if end > storage_len {
        return None;
    }
    Some((off, bytes, end, res_len))
}

fn handle_io_op(
    op: u32,
    start_sector: u64,
    nr_sectors: u32,
    io_buf: &mut [u8],
    storage: &mut [u8],
) -> i32 {
    match op {
        libublk::sys::UBLK_IO_OP_FLUSH => 0,
        libublk::sys::UBLK_IO_OP_READ => {
            let Some((off, bytes, end, res_len)) =
                checked_io_range(start_sector, nr_sectors, storage.len())
            else {
                return -libc::EINVAL;
            };
            if bytes > io_buf.len() {
                return -libc::EINVAL;
            }
            io_buf[..bytes].copy_from_slice(&storage[off..end]);
            res_len
        }
        libublk::sys::UBLK_IO_OP_WRITE => {
            let Some((off, bytes, end, res_len)) =
                checked_io_range(start_sector, nr_sectors, storage.len())
            else {
                return -libc::EINVAL;
            };
            if bytes > io_buf.len() {
                return -libc::EINVAL;
            }
            storage[off..end].copy_from_slice(&io_buf[..bytes]);
            res_len
        }
        libublk::sys::UBLK_IO_OP_DISCARD => {
            let Some((_off, _bytes, _end, res_len)) =
                checked_io_range(start_sector, nr_sectors, storage.len())
            else {
                return -libc::EINVAL;
            };
            res_len
        }
        _ => {
            log::warn!("unsupported ublk op: {}", op);
            -libc::EINVAL
        }
    }
}

fn handle_io(q: &UblkQueue, tag: u16, io_buf: &mut [u8], storage: &mut [u8]) -> i32 {
    let iod = q.get_iod(tag);
    handle_io_op(
        iod.op_flags & 0xff,
        iod.start_sector,
        iod.nr_sectors,
        io_buf,
        storage,
    )
}

async fn rd_io_task(
    q: &UblkQueue<'_>,
    tag: u16,
    storage_ptr: SendPtr,
    storage_len: usize,
) -> Result<(), UblkError> {
    let mut buf = IoBuf::<u8>::new(q.dev.dev_info.max_io_buf_bytes as usize);

    q.submit_io_prep_cmd(tag, BufDesc::Slice(buf.as_slice()), 0, Some(&buf))
        .await?;

    loop {
        let io_slice = buf.as_mut_slice();
        let stor = unsafe { std::slice::from_raw_parts_mut(storage_ptr.0, storage_len) };
        let res = handle_io(q, tag, io_slice, stor);

        q.submit_io_commit_cmd(tag, BufDesc::Slice(buf.as_slice()), res)
            .await?;
    }
}

/// Async queue handler — follows the libublk loop example pattern using
/// `wait_and_handle_io_events` for proper event loop management.
fn rd_queue_fn(qid: u16, dev: &UblkDev, storage_ptr: SendPtr, storage_len: usize) {
    let depth = dev.dev_info.queue_depth;
    let q_rc = Rc::new(UblkQueue::new(qid, dev).unwrap());
    let exe_rc = Rc::new(smol::LocalExecutor::new());
    let exe = exe_rc.clone();
    let mut f_vec = Vec::new();

    for tag in 0..depth {
        let q = q_rc.clone();
        f_vec.push(exe.spawn(async move {
            match rd_io_task(&q, tag, storage_ptr, storage_len).await {
                Err(UblkError::QueueIsDown) | Ok(_) => {}
                Err(e) => log::error!("rd_io_task failed for tag {}: {}", tag, e),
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

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// A running ramdisk ublk device backed by a dedicated thread.
///
/// Uses `UblkCtrl::run_target` to manage the full device lifecycle.
/// The device serves I/O until [`RamdiskDevice::shutdown`] is called
/// (or the value is dropped).
pub struct RamdiskDevice {
    dev_id: i32,
    thread: Option<JoinHandle<()>>,
}

impl RamdiskDevice {
    /// Create a new ramdisk device.
    ///
    /// Spawns a thread that builds the ublk device via `run_target`.
    /// Blocks until the device is online and ready to serve I/O.
    pub fn create(config: &RamdiskConfig) -> Result<Self> {
        let size = config.size_mb << 20;
        let (ready_tx, ready_rx) = mpsc::channel::<i32>();

        let thread = std::thread::spawn(move || {
            let mut ramdisk_buf = IoBuf::<u8>::new(size as usize);
            ramdisk_buf.zero_buf();
            let storage_ptr = SendPtr(ramdisk_buf.as_mut_ptr());
            let storage_len = ramdisk_buf.len();

            let ctrl = libublk::ctrl::UblkCtrlBuilder::default()
                .name("ferraid_ramdisk")
                .id(-1)
                .nr_queues(1u16)
                .depth(128u16)
                .dev_flags(UblkFlags::UBLK_DEV_F_ADD_DEV)
                .build()
                .unwrap();

            let tgt_init = move |dev: &mut UblkDev| {
                dev.set_default_params(size);
                Ok(())
            };

            let q_handler = move |qid: u16, dev: &UblkDev| {
                rd_queue_fn(qid, dev, storage_ptr, storage_len);
            };

            let device_fn = move |ctrl: &UblkCtrl| {
                let dev_id = ctrl.dev_info().dev_id as i32;
                log::info!("ramdisk device {} started", dev_id);
                ctrl.dump();
                let _ = ready_tx.send(dev_id);
            };

            if let Err(e) = ctrl.run_target(tgt_init, q_handler, device_fn) {
                log::error!("run_target failed: {}", e);
            }
        });

        let dev_id = ready_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("ramdisk thread died before device was ready"))?;

        log::info!("ramdisk device {} is online", dev_id);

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
            log::info!("shutting down ramdisk device {}", self.dev_id);
            let ctrl = UblkCtrl::new_simple(self.dev_id)?;
            ctrl.kill_dev()?;
            thread
                .join()
                .map_err(|_| anyhow::anyhow!("ramdisk thread panicked"))?;
        }
        Ok(())
    }
}

impl Drop for RamdiskDevice {
    fn drop(&mut self) {
        if let Err(e) = self.do_shutdown() {
            log::error!("error during ramdisk drop: {}", e);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flush_with_sentinel_start_sector_succeeds() {
        let mut storage = vec![0u8; 4096];
        let mut io_buf = vec![0u8; 512];
        assert_eq!(
            handle_io_op(
                libublk::sys::UBLK_IO_OP_FLUSH,
                u64::MAX,
                0,
                &mut io_buf,
                &mut storage,
            ),
            0
        );
    }

    #[test]
    fn read_write_roundtrip_and_bounds_checks() {
        let mut storage = vec![0u8; 4096];
        let mut write_buf = vec![0xA5u8; 1024];
        let mut read_buf = vec![0u8; 1024];

        assert_eq!(
            handle_io_op(
                libublk::sys::UBLK_IO_OP_WRITE,
                2,
                2,
                &mut write_buf,
                &mut storage,
            ),
            1024
        );
        assert_eq!(
            handle_io_op(
                libublk::sys::UBLK_IO_OP_READ,
                2,
                2,
                &mut read_buf,
                &mut storage,
            ),
            1024
        );
        assert_eq!(read_buf, write_buf);

        for op in [
            libublk::sys::UBLK_IO_OP_READ,
            libublk::sys::UBLK_IO_OP_WRITE,
            libublk::sys::UBLK_IO_OP_DISCARD,
        ] {
            assert_eq!(
                handle_io_op(op, u64::MAX, 1, &mut read_buf, &mut storage),
                -libc::EINVAL
            );
            assert_eq!(
                handle_io_op(op, 7, 2, &mut read_buf, &mut storage),
                -libc::EINVAL
            );
        }

        let mut small_buf = vec![0u8; 512];
        for op in [
            libublk::sys::UBLK_IO_OP_READ,
            libublk::sys::UBLK_IO_OP_WRITE,
        ] {
            assert_eq!(
                handle_io_op(op, 0, 2, &mut small_buf, &mut storage),
                -libc::EINVAL
            );
        }
    }
}
