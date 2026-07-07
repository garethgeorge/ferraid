//! io_uring-backed `BlockDev` for the coordinator thread.
//!
//! A `UringReactor` owns one io_uring; `UringDev`s share it (`Rc` handle)
//! and submit read/write/fsync SQEs whose completions wake the awaiting
//! task. The coordinator drives the ring from its main loop:
//! `submit_and_drain` blocks in `io_uring_enter` until a CQE (an IO
//! completion or the doorbell eventfd read) arrives.
//!
//! ## Cancellation contract
//! IO futures must be polled to completion. Dropping one mid-flight leaks
//! its slot until the CQE arrives and — worse — the kernel may still write
//! into the (borrowed) buffer. `ArrayCore` always awaits IO to completion
//! and the coordinator only tears tasks down after ring quiescence, which
//! is what makes the borrowed-buffer pattern sound here (same contract as
//! libublk's own async helpers).

use std::cell::RefCell;
use std::fs::File;
use std::future::Future;
use std::os::unix::io::AsRawFd;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

use anyhow::{Context as _, Result};
use ferraid_common::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use io_uring::{IoUring, opcode, types};

const DOORBELL_USER_DATA: u64 = u64::MAX;

enum OpSlot {
    /// In flight; waker parked when the future has been polled.
    Submitted(Option<Waker>),
    /// CQE arrived before the future was (re)polled.
    Done(i32),
    /// Future was dropped mid-flight; CQE frees the slot silently.
    Orphaned,
}

struct ReactorInner {
    ring: IoUring,
    ops: Vec<Option<OpSlot>>,
    free: Vec<usize>,
    doorbell_fired: bool,
}

impl ReactorInner {
    fn push_sqe(&mut self, sqe: io_uring::squeue::Entry) -> Result<()> {
        // Safety: op buffers are owned by callers that outlive the op (see
        // the module cancellation contract); the doorbell buffer is owned by
        // the coordinator for the reactor's lifetime.
        unsafe {
            if self.ring.submission().push(&sqe).is_err() {
                self.ring.submit().context("submit to drain sq")?;
                self.ring
                    .submission()
                    .push(&sqe)
                    .map_err(|_| anyhow::anyhow!("submission queue full after submit"))?;
            }
        }
        Ok(())
    }

    fn alloc_slot(&mut self) -> usize {
        if let Some(i) = self.free.pop() {
            self.ops[i] = Some(OpSlot::Submitted(None));
            i
        } else {
            self.ops.push(Some(OpSlot::Submitted(None)));
            self.ops.len() - 1
        }
    }
}

#[derive(Clone)]
pub struct UringReactor {
    inner: Rc<RefCell<ReactorInner>>,
}

impl UringReactor {
    pub fn new(depth: u32) -> Result<Self> {
        let ring = IoUring::new(depth).context("create coordinator io_uring")?;
        Ok(Self {
            inner: Rc::new(RefCell::new(ReactorInner {
                ring,
                ops: Vec::new(),
                free: Vec::new(),
                doorbell_fired: false,
            })),
        })
    }

    /// Arm (or re-arm) the doorbell: an 8-byte read of the eventfd. The
    /// caller owns `buf` (8 bytes) for the reactor's lifetime.
    pub fn arm_doorbell(&self, eventfd: i32, buf: *mut u8) -> Result<()> {
        let sqe = opcode::Read::new(types::Fd(eventfd), buf, 8)
            .build()
            .user_data(DOORBELL_USER_DATA);
        self.inner.borrow_mut().push_sqe(sqe)
    }

    /// Submit pending SQEs and block until at least one CQE arrives, then
    /// drain all CQEs (waking op futures). Returns true if the doorbell
    /// fired (and consumes that flag).
    pub fn submit_and_drain(&self) -> Result<bool> {
        {
            let mut inner = self.inner.borrow_mut();
            inner.ring.submit_and_wait(1).context("submit_and_wait")?;
            let cqes: Vec<(u64, i32)> = inner
                .ring
                .completion()
                .map(|c| (c.user_data(), c.result()))
                .collect();
            for (user_data, res) in cqes {
                if user_data == DOORBELL_USER_DATA {
                    anyhow::ensure!(res == 8, "doorbell read failed: {res}");
                    inner.doorbell_fired = true;
                    continue;
                }
                let slot = user_data as usize;
                match inner.ops[slot].take() {
                    Some(OpSlot::Submitted(waker)) => {
                        inner.ops[slot] = Some(OpSlot::Done(res));
                        if let Some(w) = waker {
                            w.wake();
                        }
                    }
                    Some(OpSlot::Orphaned) => {
                        inner.ops[slot] = None;
                        inner.free.push(slot);
                    }
                    other => panic!("cqe for unexpected slot state: {}", other.is_some()),
                }
            }
        }
        let mut inner = self.inner.borrow_mut();
        Ok(std::mem::take(&mut inner.doorbell_fired))
    }

    /// True if any op is in flight or completed-but-unclaimed.
    pub fn has_inflight(&self) -> bool {
        let inner = self.inner.borrow();
        inner.ops.iter().filter(|s| s.is_some()).count() > 0
    }

    fn submit_op(&self, sqe_for_slot: impl FnOnce(u64) -> io_uring::squeue::Entry) -> OpFuture {
        let mut inner = self.inner.borrow_mut();
        let slot = inner.alloc_slot();
        let sqe = sqe_for_slot(slot as u64);
        if let Err(e) = inner.push_sqe(sqe) {
            // Could not even enqueue: fail the op immediately.
            log::error!("failed to push sqe: {e}");
            inner.ops[slot] = Some(OpSlot::Done(-libc::EIO));
        }
        OpFuture {
            reactor: self.clone(),
            slot,
            claimed: false,
        }
    }
}

struct OpFuture {
    reactor: UringReactor,
    slot: usize,
    claimed: bool,
}

impl Future for OpFuture {
    type Output = i32;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<i32> {
        let this = &mut *self;
        let mut inner = this.reactor.inner.borrow_mut();
        match inner.ops[this.slot].take() {
            Some(OpSlot::Done(res)) => {
                inner.ops[this.slot] = None;
                inner.free.push(this.slot);
                this.claimed = true;
                Poll::Ready(res)
            }
            Some(OpSlot::Submitted(_)) => {
                inner.ops[this.slot] = Some(OpSlot::Submitted(Some(cx.waker().clone())));
                Poll::Pending
            }
            other => panic!("poll on unexpected slot state: {}", other.is_some()),
        }
    }
}

impl Drop for OpFuture {
    fn drop(&mut self) {
        if self.claimed {
            return;
        }
        let mut inner = self.reactor.inner.borrow_mut();
        match inner.ops[self.slot].take() {
            // CQE already arrived: reclaim now.
            Some(OpSlot::Done(_)) | None => {
                inner.ops[self.slot] = None;
                inner.free.push(self.slot);
            }
            // Still in flight: the CQE handler frees the slot later. The
            // caller has violated the buffer contract unless this is
            // shutdown-after-quiescence.
            Some(OpSlot::Submitted(_)) => {
                inner.ops[self.slot] = Some(OpSlot::Orphaned);
                log::warn!("io op orphaned mid-flight (slot {})", self.slot);
            }
            Some(OpSlot::Orphaned) => unreachable!(),
        }
    }
}

/// A file or block device served through the coordinator's ring.
#[derive(Clone)]
pub struct UringDev {
    reactor: UringReactor,
    file: Rc<File>,
    len: u64,
    io_align: u32,
}

impl UringDev {
    /// Open `path` read-write. Sizing follows the pass-through rules:
    /// regular file length (512-truncated) or BLKGETSIZE64; alignment 512
    /// for files, the logical block size for block devices.
    pub fn open(path: &std::path::Path, reactor: UringReactor) -> Result<Self> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .with_context(|| format!("open {}", path.display()))?;
        let geo = crate::passthrough::backing_geometry(&file)?;
        Ok(Self {
            reactor,
            file: Rc::new(file),
            len: geo.size_bytes,
            io_align: 1u32 << geo.logical_bs_shift,
        })
    }

    fn fd(&self) -> i32 {
        self.file.as_raw_fd()
    }

    fn check(&self, off: u64, len: usize) -> DevResult<()> {
        let a = self.io_align as u64;
        if len == 0
            || !off.is_multiple_of(a)
            || !(len as u64).is_multiple_of(a)
            || off + len as u64 > self.len
        {
            return Err(DevError::InvalidRange);
        }
        Ok(())
    }
}

fn map_res(res: i32, want: usize) -> DevResult<()> {
    if res < 0 {
        let errno = -res;
        Err(DevError::Io {
            errno,
            transient: errno == libc::EAGAIN || errno == libc::EINTR,
        })
    } else if want != 0 && res as usize != want {
        // Short IO on a block device/regular file within bounds is
        // unexpected; surface as a hard error rather than looping (v1).
        Err(DevError::Io {
            errno: libc::EIO,
            transient: false,
        })
    } else {
        Ok(())
    }
}

impl BlockDev for UringDev {
    fn len_bytes(&self) -> u64 {
        self.len
    }

    fn io_align(&self) -> u32 {
        self.io_align
    }

    async fn read_at(&self, off: u64, buf: &mut AlignedBuf) -> DevResult<()> {
        self.check(off, buf.len())?;
        let (fd, ptr, len) = (self.fd(), buf.as_mut_ptr(), buf.len() as u32);
        let res = self
            .reactor
            .submit_op(|ud| {
                opcode::Read::new(types::Fd(fd), ptr, len)
                    .offset(off)
                    .build()
                    .user_data(ud)
            })
            .await;
        map_res(res, len as usize)
    }

    async fn write_at(&self, off: u64, buf: &AlignedBuf) -> DevResult<()> {
        self.check(off, buf.len())?;
        let (fd, ptr, len) = (self.fd(), buf.as_ptr(), buf.len() as u32);
        let res = self
            .reactor
            .submit_op(|ud| {
                opcode::Write::new(types::Fd(fd), ptr, len)
                    .offset(off)
                    .build()
                    .user_data(ud)
            })
            .await;
        map_res(res, len as usize)
    }

    async fn flush(&self) -> DevResult<()> {
        let fd = self.fd();
        let res = self
            .reactor
            .submit_op(|ud| {
                opcode::Fsync::new(types::Fd(fd))
                    .flags(types::FsyncFlags::DATASYNC)
                    .build()
                    .user_data(ud)
            })
            .await;
        map_res(res, 0)
    }
}
