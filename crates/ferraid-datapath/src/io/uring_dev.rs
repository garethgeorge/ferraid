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
use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError, DevResult};
use io_uring::{IoUring, opcode, types};

use crate::disk::device::{AccessMode, AnyExclusiveBacking, open_exclusive_backing_any};

const DOORBELL_USER_DATA: u64 = u64::MAX;
const CANCEL_USER_DATA: u64 = u64::MAX - 1;

fn submit_retry_eintr(ring: &IoUring) -> std::io::Result<usize> {
    loop {
        match ring.submit() {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

fn submit_and_wait_retry_eintr(ring: &IoUring, want: usize) -> std::io::Result<usize> {
    loop {
        match ring.submit_and_wait(want) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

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
    ready_wakers: Vec<Waker>,
    doorbell_fired: bool,
    doorbell_armed: bool,
}

impl ReactorInner {
    fn push_sqe(&mut self, sqe: io_uring::squeue::Entry) -> Result<()> {
        // Safety: op buffers are owned by callers that outlive the op (see
        // the module cancellation contract); the doorbell buffer is owned by
        // the coordinator for the reactor's lifetime.
        unsafe {
            if self.ring.submission().push(&sqe).is_err() {
                submit_retry_eintr(&self.ring).context("submit to drain sq")?;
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

    fn drain_cancel_cqes(&mut self) {
        let ReactorInner {
            ring,
            ops,
            free,
            doorbell_fired,
            doorbell_armed,
            ..
        } = self;
        for cqe in ring.completion() {
            let user_data = cqe.user_data();
            let res = cqe.result();
            if user_data == CANCEL_USER_DATA {
                continue;
            }
            if user_data == DOORBELL_USER_DATA {
                *doorbell_armed = false;
                if res == 8 || res == -libc::EINTR {
                    *doorbell_fired = true;
                }
                continue;
            }
            let slot = user_data as usize;
            if slot < ops.len() && ops[slot].take().is_some() {
                free.push(slot);
            }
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
                ready_wakers: Vec::new(),
                doorbell_fired: false,
                doorbell_armed: false,
            })),
        })
    }

    /// Arm (or re-arm) the doorbell: an 8-byte read of the eventfd. The
    /// caller owns `buf` (8 bytes) for the reactor's lifetime.
    pub(crate) fn arm_doorbell(&self, eventfd: i32, buf: *mut u8) -> Result<()> {
        let mut inner = self.inner.borrow_mut();
        anyhow::ensure!(!inner.doorbell_armed, "doorbell already armed");
        let sqe = opcode::Read::new(types::Fd(eventfd), buf, 8)
            .build()
            .user_data(DOORBELL_USER_DATA);
        inner.push_sqe(sqe)?;
        inner.doorbell_armed = true;
        Ok(())
    }

    /// Submit pending SQEs and block until at least one CQE arrives, then
    /// drain all CQEs (waking op futures strictly AFTER dropping the `RefCell`
    /// borrow so inline/re-entrant wakers can never trigger `BorrowMutError`).
    /// Returns true if the doorbell fired (and consumes that flag).
    pub(crate) fn submit_and_drain(&self) -> Result<bool> {
        let (result, mut wakers) = {
            let mut inner = self.inner.borrow_mut();
            let ReactorInner {
                ring,
                ops,
                free,
                ready_wakers,
                doorbell_fired,
                doorbell_armed,
            } = &mut *inner;
            ready_wakers.clear();
            if *doorbell_fired {
                submit_retry_eintr(ring).context("submit")?;
            } else {
                submit_and_wait_retry_eintr(ring, 1).context("submit_and_wait")?;
            }
            let mut doorbell_err = None;
            for cqe in ring.completion() {
                let user_data = cqe.user_data();
                let res = cqe.result();
                if user_data == CANCEL_USER_DATA {
                    continue;
                }
                if user_data == DOORBELL_USER_DATA {
                    *doorbell_armed = false;
                    if res == 8 || res == -libc::EINTR {
                        *doorbell_fired = true;
                        continue;
                    }
                    if res == -libc::ECANCELED {
                        continue;
                    }
                    doorbell_err = Some(anyhow::anyhow!("doorbell read failed: {res}"));
                    break;
                }
                let slot = user_data as usize;
                match ops[slot].take() {
                    Some(OpSlot::Submitted(waker)) => {
                        ops[slot] = Some(OpSlot::Done(res));
                        if let Some(w) = waker {
                            ready_wakers.push(w);
                        }
                    }
                    Some(OpSlot::Orphaned) => {
                        ops[slot] = None;
                        free.push(slot);
                    }
                    other => panic!("cqe for unexpected slot state: {}", other.is_some()),
                }
            }
            let res = match doorbell_err {
                Some(e) => Err(e),
                None => Ok(std::mem::take(doorbell_fired)),
            };
            (res, std::mem::take(ready_wakers))
        };
        for w in wakers.drain(..) {
            w.wake();
        }
        if let Ok(mut inner) = self.inner.try_borrow_mut()
            && inner.ready_wakers.capacity() < wakers.capacity()
        {
            inner.ready_wakers = wakers;
        }
        result
    }

    /// True if any op is in flight or completed-but-unclaimed.
    pub(crate) fn has_inflight(&self) -> bool {
        self.inner.borrow().ops.iter().any(Option::is_some)
    }

    /// Cancel every in-flight op (and any armed doorbell read) on the ring and
    /// drain all CQEs until the ring is quiescent. Called on early error
    /// teardown (e.g. `drive_to_completion` error paths) BEFORE dropping
    /// futures so the kernel never writes into freed `AlignedBuf`s or doorbell
    /// buffers. Preserves `doorbell_fired` if the doorbell completed before
    /// cancellation took effect.
    pub(crate) fn cancel_and_drain(&self) {
        let mut inner = self.inner.borrow_mut();
        // Drain any already-ready CQEs and flush queued-but-unsubmitted SQEs
        // before issuing AsyncCancel so every in-flight op is known to the
        // kernel.
        inner.drain_cancel_cqes();
        if let Err(e) = submit_retry_eintr(&inner.ring) {
            log::error!("cancel_and_drain initial submit failed: {e}");
            return;
        }
        inner.drain_cancel_cqes();

        let mut to_cancel = Vec::new();
        {
            let ReactorInner { ops, free, .. } = &mut *inner;
            for (slot, entry) in ops.iter_mut().enumerate() {
                match entry {
                    Some(OpSlot::Submitted(_)) => {
                        *entry = Some(OpSlot::Orphaned);
                        to_cancel.push(slot);
                    }
                    Some(OpSlot::Done(_)) => {
                        *entry = None;
                        free.push(slot);
                    }
                    Some(OpSlot::Orphaned) => to_cancel.push(slot),
                    None => {}
                }
            }
        }
        let mut cancel_push_failed = false;
        for slot in to_cancel {
            let sqe = opcode::AsyncCancel::new(slot as u64)
                .build()
                .user_data(CANCEL_USER_DATA);
            if let Err(e) = inner.push_sqe(sqe) {
                log::warn!("failed to push AsyncCancel for slot {slot}: {e}");
                cancel_push_failed = true;
            }
        }
        if inner.doorbell_armed {
            let sqe = opcode::AsyncCancel::new(DOORBELL_USER_DATA)
                .build()
                .user_data(CANCEL_USER_DATA);
            if let Err(e) = inner.push_sqe(sqe) {
                log::warn!("failed to push AsyncCancel for doorbell: {e}");
                cancel_push_failed = true;
            }
        }
        if cancel_push_failed {
            let _ = submit_retry_eintr(&inner.ring);
            inner.drain_cancel_cqes();
            return;
        }
        while inner.ops.iter().any(Option::is_some) || inner.doorbell_armed {
            if let Err(e) = submit_and_wait_retry_eintr(&inner.ring, 1) {
                log::error!("cancel_and_drain submit_and_wait failed: {e}");
                break;
            }
            inner.drain_cancel_cqes();
        }
        // Reap any trailing CANCEL_USER_DATA CQEs once ops & doorbell drained.
        inner.drain_cancel_cqes();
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
            Some(OpSlot::Done(_)) => {
                inner.ops[self.slot] = None;
                inner.free.push(self.slot);
            }
            // Already reclaimed by `cancel_and_drain` before this future dropped.
            None => {}
            // Still in flight: the CQE handler frees the slot later. The
            // caller has violated the buffer contract unless this is
            // shutdown-after-quiescence.
            Some(OpSlot::Submitted(_)) => {
                inner.ops[self.slot] = Some(OpSlot::Orphaned);
                log::warn!("io op orphaned mid-flight (slot {})", self.slot);
            }
            // Already marked Orphaned by a `cancel_and_drain` call that exited
            // early on a ring error before this slot's CQE drained. Keep it
            // Orphaned so any subsequent CQE still reclaims the slot without
            // panicking or aborting during unwind.
            Some(OpSlot::Orphaned) => {
                inner.ops[self.slot] = Some(OpSlot::Orphaned);
            }
        }
    }
}

/// A file or block device served through the coordinator's ring.
#[derive(Clone)]
pub struct UringDev {
    reactor: UringReactor,
    file: Rc<File>,
    base: u64,
    len: u64,
    io_align: u32,
}

impl UringDev {
    /// Open `path` exclusively read-write via [`open_exclusive_backing_any`] and
    /// bind it to `reactor`.
    pub fn open(path: &std::path::Path, reactor: UringReactor) -> Result<Self> {
        Self::open_exclusive(path, AccessMode::ReadWrite, reactor)
    }

    /// Open `path` exclusively with `access` (`O_CLOEXEC | O_DIRECT | O_EXCL` and
    /// `flock` on block devices; `O_CLOEXEC` and `flock` on regular files) and
    /// bind it to `reactor`.
    pub(crate) fn open_exclusive(
        path: &std::path::Path,
        access: AccessMode,
        reactor: UringReactor,
    ) -> Result<Self> {
        let backing = open_exclusive_backing_any(path, access)?;
        Ok(Self::from_exclusive(backing, reactor))
    }

    /// Wrap an already-opened exclusive backing token (`ExclusiveBacking<M>` or
    /// [`AnyExclusiveBacking`]) on the coordinator thread's `UringReactor`.
    /// Requiring an exclusive backing token makes it compile-time impossible to
    /// construct a live `UringDev` without `O_DIRECT | O_EXCL` + `flock` on
    /// block devices.
    pub(crate) fn from_exclusive(
        backing: impl Into<AnyExclusiveBacking>,
        reactor: UringReactor,
    ) -> Self {
        let backing = backing.into();
        let len = backing.len_bytes();
        let io_align = backing.logical_bs().max(512);
        let file = backing.into_file();
        Self {
            reactor,
            file: Rc::new(file),
            base: 0,
            len,
            io_align,
        }
    }

    /// Duplicate the underlying exclusively-locked file descriptor for
    /// offloaded cold-path inspection (e.g. post-attach GPT intent-partition
    /// discovery) without re-opening by path.
    pub(crate) fn try_clone_file(&self) -> Result<File> {
        self.file
            .try_clone()
            .context("clone UringDev backing file descriptor")
    }

    /// Return a windowed sub-slice `[base, base + len)` backed by the same open
    /// file and reactor without re-opening or re-acquiring `flock`.
    pub fn slice(&self, base: u64, len: u64) -> DevResult<Self> {
        let align = self.io_align as u64;
        if !base.is_multiple_of(align) || !len.is_multiple_of(align) {
            return Err(DevError::InvalidRange);
        }
        let end = base.checked_add(len).ok_or(DevError::InvalidRange)?;
        if end > self.len {
            return Err(DevError::InvalidRange);
        }
        let abs_base = self.base.checked_add(base).ok_or(DevError::InvalidRange)?;
        Ok(Self {
            reactor: self.reactor.clone(),
            file: Rc::clone(&self.file),
            base: abs_base,
            len,
            io_align: self.io_align,
        })
    }

    /// `(st_dev, st_ino)` identity of the underlying open file/device, used to
    /// detect self-replace (`reattach`) reliably even across symlinks.
    pub(crate) fn dev_inode(&self) -> Option<(u64, u64)> {
        use std::os::unix::fs::MetadataExt;
        let md = self.file.metadata().ok()?;
        Some((md.dev(), md.ino()))
    }

    fn fd(&self) -> i32 {
        self.file.as_raw_fd()
    }

    fn check(&self, off: u64, len: usize) -> DevResult<()> {
        let a = self.io_align as u64;
        if len == 0 || u32::try_from(len).is_err() {
            return Err(DevError::InvalidRange);
        }
        let end = off.checked_add(len as u64).ok_or(DevError::InvalidRange)?;
        if !off.is_multiple_of(a) || !(len as u64).is_multiple_of(a) || end > self.len {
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
                    .offset(self.base + off)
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
                    .offset(self.base + off)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::{FromRawFd, OwnedFd};

    fn drive<T: 'static>(reactor: &UringReactor, fut: impl Future<Output = T> + 'static) -> T {
        let exe = Rc::new(smol::LocalExecutor::new());
        let out = Rc::new(RefCell::new(None));
        let out_c = Rc::clone(&out);
        exe.spawn(async move {
            *out_c.borrow_mut() = Some(fut.await);
        })
        .detach();
        loop {
            while exe.try_tick() {}
            if let Some(val) = out.borrow_mut().take() {
                return val;
            }
            assert!(
                reactor.has_inflight(),
                "reactor stalled with no in-flight IO"
            );
            reactor.submit_and_drain().unwrap();
        }
    }

    fn new_unset_eventfd() -> OwnedFd {
        // Safety: fresh blocking eventfd, checked >= 0 before wrapping.
        let raw = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
        assert!(
            raw >= 0,
            "eventfd failed: {}",
            std::io::Error::last_os_error()
        );
        unsafe { OwnedFd::from_raw_fd(raw) }
    }

    #[test]
    fn cancel_and_drain_handles_all_slot_states_and_allows_reactor_reuse() {
        let reactor = UringReactor::new(16).unwrap();
        let efd = new_unset_eventfd();
        let efd_raw = efd.as_raw_fd();

        // Keep futures inside an inner scope so they drop after cancel_and_drain
        // (matching coordinator teardown) before we reuse the reactor.
        {
            // 1. OpSlot::Done: submit a fast Nop and pump the ring without polling the future.
            let done_fut = reactor.submit_op(|ud| opcode::Nop::new().build().user_data(ud));
            let done_slot = done_fut.slot;
            assert!(!reactor.submit_and_drain().unwrap());
            assert!(matches!(
                reactor.inner.borrow().ops[done_slot],
                Some(OpSlot::Done(0))
            ));

            // 2. OpSlot::Orphaned: submit a pending PollAdd on the unset eventfd, push
            //    it to the kernel, then drop the future mid-flight.
            let orphan_fut = reactor.submit_op(|ud| {
                opcode::PollAdd::new(types::Fd(efd_raw), libc::POLLIN as u32)
                    .build()
                    .user_data(ud)
            });
            let orphan_slot = orphan_fut.slot;
            submit_retry_eintr(&reactor.inner.borrow().ring).unwrap();
            drop(orphan_fut);
            assert!(matches!(
                reactor.inner.borrow().ops[orphan_slot],
                Some(OpSlot::Orphaned)
            ));

            // 3. OpSlot::Submitted: submit a pending PollAdd, poll once to park a
            //    waker, and submit it to the kernel so it remains in flight.
            let mut submitted_fut = Box::pin(reactor.submit_op(|ud| {
                opcode::PollAdd::new(types::Fd(efd_raw), libc::POLLIN as u32)
                    .build()
                    .user_data(ud)
            }));
            let submitted_slot = submitted_fut.slot;
            let waker = Waker::noop();
            let mut cx = Context::from_waker(waker);
            assert!(matches!(
                submitted_fut.as_mut().poll(&mut cx),
                Poll::Pending
            ));
            submit_retry_eintr(&reactor.inner.borrow().ring).unwrap();
            assert!(matches!(
                reactor.inner.borrow().ops[submitted_slot],
                Some(OpSlot::Submitted(Some(_)))
            ));

            assert!(reactor.has_inflight());
            reactor.cancel_and_drain();

            assert!(!reactor.has_inflight());
            let inner = reactor.inner.borrow();
            assert!(inner.ops.iter().all(Option::is_none));
            drop(inner);
            drop(done_fut);
            drop(submitted_fut);
        }
        drop(efd);

        // Verify free-list was reclaimed cleanly with no duplicate slots.
        {
            let inner = reactor.inner.borrow();
            let mut free = inner.free.clone();
            free.sort_unstable();
            assert_eq!(free, vec![0, 1, 2]);
        }

        // Reuse the same reactor for a real UringDev write/flush/read roundtrip
        // plus concurrent reads across the reclaimed slots.
        let tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.as_file().set_len(16384).unwrap();
        let dev = UringDev::open(tmp.path(), reactor.clone()).unwrap();

        let dev_io = dev.clone();
        drive(&reactor, async move {
            let mut wbuf = AlignedBuf::new(4096);
            for (i, b) in wbuf.as_mut_slice().iter_mut().enumerate() {
                *b = ((i * 7 + 13) & 0xFF) as u8;
            }
            dev_io.write_at(4096, &wbuf).await.unwrap();
            dev_io.flush().await.unwrap();

            let mut rbuf1 = AlignedBuf::new(4096);
            let mut rbuf2 = AlignedBuf::new(4096);
            let (r1, r2) = smol::future::zip(
                dev_io.read_at(4096, &mut rbuf1),
                dev_io.read_at(0, &mut rbuf2),
            )
            .await;
            r1.unwrap();
            r2.unwrap();
            assert_eq!(rbuf1.as_slice(), wbuf.as_slice());
            assert!(rbuf2.as_slice().iter().all(|&b| b == 0));
        });
    }

    #[test]
    fn map_res_maps_errors_and_short_io() {
        assert_eq!(
            map_res(-libc::EAGAIN, 4096),
            Err(DevError::Io {
                errno: libc::EAGAIN,
                transient: true,
            })
        );
        assert_eq!(
            map_res(-libc::EINTR, 4096),
            Err(DevError::Io {
                errno: libc::EINTR,
                transient: true,
            })
        );
        assert_eq!(
            map_res(-libc::EIO, 4096),
            Err(DevError::Io {
                errno: libc::EIO,
                transient: false,
            })
        );
        assert_eq!(
            map_res(0, 4096),
            Err(DevError::Io {
                errno: libc::EIO,
                transient: false,
            })
        );
        assert_eq!(
            map_res(512, 4096),
            Err(DevError::Io {
                errno: libc::EIO,
                transient: false,
            })
        );
        assert_eq!(map_res(4096, 4096), Ok(()));
        assert_eq!(map_res(0, 0), Ok(()));
    }

    #[test]
    fn check_rejects_unaligned_and_out_of_bounds_ranges() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.as_file().set_len(8192).unwrap();
        let reactor = UringReactor::new(8).unwrap();
        let dev = UringDev::open(tmp.path(), reactor).unwrap();
        assert_eq!(dev.io_align(), 512);
        assert_eq!(dev.len_bytes(), 8192);

        // Valid aligned in-bounds ranges.
        assert_eq!(dev.check(0, 512), Ok(()));
        assert_eq!(dev.check(4096, 4096), Ok(()));

        // Unaligned offset.
        assert_eq!(dev.check(1, 512), Err(DevError::InvalidRange));
        assert_eq!(dev.check(511, 512), Err(DevError::InvalidRange));

        // Unaligned length or zero length.
        assert_eq!(dev.check(0, 0), Err(DevError::InvalidRange));
        assert_eq!(dev.check(0, 1), Err(DevError::InvalidRange));
        assert_eq!(dev.check(0, 513), Err(DevError::InvalidRange));

        // Out of bounds / arithmetic overflow.
        assert_eq!(dev.check(8192, 512), Err(DevError::InvalidRange));
        assert_eq!(dev.check(4096, 4608), Err(DevError::InvalidRange));
        assert_eq!(dev.check(u64::MAX - 511, 1024), Err(DevError::InvalidRange));
    }

    #[test]
    fn slice_validates_bounds_and_maps_nested_io_offsets() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.as_file().set_len(32768).unwrap();
        let reactor = UringReactor::new(16).unwrap();
        let exe = Rc::new(smol::LocalExecutor::new());
        let dev = UringDev::open(tmp.path(), reactor.clone()).unwrap();

        // Alignment and range rejections.
        assert!(matches!(dev.slice(1, 4096), Err(DevError::InvalidRange)));
        assert!(matches!(dev.slice(4096, 1), Err(DevError::InvalidRange)));
        assert!(matches!(dev.slice(32768, 512), Err(DevError::InvalidRange)));
        assert!(matches!(
            dev.slice(u64::MAX - 511, 1024),
            Err(DevError::InvalidRange)
        ));

        let outer = dev.slice(4096, 16384).unwrap();
        assert_eq!(outer.len_bytes(), 16384);
        assert_eq!(outer.io_align(), dev.io_align());
        assert_eq!(outer.dev_inode(), dev.dev_inode());

        let inner = outer.slice(8192, 4096).unwrap();
        assert_eq!(inner.len_bytes(), 4096);

        let _ = crate::coordinator::drive_to_completion(&exe, &reactor, async move {
            let mut wbuf = AlignedBuf::new(4096);
            wbuf.as_mut_slice().fill(0xA5);
            inner.write_at(0, &wbuf).await.unwrap();
            inner.flush().await.unwrap();

            // Write goes to physical offset 4096 + 8192 = 12288 on the backing file.
            let mut rbuf = AlignedBuf::new(4096);
            dev.read_at(12288, &mut rbuf).await.unwrap();
            assert_eq!(rbuf.as_slice(), wbuf.as_slice());

            // Neighboring pages remain zero.
            dev.read_at(8192, &mut rbuf).await.unwrap();
            assert!(rbuf.as_slice().iter().all(|&b| b == 0));

            // Out-of-bounds read on inner slice fails without corrupting parent.
            assert_eq!(
                inner.read_at(4096, &mut rbuf).await,
                Err(DevError::InvalidRange)
            );

            // Reads through inner see data written via outer at relative offset 8192.
            let mut wbuf2 = AlignedBuf::new(4096);
            wbuf2.as_mut_slice().fill(0x3C);
            outer.write_at(8192, &wbuf2).await.unwrap();
            inner.read_at(0, &mut rbuf).await.unwrap();
            assert_eq!(rbuf.as_slice(), wbuf2.as_slice());
        });
    }

    #[test]
    fn cancel_and_drain_cancels_armed_doorbell_and_allows_rearm() {
        let reactor = UringReactor::new(16).unwrap();
        let efd = new_unset_eventfd();
        let mut buf = Box::new(0u64);

        reactor
            .arm_doorbell(efd.as_raw_fd(), &mut *buf as *mut u64 as *mut u8)
            .unwrap();
        assert!(reactor.inner.borrow().doorbell_armed);
        // Double-arming while already armed is rejected.
        assert!(
            reactor
                .arm_doorbell(efd.as_raw_fd(), &mut *buf as *mut u64 as *mut u8)
                .is_err()
        );

        // Cancel before submitting to the kernel: must submit, cancel, drain,
        // and clear doorbell_armed without hanging or falsely setting fired.
        reactor.cancel_and_drain();
        {
            let inner = reactor.inner.borrow();
            assert!(!inner.doorbell_armed);
            assert!(!inner.doorbell_fired);
        }

        // Re-arming after cancel_and_drain succeeds and receives a real wakeup.
        reactor
            .arm_doorbell(efd.as_raw_fd(), &mut *buf as *mut u64 as *mut u8)
            .unwrap();
        let val: u64 = 1;
        // Safety: writing an 8-byte u64 to our valid eventfd.
        let rc = unsafe { libc::write(efd.as_raw_fd(), &val as *const u64 as *const _, 8) };
        assert_eq!(rc, 8);
        assert!(reactor.submit_and_drain().unwrap());
        assert!(!reactor.inner.borrow().doorbell_armed);
        assert_eq!(*buf, 1);
    }

    #[test]
    fn cancel_and_drain_preserves_doorbell_fired_wakeup() {
        let reactor = UringReactor::new(16).unwrap();
        let efd = new_unset_eventfd();
        let mut buf = Box::new(0u64);

        // Signal eventfd first, arm doorbell, then run cancel_and_drain.
        let val: u64 = 1;
        // Safety: writing an 8-byte u64 to our valid eventfd.
        let rc = unsafe { libc::write(efd.as_raw_fd(), &val as *const u64 as *const _, 8) };
        assert_eq!(rc, 8);

        reactor
            .arm_doorbell(efd.as_raw_fd(), &mut *buf as *mut u64 as *mut u8)
            .unwrap();
        reactor.cancel_and_drain();

        {
            let inner = reactor.inner.borrow();
            assert!(!inner.doorbell_armed);
            assert!(
                inner.doorbell_fired,
                "completed doorbell wakeup must be preserved across cancel_and_drain"
            );
        }

        // Subsequent submit_and_drain returns Ok(true) immediately without
        // blocking even though nothing is currently in flight on the ring.
        assert!(reactor.submit_and_drain().unwrap());
        assert!(!reactor.inner.borrow().doorbell_fired);
    }

    #[test]
    fn op_future_drop_preserves_already_orphaned_slot_without_panic() {
        let reactor = UringReactor::new(8).unwrap();
        let fut = reactor.submit_op(|ud| opcode::Nop::new().build().user_data(ud));
        let slot = fut.slot;

        // Simulate an early-exiting cancel_and_drain that marked the slot
        // Orphaned before its CQE arrived.
        reactor.inner.borrow_mut().ops[slot] = Some(OpSlot::Orphaned);
        drop(fut);
        assert!(matches!(
            reactor.inner.borrow().ops[slot],
            Some(OpSlot::Orphaned)
        ));

        // Draining the CQE reclaims the orphaned slot cleanly.
        assert!(!reactor.submit_and_drain().unwrap());
        assert!(reactor.inner.borrow().ops[slot].is_none());
        assert_eq!(reactor.inner.borrow().free, vec![slot]);
    }

    #[test]
    fn submit_and_drain_wakes_outside_refcell_borrow_allowing_reentrant_poll_and_submit() {
        use std::cell::Cell;
        use std::sync::Arc;
        use std::task::Wake;

        let reactor = UringReactor::new(16).unwrap();
        let fut = Rc::new(RefCell::new(Some(Box::pin(
            reactor.submit_op(|ud| opcode::Nop::new().build().user_data(ud)),
        ))));
        let polled_res = Rc::new(Cell::new(None::<i32>));
        let follow_up: Rc<RefCell<Option<OpFuture>>> = Rc::new(RefCell::new(None));

        // Thread-local callback so a Send+Sync Waker can synchronously poll
        // `fut` and submit a brand-new SQE on the same `UringReactor` inline
        // inside `wake()` during `submit_and_drain()`.
        thread_local! {
            static REENTRANT_CB: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
        }
        struct InlineWaker;
        impl Wake for InlineWaker {
            fn wake(self: Arc<Self>) {
                let cb = REENTRANT_CB.with(|c| c.borrow_mut().take());
                if let Some(f) = cb {
                    f();
                }
            }
        }

        let r_cb = reactor.clone();
        let fut_cb = Rc::clone(&fut);
        let res_cb = Rc::clone(&polled_res);
        let follow_cb = Rc::clone(&follow_up);
        REENTRANT_CB.with(|c| {
            *c.borrow_mut() = Some(Box::new(move || {
                // Re-entrantly poll the completed OpFuture (borrows `inner` mutably)
                // AND submit another op on the same reactor inside `wake()`.
                let mut f = fut_cb.borrow_mut().take().unwrap();
                let mut cx = Context::from_waker(Waker::noop());
                match f.as_mut().poll(&mut cx) {
                    Poll::Ready(res) => res_cb.set(Some(res)),
                    Poll::Pending => panic!("expected OpFuture to be Ready inside wake()"),
                }
                *follow_cb.borrow_mut() =
                    Some(r_cb.submit_op(|ud| opcode::Nop::new().build().user_data(ud)));
            }));
        });

        let waker = Waker::from(Arc::new(InlineWaker));
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(
            fut.borrow_mut().as_mut().unwrap().as_mut().poll(&mut cx),
            Poll::Pending
        ));

        // Must NOT panic with BorrowMutError when InlineWaker runs synchronously.
        assert!(!reactor.submit_and_drain().unwrap());
        assert_eq!(polled_res.get(), Some(0));

        // Complete the follow-up op submitted inline during wake().
        let mut f2 = Box::pin(follow_up.borrow_mut().take().expect("follow-up op"));
        assert!(!reactor.submit_and_drain().unwrap());
        assert_eq!(
            f2.as_mut().poll(&mut Context::from_waker(Waker::noop())),
            Poll::Ready(0)
        );
        assert!(!reactor.has_inflight());
    }
}
