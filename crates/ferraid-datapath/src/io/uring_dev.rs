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
use ferraid_core::blockdev::{AlignedBuf, BlockDev, DevError, DevResult, UnfilledBuf};
use io_uring::{IoUring, opcode, types};

use crate::disk::device::{AccessMode, AnyExclusiveBacking, open_exclusive_backing_any};

const DOORBELL_USER_DATA: u64 = u64::MAX;
const CANCEL_USER_DATA: u64 = u64::MAX - 1;
const MAX_SQ_EBUSY_RETRIES: usize = 64;

fn is_ebusy(err: &std::io::Error) -> bool {
    err.raw_os_error() == Some(libc::EBUSY)
}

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
    doorbell_err: Option<i32>,
}

impl ReactorInner {
    fn push_sqe(&mut self, sqe: io_uring::squeue::Entry) -> std::io::Result<()> {
        self.push_sqe_with(sqe, Self::drain_cqes)
    }

    fn push_cancel_sqe(&mut self, sqe: io_uring::squeue::Entry) -> std::io::Result<()> {
        self.push_sqe_with(sqe, Self::drain_cancel_cqes)
    }

    fn push_sqe_with(
        &mut self,
        sqe: io_uring::squeue::Entry,
        drain: impl FnMut(&mut Self) -> usize,
    ) -> std::io::Result<()> {
        self.push_sqe_inner(sqe, drain, submit_retry_eintr)
    }

    fn push_sqe_inner(
        &mut self,
        sqe: io_uring::squeue::Entry,
        mut drain: impl FnMut(&mut Self) -> usize,
        mut submit: impl FnMut(&IoUring) -> std::io::Result<usize>,
    ) -> std::io::Result<()> {
        // Safety: op buffers are owned by callers that outlive the op (see
        // the module cancellation contract); the doorbell buffer is owned by
        // the coordinator for the reactor's lifetime.
        if unsafe { self.ring.submission().push(&sqe) }.is_ok() {
            return Ok(());
        }
        for _ in 0..MAX_SQ_EBUSY_RETRIES {
            drain(self);
            match submit(&self.ring) {
                Ok(_) => {
                    if unsafe { self.ring.submission().push(&sqe) }.is_ok() {
                        return Ok(());
                    }
                }
                Err(e) if is_ebusy(&e) => continue,
                Err(e) => return Err(e),
            }
        }
        Err(std::io::Error::from_raw_os_error(libc::EAGAIN))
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

    fn drain_cqes(&mut self) -> usize {
        let ReactorInner {
            ring,
            ops,
            free,
            ready_wakers,
            doorbell_fired,
            doorbell_armed,
            doorbell_err,
        } = self;
        let mut reaped = 0usize;
        for cqe in ring.completion() {
            reaped += 1;
            let user_data = cqe.user_data();
            let res = cqe.result();
            if user_data == CANCEL_USER_DATA {
                continue;
            }
            if user_data == DOORBELL_USER_DATA {
                *doorbell_armed = false;
                if res == 8 || res == -libc::EINTR {
                    *doorbell_fired = true;
                } else if res != -libc::ECANCELED {
                    doorbell_err.get_or_insert(res);
                }
                continue;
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
        reaped
    }

    fn submit_cancel_draining_ebusy(&mut self, want: usize, ctx: &str) -> bool {
        self.submit_cancel_draining_ebusy_with(want, ctx, |ring, w| {
            if w == 0 {
                submit_retry_eintr(ring)
            } else {
                submit_and_wait_retry_eintr(ring, w)
            }
        })
    }

    fn submit_cancel_draining_ebusy_with(
        &mut self,
        want: usize,
        ctx: &str,
        mut submit: impl FnMut(&IoUring, usize) -> std::io::Result<usize>,
    ) -> bool {
        let mut ebusy_stall = 0usize;
        loop {
            match submit(&self.ring, want) {
                Ok(_) => {
                    self.drain_cancel_cqes();
                    return true;
                }
                Err(e) if is_ebusy(&e) => {
                    if self.drain_cancel_cqes() > 0 {
                        ebusy_stall = 0;
                    } else {
                        ebusy_stall += 1;
                        if ebusy_stall >= MAX_SQ_EBUSY_RETRIES {
                            log::error!("{ctx} stalled on repeated EBUSY");
                            return false;
                        }
                    }
                }
                Err(e) => {
                    log::error!("{ctx} failed: {e}");
                    return false;
                }
            }
        }
    }

    fn drain_cancel_cqes(&mut self) -> usize {
        let ReactorInner {
            ring,
            ops,
            free,
            doorbell_fired,
            doorbell_armed,
            ..
        } = self;
        let mut reaped = 0usize;
        for cqe in ring.completion() {
            reaped += 1;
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
        reaped
    }
}

#[derive(Clone)]
pub struct UringReactor {
    inner: Rc<RefCell<ReactorInner>>,
}

fn build_ring(sq_depth: u32, cq_depth: u32) -> std::io::Result<IoUring> {
    let cq_depth = cq_depth.max(sq_depth);
    match IoUring::builder()
        .setup_cqsize(cq_depth)
        .setup_single_issuer()
        .setup_coop_taskrun()
        .build(sq_depth)
    {
        Ok(ring) => Ok(ring),
        Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {
            match IoUring::builder()
                .setup_cqsize(cq_depth)
                .setup_coop_taskrun()
                .build(sq_depth)
            {
                Ok(ring) => Ok(ring),
                Err(e2) if e2.raw_os_error() == Some(libc::EINVAL) => {
                    IoUring::builder().setup_cqsize(cq_depth).build(sq_depth)
                }
                Err(e2) => Err(e2),
            }
        }
        Err(e) => Err(e),
    }
}

impl UringReactor {
    pub fn new(depth: u32) -> Result<Self> {
        Self::with_depths(depth, depth.saturating_mul(2))
    }

    pub fn with_depths(sq_depth: u32, cq_depth: u32) -> Result<Self> {
        anyhow::ensure!(sq_depth > 0, "coordinator io_uring SQ depth must be > 0");
        let ring =
            build_ring(sq_depth, cq_depth.max(sq_depth)).context("create coordinator io_uring")?;
        Ok(Self {
            inner: Rc::new(RefCell::new(ReactorInner {
                ring,
                ops: Vec::new(),
                free: Vec::new(),
                ready_wakers: Vec::new(),
                doorbell_fired: false,
                doorbell_armed: false,
                doorbell_err: None,
            })),
        })
    }

    fn wake_ready(&self, mut wakers: Vec<Waker>) {
        if wakers.is_empty() {
            return;
        }
        for w in wakers.drain(..) {
            w.wake();
        }
        if let Ok(mut inner) = self.inner.try_borrow_mut()
            && inner.ready_wakers.is_empty()
            && inner.ready_wakers.capacity() < wakers.capacity()
        {
            inner.ready_wakers = wakers;
        }
    }

    /// Arm (or re-arm) the doorbell: an 8-byte read of the eventfd. The
    /// caller owns `buf` (8 bytes) for the reactor's lifetime.
    pub(crate) fn arm_doorbell(&self, eventfd: i32, buf: *mut u8) -> Result<()> {
        let (res, wakers) = {
            let mut inner = self.inner.borrow_mut();
            anyhow::ensure!(!inner.doorbell_armed, "doorbell already armed");
            let sqe = opcode::Read::new(types::Fd(eventfd), buf, 8)
                .build()
                .user_data(DOORBELL_USER_DATA);
            let res = inner.push_sqe(sqe).context("push doorbell sqe");
            if res.is_ok() {
                inner.doorbell_armed = true;
            }
            (res, std::mem::take(&mut inner.ready_wakers))
        };
        self.wake_ready(wakers);
        res
    }

    /// Submit pending SQEs and block until at least one CQE arrives, then
    /// drain all CQEs (waking op futures strictly AFTER dropping the `RefCell`
    /// borrow so inline/re-entrant wakers can never trigger `BorrowMutError`).
    /// Returns true if the doorbell fired (and consumes that flag).
    pub(crate) fn submit_and_drain(&self) -> Result<bool> {
        self.submit_and_drain_with(|ring, should_block| {
            if should_block {
                submit_and_wait_retry_eintr(ring, 1)
            } else {
                submit_retry_eintr(ring)
            }
        })
    }

    fn submit_and_drain_with(
        &self,
        mut submit: impl FnMut(&IoUring, bool) -> std::io::Result<usize>,
    ) -> Result<bool> {
        let (result, wakers) = {
            let mut inner = self.inner.borrow_mut();
            let mut reaped = inner.drain_cqes();
            let mut submit_err = None;
            for attempt in 0..=MAX_SQ_EBUSY_RETRIES {
                let should_block = reaped == 0
                    && !inner.doorbell_fired
                    && inner.ready_wakers.is_empty()
                    && inner.doorbell_err.is_none();
                match submit(&inner.ring, should_block) {
                    Ok(_) => break,
                    Err(e) if is_ebusy(&e) && attempt < MAX_SQ_EBUSY_RETRIES => {
                        reaped += inner.drain_cqes();
                    }
                    Err(e) => {
                        let ctx = if should_block {
                            "submit_and_wait"
                        } else {
                            "submit"
                        };
                        submit_err = Some(anyhow::Error::new(e).context(ctx));
                        break;
                    }
                }
            }
            if submit_err.is_none() {
                inner.drain_cqes();
            }
            let res = if let Some(err) = submit_err {
                Err(err)
            } else if let Some(err_code) = inner.doorbell_err.take() {
                Err(anyhow::anyhow!("doorbell read failed: {err_code}"))
            } else {
                Ok(std::mem::take(&mut inner.doorbell_fired))
            };
            (res, std::mem::take(&mut inner.ready_wakers))
        };
        self.wake_ready(wakers);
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
        self.cancel_and_drain_with(ReactorInner::push_cancel_sqe, |inner, want, ctx| {
            inner.submit_cancel_draining_ebusy(want, ctx)
        });
    }

    fn cancel_and_drain_with(
        &self,
        mut push_cancel: impl FnMut(&mut ReactorInner, io_uring::squeue::Entry) -> std::io::Result<()>,
        mut submit_cancel: impl FnMut(&mut ReactorInner, usize, &str) -> bool,
    ) {
        let mut inner = self.inner.borrow_mut();
        inner.ready_wakers.clear();
        inner.doorbell_err = None;
        // Drain any already-ready CQEs and flush queued-but-unsubmitted SQEs
        // before issuing AsyncCancel so every in-flight op is known to the
        // kernel.
        inner.drain_cancel_cqes();
        if !submit_cancel(&mut inner, 0, "cancel_and_drain initial submit") {
            return;
        }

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
        for slot in to_cancel {
            if inner.ops[slot].is_none() {
                continue;
            }
            let sqe = opcode::AsyncCancel::new(slot as u64)
                .build()
                .user_data(CANCEL_USER_DATA);
            if let Err(e) = push_cancel(&mut inner, sqe) {
                log::warn!("failed to push AsyncCancel for slot {slot}: {e}");
            }
        }
        let mut doorbell_cancel_pushed = !inner.doorbell_armed;
        if inner.doorbell_armed {
            let sqe = opcode::AsyncCancel::new(DOORBELL_USER_DATA)
                .build()
                .user_data(CANCEL_USER_DATA);
            match push_cancel(&mut inner, sqe) {
                Ok(()) => doorbell_cancel_pushed = true,
                Err(e) => log::warn!("failed to push AsyncCancel for doorbell: {e}"),
            }
        }
        while inner.ops.iter().any(Option::is_some) || inner.doorbell_armed {
            if inner.doorbell_armed && !doorbell_cancel_pushed {
                let sqe = opcode::AsyncCancel::new(DOORBELL_USER_DATA)
                    .build()
                    .user_data(CANCEL_USER_DATA);
                if push_cancel(&mut inner, sqe).is_ok() {
                    doorbell_cancel_pushed = true;
                } else if inner.ops.iter().all(Option::is_none) {
                    log::error!(
                        "cancel_and_drain could not cancel armed doorbell; stopping drain to avoid deadlock"
                    );
                    break;
                }
            }
            if !submit_cancel(&mut inner, 1, "cancel_and_drain submit_and_wait") {
                break;
            }
        }
        // Flush any trailing AsyncCancel SQEs so they cannot leak onto reused
        // slots, then reap trailing CANCEL_USER_DATA CQEs.
        if !inner.ring.submission().is_empty() {
            let _ = submit_cancel(&mut inner, 0, "cancel_and_drain trailing flush");
        }
        inner.drain_cancel_cqes();
    }

    fn submit_op(&self, sqe_for_slot: impl FnOnce(u64) -> io_uring::squeue::Entry) -> OpFuture {
        self.submit_op_with(sqe_for_slot, ReactorInner::push_sqe)
    }

    fn submit_op_with(
        &self,
        sqe_for_slot: impl FnOnce(u64) -> io_uring::squeue::Entry,
        push: impl FnOnce(&mut ReactorInner, io_uring::squeue::Entry) -> std::io::Result<()>,
    ) -> OpFuture {
        let (slot, wakers) = {
            let mut inner = self.inner.borrow_mut();
            let slot = inner.alloc_slot();
            let sqe = sqe_for_slot(slot as u64);
            if let Err(e) = push(&mut inner, sqe) {
                let errno = match e.raw_os_error() {
                    Some(code @ (libc::EAGAIN | libc::EINTR | libc::ENOMEM | libc::EBUSY)) => code,
                    _ => libc::EAGAIN,
                };
                log::warn!("failed to push sqe: {e} (surfacing transient errno {errno})");
                inner.ops[slot] = Some(OpSlot::Done(-errno));
            }
            (slot, std::mem::take(&mut inner.ready_wakers))
        };
        self.wake_ready(wakers);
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
                if std::thread::panicking() {
                    log::error!(
                        "io op dropped mid-flight during panic unwind (slot {}); aborting to prevent DMA UAF",
                        self.slot
                    );
                    std::process::abort();
                }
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
    /// Open `path` exclusively read-write via `open_exclusive_backing_any` and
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
            transient: matches!(
                errno,
                libc::EAGAIN | libc::EINTR | libc::ENOMEM | libc::EBUSY
            ),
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

    async fn read_at(&self, off: u64, buf: &mut UnfilledBuf) -> DevResult<()> {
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
    use ferraid_core::blockdev::MaybeFilled;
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

            let mut rbuf1 = MaybeFilled::new_unfilled(4096);
            let mut rbuf2 = MaybeFilled::new_unfilled(4096);
            let (r1, r2) =
                smol::future::zip(rbuf1.read_from(&dev_io, 4096), rbuf2.read_from(&dev_io, 0))
                    .await;
            r1.unwrap();
            r2.unwrap();
            assert_eq!(rbuf1.as_filled().unwrap().as_slice(), wbuf.as_slice());
            assert!(
                rbuf2
                    .as_filled()
                    .unwrap()
                    .as_slice()
                    .iter()
                    .all(|&b| b == 0)
            );
        });
    }

    #[test]
    fn map_res_maps_errors_and_short_io() {
        for errno in [libc::EAGAIN, libc::EINTR, libc::ENOMEM, libc::EBUSY] {
            assert_eq!(
                map_res(-errno, 4096),
                Err(DevError::Io {
                    errno,
                    transient: true,
                })
            );
        }
        for errno in [libc::EIO, libc::ENODEV, libc::ENOSPC, libc::ETIMEDOUT] {
            assert_eq!(
                map_res(-errno, 4096),
                Err(DevError::Io {
                    errno,
                    transient: false,
                })
            );
        }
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
            let mut rbuf = MaybeFilled::new_unfilled(4096);
            assert_eq!(
                rbuf.read_from(&dev, 12288).await.unwrap().as_slice(),
                wbuf.as_slice()
            );

            // Neighboring pages remain zero.
            assert!(
                rbuf.read_from(&dev, 8192)
                    .await
                    .unwrap()
                    .as_slice()
                    .iter()
                    .all(|&b| b == 0)
            );

            // Out-of-bounds read on inner slice fails without corrupting parent.
            assert_eq!(
                rbuf.read_from(&inner, 4096).await.unwrap_err(),
                DevError::InvalidRange
            );

            // Reads through inner see data written via outer at relative offset 8192.
            let mut wbuf2 = AlignedBuf::new(4096);
            wbuf2.as_mut_slice().fill(0x3C);
            outer.write_at(8192, &wbuf2).await.unwrap();
            assert_eq!(
                rbuf.read_from(&inner, 0).await.unwrap().as_slice(),
                wbuf2.as_slice()
            );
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

    #[test]
    fn push_sqe_drains_cqes_beyond_ring_depth() {
        let reactor = UringReactor::new(8).unwrap();
        let mut futs = Vec::new();
        for _ in 0..64 {
            futs.push(Box::pin(
                reactor.submit_op(|ud| opcode::Nop::new().build().user_data(ud)),
            ));
        }
        let mut pending = futs;
        let mut done = 0usize;
        let cx_waker = Waker::noop();
        let mut cx = Context::from_waker(cx_waker);
        while !pending.is_empty() {
            let mut next = Vec::new();
            for mut fut in pending {
                match fut.as_mut().poll(&mut cx) {
                    Poll::Ready(res) => {
                        assert_eq!(res, 0);
                        done += 1;
                    }
                    Poll::Pending => next.push(fut),
                }
            }
            pending = next;
            if !pending.is_empty() {
                assert!(!reactor.submit_and_drain().unwrap());
            }
        }
        assert_eq!(done, 64);
        assert!(!reactor.has_inflight());
    }

    #[test]
    fn submit_and_drain_recovers_from_cq_overflow_ebusy() {
        let reactor = UringReactor::new(8).unwrap();
        let efd = new_unset_eventfd();
        let mut futs = Vec::new();
        // Register 40 PollAdds on an unset eventfd so none complete yet (CQ
        // stays empty across submission batches of 8).
        for _ in 0..40 {
            let slot = reactor.inner.borrow_mut().alloc_slot();
            let sqe = opcode::PollAdd::new(types::Fd(efd.as_raw_fd()), libc::POLLIN as u32)
                .build()
                .user_data(slot as u64);
            let pushed = unsafe { reactor.inner.borrow_mut().ring.submission().push(&sqe) };
            if pushed.is_err() {
                submit_retry_eintr(&reactor.inner.borrow().ring).unwrap();
                unsafe {
                    reactor
                        .inner
                        .borrow_mut()
                        .ring
                        .submission()
                        .push(&sqe)
                        .expect("sq slot after submit");
                }
            }
            futs.push(Box::pin(OpFuture {
                reactor: reactor.clone(),
                slot,
                claimed: false,
            }));
        }
        submit_retry_eintr(&reactor.inner.borrow().ring).unwrap();

        // Signaling the eventfd completes all 40 PollAdds at once: 16 fill the
        // CQ ring and 24 spill into `cq_overflow_list` (> 2 * CQ size).
        let val: u64 = 1;
        // Safety: writing an 8-byte u64 to our valid eventfd.
        assert_eq!(
            unsafe { libc::write(efd.as_raw_fd(), &val as *const u64 as *const _, 8) },
            8
        );

        // Queue one pending Nop SQE so `submit_and_drain` has both a queued
        // submission and > 2 * CQ completed overflow entries to flush.
        let nop_slot = reactor.inner.borrow_mut().alloc_slot();
        let nop = opcode::Nop::new().build().user_data(nop_slot as u64);
        unsafe {
            reactor
                .inner
                .borrow_mut()
                .ring
                .submission()
                .push(&nop)
                .expect("sq slot for trailing nop");
        }
        futs.push(Box::pin(OpFuture {
            reactor: reactor.clone(),
            slot: nop_slot,
            claimed: false,
        }));

        let mut pending = futs;
        let mut done = 0usize;
        let mut cx = Context::from_waker(Waker::noop());
        while !pending.is_empty() {
            assert!(!reactor.submit_and_drain().unwrap());
            let mut next = Vec::new();
            for mut fut in pending {
                match fut.as_mut().poll(&mut cx) {
                    Poll::Ready(res) => {
                        assert!(res >= 0, "unexpected error cqe: {res}");
                        done += 1;
                    }
                    Poll::Pending => next.push(fut),
                }
            }
            pending = next;
        }
        assert_eq!(done, 41);
        assert!(!reactor.has_inflight());
    }

    fn queue_poll_adds_on_tiny_ring(
        reactor: &UringReactor,
        efd_raw: i32,
        count: usize,
    ) -> Vec<Pin<Box<OpFuture>>> {
        let mut futs = Vec::with_capacity(count);
        for _ in 0..count {
            let slot = reactor.inner.borrow_mut().alloc_slot();
            let sqe = opcode::PollAdd::new(types::Fd(efd_raw), libc::POLLIN as u32)
                .build()
                .user_data(slot as u64);
            let pushed = unsafe { reactor.inner.borrow_mut().ring.submission().push(&sqe) };
            if pushed.is_err() {
                submit_retry_eintr(&reactor.inner.borrow().ring).unwrap();
                unsafe {
                    reactor
                        .inner
                        .borrow_mut()
                        .ring
                        .submission()
                        .push(&sqe)
                        .expect("sq slot after submit");
                }
            }
            futs.push(Box::pin(OpFuture {
                reactor: reactor.clone(),
                slot,
                claimed: false,
            }));
        }
        submit_retry_eintr(&reactor.inner.borrow().ring).unwrap();
        futs
    }

    fn signal_eventfd(efd_raw: i32) {
        let val: u64 = 1;
        // Safety: writing an 8-byte u64 to our valid eventfd.
        assert_eq!(
            unsafe { libc::write(efd_raw, &val as *const u64 as *const _, 8) },
            8
        );
    }

    #[test]
    fn push_sqe_inner_retries_ebusy_propagates_hard_error_and_stalls_with_eagain() {
        // 1. Transient EBUSY retries drain CQEs and then succeed once submit clears.
        {
            let reactor = UringReactor::new(2).unwrap();
            let mut futs = Vec::new();
            for _ in 0..2 {
                let slot = reactor.inner.borrow_mut().alloc_slot();
                let sqe = opcode::Nop::new().build().user_data(slot as u64);
                unsafe {
                    reactor
                        .inner
                        .borrow_mut()
                        .ring
                        .submission()
                        .push(&sqe)
                        .expect("sq slot");
                }
                futs.push(Box::pin(OpFuture {
                    reactor: reactor.clone(),
                    slot,
                    claimed: false,
                }));
            }

            let mut ebusy_left = 3usize;
            let mut drain_calls = 0usize;
            let extra_slot = reactor.inner.borrow_mut().alloc_slot();
            let extra_sqe = opcode::Nop::new().build().user_data(extra_slot as u64);
            let push_res = reactor.inner.borrow_mut().push_sqe_inner(
                extra_sqe,
                |inner| {
                    drain_calls += 1;
                    inner.drain_cqes()
                },
                |ring| {
                    if ebusy_left > 0 {
                        ebusy_left -= 1;
                        Err(std::io::Error::from_raw_os_error(libc::EBUSY))
                    } else {
                        submit_retry_eintr(ring)
                    }
                },
            );
            futs.push(Box::pin(OpFuture {
                reactor: reactor.clone(),
                slot: extra_slot,
                claimed: false,
            }));
            assert!(push_res.is_ok(), "transient EBUSY should recover");
            assert_eq!(ebusy_left, 0);
            assert_eq!(drain_calls, 4);

            let mut cx = Context::from_waker(Waker::noop());
            let mut pending = futs;
            while !pending.is_empty() {
                assert!(!reactor.submit_and_drain().unwrap());
                pending.retain_mut(|fut| matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
            }
            assert!(!reactor.has_inflight());
        }

        // 2. Non-EBUSY submit error propagates immediately without exhausting retries.
        {
            let reactor = UringReactor::new(2).unwrap();
            let mut futs = Vec::new();
            for _ in 0..2 {
                let slot = reactor.inner.borrow_mut().alloc_slot();
                let sqe = opcode::Nop::new().build().user_data(slot as u64);
                unsafe {
                    reactor
                        .inner
                        .borrow_mut()
                        .ring
                        .submission()
                        .push(&sqe)
                        .expect("sq slot");
                }
                futs.push(Box::pin(OpFuture {
                    reactor: reactor.clone(),
                    slot,
                    claimed: false,
                }));
            }

            let mut submit_calls = 0usize;
            let extra_sqe = opcode::Nop::new().build().user_data(CANCEL_USER_DATA);
            let err = reactor
                .inner
                .borrow_mut()
                .push_sqe_inner(extra_sqe, ReactorInner::drain_cqes, |_| {
                    submit_calls += 1;
                    Err(std::io::Error::from_raw_os_error(libc::ENOMEM))
                })
                .expect_err("non-EBUSY error must propagate");
            reactor.cancel_and_drain();
            drop(futs);
            assert_eq!(err.raw_os_error(), Some(libc::ENOMEM));
            assert_eq!(submit_calls, 1);
            assert!(!reactor.has_inflight());
        }

        // 3. Repeated EBUSY across all MAX_SQ_EBUSY_RETRIES stalls with EAGAIN.
        {
            let reactor = UringReactor::new(2).unwrap();
            let mut futs = Vec::new();
            for _ in 0..2 {
                let slot = reactor.inner.borrow_mut().alloc_slot();
                let sqe = opcode::Nop::new().build().user_data(slot as u64);
                unsafe {
                    reactor
                        .inner
                        .borrow_mut()
                        .ring
                        .submission()
                        .push(&sqe)
                        .expect("sq slot");
                }
                futs.push(Box::pin(OpFuture {
                    reactor: reactor.clone(),
                    slot,
                    claimed: false,
                }));
            }

            let mut submit_calls = 0usize;
            let extra_sqe = opcode::Nop::new().build().user_data(CANCEL_USER_DATA);
            let err = reactor
                .inner
                .borrow_mut()
                .push_sqe_inner(extra_sqe, ReactorInner::drain_cqes, |_| {
                    submit_calls += 1;
                    Err(std::io::Error::from_raw_os_error(libc::EBUSY))
                })
                .expect_err("persistent EBUSY must stall with EAGAIN");
            reactor.cancel_and_drain();
            drop(futs);
            assert_eq!(err.raw_os_error(), Some(libc::EAGAIN));
            assert_eq!(submit_calls, MAX_SQ_EBUSY_RETRIES);
            assert!(!reactor.has_inflight());
        }
    }

    #[test]
    fn submit_op_surfaces_transient_errno_and_reclaims_slot_on_push_failure() {
        let reactor = UringReactor::new(4).unwrap();
        let mut cx = Context::from_waker(Waker::noop());

        for (injected, expected) in [
            (libc::EAGAIN, libc::EAGAIN),
            (libc::EINTR, libc::EINTR),
            (libc::ENOMEM, libc::ENOMEM),
            (libc::EBUSY, libc::EBUSY),
            (libc::EIO, libc::EAGAIN),
        ] {
            let mut fut = Box::pin(reactor.submit_op_with(
                |ud| opcode::Nop::new().build().user_data(ud),
                |_, _| Err(std::io::Error::from_raw_os_error(injected)),
            ));
            assert_eq!(
                fut.as_mut().poll(&mut cx),
                Poll::Ready(-expected),
                "injected errno {injected} should surface as -{expected}"
            );
            assert!(!reactor.has_inflight());
        }
    }

    #[test]
    fn submit_and_drain_handles_ebusy_retry_exhaustion_and_doorbell_error() {
        // 1. Transient EBUSY retries drain CQEs and recover cleanly.
        {
            let reactor = UringReactor::new(4).unwrap();
            let mut fut =
                Box::pin(reactor.submit_op(|ud| opcode::Nop::new().build().user_data(ud)));
            let mut ebusy_left = 2usize;
            let fired = reactor
                .submit_and_drain_with(|ring, should_block| {
                    if ebusy_left > 0 {
                        ebusy_left -= 1;
                        Err(std::io::Error::from_raw_os_error(libc::EBUSY))
                    } else if should_block {
                        submit_and_wait_retry_eintr(ring, 1)
                    } else {
                        submit_retry_eintr(ring)
                    }
                })
                .unwrap();
            assert!(!fired);
            assert_eq!(ebusy_left, 0);
            assert_eq!(
                fut.as_mut().poll(&mut Context::from_waker(Waker::noop())),
                Poll::Ready(0)
            );
            assert!(!reactor.has_inflight());
        }

        // 2. Exhausted EBUSY retry budget surfaces submit_and_wait / submit error context.
        {
            let reactor = UringReactor::new(4).unwrap();
            let mut attempts = 0usize;
            let err_blocking = reactor
                .submit_and_drain_with(|_, should_block| {
                    assert!(should_block);
                    attempts += 1;
                    Err(std::io::Error::from_raw_os_error(libc::EBUSY))
                })
                .expect_err("exhausted EBUSY retries must fail");
            assert_eq!(attempts, MAX_SQ_EBUSY_RETRIES + 1);
            assert!(
                format!("{err_blocking:#}").contains("submit_and_wait"),
                "got: {err_blocking:#}"
            );
            assert!(
                err_blocking
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(is_ebusy)
            );

            // Non-blocking path (`doorbell_fired == true`) surfaces `"submit"` context.
            reactor.inner.borrow_mut().doorbell_fired = true;
            let err_nonblock = reactor
                .submit_and_drain_with(|_, should_block| {
                    assert!(!should_block);
                    Err(std::io::Error::from_raw_os_error(libc::ENOMEM))
                })
                .expect_err("non-blocking submit error must fail");
            assert!(
                format!("{err_nonblock:#}").contains("submit"),
                "got: {err_nonblock:#}"
            );
            reactor.inner.borrow_mut().doorbell_fired = false;
        }

        // 3. Fatal doorbell CQE error (invalid fd -> -EBADF) surfaces as an Err.
        {
            let reactor = UringReactor::new(4).unwrap();
            let mut buf = Box::new(0u64);
            reactor
                .arm_doorbell(-1, &mut *buf as *mut u64 as *mut u8)
                .unwrap();
            let err = reactor
                .submit_and_drain()
                .expect_err("doorbell read on bad fd must fail");
            assert!(
                format!("{err:#}").contains("doorbell read failed"),
                "got: {err:#}"
            );
            assert!(!reactor.inner.borrow().doorbell_armed);
        }
    }

    #[test]
    fn submit_cancel_draining_ebusy_resets_stall_on_progress_and_stops_on_stall_or_error() {
        // 1. EBUSY that makes progress by draining a CQE resets the stall counter
        //    and succeeds once submit returns Ok.
        {
            let reactor = UringReactor::new(4).unwrap();
            let fut = reactor.submit_op(|ud| opcode::Nop::new().build().user_data(ud));
            submit_retry_eintr(&reactor.inner.borrow().ring).unwrap();
            // Wait until the Nop CQE sits ready in the CQ ring without draining it.
            submit_and_wait_retry_eintr(&reactor.inner.borrow().ring, 1).unwrap();

            let mut ebusy_left = 2usize;
            let ok = reactor
                .inner
                .borrow_mut()
                .submit_cancel_draining_ebusy_with(0, "test progress reset", |ring, _| {
                    if ebusy_left > 0 {
                        ebusy_left -= 1;
                        Err(std::io::Error::from_raw_os_error(libc::EBUSY))
                    } else {
                        submit_retry_eintr(ring)
                    }
                });
            drop(fut);
            assert!(ok);
            assert_eq!(ebusy_left, 0);
            assert!(!reactor.has_inflight());
        }

        // 2. Repeated EBUSY with zero CQE progress stops after MAX_SQ_EBUSY_RETRIES.
        {
            let reactor = UringReactor::new(4).unwrap();
            let mut calls = 0usize;
            let ok = reactor
                .inner
                .borrow_mut()
                .submit_cancel_draining_ebusy_with(1, "test stall cap", |_, _| {
                    calls += 1;
                    Err(std::io::Error::from_raw_os_error(libc::EBUSY))
                });
            assert!(!ok);
            assert_eq!(calls, MAX_SQ_EBUSY_RETRIES);
        }

        // 3. Non-EBUSY submit error returns false immediately.
        {
            let reactor = UringReactor::new(4).unwrap();
            let mut calls = 0usize;
            let ok = reactor
                .inner
                .borrow_mut()
                .submit_cancel_draining_ebusy_with(0, "test hard error", |_, _| {
                    calls += 1;
                    Err(std::io::Error::from_raw_os_error(libc::EIO))
                });
            assert!(!ok);
            assert_eq!(calls, 1);
        }
    }

    #[test]
    fn cancel_and_drain_retries_failed_doorbell_cancel_and_avoids_deadlock_when_uncancellable() {
        // 1. Initial doorbell AsyncCancel push fails once (EAGAIN), then succeeds
        //    on retry inside the drain loop and tears down cleanly.
        {
            let reactor = UringReactor::new(4).unwrap();
            let efd = new_unset_eventfd();
            let mut buf = Box::new(0u64);
            reactor
                .arm_doorbell(efd.as_raw_fd(), &mut *buf as *mut u64 as *mut u8)
                .unwrap();
            let pend_fut = reactor.submit_op(|ud| {
                opcode::PollAdd::new(types::Fd(efd.as_raw_fd()), libc::POLLIN as u32)
                    .build()
                    .user_data(ud)
            });

            let mut failed_doorbell_once = false;
            let mut failed_op_once = false;
            reactor.cancel_and_drain_with(
                |inner, sqe| {
                    if !failed_op_once {
                        failed_op_once = true;
                        // Still allow op to complete when doorbell succeeds below by
                        // pushing via real path on the next call, or cancel real slot here.
                        // Fail only the doorbell's first push and test op push error log too.
                        inner.push_cancel_sqe(sqe)
                    } else if !failed_doorbell_once {
                        failed_doorbell_once = true;
                        Err(std::io::Error::from_raw_os_error(libc::EAGAIN))
                    } else {
                        inner.push_cancel_sqe(sqe)
                    }
                },
                |inner, want, ctx| inner.submit_cancel_draining_ebusy(want, ctx),
            );
            assert!(failed_doorbell_once);
            assert!(!reactor.has_inflight());
            assert!(!reactor.inner.borrow().doorbell_armed);
            drop(pend_fut);
            drop(buf);
        }

        // 2. When no ops remain and doorbell AsyncCancel persistently fails,
        //    cancel_and_drain breaks out instead of deadlocking forever.
        {
            let reactor = UringReactor::new(4).unwrap();
            let efd = new_unset_eventfd();
            let mut buf = Box::new(0u64);
            reactor
                .arm_doorbell(efd.as_raw_fd(), &mut *buf as *mut u64 as *mut u8)
                .unwrap();

            let mut push_attempts = 0usize;
            reactor.cancel_and_drain_with(
                |_, _| {
                    push_attempts += 1;
                    Err(std::io::Error::from_raw_os_error(libc::EAGAIN))
                },
                |inner, want, ctx| inner.submit_cancel_draining_ebusy(want, ctx),
            );
            assert_eq!(push_attempts, 2);
            assert!(reactor.inner.borrow().doorbell_armed);

            // Real cancel_and_drain now cleans up the armed doorbell before `buf` drops.
            reactor.cancel_and_drain();
            assert!(!reactor.inner.borrow().doorbell_armed);
            drop(buf);
        }

        // 3. Initial submit failure in cancel_and_drain exits early safely, and
        //    submit_and_wait failure inside the drain loop breaks cleanly.
        {
            let reactor = UringReactor::new(4).unwrap();
            let efd = new_unset_eventfd();
            let pend_fut = reactor.submit_op(|ud| {
                opcode::PollAdd::new(types::Fd(efd.as_raw_fd()), libc::POLLIN as u32)
                    .build()
                    .user_data(ud)
            });

            // Early exit on initial submit failure.
            reactor.cancel_and_drain_with(ReactorInner::push_cancel_sqe, |_, _, _| false);
            assert!(reactor.has_inflight());

            // Drain-loop submit_and_wait failure breaks cleanly, marking slot Orphaned.
            let mut first = true;
            reactor.cancel_and_drain_with(
                |_, _| Err(std::io::Error::from_raw_os_error(libc::EAGAIN)),
                |inner, want, ctx| {
                    if first {
                        first = false;
                        inner.submit_cancel_draining_ebusy(want, ctx)
                    } else {
                        false
                    }
                },
            );
            assert!(reactor.has_inflight());

            // Real cancel_and_drain cleans up before pend_fut drops.
            reactor.cancel_and_drain();
            assert!(!reactor.has_inflight());
            drop(pend_fut);
        }
    }

    #[test]
    fn cancel_and_drain_recovers_from_cq_overflow_ebusy_and_cancels_doorbell_on_tiny_ring() {
        let reactor = UringReactor::new(2).unwrap();
        let efd_fire = new_unset_eventfd();
        let efd_wait = new_unset_eventfd();
        let mut doorbell_buf = Box::new(0u64);

        // Arm a blocking doorbell plus several pending PollAdds on `efd_wait`,
        // alongside 32 PollAdds on `efd_fire` that will overflow the tiny CQ.
        reactor
            .arm_doorbell(
                efd_wait.as_raw_fd(),
                &mut *doorbell_buf as *mut u64 as *mut u8,
            )
            .unwrap();
        submit_retry_eintr(&reactor.inner.borrow().ring).unwrap();

        let pending_futs = queue_poll_adds_on_tiny_ring(&reactor, efd_wait.as_raw_fd(), 8);
        let overflow_futs = queue_poll_adds_on_tiny_ring(&reactor, efd_fire.as_raw_fd(), 32);

        // Fire all 32 PollAdds into CQ overflow and queue one unsubmitted Nop so
        // `cancel_and_drain` exercises tiny-SQ backpressure and trailing cancel
        // flushing across the 2-entry SQ ring.
        signal_eventfd(efd_fire.as_raw_fd());
        let nop_slot = reactor.inner.borrow_mut().alloc_slot();
        let nop = opcode::Nop::new().build().user_data(nop_slot as u64);
        unsafe {
            reactor
                .inner
                .borrow_mut()
                .ring
                .submission()
                .push(&nop)
                .expect("sq slot");
        }
        let nop_fut = OpFuture {
            reactor: reactor.clone(),
            slot: nop_slot,
            claimed: false,
        };

        reactor.cancel_and_drain();
        assert!(!reactor.has_inflight());
        {
            let inner = reactor.inner.borrow();
            assert!(!inner.doorbell_armed);
            assert!(!inner.doorbell_fired);
            assert!(inner.ops.iter().all(Option::is_none));
        }

        drop(nop_fut);
        drop(overflow_futs);
        drop(pending_futs);
        drop(doorbell_buf);
    }

    #[test]
    fn with_depths_configures_decoupled_sq_and_cq() {
        let reactor = UringReactor::with_depths(1024, 8192).unwrap();
        {
            let inner = reactor.inner.borrow();
            assert!(inner.ring.params().sq_entries() >= 1024);
            assert!(inner.ring.params().cq_entries() >= 8192);
        }
        let mut fut = Box::pin(reactor.submit_op(|ud| opcode::Nop::new().build().user_data(ud)));
        assert!(!reactor.submit_and_drain().unwrap());
        assert_eq!(
            fut.as_mut().poll(&mut Context::from_waker(Waker::noop())),
            Poll::Ready(0)
        );
        assert!(!reactor.has_inflight());
    }
}
