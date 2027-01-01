//! Hot-path per-vdev `ublk` queue handler, thread-local completion router,
//! eventfd completion pump, and kernel device spawn wrapper.
//!
//! Strictly monomorphized (`UblkIoHandler`, zero `dyn Trait`, zero steady-state
//! heap allocations on the I/O path).

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll, Waker};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Result;
use ferraid_core::blockdev::{PooledBuf, ScratchPool};
use io_uring::{opcode, types};
use libublk::io::{UblkDev, UblkQueue};
use libublk::uring_async::ublk_submit_sqe_async;

use crate::coordinator::{CoordHandle, CoordMsg, IoReply, QueueBridge, VdevOp};
use crate::io::mem_budget::{effective_ram_bytes, vdev_scratch_budget_bytes};
use crate::io::metered_dev::AtomicIoClassHist;
use crate::ublk::{
    PreparedUblkTarget, UblkCtrlMode, UblkIoHandler, UblkSpawnSpec, basic_ublk_params_for_io_align,
    decode_ublk_iod, run_ublk_queue, spawn_ublk_device_with_teardown,
};

/// Queue-thread-local completion router: per-tag parked wakers + results.
pub(super) struct ReplyRouter {
    results: RefCell<Vec<Option<IoReply>>>,
    wakers: RefCell<Vec<Option<Waker>>>,
    pump_failed: Cell<bool>,
}

impl ReplyRouter {
    pub(super) fn new(depth: usize) -> Rc<Self> {
        Rc::new(Self {
            results: RefCell::new((0..depth).map(|_| None).collect()),
            wakers: RefCell::new((0..depth).map(|_| None).collect()),
            pump_failed: Cell::new(false),
        })
    }

    pub(super) fn is_failed(&self) -> bool {
        self.pump_failed.get()
    }

    pub(super) fn deliver(&self, reply: IoReply) {
        let tag = reply.tag as usize;
        self.results.borrow_mut()[tag] = Some(reply);
        let waker = self.wakers.borrow_mut()[tag].take();
        if let Some(w) = waker {
            w.wake();
        }
    }

    /// Mark the completion pump permanently dead and wake every parked tag
    /// without an already-delivered reply using `errno` (typically `-EIO`).
    pub(super) fn fail_parked(&self, errno: i32) {
        self.pump_failed.set(true);
        let mut to_wake = Vec::new();
        {
            let mut results = self.results.borrow_mut();
            let mut wakers = self.wakers.borrow_mut();
            for (tag, (res_slot, waker_slot)) in
                results.iter_mut().zip(wakers.iter_mut()).enumerate()
            {
                if let Some(w) = waker_slot.take() {
                    if res_slot.is_none() {
                        *res_slot = Some(IoReply {
                            tag: tag as u16,
                            result: errno,
                            data: None,
                        });
                    }
                    to_wake.push(w);
                }
            }
        }
        for w in to_wake {
            w.wake();
        }
    }
}

pub(super) struct TagReply<'a> {
    pub(super) router: &'a ReplyRouter,
    pub(super) tag: u16,
}

impl Future for TagReply<'_> {
    type Output = IoReply;

    fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<IoReply> {
        if let Some(r) = self.router.results.borrow_mut()[self.tag as usize].take() {
            return Poll::Ready(r);
        }
        if self.router.pump_failed.get() {
            return Poll::Ready(IoReply {
                tag: self.tag,
                result: -libc::EIO,
                data: None,
            });
        }
        self.router.wakers.borrow_mut()[self.tag as usize] = Some(cx.waker().clone());
        Poll::Pending
    }
}

/// Cadence for trimming unused low-watermark buffers from each active vdev's
/// `ScratchPool` while traffic is running.
const VD_SCRATCH_TRIM_INTERVAL: Duration = Duration::from_secs(10);

struct VdQueueHandler {
    vdev: usize,
    read_only: bool,
    coord: CoordHandle,
    bridge: Arc<QueueBridge>,
    router: Rc<ReplyRouter>,
    pool: Rc<RefCell<ScratchPool>>,
    last_trim: Cell<Instant>,
    guest_telemetry: Arc<AtomicIoClassHist>,
}

#[inline]
pub(super) fn build_vdev_op_for_ublk(
    op: u32,
    off: u64,
    bytes: u64,
    read_only: bool,
    pump_failed: bool,
    io_buf: &[u8],
    pool: &Rc<RefCell<ScratchPool>>,
) -> std::result::Result<VdevOp, i32> {
    if read_only
        && matches!(
            op,
            libublk::sys::UBLK_IO_OP_WRITE
                | libublk::sys::UBLK_IO_OP_DISCARD
                | libublk::sys::UBLK_IO_OP_WRITE_ZEROES
        )
    {
        return Err(-libc::EROFS);
    }

    if pump_failed {
        return Err(-libc::EIO);
    }

    if bytes > io_buf.len() as u64 {
        log::warn!(
            "ublk op {op} len {} exceeds max_io_buf_bytes {}",
            bytes,
            io_buf.len()
        );
        return Err(-libc::EINVAL);
    }

    match op {
        libublk::sys::UBLK_IO_OP_READ => {
            let buf = pool.borrow_mut().take_unfilled(bytes as usize);
            Ok(VdevOp::Read { off, buf })
        }
        libublk::sys::UBLK_IO_OP_WRITE => {
            let data = pool
                .borrow_mut()
                .take_unfilled(bytes as usize)
                .fill_from_slice(&io_buf[..bytes as usize]);
            Ok(VdevOp::Write { off, data })
        }
        libublk::sys::UBLK_IO_OP_FLUSH => Ok(VdevOp::Flush),
        _ => {
            log::warn!("unsupported ublk op: {op}");
            Err(-libc::EINVAL)
        }
    }
}

impl UblkIoHandler for VdQueueHandler {
    fn spawn_aux<'dev>(&self, exe: &smol::LocalExecutor<'dev>) {
        exe.spawn(vd_pump_task(self.bridge.clone(), self.router.clone()))
            .detach();
    }

    fn on_idle(&self) {
        let freed = self.pool.borrow_mut().clear();
        if freed > 0 {
            log::trace!(
                "vdev {} ScratchPool cleared {} KiB on idle",
                self.vdev,
                freed / 1024
            );
        }
    }

    async fn handle_io(&self, q: &UblkQueue<'_>, tag: u16, io_buf: &mut [u8]) -> i32 {
        let t0 = Instant::now();
        if t0.duration_since(self.last_trim.get()) >= VD_SCRATCH_TRIM_INTERVAL {
            self.last_trim.set(t0);
            self.pool.borrow_mut().trim_surplus();
        }
        let (op, off, bytes) = decode_ublk_iod(q.get_iod(tag));

        let vop = match build_vdev_op_for_ublk(
            op,
            off,
            bytes,
            self.read_only,
            self.router.is_failed(),
            io_buf,
            &self.pool,
        ) {
            Ok(vop) => vop,
            Err(errno) => return errno,
        };

        let is_read = matches!(vop, VdevOp::Read { .. });
        self.coord.send(CoordMsg::Io {
            vdev: self.vdev,
            tag,
            op: vop,
            reply: self.bridge.clone(),
        });
        let reply = TagReply {
            router: &self.router,
            tag,
        }
        .await;
        let mut result = reply.result;
        if let Some(data) = reply.data {
            // Guard guarantees immediate ScratchPool recycling on BOTH
            // READ and WRITE and across BOTH success and error replies.
            let returned = PooledBuf::from_maybe_filled(&self.pool, data);
            if is_read && result > 0 {
                let want = result as usize;
                if let Some(filled) = returned.as_filled()
                    && filled.as_slice().len() >= want
                    && io_buf.len() >= want
                {
                    io_buf[..want].copy_from_slice(&filled.as_slice()[..want]);
                } else {
                    debug_assert!(
                        false,
                        "ublk READ reply invariant violated: result={result}, filled={:?}, io_buf_len={}",
                        returned
                            .as_filled()
                            .map(ferraid_core::blockdev::AlignedBuf::len),
                        io_buf.len()
                    );
                    log::error!(
                        "vdev {} READ reply invariant violated: result={result}, filled={:?}, io_buf_len={}",
                        self.vdev,
                        returned
                            .as_filled()
                            .map(ferraid_core::blockdev::AlignedBuf::len),
                        io_buf.len()
                    );
                    result = -libc::EIO;
                }
            }
        } else if is_read && result > 0 {
            debug_assert!(false, "ublk READ reply missing buffer: result={result}");
            log::error!(
                "vdev {} READ reply missing buffer: result={result}",
                self.vdev
            );
            result = -libc::EIO;
        }
        let elapsed_us = t0.elapsed().as_micros() as u64;
        match op {
            libublk::sys::UBLK_IO_OP_READ => self.guest_telemetry.record_read_us(elapsed_us),
            libublk::sys::UBLK_IO_OP_WRITE => self.guest_telemetry.record_write_us(elapsed_us),
            libublk::sys::UBLK_IO_OP_FLUSH => self.guest_telemetry.record_flush_us(elapsed_us),
            _ => {}
        }
        result
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PumpReadAction {
    Deliver,
    Retry,
    Fatal,
}

pub(super) fn classify_pump_read(
    res: &std::result::Result<i32, libublk::UblkError>,
) -> PumpReadAction {
    match res {
        Ok(8) => PumpReadAction::Deliver,
        Ok(r) if *r == -libc::EINTR || *r == -libc::EAGAIN => PumpReadAction::Retry,
        Err(libublk::UblkError::UringIOError(r) | libublk::UblkError::OtherError(r))
            if *r == -libc::EINTR || *r == -libc::EAGAIN =>
        {
            PumpReadAction::Retry
        }
        Err(libublk::UblkError::IOError(e))
            if matches!(e.raw_os_error(), Some(libc::EINTR | libc::EAGAIN)) =>
        {
            PumpReadAction::Retry
        }
        _ => PumpReadAction::Fatal,
    }
}

#[inline]
pub(super) fn apply_pump_read_result(
    res: &std::result::Result<i32, libublk::UblkError>,
    bridge: &QueueBridge,
    router: &ReplyRouter,
) -> bool {
    match classify_pump_read(res) {
        PumpReadAction::Deliver | PumpReadAction::Retry => {
            for reply in bridge.drain() {
                router.deliver(reply);
            }
            true
        }
        PumpReadAction::Fatal => {
            log::warn!("queue pump eventfd read ended: {res:?}");
            for reply in bridge.drain() {
                router.deliver(reply);
            }
            router.fail_parked(-libc::EIO);
            false
        }
    }
}

/// Pump: keep an eventfd read armed on this queue's ring; on completion,
/// route everything the coordinator delivered and re-arm. Retries transient
/// `-EINTR`/`-EAGAIN` completions and fails parked tags with `-EIO` on fatal
/// errors so queue tasks never hang indefinitely.
async fn vd_pump_task(bridge: Arc<QueueBridge>, router: Rc<ReplyRouter>) {
    let mut counter = Box::new(0u64);
    loop {
        let sqe = opcode::Read::new(
            types::Fd(bridge.eventfd_raw()),
            &mut *counter as *mut u64 as *mut u8,
            8,
        )
        .build();
        let res = ublk_submit_sqe_async(sqe, libublk::UblkUringData::Target as u64).await;
        if !apply_pump_read_result(&res, &bridge, &router) {
            return;
        }
    }
}

fn vd_queue_fn(
    qid: u16,
    dev: &UblkDev,
    vdev: usize,
    read_only: bool,
    coord: CoordHandle,
    bridge: Arc<QueueBridge>,
    guest_telemetry: Arc<AtomicIoClassHist>,
) {
    let depth = dev.dev_info.queue_depth as usize;
    let pool_budget = vdev_scratch_budget_bytes(
        effective_ram_bytes(),
        depth,
        dev.dev_info.max_io_buf_bytes as usize,
    );
    let handler = Rc::new(VdQueueHandler {
        vdev,
        read_only,
        coord,
        bridge,
        router: ReplyRouter::new(depth),
        pool: Rc::new(RefCell::new(ScratchPool::with_max_bytes(pool_budget))),
        last_trim: Cell::new(Instant::now()),
        guest_telemetry,
    });
    run_ublk_queue(qid, dev, "vd_io_task", handler);
}

/// Guest tag depth per ublk data vdev queue.
const VDEV_QUEUE_DEPTH: u16 = 64;
/// Per-vdev ublk `io_uring` SQ depth: strictly exceeds `VDEV_QUEUE_DEPTH + 1`
/// (`64` ublk command tags + `1` `vd_pump_task` eventfd read).
const VDEV_RING_SQ_DEPTH: u16 = 128;
/// Per-vdev ublk `io_uring` CQ depth (`2 * SQ`).
const VDEV_RING_CQ_DEPTH: u16 = 256;

const _: () = {
    assert!(VDEV_RING_SQ_DEPTH > VDEV_QUEUE_DEPTH);
    assert!(VDEV_RING_SQ_DEPTH.is_power_of_two());
    assert!(VDEV_RING_CQ_DEPTH >= VDEV_RING_SQ_DEPTH);
    assert!(VDEV_RING_CQ_DEPTH.is_power_of_two());
};

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_vdev_device<F: FnOnce(i32) + Send + 'static>(
    vdev: usize,
    size: u64,
    io_align: u32,
    read_only: bool,
    recover_dev_id: Option<i32>,
    coord: CoordHandle,
    bridge: Arc<QueueBridge>,
    guest_telemetry: Arc<AtomicIoClassHist>,
    on_pre_start: F,
) -> Result<((i32, bool), JoinHandle<()>)> {
    let mode = match recover_dev_id {
        Some(dev_id) => UblkCtrlMode::Recover(dev_id),
        None => UblkCtrlMode::FreshWithUserRecovery,
    };
    let spec = UblkSpawnSpec {
        thread_name: format!("ferraid-vd{vdev}"),
        dev_name: "ferraid",
        queue_depth: VDEV_QUEUE_DEPTH,
        mode,
    };
    spawn_ublk_device_with_teardown(
        spec,
        move || {
            let tgt_init = move |dev: &mut UblkDev| {
                let tgt = &mut dev.tgt;
                tgt.sq_depth = VDEV_RING_SQ_DEPTH;
                tgt.cq_depth = VDEV_RING_CQ_DEPTH;
                tgt.dev_size = size;
                tgt.params = basic_ublk_params_for_io_align(
                    size,
                    dev.dev_info.max_io_buf_bytes,
                    io_align,
                    read_only,
                );
                Ok(())
            };
            Ok(PreparedUblkTarget {
                tgt_init,
                guard: (),
            })
        },
        move |dev_id, user_recovery_unavailable| {
            // Persist this vdev's `dev_id` into `ublk.json` strictly BEFORE
            // `ctrl.run_target(...)` issues `UBLK_U_CMD_START_DEV` and triggers
            // udev (`ferraid internal udev-link`).
            if !user_recovery_unavailable {
                on_pre_start(dev_id);
            }
        },
        move |qid: u16, dev: &UblkDev| {
            vd_queue_fn(
                qid,
                dev,
                vdev,
                read_only,
                coord.clone(),
                bridge.clone(),
                guest_telemetry.clone(),
            );
        },
        move |_ctrl, dev_id, user_recovery_unavailable| {
            log::info!(
                "vdev {} online as ublk device {} (recovered={}, user_recovery_unavailable={})",
                vdev,
                dev_id,
                recover_dev_id.is_some(),
                user_recovery_unavailable
            );
        },
        move |dev_id, err| {
            log::warn!("vdev {vdev} (ublk {dev_id}) async teardown delete failed: {err}");
        },
    )
}
