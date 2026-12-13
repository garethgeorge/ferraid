//! The ublk array shell: one pass-through-style ublk device per data disk,
//! all IO forwarded to the coordinator.
//!
//! Each vdev's queue thread runs the proven libublk pattern (per-tag smol
//! tasks + `wait_and_handle_io_events`). Instead of touching disks, a tag
//! task packages its op as a [`CoordMsg::Io`] (copying write payloads into
//! an `AlignedBuf`), rings the coordinator's doorbell, and parks on a
//! per-tag future. A per-queue **pump task** keeps an eventfd read armed on
//! the queue's own ring; when the coordinator completes ops into the
//! queue's [`QueueBridge`], the eventfd CQE wakes the pump, which routes
//! results to tags and wakes them.

use std::cell::RefCell;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::mpsc;
use std::task::{Context as TaskContext, Poll, Waker};
use std::thread::JoinHandle;

use anyhow::{Context, Result};
use ferraid_common::blockdev::ScratchPool;
use ferraid_common::meta::ArrayMeta;
use io_uring::{opcode, types};
use libublk::ctrl::UblkCtrl;
use libublk::helpers::IoBuf;
use libublk::io::{UblkDev, UblkQueue};
use libublk::uring_async::ublk_submit_sqe_async;
use libublk::{BufDesc, UblkError, UblkFlags};

use crate::coordinator::{self, CoordHandle, CoordMsg, IoReply, QueueBridge, VdevOp};

/// Queue-thread-local completion router: per-tag parked wakers + results.
struct ReplyRouter {
    results: RefCell<Vec<Option<IoReply>>>,
    wakers: RefCell<Vec<Option<Waker>>>,
}

impl ReplyRouter {
    fn new(depth: usize) -> Rc<Self> {
        Rc::new(Self {
            results: RefCell::new((0..depth).map(|_| None).collect()),
            wakers: RefCell::new((0..depth).map(|_| None).collect()),
        })
    }

    fn deliver(&self, reply: IoReply) {
        let tag = reply.tag as usize;
        self.results.borrow_mut()[tag] = Some(reply);
        if let Some(w) = self.wakers.borrow_mut()[tag].take() {
            w.wake();
        }
    }
}

struct TagReply<'a> {
    router: &'a ReplyRouter,
    tag: u16,
}

impl Future for TagReply<'_> {
    type Output = IoReply;

    fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<IoReply> {
        if let Some(r) = self.router.results.borrow_mut()[self.tag as usize].take() {
            return Poll::Ready(r);
        }
        self.router.wakers.borrow_mut()[self.tag as usize] = Some(cx.waker().clone());
        Poll::Pending
    }
}

#[allow(clippy::too_many_arguments)]
async fn vd_io_task(
    q: &UblkQueue<'_>,
    tag: u16,
    vdev: usize,
    read_only: bool,
    coord: &CoordHandle,
    bridge: &Arc<QueueBridge>,
    router: &ReplyRouter,
    pool: &RefCell<ScratchPool>,
) -> Result<(), UblkError> {
    let mut buf = IoBuf::<u8>::new(q.dev.dev_info.max_io_buf_bytes as usize);

    q.submit_io_prep_cmd(tag, BufDesc::Slice(buf.as_slice()), 0, Some(&buf))
        .await?;

    loop {
        let iod = q.get_iod(tag);
        let op = iod.op_flags & 0xff;
        let off = iod.start_sector << 9;
        let bytes = iod.nr_sectors << 9;

        if read_only
            && matches!(
                op,
                libublk::sys::UBLK_IO_OP_WRITE
                    | libublk::sys::UBLK_IO_OP_DISCARD
                    | libublk::sys::UBLK_IO_OP_WRITE_ZEROES
            )
        {
            q.submit_io_commit_cmd(tag, BufDesc::Slice(buf.as_slice()), -libc::EROFS)
                .await?;
            continue;
        }

        let vop = if bytes as usize > buf.len() {
            log::warn!(
                "ublk op {op} len {} exceeds max_io_buf_bytes {}",
                bytes,
                buf.len()
            );
            None
        } else {
            match op {
                libublk::sys::UBLK_IO_OP_READ => Some(VdevOp::Read { off, len: bytes }),
                libublk::sys::UBLK_IO_OP_WRITE => {
                    // Draw the data-in copy from this queue thread's pool (contents
                    // undefined; the copy below fully overwrites it) — write replies
                    // return the buffer here for reuse (see below).
                    let mut data = pool.borrow_mut().get(bytes as usize);
                    data.as_mut_slice()
                        .copy_from_slice(&buf.as_slice()[..bytes as usize]);
                    Some(VdevOp::Write { off, data })
                }
                libublk::sys::UBLK_IO_OP_FLUSH => Some(VdevOp::Flush),
                _ => None,
            }
        };

        let res = match vop {
            None => {
                log::warn!("unsupported ublk op: {op}");
                -libc::EINVAL
            }
            Some(vop) => {
                let is_write = matches!(vop, VdevOp::Write { .. });
                coord.send(CoordMsg::Io {
                    vdev,
                    tag,
                    op: vop,
                    reply: bridge.clone(),
                });
                let reply = TagReply { router, tag }.await;
                match reply.data {
                    // A write's reply carries its data-in copy back: reclaim it
                    // into this thread's pool for the next write, rather than
                    // dropping it (the buffer was allocated on THIS thread and
                    // dies here, so the round-trip is a true return channel).
                    Some(data) if is_write => pool.borrow_mut().put(data),
                    // A read's reply carries the fetched data: copy it into the
                    // ublk buffer for commit.
                    Some(data) => {
                        buf.as_mut_slice()[..data.len()].copy_from_slice(data.as_slice());
                    }
                    None => {}
                }
                reply.result
            }
        };

        q.submit_io_commit_cmd(tag, BufDesc::Slice(buf.as_slice()), res)
            .await?;
    }
}

/// Pump: keep an eventfd read armed on this queue's ring; on completion,
/// route everything the coordinator delivered and re-arm.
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
        match res {
            Ok(8) => {
                for reply in bridge.drain() {
                    router.deliver(reply);
                }
            }
            other => {
                log::warn!("queue pump eventfd read ended: {other:?}");
                return;
            }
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
) {
    let depth = dev.dev_info.queue_depth;
    let q_rc = Rc::new(UblkQueue::new(qid, dev).unwrap());
    let exe_rc = Rc::new(smol::LocalExecutor::new());
    let exe = exe_rc.clone();
    let router = ReplyRouter::new(depth as usize);
    // Per-queue-thread free-list for the write data-in copies. Single-threaded
    // executor, so a shared `Rc<RefCell<..>>` is safe; write replies return
    // their buffer here (capacity ~queue depth bounds held memory).
    let pool = Rc::new(RefCell::new(ScratchPool::new(depth as usize)));
    let mut f_vec = Vec::new();

    for tag in 0..depth {
        let q = q_rc.clone();
        let coord = coord.clone();
        let bridge = bridge.clone();
        let router = router.clone();
        let pool = pool.clone();
        f_vec.push(exe.spawn(async move {
            match vd_io_task(&q, tag, vdev, read_only, &coord, &bridge, &router, &pool).await {
                Err(UblkError::QueueIsDown) | Ok(_) => {}
                Err(e) => log::error!("vd_io_task failed for tag {}: {}", tag, e),
            }
        }));
    }
    // The pump never finishes on its own; it is dropped with the executor.
    exe.spawn(vd_pump_task(bridge, router)).detach();

    smol::block_on(exe_rc.run(async move {
        let run_ops = || while exe.try_tick() {};
        let done = || f_vec.iter().all(|task| task.is_finished());

        if let Err(e) = libublk::wait_and_handle_io_events(&q_rc, Some(20), run_ops, done).await {
            log::error!("wait_and_handle_io_events failed: {}", e);
        }
    }));
}

pub struct VdevInfo {
    pub name: String,
    pub dev_id: i32,
    pub bdev_path: std::path::PathBuf,
    pub size_bytes: u64,
}

/// A running array: the coordinator plus one ublk device per data disk.
pub struct ArrayHandle {
    coord: CoordHandle,
    coord_join: Option<JoinHandle<Result<()>>>,
    vdevs: Vec<VdevInfo>,
    dev_threads: Vec<JoinHandle<()>>,
    pub recovered_regions: u64,
    pub was_clean: bool,
    /// The adopted config document at boot.
    pub meta: ArrayMeta,
    /// Its committed seqno at boot.
    pub seqno: u64,
    /// True when the array is served strictly read-only.
    pub read_only: bool,
}

/// Poll a scrub to completion, owning the invariant both the in-process
/// [`ArrayHandle::scrub`] wrapper and the CLI's socket poller share: the
/// daemon records the outcome (`last_scrub`) BEFORE clearing the in-progress
/// `scrub`, so once `scrub` samples `None` a present `last_scrub` is THIS
/// scrub's summary and an absent one means the scrub failed.
///
/// `fetch` samples the current `(in-progress scrub, last recorded summary)`
/// pair (generic over the progress type, which differs between the wire
/// `ScrubInfo` and the internal snapshot tuple); `on_progress` observes each
/// in-progress sample; `interval` is the gap between samples.
pub(crate) fn poll_scrub_to_completion<P>(
    interval: std::time::Duration,
    mut fetch: impl FnMut() -> Result<(Option<P>, Option<ferraid_common::status::ScrubSummary>)>,
    mut on_progress: impl FnMut(P),
) -> Result<ferraid_common::status::ScrubSummary> {
    loop {
        std::thread::sleep(interval);
        let (scrub, last) = fetch()?;
        match scrub {
            Some(p) => on_progress(p),
            None => {
                let last = last.ok_or_else(|| {
                    anyhow::anyhow!("scrub ended without a summary (see the daemon log)")
                })?;
                if let Some(e) = &last.error {
                    anyhow::bail!(
                        "scrub failed after {} of {} granules: {e}",
                        last.report.progress.cursor,
                        last.report.progress.total
                    );
                }
                return Ok(last);
            }
        }
    }
}

/// Poll a rebuild to completion, on the same terminal invariant as
/// [`poll_scrub_to_completion`]: the daemon records the outcome
/// (`last_rebuild`) BEFORE clearing the in-flight `rebuild` progress, so
/// once `rebuild` samples `None` a present `last_rebuild` is THIS rebuild's
/// outcome. Returns `Err` when the rebuild failed (the outcome carries the
/// error) or ended without recording an outcome at all.
pub(crate) fn poll_rebuild_to_completion<P>(
    interval: std::time::Duration,
    mut fetch: impl FnMut() -> Result<(Option<P>, Option<ferraid_common::status::RebuildSummary>)>,
    mut on_progress: impl FnMut(P),
) -> Result<ferraid_common::status::RebuildSummary> {
    loop {
        std::thread::sleep(interval);
        let (rebuild, last) = fetch()?;
        match rebuild {
            Some(p) => on_progress(p),
            None => {
                let last = last.ok_or_else(|| {
                    anyhow::anyhow!("rebuild ended without an outcome (see the daemon log)")
                })?;
                if let Some(e) = &last.error {
                    anyhow::bail!("rebuild of {} failed: {e}", last.disk);
                }
                return Ok(last);
            }
        }
    }
}

impl ArrayHandle {
    pub fn vdevs(&self) -> &[VdevInfo] {
        &self.vdevs
    }

    pub fn coord(&self) -> &CoordHandle {
        &self.coord
    }

    /// Current array status document.
    pub fn status(&self) -> Result<ferraid_common::status::ArrayStatus> {
        self.coord.status()
    }

    /// Administratively fail the member named `disk`.
    pub fn fail(&self, disk: &str) -> Result<()> {
        self.coord.fail(disk.to_string())
    }

    /// Replace the failed member named `disk` with a fresh backing device at
    /// `path`; the rebuild runs in the background (poll
    /// [`status`](Self::status)).
    pub fn replace(&self, disk: &str, path: &std::path::Path) -> Result<()> {
        self.coord.replace(disk.to_string(), path.to_path_buf())
    }

    /// Rebuild the failed member named `disk` onto its OWN recorded device
    /// (a self-replace for a disk that dropped and came back at the same
    /// path); the full rebuild runs in the background (poll
    /// [`status`](Self::status)).
    pub fn reattach(&self, disk: &str) -> Result<()> {
        self.coord.reattach(disk.to_string())
    }

    /// Wait for the in-flight rebuild (from [`replace`](Self::replace) or
    /// [`reattach`](Self::reattach)) to complete; returns its summary, or
    /// `Err` if the rebuild failed.
    pub fn wait_rebuild(&self) -> Result<ferraid_common::status::RebuildSummary> {
        poll_rebuild_to_completion(
            std::time::Duration::from_millis(50),
            || {
                let snap = self.coord.status()?;
                Ok((
                    snap.op(ferraid_common::array::OpKind::Rebuild).copied(),
                    snap.last_rebuild,
                ))
            },
            |_progress| {},
        )
    }

    /// Start a background scrub; returns once it is accepted. Poll
    /// [`status`](Self::status) for progress (`scrub`) and the outcome
    /// (`last_scrub`).
    pub fn scrub_start(&self) -> Result<()> {
        self.coord.scrub()
    }

    /// Convenience: run a scrub to completion (kick off + poll status);
    /// returns its summary. Errors if the kick-off is rejected or the scrub
    /// dies mid-flight.
    pub fn scrub(&self) -> Result<ferraid_common::status::ScrubSummary> {
        self.scrub_start()?;
        poll_scrub_to_completion(
            std::time::Duration::from_millis(50),
            || {
                let snap = self.coord.status()?;
                Ok((
                    snap.op(ferraid_common::array::OpKind::Scrub).copied(),
                    snap.last_scrub,
                ))
            },
            |_progress| {},
        )
    }

    /// Clean stop: tear down the ublk devices (guest IO drains), settle the
    /// array (flush + clear intent + clean-shutdown flag), stop the
    /// coordinator.
    pub fn stop(mut self) -> Result<()> {
        self.do_stop()
    }

    // The two thread joins below are unbounded: they wait for in-flight IO to
    // drain, which a dead/failed member can make slow. Each phase logs at info
    // so `RUST_LOG=info` pinpoints where a lingering stop is sitting (the CLI
    // also warns and stays force-quittable — see `cli_daemon`).
    fn do_stop(&mut self) -> Result<()> {
        for v in &self.vdevs {
            if let Ok(ctrl) = UblkCtrl::new_simple(v.dev_id) {
                let _ = ctrl.kill_dev();
            }
        }
        log::info!("stop: draining ublk queue threads");
        for t in self.dev_threads.drain(..) {
            let _ = t.join();
        }
        if let Some(join) = self.coord_join.take() {
            // Settle (bounded — see the mailbox timeouts), then ALWAYS
            // request shutdown and join so a failed/timed-out settle never
            // leaks the coordinator thread: the regions it could not settle
            // stay dirty and the next start's recovery covers them.
            log::info!("stop: settling members");
            let settled = self.coord.settle().context("settle on stop");
            log::info!("stop: draining the coordinator");
            self.coord.shutdown();
            join.join()
                .map_err(|_| anyhow::anyhow!("coordinator panicked"))?
                .context("coordinator error")?;
            settled?;
        }
        Ok(())
    }
}

impl Drop for ArrayHandle {
    fn drop(&mut self) {
        if let Err(e) = self.do_stop() {
            log::error!("error stopping array: {e:#}");
        }
    }
}

/// Assemble and start the array from the given member device paths (the
/// disks carry the array's identity): coordinator (discovery), crash
/// recovery to completion, then one ublk device per data member. Callers
/// that want to serve status DURING recovery use [`coordinator::spawn`] +
/// [`attach_vdevs`] directly (as `cmd_start` does).
pub fn start_array(devices: &[PathBuf]) -> Result<ArrayHandle> {
    start_array_with_options(devices, coordinator::StartOptions::default())
}

/// Assemble and start the array with full [`coordinator::StartOptions`]
/// (`allow_degraded`, `read_only`, `allow_foreign`, `OffArray` options, etc.).
pub fn start_array_with_options(
    devices: &[PathBuf],
    opts: coordinator::StartOptions,
) -> Result<ArrayHandle> {
    let boot = coordinator::spawn_with_options(devices.to_vec(), opts)?;
    let outcome = match boot.waiter.wait() {
        Ok(o) => o,
        Err(e) => {
            // Recovery failed (or was shut down); stop the coordinator
            // thread before surfacing the error.
            boot.handle.shutdown();
            let _ = boot.join.join();
            return Err(e);
        }
    };
    attach_vdevs(boot, outcome)
}

/// Create the ublk vdevs for an already-booted coordinator whose recovery
/// has completed (`boot.waiter` yielded `outcome`).
pub fn attach_vdevs(
    boot: coordinator::CoordinatorBoot,
    outcome: coordinator::RecoveryOutcome,
) -> Result<ArrayHandle> {
    let mut vdevs = Vec::new();
    let mut dev_threads = Vec::new();
    let read_only = boot.read_only;

    for (i, name) in boot.vdev_names.iter().enumerate() {
        let size = boot.vdev_sizes[i];
        let io_align = boot.vdev_io_aligns.get(i).copied().unwrap_or(512);
        let bridge = match QueueBridge::new() {
            Ok(b) => b,
            Err(e) => {
                cleanup_partial_attach(&vdevs, &mut dev_threads, &boot.handle, boot.join);
                return Err(e);
            }
        };
        let coord = boot.handle.clone();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<i32, String>>();

        let thread = match std::thread::Builder::new()
            .name(format!("ferraid-vd{i}"))
            .spawn(move || {
                if let Err(e) =
                    run_vdev_device(i, size, io_align, read_only, coord, bridge, &ready_tx)
                {
                    log::error!("vdev {i} failed: {e:#}");
                    let _ = ready_tx.send(Err(format!("{e:#}")));
                }
            })
            .context("spawn vdev thread")
        {
            Ok(t) => t,
            Err(e) => {
                cleanup_partial_attach(&vdevs, &mut dev_threads, &boot.handle, boot.join);
                return Err(e);
            }
        };

        let dev_id = match ready_rx
            .recv()
            .context("vdev thread died before ready")
            .and_then(|r| r.map_err(|e| anyhow::anyhow!(e)))
        {
            Ok(id) => id,
            Err(e) => {
                let _ = thread.join();
                cleanup_partial_attach(&vdevs, &mut dev_threads, &boot.handle, boot.join);
                return Err(e);
            }
        };

        vdevs.push(VdevInfo {
            name: name.clone(),
            dev_id,
            bdev_path: std::path::PathBuf::from(format!("/dev/ublkb{dev_id}")),
            size_bytes: size,
        });
        dev_threads.push(thread);
    }

    log::info!(
        "array online: {} vdevs, read_only={}, recovery clean={} regions={}",
        vdevs.len(),
        read_only,
        outcome.was_clean,
        outcome.recovered_regions
    );

    Ok(ArrayHandle {
        coord: boot.handle,
        coord_join: Some(boot.join),
        vdevs,
        dev_threads,
        recovered_regions: outcome.recovered_regions,
        was_clean: outcome.was_clean,
        meta: boot.meta,
        seqno: boot.seqno,
        read_only,
    })
}

fn cleanup_partial_attach(
    vdevs: &[VdevInfo],
    dev_threads: &mut Vec<JoinHandle<()>>,
    coord: &CoordHandle,
    coord_join: JoinHandle<Result<()>>,
) {
    for v in vdevs {
        if let Ok(ctrl) = UblkCtrl::new_simple(v.dev_id) {
            let _ = ctrl.kill_dev();
        }
    }
    for t in dev_threads.drain(..) {
        let _ = t.join();
    }
    coord.shutdown();
    let _ = coord_join.join();
}

fn run_vdev_device(
    vdev: usize,
    size: u64,
    io_align: u32,
    read_only: bool,
    coord: CoordHandle,
    bridge: Arc<QueueBridge>,
    ready_tx: &mpsc::Sender<Result<i32, String>>,
) -> Result<()> {
    let lbs_shift = io_align.max(512).trailing_zeros() as u8;
    let pbs_shift = lbs_shift.max(12);
    let attrs = if read_only {
        libublk::sys::UBLK_ATTR_VOLATILE_CACHE | libublk::sys::UBLK_ATTR_READ_ONLY
    } else {
        libublk::sys::UBLK_ATTR_VOLATILE_CACHE
    };
    let ctrl = libublk::ctrl::UblkCtrlBuilder::default()
        .name("ferraid")
        .id(-1)
        .nr_queues(1u16)
        .depth(64u16)
        .dev_flags(UblkFlags::UBLK_DEV_F_ADD_DEV)
        .build()
        .context("build ublk control device")?;

    let tgt_init = move |dev: &mut UblkDev| {
        let tgt = &mut dev.tgt;
        tgt.dev_size = size;
        tgt.params = libublk::sys::ublk_params {
            types: libublk::sys::UBLK_PARAM_TYPE_BASIC,
            basic: libublk::sys::ublk_param_basic {
                // Advertise a volatile write cache (libublk's
                // `set_default_params` sets this too; this custom params
                // block previously dropped it). Without it the kernel marks
                // the queue write-through and SILENTLY DISCARDS every guest
                // flush at the block layer: `UBLK_IO_OP_FLUSH` never reaches
                // the daemon, so the docs/01 §4 durability contract (guest
                // FLUSH -> fdatasync of data + parity) was unreachable from
                // a real guest even though the whole flush path below
                // implements it. Found by the dm_soak conformance fuzzer:
                // a parity member on an all-error dm table stayed "healthy"
                // through 20k+ guest fsyncs because none of them ever
                // arrived.
                attrs,
                logical_bs_shift: lbs_shift,
                physical_bs_shift: pbs_shift,
                io_opt_shift: pbs_shift,
                io_min_shift: lbs_shift,
                max_sectors: dev.dev_info.max_io_buf_bytes >> 9,
                dev_sectors: size >> 9,
                ..Default::default()
            },
            ..Default::default()
        };
        Ok(())
    };

    let ready = ready_tx.clone();
    let device_fn = move |ctrl: &UblkCtrl| {
        let dev_id = ctrl.dev_info().dev_id as i32;
        log::info!("vdev {} online as ublk device {}", vdev, dev_id);
        let _ = ready.send(Ok(dev_id));
    };

    let q_handler = move |qid: u16, dev: &UblkDev| {
        vd_queue_fn(qid, dev, vdev, read_only, coord.clone(), bridge.clone());
    };

    ctrl.run_target(tgt_init, q_handler, device_fn)
        .context("run_target")?;
    Ok(())
}
