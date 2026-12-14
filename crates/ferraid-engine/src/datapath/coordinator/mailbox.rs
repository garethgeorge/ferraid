//! The queue↔coordinator transport: [`DoorbellChannel`], its [`EventfdDoorbell`],
//! [`QueueBridge`] completion channels, [`CoordHandle`], cross-thread external
//! wake adapter ([`DoorbellWakeFuture`]), and the storage/mutation message types
//! that travel to `ferraid-coord`.
//!
//! Both directions (ublk queue → coordinator mailbox via [`CoordHandle`], and
//! coordinator → ublk queue completions via [`QueueBridge`]) share the single
//! audited [`DoorbellChannel<T>`] primitive, which pairs a `Mutex<VecDeque<T>>`
//! with an edge-triggered [`EventfdDoorbell`] (`was_empty -> ring()`).
//!
//! Read-only observability (`StatusInfo`, `Events`, `Subscribe`) does NOT travel
//! over this mailbox; those queries are served directly by `ferraid-obs` over
//! [`PeekHandle`].

use std::collections::VecDeque;
use std::future::Future;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::task::{Context as TaskContext, Poll, Wake, Waker};
use std::thread::ThreadId;
use std::time::Duration;

use anyhow::{Context, Result};
use ferraid_core::array::OpKind;
use ferraid_core::blockdev::AlignedBuf;
use ferraid_proto::rpc::{
    ActionPlan, ConfirmFlags, ConflictReason, EventKind, JobAction, PlanAction, RpcErrorCode,
    Severity,
};
use ferraid_proto::status::ArrayStatus;

use super::peek::PeekHandle;
use crate::datapath::io::metered_dev::GuestVdevTelemetry;

/// `Fail`/`Replace`/`Reattach`/`Scrub`/`Rename`/`PreviewPlan`/`Execute` replies
/// cost at most a bounded amount of metadata IO (a mirrored-config commit; for
/// `Replace`/`Reattach` also formatting the spare's intent log and anchor).
const ADMIN_TIMEOUT: Duration = Duration::from_secs(60);
/// `Settle` flushes every member disk and settles all intent logs behind
/// whatever guest IO is still draining.
const SETTLE_TIMEOUT: Duration = Duration::from_secs(300);

/// Wait (bounded) for a coordinator round-trip reply; a timeout or a dead
/// coordinator yields a clear error instead of wedging the caller.
fn recv_reply<T>(
    rx: &mpsc::Receiver<Result<T, String>>,
    timeout: Duration,
    verb: &str,
) -> Result<T> {
    match rx.recv_timeout(timeout) {
        Ok(res) => res.map_err(|e| anyhow::anyhow!(e)),
        Err(mpsc::RecvTimeoutError::Timeout) => Err(anyhow::anyhow!(
            "coordinator did not answer {verb} within {timeout:?}"
        )),
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            Err(anyhow::anyhow!("coordinator gone (no reply to {verb})"))
        }
    }
}

/// A single-count wakeup eventfd, wrapping the only `unsafe` this transport
/// needs: creating the fd and firing it with an 8-byte write.
pub(crate) struct EventfdDoorbell(OwnedFd);

impl EventfdDoorbell {
    pub(crate) fn new() -> Result<Self> {
        // Safety: fresh eventfd, checked before wrapping.
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC) };
        anyhow::ensure!(fd >= 0, "eventfd failed");
        // Safety: we own the fd we just created.
        Ok(Self(unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    /// Fire the doorbell: an 8-byte write that makes the fd readable so a
    /// blocked reader (the coordinator ring, or a queue's own ring) wakes.
    pub(crate) fn ring(&self) {
        let one: u64 = 1;
        loop {
            // Safety: 8-byte write to our own eventfd.
            let rc = unsafe {
                libc::write(
                    self.0.as_raw_fd(),
                    &one as *const u64 as *const libc::c_void,
                    8,
                )
            };
            if rc == 8 {
                return;
            }
            if rc < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            debug_assert_eq!(rc, 8);
            return;
        }
    }

    pub(crate) fn as_raw_fd(&self) -> i32 {
        self.0.as_raw_fd()
    }
}

/// Unified edge-triggered wakeup channel bundling a `Mutex<VecDeque<T>>` with
/// an [`EventfdDoorbell`].
///
/// Only the transition from empty → non-empty rings the eventfd, coalescing
/// bursts of messages into a single kernel wakeup while guaranteeing no lost
/// wakeups when the consumer drains the full batch before re-arming.
pub(crate) struct DoorbellChannel<T> {
    queue: Mutex<VecDeque<T>>,
    doorbell: Arc<EventfdDoorbell>,
}

impl<T> DoorbellChannel<T> {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            queue: Mutex::new(VecDeque::new()),
            doorbell: Arc::new(EventfdDoorbell::new()?),
        })
    }

    /// Enqueue `item`, ringing the eventfd only on the empty → non-empty edge.
    pub(crate) fn push(&self, item: T) {
        let was_empty = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let was_empty = q.is_empty();
            q.push_back(item);
            was_empty
        };
        if was_empty {
            self.doorbell.ring();
        }
    }

    /// Drain all currently queued items in FIFO order.
    pub(crate) fn drain(&self) -> Vec<T> {
        self.queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect()
    }

    /// Raw file descriptor of the underlying wakeup eventfd for io_uring
    /// `opcode::Read` arming.
    pub(crate) fn eventfd_raw(&self) -> i32 {
        self.doorbell.as_raw_fd()
    }

    /// Clone the underlying [`EventfdDoorbell`] handle so offloaded worker
    /// tasks can wake the coordinator's io_uring loop directly on completion.
    pub(crate) fn doorbell(&self) -> Arc<EventfdDoorbell> {
        Arc::clone(&self.doorbell)
    }
}

struct DoorbellWaker {
    inner: Waker,
    doorbell: Arc<EventfdDoorbell>,
    home_thread: ThreadId,
}

impl Wake for DoorbellWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        // Mark the task runnable in `smol::LocalExecutor` BEFORE ringing the
        // eventfd so the coordinator observes the runnable task immediately on
        // wakeup with zero lost wakeups.
        self.inner.wake_by_ref();
        if std::thread::current().id() != self.home_thread {
            self.doorbell.ring();
        }
    }
}

/// Future wrapper that bridges cross-thread completions (`OffloadPool`,
/// `smol::Timer`) into `ferraid-coord`'s `io_uring`-backed event loop by
/// ringing the coordinator's [`EventfdDoorbell`] whenever a worker thread wakes
/// the task.
pub(crate) struct DoorbellWakeFuture<F> {
    fut: F,
    doorbell: Arc<EventfdDoorbell>,
    home_thread: ThreadId,
    cached_waker: Option<(Waker, Waker)>,
}

/// Wrap `fut` so cross-thread wakes ring `doorbell` immediately.
pub(crate) fn wake_doorbell<F: Future>(
    doorbell: Arc<EventfdDoorbell>,
    fut: F,
) -> DoorbellWakeFuture<F> {
    DoorbellWakeFuture {
        fut,
        doorbell,
        home_thread: std::thread::current().id(),
        cached_waker: None,
    }
}

impl<F: Future> Future for DoorbellWakeFuture<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
        // Safety: structural pinning — `fut` is never moved out of `self`; all
        // other fields (`doorbell`, `home_thread`, `cached_waker`) are `Unpin`.
        let this = unsafe { self.get_unchecked_mut() };
        let needs_new = this
            .cached_waker
            .as_ref()
            .is_none_or(|(orig, _)| !orig.will_wake(cx.waker()));
        if needs_new {
            let orig = cx.waker().clone();
            let wrapped = Waker::from(Arc::new(DoorbellWaker {
                inner: orig.clone(),
                doorbell: Arc::clone(&this.doorbell),
                home_thread: this.home_thread,
            }));
            this.cached_waker = Some((orig, wrapped));
        }
        let wrapped = &this.cached_waker.as_ref().expect("just populated").1;
        let mut sub_cx = TaskContext::from_waker(wrapped);
        // Safety: `this.fut` remains pinned in place for the lifetime of `self`.
        let fut = unsafe { Pin::new_unchecked(&mut this.fut) };
        fut.poll(&mut sub_cx)
    }
}

pub enum VdevOp {
    /// Guest read carrying a caller-pooled staging buffer filled directly by
    /// the coordinator and returned in [`IoReply::data`] on both success and
    /// error for zero-alloc recycling.
    Read {
        off: u64,
        buf: AlignedBuf,
    },
    /// Guest write carrying a caller-pooled staging buffer returned in
    /// [`IoReply::data`] for immediate recycling.
    Write {
        off: u64,
        data: AlignedBuf,
    },
    Flush,
}

pub struct IoReply {
    pub tag: u16,
    /// ublk result convention: bytes transferred, or negative errno.
    pub result: i32,
    /// Returned caller-owned staging buffer for reads (filled on success; still
    /// returned on error so the queue recycles it) and writes.
    pub data: Option<AlignedBuf>,
}

/// Coordinator→queue completion channel built on [`DoorbellChannel`]. Owned
/// jointly (`Arc`) so replies arriving after a queue thread exits still have a
/// live eventfd to hit.
pub struct QueueBridge {
    channel: DoorbellChannel<IoReply>,
}

impl QueueBridge {
    pub fn new() -> Result<Arc<Self>> {
        Ok(Arc::new(Self {
            channel: DoorbellChannel::new()?,
        }))
    }

    pub fn eventfd_raw(&self) -> i32 {
        self.channel.eventfd_raw()
    }

    pub fn drain(&self) -> Vec<IoReply> {
        self.channel.drain()
    }

    pub(crate) fn complete(&self, reply: IoReply) {
        self.channel.push(reply);
    }
}

/// Metadata + lock-free guest latency handle for one attached ublk data vdev,
/// registered with the coordinator once vdevs come online.
#[derive(Debug, Clone)]
pub struct AttachedVdevBinding {
    pub name: String,
    pub dev_id: i32,
    pub bdev_path: String,
    pub symlink_path: Option<String>,
    pub size_bytes: u64,
    pub guest_telemetry: Arc<GuestVdevTelemetry>,
}

/// Structured coordinator error carrying an [`RpcErrorCode`] or
/// [`ConflictReason`] for clean wire mapping.
#[derive(Debug, Clone)]
pub enum CoordRpcError {
    Conflict(ConflictReason),
    Error { code: RpcErrorCode, message: String },
}

impl CoordRpcError {
    pub fn err(code: RpcErrorCode, message: impl Into<String>) -> Self {
        Self::Error {
            code,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for CoordRpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Conflict(c) => write!(f, "conflict: {c:?}"),
            Self::Error { message, .. } => f.write_str(message),
        }
    }
}

impl std::error::Error for CoordRpcError {}

/// Successful result of `CoordMsg::Execute`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecuteOutcome {
    Ok,
    Accepted { job: Option<OpKind> },
}

/// Storage, liveness, and mutation messages accepted by `ferraid-coord`.
///
/// Read-only observability (`StatusInfo`, `Events`, `Subscribe`) lives in
/// `ferraid-obs` and never enters this mailbox.
pub enum CoordMsg {
    /// Guest data path: one forwarded ublk op against data vdev `vdev`.
    Io {
        vdev: usize,
        tag: u16,
        op: VdevOp,
        reply: Arc<QueueBridge>,
    },
    /// Lightweight inline liveness probe for systemd watchdog verification.
    Heartbeat { done: mpsc::Sender<()> },
    /// Durably quiesce the array to a clean point (`core.settle()`).
    Settle {
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Publish attached ublk vdevs + guest latency handles into coordinator
    /// state (also records `user_recovery_unavailable` and `WorkerRecovered`).
    SetVdevs {
        vdevs: Vec<AttachedVdevBinding>,
        user_recovery_unavailable: bool,
        reattached_count: usize,
    },
    /// Administratively fail a member disk.
    Fail {
        disk: String,
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Replace a failed member disk and start checkpointed background rebuild.
    Replace {
        disk: String,
        path: PathBuf,
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Rebuild a failed member onto its own recorded device.
    Reattach {
        disk: String,
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Start a background scrub (`verify_only = false`) or read-only parity
    /// verification (`verify_only = true`).
    Scrub {
        verify_only: bool,
        done: mpsc::Sender<Result<OpKind, CoordRpcError>>,
    },
    /// Cooperatively pause, resume, or cancel a running background job.
    JobControl {
        op: OpKind,
        action: JobAction,
        done: mpsc::Sender<Result<(), CoordRpcError>>,
    },
    /// Online member rename (`ConfigMirror` commit + optional symlink update).
    DiskRename {
        disk: String,
        new_name: String,
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Stateless preview (`ActionPlan`) for an online mutation.
    PreviewPlan {
        action: PlanAction,
        done: mpsc::Sender<Result<ActionPlan, CoordRpcError>>,
    },
    /// Compare-and-swap execution for an online mutation.
    Execute {
        action: PlanAction,
        expected_fingerprint: String,
        expected_seqno: u64,
        confirm: ConfirmFlags,
        done: mpsc::Sender<Result<ExecuteOutcome, CoordRpcError>>,
    },
    /// Storage-only 1 s housekeeping tick (runtime failure reconciliation,
    /// dwell-based idle intent clearing, and `CoreStateSnapshot` publication).
    HousekeepingTick { now_ms: u64 },
    /// Request a graceful shutdown (wakes any paused background jobs and drains
    /// pending secondary config mirrors).
    Shutdown,
}

#[derive(Clone)]
pub struct CoordHandle {
    channel: Arc<DoorbellChannel<CoordMsg>>,
    peek: PeekHandle,
}

impl CoordHandle {
    pub(crate) fn from_parts(channel: Arc<DoorbellChannel<CoordMsg>>, peek: PeekHandle) -> Self {
        Self { channel, peek }
    }

    /// Lock-free storage inspection handle shared with `ferraid-obs`.
    pub fn peek(&self) -> &PeekHandle {
        &self.peek
    }

    pub fn send(&self, msg: CoordMsg) {
        self.channel.push(msg);
    }

    /// Lightweight mailbox liveness probe for systemd `WatchdogSec` petting.
    pub fn heartbeat(&self, timeout: Duration) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Heartbeat { done: tx });
        rx.recv_timeout(timeout)
            .context("coordinator heartbeat timed out")
    }

    pub fn settle(&self) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Settle { done: tx });
        recv_reply(&rx, SETTLE_TIMEOUT, "settle")
    }

    /// Read the latest [`ArrayStatus`] directly from the published
    /// [`CoreStateSnapshot`] without sending a message to `ferraid-coord`.
    pub fn status(&self) -> Result<ArrayStatus> {
        anyhow::ensure!(self.peek.is_alive(), "coordinator not responding (stopped)");
        Ok(self.peek.array_status())
    }

    /// Publish attached ublk vdevs and guest telemetry handles into the
    /// coordinator (called after `attach_or_recover_vdevs`).
    pub fn set_vdevs(
        &self,
        vdevs: Vec<AttachedVdevBinding>,
        user_recovery_unavailable: bool,
        reattached_count: usize,
    ) {
        self.send(CoordMsg::SetVdevs {
            vdevs,
            user_recovery_unavailable,
            reattached_count,
        });
    }

    /// Record an operational event directly into the bounded transition ring
    /// consumed by `ferraid-obs` (zero coordinator mailbox traffic).
    pub fn emit_event(&self, severity: Severity, kind: EventKind) {
        self.peek.record_transition(severity, kind, false);
    }

    /// Administratively fail the member named `disk`.
    pub fn fail(&self, disk: String) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Fail { disk, done: tx });
        recv_reply(&rx, ADMIN_TIMEOUT, "fail")
    }

    /// Replace the failed member named `disk` with a fresh backing device at
    /// `path` and start a background rebuild.
    pub fn replace(&self, disk: String, path: PathBuf) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Replace {
            disk,
            path,
            done: tx,
        });
        recv_reply(&rx, ADMIN_TIMEOUT, "replace")
    }

    /// Rebuild the failed member named `disk` onto its own recorded device.
    pub fn reattach(&self, disk: String) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Reattach { disk, done: tx });
        recv_reply(&rx, ADMIN_TIMEOUT, "reattach")
    }

    /// Start a background scrub (`verify_only = false`).
    pub fn scrub(&self) -> Result<()> {
        self.scrub_or_verify(false).map(|_| ())
    }

    /// Start a background scrub (`verify_only = false`) or read-only parity
    /// verification (`verify_only = true`), returning the structured
    /// coordinator RPC result.
    pub fn scrub_or_verify_rpc(&self, verify_only: bool) -> Result<Result<OpKind, CoordRpcError>> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Scrub {
            verify_only,
            done: tx,
        });
        rx.recv_timeout(ADMIN_TIMEOUT)
            .context("coordinator did not answer scrub/verify")
    }

    /// Start a background scrub or verify sweep, collapsing errors into `anyhow`.
    pub fn scrub_or_verify(&self, verify_only: bool) -> Result<OpKind> {
        self.scrub_or_verify_rpc(verify_only)?
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Cooperatively pause, resume, or cancel a running background job.
    pub fn job_control_rpc(
        &self,
        op: OpKind,
        action: JobAction,
    ) -> Result<Result<(), CoordRpcError>> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::JobControl {
            op,
            action,
            done: tx,
        });
        rx.recv_timeout(ADMIN_TIMEOUT)
            .context("coordinator did not answer job_control")
    }

    /// Cooperatively pause, resume, or cancel a running background job.
    pub fn job_control(&self, op: OpKind, action: JobAction) -> Result<()> {
        self.job_control_rpc(op, action)?
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    /// Rename a member disk online.
    pub fn disk_rename(&self, disk: String, new_name: String) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::DiskRename {
            disk,
            new_name,
            done: tx,
        });
        recv_reply(&rx, ADMIN_TIMEOUT, "disk_rename")
    }

    /// Stateless preview (`PreviewPlan`) for an online action.
    pub fn preview_plan_rpc(
        &self,
        action: PlanAction,
    ) -> Result<Result<ActionPlan, CoordRpcError>> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::PreviewPlan { action, done: tx });
        rx.recv_timeout(ADMIN_TIMEOUT)
            .context("coordinator did not answer preview_plan")
    }

    /// Compare-and-swap execution (`Execute`) for an online action.
    pub fn execute_rpc(
        &self,
        action: PlanAction,
        expected_fingerprint: String,
        expected_seqno: u64,
        confirm: ConfirmFlags,
    ) -> Result<Result<ExecuteOutcome, CoordRpcError>> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Execute {
            action,
            expected_fingerprint,
            expected_seqno,
            confirm,
            done: tx,
        });
        rx.recv_timeout(ADMIN_TIMEOUT)
            .context("coordinator did not answer execute")
    }

    pub fn shutdown(&self) {
        self.send(CoordMsg::Shutdown);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_eventfd_counter(fd: i32) -> u64 {
        let mut counter = 0u64;
        let rc = unsafe { libc::read(fd, &mut counter as *mut u64 as *mut libc::c_void, 8) };
        assert_eq!(rc, 8, "eventfd read failed");
        counter
    }

    #[test]
    fn doorbell_channel_edge_triggers_and_batches_fifo() {
        let ch = DoorbellChannel::<u32>::new().unwrap();
        ch.push(10);
        ch.push(20);
        ch.push(30);

        // Only the empty -> non-empty edge rang the eventfd (counter == 1).
        assert_eq!(read_eventfd_counter(ch.eventfd_raw()), 1);
        assert_eq!(ch.drain(), vec![10, 20, 30]);
        assert!(ch.drain().is_empty());

        // Subsequent push after empty triggers a fresh wakeup edge.
        ch.push(40);
        assert_eq!(read_eventfd_counter(ch.eventfd_raw()), 1);
        assert_eq!(ch.drain(), vec![40]);
    }

    #[test]
    fn queue_bridge_delegates_to_doorbell_channel() {
        let bridge = QueueBridge::new().unwrap();
        bridge.complete(IoReply {
            tag: 3,
            result: 4096,
            data: None,
        });
        bridge.complete(IoReply {
            tag: 7,
            result: 0,
            data: None,
        });
        assert_eq!(read_eventfd_counter(bridge.eventfd_raw()), 1);
        let drained = bridge.drain();
        assert_eq!(drained.len(), 2);
        assert_eq!(drained[0].tag, 3);
        assert_eq!(drained[1].tag, 7);
    }

    #[test]
    fn doorbell_wake_future_rings_eventfd_on_cross_thread_completion() {
        let ch = DoorbellChannel::<()>::new().unwrap();
        let doorbell = ch.doorbell();
        let (tx, rx) = smol::channel::bounded::<u64>(1);
        let exe = smol::LocalExecutor::new();

        let task = exe.spawn(wake_doorbell(
            doorbell,
            async move { rx.recv().await.unwrap() },
        ));
        assert!(exe.try_tick(), "initial poll registers waker on channel");
        assert!(
            !exe.try_tick(),
            "task should now be parked waiting on channel"
        );

        let sender = std::thread::spawn(move || {
            tx.send_blocking(99).unwrap();
        });
        assert_eq!(read_eventfd_counter(ch.eventfd_raw()), 1);
        sender.join().unwrap();

        let out = smol::block_on(exe.run(task));
        assert_eq!(out, 99);
    }
}
