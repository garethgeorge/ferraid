//! The queue↔coordinator transport: the mailbox, its doorbell eventfd, the
//! per-queue completion bridges, bounded per-subscriber streaming queues, and
//! the message/wire types that travel over them.
//!
//! ublk queue threads forward every guest op to the coordinator through the
//! mailbox ([`CoordHandle`]) + eventfd doorbell; completions travel back
//! through per-queue [`QueueBridge`]s that wake the queue's own ring. Both
//! directions ring an [`EventfdDoorbell`] — a fresh eventfd whose only two
//! `unsafe` uses (create it, fire it) live in that one wrapper.
//!
//! No array logic lives here: this module is purely the wire.

use std::collections::VecDeque;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use ferraid_core::array::OpKind;
use ferraid_core::blockdev::AlignedBuf;
use ferraid_proto::rpc::{
    ActionPlan, ArrayEvent, ConfirmFlags, ConflictReason, EventKind, JobAction, PlanAction,
    RpcErrorCode, Severity, StatusInfo, StreamFrame,
};
use ferraid_proto::status::ArrayStatus;

use crate::datapath::io::metered_dev::GuestVdevTelemetry;

/// Per-subscriber bounded frame queue capacity (Design 02 §4.1).
pub const SUBSCRIBER_QUEUE_CAP: usize = 64;

/// `Status` / `Events` / `Heartbeat` are computed inline in the service loop
/// (no IO, never spawned); the timeout only covers mailbox/scheduling slack.
const STATUS_TIMEOUT: Duration = Duration::from_secs(10);
/// `Fail`/`Replace`/`Reattach`/`Scrub`/`Rename`/`Plan`/`Execute` replies each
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
        // Safety: 8-byte write to our own eventfd.
        let rc = unsafe {
            libc::write(
                self.0.as_raw_fd(),
                &one as *const u64 as *const libc::c_void,
                8,
            )
        };
        debug_assert_eq!(rc, 8);
    }

    pub(crate) fn as_raw_fd(&self) -> i32 {
        self.0.as_raw_fd()
    }
}

pub enum VdevOp {
    Read { off: u64, len: u32 },
    Write { off: u64, data: AlignedBuf },
    Flush,
}

pub struct IoReply {
    pub tag: u16,
    /// ublk result convention: bytes transferred, or negative errno.
    pub result: i32,
    /// Filled for successful reads (and returned write staging buffers).
    pub data: Option<AlignedBuf>,
}

/// Coordinator→queue completion channel. Owned jointly (Arc) so replies
/// arriving after a queue thread exits still have a live eventfd to hit.
pub struct QueueBridge {
    incoming: Mutex<VecDeque<IoReply>>,
    doorbell: EventfdDoorbell,
}

impl QueueBridge {
    pub fn new() -> Result<Arc<Self>> {
        Ok(Arc::new(Self {
            incoming: Mutex::new(VecDeque::new()),
            doorbell: EventfdDoorbell::new()?,
        }))
    }

    pub fn eventfd_raw(&self) -> i32 {
        self.doorbell.as_raw_fd()
    }

    pub fn drain(&self) -> Vec<IoReply> {
        self.incoming.lock().unwrap().drain(..).collect()
    }

    pub(crate) fn complete(&self, reply: IoReply) {
        let was_empty = {
            let mut incoming = self.incoming.lock().unwrap();
            let was_empty = incoming.is_empty();
            incoming.push_back(reply);
            was_empty
        };
        if was_empty {
            self.doorbell.ring();
        }
    }
}

/// Metadata + lock-free guest latency handle for one attached ublk data vdev,
/// registered with the coordinator once vdevs come online.
#[derive(Clone)]
pub struct AttachedVdevBinding {
    pub name: String,
    pub dev_id: i32,
    pub bdev_path: String,
    pub symlink_path: Option<String>,
    pub size_bytes: u64,
    pub guest_telemetry: Arc<GuestVdevTelemetry>,
}

struct SubQueueInner {
    frames: VecDeque<StreamFrame>,
    pending_lagged: u64,
    snapshot_sent: bool,
    closed: bool,
}

/// Bounded per-subscriber outbound frame queue (`CAP = 64`, Design 02 §4.1).
///
/// Producers (`CoordState`) push frames without ever blocking. If a subscriber
/// falls behind and fills `cap`, oldest queued delta frames (`MetricsTick` /
/// `Event`) are dropped and `pending_lagged` is incremented so the reader
/// emits a [`StreamFrame::Lagged`] notice before resuming fresher frames.
pub struct SubscriberQueue {
    cap: usize,
    inner: Mutex<SubQueueInner>,
    notify_tx: smol::channel::Sender<()>,
    notify_rx: smol::channel::Receiver<()>,
}

impl SubscriberQueue {
    /// Construct a new bounded queue with default `SUBSCRIBER_QUEUE_CAP` (64).
    pub fn new() -> Arc<Self> {
        Self::with_capacity(SUBSCRIBER_QUEUE_CAP)
    }

    /// Construct a bounded queue with an explicit frame cap (used by tests).
    pub fn with_capacity(cap: usize) -> Arc<Self> {
        let (notify_tx, notify_rx) = smol::channel::bounded(1);
        Arc::new(Self {
            cap: cap.max(1),
            inner: Mutex::new(SubQueueInner {
                frames: VecDeque::with_capacity(cap.min(64)),
                pending_lagged: 0,
                snapshot_sent: false,
                closed: false,
            }),
            notify_tx,
            notify_rx,
        })
    }

    /// Non-blocking enqueue from the coordinator thread. Returns `false` if the
    /// subscriber has disconnected/closed (so the coordinator prunes it).
    pub fn push(&self, frame: StreamFrame) -> bool {
        {
            let mut inner = self.inner.lock().unwrap();
            if inner.closed {
                return false;
            }
            if inner.frames.len() < self.cap {
                inner.frames.push_back(frame);
            } else {
                // Evict oldest delta frame first (preserving an unsent initial
                // Snapshot if present); otherwise drop front.
                if let Some(pos) = inner
                    .frames
                    .iter()
                    .position(|f| matches!(f, StreamFrame::MetricsTick(_) | StreamFrame::Event(_)))
                {
                    inner.frames.remove(pos);
                } else if let Some(StreamFrame::Lagged { skipped_events }) = inner.frames.front() {
                    let prev = *skipped_events;
                    inner.frames.pop_front();
                    inner.pending_lagged = inner.pending_lagged.saturating_add(prev);
                } else {
                    inner.frames.pop_front();
                }
                inner.pending_lagged = inner.pending_lagged.saturating_add(1);
                inner.frames.push_back(frame);
            }
        }
        let _ = self.notify_tx.try_send(());
        true
    }

    /// Pop the next ready frame without blocking, emitting a coalesced
    /// [`StreamFrame::Lagged`] frame whenever delta frames were dropped.
    pub fn try_pop(&self) -> Option<StreamFrame> {
        let mut inner = self.inner.lock().unwrap();
        if inner.snapshot_sent && inner.pending_lagged > 0 {
            let skipped_events = std::mem::take(&mut inner.pending_lagged);
            return Some(StreamFrame::Lagged { skipped_events });
        }
        let frame = inner.frames.pop_front()?;
        if matches!(frame, StreamFrame::Snapshot(_)) {
            inner.snapshot_sent = true;
        }
        Some(frame)
    }

    /// Asynchronously await the next outbound frame (or `None` when closed and
    /// drained).
    pub async fn next_frame(&self) -> Option<StreamFrame> {
        loop {
            if let Some(frame) = self.try_pop() {
                return Some(frame);
            }
            if self.is_closed() {
                return None;
            }
            if self.notify_rx.recv().await.is_err() {
                return self.try_pop();
            }
        }
    }

    /// Mark the subscriber closed (disconnect or server shutdown) and wake any
    /// awaiting reader.
    pub fn close(&self) {
        {
            let mut inner = self.inner.lock().unwrap();
            inner.closed = true;
        }
        self.notify_tx.close();
    }

    pub fn is_closed(&self) -> bool {
        self.inner.lock().unwrap().closed
    }
}

/// Registration payload sent to the coordinator when a `Subscribe` client
/// attaches.
pub struct SubscriberRegistration {
    pub id: u64,
    pub since_event_seq: Option<u64>,
    pub metrics_interval_ms: Option<u64>,
    pub status_interval_ms: Option<u64>,
    pub queue: Arc<SubscriberQueue>,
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
    /// Sample current array status document (inline, lock-free).
    Status { done: mpsc::Sender<ArrayStatus> },
    /// Sample full Protocol v2 [`StatusInfo`] including OS histograms, live
    /// rates, vdevs + live mounts, and recent events (inline, lock-free).
    StatusInfo { done: mpsc::Sender<StatusInfo> },
    /// Query bounded [`ArrayEvent`] ring (`CAP = 256`).
    Events {
        since_seq: Option<u64>,
        limit: Option<usize>,
        done: mpsc::Sender<(Vec<ArrayEvent>, u64)>,
    },
    /// Register a `Subscribe` stream client (coordinator immediately sends
    /// initial `Snapshot` + missed events and steps ticker cadence as needed).
    RegisterSubscriber { sub: SubscriberRegistration },
    /// Unregister a disconnected `Subscribe` client (drops ticker back to idle
    /// `1000 ms` once no fast subscribers remain).
    UnregisterSubscriber { id: u64 },
    /// Publish attached ublk vdevs + guest latency handles into coordinator
    /// state (also records `user_recovery_unavailable` and `WorkerRecovered`).
    SetVdevs {
        vdevs: Vec<AttachedVdevBinding>,
        user_recovery_unavailable: bool,
        reattached_count: usize,
    },
    /// Emit an external operational event (e.g. stale `ublk.json` fallback
    /// warning) into the coordinator event ring and subscriber fanout.
    EmitEvent { severity: Severity, kind: EventKind },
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
    /// Online pool rename (`ConfigMirror` commit + optional symlink rotation).
    PoolRename {
        new_name: String,
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Online member rename (`ConfigMirror` commit + optional symlink update).
    DiskRename {
        disk: String,
        new_name: String,
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Phase 1 of two-step `ActionPlan -> Execute` guard for Ring-2 actions.
    Plan {
        action: PlanAction,
        done: mpsc::Sender<Result<ActionPlan, CoordRpcError>>,
    },
    /// Phase 2 of two-step `ActionPlan -> Execute` guard for Ring-2 actions.
    Execute {
        plan_token: String,
        confirm: ConfirmFlags,
        done: mpsc::Sender<Result<ExecuteOutcome, CoordRpcError>>,
    },
    /// Periodic heartbeat from the adaptive ticker thread (`500 ms` active /
    /// `1000 ms` idle; clamped subscriber min `>= 250 ms`).
    Tick { now_ms: u64 },
    /// Request a graceful shutdown (wakes any paused background jobs too).
    Shutdown,
}

#[derive(Clone)]
pub struct CoordHandle {
    mailbox: Arc<Mutex<VecDeque<CoordMsg>>>,
    doorbell: Arc<EventfdDoorbell>,
}

impl CoordHandle {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            mailbox: Arc::new(Mutex::new(VecDeque::new())),
            doorbell: Arc::new(EventfdDoorbell::new()?),
        })
    }

    pub(crate) fn take_all(&self) -> Vec<CoordMsg> {
        self.mailbox.lock().unwrap().drain(..).collect()
    }

    pub(crate) fn doorbell_raw(&self) -> i32 {
        self.doorbell.as_raw_fd()
    }

    pub fn send(&self, msg: CoordMsg) {
        let was_empty = {
            let mut mailbox = self.mailbox.lock().unwrap();
            let was_empty = mailbox.is_empty();
            mailbox.push_back(msg);
            was_empty
        };
        if was_empty {
            self.doorbell.ring();
        }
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

    pub fn status(&self) -> Result<ArrayStatus> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Status { done: tx });
        rx.recv_timeout(STATUS_TIMEOUT)
            .context("coordinator not responding")
    }

    /// Full Protocol v2 [`StatusInfo`] snapshot.
    pub fn status_info(&self) -> Result<StatusInfo> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::StatusInfo { done: tx });
        rx.recv_timeout(STATUS_TIMEOUT)
            .context("coordinator not responding")
    }

    /// Query events from the bounded event ring.
    pub fn events(
        &self,
        since_seq: Option<u64>,
        limit: Option<usize>,
    ) -> Result<(Vec<ArrayEvent>, u64)> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Events {
            since_seq,
            limit,
            done: tx,
        });
        rx.recv_timeout(STATUS_TIMEOUT)
            .context("coordinator not responding")
    }

    /// Register a `Subscribe` stream client with the coordinator.
    pub fn register_subscriber(&self, sub: SubscriberRegistration) {
        self.send(CoordMsg::RegisterSubscriber { sub });
    }

    /// Unregister a disconnected `Subscribe` client.
    pub fn unregister_subscriber(&self, id: u64) {
        self.send(CoordMsg::UnregisterSubscriber { id });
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

    /// Record an operational event into the coordinator's bounded ring.
    pub fn emit_event(&self, severity: Severity, kind: EventKind) {
        self.send(CoordMsg::EmitEvent { severity, kind });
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

    /// Rename the live pool online.
    pub fn pool_rename(&self, new_name: String) -> Result<()> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::PoolRename { new_name, done: tx });
        recv_reply(&rx, ADMIN_TIMEOUT, "pool_rename")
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

    /// Phase 1 (`Plan`) for a Ring-2 online action.
    pub fn plan_rpc(&self, action: PlanAction) -> Result<Result<ActionPlan, CoordRpcError>> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Plan { action, done: tx });
        rx.recv_timeout(ADMIN_TIMEOUT)
            .context("coordinator did not answer plan")
    }

    /// Phase 2 (`Execute`) for a Ring-2 online action.
    pub fn execute_rpc(
        &self,
        plan_token: String,
        confirm: ConfirmFlags,
    ) -> Result<Result<ExecuteOutcome, CoordRpcError>> {
        let (tx, rx) = mpsc::channel();
        self.send(CoordMsg::Execute {
            plan_token,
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
