//! The array coordinator: one thread owning the `ArrayCore` and everything
//! stateful — all member-disk IO (via its own io_uring wrapped in
//! [`MeteredUringDev`]), the per-parity-disk write-intent logs, the mirrored
//! on-disk config, stripe locks, bounded event ring, adaptive telemetry ticker,
//! subscriber fanout, Ring-2 anti-TOCTOU plan cache, and cooperative
//! background jobs.
//!
//! ublk queue threads forward every guest op here through the mailbox +
//! eventfd doorbell, and completions travel back through per-queue
//! [`QueueBridge`]s that wake the queue's own ring — that transport and its
//! message/wire types all live in the [`mailbox`] child module.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use ferraid_core::array::{
    ArrayCore, ArrayError, ArrayStats, DiskHealth, OffArrayIntentErrorPolicy, OpKind, OpUnit,
    Progress, RecoveryReport, ScrubReport, VerifyReport,
};
use ferraid_core::blockdev::AlignedBuf;
use ferraid_core::dev_adapters::WindowedDev;
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_core::meta::{Guid, MemberRole, MemberState, MetadataMode};
use ferraid_proto::rpc::{
    ActionPlan, ConfirmFlags, DiskTickSample, JobAction, MetricsTick, PlanAction, RpcErrorCode,
    StreamFrame, VdevMount, VdevStatus, VdevTickSample,
};
use ferraid_proto::status::{
    ArrayEvent, ArrayState, ArrayStatus, EventKind, FailureReason, IdleClearSummary,
    LiveJobSnapshot, MemberStatus, OpProgress, PoolWarning, RebuildSummary, RecoverySummary,
    ScrubSummary, Severity, StatusInfo, VerifySummary,
};
use ferraid_proto::telemetry::{
    ArrayLiveTotals, DevIoClassHist, DiskLiveRates, DiskOsSnapshot, LatencyHist,
    compute_array_totals, compute_disk_os_snapshot, compute_guest_rates,
};

use crate::control::mountinfo;
use crate::datapath::io::metered_dev::{DevOsTelemetry, MeteredUringDev};
use crate::datapath::io::uring_dev::{UringDev, UringReactor};
use crate::storage::planner::{
    OnlinePoolContext, PlanCache, PlanValidationError, derive_online_plan, fingerprint_paths,
};
use crate::storage::pool_lock::{
    ensure_member_symlink, remove_member_symlink, rotate_pool_symlinks, validate_safe_name,
};

mod boot;
mod config;
mod jobs;
mod mailbox;
mod replace;

pub(crate) use boot::drive_to_completion;
use boot::{
    AssembledInfo, DEFAULT_REBUILD_CHECKPOINT_BYTES, DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS,
    PendingResumeRebuild, assemble_core,
};
pub use boot::{BootWaiter, CoordinatorBoot, RecoveryOutcome, StartOptions};
use config::ConfigManager;
use jobs::{BackgroundJob, ScrubRunOutcome, VerifyRunOutcome, run_scrub, run_verify};
pub use mailbox::{
    AttachedVdevBinding, CoordHandle, CoordMsg, CoordRpcError, ExecuteOutcome, IoReply,
    QueueBridge, SUBSCRIBER_QUEUE_CAP, SubscriberQueue, SubscriberRegistration, VdevOp,
};
use replace::ReplaceJob;

type Dev = WindowedDev<MeteredUringDev>;
type Core = ArrayCore<Dev>;

/// Dwell before an idle dirty region is durably cleared.
const DWELL_MS: u64 = 10_000;
/// Idle ticker cadence when no fast `Subscribe` clients are attached (Design 02 §5.2).
const TICK_IDLE_MS: u64 = 1_000;
/// Floor for subscriber-requested telemetry cadence (Design 02 §4.1).
const TICK_MIN_SUB_MS: u64 = 250;
/// Minimum interval between dwell idle-clear passes when ticker is running fast.
const IDLE_CLEAR_CADENCE_MS: u64 = 1_000;
/// Bounded in-memory event ring capacity (Design 02 §5.5).
const EVENT_RING_CAP: usize = 256;
/// Number of recent events embedded directly in [`StatusInfo::recent_events`].
const RECENT_EVENTS_COUNT: usize = 10;

// ---- Adaptive Ticker Control -----------------------------------------------

struct TickerState {
    interval_ms: u64,
    stop: bool,
}

/// Shared coordinator ↔ ticker-thread cadence control (`Condvar`-backed so
/// cadence changes and shutdown take effect immediately without waiting out a
/// full sleep).
pub(crate) struct TickerControl {
    state: Mutex<TickerState>,
    cv: Condvar,
}

impl TickerControl {
    fn new(initial_ms: u64) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(TickerState {
                interval_ms: initial_ms,
                stop: false,
            }),
            cv: Condvar::new(),
        })
    }

    fn set_interval_ms(&self, interval_ms: u64) {
        let mut st = self.state.lock().unwrap();
        if st.interval_ms != interval_ms {
            st.interval_ms = interval_ms;
            self.cv.notify_all();
        }
    }

    fn stop(&self) {
        let mut st = self.state.lock().unwrap();
        st.stop = true;
        self.cv.notify_all();
    }

    #[cfg(test)]
    fn current_interval_ms(&self) -> u64 {
        self.state.lock().unwrap().interval_ms
    }
}

// ---- Bounded Event Ring & Subscriber Fanout --------------------------------

struct ActiveSubscriber {
    id: u64,
    metrics_interval_ms: Option<u64>,
    status_interval_ms: Option<u64>,
    last_metrics_ms: u64,
    last_status_ms: u64,
    queue: Arc<SubscriberQueue>,
}

/// Coordinator-thread-local bounded event ring (`CAP = 256`) + non-blocking
/// subscriber fanout bus. Drives [`TickerControl`] adaptively (`1000 ms` idle;
/// `500 ms` or clamped `>= 250 ms` when subscribers are active).
pub(crate) struct EventBus {
    boot_id: u64,
    started_at: Instant,
    ring: RefCell<VecDeque<ArrayEvent>>,
    next_seq: Cell<u64>,
    subscribers: RefCell<Vec<ActiveSubscriber>>,
    ticker_ctrl: Arc<TickerControl>,
}

impl EventBus {
    fn new(boot_id: u64, started_at: Instant, ticker_ctrl: Arc<TickerControl>) -> Self {
        Self {
            boot_id,
            started_at,
            ring: RefCell::new(VecDeque::with_capacity(EVENT_RING_CAP)),
            next_seq: Cell::new(1),
            subscribers: RefCell::new(Vec::new()),
            ticker_ctrl,
        }
    }

    fn uptime_ms(&self) -> u64 {
        self.started_at.elapsed().as_millis() as u64
    }

    /// Append a timestamped [`ArrayEvent`] to the bounded ring and immediately
    /// push `StreamFrame::Event` to every active subscriber without blocking.
    pub(crate) fn emit(&self, severity: Severity, kind: EventKind) -> ArrayEvent {
        let seq = self.next_seq.get();
        self.next_seq.set(seq.saturating_add(1));
        let timestamp_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let ev = ArrayEvent {
            seq,
            boot_id: self.boot_id,
            timestamp_unix_ms,
            uptime_ms: self.uptime_ms(),
            severity,
            kind,
        };
        {
            let mut ring = self.ring.borrow_mut();
            if ring.len() >= EVENT_RING_CAP {
                ring.pop_front();
            }
            ring.push_back(ev.clone());
        }
        let mut pruned = false;
        {
            let mut subs = self.subscribers.borrow_mut();
            subs.retain(|s| {
                let alive = s.queue.push(StreamFrame::Event(ev.clone()));
                if !alive {
                    pruned = true;
                }
                alive
            });
        }
        if pruned {
            self.recompute_ticker_interval();
        }
        ev
    }

    /// Query events from the bounded ring along with the latest issued `seq`.
    fn query(&self, since_seq: Option<u64>, limit: Option<usize>) -> (Vec<ArrayEvent>, u64) {
        let latest_seq = self.next_seq.get().saturating_sub(1);
        let ring = self.ring.borrow();
        let mut filtered: Vec<ArrayEvent> = match since_seq {
            Some(since) => ring.iter().filter(|e| e.seq > since).cloned().collect(),
            None => ring.iter().cloned().collect(),
        };
        if let Some(lim) = limit
            && filtered.len() > lim
        {
            if since_seq.is_some() {
                filtered.truncate(lim);
            } else {
                let drop_n = filtered.len() - lim;
                filtered.drain(..drop_n);
            }
        }
        (filtered, latest_seq)
    }

    /// Up to the `max` most recent events in chronological order.
    fn recent(&self, max: usize) -> Vec<ArrayEvent> {
        let ring = self.ring.borrow();
        let skip = ring.len().saturating_sub(max);
        ring.iter().skip(skip).cloned().collect()
    }

    /// Register a new `Subscribe` stream: immediately push initial `Snapshot`,
    /// replay any missed events `> since_event_seq`, and adjust ticker cadence.
    fn register_subscriber(&self, sub: SubscriberRegistration, initial: StatusInfo, now_ms: u64) {
        if !sub.queue.push(StreamFrame::Snapshot(Box::new(initial))) {
            return;
        }
        if let Some(since) = sub.since_event_seq {
            let replay: Vec<ArrayEvent> = self
                .ring
                .borrow()
                .iter()
                .filter(|e| e.seq > since)
                .cloned()
                .collect();
            for ev in replay {
                if !sub.queue.push(StreamFrame::Event(ev)) {
                    return;
                }
            }
        }
        let metrics_interval_ms = sub.metrics_interval_ms.map(|ms| ms.max(TICK_MIN_SUB_MS));
        let status_interval_ms = sub.status_interval_ms.map(|ms| ms.max(TICK_MIN_SUB_MS));
        {
            let mut subs = self.subscribers.borrow_mut();
            subs.retain(|s| s.id != sub.id);
            subs.push(ActiveSubscriber {
                id: sub.id,
                metrics_interval_ms,
                status_interval_ms,
                last_metrics_ms: now_ms,
                last_status_ms: now_ms,
                queue: sub.queue,
            });
        }
        self.recompute_ticker_interval();
    }

    fn unregister_subscriber(&self, id: u64) {
        {
            let mut subs = self.subscribers.borrow_mut();
            subs.retain(|s| s.id != id);
        }
        self.recompute_ticker_interval();
    }

    /// Push a fresh `Snapshot` immediately to every active subscriber (e.g. on
    /// topology, health, rename, or mount changes).
    fn broadcast_snapshot(&self, info: &StatusInfo) {
        if self.subscribers.borrow().is_empty() {
            return;
        }
        let mut pruned = false;
        {
            let mut subs = self.subscribers.borrow_mut();
            subs.retain(|s| {
                let alive = s.queue.push(StreamFrame::Snapshot(Box::new(info.clone())));
                if !alive {
                    pruned = true;
                }
                alive
            });
        }
        if pruned {
            self.recompute_ticker_interval();
        }
    }

    /// Deliver `MetricsTick` and/or periodic `Snapshot` frames to every due
    /// subscriber without blocking.
    fn fanout_tick(
        &self,
        now_ms: u64,
        tick: &MetricsTick,
        build_status: impl FnOnce() -> StatusInfo,
    ) {
        if self.subscribers.borrow().is_empty() {
            return;
        }
        let need_snapshot = self.subscribers.borrow().iter().any(|s| {
            s.status_interval_ms
                .is_some_and(|iv| now_ms.saturating_sub(s.last_status_ms) >= iv)
        });
        let snapshot = if need_snapshot {
            Some(build_status())
        } else {
            None
        };
        let mut pruned = false;
        {
            let mut subs = self.subscribers.borrow_mut();
            subs.retain_mut(|s| {
                if let Some(iv) = s.metrics_interval_ms
                    && now_ms.saturating_sub(s.last_metrics_ms) >= iv
                {
                    if !s.queue.push(StreamFrame::MetricsTick(tick.clone())) {
                        pruned = true;
                        return false;
                    }
                    s.last_metrics_ms = now_ms;
                }
                if let Some(iv) = s.status_interval_ms
                    && now_ms.saturating_sub(s.last_status_ms) >= iv
                    && let Some(ref info) = snapshot
                {
                    if !s.queue.push(StreamFrame::Snapshot(Box::new(info.clone()))) {
                        pruned = true;
                        return false;
                    }
                    s.last_status_ms = now_ms;
                }
                true
            });
        }
        if pruned {
            self.recompute_ticker_interval();
        }
    }

    fn close_all_subscribers(&self) {
        for s in self.subscribers.borrow_mut().drain(..) {
            s.queue.close();
        }
        self.recompute_ticker_interval();
    }

    /// Adaptive ticker cadence: `1000 ms` idle; drops to the minimum requested
    /// subscriber cadence (clamped to `250..=1000 ms`) while subscribers are
    /// active and returns to `1000 ms` once they disconnect.
    fn recompute_ticker_interval(&self) {
        let subs = self.subscribers.borrow();
        let mut desired = TICK_IDLE_MS;
        for s in subs.iter() {
            if let Some(m) = s.metrics_interval_ms {
                desired = desired.min(m.clamp(TICK_MIN_SUB_MS, TICK_IDLE_MS));
            } else if let Some(st) = s.status_interval_ms {
                desired = desired.min(st.clamp(TICK_MIN_SUB_MS, TICK_IDLE_MS));
            }
        }
        self.ticker_ctrl.set_interval_ms(desired);
    }
}

// ---- Rolling Telemetry Baseline --------------------------------------------

struct TickTelemetryPrev {
    at_ms: u64,
    stats: ArrayStats,
    disk_metrics: BTreeMap<DiskRef, DiskMetrics>,
    disk_hists: BTreeMap<DiskRef, DevIoClassHist>,
    vdev_read_hists: Vec<LatencyHist>,
    vdev_write_hists: Vec<LatencyHist>,
    vdev_combined_hists: Vec<LatencyHist>,
}

// ---- Public Spawn API ------------------------------------------------------

/// Spawn the coordinator with default options (`allow_degraded` only).
pub fn spawn(devices: Vec<PathBuf>, allow_degraded: bool) -> Result<CoordinatorBoot> {
    spawn_with_options(
        devices,
        StartOptions {
            allow_degraded,
            ..Default::default()
        },
    )
}

/// Spawn the coordinator with full [`StartOptions`].
pub fn spawn_with_options(devices: Vec<PathBuf>, opts: StartOptions) -> Result<CoordinatorBoot> {
    let handle = CoordHandle::new()?;

    let (assembled_tx, assembled_rx) = mpsc::channel::<Result<AssembledInfo, String>>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<RecoveryOutcome, String>>();
    let thread_handle = handle.clone();

    let join = std::thread::Builder::new()
        .name("ferraid-coord".into())
        .spawn(move || {
            let res = run(
                devices,
                opts,
                thread_handle,
                assembled_tx.clone(),
                ready_tx.clone(),
            );
            if let Err(e) = &res {
                let msg = format!("{e:#}");
                let _ = assembled_tx.send(Err(msg.clone()));
                let _ = ready_tx.send(Err(msg));
            }
            res
        })
        .context("spawn coordinator thread")?;

    match assembled_rx.recv() {
        Ok(Ok(info)) => Ok(CoordinatorBoot {
            handle,
            join,
            vdev_sizes: info.vdev_sizes,
            vdev_io_aligns: info.vdev_io_aligns,
            vdev_names: info.vdev_names,
            vdev_guids: info.vdev_guids,
            boot_id: info.boot_id,
            meta: info.meta,
            seqno: info.seqno,
            read_only: info.read_only,
            waiter: BootWaiter { rx: ready_rx },
        }),
        Ok(Err(e)) => Err(anyhow::anyhow!("coordinator failed to start: {e}")),
        Err(_) => Err(anyhow::anyhow!("coordinator died before ready")),
    }
}

fn err_to_result(e: &ArrayError) -> i32 {
    match e {
        ArrayError::InvalidRequest | ArrayError::NoSuchDevice => -libc::EINVAL,
        _ => -libc::EIO,
    }
}

fn live_mounts_for_bdev(bdev_path: &str) -> Vec<VdevMount> {
    if bdev_path.is_empty() {
        return Vec::new();
    }
    mountinfo::mounts_for_bdev(Path::new(bdev_path))
        .unwrap_or_default()
        .into_iter()
        .map(|m| VdevMount {
            mountpoint: m.mountpoint,
            fstype: m.fstype,
            read_only: m.read_only,
            source: m.source,
        })
        .collect()
}

// ---- Coordinator State -----------------------------------------------------

pub(crate) struct CoordState {
    pub(crate) core: Rc<Core>,
    exe: Rc<smol::LocalExecutor<'static>>,
    pub(crate) reactor: UringReactor,
    inflight: Rc<Cell<usize>>,
    pub(crate) config: Rc<ConfigManager>,
    pub(crate) rebuild: Rc<BackgroundJob<RebuildSummary>>,
    scrub: Rc<BackgroundJob<ScrubSummary>>,
    verify: Rc<BackgroundJob<VerifySummary>>,
    recovery: Rc<BackgroundJob<RecoverySummary>>,
    idle_clear: Rc<BackgroundJob<IdleClearSummary>>,
    pub(crate) events: Rc<EventBus>,
    pub(crate) dev_telemetry: Rc<RefCell<BTreeMap<DiskRef, Rc<Cell<DevOsTelemetry>>>>>,
    pub(crate) failure_reasons: Rc<RefCell<BTreeMap<Guid, FailureReason>>>,
    pub(crate) shutdown_flag: Rc<Cell<bool>>,
    attached_vdevs: RefCell<Vec<AttachedVdevBinding>>,
    last_vdev_mounts: RefCell<Vec<Vec<VdevMount>>>,
    user_recovery_unavailable: Cell<bool>,
    last_array_state: Cell<ArrayState>,
    last_intent_degraded: RefCell<Vec<bool>>,
    prev_tick: RefCell<TickTelemetryPrev>,
    latest_array_totals: Cell<ArrayLiveTotals>,
    latest_disk_os: RefCell<BTreeMap<DiskRef, DiskOsSnapshot>>,
    latest_vdev_rates: RefCell<Vec<DiskLiveRates>>,
    last_idle_clear_tick_ms: Cell<u64>,
    plan_cache: RefCell<PlanCache>,
    pub(crate) vdev_sizes: Vec<u64>,
    pub(crate) iparams: ferraid_core::intent::IntentParams,
    pub(crate) array_guid: Guid,
    boot_id: u64,
    started_at: Instant,
    pub(crate) parity_cover: u64,
    scrub_total_granules: u64,
    read_only: bool,
    pub(crate) offarray_meta_dir: Option<PathBuf>,
    pub(crate) clean_flag_only: bool,
    #[allow(dead_code)]
    offarray_policy: OffArrayIntentErrorPolicy,
    symlink_base_dir: Option<PathBuf>,
    pub(crate) rebuild_checkpoint_bytes: u64,
    pub(crate) rebuild_checkpoint_interval: Duration,
}

impl CoordState {
    fn spawn(&self, fut: impl std::future::Future<Output = ()> + 'static) {
        self.inflight.set(self.inflight.get() + 1);
        let inflight = self.inflight.clone();
        self.exe
            .spawn(async move {
                fut.await;
                inflight.set(inflight.get() - 1);
            })
            .detach();
    }

    fn handle(self: &Rc<Self>, msg: CoordMsg, shutting_down: &mut bool) {
        match msg {
            CoordMsg::Io {
                vdev,
                tag,
                op,
                reply,
            } => self.on_io(vdev, tag, op, reply),
            CoordMsg::Heartbeat { done } => {
                let _ = done.send(());
            }
            CoordMsg::Settle { done } => self.on_settle(done),
            CoordMsg::Status { done } => {
                let _ = done.send(self.build_array_status());
            }
            CoordMsg::StatusInfo { done } => {
                let _ = done.send(self.build_status_info());
            }
            CoordMsg::Events {
                since_seq,
                limit,
                done,
            } => {
                let _ = done.send(self.events.query(since_seq, limit));
            }
            CoordMsg::RegisterSubscriber { sub } => {
                let initial = self.build_status_info();
                let now_ms = self.started_at.elapsed().as_millis() as u64;
                self.events.register_subscriber(sub, initial, now_ms);
            }
            CoordMsg::UnregisterSubscriber { id } => {
                self.events.unregister_subscriber(id);
            }
            CoordMsg::SetVdevs {
                vdevs,
                user_recovery_unavailable,
                reattached_count,
            } => {
                self.on_set_vdevs(vdevs, user_recovery_unavailable, reattached_count);
            }
            CoordMsg::EmitEvent { severity, kind } => {
                self.events.emit(severity, kind);
            }
            CoordMsg::Fail { disk, done } => {
                self.on_fail(disk, move |res| {
                    let _ = done.send(res);
                });
            }
            CoordMsg::Replace { disk, path, done } => {
                self.on_replace(disk, path, move |res| {
                    let _ = done.send(res);
                });
            }
            CoordMsg::Reattach { disk, done } => {
                self.on_reattach(disk, move |res| {
                    let _ = done.send(res);
                });
            }
            CoordMsg::Scrub { verify_only, done } => self.on_scrub(verify_only, done),
            CoordMsg::JobControl { op, action, done } => self.on_job_control(op, action, done),
            CoordMsg::PoolRename { new_name, done } => {
                self.on_pool_rename(new_name, move |res| {
                    let _ = done.send(res);
                });
            }
            CoordMsg::DiskRename {
                disk,
                new_name,
                done,
            } => {
                self.on_disk_rename(disk, new_name, move |res| {
                    let _ = done.send(res);
                });
            }
            CoordMsg::Plan { action, done } => self.on_plan(action, done),
            CoordMsg::Execute {
                plan_token,
                confirm,
                done,
            } => self.on_execute(plan_token, confirm, done),
            CoordMsg::Tick { now_ms } => self.on_tick(now_ms),
            CoordMsg::Shutdown => {
                *shutting_down = true;
                self.shutdown_flag.set(true);
                // Wake any cooperatively paused background jobs so shutdown
                // drains cleanly instead of wedging on `inflight > 0`.
                self.scrub.wake_for_shutdown();
                self.verify.wake_for_shutdown();
                self.rebuild.wake_for_shutdown();
                self.events.close_all_subscribers();
            }
        }
    }

    fn on_set_vdevs(
        &self,
        vdevs: Vec<AttachedVdevBinding>,
        user_recovery_unavailable: bool,
        reattached_count: usize,
    ) {
        let initial_mounts: Vec<Vec<VdevMount>> = vdevs
            .iter()
            .map(|v| live_mounts_for_bdev(&v.bdev_path))
            .collect();
        let vdev_count = vdevs.len();
        *self.attached_vdevs.borrow_mut() = vdevs;
        *self.last_vdev_mounts.borrow_mut() = initial_mounts;
        *self.latest_vdev_rates.borrow_mut() = vec![DiskLiveRates::default(); vdev_count];
        self.user_recovery_unavailable
            .set(user_recovery_unavailable);

        // Reset per-vdev histogram baseline to match newly attached bindings.
        {
            let mut prev = self.prev_tick.borrow_mut();
            let attached = self.attached_vdevs.borrow();
            prev.vdev_read_hists = attached
                .iter()
                .map(|v| v.guest_telemetry.read_snapshot())
                .collect();
            prev.vdev_write_hists = attached
                .iter()
                .map(|v| v.guest_telemetry.write_snapshot())
                .collect();
            prev.vdev_combined_hists = attached
                .iter()
                .map(|v| v.guest_telemetry.combined_snapshot())
                .collect();
        }

        if reattached_count > 0 {
            self.events.emit(
                Severity::Info,
                EventKind::WorkerRecovered {
                    reattached_vdevs: reattached_count,
                },
            );
        }
        let info = self.build_status_info();
        self.events.broadcast_snapshot(&info);
    }

    /// Observe `ArrayState` changes and emit `EventKind::StateChanged` +
    /// `Snapshot` broadcast when transitioning. Returns `true` if a transition
    /// occurred (and a fresh `Snapshot` was already broadcast).
    fn check_state_transition(&self) -> bool {
        let health = self.core.health();
        let next = ArrayState::derive(self.recovery.running(), health.iter().map(|&(_, h)| h));
        let prev = self.last_array_state.get();
        if next != prev {
            self.last_array_state.set(next);
            let sev = match next {
                ArrayState::Degraded => Severity::Error,
                ArrayState::Rebuilding | ArrayState::Recovering => Severity::Warn,
                ArrayState::Healthy => Severity::Info,
            };
            self.events.emit(
                sev,
                EventKind::StateChanged {
                    from: prev,
                    to: next,
                },
            );
            let info = self.build_status_info();
            self.events.broadcast_snapshot(&info);
            true
        } else {
            false
        }
    }

    /// Broadcast an immediate `StreamFrame::Snapshot` whenever a background job
    /// (`Recovery`, `Rebuild`, `Scrub`, `Verify`) finishes so active
    /// `Subscribe` clients observe cleared `ops` and populated `last_*` summary
    /// without waiting for the periodic snapshot interval.
    fn broadcast_job_finished_snapshot(&self) {
        if !self.check_state_transition() {
            let info = self.build_status_info();
            self.events.broadcast_snapshot(&info);
        }
    }

    fn on_io(&self, vdev: usize, tag: u16, op: VdevOp, reply: Arc<QueueBridge>) {
        if self.recovery.running() {
            debug_assert!(false, "guest IO during recovery (no vdevs should exist)");
            drop(op);
            reply.complete(IoReply {
                tag,
                result: -libc::EIO,
                data: None,
            });
            return;
        }
        if self.read_only {
            match op {
                VdevOp::Write { data, .. } => {
                    reply.complete(IoReply {
                        tag,
                        result: -libc::EROFS,
                        data: Some(data),
                    });
                    return;
                }
                VdevOp::Flush => {
                    reply.complete(IoReply {
                        tag,
                        result: 0,
                        data: None,
                    });
                    return;
                }
                VdevOp::Read { .. } => {}
            }
        }
        let core = self.core.clone();
        self.spawn(async move {
            let (result, data) = handle_io(&core, vdev, op).await;
            reply.complete(IoReply { tag, result, data });
        });
    }

    fn on_settle(&self, done: mpsc::Sender<Result<(), String>>) {
        if self.recovery.running() {
            let _ = done.send(Err("array is recovering".into()));
            return;
        }
        if self.read_only {
            let _ = done.send(Ok(()));
            return;
        }
        let core = self.core.clone();
        let config = self.config.clone();
        let clean_flag_only = self.clean_flag_only;
        let offarray_meta_dir = self.offarray_meta_dir.clone();
        self.spawn(async move {
            let res = core.settle().await.map_err(|e| e.to_string());
            let res = match res {
                Ok(()) => {
                    if clean_flag_only
                        && let Some(ref meta_dir) = offarray_meta_dir
                    {
                        let (doc, seqno) = config.current();
                        let n_parity = doc.members_of(MemberRole::Parity).count();
                        let any_intent_degraded =
                            (0..n_parity).any(|j| core.parity_intent_degraded(j));
                        if !any_intent_degraded && core.dirty_region_union().is_empty() {
                            if let Err(e) =
                                crate::storage::host_config::mark_clean_on_shutdown(meta_dir, seqno)
                            {
                                let _ = done.send(Err(format!(
                                    "mark clean_state.json clean on shutdown: {e:#}"
                                )));
                                return;
                            }
                        } else {
                            log::warn!(
                                "skipping clean_state.json clean mark (intent_degraded={} dirty={})",
                                any_intent_degraded,
                                core.dirty_region_union().count_ones()
                            );
                        }
                    }
                    Ok(())
                }
                Err(e) => Err(e),
            };
            let _ = done.send(res);
        });
    }

    fn active_ops(&self) -> Vec<OpProgress> {
        [
            self.recovery.op_progress(),
            self.rebuild.op_progress(),
            self.scrub.op_progress(),
            self.verify.op_progress(),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// Lock-free [`ArrayStatus`] builder (never spawned, zero IO).
    fn build_array_status(&self) -> ArrayStatus {
        let (doc, seqno) = self.config.current();
        let health = self.core.health();
        let disk_metrics = self.core.disk_metrics();
        let reasons = self.failure_reasons.borrow();
        let members: Vec<MemberStatus> = self
            .config
            .member_statuses()
            .into_iter()
            .map(|m| {
                let h = health
                    .iter()
                    .find(|&&(d, _)| d == m.dref)
                    .map(|&(_, h)| h)
                    .unwrap_or(DiskHealth::Failed);
                let metrics = disk_metrics
                    .iter()
                    .find(|&&(d, _)| d == m.dref)
                    .map(|&(_, mm)| mm)
                    .unwrap_or_default();
                let size_bytes = match m.dref {
                    DiskRef::Data(i) => self.vdev_sizes.get(i as usize).copied().unwrap_or(0),
                    DiskRef::Parity(_) => self.parity_cover,
                };
                let failure_reason = if matches!(h, DiskHealth::Failed | DiskHealth::Absent)
                    || m.state == MemberState::Failed
                {
                    reasons.get(&m.guid).copied().or(Some(match h {
                        DiskHealth::Absent => FailureReason::AbsentOnBoot,
                        DiskHealth::Failed if m.state == MemberState::Failed => {
                            FailureReason::ConfigFailed
                        }
                        DiskHealth::Failed => FailureReason::IoError,
                        _ => FailureReason::ConfigFailed,
                    }))
                } else {
                    None
                };
                MemberStatus {
                    name: m.name,
                    guid: m.guid,
                    role: m.role,
                    state: m.state,
                    dref: m.dref,
                    dev_path: m.dev_path,
                    health: h,
                    size_bytes,
                    metrics,
                    slot: m.slot,
                    io_offset: m.io_offset,
                    failure_reason,
                }
            })
            .collect();

        let ops = self.active_ops();
        let state = ArrayState::derive(self.recovery.running(), members.iter().map(|m| m.health));
        let intent_degraded_members: Vec<String> = doc
            .members_of(MemberRole::Parity)
            .enumerate()
            .filter(|&(j, _)| self.core.parity_intent_degraded(j))
            .map(|(_, m)| m.name.clone())
            .collect();
        let intent_degraded = !intent_degraded_members.is_empty();
        let config_redundancy_warning = if doc.metadata_mode == MetadataMode::OffArray {
            self.config.check_offarray_redundancy()
        } else {
            None
        };
        let metadata = self.config.metadata_status();

        let mut warnings = Vec::new();
        if doc.metadata_mode == MetadataMode::OffArray && config_redundancy_warning.is_some() {
            warnings.push(PoolWarning::SingleConfigCopy {
                parity_count: doc.members_of(MemberRole::Parity).count(),
            });
        }
        for disk in &intent_degraded_members {
            warnings.push(PoolWarning::IntentDegraded {
                disk: disk.clone(),
                detail: "off-array intent log IO error; crash recovery will require full resync"
                    .into(),
            });
        }
        if self.user_recovery_unavailable.get() {
            warnings.push(PoolWarning::UserRecoveryUnavailable);
        }
        if doc.metadata_mode == MetadataMode::TailAll {
            warnings.push(PoolWarning::LegacyMetadataFormat);
        }

        ArrayStatus {
            array_name: doc.array_name.clone(),
            array_guid: doc.array_guid,
            config_seqno: seqno,
            state,
            stats: self.core.stats(),
            dirty_regions: self.core.dirty_region_union().count_ones(),
            members,
            ops,
            last_rebuild: self.rebuild.last(),
            last_scrub: self.scrub.last(),
            last_verify: self.verify.last(),
            last_recovery: self.recovery.last(),
            last_idle_clear: self.idle_clear.last(),
            granule_size: self.core.layout().granule_size(),
            region_size: self.core.layout().region_size(),
            parity_cover: self.parity_cover,
            metadata_mode: doc.metadata_mode,
            metadata,
            parity_scheme: doc.parity_scheme,
            read_only: self.read_only,
            intent_degraded,
            intent_degraded_members,
            warnings,
            config_redundancy_warning,
        }
    }

    /// Lock-free full Protocol v2 [`StatusInfo`] builder (joins [`ArrayStatus`]
    /// with live cumulative OS histograms, rolling rates, attached vdev status
    /// + live `st_rdev`-matched mounts, and recent events).
    fn build_status_info(&self) -> StatusInfo {
        let status = self.build_array_status();
        let now = Instant::now();
        let telem_map = self.dev_telemetry.borrow();
        let latest_os = self.latest_disk_os.borrow();
        let disk_os: Vec<DiskOsSnapshot> = status
            .members
            .iter()
            .map(|m| {
                let live_telem = telem_map.get(&m.dref).map(|c| c.get()).unwrap_or_default();
                let mut snap = latest_os.get(&m.dref).copied().unwrap_or_default();
                snap.lat = live_telem.hists;
                snap.last_error_age_ms = live_telem.last_error_age_ms(now);
                snap
            })
            .collect();

        let attached = self.attached_vdevs.borrow();
        let vdev_rates = self.latest_vdev_rates.borrow();
        let vdevs: Vec<VdevStatus> = attached
            .iter()
            .enumerate()
            .map(|(i, v)| VdevStatus {
                name: v.name.clone(),
                dev_id: v.dev_id,
                bdev_path: v.bdev_path.clone(),
                symlink_path: v.symlink_path.clone(),
                size_bytes: v.size_bytes,
                mounts: live_mounts_for_bdev(&v.bdev_path),
                guest_lat: v.guest_telemetry.combined_snapshot(),
                guest_rates: vdev_rates.get(i).copied().unwrap_or_default(),
            })
            .collect();

        StatusInfo {
            version: env!("CARGO_PKG_VERSION").to_string(),
            pid: std::process::id(),
            boot_id: self.boot_id,
            uptime_secs: self.started_at.elapsed().as_secs(),
            status,
            array_totals: self.latest_array_totals.get(),
            disk_os,
            vdevs,
            recent_events: self.events.recent(RECENT_EVENTS_COUNT),
        }
    }

    fn on_fail(self: &Rc<Self>, disk: String, reply: impl FnOnce(Result<(), String>) + 'static) {
        if self.read_only {
            reply(Err("array is mounted read-only; `fail` is disabled".into()));
            return;
        }
        if self.recovery.running() {
            reply(Err("array is recovering".into()));
            return;
        }
        let (dref, guid, _role) = match self.config.resolve(&disk) {
            Ok(r) => r,
            Err(e) => {
                reply(Err(e));
                return;
            }
        };
        let member_name = self
            .config
            .current()
            .0
            .member(guid)
            .map(|m| m.name.clone())
            .unwrap_or(disk);
        self.core.fail_disk(dref);
        self.config.drop_from_fanout(guid);
        self.failure_reasons
            .borrow_mut()
            .insert(guid, FailureReason::AdminFail);
        self.events.emit(
            Severity::Warn,
            EventKind::DiskFailed {
                disk: member_name.clone(),
                reason: FailureReason::AdminFail,
                error: None,
            },
        );
        self.check_state_transition();
        let config = self.config.clone();
        let events = self.events.clone();
        self.spawn(async move {
            let res = config
                .commit(|m| {
                    if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == guid) {
                        mm.state = MemberState::Failed;
                    }
                })
                .await;
            match res {
                Ok(seqno) => {
                    events.emit(
                        Severity::Info,
                        EventKind::FailurePersisted {
                            disk: member_name,
                            seqno,
                        },
                    );
                    reply(Ok(()));
                }
                Err(e) => reply(Err(e)),
            }
        });
    }

    fn on_replace(
        self: &Rc<Self>,
        disk: String,
        path: PathBuf,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        if self.read_only {
            reply(Err(
                "array is mounted read-only; `replace` is disabled".into()
            ));
            return;
        }
        if self.recovery.running() {
            reply(Err("array is recovering".into()));
            return;
        }
        if !self.rebuild.try_begin() {
            reply(Err("a replace/rebuild is already running".into()));
            return;
        }
        match self.prepare_replace_job(disk, path) {
            Ok(job) => {
                let state = Rc::clone(self);
                self.spawn(async move {
                    job.run(reply).await;
                    state.broadcast_job_finished_snapshot();
                });
            }
            Err(e) => {
                self.rebuild.abort();
                reply(Err(e));
            }
        }
    }

    fn prepare_replace_job(&self, disk: String, path: PathBuf) -> Result<ReplaceJob, String> {
        let resolved = self.config.resolve(&disk)?;
        let (_dref, old_guid, role) = resolved;
        let (doc, _) = self.config.current();
        let metadata_mode = doc.metadata_mode;
        let target_inode = {
            use std::os::unix::fs::MetadataExt;
            std::fs::metadata(&path).ok().map(|md| (md.dev(), md.ino()))
        };
        let self_replace =
            target_inode.is_some() && target_inode == self.config.dev_inode(old_guid);

        if !self_replace && metadata_mode != MetadataMode::TailAll {
            let target_role = match role {
                MemberRole::Data => crate::storage::preflight::TargetRole::DataReplace,
                MemberRole::Parity => crate::storage::preflight::TargetRole::Parity,
            };
            let pf_opts = crate::storage::preflight::PreflightOpts {
                off_array: metadata_mode == MetadataMode::OffArray,
                ..Default::default()
            };
            crate::storage::preflight::preflight_check_target(&path, target_role, pf_opts)
                .map_err(|e| format!("{e:#}"))?;
        }

        let dev = if self_replace {
            UringDev::open_unlocked(&path, self.reactor.clone())
        } else {
            UringDev::open(&path, self.reactor.clone())
        }
        .map_err(|e| format!("{e:#}"))?;
        let spare_guid =
            crate::storage::member_format::generate_guid().map_err(|e| format!("{e:#}"))?;
        let spare_path = path.display().to_string();
        let job = ReplaceJob::new(
            self,
            disk,
            resolved,
            spare_guid,
            dev,
            path,
            spare_path,
            self_replace,
        )?;
        job.validate()?;
        Ok(job)
    }

    fn on_reattach(
        self: &Rc<Self>,
        disk: String,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        if self.read_only {
            reply(Err(
                "array is mounted read-only; `reattach` is disabled".into()
            ));
            return;
        }
        if self.recovery.running() {
            reply(Err("array is recovering".into()));
            return;
        }
        if !self.rebuild.try_begin() {
            reply(Err("a replace/rebuild is already running".into()));
            return;
        }
        match self
            .recorded_dev_path(&disk)
            .and_then(|path| self.prepare_replace_job(disk, path))
        {
            Ok(job) => {
                let state = Rc::clone(self);
                self.spawn(async move {
                    job.run(reply).await;
                    state.broadcast_job_finished_snapshot();
                });
            }
            Err(e) => {
                self.rebuild.abort();
                reply(Err(e));
            }
        }
    }

    fn start_resumed_rebuild(self: &Rc<Self>, plan: PendingResumeRebuild) {
        if self.read_only || self.shutdown_flag.get() {
            return;
        }
        if !self.rebuild.try_begin() {
            log::warn!(
                "skipping boot resume rebuild for {}: another rebuild is already running",
                plan.member_name
            );
            return;
        }
        let dev = match UringDev::open(&plan.spare_path, self.reactor.clone()) {
            Ok(d) => d,
            Err(e) => {
                self.rebuild.abort();
                log::error!(
                    "could not open resumed rebuild spare {} for {}: {e:#}",
                    plan.spare_path.display(),
                    plan.member_name
                );
                return;
            }
        };
        let job = match ReplaceJob::new_resumed(self, &plan, dev) {
            Ok(j) => j,
            Err(e) => {
                self.rebuild.abort();
                log::error!(
                    "could not initialize resumed rebuild for {}: {e}",
                    plan.member_name
                );
                return;
            }
        };
        if let Err(e) = job.validate() {
            self.rebuild.abort();
            log::warn!(
                "resumed rebuild validation rejected for {}: {e}",
                plan.member_name
            );
            return;
        }
        log::info!(
            "resuming checkpointed rebuild for {} from granule {} onto {}",
            plan.member_name,
            plan.cursor_granule,
            plan.spare_path.display()
        );
        let disk_name = plan.member_name;
        let state = Rc::clone(self);
        self.spawn(async move {
            job.run(move |res| {
                if let Err(e) = res {
                    log::error!("resumed rebuild of {disk_name} failed to start: {e}");
                }
            })
            .await;
            state.broadcast_job_finished_snapshot();
        });
    }

    fn recorded_dev_path(&self, disk: &str) -> Result<PathBuf, String> {
        let (_dref, guid, _role) = self.config.resolve(disk)?;
        self.config
            .dev_path(guid)
            .map(PathBuf::from)
            .ok_or_else(|| {
                format!(
                    "member '{disk}' has no recorded device path (it was assembled with a \
                     stand-in for the missing disk); use `replace` with an explicit device"
                )
            })
    }

    fn on_scrub(
        self: &Rc<Self>,
        verify_only: bool,
        done: mpsc::Sender<Result<OpKind, CoordRpcError>>,
    ) {
        if !verify_only && self.read_only {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is mounted read-only; `scrub` is disabled",
            )));
            return;
        }
        if self.recovery.running() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is recovering",
            )));
            return;
        }

        if verify_only {
            if self.scrub.running() {
                let _ = done.send(Err(CoordRpcError::err(
                    RpcErrorCode::AlreadyRunning,
                    "a scrub is already running",
                )));
                return;
            }
            if !self.verify.try_begin() {
                let _ = done.send(Err(CoordRpcError::err(
                    RpcErrorCode::AlreadyRunning,
                    "a verify sweep is already running",
                )));
                return;
            }
            if self
                .core
                .health()
                .iter()
                .any(|&(_, h)| h != DiskHealth::Healthy)
            {
                self.verify.abort();
                let _ = done.send(Err(CoordRpcError::err(
                    RpcErrorCode::InvalidState,
                    "verify requires a healthy array (rebuild first)",
                )));
                return;
            }
            let total = self.scrub_total_granules;
            self.verify.anchor_rate_start(0);
            self.verify
                .publish_snapshot(LiveJobSnapshot::Verify(empty_verify_report(total)));
            self.events
                .emit(Severity::Info, EventKind::JobStarted { op: OpKind::Verify });
            let _ = done.send(Ok(OpKind::Verify));

            let state = Rc::clone(self);
            self.spawn(async move {
                let events_mm = state.events.clone();
                let (report, error, aborted) = match run_verify(
                    &state.core,
                    &state.verify,
                    &state.shutdown_flag,
                    |granule| {
                        events_mm.emit(Severity::Warn, EventKind::VerifyMismatch { granule });
                    },
                )
                .await
                {
                    VerifyRunOutcome::Done(report) => {
                        log::info!("verify complete: {report:?}");
                        (report, None, false)
                    }
                    VerifyRunOutcome::Cancelled(last) => {
                        log::info!("verify cancelled");
                        let mut rep = last.unwrap_or_else(|| empty_verify_report(total));
                        rep.aborted = true;
                        (rep, None, true)
                    }
                    VerifyRunOutcome::Interrupted(last) => {
                        log::info!("verify interrupted by shutdown");
                        let mut rep = last.unwrap_or_else(|| empty_verify_report(total));
                        rep.aborted = true;
                        (rep, Some("verify interrupted by shutdown".into()), true)
                    }
                    VerifyRunOutcome::Failed(last, e) => {
                        log::error!("verify failed: {e}");
                        (
                            last.unwrap_or_else(|| empty_verify_report(total)),
                            Some(e.to_string()),
                            false,
                        )
                    }
                };
                let event_err = if aborted { None } else { error.clone() };
                state.verify.finish(Some(VerifySummary {
                    report,
                    duration_ms: state.verify.elapsed_ms(),
                    error,
                }));
                state.events.emit(
                    if event_err.is_some() {
                        Severity::Error
                    } else if aborted {
                        Severity::Warn
                    } else {
                        Severity::Info
                    },
                    EventKind::JobFinished {
                        op: OpKind::Verify,
                        error: event_err,
                        aborted,
                    },
                );
                state.broadcast_job_finished_snapshot();
            });
            return;
        }

        if self.verify.running() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::AlreadyRunning,
                "a verify sweep is already running",
            )));
            return;
        }
        if !self.scrub.try_begin() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::AlreadyRunning,
                "a scrub is already running",
            )));
            return;
        }
        if self
            .core
            .health()
            .iter()
            .any(|&(_, h)| h != DiskHealth::Healthy)
        {
            self.scrub.abort();
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "scrub requires a healthy array (rebuild first)",
            )));
            return;
        }
        let total = self.scrub_total_granules;
        self.scrub.anchor_rate_start(0);
        self.scrub
            .publish_snapshot(LiveJobSnapshot::Scrub(empty_scrub_report(total)));
        self.events
            .emit(Severity::Info, EventKind::JobStarted { op: OpKind::Scrub });
        let _ = done.send(Ok(OpKind::Scrub));

        let state = Rc::clone(self);
        self.spawn(async move {
            let events_rep = state.events.clone();
            let (report, error, aborted) =
                match run_scrub(&state.core, &state.scrub, &state.shutdown_flag, |granule| {
                    events_rep.emit(Severity::Warn, EventKind::ScrubRepaired { granule });
                })
                .await
                {
                    ScrubRunOutcome::Done(report) => {
                        log::info!("scrub complete: {report:?}");
                        (report, None, false)
                    }
                    ScrubRunOutcome::Cancelled(last) => {
                        log::info!("scrub cancelled");
                        let mut rep = last.unwrap_or_else(|| empty_scrub_report(total));
                        rep.aborted = true;
                        (rep, None, true)
                    }
                    ScrubRunOutcome::Interrupted(last) => {
                        log::info!("scrub interrupted by shutdown");
                        let mut rep = last.unwrap_or_else(|| empty_scrub_report(total));
                        rep.aborted = true;
                        (rep, Some("scrub interrupted by shutdown".into()), true)
                    }
                    ScrubRunOutcome::Failed(last, e) => {
                        log::error!("scrub failed: {e}");
                        (
                            last.unwrap_or_else(|| empty_scrub_report(total)),
                            Some(e.to_string()),
                            false,
                        )
                    }
                };
            let event_err = if aborted { None } else { error.clone() };
            state.scrub.finish(Some(ScrubSummary {
                report,
                duration_ms: state.scrub.elapsed_ms(),
                error,
            }));
            state.events.emit(
                if event_err.is_some() {
                    Severity::Error
                } else if aborted {
                    Severity::Warn
                } else {
                    Severity::Info
                },
                EventKind::JobFinished {
                    op: OpKind::Scrub,
                    error: event_err,
                    aborted,
                },
            );
            state.broadcast_job_finished_snapshot();
        });
    }

    fn on_job_control(
        &self,
        op: OpKind,
        action: JobAction,
        done: mpsc::Sender<Result<(), CoordRpcError>>,
    ) {
        let res = match op {
            OpKind::Recovery | OpKind::IdleClear => Err(CoordRpcError::err(
                RpcErrorCode::InvalidRequest,
                format!("{} cannot be paused or cancelled", op.name()),
            )),
            OpKind::Scrub => self.apply_job_control(op, action, &self.scrub),
            OpKind::Verify => self.apply_job_control(op, action, &self.verify),
            OpKind::Rebuild => self.apply_job_control(op, action, &self.rebuild),
        };
        let _ = done.send(res);
    }

    fn apply_job_control<O>(
        &self,
        op: OpKind,
        action: JobAction,
        job: &BackgroundJob<O>,
    ) -> Result<(), CoordRpcError> {
        if !job.running() {
            return Err(CoordRpcError::err(
                RpcErrorCode::NotFound,
                format!("no {} job is currently running", op.name()),
            ));
        }
        match action {
            JobAction::Pause => {
                if job.request_pause() {
                    self.events
                        .emit(Severity::Info, EventKind::JobPaused { op });
                    Ok(())
                } else {
                    Err(CoordRpcError::err(
                        RpcErrorCode::InvalidState,
                        format!("{} job is already paused or cancelling", op.name()),
                    ))
                }
            }
            JobAction::Resume => {
                if job.request_resume() {
                    self.events
                        .emit(Severity::Info, EventKind::JobResumed { op });
                    Ok(())
                } else {
                    Err(CoordRpcError::err(
                        RpcErrorCode::InvalidState,
                        format!("{} job is not paused", op.name()),
                    ))
                }
            }
            JobAction::Cancel => {
                if job.request_cancel() {
                    Ok(())
                } else {
                    Err(CoordRpcError::err(
                        RpcErrorCode::InvalidRequest,
                        format!("{} job is not cancellable", op.name()),
                    ))
                }
            }
        }
    }

    fn on_pool_rename(
        self: &Rc<Self>,
        new_name: String,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        if self.read_only {
            reply(Err(
                "array is mounted read-only; `pool rename` is disabled".into()
            ));
            return;
        }
        if self.recovery.running() {
            reply(Err("array is recovering".into()));
            return;
        }
        if let Err(e) = validate_safe_name(&new_name) {
            reply(Err(format!("{e:#}")));
            return;
        }
        let old_name = self.config.current().0.array_name;
        if old_name == new_name {
            reply(Ok(()));
            return;
        }
        let state = Rc::clone(self);
        self.spawn(async move {
            let new_name_commit = new_name.clone();
            let res = state
                .config
                .commit(|m| {
                    m.array_name = new_name_commit.clone();
                })
                .await;
            match res {
                Ok(seqno) => {
                    log::info!("renamed pool '{old_name}' -> '{new_name}' (config seqno {seqno})");
                    if let Some(ref base) = state.symlink_base_dir {
                        if let Err(e) = rotate_pool_symlinks(base, &old_name, &new_name) {
                            log::warn!(
                                "symlink rotation {} -> {} failed: {e:#}",
                                old_name,
                                new_name
                            );
                        } else {
                            let mut vdevs = state.attached_vdevs.borrow_mut();
                            for v in vdevs.iter_mut() {
                                if v.symlink_path.is_some() {
                                    v.symlink_path = Some(
                                        base.join(&new_name).join(&v.name).display().to_string(),
                                    );
                                }
                            }
                        }
                    }
                    let info = state.build_status_info();
                    state.events.broadcast_snapshot(&info);
                    reply(Ok(()));
                }
                Err(e) => reply(Err(e)),
            }
        });
    }

    fn on_disk_rename(
        self: &Rc<Self>,
        disk: String,
        new_name: String,
        reply: impl FnOnce(Result<(), String>) + 'static,
    ) {
        if self.read_only {
            reply(Err(
                "array is mounted read-only; `disk rename` is disabled".into()
            ));
            return;
        }
        if self.recovery.running() {
            reply(Err("array is recovering".into()));
            return;
        }
        if let Err(e) = validate_safe_name(&new_name) {
            reply(Err(format!("{e:#}")));
            return;
        }
        let (dref, guid, role) = match self.config.resolve(&disk) {
            Ok(r) => r,
            Err(e) => {
                reply(Err(e));
                return;
            }
        };
        let (doc, _) = self.config.current();
        if doc
            .members
            .iter()
            .any(|m| m.guid != guid && m.name == new_name)
        {
            reply(Err(format!("member name '{new_name}' is already in use")));
            return;
        }
        let old_name = doc
            .member(guid)
            .map(|m| m.name.clone())
            .unwrap_or_else(|| disk.clone());
        if old_name == new_name {
            reply(Ok(()));
            return;
        }
        let state = Rc::clone(self);
        self.spawn(async move {
            let new_name_commit = new_name.clone();
            let res = state
                .config
                .commit(|m| {
                    if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == guid) {
                        mm.name = new_name_commit.clone();
                    }
                })
                .await;
            match res {
                Ok(seqno) => {
                    log::info!("renamed disk '{old_name}' -> '{new_name}' (config seqno {seqno})");
                    let pool_name = state.config.current().0.array_name;
                    if role == MemberRole::Data
                        && let DiskRef::Data(idx) = dref
                    {
                        let mut vdevs = state.attached_vdevs.borrow_mut();
                        if let Some(v) = vdevs.get_mut(idx as usize) {
                            v.name = new_name.clone();
                            if let Some(ref base) = state.symlink_base_dir {
                                match ensure_member_symlink(
                                    base,
                                    &pool_name,
                                    &new_name,
                                    Path::new(&v.bdev_path),
                                ) {
                                    Ok(new_link) => {
                                        v.symlink_path = Some(new_link.display().to_string());
                                        if let Err(e) =
                                            remove_member_symlink(base, &pool_name, &old_name)
                                        {
                                            log::warn!(
                                                "remove old symlink {old_name} failed: {e:#}"
                                            );
                                        }
                                    }
                                    Err(e) => {
                                        log::warn!(
                                            "update member symlink {old_name} -> {new_name} failed: {e:#}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                    let info = state.build_status_info();
                    state.events.broadcast_snapshot(&info);
                    reply(Ok(()));
                }
                Err(e) => reply(Err(e)),
            }
        });
    }

    fn on_plan(&self, action: PlanAction, done: mpsc::Sender<Result<ActionPlan, CoordRpcError>>) {
        if self.read_only {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is mounted read-only; mutations are disabled",
            )));
            return;
        }
        if self.recovery.running() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is recovering",
            )));
            return;
        }
        if !action.is_online() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidRequest,
                "offline/host Ring-3 actions cannot be planned on pool.sock",
            )));
            return;
        }

        let (doc, seqno) = self.config.current();
        let target_disk_spec = match &action {
            PlanAction::DiskFail { disk }
            | PlanAction::DiskReplace { disk, .. }
            | PlanAction::DiskReattach { disk }
            | PlanAction::DiskRename { disk, .. } => Some(disk.as_str()),
            _ => None,
        };

        let target_member = if let Some(spec) = target_disk_spec {
            match self.config.resolve(spec) {
                Ok((_dref, guid, role)) => {
                    let name = doc
                        .member(guid)
                        .map(|m| m.name.clone())
                        .unwrap_or_else(|| spec.to_string());
                    let rec_path = self.config.dev_path(guid).map(PathBuf::from);
                    if let PlanAction::DiskRename { ref new_name, .. } = action
                        && doc
                            .members
                            .iter()
                            .any(|m| m.guid != guid && m.name == *new_name)
                    {
                        let _ = done.send(Err(CoordRpcError::err(
                            RpcErrorCode::InvalidRequest,
                            format!("member name '{new_name}' is already in use"),
                        )));
                        return;
                    }
                    Some((name, role, rec_path))
                }
                Err(e) => {
                    let _ = done.send(Err(CoordRpcError::err(RpcErrorCode::NotFound, e)));
                    return;
                }
            }
        } else {
            None
        };

        let health = self.core.health();
        let healthy_parity_count = health
            .iter()
            .filter(|&&(d, h)| matches!(d, DiskRef::Parity(_)) && h == DiskHealth::Healthy)
            .count() as u32;
        let degraded_member_count = health
            .iter()
            .filter(|&&(_, h)| h != DiskHealth::Healthy)
            .count() as u32;

        let ctx = OnlinePoolContext {
            pool_name: &doc.array_name,
            pool_guid: doc.array_guid,
            config_seqno: seqno,
            parity_cover: self.parity_cover,
            healthy_parity_count,
            degraded_member_count,
            target_member,
        };

        let derived = match derive_online_plan(&action, &ctx) {
            Ok(d) => d,
            Err(e) => {
                let _ = done.send(Err(CoordRpcError::err(RpcErrorCode::InvalidRequest, e)));
                return;
            }
        };

        let plan = self
            .plan_cache
            .borrow_mut()
            .insert(action, derived, seqno, Instant::now());
        let _ = done.send(Ok(plan));
    }

    fn on_execute(
        self: &Rc<Self>,
        plan_token: String,
        confirm: ConfirmFlags,
        done: mpsc::Sender<Result<ExecuteOutcome, CoordRpcError>>,
    ) {
        if self.read_only {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is mounted read-only; mutations are disabled",
            )));
            return;
        }
        if self.recovery.running() {
            let _ = done.send(Err(CoordRpcError::err(
                RpcErrorCode::InvalidState,
                "array is recovering",
            )));
            return;
        }

        let target_paths = {
            let cache = self.plan_cache.borrow();
            match cache.peek(&plan_token) {
                Some(entry) => entry.target_paths.clone(),
                None => {
                    let _ = done.send(Err(CoordRpcError::err(
                        RpcErrorCode::NotFound,
                        "unknown or already-consumed plan_token",
                    )));
                    return;
                }
            }
        };

        let (_doc, seqno) = self.config.current();
        let (_probed, current_fp) = fingerprint_paths(&target_paths, seqno, Some(self.array_guid));

        let pending = match self.plan_cache.borrow_mut().validate_and_take(
            &plan_token,
            &current_fp,
            &confirm,
            Instant::now(),
        ) {
            Ok(p) => p,
            Err(PlanValidationError::NotFound) => {
                let _ = done.send(Err(CoordRpcError::err(
                    RpcErrorCode::NotFound,
                    "unknown or already-consumed plan_token",
                )));
                return;
            }
            Err(PlanValidationError::Conflict(reason)) => {
                let _ = done.send(Err(CoordRpcError::Conflict(reason)));
                return;
            }
            Err(PlanValidationError::MissingConfirmation(msg)) => {
                let _ = done.send(Err(CoordRpcError::err(RpcErrorCode::InvalidRequest, msg)));
                return;
            }
        };

        match pending.action {
            PlanAction::PoolRename { new_name } => {
                self.on_pool_rename(new_name, move |res| {
                    let _ = done.send(
                        res.map(|()| ExecuteOutcome::Ok)
                            .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
            PlanAction::DiskRename { disk, new_name } => {
                self.on_disk_rename(disk, new_name, move |res| {
                    let _ = done.send(
                        res.map(|()| ExecuteOutcome::Ok)
                            .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
            PlanAction::DiskFail { disk } => {
                self.on_fail(disk, move |res| {
                    let _ = done.send(
                        res.map(|()| ExecuteOutcome::Ok)
                            .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
            PlanAction::DiskReplace { disk, new_dev } => {
                self.on_replace(disk, PathBuf::from(new_dev), move |res| {
                    let _ = done.send(
                        res.map(|()| ExecuteOutcome::Accepted {
                            job: Some(OpKind::Rebuild),
                        })
                        .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
            PlanAction::DiskReattach { disk } => {
                self.on_reattach(disk, move |res| {
                    let _ = done.send(
                        res.map(|()| ExecuteOutcome::Accepted {
                            job: Some(OpKind::Rebuild),
                        })
                        .map_err(|e| CoordRpcError::err(RpcErrorCode::InvalidState, e)),
                    );
                });
            }
            _ => {
                let _ = done.send(Err(CoordRpcError::err(
                    RpcErrorCode::InvalidRequest,
                    "offline Ring-3 plan cannot execute on pool.sock",
                )));
            }
        }
    }

    fn on_tick(&self, now_ms: u64) {
        // 1. Advance active background job rate windows (works in read-only too).
        self.recovery.tick_rate();
        self.rebuild.tick_rate();
        self.scrub.tick_rate();
        self.verify.tick_rate();

        // 2. Sample rolling rates, OS latency deltas, and emit MetricsTick /
        //    periodic Snapshots to due subscribers.
        self.sample_telemetry_and_fanout(now_ms);

        // 3. Detect state, intent-degraded, and live mount transitions.
        self.check_state_transition();
        self.check_intent_degraded_transitions();
        self.check_mount_transitions();

        if self.read_only {
            return;
        }

        // 4. Health -> config reconciliation runs on EVERY tick (recovery included).
        self.reconcile_failed_members();
        if self.recovery.running() || self.clean_flag_only {
            return;
        }

        // 5. Dwell-based lazy intent clearing (throttled to >= 1s cadence even
        //    when subscribers run the ticker at 250-500ms).
        if now_ms.saturating_sub(self.last_idle_clear_tick_ms.get()) < IDLE_CLEAR_CADENCE_MS {
            return;
        }
        self.last_idle_clear_tick_ms.set(now_ms);
        if !self.idle_clear.try_begin() {
            return;
        }
        let core = self.core.clone();
        let idle_clear = self.idle_clear.clone();
        let events = self.events.clone();
        self.spawn(async move {
            let (cleared_regions, error) = match core.clear_idle(now_ms, DWELL_MS).await {
                Ok(0) => (0, None),
                Ok(n) => {
                    log::debug!("cleared {n} idle intent region(s)");
                    (n, None)
                }
                Err(e) => {
                    log::warn!("clear_idle failed: {e}");
                    let msg = e.to_string();
                    events.emit(
                        Severity::Warn,
                        EventKind::IdleClearFailed { error: msg.clone() },
                    );
                    (0, Some(msg))
                }
            };
            idle_clear.finish(Some(IdleClearSummary {
                cleared_regions,
                duration_ms: idle_clear.elapsed_ms(),
                error,
            }));
        });
    }

    fn sample_telemetry_and_fanout(&self, now_ms: u64) {
        let now = Instant::now();
        let curr_stats = self.core.stats();
        let curr_metrics_vec = self.core.disk_metrics();
        let curr_metrics_map: BTreeMap<DiskRef, DiskMetrics> =
            curr_metrics_vec.iter().copied().collect();

        let telem_map = self.dev_telemetry.borrow();
        let mut curr_hists_map: BTreeMap<DiskRef, DevIoClassHist> = BTreeMap::new();
        for (&dref, cell) in telem_map.iter() {
            curr_hists_map.insert(dref, cell.get().hists);
        }

        let attached = self.attached_vdevs.borrow();
        let curr_vdev_read: Vec<LatencyHist> = attached
            .iter()
            .map(|v| v.guest_telemetry.read_snapshot())
            .collect();
        let curr_vdev_write: Vec<LatencyHist> = attached
            .iter()
            .map(|v| v.guest_telemetry.write_snapshot())
            .collect();
        let curr_vdev_combined: Vec<LatencyHist> = attached
            .iter()
            .map(|v| v.guest_telemetry.combined_snapshot())
            .collect();

        let (dt_ms, prev_stats, prev_metrics, prev_hists, prev_vr, prev_vw, prev_vc) = {
            let prev = self.prev_tick.borrow();
            (
                now_ms.saturating_sub(prev.at_ms),
                prev.stats,
                prev.disk_metrics.clone(),
                prev.disk_hists.clone(),
                prev.vdev_read_hists.clone(),
                prev.vdev_write_hists.clone(),
                prev.vdev_combined_hists.clone(),
            )
        };

        let mut delta_dev_lat = LatencyHist::default();
        let mut new_disk_os: BTreeMap<DiskRef, DiskOsSnapshot> = BTreeMap::new();
        for (&dref, &cm) in &curr_metrics_map {
            let pm = prev_metrics.get(&dref).copied().unwrap_or_default();
            let ch = curr_hists_map.get(&dref).copied().unwrap_or_default();
            let ph = prev_hists.get(&dref).copied().unwrap_or_default();
            let err_age = telem_map
                .get(&dref)
                .and_then(|c| c.get().last_error_age_ms(now));
            let snap = compute_disk_os_snapshot(&pm, &cm, &ph, &ch, dt_ms, err_age);
            delta_dev_lat.merge_in_place(
                &ch.dev_combined_hist()
                    .saturating_sub(&ph.dev_combined_hist()),
            );
            new_disk_os.insert(dref, snap);
        }

        let mut delta_guest_lat = LatencyHist::default();
        let mut new_vdev_rates: Vec<DiskLiveRates> = Vec::with_capacity(attached.len());
        for i in 0..attached.len() {
            let dref = DiskRef::Data(i as u32);
            let pm = prev_metrics.get(&dref).copied().unwrap_or_default();
            let cm = curr_metrics_map.get(&dref).copied().unwrap_or_default();
            let pr = prev_vr.get(i).copied().unwrap_or_default();
            let cr = curr_vdev_read.get(i).copied().unwrap_or_default();
            let pw = prev_vw.get(i).copied().unwrap_or_default();
            let cw = curr_vdev_write.get(i).copied().unwrap_or_default();
            let pc = prev_vc.get(i).copied().unwrap_or_default();
            let cc = curr_vdev_combined.get(i).copied().unwrap_or_default();
            delta_guest_lat.merge_in_place(&cc.saturating_sub(&pc));
            new_vdev_rates.push(compute_guest_rates(&pm, &cm, &pr, &cr, &pw, &cw, dt_ms));
        }
        drop(attached);

        let totals = compute_array_totals(
            &prev_stats,
            &curr_stats,
            dt_ms,
            (!delta_guest_lat.is_empty()).then_some(&delta_guest_lat),
            (!delta_dev_lat.is_empty()).then_some(&delta_dev_lat),
        );

        // Update cached telemetry snapshots.
        self.latest_array_totals.set(totals);
        *self.latest_disk_os.borrow_mut() = new_disk_os.clone();
        *self.latest_vdev_rates.borrow_mut() = new_vdev_rates.clone();
        *self.prev_tick.borrow_mut() = TickTelemetryPrev {
            at_ms: now_ms,
            stats: curr_stats,
            disk_metrics: curr_metrics_map.clone(),
            disk_hists: curr_hists_map,
            vdev_read_hists: curr_vdev_read,
            vdev_write_hists: curr_vdev_write,
            vdev_combined_hists: curr_vdev_combined,
        };

        // Build compact MetricsTick and fan out to due subscribers.
        if !self.events.subscribers.borrow().is_empty() {
            let (_doc, seqno) = self.config.current();
            let members = self.config.member_statuses();
            let disks: Vec<DiskTickSample> = members
                .iter()
                .enumerate()
                .map(|(idx, m)| {
                    let mm = curr_metrics_map.get(&m.dref).copied().unwrap_or_default();
                    let os = new_disk_os.get(&m.dref).copied().unwrap_or_default();
                    DiskTickSample {
                        member_idx: idx as u16,
                        inflight: mm.inflight,
                        rates: os.rates,
                        intent_writes_per_sec: os.intent_writes_per_sec,
                        intent_p99_us: os.intent_p99_us,
                        read_errors: mm.read_errors,
                        write_errors: mm.write_errors,
                        intent_errors: mm.intent_errors,
                    }
                })
                .collect();
            let vdevs: Vec<VdevTickSample> = new_vdev_rates
                .iter()
                .enumerate()
                .map(|(idx, &guest_rates)| VdevTickSample {
                    vdev_idx: idx as u16,
                    guest_rates,
                })
                .collect();
            let tick = MetricsTick {
                uptime_ms: self.started_at.elapsed().as_millis() as u64,
                config_seqno: seqno,
                dirty_regions: self.core.dirty_region_union().count_ones(),
                array_totals: totals,
                disks,
                vdevs,
                ops: self.active_ops(),
            };
            self.events
                .fanout_tick(now_ms, &tick, || self.build_status_info());
        }
    }

    fn check_intent_degraded_transitions(&self) {
        let (doc, _) = self.config.current();
        let parity_names: Vec<String> = doc
            .members_of(MemberRole::Parity)
            .map(|m| m.name.clone())
            .collect();
        let mut prev = self.last_intent_degraded.borrow_mut();
        if prev.len() != parity_names.len() {
            prev.resize(parity_names.len(), false);
        }
        let mut changed = false;
        for (j, name) in parity_names.iter().enumerate() {
            let now_deg = self.core.parity_intent_degraded(j);
            if now_deg && !prev[j] {
                changed = true;
                self.events.emit(
                    Severity::Error,
                    EventKind::IntentDegraded {
                        disk: name.clone(),
                        detail:
                            "off-array intent log IO error; crash recovery will require full resync"
                                .into(),
                    },
                );
            }
            prev[j] = now_deg;
        }
        drop(prev);
        if changed {
            let info = self.build_status_info();
            self.events.broadcast_snapshot(&info);
        }
    }

    fn check_mount_transitions(&self) {
        let attached = self.attached_vdevs.borrow();
        if attached.is_empty() {
            return;
        }
        let mut last = self.last_vdev_mounts.borrow_mut();
        if last.len() != attached.len() {
            last.resize_with(attached.len(), Vec::new);
        }
        let mut changed = false;
        for (i, v) in attached.iter().enumerate() {
            let cur = live_mounts_for_bdev(&v.bdev_path);
            if cur != last[i] {
                changed = true;
                last[i] = cur.clone();
                self.events.emit(
                    Severity::Info,
                    EventKind::MountChanged {
                        vdev: v.name.clone(),
                        mounts: cur,
                    },
                );
            }
        }
        drop(last);
        drop(attached);
        if changed {
            let info = self.build_status_info();
            self.events.broadcast_snapshot(&info);
        }
    }

    fn reconcile_failed_members(&self) {
        if self.config.commit_in_flight() {
            return;
        }
        let health = self.core.health();
        let disk_metrics = self.core.disk_metrics();
        let stale: Vec<(Guid, String, Option<String>)> = self
            .config
            .member_statuses()
            .into_iter()
            .filter(|m| {
                m.state == MemberState::Ok
                    && health
                        .iter()
                        .any(|&(d, h)| d == m.dref && h == DiskHealth::Failed)
            })
            .map(|m| {
                let err_str = disk_metrics
                    .iter()
                    .find(|&&(d, _)| d == m.dref)
                    .and_then(|&(_, mm)| mm.last_error)
                    .map(|ce| format!("{ce:?}"));
                (m.guid, m.name, err_str)
            })
            .collect();
        if stale.is_empty() {
            return;
        }
        for (g, name, err_str) in &stale {
            self.config.drop_from_fanout(*g);
            let mut reasons = self.failure_reasons.borrow_mut();
            if !reasons.contains_key(g) {
                reasons.insert(*g, FailureReason::IoError);
                drop(reasons);
                self.events.emit(
                    Severity::Error,
                    EventKind::DiskFailed {
                        disk: name.clone(),
                        reason: FailureReason::IoError,
                        error: err_str.clone(),
                    },
                );
            }
        }
        let stale_guids: Vec<Guid> = stale.into_iter().map(|(g, _, _)| g).collect();
        let config = self.config.clone();
        let events = self.events.clone();
        self.spawn(async move {
            let (doc, _) = config.current();
            let stale: Vec<Guid> = stale_guids
                .into_iter()
                .filter(|g| {
                    doc.members
                        .iter()
                        .any(|m| m.guid == *g && m.state == MemberState::Ok)
                })
                .collect();
            if stale.is_empty() {
                return;
            }
            let named: Vec<String> = doc
                .members
                .iter()
                .filter(|m| stale.contains(&m.guid))
                .map(|m| m.name.clone())
                .collect();
            let res = config
                .commit(|m| {
                    for g in &stale {
                        if let Some(mm) = m.members.iter_mut().find(|mm| mm.guid == *g) {
                            mm.state = MemberState::Failed;
                        }
                    }
                })
                .await;
            match res {
                Ok(seqno) => {
                    log::warn!(
                        "persisted runtime failure of member(s) {named:?} to the config \
                         (seqno {seqno})"
                    );
                    for disk in named {
                        events.emit(Severity::Info, EventKind::FailurePersisted { disk, seqno });
                    }
                }
                Err(e) => log::warn!(
                    "could not persist runtime failure of member(s) {named:?}: {e} \
                     (retrying on the next tick)"
                ),
            }
        });
    }
}

// ---- Coordinator Main Loop -------------------------------------------------

fn run(
    devices: Vec<PathBuf>,
    opts: StartOptions,
    handle: CoordHandle,
    assembled_tx: mpsc::Sender<Result<AssembledInfo, String>>,
    ready_tx: mpsc::Sender<Result<RecoveryOutcome, String>>,
) -> Result<()> {
    let reactor = UringReactor::new(256)?;
    let mut doorbell_buf = Box::new(0u64);
    let exe = Rc::new(smol::LocalExecutor::new());

    let boot = assemble_core(&devices, &opts, &reactor, &exe)?;
    let meta = boot.info.meta.clone();
    let seqno = boot.info.seqno;
    let boot_id = boot.info.boot_id;
    let array_guid = meta.array_guid;
    let vdev_sizes = boot.info.vdev_sizes.clone();
    let read_only = boot.read_only;
    let read_only_was_clean = boot.read_only_was_clean;
    let n_parity = meta.members_of(MemberRole::Parity).count();
    let granule_size = boot.core.layout().granule_size();
    let region_size = boot.core.layout().region_size();
    let resume_rebuild = boot.resume_rebuild;

    let _ = assembled_tx.send(Ok(boot.info));

    let dev_telemetry = Rc::new(RefCell::new(boot.dev_telemetry));
    let config = Rc::new(ConfigManager::new(
        boot.mirror,
        meta,
        seqno,
        boot.fanout,
        boot.dev_paths,
        boot.meta_paths,
        boot.dev_inodes,
        boot.config_redundancy_warning,
        boot.offarray_meta_dir.clone(),
    ));
    config.set_offarray_intent_inodes(boot.offarray_intent_inodes);
    config.attach_telemetry(dev_telemetry.clone());

    let started_at = Instant::now();
    let ticker_ctrl = TickerControl::new(TICK_IDLE_MS);
    let events = Rc::new(EventBus::new(boot_id, started_at, ticker_ctrl.clone()));

    let initial_metrics: BTreeMap<DiskRef, DiskMetrics> =
        boot.core.disk_metrics().into_iter().collect();
    let initial_hists: BTreeMap<DiskRef, DevIoClassHist> = dev_telemetry
        .borrow()
        .iter()
        .map(|(&d, c)| (d, c.get().hists))
        .collect();
    let initial_prev_tick = TickTelemetryPrev {
        at_ms: 0,
        stats: boot.core.stats(),
        disk_metrics: initial_metrics,
        disk_hists: initial_hists,
        vdev_read_hists: Vec::new(),
        vdev_write_hists: Vec::new(),
        vdev_combined_hists: Vec::new(),
    };

    let checkpoint_bytes = opts
        .rebuild_checkpoint_bytes
        .unwrap_or(DEFAULT_REBUILD_CHECKPOINT_BYTES)
        .max(granule_size);
    let checkpoint_interval = Duration::from_secs(
        opts.rebuild_checkpoint_interval_secs
            .unwrap_or(DEFAULT_REBUILD_CHECKPOINT_INTERVAL_SECS)
            .max(1),
    );

    let state = Rc::new(CoordState {
        core: boot.core.clone(),
        exe: exe.clone(),
        reactor: reactor.clone(),
        inflight: Rc::new(Cell::new(0usize)),
        config,
        rebuild: Rc::new(BackgroundJob::new(granule_size, true)),
        scrub: Rc::new(BackgroundJob::new(granule_size, true)),
        verify: Rc::new(BackgroundJob::new(granule_size, true)),
        recovery: Rc::new(BackgroundJob::new_running(
            LiveJobSnapshot::Recovery(RecoveryReport {
                progress: Progress {
                    kind: OpKind::Recovery,
                    unit: OpUnit::Regions,
                    cursor: 0,
                    total: 0,
                    done: false,
                },
                granules_rewritten: 0,
                unrecoverable_granules: 0,
                was_clean: false,
            }),
            region_size,
            false,
        )),
        idle_clear: Rc::new(BackgroundJob::new(region_size, false)),
        events,
        dev_telemetry,
        failure_reasons: Rc::new(RefCell::new(boot.failure_reasons)),
        shutdown_flag: Rc::new(Cell::new(false)),
        attached_vdevs: RefCell::new(Vec::new()),
        last_vdev_mounts: RefCell::new(Vec::new()),
        user_recovery_unavailable: Cell::new(false),
        last_array_state: Cell::new(ArrayState::Recovering),
        last_intent_degraded: RefCell::new(vec![false; n_parity]),
        prev_tick: RefCell::new(initial_prev_tick),
        latest_array_totals: Cell::new(ArrayLiveTotals::default()),
        latest_disk_os: RefCell::new(BTreeMap::new()),
        latest_vdev_rates: RefCell::new(Vec::new()),
        last_idle_clear_tick_ms: Cell::new(0),
        plan_cache: RefCell::new(PlanCache::new()),
        vdev_sizes,
        iparams: boot.iparams,
        array_guid,
        boot_id,
        started_at,
        parity_cover: boot.parity_cover,
        scrub_total_granules: boot.scrub_total_granules,
        read_only,
        offarray_meta_dir: boot.offarray_meta_dir,
        clean_flag_only: boot.clean_flag_only,
        offarray_policy: boot.offarray_policy,
        symlink_base_dir: opts.symlink_base_dir,
        rebuild_checkpoint_bytes: checkpoint_bytes,
        rebuild_checkpoint_interval: checkpoint_interval,
    });
    let mut shutting_down = false;

    reactor.arm_doorbell(
        handle.doorbell_raw(),
        &mut *doorbell_buf as *mut u64 as *mut u8,
    )?;

    // Recovery driver.
    if read_only {
        let report = RecoveryReport {
            progress: Progress {
                kind: OpKind::Recovery,
                unit: OpUnit::Regions,
                cursor: 0,
                total: 0,
                done: true,
            },
            granules_rewritten: 0,
            unrecoverable_granules: 0,
            was_clean: read_only_was_clean,
        };
        state.recovery.finish(Some(RecoverySummary {
            report,
            duration_ms: state.recovery.elapsed_ms(),
            error: None,
        }));
        state.broadcast_job_finished_snapshot();
        let _ = ready_tx.send(Ok(RecoveryOutcome {
            recovered_regions: 0,
            was_clean: read_only_was_clean,
        }));
    } else {
        let st = Rc::clone(&state);
        let ready_tx = ready_tx.clone();
        state.spawn(async move {
            st.events.emit(
                Severity::Info,
                EventKind::JobStarted {
                    op: OpKind::Recovery,
                },
            );
            match run_recovery(&st.core, &st.recovery, &st.shutdown_flag).await {
                Ok(Some(r)) => {
                    log::info!(
                        "recovery: clean={} regions={} granules={}",
                        r.was_clean,
                        r.progress.total,
                        r.granules_rewritten
                    );
                    let outcome = RecoveryOutcome {
                        recovered_regions: r.progress.total,
                        was_clean: r.was_clean,
                    };
                    st.recovery.finish(Some(RecoverySummary {
                        report: r,
                        duration_ms: st.recovery.elapsed_ms(),
                        error: None,
                    }));
                    st.events.emit(
                        Severity::Info,
                        EventKind::JobFinished {
                            op: OpKind::Recovery,
                            error: None,
                            aborted: false,
                        },
                    );
                    st.broadcast_job_finished_snapshot();
                    if let Some(plan) = resume_rebuild {
                        st.start_resumed_rebuild(plan);
                    }
                    let _ = ready_tx.send(Ok(outcome));
                }
                Ok(None) => {
                    log::info!("recovery interrupted by shutdown; resumes on the next start");
                    st.events.emit(
                        Severity::Warn,
                        EventKind::JobFinished {
                            op: OpKind::Recovery,
                            error: None,
                            aborted: true,
                        },
                    );
                    let _ = ready_tx.send(Err("shut down during recovery".into()));
                }
                Err(e) => {
                    let msg = format!("recovery failed: {e}");
                    log::error!("{msg}");
                    st.events.emit(
                        Severity::Error,
                        EventKind::JobFinished {
                            op: OpKind::Recovery,
                            error: Some(msg.clone()),
                            aborted: false,
                        },
                    );
                    let _ = ready_tx.send(Err(msg));
                }
            }
        });
    }

    // Adaptive ticker thread: `1000 ms` idle, stepping up to `500 ms` (or
    // clamped `>= 250 ms`) when subscribers are active and dropping back
    // immediately on disconnect or shutdown.
    let ticker_join = {
        let handle = handle.clone();
        let ctrl = ticker_ctrl.clone();
        let epoch = started_at;
        std::thread::Builder::new()
            .name("ferraid-tick".into())
            .spawn(move || {
                let mut guard = ctrl.state.lock().unwrap();
                while !guard.stop {
                    let wait = Duration::from_millis(guard.interval_ms.max(TICK_MIN_SUB_MS));
                    let (g, timeout) = ctrl.cv.wait_timeout(guard, wait).unwrap();
                    guard = g;
                    if guard.stop {
                        break;
                    }
                    if timeout.timed_out() {
                        drop(guard);
                        handle.send(CoordMsg::Tick {
                            now_ms: epoch.elapsed().as_millis() as u64,
                        });
                        guard = ctrl.state.lock().unwrap();
                    }
                }
            })
            .context("spawn ticker thread")?
    };

    loop {
        let msgs: Vec<CoordMsg> = handle.take_all();
        for msg in msgs {
            state.handle(msg, &mut shutting_down);
        }

        while exe.try_tick() {}

        if shutting_down && state.inflight.get() == 0 && !reactor.has_inflight() {
            log::info!("coordinator shutting down");
            ticker_ctrl.stop();
            let _ = ticker_join.join();
            return Ok(());
        }

        if reactor.submit_and_drain()? {
            reactor.arm_doorbell(
                handle.doorbell_raw(),
                &mut *doorbell_buf as *mut u64 as *mut u8,
            )?;
        }
    }
}

fn empty_scrub_report(total: u64) -> ScrubReport {
    ScrubReport {
        progress: Progress {
            kind: OpKind::Scrub,
            unit: OpUnit::Granules,
            cursor: 0,
            total,
            done: false,
        },
        clean: 0,
        repaired_parity: 0,
        repairs: Default::default(),
        aborted: false,
    }
}

fn empty_verify_report(total: u64) -> VerifyReport {
    VerifyReport {
        progress: Progress {
            kind: OpKind::Verify,
            unit: OpUnit::Granules,
            cursor: 0,
            total,
            done: false,
        },
        clean_granules: 0,
        mismatched_granules: 0,
        mismatches: Default::default(),
        aborted: false,
    }
}

async fn handle_io(core: &Core, vdev: usize, op: VdevOp) -> (i32, Option<AlignedBuf>) {
    match op {
        VdevOp::Read { off, len } => {
            let mut buf = AlignedBuf::new(len as usize);
            match core.read(vdev, off, &mut buf).await {
                Ok(()) => (len as i32, Some(buf)),
                Err(e) => {
                    log::warn!("read vdev {vdev} off {off}: {e}");
                    (err_to_result(&e), None)
                }
            }
        }
        VdevOp::Write { off, data } => {
            let result = match core.write(vdev, off, &data).await {
                Ok(()) => data.len() as i32,
                Err(e) => {
                    log::warn!("write vdev {vdev} off {off}: {e}");
                    err_to_result(&e)
                }
            };
            (result, Some(data))
        }
        VdevOp::Flush => match core.flush(vdev).await {
            Ok(()) => (0, None),
            Err(e) => {
                log::warn!("flush vdev {vdev}: {e}");
                (err_to_result(&e), None)
            }
        },
    }
}

async fn run_recovery<O>(
    core: &Core,
    job: &BackgroundJob<O>,
    shutdown: &Cell<bool>,
) -> Result<Option<RecoveryReport>, ArrayError> {
    let plan = core.recover_step(0).await?;
    job.publish_snapshot(LiveJobSnapshot::Recovery(plan));
    if plan.progress.done {
        return Ok(Some(plan));
    }
    loop {
        if shutdown.get() {
            return Ok(None);
        }
        let r = core.recover_step(1).await?;
        job.publish_snapshot(LiveJobSnapshot::Recovery(r));
        if r.progress.done {
            return Ok(Some(r));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{self, File, OpenOptions};
    use std::os::unix::fs::{FileExt, symlink};
    use std::os::unix::io::{FromRawFd, OwnedFd};
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    use ferraid_core::config_store::ConfigMirror;
    use ferraid_core::file_dev::FileDev;
    use ferraid_core::meta::{
        ARRAY_META_FORMAT_V2, ArrayMeta, DataDiskIdentity, MemberMeta, ParityScheme,
    };
    use ferraid_core::meta_region::{
        FERRAID_META_TYPE_GUID_BYTES, FERRAID_PARITY_TYPE_GUID_BYTES, PARITY_META_TAIL_BYTES,
        probe_anchor,
    };
    use ferraid_proto::rpc::ConflictReason;
    use ferraid_proto::telemetry::IoClass;

    use crate::storage::gpt::{
        generate_gpt_uuid, plan_fresh_data_gpt, plan_parity_tail_gpt, read_gpt, write_gpt_layout,
    };
    use crate::storage::host_config::{
        CLEAN_STATE_FILENAME, CleanState, PosixHostConfigStore, read_clean_state,
        read_verified_config_file,
    };
    use crate::storage::member_format::{
        format_parity_intent, generate_guid, intent_params_with_epoch, offarray_intent_path,
        open_parity_intent, parity_meta_geometry, write_member_anchor_v2,
    };

    struct TmpDir {
        path: PathBuf,
    }

    impl TmpDir {
        fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let id = N.fetch_add(1, Ordering::Relaxed);
            let mut path = std::env::temp_dir();
            path.push(format!("ferraid_w3a_{}_{}_{tag}", std::process::id(), id));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn make_sparse(path: &Path, len: u64) {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .unwrap();
        f.set_len(len).unwrap();
    }

    fn send_io(handle: &CoordHandle, vdev: usize, op: VdevOp) -> IoReply {
        let bridge = QueueBridge::new().unwrap();
        handle.send(CoordMsg::Io {
            vdev,
            tag: 0,
            op,
            reply: bridge.clone(),
        });
        let mut counter = 0u64;
        let rc = unsafe {
            libc::read(
                bridge.eventfd_raw(),
                &mut counter as *mut u64 as *mut libc::c_void,
                8,
            )
        };
        assert_eq!(rc, 8, "QueueBridge eventfd read");
        bridge.drain().pop().expect("one IoReply")
    }

    fn write_vdev(handle: &CoordHandle, vdev: usize, off: u64, fill: u8, len: usize) -> i32 {
        let mut buf = AlignedBuf::new(len);
        buf.as_mut_slice().fill(fill);
        send_io(handle, vdev, VdevOp::Write { off, data: buf }).result
    }

    fn read_vdev(handle: &CoordHandle, vdev: usize, off: u64, len: u32) -> (i32, Option<Vec<u8>>) {
        let reply = send_io(handle, vdev, VdevOp::Read { off, len });
        (reply.result, reply.data.map(|b| b.as_slice().to_vec()))
    }

    fn flush_vdev(handle: &CoordHandle, vdev: usize) -> i32 {
        send_io(handle, vdev, VdevOp::Flush).result
    }

    fn stop_clean(boot: CoordinatorBoot) {
        boot.handle.settle().unwrap();
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();
    }

    fn stop_unclean(boot: CoordinatorBoot) {
        boot.handle.shutdown();
        boot.join.join().unwrap().unwrap();
    }

    fn wait_rebuild_done(handle: &CoordHandle) -> RebuildSummary {
        for _ in 0..400 {
            let st = handle.status().unwrap();
            if st.op(OpKind::Rebuild).is_none()
                && let Some(last) = st.last_rebuild
            {
                return last;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("rebuild did not finish in time");
    }

    fn wait_verify_done(handle: &CoordHandle) -> VerifySummary {
        for _ in 0..400 {
            let st = handle.status().unwrap();
            if st.op(OpKind::Verify).is_none()
                && let Some(last) = st.last_verify
            {
                return last;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("verify did not finish in time");
    }

    fn wait_scrub_done(handle: &CoordHandle) -> ScrubSummary {
        for _ in 0..400 {
            let st = handle.status().unwrap();
            if st.op(OpKind::Scrub).is_none()
                && let Some(last) = st.last_scrub
            {
                return last;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("scrub did not finish in time");
    }

    struct ParityMetaFixture {
        _dir: TmpDir,
        pools_dir: PathBuf,
        d0: PathBuf,
        d1: PathBuf,
        p0: PathBuf,
        array_guid: Guid,
        p1_start: u64,
        p1_len: u64,
        p2_start: u64,
        p2_len: u64,
        region_size: u64,
    }

    fn create_parity_meta_fixture(tag: &str, name: &str) -> ParityMetaFixture {
        let dir = TmpDir::new(tag);
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let p0 = dir.join("p0.img");
        let disk_len: u64 = 20 << 20;
        let lbs: u64 = 512;
        let granule: u64 = 4096;
        let region: u64 = 64 << 10;

        for p in [&d0, &d1, &p0] {
            make_sparse(p, disk_len);
        }

        let mut data_parts = Vec::new();
        for (i, path) in [&d0, &d1].iter().enumerate() {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(path)
                .unwrap();
            let specs = plan_fresh_data_gpt(
                disk_len,
                lbs,
                &format!("ferraid-data-{name}"),
                PARITY_META_TAIL_BYTES,
            )
            .unwrap();
            let dg = generate_gpt_uuid().unwrap();
            let tbl = write_gpt_layout(&f, disk_len, lbs, dg, &specs).unwrap();
            let p1 = tbl.partition(1).unwrap();
            data_parts.push((
                format!("d{i}"),
                p1.start_bytes(lbs),
                p1.len_bytes(lbs),
                p1.part_uuid_str(),
                tbl.disk_guid_str(),
            ));
        }

        let pf = OpenOptions::new().read(true).write(true).open(&p0).unwrap();
        let p_specs = plan_parity_tail_gpt(disk_len, lbs, name, PARITY_META_TAIL_BYTES).unwrap();
        let p_dg = generate_gpt_uuid().unwrap();
        let p_tbl = write_gpt_layout(&pf, disk_len, lbs, p_dg, &p_specs).unwrap();
        let p1 = p_tbl.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)[0];
        let p2 = p_tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
        let p1_start = p1.start_bytes(lbs);
        let p1_len = p1.len_bytes(lbs);
        let p2_start = p2.start_bytes(lbs);
        let p2_len = p2.len_bytes(lbs);
        assert_eq!(data_parts[0].2, p1_len);
        assert_eq!(data_parts[1].2, p1_len);

        let array_guid = generate_guid().unwrap();
        let d0_guid = generate_guid().unwrap();
        let d1_guid = generate_guid().unwrap();
        let p0_guid = generate_guid().unwrap();
        let p2_geom = parity_meta_geometry(p2_len, p1_len, region).unwrap();

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_V2,
            metadata_mode: MetadataMode::ParityMeta,
            parity_scheme: ParityScheme::Native,
            array_guid,
            array_name: name.to_string(),
            granule_size: granule,
            region_size: region,
            members: vec![
                MemberMeta {
                    guid: d0_guid,
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: p1_len,
                        part_uuid: Some(data_parts[0].3.clone()),
                        gpt_disk_guid: Some(data_parts[0].4.clone()),
                        hw_ids: Vec::new(),
                        fs_sig: None,
                        file_hint: None,
                    }),
                },
                MemberMeta {
                    guid: d1_guid,
                    name: "d1".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: p1_len,
                        part_uuid: Some(data_parts[1].3.clone()),
                        gpt_disk_guid: Some(data_parts[1].4.clone()),
                        hw_ids: Vec::new(),
                        fs_sig: None,
                        file_hint: None,
                    }),
                },
                MemberMeta {
                    guid: p0_guid,
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: p1_len,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(p2_geom),
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: p1_len,
                        part_uuid: Some(p1.part_uuid_str()),
                        gpt_disk_guid: Some(p_tbl.disk_guid_str()),
                        hw_ids: Vec::new(),
                        fs_sig: None,
                        file_hint: None,
                    }),
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        meta.validate().unwrap();

        let p0_fdev = FileDev::open(&p0, true).unwrap();
        let p2_win = WindowedDev::new(p0_fdev.clone(), p2_start, p2_len).unwrap();
        let intent_win = WindowedDev::new(p0_fdev, p2_start, p2_geom.intent_window_len()).unwrap();
        let iparams = intent_params_with_epoch(array_guid.uuid16(), region, p1_len, 0);
        smol::block_on(format_parity_intent(intent_win, &iparams)).unwrap();
        smol::block_on(write_member_anchor_v2(
            &p2_win,
            &p2_geom,
            array_guid,
            p0_guid,
            MemberRole::Parity,
        ))
        .unwrap();
        let store = PosixHostConfigStore::in_base_dir(&pools_dir, array_guid);
        smol::block_on(ConfigMirror::format_with_host(
            vec![(p2_win, p2_geom)],
            store,
            meta,
        ))
        .unwrap();

        ParityMetaFixture {
            _dir: dir,
            pools_dir,
            d0,
            d1,
            p0,
            array_guid,
            p1_start,
            p1_len,
            p2_start,
            p2_len,
            region_size: region,
        }
    }

    fn read_file_range(path: &Path, off: u64, len: usize) -> Vec<u8> {
        let f = File::open(path).unwrap();
        let mut buf = vec![0u8; len];
        f.read_exact_at(&mut buf, off).unwrap();
        buf
    }

    #[test]
    fn parity_meta_regular_file_gpt_boot_io_restart_and_replace() {
        let fx = create_parity_meta_fixture("pm_io", "pmpool");
        let file_len = fs::metadata(&fx.d0).unwrap().len();
        let p1_end = fx.p1_start + fx.p1_len;

        let d0_head_before = read_file_range(&fx.d0, 0, fx.p1_start as usize);
        let d0_tail_before = read_file_range(&fx.d0, p1_end, (file_len - p1_end) as usize);
        let d1_head_before = read_file_range(&fx.d1, 0, fx.p1_start as usize);
        let d1_tail_before = read_file_range(&fx.d1, p1_end, (file_len - p1_end) as usize);

        let opts = StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            ..Default::default()
        };

        let boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            opts.clone(),
        )
        .unwrap();
        let outcome = boot.waiter.wait().unwrap();
        assert!(!outcome.was_clean);
        assert!(outcome.recovered_regions > 0);

        let st = boot.handle.status().unwrap();
        assert_eq!(st.metadata_mode, MetadataMode::ParityMeta);
        assert_eq!(st.parity_scheme, ParityScheme::Native);
        assert!(!st.read_only);
        assert!(st.intent_degraded_members.is_empty());
        assert_eq!(st.config_redundancy_warning, None);
        assert_eq!(st.state, ArrayState::Healthy);

        assert_eq!(write_vdev(&boot.handle, 0, 0, 0xA5, 8192), 8192);
        assert_eq!(write_vdev(&boot.handle, 1, 4096, 0x5A, 8192), 8192);
        assert_eq!(flush_vdev(&boot.handle, 0), 0);
        assert_eq!(flush_vdev(&boot.handle, 1), 0);

        let (r0, b0) = read_vdev(&boot.handle, 0, 0, 8192);
        assert_eq!(r0, 8192);
        assert_eq!(b0.unwrap(), vec![0xA5; 8192]);
        let (r1, b1) = read_vdev(&boot.handle, 1, 4096, 8192);
        assert_eq!(r1, 8192);
        assert_eq!(b1.unwrap(), vec![0x5A; 8192]);
        stop_clean(boot);

        assert_eq!(
            read_file_range(&fx.d0, 0, fx.p1_start as usize),
            d0_head_before
        );
        assert_eq!(
            read_file_range(&fx.d0, p1_end, (file_len - p1_end) as usize),
            d0_tail_before
        );
        assert_eq!(
            read_file_range(&fx.d1, 0, fx.p1_start as usize),
            d1_head_before
        );
        assert_eq!(
            read_file_range(&fx.d1, p1_end, (file_len - p1_end) as usize),
            d1_tail_before
        );

        let boot2 = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            opts.clone(),
        )
        .unwrap();
        let outcome2 = boot2.waiter.wait().unwrap();
        assert!(outcome2.was_clean);
        assert_eq!(outcome2.recovered_regions, 0);

        boot2.handle.fail("d1".into()).unwrap();
        let (rd, bd) = read_vdev(&boot2.handle, 1, 4096, 8192);
        assert_eq!(rd, 8192);
        assert_eq!(bd.unwrap(), vec![0x5A; 8192]);

        let dirty_spare = fx._dir.join("dirty_spare.img");
        make_sparse(&dirty_spare, file_len);
        {
            let f = OpenOptions::new().write(true).open(&dirty_spare).unwrap();
            f.write_all_at(b"XFSB", 0).unwrap();
        }
        let err = boot2.handle.replace("d1".into(), dirty_spare).unwrap_err();
        assert!(
            format!("{err:#}").contains("not blank"),
            "preflight must reject non-blank spare: {err:#}"
        );

        let d1_spare = fx._dir.join("d1_spare.img");
        make_sparse(&d1_spare, file_len);
        boot2.handle.replace("d1".into(), d1_spare.clone()).unwrap();
        let d1_rep = wait_rebuild_done(&boot2.handle);
        assert_eq!(d1_rep.error, None, "d1 rebuild failed: {d1_rep:?}");

        let spare_fdev = FileDev::open(&d1_spare, false).unwrap();
        assert!(smol::block_on(probe_anchor(&spare_fdev)).unwrap().is_none());
        let spare_file = File::open(&d1_spare).unwrap();
        let spare_gpt = read_gpt(&spare_file, file_len, 512)
            .unwrap()
            .expect("GPT on data spare");
        assert_eq!(spare_gpt.partitions.len(), 1);

        boot2.handle.fail("p0".into()).unwrap();
        let p0_spare = fx._dir.join("p0_spare.img");
        make_sparse(&p0_spare, file_len);
        boot2.handle.replace("p0".into(), p0_spare.clone()).unwrap();
        let p0_rep = wait_rebuild_done(&boot2.handle);
        assert_eq!(p0_rep.error, None, "p0 rebuild failed: {p0_rep:?}");
        stop_clean(boot2);

        let boot3 = spawn_with_options(vec![fx.d0.clone(), d1_spare, p0_spare], opts).unwrap();
        let outcome3 = boot3.waiter.wait().unwrap();
        assert!(outcome3.was_clean);
        assert_eq!(outcome3.recovered_regions, 0);
        let (_, b0) = read_vdev(&boot3.handle, 0, 0, 8192);
        assert_eq!(b0.unwrap(), vec![0xA5; 8192]);
        let (_, b1) = read_vdev(&boot3.handle, 1, 4096, 8192);
        assert_eq!(b1.unwrap(), vec![0x5A; 8192]);
        stop_clean(boot3);
    }

    #[test]
    fn parity_meta_foreign_pool_refused_unless_allow_foreign() {
        let fx = create_parity_meta_fixture("pm_foreign", "traveler");
        let empty_host_dir = fx._dir.join("empty_pools");
        fs::create_dir_all(&empty_host_dir).unwrap();

        let err = match spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            StartOptions {
                host_config_dir: Some(empty_host_dir.clone()),
                allow_foreign: false,
                ..Default::default()
            },
        ) {
            Ok(_) => panic!("foreign pool must be refused without allow_foreign"),
            Err(e) => e,
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("FOREIGN") && msg.contains("ferraidd import traveler"),
            "unexpected foreign refusal error: {msg}"
        );
        assert!(
            !empty_host_dir
                .join(fx.array_guid.to_hex())
                .join("config.json")
                .exists()
        );

        let boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            StartOptions {
                host_config_dir: Some(empty_host_dir),
                allow_foreign: true,
                ..Default::default()
            },
        )
        .unwrap();
        boot.waiter.wait().unwrap();
        stop_clean(boot);
    }

    #[test]
    fn p1_degraded_rw_parity_epoch_fence_vs_read_only() {
        let fx = create_parity_meta_fixture("pm_fence", "fencepool");
        let base_opts = StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            pool_hint: Some("fencepool".into()),
            ..Default::default()
        };

        let boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            base_opts.clone(),
        )
        .unwrap();
        boot.waiter.wait().unwrap();
        assert_eq!(write_vdev(&boot.handle, 0, 0, 0x11, 8192), 8192);
        assert_eq!(flush_vdev(&boot.handle, 0), 0);
        stop_clean(boot);

        let ro_boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone()],
            StartOptions {
                allow_degraded: true,
                read_only: true,
                ..base_opts.clone()
            },
        )
        .unwrap();
        assert!(ro_boot.read_only);
        let ro_outcome = ro_boot.waiter.wait().unwrap();
        assert_eq!(ro_outcome.recovered_regions, 0);

        let ro_st = ro_boot.handle.status().unwrap();
        assert!(ro_st.read_only);
        assert_eq!(ro_st.config_seqno, 1, "read-only must NOT commit config");
        let p0_st = ro_st.members.iter().find(|m| m.name == "p0").unwrap();
        assert_eq!(p0_st.state, MemberState::Ok);
        assert_eq!(p0_st.health, DiskHealth::Absent);
        assert_eq!(p0_st.failure_reason, Some(FailureReason::AbsentOnBoot));

        let (r, bytes) = read_vdev(&ro_boot.handle, 0, 0, 8192);
        assert_eq!(r, 8192);
        assert_eq!(bytes.unwrap(), vec![0x11; 8192]);
        assert_eq!(write_vdev(&ro_boot.handle, 0, 0, 0x99, 8192), -libc::EROFS);
        assert!(ro_boot.handle.fail("d0".into()).is_err());
        assert!(ro_boot.handle.scrub().is_err());
        assert!(ro_boot.handle.reattach("p0".into()).is_err());
        assert!(ro_boot.handle.replace("p0".into(), fx.p0.clone()).is_err());
        stop_clean(ro_boot);

        let host_cfg = read_verified_config_file(
            &fx.pools_dir
                .join(fx.array_guid.to_hex())
                .join("config.json"),
        )
        .unwrap();
        assert_eq!(host_cfg.seqno, 1);
        let host_p0 = host_cfg
            .meta
            .members
            .iter()
            .find(|m| m.name == "p0")
            .unwrap();
        assert_eq!(host_p0.state, MemberState::Ok);
        assert_eq!(host_p0.parity_epoch, 0);

        let rejoin_boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            base_opts.clone(),
        )
        .unwrap();
        let rejoin_out = rejoin_boot.waiter.wait().unwrap();
        assert!(
            rejoin_out.was_clean,
            "replug after --read-only must stay clean"
        );
        assert_eq!(rejoin_out.recovered_regions, 0);
        stop_clean(rejoin_boot);

        let rw_deg = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone()],
            StartOptions {
                allow_degraded: true,
                read_only: false,
                ..base_opts.clone()
            },
        )
        .unwrap();
        rw_deg.waiter.wait().unwrap();

        let fenced_cfg = read_verified_config_file(
            &fx.pools_dir
                .join(fx.array_guid.to_hex())
                .join("config.json"),
        )
        .unwrap();
        assert_eq!(fenced_cfg.seqno, 2);
        let fenced_p0 = fenced_cfg
            .meta
            .members
            .iter()
            .find(|m| m.name == "p0")
            .unwrap();
        assert_eq!(fenced_p0.state, MemberState::Failed);
        assert_eq!(fenced_p0.parity_epoch, 1);

        assert_eq!(write_vdev(&rw_deg.handle, 0, 0, 0x22, 8192), 8192);
        assert_eq!(flush_vdev(&rw_deg.handle, 0), 0);
        stop_clean(rw_deg);

        {
            let p0_fdev = FileDev::open(&fx.p0, false).unwrap();
            let p2_geom = parity_meta_geometry(fx.p2_len, fx.p1_len, fx.region_size).unwrap();
            let intent_win =
                WindowedDev::new(p0_fdev, fx.p2_start, p2_geom.intent_window_len()).unwrap();
            let exp1 =
                intent_params_with_epoch(fx.array_guid.uuid16(), fx.region_size, fx.p1_len, 1);
            let opened = smol::block_on(open_parity_intent(
                intent_win,
                fx.array_guid.uuid16(),
                Some(&exp1),
            ))
            .unwrap();
            assert!(
                opened.is_none(),
                "stale epoch 0 intent log must be fenced when expecting epoch 1"
            );
        }

        let stale_return = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            base_opts.clone(),
        )
        .unwrap();
        stale_return.waiter.wait().unwrap();
        let st_ret = stale_return.handle.status().unwrap();
        assert_eq!(st_ret.config_seqno, 2);
        let p0_ret = st_ret.members.iter().find(|m| m.name == "p0").unwrap();
        assert_eq!(p0_ret.state, MemberState::Failed);
        assert_eq!(p0_ret.health, DiskHealth::Failed);

        stale_return.handle.reattach("p0".into()).unwrap();
        let reattach_rep = wait_rebuild_done(&stale_return.handle);
        assert_eq!(
            reattach_rep.error, None,
            "reattach p0 failed: {reattach_rep:?}"
        );
        stop_clean(stale_return);

        let verify_boot =
            spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], base_opts)
                .unwrap();
        let verify_out = verify_boot.waiter.wait().unwrap();
        assert!(verify_out.was_clean);
        assert_eq!(verify_out.recovered_regions, 0);
        verify_boot.handle.fail("d0".into()).unwrap();
        let (rr, rbytes) = read_vdev(&verify_boot.handle, 0, 0, 8192);
        assert_eq!(rr, 8192);
        assert_eq!(rbytes.unwrap(), vec![0x22; 8192]);
        stop_clean(verify_boot);
    }

    struct OffArrayFixture {
        _dir: TmpDir,
        pools_dir: PathBuf,
        d0: PathBuf,
        d1: PathBuf,
        p0: PathBuf,
        array_guid: Guid,
        disk_len: u64,
    }

    fn create_offarray_fixture(tag: &str, name: &str) -> OffArrayFixture {
        let dir = TmpDir::new(tag);
        let pools_dir = dir.join("pools");
        let d0 = dir.join("d0.img");
        let d1 = dir.join("d1.img");
        let p0 = dir.join("p0.img");
        let disk_len: u64 = 1 << 20;
        for p in [&d0, &d1, &p0] {
            make_sparse(p, disk_len);
        }
        let d0 = fs::canonicalize(&d0).unwrap();
        let d1 = fs::canonicalize(&d1).unwrap();
        let p0 = fs::canonicalize(&p0).unwrap();

        let array_guid = generate_guid().unwrap();
        let make_member = |mname: &str, role: MemberRole, path: &Path| MemberMeta {
            guid: generate_guid().unwrap(),
            name: mname.into(),
            role,
            state: MemberState::Ok,
            usable_bytes: disk_len,
            io_offset: 0,
            slot: None,
            parity_epoch: 0,
            tail_geom: None,
            identity: Some(DataDiskIdentity {
                dev_len_bytes: disk_len,
                part_uuid: None,
                gpt_disk_guid: None,
                hw_ids: Vec::new(),
                fs_sig: None,
                file_hint: Some(path.display().to_string()),
            }),
        };

        let meta = ArrayMeta {
            format_version: ARRAY_META_FORMAT_V2,
            metadata_mode: MetadataMode::OffArray,
            parity_scheme: ParityScheme::Native,
            array_guid,
            array_name: name.to_string(),
            granule_size: 4096,
            region_size: 64 << 10,
            members: vec![
                make_member("d0", MemberRole::Data, &d0),
                make_member("d1", MemberRole::Data, &d1),
                make_member("p0", MemberRole::Parity, &p0),
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        };
        meta.validate().unwrap();

        let store = PosixHostConfigStore::in_base_dir(&pools_dir, array_guid);
        smol::block_on(ConfigMirror::format_with_host(
            Vec::<(FileDev, ferraid_core::meta_region::MetaGeometry)>::new(),
            store,
            meta,
        ))
        .unwrap();

        OffArrayFixture {
            _dir: dir,
            pools_dir,
            d0,
            d1,
            p0,
            array_guid,
            disk_len,
        }
    }

    fn create_sealable_memfd(name: &str) -> OwnedFd {
        let cname = std::ffi::CString::new(name).unwrap();
        let fd = unsafe {
            libc::syscall(
                libc::SYS_memfd_create,
                cname.as_ptr(),
                libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC,
            )
        };
        assert!(
            fd >= 0,
            "memfd_create failed: {}",
            std::io::Error::last_os_error()
        );
        unsafe { OwnedFd::from_raw_fd(fd as i32) }
    }

    #[test]
    fn offarray_boot_single_copy_warning_intent_degraded_and_clean_flag_only() {
        let fx = create_offarray_fixture("offarray_all", "offpool");
        let meta_dir = fx.pools_dir.join(fx.array_guid.to_hex());

        let boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            StartOptions {
                host_config_dir: Some(fx.pools_dir.clone()),
                pool_hint: Some("offpool".into()),
                ..Default::default()
            },
        )
        .unwrap();
        let out = boot.waiter.wait().unwrap();
        assert!(!out.was_clean);
        assert!(out.recovered_regions > 0);
        assert!(offarray_intent_path(&meta_dir, 0).is_file());

        let st = boot.handle.status().unwrap();
        assert_eq!(st.metadata_mode, MetadataMode::OffArray);
        assert!(
            st.config_redundancy_warning
                .as_deref()
                .is_some_and(|w| w.contains("SingleOffArrayCopy")),
            "expected SingleOffArrayCopy warning, got {:?}",
            st.config_redundancy_warning
        );
        assert!(
            st.warnings
                .contains(&PoolWarning::SingleConfigCopy { parity_count: 1 })
        );
        assert_eq!(write_vdev(&boot.handle, 0, 0, 0xCC, 8192), 8192);
        assert_eq!(flush_vdev(&boot.handle, 0), 0);
        stop_clean(boot);

        for p in [&fx.d0, &fx.d1, &fx.p0] {
            let fdev = FileDev::open(p, false).unwrap();
            assert!(smol::block_on(probe_anchor(&fdev)).unwrap().is_none());
        }

        let mirror_dir = fx._dir.join("secondary_mirror");
        fs::create_dir_all(&mirror_dir).unwrap();
        let boot2 = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            StartOptions {
                host_config_dir: Some(fx.pools_dir.clone()),
                pool_hint: Some("offpool".into()),
                extra_config_mirrors: vec![mirror_dir.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        let out2 = boot2.waiter.wait().unwrap();
        assert!(out2.was_clean);
        assert_eq!(out2.recovered_regions, 0);
        assert_eq!(
            boot2.handle.status().unwrap().config_redundancy_warning,
            None
        );

        boot2.handle.fail("p0".into()).unwrap();
        let p0_new = fx._dir.join("p0_new.img");
        make_sparse(&p0_new, fx.disk_len);
        boot2.handle.replace("p0".into(), p0_new.clone()).unwrap();
        let rep = wait_rebuild_done(&boot2.handle);
        assert_eq!(rep.error, None, "OffArray p0 replace failed: {rep:?}");
        stop_clean(boot2);
        let p0_new_fdev = FileDev::open(&p0_new, false).unwrap();
        assert!(
            smol::block_on(probe_anchor(&p0_new_fdev))
                .unwrap()
                .is_none()
        );

        for policy in [
            OffArrayIntentErrorPolicy::DegradeIntent,
            OffArrayIntentErrorPolicy::FailClosed,
        ] {
            let memfd = create_sealable_memfd("offarray_intent");
            let intent_dir = fx._dir.path.join(format!("intent_memfd_{policy:?}"));
            fs::create_dir_all(&intent_dir).unwrap();
            let intent_link = offarray_intent_path(&intent_dir, 0);
            use std::os::unix::io::AsRawFd;
            symlink(format!("/proc/self/fd/{}", memfd.as_raw_fd()), &intent_link).unwrap();

            let b = spawn_with_options(
                vec![fx.d0.clone(), fx.d1.clone(), p0_new.clone()],
                StartOptions {
                    host_config_dir: Some(fx.pools_dir.clone()),
                    pool_hint: Some("offpool".into()),
                    offarray_meta_dir: Some(intent_dir.clone()),
                    offarray_policy: policy,
                    extra_config_mirrors: vec![mirror_dir.clone()],
                    ..Default::default()
                },
            )
            .unwrap();
            b.waiter.wait().unwrap();
            assert!(
                b.handle
                    .status()
                    .unwrap()
                    .intent_degraded_members
                    .is_empty()
            );

            let rc =
                unsafe { libc::fcntl(memfd.as_raw_fd(), libc::F_ADD_SEALS, libc::F_SEAL_WRITE) };
            assert_eq!(rc, 0, "F_ADD_SEALS(F_SEAL_WRITE) failed");

            let wres = write_vdev(&b.handle, 0, 128 << 10, 0x77, 4096);
            match policy {
                OffArrayIntentErrorPolicy::DegradeIntent => assert_eq!(wres, 4096),
                OffArrayIntentErrorPolicy::FailClosed => {
                    assert!(wres < 0, "FailClosed must fail write")
                }
            }
            let st_deg = b.handle.status().unwrap();
            assert!(st_deg.intent_degraded);
            assert_eq!(st_deg.intent_degraded_members, vec!["p0".to_string()]);
            let p0_h = st_deg
                .members
                .iter()
                .find(|m| m.name == "p0")
                .unwrap()
                .health;
            assert_eq!(
                p0_h,
                DiskHealth::Healthy,
                "OffArray intent IO error must NEVER fail the healthy parity disk"
            );
            stop_unclean(b);
        }

        let cf_meta_dir = fx._dir.join("clean_flag_meta");
        fs::create_dir_all(&cf_meta_dir).unwrap();
        let cf_opts = StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            pool_hint: Some("offpool".into()),
            offarray_meta_dir: Some(cf_meta_dir.clone()),
            clean_flag_only: true,
            extra_config_mirrors: vec![mirror_dir],
            ..Default::default()
        };

        let cf1 = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), p0_new.clone()],
            cf_opts.clone(),
        )
        .unwrap();
        let cf1_out = cf1.waiter.wait().unwrap();
        assert!(!cf1_out.was_clean);
        assert!(cf1_out.recovered_regions > 0);
        assert!(
            !offarray_intent_path(&cf_meta_dir, 0).exists(),
            "clean_flag_only must NOT create intent_p0.img"
        );
        let mid_state = read_clean_state(&cf_meta_dir).unwrap().unwrap();
        assert_eq!(
            mid_state,
            CleanState {
                seqno: cf1.seqno,
                clean: false,
            }
        );
        assert_eq!(write_vdev(&cf1.handle, 1, 0, 0x33, 4096), 4096);
        assert_eq!(flush_vdev(&cf1.handle, 1), 0);
        stop_clean(cf1);

        assert!(cf_meta_dir.join(CLEAN_STATE_FILENAME).is_file());
        let clean_st = read_clean_state(&cf_meta_dir).unwrap().unwrap();
        assert!(clean_st.clean);

        let cf2 = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), p0_new.clone()],
            cf_opts.clone(),
        )
        .unwrap();
        let cf2_out = cf2.waiter.wait().unwrap();
        assert!(
            cf2_out.was_clean,
            "clean_flag_only must restart cleanly after clean stop"
        );
        assert_eq!(cf2_out.recovered_regions, 0);
        assert!(!read_clean_state(&cf_meta_dir).unwrap().unwrap().clean);
        stop_unclean(cf2);

        assert!(!read_clean_state(&cf_meta_dir).unwrap().unwrap().clean);
        let cf3 = spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), p0_new], cf_opts).unwrap();
        let cf3_out = cf3.waiter.wait().unwrap();
        assert!(
            !cf3_out.was_clean,
            "unclean crash in clean_flag_only must force full resync"
        );
        assert!(cf3_out.recovered_regions > 0);
        stop_clean(cf3);
    }

    #[test]
    fn verify_scrub_telemetry_events_and_heartbeat() {
        let fx = create_parity_meta_fixture("w2_verify", "vpool");
        let opts = StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            ..Default::default()
        };
        let boot =
            spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], opts).unwrap();
        boot.waiter.wait().unwrap();

        // Heartbeat responds promptly.
        boot.handle.heartbeat(Duration::from_secs(2)).unwrap();

        // Write + read populates MeteredUringDev OS histograms in StatusInfo.
        assert_eq!(write_vdev(&boot.handle, 0, 0, 0x42, 8192), 8192);
        assert_eq!(flush_vdev(&boot.handle, 0), 0);
        let (r, b) = read_vdev(&boot.handle, 0, 0, 8192);
        assert_eq!(r, 8192);
        assert_eq!(b.unwrap(), vec![0x42; 8192]);

        let info = boot.handle.status_info().unwrap();
        assert_eq!(info.boot_id, boot.boot_id);
        assert_eq!(info.disk_os.len(), 3);
        assert!(
            info.disk_os[0].lat.class(IoClass::Data).write.count > 0,
            "d0 must record Data write OS latency"
        );
        assert!(
            info.disk_os[2].lat.class(IoClass::Parity).write.count > 0,
            "p0 must record Parity write OS latency"
        );
        assert!(
            info.disk_os[2].lat.class(IoClass::Intent).write.count > 0,
            "p0 must record Intent write OS latency"
        );

        // Run read-only verify sweep and check VerifySummary + events.
        let op = boot.handle.scrub_or_verify(true).unwrap();
        assert_eq!(op, OpKind::Verify);
        let vs = wait_verify_done(&boot.handle);
        assert_eq!(vs.error, None);
        assert!(!vs.report.aborted);
        assert_eq!(vs.report.mismatched_granules, 0);
        assert!(vs.report.clean_granules > 0);

        // Run full scrub sweep too.
        let sop = boot.handle.scrub_or_verify(false).unwrap();
        assert_eq!(sop, OpKind::Scrub);
        let ss = wait_scrub_done(&boot.handle);
        assert_eq!(ss.error, None);
        assert!(!ss.report.aborted);

        let (evs, latest_seq) = boot.handle.events(None, None).unwrap();
        assert!(latest_seq >= 4);
        assert!(evs.iter().any(|e| matches!(
            e.kind,
            EventKind::JobFinished {
                op: OpKind::Verify,
                ..
            }
        )));
        assert!(evs.iter().any(|e| matches!(
            e.kind,
            EventKind::JobFinished {
                op: OpKind::Scrub,
                ..
            }
        )));
        stop_clean(boot);
    }

    #[test]
    fn online_pool_and_disk_rename_plan_execute_and_stale_plan() {
        let fx = create_parity_meta_fixture("w2_plan", "origpool");
        let sym_dir = fx._dir.join("by-ferraid");
        let opts = StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            symlink_base_dir: Some(sym_dir.clone()),
            ..Default::default()
        };
        let boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            opts.clone(),
        )
        .unwrap();
        boot.waiter.wait().unwrap();

        // Register fake vdev binding so symlink rotation is exercised cleanly.
        let fake_bdev = fx._dir.join("ublkb99");
        make_sparse(&fake_bdev, 4096);
        let initial_link = ensure_member_symlink(&sym_dir, "origpool", "d0", &fake_bdev).unwrap();
        assert!(initial_link.is_symlink());
        boot.handle.set_vdevs(
            vec![AttachedVdevBinding {
                name: "d0".into(),
                dev_id: 99,
                bdev_path: fake_bdev.display().to_string(),
                symlink_path: Some(initial_link.display().to_string()),
                size_bytes: fx.p1_len,
                guest_telemetry: Arc::new(
                    crate::datapath::io::metered_dev::GuestVdevTelemetry::new(),
                ),
            }],
            false,
            0,
        );

        // Plan two actions at the same config_seqno; executing the first must
        // invalidate the second with ConflictReason::StalePlan!
        let p1 = boot
            .handle
            .plan_rpc(PlanAction::PoolRename {
                new_name: "newpool".into(),
            })
            .unwrap()
            .unwrap();
        let p2 = boot
            .handle
            .plan_rpc(PlanAction::DiskRename {
                disk: "d0".into(),
                new_name: "alpha".into(),
            })
            .unwrap()
            .unwrap();

        let ex1 = boot
            .handle
            .execute_rpc(p1.plan_token, ConfirmFlags::default())
            .unwrap()
            .unwrap();
        assert_eq!(ex1, ExecuteOutcome::Ok);
        assert_eq!(boot.handle.status().unwrap().array_name, "newpool");
        assert!(sym_dir.join("newpool").join("d0").is_symlink());

        // Executing p2 now must fail with StalePlan because config_seqno moved.
        let ex2 = boot
            .handle
            .execute_rpc(p2.plan_token, ConfirmFlags::default())
            .unwrap();
        assert!(
            matches!(
                ex2,
                Err(CoordRpcError::Conflict(ConflictReason::StalePlan { .. }))
            ),
            "expected StalePlan after seqno change, got {ex2:?}"
        );

        // Fresh plan for DiskRename succeeds and updates symlink.
        let p3 = boot
            .handle
            .plan_rpc(PlanAction::DiskRename {
                disk: "d0".into(),
                new_name: "alpha".into(),
            })
            .unwrap()
            .unwrap();
        boot.handle
            .execute_rpc(p3.plan_token, ConfirmFlags::default())
            .unwrap()
            .unwrap();
        assert!(sym_dir.join("newpool").join("alpha").is_symlink());
        assert!(!sym_dir.join("newpool").join("d0").exists());

        // Plan -> Execute DiskFail works via Ring-2 guard.
        let pf = boot
            .handle
            .plan_rpc(PlanAction::DiskFail {
                disk: "alpha".into(),
            })
            .unwrap()
            .unwrap();
        assert!(!pf.impacts.is_empty());
        boot.handle
            .execute_rpc(pf.plan_token, ConfirmFlags::default())
            .unwrap()
            .unwrap();
        let st = boot.handle.status().unwrap();
        assert_eq!(st.state, ArrayState::Degraded);
        let alpha = st.members.iter().find(|m| m.name == "alpha").unwrap();
        assert_eq!(alpha.failure_reason, Some(FailureReason::AdminFail));
        stop_clean(boot);
    }

    #[test]
    fn subscriber_registration_adaptive_ticker_and_metrics_ticks() {
        let fx = create_parity_meta_fixture("w2_sub", "subpool");
        let opts = StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            ..Default::default()
        };
        let boot =
            spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], opts).unwrap();
        boot.waiter.wait().unwrap();

        let queue = SubscriberQueue::new();
        boot.handle.register_subscriber(SubscriberRegistration {
            id: 1,
            since_event_seq: Some(0),
            metrics_interval_ms: Some(250),
            status_interval_ms: None,
            queue: queue.clone(),
        });

        // Initial Snapshot arrives immediately, followed by replayed events and
        // a 250ms MetricsTick.
        let mut saw_snapshot = false;
        let mut saw_tick = false;
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline && (!saw_snapshot || !saw_tick) {
            if let Some(frame) = queue.try_pop() {
                match frame {
                    StreamFrame::Snapshot(_) => saw_snapshot = true,
                    StreamFrame::MetricsTick(t) => {
                        assert_eq!(t.disks.len(), 3);
                        saw_tick = true;
                    }
                    _ => {}
                }
            } else {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        assert!(saw_snapshot, "subscriber must receive initial Snapshot");
        assert!(saw_tick, "subscriber must receive MetricsTick at <= 250ms");

        boot.handle.unregister_subscriber(1);
        stop_clean(boot);
    }

    #[test]
    fn event_bus_adaptive_ticker_cadence_transitions() {
        let ctrl = TickerControl::new(TICK_IDLE_MS);
        assert_eq!(ctrl.current_interval_ms(), 1000);
        let bus = EventBus::new(1, Instant::now(), ctrl.clone());
        let dummy_status = StatusInfo {
            version: "test".into(),
            pid: 1,
            boot_id: 1,
            uptime_secs: 0,
            status: ArrayStatus {
                array_name: "t".into(),
                array_guid: Guid([0; 32]),
                config_seqno: 1,
                state: ArrayState::Healthy,
                stats: ArrayStats::default(),
                dirty_regions: 0,
                members: Vec::new(),
                ops: Vec::new(),
                last_rebuild: None,
                last_scrub: None,
                last_verify: None,
                last_recovery: None,
                last_idle_clear: None,
                granule_size: 4096,
                region_size: 65536,
                parity_cover: 65536,
                metadata_mode: MetadataMode::ParityMeta,
                metadata: Default::default(),
                parity_scheme: ParityScheme::Native,
                read_only: false,
                intent_degraded: false,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
                config_redundancy_warning: None,
            },
            array_totals: Default::default(),
            disk_os: Vec::new(),
            vdevs: Vec::new(),
            recent_events: Vec::new(),
        };

        // 500 ms subscriber -> ticker steps up to 500 ms.
        bus.register_subscriber(
            SubscriberRegistration {
                id: 1,
                since_event_seq: None,
                metrics_interval_ms: Some(500),
                status_interval_ms: None,
                queue: SubscriberQueue::new(),
            },
            dummy_status.clone(),
            0,
        );
        assert_eq!(ctrl.current_interval_ms(), 500);

        // Faster subscriber (100 ms) -> clamped to 250 ms.
        bus.register_subscriber(
            SubscriberRegistration {
                id: 2,
                since_event_seq: None,
                metrics_interval_ms: Some(100),
                status_interval_ms: None,
                queue: SubscriberQueue::new(),
            },
            dummy_status,
            0,
        );
        assert_eq!(ctrl.current_interval_ms(), 250);

        // Fast subscriber drops -> returns to 500 ms.
        bus.unregister_subscriber(2);
        assert_eq!(ctrl.current_interval_ms(), 500);

        // Last subscriber drops -> returns to 1000 ms idle.
        bus.unregister_subscriber(1);
        assert_eq!(ctrl.current_interval_ms(), 1000);
    }

    #[test]
    fn checkpointed_rebuild_persists_cursor_and_resumes_on_reboot() {
        // Use a small checkpoint threshold (64 KiB) so a 2 MiB parity rebuild
        // commits multiple cursor_granule checkpoints; also test booting with a
        // pre-persisted cursor_granule > 0 to verify deterministic boot resume.
        let fx = create_parity_meta_fixture("w2_ckpt", "ckptpool");
        let file_len = fs::metadata(&fx.p0).unwrap().len();
        let opts = StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            rebuild_checkpoint_bytes: Some(64 << 10),
            ..Default::default()
        };

        let boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            opts.clone(),
        )
        .unwrap();
        boot.waiter.wait().unwrap();
        assert_eq!(write_vdev(&boot.handle, 0, 0, 0x3C, 8192), 8192);
        assert_eq!(write_vdev(&boot.handle, 1, 0, 0xC3, 8192), 8192);
        assert_eq!(flush_vdev(&boot.handle, 0), 0);
        assert_eq!(flush_vdev(&boot.handle, 1), 0);

        // Fail p0 and start a replace with small checkpoint threshold; pause or
        // let it complete and verify seqno jumped by > 2 (proving checkpoints
        // committed!).
        boot.handle.fail("p0".into()).unwrap();
        let seq_before = boot.handle.status().unwrap().config_seqno;
        let p0_spare = fx._dir.join("p0_spare.img");
        make_sparse(&p0_spare, file_len);
        boot.handle.replace("p0".into(), p0_spare.clone()).unwrap();
        let rep = wait_rebuild_done(&boot.handle);
        assert_eq!(rep.error, None);
        let seq_after = boot.handle.status().unwrap().config_seqno;
        // Without checkpoints, replace does 2 commits (ReplacementMeta + finish).
        // With 64 KiB checkpoints over 2 MiB, seqno must advance by many commits.
        assert!(
            seq_after >= seq_before + 4,
            "expected durable cursor_granule checkpoints (before={seq_before}, after={seq_after})"
        );
        stop_clean(boot);

        // Now simulate a crash mid-rebuild: fail p0_spare, prepare a new spare
        // with a pre-seeded ReplacementMeta at cursor_granule = 16 (64 KiB
        // already reconstructed onto spare2), and reboot with spare2 present.
        let boot2 = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), p0_spare.clone()],
            opts.clone(),
        )
        .unwrap();
        boot2.waiter.wait().unwrap();
        boot2.handle.fail("p0".into()).unwrap();
        let p0_spare2 = fx._dir.join("p0_spare2.img");
        make_sparse(&p0_spare2, file_len);

        // Start replace, immediately pause, wait briefly, then unclean shutdown
        // while rebuild is still in flight with ReplacementMeta persisted.
        boot2
            .handle
            .replace("p0".into(), p0_spare2.clone())
            .unwrap();
        let _ = boot2.handle.job_control(OpKind::Rebuild, JobAction::Pause);
        // Shutdown wakes paused rebuild cleanly without rolling back ReplacementMeta.
        stop_unclean(boot2);

        // Check whether rebuild happened to finish before pause (fast tmpfs) or
        // was interrupted mid-flight; if interrupted, rebooting with p0_spare2
        // MUST auto-resume and complete cleanly!
        let cfg_mid = read_verified_config_file(
            &fx.pools_dir
                .join(fx.array_guid.to_hex())
                .join("config.json"),
        )
        .unwrap();
        if !cfg_mid.meta.replacements.is_empty() {
            let boot3 = spawn_with_options(
                vec![
                    fx.d0.clone(),
                    fx.d1.clone(),
                    p0_spare.clone(),
                    p0_spare2.clone(),
                ],
                opts,
            )
            .unwrap();
            boot3.waiter.wait().unwrap();
            let resumed_rep = wait_rebuild_done(&boot3.handle);
            assert_eq!(resumed_rep.error, None, "resumed rebuild failed");
            // Verify reconstructed parity is intact by failing d0 and reading 0x3C.
            boot3.handle.fail("d0".into()).unwrap();
            let (r, bytes) = read_vdev(&boot3.handle, 0, 0, 8192);
            assert_eq!(r, 8192);
            assert_eq!(bytes.unwrap(), vec![0x3C; 8192]);
            stop_clean(boot3);
        }
    }

    #[test]
    fn job_control_errors_and_deterministic_resume_from_cursor_and_cancel_rollback() {
        let fx = create_parity_meta_fixture("w2_jobctl", "jctlpool");
        let file_len = fs::metadata(&fx.p0).unwrap().len();
        let opts = StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            // Tiny checkpoint threshold so every 16-granule batch flushes &
            // commits config, giving a wide deterministic window to pause/cancel.
            rebuild_checkpoint_bytes: Some(4096),
            ..Default::default()
        };

        let boot = spawn_with_options(
            vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()],
            opts.clone(),
        )
        .unwrap();
        boot.waiter.wait().unwrap();
        assert_eq!(write_vdev(&boot.handle, 0, 0, 0x7E, 8192), 8192);
        assert_eq!(write_vdev(&boot.handle, 0, 32 * 4096, 0xE7, 8192), 8192);
        assert_eq!(flush_vdev(&boot.handle, 0), 0);

        // Recovery cannot be controlled; idle jobs return NotFound.
        assert!(matches!(
            boot.handle
                .job_control_rpc(OpKind::Recovery, JobAction::Cancel)
                .unwrap(),
            Err(CoordRpcError::Error {
                code: RpcErrorCode::InvalidRequest,
                ..
            })
        ));
        assert!(matches!(
            boot.handle
                .job_control_rpc(OpKind::Scrub, JobAction::Pause)
                .unwrap(),
            Err(CoordRpcError::Error {
                code: RpcErrorCode::NotFound,
                ..
            })
        ));

        // Fail p0 and replace onto a spare, then pause -> resume -> cancel!
        boot.handle.fail("p0".into()).unwrap();
        let spare = fx._dir.join("p0_cancel_spare.img");
        make_sparse(&spare, file_len);
        boot.handle.replace("p0".into(), spare.clone()).unwrap();

        // Pause immediately while rebuild is still stepping through checkpoints.
        let paused = boot
            .handle
            .job_control_rpc(OpKind::Rebuild, JobAction::Pause)
            .unwrap()
            .is_ok();
        if paused {
            let st_p = boot.handle.status().unwrap();
            if let Some(op) = st_p.op(OpKind::Rebuild) {
                assert!(
                    op.paused,
                    "paused job must surface paused=true in OpProgress"
                );
            }
            // Resume then Cancel -> must roll back ReplacementMeta and leave p0 Failed.
            let _ = boot.handle.job_control(OpKind::Rebuild, JobAction::Resume);
            let _ = boot.handle.job_control(OpKind::Rebuild, JobAction::Cancel);
            let rep = wait_rebuild_done(&boot.handle);
            assert!(
                rep.error
                    .as_deref()
                    .is_some_and(|e| e.contains("cancelled")),
                "expected cancelled rebuild summary, got {rep:?}"
            );
            let cfg_after = read_verified_config_file(
                &fx.pools_dir
                    .join(fx.array_guid.to_hex())
                    .join("config.json"),
            )
            .unwrap();
            assert!(
                cfg_after.meta.replacements.is_empty(),
                "Cancel must roll back ReplacementMeta: {:?}",
                cfg_after.meta.replacements
            );
            let p0_st = boot
                .handle
                .status()
                .unwrap()
                .members
                .into_iter()
                .find(|m| m.name == "p0")
                .unwrap();
            assert_eq!(p0_st.health, DiskHealth::Failed);
        }
        stop_clean(boot);

        // Deterministic boot resume from `cursor_granule = 16`:
        // Format a fresh ParityMeta spare (distinct GPT UUIDs so it does not
        // collide with failed `p0`'s GPT identity), copy only granules 0..16
        // of P1 from `p0`, format its intent log + v2 anchor with `spare_guid`,
        // and commit `ReplacementMeta { cursor_granule: 16 }` in host config!
        let resume_spare = fx._dir.join("p0_resume_spare.img");
        make_sparse(&resume_spare, file_len);
        let (sp1_start, sp2_start, sp2_len) = {
            let sf = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&resume_spare)
                .unwrap();
            let specs =
                plan_parity_tail_gpt(file_len, 512, "jctlpool", PARITY_META_TAIL_BYTES).unwrap();
            let dg = generate_gpt_uuid().unwrap();
            let tbl = write_gpt_layout(&sf, file_len, 512, dg, &specs).unwrap();
            let p1 = tbl.find_by_type(&FERRAID_PARITY_TYPE_GUID_BYTES)[0];
            let p2 = tbl.find_by_type(&FERRAID_META_TYPE_GUID_BYTES)[0];
            // Copy pre-checkpoint granules 0..16 from p0 onto resume_spare P1;
            // granules >= 16 stay zero so the resumed rebuild must reconstruct them!
            let pre_ckpt = read_file_range(&fx.p0, fx.p1_start, 16 * 4096);
            sf.write_all_at(&pre_ckpt, p1.start_bytes(512)).unwrap();
            sf.sync_all().unwrap();
            (p1.start_bytes(512), p2.start_bytes(512), p2.len_bytes(512))
        };
        let _ = sp1_start;
        let spare_guid = generate_guid().unwrap();
        let p2_geom = parity_meta_geometry(sp2_len, fx.p1_len, fx.region_size).unwrap();
        {
            let sf = FileDev::open(&resume_spare, true).unwrap();
            let p2_win = WindowedDev::new(sf.clone(), sp2_start, sp2_len).unwrap();
            let intent_win = WindowedDev::new(sf, sp2_start, p2_geom.intent_window_len()).unwrap();
            let iparams =
                intent_params_with_epoch(fx.array_guid.uuid16(), fx.region_size, fx.p1_len, 0);
            smol::block_on(format_parity_intent(intent_win, &iparams)).unwrap();
            smol::block_on(write_member_anchor_v2(
                &p2_win,
                &p2_geom,
                fx.array_guid,
                spare_guid,
                MemberRole::Parity,
            ))
            .unwrap();
        }
        {
            let store = PosixHostConfigStore::in_base_dir(&fx.pools_dir, fx.array_guid);
            let (mirror, _) = smol::block_on(ConfigMirror::assemble_with_host(
                Vec::<(FileDev, ferraid_core::meta_region::MetaGeometry)>::new(),
                store,
                Some(&fx.array_guid),
                false,
            ))
            .unwrap();
            smol::block_on(mirror.update(|m| {
                let p0_guid = m.members.iter().find(|mm| mm.name == "p0").unwrap().guid;
                m.replacements.clear();
                m.replacements.push(ferraid_core::meta::ReplacementMeta {
                    old: p0_guid,
                    new: spare_guid,
                    role: MemberRole::Parity,
                    cursor_granule: 16,
                });
            }))
            .unwrap();
        }

        // Reboot with resume_spare present: coordinator auto-resumes from
        // cursor_granule = 16, finishes rebuild, retires ReplacementMeta, and
        // reconstructs both pre-checkpoint (granule 0) and post-checkpoint
        // (granule 32) data when d0 fails!
        let boot_res = spawn_with_options(
            vec![
                fx.d0.clone(),
                fx.d1.clone(),
                fx.p0.clone(),
                resume_spare.clone(),
            ],
            opts,
        )
        .unwrap();
        boot_res.waiter.wait().unwrap();
        let rep = wait_rebuild_done(&boot_res.handle);
        assert_eq!(rep.error, None, "boot-resumed rebuild failed: {rep:?}");
        assert!(
            boot_res.handle.status().unwrap().state == ArrayState::Healthy,
            "pool must be healthy after resumed rebuild"
        );
        let cfg_done = read_verified_config_file(
            &fx.pools_dir
                .join(fx.array_guid.to_hex())
                .join("config.json"),
        )
        .unwrap();
        assert!(cfg_done.meta.replacements.is_empty());

        boot_res.handle.fail("d0".into()).unwrap();
        let (r0, b0) = read_vdev(&boot_res.handle, 0, 0, 8192);
        assert_eq!(r0, 8192);
        assert_eq!(b0.unwrap(), vec![0x7E; 8192]);
        let (r1, b1) = read_vdev(&boot_res.handle, 0, 32 * 4096, 8192);
        assert_eq!(r1, 8192);
        assert_eq!(b1.unwrap(), vec![0xE7; 8192]);
        stop_clean(boot_res);
    }

    #[test]
    fn subscriber_receives_immediate_snapshot_when_background_job_finishes() {
        let fx = create_parity_meta_fixture("job_finish_snap", "jfsnap");
        let opts = StartOptions {
            host_config_dir: Some(fx.pools_dir.clone()),
            ..Default::default()
        };
        let boot =
            spawn_with_options(vec![fx.d0.clone(), fx.d1.clone(), fx.p0.clone()], opts).unwrap();
        boot.waiter.wait().unwrap();

        // Register a subscriber with NO periodic metrics/status intervals so
        // any Snapshot after the initial one must come from an explicit push!
        let queue = SubscriberQueue::new();
        boot.handle.register_subscriber(SubscriberRegistration {
            id: 77,
            since_event_seq: None,
            metrics_interval_ms: None,
            status_interval_ms: None,
            queue: queue.clone(),
        });

        let next_with_timeout = |q: &Arc<SubscriberQueue>| -> Option<StreamFrame> {
            smol::block_on(smol::future::race(async { q.next_frame().await }, async {
                smol::Timer::after(Duration::from_secs(3)).await;
                None
            }))
        };

        // Drain initial Snapshot.
        assert!(matches!(
            next_with_timeout(&queue),
            Some(StreamFrame::Snapshot(_))
        ));

        // 1. Run Verify -> must broadcast an immediate Snapshot with ops == [] and last_verify == Some.
        boot.handle.scrub_or_verify_rpc(true).unwrap().unwrap();
        let _ = wait_verify_done(&boot.handle);
        let mut saw_verify_snap = false;
        for _ in 0..10 {
            let Some(frame) = next_with_timeout(&queue) else {
                break;
            };
            if let StreamFrame::Snapshot(info) = frame
                && info.status.ops.is_empty()
                && info.status.last_verify.is_some()
            {
                saw_verify_snap = true;
                break;
            }
        }
        assert!(
            saw_verify_snap,
            "subscriber must receive an immediate Snapshot after verify finishes"
        );

        // 2. Run Scrub -> must broadcast an immediate Snapshot with ops == [] and last_scrub == Some.
        boot.handle.scrub_or_verify_rpc(false).unwrap().unwrap();
        let _ = wait_scrub_done(&boot.handle);
        let mut saw_scrub_snap = false;
        for _ in 0..10 {
            let Some(frame) = next_with_timeout(&queue) else {
                break;
            };
            if let StreamFrame::Snapshot(info) = frame
                && info.status.ops.is_empty()
                && info.status.last_scrub.is_some()
            {
                saw_scrub_snap = true;
                break;
            }
        }
        assert!(
            saw_scrub_snap,
            "subscriber must receive an immediate Snapshot after scrub finishes"
        );

        boot.handle.unregister_subscriber(77);
        stop_clean(boot);
    }
}
