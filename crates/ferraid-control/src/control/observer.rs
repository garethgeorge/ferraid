//! Dedicated observability thread (`ferraid-obs`) sitting cleanly on top of
//! [`PeekHandle`].
//!
//! All non-essential / QoL observability work lives here — strictly off the
//! `ferraid-coord` storage thread so guest IO, parity commits, and watchdog
//! heartbeats are never perturbed by telemetry, event fanout, or `/proc` reads:
//! - Bounded [`ArrayEvent`] ring (`CAP = 256`) and non-blocking
//!   [`SubscriberQueue`] fanout (`CAP = 64`, coalesced `Lagged` notices).
//! - Fixed `>= 1 s` floor cadence ([`OBS_MIN_INTERVAL_MS`] = `1_000 ms`; sub-1 s
//!   subscriber refresh requests are clamped up to `1_000 ms`).
//! - Rolling per-disk / per-vdev / array-wide rate & quantile deltas
//!   (`TickTelemetryPrev`) read lock-free from `Arc<AtomicDiskTelemetry>` and
//!   `Arc<GuestVdevTelemetry>`.
//! - Sliding-window 8-sample [`RateWindow`] throughput & ETA estimators for
//!   active background jobs (`Recovery`, `Rebuild`, `Scrub`, `Verify`).
//! - Demand-driven `/proc/self/mountinfo` polling: read ONLY when answering a
//!   `Status` RPC or while at least one `Subscribe` client is attached (zero
//!   wasted `/proc/self/mountinfo` reads when idle with 0 subscribers).

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use ferraid_core::array::{ArrayStats, OpKind};
use ferraid_core::disk::DiskMetrics;
use ferraid_core::disk_ref::DiskRef;
use ferraid_proto::rpc::{
    ArrayEvent, DiskTickSample, EventKind, MetricsTick, Severity, StatusInfo, StreamFrame,
    VdevMount, VdevStatus, VdevTickSample,
};
use ferraid_proto::status::{ArrayStatus, OpProgress};
use ferraid_proto::telemetry::{
    ArrayLiveTotals, DevIoClassHist, DiskLiveRates, DiskOsSnapshot, LatencyHist, RateWindow,
    compute_array_totals, compute_disk_os_snapshot, compute_guest_rates,
};

use ferraid_datapath::coordinator::peek::{CoreStateSnapshot, PeekHandle, TransitionEvent};
use ferraid_datapath::disk::mountinfo;

/// Per-subscriber bounded frame queue capacity.
pub const SUBSCRIBER_QUEUE_CAP: usize = 64;

/// Minimum refresh / tick cadence for `ferraid-obs` (`1_000 ms`); sub-1 s
/// subscriber intervals are clamped to this floor.
pub const OBS_MIN_INTERVAL_MS: u64 = 1_000;

/// Bounded in-memory event ring capacity.
const EVENT_RING_CAP: usize = 256;

/// Number of recent events embedded directly in [`StatusInfo::recent_events`].
const RECENT_EVENTS_COUNT: usize = 10;

/// Bounded wait for an observer round-trip RPC (`StatusInfo` / `Events`).
const OBS_RPC_TIMEOUT: Duration = Duration::from_secs(10);

// ---- Bounded Per-Subscriber Queue ------------------------------------------

struct SubQueueInner {
    frames: VecDeque<StreamFrame>,
    pending_lagged: u64,
    snapshot_sent: bool,
    closed: bool,
}

/// Bounded per-subscriber outbound frame queue (`CAP = 64`).
///
/// Producers (`ferraid-obs`) push frames without ever blocking. If a subscriber
/// falls behind and fills `cap`, oldest queued delta frames (`MetricsTick` /
/// `Event`) are evicted first (preserving an unsent initial `Snapshot`) and
/// `pending_lagged` is incremented so the reader emits a coalesced
/// [`StreamFrame::Lagged`] notice before resuming fresher frames.
pub struct SubscriberQueue {
    cap: usize,
    inner: Mutex<SubQueueInner>,
    notify_tx: smol::channel::Sender<()>,
    notify_rx: smol::channel::Receiver<()>,
}

impl SubscriberQueue {
    /// Construct a new bounded queue with default [`SUBSCRIBER_QUEUE_CAP`] (64).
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

    /// Non-blocking enqueue from `ferraid-obs`. Returns `false` if the
    /// subscriber has disconnected/closed so the bus prunes it.
    pub fn push(&self, frame: StreamFrame) -> bool {
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.closed {
                return false;
            }
            if inner.frames.len() < self.cap {
                inner.frames.push_back(frame);
            } else {
                // Evict oldest delta frame first (preserving an unsent initial
                // Snapshot if present); otherwise coalesce/drop front.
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
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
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
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.closed = true;
        }
        self.notify_tx.close();
    }

    pub fn is_closed(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).closed
    }
}

/// Registration payload submitted to `ferraid-obs` when a `Subscribe` client
/// attaches.
pub struct SubscriberRegistration {
    pub id: u64,
    pub since_event_seq: Option<u64>,
    pub metrics_interval_ms: Option<u64>,
    pub status_interval_ms: Option<u64>,
    pub queue: Arc<SubscriberQueue>,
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

/// Bounded in-memory event ring (`CAP = 256`) + non-blocking subscriber fanout
/// owned exclusively by `ferraid-obs`.
struct EventBus {
    boot_id: u64,
    started_at: Instant,
    ring: VecDeque<ArrayEvent>,
    next_seq: u64,
    subscribers: Vec<ActiveSubscriber>,
}

impl EventBus {
    fn new(boot_id: u64, started_at: Instant) -> Self {
        Self {
            boot_id,
            started_at,
            ring: VecDeque::with_capacity(EVENT_RING_CAP),
            next_seq: 1,
            subscribers: Vec::new(),
        }
    }

    fn subscriber_count(&self) -> usize {
        self.subscribers.len()
    }

    fn emit_with_timestamps(
        &mut self,
        severity: Severity,
        kind: EventKind,
        timestamp_unix_ms: u64,
        uptime_ms: u64,
    ) -> ArrayEvent {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let ev = ArrayEvent {
            seq,
            boot_id: self.boot_id,
            timestamp_unix_ms,
            uptime_ms,
            severity,
            kind,
        };
        if self.ring.len() >= EVENT_RING_CAP {
            self.ring.pop_front();
        }
        self.ring.push_back(ev.clone());
        self.subscribers
            .retain(|s| s.queue.push(StreamFrame::Event(ev.clone())));
        ev
    }

    fn emit_now(&mut self, severity: Severity, kind: EventKind) -> ArrayEvent {
        let timestamp_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let uptime_ms = self.started_at.elapsed().as_millis() as u64;
        self.emit_with_timestamps(severity, kind, timestamp_unix_ms, uptime_ms)
    }

    fn query(&self, since_seq: Option<u64>, limit: Option<usize>) -> (Vec<ArrayEvent>, u64) {
        let latest_seq = self.next_seq.saturating_sub(1);
        let mut filtered: Vec<ArrayEvent> = match since_seq {
            Some(since) => self
                .ring
                .iter()
                .filter(|e| e.seq > since)
                .cloned()
                .collect(),
            None => self.ring.iter().cloned().collect(),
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

    fn recent(&self, max: usize) -> Vec<ArrayEvent> {
        let skip = self.ring.len().saturating_sub(max);
        self.ring.iter().skip(skip).cloned().collect()
    }

    fn register_subscriber(
        &mut self,
        sub: SubscriberRegistration,
        initial: StatusInfo,
        now_ms: u64,
    ) {
        if !sub.queue.push(StreamFrame::Snapshot(Box::new(initial))) {
            return;
        }
        if let Some(since) = sub.since_event_seq {
            for ev in self.ring.iter().filter(|e| e.seq > since).cloned() {
                if !sub.queue.push(StreamFrame::Event(ev)) {
                    return;
                }
            }
        }
        // Hard >= 1 s floor: sub-1 s refresh is disabled to bound observer work.
        let metrics_interval_ms = sub
            .metrics_interval_ms
            .map(|ms| ms.max(OBS_MIN_INTERVAL_MS));
        let status_interval_ms = sub.status_interval_ms.map(|ms| ms.max(OBS_MIN_INTERVAL_MS));
        self.subscribers.retain(|s| s.id != sub.id);
        self.subscribers.push(ActiveSubscriber {
            id: sub.id,
            metrics_interval_ms,
            status_interval_ms,
            last_metrics_ms: now_ms,
            last_status_ms: now_ms,
            queue: sub.queue,
        });
    }

    fn unregister_subscriber(&mut self, id: u64) {
        self.subscribers.retain(|s| s.id != id);
    }

    fn broadcast_snapshot(&mut self, info: &StatusInfo) {
        if self.subscribers.is_empty() {
            return;
        }
        self.subscribers
            .retain(|s| s.queue.push(StreamFrame::Snapshot(Box::new(info.clone()))));
    }

    fn fanout_tick(
        &mut self,
        now_ms: u64,
        tick: &MetricsTick,
        build_status: impl FnOnce() -> StatusInfo,
    ) {
        if self.subscribers.is_empty() {
            return;
        }
        let need_snapshot = self.subscribers.iter().any(|s| {
            s.status_interval_ms
                .is_some_and(|iv| now_ms.saturating_sub(s.last_status_ms) >= iv)
        });
        let snapshot = if need_snapshot {
            Some(build_status())
        } else {
            None
        };
        self.subscribers.retain_mut(|s| {
            if let Some(iv) = s.metrics_interval_ms
                && now_ms.saturating_sub(s.last_metrics_ms) >= iv
            {
                if !s.queue.push(StreamFrame::MetricsTick(tick.clone())) {
                    return false;
                }
                s.last_metrics_ms = now_ms;
            }
            if let Some(iv) = s.status_interval_ms
                && now_ms.saturating_sub(s.last_status_ms) >= iv
                && let Some(ref info) = snapshot
            {
                if !s.queue.push(StreamFrame::Snapshot(Box::new(info.clone()))) {
                    return false;
                }
                s.last_status_ms = now_ms;
            }
            true
        });
    }

    fn close_all_subscribers(&mut self) {
        for s in self.subscribers.drain(..) {
            s.queue.close();
        }
    }
}

// ---- Rolling Telemetry Baseline & Observer State ---------------------------

struct TickTelemetryPrev {
    at_ms: u64,
    stats: ArrayStats,
    disk_metrics: BTreeMap<DiskRef, DiskMetrics>,
    disk_hists: BTreeMap<DiskRef, DevIoClassHist>,
    vdev_read_hists: Vec<LatencyHist>,
    vdev_write_hists: Vec<LatencyHist>,
    vdev_combined_hists: Vec<LatencyHist>,
}

enum ObserverCmd {
    StatusInfo {
        done: mpsc::Sender<StatusInfo>,
    },
    ArrayStatus {
        done: mpsc::Sender<ArrayStatus>,
    },
    Events {
        since_seq: Option<u64>,
        limit: Option<usize>,
        done: mpsc::Sender<(Vec<ArrayEvent>, u64)>,
    },
    RegisterSubscriber {
        sub: SubscriberRegistration,
    },
    UnregisterSubscriber {
        id: u64,
    },
    EmitEvent {
        severity: Severity,
        kind: EventKind,
    },
}

const fn op_kind_slot(kind: OpKind) -> usize {
    match kind {
        OpKind::Recovery => 0,
        OpKind::Rebuild => 1,
        OpKind::Scrub => 2,
        OpKind::Verify => 3,
        OpKind::IdleClear => 4,
    }
}

struct ObserverState {
    peek: PeekHandle,
    started_at: Instant,
    events: EventBus,
    job_rates: [Option<RateWindow>; 5],
    prev_tick: TickTelemetryPrev,
    latest_array_totals: ArrayLiveTotals,
    latest_disk_os: BTreeMap<DiskRef, DiskOsSnapshot>,
    latest_vdev_rates: Vec<DiskLiveRates>,
    last_vdev_mounts: Vec<Vec<VdevMount>>,
    last_vdev_bdev_paths: Vec<String>,
    mountinfo_polls: Arc<AtomicU64>,
}

impl ObserverState {
    fn new(peek: PeekHandle, mountinfo_polls: Arc<AtomicU64>) -> Self {
        let initial = peek.snapshot();
        let started_at = peek.started_at();
        let boot_id = peek.boot_id();

        let disk_metrics: BTreeMap<DiskRef, DiskMetrics> = initial
            .members
            .iter()
            .map(|m| (m.dref, m.metrics))
            .collect();
        let disk_hists: BTreeMap<DiskRef, DevIoClassHist> = initial
            .members
            .iter()
            .zip(initial.disk_telemetry.iter())
            .map(|(m, t)| (m.dref, t.hists_snapshot()))
            .collect();
        let vdev_read_hists: Vec<LatencyHist> = initial
            .vdevs
            .iter()
            .map(|v| v.guest_telemetry.read_snapshot())
            .collect();
        let vdev_write_hists: Vec<LatencyHist> = initial
            .vdevs
            .iter()
            .map(|v| v.guest_telemetry.write_snapshot())
            .collect();
        let vdev_combined_hists: Vec<LatencyHist> = initial
            .vdevs
            .iter()
            .map(|v| v.guest_telemetry.combined_snapshot())
            .collect();
        let vdev_count = initial.vdevs.len();
        let last_vdev_bdev_paths = initial.vdevs.iter().map(|v| v.bdev_path.clone()).collect();

        Self {
            peek,
            started_at,
            events: EventBus::new(boot_id, started_at),
            job_rates: [None, None, None, None, None],
            prev_tick: TickTelemetryPrev {
                at_ms: 0,
                stats: initial.stats,
                disk_metrics,
                disk_hists,
                vdev_read_hists,
                vdev_write_hists,
                vdev_combined_hists,
            },
            latest_array_totals: ArrayLiveTotals::default(),
            latest_disk_os: BTreeMap::new(),
            latest_vdev_rates: vec![DiskLiveRates::default(); vdev_count],
            last_vdev_mounts: Vec::new(),
            last_vdev_bdev_paths,
            mountinfo_polls,
        }
    }

    fn uptime_ms(&self, now: Instant) -> u64 {
        now.saturating_duration_since(self.started_at).as_millis() as u64
    }

    fn live_mounts_for_bdev(&self, bdev_path: &str) -> Vec<VdevMount> {
        if bdev_path.is_empty() {
            return Vec::new();
        }
        self.mountinfo_polls.fetch_add(1, Ordering::Relaxed);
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

    fn sync_vdev_baseline_if_changed(&mut self, snap: &CoreStateSnapshot) {
        let cur_paths: Vec<String> = snap.vdevs.iter().map(|v| v.bdev_path.clone()).collect();
        if cur_paths != self.last_vdev_bdev_paths {
            self.last_vdev_bdev_paths = cur_paths;
            self.latest_vdev_rates = vec![DiskLiveRates::default(); snap.vdevs.len()];
            self.prev_tick.vdev_read_hists = snap
                .vdevs
                .iter()
                .map(|v| v.guest_telemetry.read_snapshot())
                .collect();
            self.prev_tick.vdev_write_hists = snap
                .vdevs
                .iter()
                .map(|v| v.guest_telemetry.write_snapshot())
                .collect();
            self.prev_tick.vdev_combined_hists = snap
                .vdevs
                .iter()
                .map(|v| v.guest_telemetry.combined_snapshot())
                .collect();
            self.last_vdev_mounts.clear();
        }
    }

    /// Update 8-sample [`RateWindow`]s for active jobs in `snap` and build wire
    /// [`OpProgress`] entries.
    fn compute_active_ops(&mut self, snap: &CoreStateSnapshot) -> Vec<OpProgress> {
        let mut active_slots = [false; 5];
        for j in &snap.active_jobs {
            active_slots[op_kind_slot(j.snapshot.progress().kind)] = true;
        }
        for (slot, active) in active_slots.iter().enumerate() {
            if !active {
                self.job_rates[slot] = None;
            }
        }

        let mut ops = Vec::with_capacity(snap.active_jobs.len());
        for raw in &snap.active_jobs {
            let p = raw.snapshot.progress();
            let cursor_bytes = p.cursor.saturating_mul(raw.unit_bytes);
            let slot = op_kind_slot(p.kind);
            let rw = self.job_rates[slot]
                .get_or_insert_with(|| RateWindow::with_start(cursor_bytes, raw.elapsed_ms));
            rw.observe_with_pause(cursor_bytes, raw.elapsed_ms, raw.paused);
            let remaining_bytes = p
                .total
                .saturating_sub(p.cursor)
                .saturating_mul(raw.unit_bytes);
            let rate = rw.compute(remaining_bytes);
            ops.push(raw.to_op_progress(rate));
        }
        ops
    }

    fn emit_transition(&mut self, ev: TransitionEvent) {
        self.events
            .emit_with_timestamps(ev.severity, ev.kind, ev.timestamp_unix_ms, ev.uptime_ms);
    }

    fn build_array_status(&mut self, snap: &CoreStateSnapshot) -> ArrayStatus {
        let ops = self.compute_active_ops(snap);
        snap.to_array_status_with_ops(ops)
    }

    /// Assemble full Protocol v2 [`StatusInfo`] directly from `PeekHandle` +
    /// lock-free `AtomicDiskTelemetry` + `GuestVdevTelemetry` + on-demand
    /// `/proc/self/mountinfo`.
    fn build_status_info(&mut self, now: Instant, include_mounts: bool) -> StatusInfo {
        let snap = self.peek.snapshot();
        self.sync_vdev_baseline_if_changed(&snap);
        let status = self.build_array_status(&snap);

        let disk_os: Vec<DiskOsSnapshot> = snap
            .members
            .iter()
            .zip(snap.disk_telemetry.iter())
            .map(|(m, telem)| {
                let live = telem.snapshot(now);
                let mut os = self
                    .latest_disk_os
                    .get(&m.dref)
                    .copied()
                    .unwrap_or_default();
                os.lat = live.hists;
                os.last_error_age_ms = live.last_error_age_ms;
                os
            })
            .collect();

        let vdevs: Vec<VdevStatus> = snap
            .vdevs
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let mounts = if include_mounts {
                    self.live_mounts_for_bdev(&v.bdev_path)
                } else {
                    self.last_vdev_mounts.get(i).cloned().unwrap_or_default()
                };
                VdevStatus {
                    name: v.name.clone(),
                    dev_id: v.dev_id,
                    bdev_path: v.bdev_path.clone(),
                    symlink_path: v.symlink_path.clone(),
                    size_bytes: v.size_bytes,
                    mounts,
                    guest_lat: v.guest_telemetry.combined_snapshot(),
                    guest_rates: self.latest_vdev_rates.get(i).copied().unwrap_or_default(),
                }
            })
            .collect();

        StatusInfo {
            version: env!("CARGO_PKG_VERSION").to_string(),
            pid: std::process::id(),
            boot_id: snap.boot_id,
            uptime_secs: now.saturating_duration_since(snap.started_at).as_secs(),
            status,
            array_totals: self.latest_array_totals,
            disk_os,
            vdevs,
            recent_events: self.events.recent(RECENT_EVENTS_COUNT),
        }
    }

    fn handle_cmd(&mut self, cmd: ObserverCmd) {
        let now = Instant::now();
        match cmd {
            ObserverCmd::StatusInfo { done } => {
                // Serving a Status RPC always queries live mountinfo.
                let info = self.build_status_info(now, true);
                let _ = done.send(info);
            }
            ObserverCmd::ArrayStatus { done } => {
                let snap = self.peek.snapshot();
                let st = self.build_array_status(&snap);
                let _ = done.send(st);
            }
            ObserverCmd::Events {
                since_seq,
                limit,
                done,
            } => {
                let _ = done.send(self.events.query(since_seq, limit));
            }
            ObserverCmd::RegisterSubscriber { sub } => {
                let initial = self.build_status_info(now, true);
                // Seed mount baseline from the initial snapshot so the first
                // tick does not emit a synthetic MountChanged event.
                self.last_vdev_mounts = initial.vdevs.iter().map(|v| v.mounts.clone()).collect();
                let now_ms = self.uptime_ms(now);
                self.events.register_subscriber(sub, initial, now_ms);
            }
            ObserverCmd::UnregisterSubscriber { id } => {
                self.events.unregister_subscriber(id);
            }
            ObserverCmd::EmitEvent { severity, kind } => {
                self.events.emit_now(severity, kind);
            }
        }
    }

    /// Periodic `>= 1 s` observability tick: sample rolling deltas from
    /// `PeekHandle` + lock-free atomic histograms, poll `/proc/self/mountinfo`
    /// ONLY when `subscriber_count > 0`, and fan out due `MetricsTick` /
    /// `Snapshot` frames.
    fn on_tick(&mut self, now: Instant, now_ms: u64) {
        let snap = self.peek.snapshot();
        self.sync_vdev_baseline_if_changed(&snap);

        let curr_stats = snap.stats;
        let curr_metrics_map: BTreeMap<DiskRef, DiskMetrics> =
            snap.members.iter().map(|m| (m.dref, m.metrics)).collect();

        let mut curr_hists_map: BTreeMap<DiskRef, DevIoClassHist> = BTreeMap::new();
        let mut curr_err_ages: BTreeMap<DiskRef, Option<u64>> = BTreeMap::new();
        for (m, telem) in snap.members.iter().zip(snap.disk_telemetry.iter()) {
            let s = telem.snapshot(now);
            curr_hists_map.insert(m.dref, s.hists);
            curr_err_ages.insert(m.dref, s.last_error_age_ms);
        }

        let curr_vdev_read: Vec<LatencyHist> = snap
            .vdevs
            .iter()
            .map(|v| v.guest_telemetry.read_snapshot())
            .collect();
        let curr_vdev_write: Vec<LatencyHist> = snap
            .vdevs
            .iter()
            .map(|v| v.guest_telemetry.write_snapshot())
            .collect();
        let curr_vdev_combined: Vec<LatencyHist> = snap
            .vdevs
            .iter()
            .map(|v| v.guest_telemetry.combined_snapshot())
            .collect();

        let dt_ms = now_ms.saturating_sub(self.prev_tick.at_ms);

        let mut delta_dev_lat = LatencyHist::default();
        let mut new_disk_os: BTreeMap<DiskRef, DiskOsSnapshot> = BTreeMap::new();
        for (&dref, &cm) in &curr_metrics_map {
            let pm = self
                .prev_tick
                .disk_metrics
                .get(&dref)
                .copied()
                .unwrap_or_default();
            let ch = curr_hists_map.get(&dref).copied().unwrap_or_default();
            let ph = self
                .prev_tick
                .disk_hists
                .get(&dref)
                .copied()
                .unwrap_or_default();
            let err_age = curr_err_ages.get(&dref).copied().flatten();
            let os = compute_disk_os_snapshot(&pm, &cm, &ph, &ch, dt_ms, err_age);
            delta_dev_lat.merge_in_place(
                &ch.dev_combined_hist()
                    .saturating_sub(&ph.dev_combined_hist()),
            );
            new_disk_os.insert(dref, os);
        }

        let mut delta_guest_lat = LatencyHist::default();
        let mut new_vdev_rates: Vec<DiskLiveRates> = Vec::with_capacity(snap.vdevs.len());
        for i in 0..snap.vdevs.len() {
            let dref = DiskRef::Data(i as u32);
            let pm = self
                .prev_tick
                .disk_metrics
                .get(&dref)
                .copied()
                .unwrap_or_default();
            let cm = curr_metrics_map.get(&dref).copied().unwrap_or_default();
            let pr = self
                .prev_tick
                .vdev_read_hists
                .get(i)
                .copied()
                .unwrap_or_default();
            let cr = curr_vdev_read.get(i).copied().unwrap_or_default();
            let pw = self
                .prev_tick
                .vdev_write_hists
                .get(i)
                .copied()
                .unwrap_or_default();
            let cw = curr_vdev_write.get(i).copied().unwrap_or_default();
            let pc = self
                .prev_tick
                .vdev_combined_hists
                .get(i)
                .copied()
                .unwrap_or_default();
            let cc = curr_vdev_combined.get(i).copied().unwrap_or_default();
            delta_guest_lat.merge_in_place(&cc.saturating_sub(&pc));
            new_vdev_rates.push(compute_guest_rates(&pm, &cm, &pr, &cr, &pw, &cw, dt_ms));
        }

        let totals = compute_array_totals(
            &self.prev_tick.stats,
            &curr_stats,
            dt_ms,
            (!delta_guest_lat.is_empty()).then_some(&delta_guest_lat),
            (!delta_dev_lat.is_empty()).then_some(&delta_dev_lat),
        );

        self.latest_array_totals = totals;
        self.latest_disk_os = new_disk_os.clone();
        self.latest_vdev_rates = new_vdev_rates.clone();
        self.prev_tick = TickTelemetryPrev {
            at_ms: now_ms,
            stats: curr_stats,
            disk_metrics: curr_metrics_map.clone(),
            disk_hists: curr_hists_map,
            vdev_read_hists: curr_vdev_read,
            vdev_write_hists: curr_vdev_write,
            vdev_combined_hists: curr_vdev_combined,
        };

        let ops = self.compute_active_ops(&snap);

        // Zero wasted `/proc/self/mountinfo` reads or tick serialization when
        // no `Subscribe` clients are attached!
        if self.events.subscriber_count() == 0 {
            return;
        }

        // Poll live mounts while subscribers are active and emit MountChanged.
        if !snap.vdevs.is_empty() {
            if self.last_vdev_mounts.len() != snap.vdevs.len() {
                self.last_vdev_mounts = snap
                    .vdevs
                    .iter()
                    .map(|v| self.live_mounts_for_bdev(&v.bdev_path))
                    .collect();
            } else {
                let mut mount_changed = false;
                for (i, v) in snap.vdevs.iter().enumerate() {
                    let cur = self.live_mounts_for_bdev(&v.bdev_path);
                    if cur != self.last_vdev_mounts[i] {
                        mount_changed = true;
                        self.last_vdev_mounts[i] = cur.clone();
                        self.events.emit_now(
                            Severity::Info,
                            EventKind::MountChanged {
                                vdev: v.name.clone(),
                                mounts: cur,
                            },
                        );
                    }
                }
                if mount_changed {
                    let info = self.build_status_info(now, false);
                    self.events.broadcast_snapshot(&info);
                }
            }
        }

        let disks: Vec<DiskTickSample> = snap
            .members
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
            uptime_ms: now_ms,
            config_seqno: snap.config_seqno,
            dirty_regions: snap.dirty_regions,
            array_totals: totals,
            disks,
            vdevs,
            ops,
        };

        // Re-check need_snapshot before calling `build_status_info` to avoid
        // redundant work when subscribers only want `MetricsTick`.
        let need_snapshot = self.events.subscribers.iter().any(|s| {
            s.status_interval_ms
                .is_some_and(|iv| now_ms.saturating_sub(s.last_status_ms) >= iv)
        });
        let periodic_snap = if need_snapshot {
            Some(self.build_status_info(now, false))
        } else {
            None
        };
        self.events.fanout_tick(now_ms, &tick, || {
            periodic_snap.expect("precomputed when need_snapshot was true")
        });
    }
}

// ---- Public Observer Thread & Cloneable Handle -----------------------------

/// Cheaply cloneable RPC handle to the dedicated `ferraid-obs` thread.
///
/// Serves `StatusInfo`, `ArrayStatus`, `Events`, and `Subscribe` /
/// `Unsubscribe` completely off `ferraid-coord`.
#[derive(Clone)]
pub struct ObserverHandle {
    peek: PeekHandle,
    cmds: Arc<Mutex<VecDeque<ObserverCmd>>>,
    mountinfo_polls: Arc<AtomicU64>,
}

impl ObserverHandle {
    fn send_cmd(&self, cmd: ObserverCmd) {
        self.cmds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(cmd);
        self.peek.wake_observers();
    }

    /// Sample full Protocol v2 [`StatusInfo`] including live lock-free OS
    /// histograms, rolling rates, attached vdevs + live mounts, and recent
    /// events.
    pub fn status_info(&self) -> Result<StatusInfo> {
        let (tx, rx) = mpsc::channel();
        self.send_cmd(ObserverCmd::StatusInfo { done: tx });
        rx.recv_timeout(OBS_RPC_TIMEOUT)
            .context("observer did not respond to StatusInfo")
    }

    /// Sample [`ArrayStatus`] with observer-computed sliding-window job rates.
    pub fn array_status(&self) -> Result<ArrayStatus> {
        let (tx, rx) = mpsc::channel();
        self.send_cmd(ObserverCmd::ArrayStatus { done: tx });
        rx.recv_timeout(OBS_RPC_TIMEOUT)
            .context("observer did not respond to ArrayStatus")
    }

    /// Query events from the bounded event ring (`CAP = 256`).
    pub fn events(
        &self,
        since_seq: Option<u64>,
        limit: Option<usize>,
    ) -> Result<(Vec<ArrayEvent>, u64)> {
        let (tx, rx) = mpsc::channel();
        self.send_cmd(ObserverCmd::Events {
            since_seq,
            limit,
            done: tx,
        });
        rx.recv_timeout(OBS_RPC_TIMEOUT)
            .context("observer did not respond to Events")
    }

    /// Register a `Subscribe` stream client (immediately pushes initial
    /// `Snapshot` + missed events and begins `>= 1 s` tick fanout).
    pub fn register_subscriber(&self, sub: SubscriberRegistration) {
        self.send_cmd(ObserverCmd::RegisterSubscriber { sub });
    }

    /// Unregister a disconnected `Subscribe` client.
    pub fn unregister_subscriber(&self, id: u64) {
        self.send_cmd(ObserverCmd::UnregisterSubscriber { id });
    }

    /// Emit an operational event directly into the observer event ring.
    pub fn emit_event(&self, severity: Severity, kind: EventKind) {
        self.send_cmd(ObserverCmd::EmitEvent { severity, kind });
    }

    /// Number of `/proc/self/mountinfo` reads performed so far (diagnostic and
    /// test counter verifying zero reads when idle with 0 subscribers).
    pub fn mountinfo_poll_count(&self) -> u64 {
        self.mountinfo_polls.load(Ordering::Relaxed)
    }
}

/// Owning handle to the running `ferraid-obs` thread.
///
/// Calling [`Self::shutdown`] (or dropping [`Observer`]) signals the thread to
/// close all active subscriber queues, wake immediately, and join cleanly so
/// threads never leak across pool restarts or tests.
pub struct Observer {
    handle: ObserverHandle,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl Observer {
    /// Spawn the dedicated `ferraid-obs` thread observing `peek`.
    pub fn spawn(peek: PeekHandle) -> Result<Self> {
        let cmds = Arc::new(Mutex::new(VecDeque::<ObserverCmd>::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let mountinfo_polls = Arc::new(AtomicU64::new(0));

        let handle = ObserverHandle {
            peek: peek.clone(),
            cmds: Arc::clone(&cmds),
            mountinfo_polls: Arc::clone(&mountinfo_polls),
        };

        let thread_cmds = Arc::clone(&cmds);
        let thread_stop = Arc::clone(&stop);
        let thread_polls = Arc::clone(&mountinfo_polls);
        let join = std::thread::Builder::new()
            .name("ferraid-obs".into())
            .spawn(move || {
                run_observer(peek, thread_cmds, thread_stop, thread_polls);
            })
            .context("spawn ferraid-obs thread")?;

        Ok(Self {
            handle,
            stop,
            join: Some(join),
        })
    }

    /// Clone a lightweight [`ObserverHandle`] for IPC handlers or callers.
    pub fn handle(&self) -> ObserverHandle {
        self.handle.clone()
    }

    pub fn status_info(&self) -> Result<StatusInfo> {
        self.handle.status_info()
    }

    pub fn events(
        &self,
        since_seq: Option<u64>,
        limit: Option<usize>,
    ) -> Result<(Vec<ArrayEvent>, u64)> {
        self.handle.events(since_seq, limit)
    }

    pub fn register_subscriber(&self, sub: SubscriberRegistration) {
        self.handle.register_subscriber(sub);
    }

    pub fn unregister_subscriber(&self, id: u64) {
        self.handle.unregister_subscriber(id);
    }

    pub fn mountinfo_poll_count(&self) -> u64 {
        self.handle.mountinfo_poll_count()
    }

    /// Synchronously stop and join the `ferraid-obs` thread.
    pub fn shutdown(mut self) {
        self.do_shutdown();
    }

    fn do_shutdown(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.handle.peek.wake_observers();
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for Observer {
    fn drop(&mut self) {
        self.do_shutdown();
    }
}

fn drain_cmds(cmds: &Mutex<VecDeque<ObserverCmd>>) -> Vec<ObserverCmd> {
    cmds.lock()
        .unwrap_or_else(|e| e.into_inner())
        .drain(..)
        .collect()
}

fn has_pending_cmds(cmds: &Mutex<VecDeque<ObserverCmd>>) -> bool {
    !cmds.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

fn run_observer(
    peek: PeekHandle,
    cmds: Arc<Mutex<VecDeque<ObserverCmd>>>,
    stop: Arc<AtomicBool>,
    mountinfo_polls: Arc<AtomicU64>,
) {
    let mut state = ObserverState::new(peek.clone(), mountinfo_polls);
    let tick_period = Duration::from_millis(OBS_MIN_INTERVAL_MS);
    let mut last_tick_at = Instant::now();
    let mut seen_broadcast_seq = 0u64;

    loop {
        // 1. Drain all queued storage transitions FIRST so subsequent Status /
        //    Events / Subscribe commands always observe up-to-date events.
        let (transitions, mut need_broadcast, seen_wake_seq) =
            peek.drain_transitions(&mut seen_broadcast_seq);
        for ev in transitions {
            if ev.broadcast_snapshot {
                need_broadcast = true;
            }
            state.emit_transition(ev);
        }

        // 2. Service all pending observer RPC commands.
        for cmd in drain_cmds(&cmds) {
            state.handle_cmd(cmd);
        }

        // 3. Honor shutdown cleanly after draining final commands.
        if stop.load(Ordering::Acquire) {
            state.events.close_all_subscribers();
            return;
        }

        let now = Instant::now();

        // 4. Broadcast an immediate Snapshot on state/job/config transitions
        //    whenever subscribers are attached.
        if need_broadcast && state.events.subscriber_count() > 0 {
            let info = state.build_status_info(now, false);
            state.events.broadcast_snapshot(&info);
        }

        // 5. Run the >= 1 s rolling-rate + subscriber fanout tick.
        if now.duration_since(last_tick_at) >= tick_period {
            let now_ms = state.uptime_ms(now);
            state.on_tick(now, now_ms);
            last_tick_at = now;
        }

        // 6. Park on PeekHandle's condvar until the next 1 s tick OR an
        //    immediate transition / RPC / shutdown wakeup.
        if !stop.load(Ordering::Acquire) && !has_pending_cmds(&cmds) {
            let elapsed = Instant::now().saturating_duration_since(last_tick_at);
            let wait = tick_period.saturating_sub(elapsed);
            peek.wait_for_activity(wait, seen_broadcast_seq, seen_wake_seq);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_core::array::{DiskHealth, OpUnit, Progress, ScrubReport};
    use ferraid_core::meta::{Guid, MemberRole, MemberState, MetadataMode, ParityScheme};
    use ferraid_proto::status::{ArrayState, LiveJobSnapshot, MemberStatus, MetadataStatus};
    use ferraid_proto::telemetry::IoClass;

    use ferraid_datapath::coordinator::{AttachedVdevBinding, RawJobProgress};
    use ferraid_datapath::io::metered_dev::{AtomicDiskTelemetry, GuestVdevTelemetry};

    fn sample_peek(
        started_at: Instant,
        disk_telem: Arc<AtomicDiskTelemetry>,
        guest_telem: Arc<GuestVdevTelemetry>,
    ) -> PeekHandle {
        let snap = CoreStateSnapshot {
            snapshot_version: 1,
            boot_id: 42,
            started_at,
            array_name: "obspool".into(),
            array_guid: Guid([0x11; 32]),
            config_seqno: 1,
            state: ArrayState::Healthy,
            stats: ArrayStats::default(),
            dirty_regions: 0,
            members: vec![MemberStatus {
                name: "d0".into(),
                guid: Guid([0x22; 32]),
                role: MemberRole::Data,
                state: MemberState::Ok,
                dref: DiskRef::Data(0),
                dev_path: "/dev/null".into(),
                health: DiskHealth::Healthy,
                size_bytes: 16 << 20,
                metrics: DiskMetrics::default(),
                slot: None,
                io_offset: 0,
                failure_reason: None,
            }],
            disk_telemetry: vec![disk_telem],
            active_jobs: Vec::new(),
            last_rebuild: None,
            last_scrub: None,
            last_verify: None,
            last_recovery: None,
            last_idle_clear: None,
            granule_size: 4096,
            region_size: 65536,
            parity_cover: 16 << 20,
            metadata_mode: MetadataMode::Gpt,
            metadata: MetadataStatus::default(),
            parity_scheme: ParityScheme::Native,
            read_only: false,
            intent_degraded: false,
            intent_degraded_members: Vec::new(),
            warnings: Vec::new(),
            config_redundancy_warning: None,
            vdevs: vec![AttachedVdevBinding {
                name: "d0".into(),
                dev_id: 0,
                bdev_path: "/dev/null".into(),
                symlink_path: None,
                size_bytes: 16 << 20,
                guest_telemetry: guest_telem,
            }],
            user_recovery_unavailable: false,
        };
        PeekHandle::new(snap)
    }

    #[test]
    fn event_bus_enforces_1s_floor_clamping_for_all_subscribers() {
        let started_at = Instant::now();
        let disk_telem = Arc::new(AtomicDiskTelemetry::new(started_at));
        let guest_telem = Arc::new(GuestVdevTelemetry::new());
        let peek = sample_peek(started_at, disk_telem, guest_telem);
        let mut obs = ObserverState::new(peek, Arc::new(AtomicU64::new(0)));
        let initial = obs.build_status_info(Instant::now(), false);

        obs.events.register_subscriber(
            SubscriberRegistration {
                id: 1,
                since_event_seq: None,
                metrics_interval_ms: Some(100),
                status_interval_ms: Some(250),
                queue: SubscriberQueue::new(),
            },
            initial.clone(),
            0,
        );
        obs.events.register_subscriber(
            SubscriberRegistration {
                id: 2,
                since_event_seq: None,
                metrics_interval_ms: Some(500),
                status_interval_ms: Some(2500),
                queue: SubscriberQueue::new(),
            },
            initial,
            0,
        );

        let sub1 = obs.events.subscribers.iter().find(|s| s.id == 1).unwrap();
        assert_eq!(sub1.metrics_interval_ms, Some(OBS_MIN_INTERVAL_MS));
        assert_eq!(sub1.status_interval_ms, Some(OBS_MIN_INTERVAL_MS));

        let sub2 = obs.events.subscribers.iter().find(|s| s.id == 2).unwrap();
        assert_eq!(sub2.metrics_interval_ms, Some(OBS_MIN_INTERVAL_MS));
        assert_eq!(sub2.status_interval_ms, Some(2500));
    }

    #[test]
    fn observer_does_not_poll_mountinfo_when_idle_with_zero_subscribers() {
        let started_at = Instant::now();
        let disk_telem = Arc::new(AtomicDiskTelemetry::new(started_at));
        let guest_telem = Arc::new(GuestVdevTelemetry::new());
        let peek = sample_peek(started_at, disk_telem, guest_telem);

        let obs = Observer::spawn(peek).unwrap();
        // Wait past one full 1 s observer tick with 0 subscribers.
        std::thread::sleep(Duration::from_millis(1200));
        assert_eq!(
            obs.mountinfo_poll_count(),
            0,
            "ferraid-obs must not read /proc/self/mountinfo when idle with 0 subscribers"
        );

        // Serving an explicit Status RPC reads mountinfo on demand.
        let info = obs.status_info().unwrap();
        assert_eq!(info.vdevs.len(), 1);
        assert!(
            obs.mountinfo_poll_count() >= 1,
            "Status RPC must poll mountinfo on demand"
        );
        obs.shutdown();
    }

    #[test]
    fn observer_drains_transitions_reads_live_atomics_and_computes_job_rates() {
        let started_at = Instant::now();
        let disk_telem = Arc::new(AtomicDiskTelemetry::new(started_at));
        let guest_telem = Arc::new(GuestVdevTelemetry::new());
        let peek = sample_peek(
            started_at,
            Arc::clone(&disk_telem),
            Arc::clone(&guest_telem),
        );
        let obs = Observer::spawn(peek.clone()).unwrap();

        // Record lock-free OS and guest latency directly without messaging any thread.
        disk_telem.record_write_us(IoClass::Data, 150);
        guest_telem.write.record_us(220);

        // Publish a running Scrub job and a transition event.
        let mut s = (*peek.snapshot()).clone();
        s.active_jobs = vec![RawJobProgress {
            snapshot: LiveJobSnapshot::Scrub(ScrubReport {
                progress: Progress {
                    kind: OpKind::Scrub,
                    unit: OpUnit::Granules,
                    cursor: 100,
                    total: 1000,
                    done: false,
                },
                clean: 100,
                repaired_parity: 0,
                repairs: Default::default(),
                aborted: false,
            }),
            unit_bytes: 4096,
            elapsed_ms: 1000,
            paused: false,
            cancellable: true,
        }];
        peek.publish_core_snapshot(s);
        peek.record_transition(
            Severity::Info,
            EventKind::JobStarted { op: OpKind::Scrub },
            true,
        );

        let info = obs.status_info().unwrap();
        assert_eq!(info.boot_id, 42);
        assert_eq!(info.disk_os[0].lat.class(IoClass::Data).write.count, 1);
        assert_eq!(info.vdevs[0].guest_lat.count, 1);
        assert_eq!(info.status.ops.len(), 1);

        let (evs, latest_seq) = obs.events(None, None).unwrap();
        assert_eq!(latest_seq, 1);
        assert!(matches!(
            evs[0].kind,
            EventKind::JobStarted { op: OpKind::Scrub }
        ));

        obs.shutdown();
    }
}
