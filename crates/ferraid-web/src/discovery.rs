//! Linux `inotify` pool discovery and persistent Protocol v2 `Subscribe`
//! multiplexer (Design 02 §6.1).
//!
//! Watches `<run_dir>/pools/` and `<var_dir>/pools/` via `libc::inotify_init1`
//! integrated with `tokio::io::unix::AsyncFd` (plus a lightweight periodic
//! reconcile fallback):
//! - Stopped local pools are loaded from `<var_dir>/pools/*/config.json` and
//!   strictly verified via [`ConfigEnvelope::verify`] (`canonical_meta_hash`).
//! - Live pools are discovered from `<run_dir>/pools/*/{pool.sock,meta.json}`
//!   and each gets ONE persistent asynchronous Protocol v2 `Subscribe` UDS
//!   connection feeding an in-memory cache and a shared
//!   `tokio::sync::broadcast` hub for browser SSE and WebSocket clients.
//! - **Recovery continuity:** when a pool worker restarts via
//!   `UBLK_F_USER_RECOVERY` (`pool.sock` inode or `meta.json` `boot_id`
//!   changes, or UDS resets), the per-pool task reconnects automatically and
//!   forwards fresh frames over the SAME broadcast channel without closing
//!   any browser SSE/WebSocket streams.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::CString;
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use ferraid_common::array::DiskHealth;
use ferraid_common::config_store::{ConfigEnvelope, canonical_meta_hash};
use ferraid_common::meta::{MemberRole, MemberState, MetadataMode, ParityScheme};
use ferraid_common::rpc::{
    ArrayEvent, ArrayLiveTotals, ArrayState, ConfirmFlags, MetadataStatus, MetricsTick, OpProgress,
    PoolWarning, StatusInfo, StreamFrame,
};
use serde::{Deserialize, Serialize};
use tokio::io::unix::AsyncFd;
use tokio::sync::{Notify, broadcast, watch};
use tokio::task::JoinHandle;

use crate::client::{ClientError, UdsSubscribeStream};

/// Bounded per-pool in-memory event ring capacity (matches coordinator cap).
pub const EVENT_RING_CAP: usize = 256;
/// Broadcast channel capacity for multiplexed SSE/WebSocket streaming.
pub const STREAM_BROADCAST_CAP: usize = 512;
/// Maximum cached plan routing hints retained in memory.
const PLAN_ROUTE_CACHE_CAP: usize = 64;
/// Default periodic reconcile fallback cadence alongside `inotify`.
pub const DEFAULT_RECONCILE_INTERVAL: Duration = Duration::from_millis(500);

const POOLS_SUBDIR: &str = "pools";
const POOL_SOCK_FILENAME: &str = "pool.sock";
const META_JSON_FILENAME: &str = "meta.json";
const CONFIG_JSON_FILENAME: &str = "config.json";
const ADMIN_SOCK_FILENAME: &str = "admin.sock";

/// Atomic runtime metadata stored in `<run_dir>/pools/<guid>/meta.json`
/// (matches `ferraidd::pool_lock::RuntimeMeta`, Design 02 §2.2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeMeta {
    pub pool_guid: String,
    pub pool_name: String,
    pub pid: u32,
    pub boot_id: u64,
    pub protocol_version: u32,
    pub started_at_unix: u64,
}

/// Member summary for a stopped pool read from `<var_dir>/pools/*/config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoppedMemberInfo {
    pub name: String,
    pub guid: String,
    pub role: MemberRole,
    pub state: MemberState,
    pub usable_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<u32>,
    #[serde(default)]
    pub io_offset: u64,
}

/// Offline pool metadata derived from a verified `<var_dir>/pools/*/config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoppedPoolInfo {
    pub online: bool,
    pub pool_guid: String,
    pub pool_name: String,
    pub config_seqno: u64,
    pub metadata_mode: MetadataMode,
    pub parity_scheme: ParityScheme,
    pub granule_size: u64,
    pub region_size: u64,
    pub members: Vec<StoppedMemberInfo>,
    pub config_path: String,
}

/// Compact summary of a live pool returned in `GET /api/v1/pools`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LivePoolSummary {
    pub online: bool,
    pub connected: bool,
    pub pool_guid: String,
    pub pool_name: String,
    pub pid: u32,
    pub boot_id: u64,
    pub uptime_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<ArrayState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parity_scheme: Option<ParityScheme>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata_mode: Option<MetadataMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<MetadataStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_seqno: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dirty_regions: Option<u64>,
    #[serde(default)]
    pub intent_degraded: bool,
    #[serde(default)]
    pub read_only: bool,
    pub member_count: usize,
    pub healthy_members: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<PoolWarning>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ops: Vec<OpProgress>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub array_totals: Option<ArrayLiveTotals>,
}

/// Multiplexed streaming frame broadcast to browser SSE (`/api/v1/stream`) and
/// WebSocket (`/api/v1/ws`) clients.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolStreamEnvelope {
    pub pool_guid: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pool_name: Option<String>,
    #[serde(flatten)]
    pub frame: StreamFrame,
}

/// Cached routing & confirmation metadata recorded on `POST /api/v1/plan` for
/// subsequent `POST /api/v1/execute`.
#[derive(Debug, Clone)]
pub struct PlanRouteHint {
    pub plan_token: String,
    pub target_sock: PathBuf,
    pub is_admin_sock: bool,
    pub required_confirmations: ConfirmFlags,
}

/// Resolved pool entry returned when looking up `{guid}` or `target_pool`.
#[derive(Debug, Clone)]
pub enum ResolvedPool {
    Live {
        pool_guid: String,
        sock_path: PathBuf,
        status: Option<Box<StatusInfo>>,
        events: Vec<ArrayEvent>,
        latest_event_seq: u64,
    },
    Stopped(StoppedPoolInfo),
}

struct LivePoolEntry {
    pool_guid: String,
    sock_path: PathBuf,
    meta: Option<RuntimeMeta>,
    sock_ino: Option<u64>,
    connected: bool,
    latest_status: Option<StatusInfo>,
    latest_status_seq: u64,
    latest_tick: Option<MetricsTick>,
    latest_tick_seq: u64,
    frame_seq: u64,
    events: VecDeque<ArrayEvent>,
    latest_event_seq: u64,
    reconnect_notify: Arc<Notify>,
    shutdown_tx: watch::Sender<bool>,
    task_handle: Option<JoinHandle<()>>,
}

impl LivePoolEntry {
    fn next_frame_seq(&mut self) -> u64 {
        self.frame_seq = self.frame_seq.saturating_add(1);
        self.frame_seq
    }

    fn record_status(&mut self, info: StatusInfo) {
        let seq = self.next_frame_seq();
        self.latest_status = Some(info);
        self.latest_status_seq = seq;
        self.latest_tick = None;
    }

    fn record_tick(&mut self, tick: MetricsTick) {
        let seq = self.next_frame_seq();
        self.latest_tick = Some(tick);
        self.latest_tick_seq = seq;
    }

    /// Return `latest_status` overlaid with `latest_tick` whenever a tick
    /// arrived strictly after `latest_status`, matching [`Self::summary`].
    fn effective_status(&self) -> Option<StatusInfo> {
        let mut info = self.latest_status.clone()?;
        let Some(tick) = self
            .latest_tick
            .as_ref()
            .filter(|_| self.latest_tick_seq > self.latest_status_seq)
        else {
            return Some(info);
        };

        info.uptime_secs = info.uptime_secs.max(tick.uptime_ms / 1000);
        info.status.dirty_regions = tick.dirty_regions;
        info.status.ops = tick.ops.clone();
        info.array_totals = tick.array_totals;

        // Index-based per-disk and per-vdev overlays are valid only while
        // `config_seqno` matches the cached snapshot's member/vdev layout.
        if tick.config_seqno == info.status.config_seqno {
            for sample in &tick.disks {
                let idx = usize::from(sample.member_idx);
                if let Some(member) = info.status.members.get_mut(idx) {
                    member.metrics.inflight = sample.inflight;
                    member.metrics.read_errors = member.metrics.read_errors.max(sample.read_errors);
                    member.metrics.write_errors =
                        member.metrics.write_errors.max(sample.write_errors);
                    member.metrics.intent_errors =
                        member.metrics.intent_errors.max(sample.intent_errors);
                }
                if let Some(os) = info.disk_os.get_mut(idx) {
                    os.rates = sample.rates;
                    os.intent_writes_per_sec = sample.intent_writes_per_sec;
                    os.intent_p99_us = sample.intent_p99_us;
                }
            }
            for sample in &tick.vdevs {
                let idx = usize::from(sample.vdev_idx);
                if let Some(vdev) = info.vdevs.get_mut(idx) {
                    vdev.guest_rates = sample.guest_rates;
                }
            }
        }

        Some(info)
    }

    fn pool_name(&self) -> Option<String> {
        if let Some(ref st) = self.latest_status {
            return Some(st.status.array_name.clone());
        }
        self.meta.as_ref().map(|m| m.pool_name.clone())
    }

    fn summary(&self) -> LivePoolSummary {
        if let Some(ref info) = self.latest_status {
            let healthy_members = info
                .status
                .members
                .iter()
                .filter(|m| m.health == DiskHealth::Healthy)
                .count();
            // Only overlay `latest_tick` fields when the tick arrived strictly
            // after `latest_status`; when it did, treat `tick.ops` as
            // authoritative even when empty (`[]`) so finished jobs clear
            // immediately instead of falling back to stale `info.status.ops`.
            let newer_tick = self
                .latest_tick
                .as_ref()
                .filter(|_| self.latest_tick_seq > self.latest_status_seq);
            LivePoolSummary {
                online: true,
                connected: self.connected,
                pool_guid: self.pool_guid.clone(),
                pool_name: info.status.array_name.clone(),
                pid: info.pid,
                boot_id: info.boot_id,
                uptime_secs: info.uptime_secs,
                state: Some(info.status.state),
                parity_scheme: Some(info.status.parity_scheme),
                metadata_mode: Some(info.status.metadata_mode),
                metadata: Some(info.status.metadata.clone()),
                config_seqno: Some(info.status.config_seqno),
                dirty_regions: Some(
                    newer_tick.map_or(info.status.dirty_regions, |t| t.dirty_regions),
                ),
                intent_degraded: info.status.intent_degraded,
                read_only: info.status.read_only,
                member_count: info.status.members.len(),
                healthy_members,
                warnings: info.status.warnings.clone(),
                ops: newer_tick.map_or_else(|| info.status.ops.clone(), |t| t.ops.clone()),
                array_totals: Some(newer_tick.map_or(info.array_totals, |t| t.array_totals)),
            }
        } else {
            let (pool_name, pid, boot_id) = match &self.meta {
                Some(m) => (m.pool_name.clone(), m.pid, m.boot_id),
                None => (self.pool_guid.clone(), 0, 0),
            };
            LivePoolSummary {
                online: true,
                connected: self.connected,
                pool_guid: self.pool_guid.clone(),
                pool_name,
                pid,
                boot_id,
                uptime_secs: 0,
                state: None,
                parity_scheme: None,
                metadata_mode: None,
                metadata: None,
                config_seqno: None,
                dirty_regions: None,
                intent_degraded: false,
                read_only: false,
                member_count: 0,
                healthy_members: 0,
                warnings: Vec::new(),
                ops: Vec::new(),
                array_totals: None,
            }
        }
    }

    fn push_event(&mut self, ev: ArrayEvent) {
        if self
            .events
            .iter()
            .any(|e| e.boot_id == ev.boot_id && e.seq == ev.seq)
        {
            return;
        }
        if ev.seq > self.latest_event_seq {
            self.latest_event_seq = ev.seq;
        }
        while self.events.len() >= EVENT_RING_CAP {
            self.events.pop_front();
        }
        self.events.push_back(ev);
    }
}

struct RegistryState {
    live: BTreeMap<String, LivePoolEntry>,
    stopped: BTreeMap<String, StoppedPoolInfo>,
    plan_routes: VecDeque<PlanRouteHint>,
}

/// Shared pool registry and streaming multiplexer backing `ferraid-web`.
pub struct PoolRegistry {
    run_dir: PathBuf,
    var_dir: PathBuf,
    broadcast_tx: broadcast::Sender<PoolStreamEnvelope>,
    inner: RwLock<RegistryState>,
}

impl PoolRegistry {
    /// Construct a new registry watching `run_dir` and `var_dir`.
    pub fn new(run_dir: PathBuf, var_dir: PathBuf) -> Arc<Self> {
        let (broadcast_tx, _) = broadcast::channel(STREAM_BROADCAST_CAP);
        Arc::new(Self {
            run_dir,
            var_dir,
            broadcast_tx,
            inner: RwLock::new(RegistryState {
                live: BTreeMap::new(),
                stopped: BTreeMap::new(),
                plan_routes: VecDeque::new(),
            }),
        })
    }

    /// Configured `<run_dir>` path.
    pub fn run_dir(&self) -> &Path {
        &self.run_dir
    }

    /// Configured `<var_dir>` path.
    pub fn var_dir(&self) -> &Path {
        &self.var_dir
    }

    /// `<run_dir>/admin.sock` path for optional Ring-3 operations.
    pub fn admin_sock_path(&self) -> PathBuf {
        self.run_dir.join(ADMIN_SOCK_FILENAME)
    }

    /// Subscribe to multiplexed [`PoolStreamEnvelope`] updates across all live pools.
    pub fn subscribe_frames(&self) -> broadcast::Receiver<PoolStreamEnvelope> {
        self.broadcast_tx.subscribe()
    }

    /// Record a `plan_token` routing & confirmation hint returned by `POST /api/v1/plan`.
    pub fn record_plan_route(&self, hint: PlanRouteHint) {
        let mut st = self.inner.write().expect("registry lock");
        st.plan_routes.retain(|h| h.plan_token != hint.plan_token);
        while st.plan_routes.len() >= PLAN_ROUTE_CACHE_CAP {
            st.plan_routes.pop_front();
        }
        st.plan_routes.push_back(hint);
    }

    /// Look up a cached `plan_token` routing hint.
    pub fn lookup_plan_route(&self, plan_token: &str) -> Option<PlanRouteHint> {
        let st = self.inner.read().expect("registry lock");
        st.plan_routes
            .iter()
            .find(|h| h.plan_token == plan_token)
            .cloned()
    }

    /// Remove a consumed `plan_token` hint.
    pub fn remove_plan_route(&self, plan_token: &str) {
        let mut st = self.inner.write().expect("registry lock");
        st.plan_routes.retain(|h| h.plan_token != plan_token);
    }

    /// Return combined live summaries and non-live stopped pools.
    pub fn list_pools(&self) -> (Vec<LivePoolSummary>, Vec<StoppedPoolInfo>) {
        let st = self.inner.read().expect("registry lock");
        let live: Vec<LivePoolSummary> = st.live.values().map(LivePoolEntry::summary).collect();
        let stopped: Vec<StoppedPoolInfo> = st
            .stopped
            .iter()
            .filter(|(guid, _)| !st.live.contains_key(*guid))
            .map(|(_, info)| info.clone())
            .collect();
        (live, stopped)
    }

    /// Return all cached live [`StatusInfo`] snapshots overlaid with any newer
    /// [`MetricsTick`] (for Prometheus `/metrics`).
    pub fn live_statuses(&self) -> Vec<StatusInfo> {
        let st = self.inner.read().expect("registry lock");
        st.live
            .values()
            .filter_map(LivePoolEntry::effective_status)
            .collect()
    }

    /// Return initial cached [`PoolStreamEnvelope`] snapshots matching `filter`
    /// so newly connected SSE/WebSocket clients see current state immediately.
    pub fn initial_snapshots(&self, filter: Option<&str>) -> Vec<PoolStreamEnvelope> {
        let st = self.inner.read().expect("registry lock");
        st.live
            .values()
            .filter_map(|e| {
                let name = e.pool_name();
                if !pool_filter_matches(filter, &e.pool_guid, name.as_deref()) {
                    return None;
                }
                let status = e.effective_status()?;
                Some(PoolStreamEnvelope {
                    pool_guid: e.pool_guid.clone(),
                    pool_name: name,
                    frame: StreamFrame::Snapshot(Box::new(status)),
                })
            })
            .collect()
    }

    /// Cache an on-demand `StatusInfo` snapshot retrieved via single-reply RPC.
    pub fn cache_status(&self, pool_guid: &str, info: StatusInfo) {
        let mut st = self.inner.write().expect("registry lock");
        if let Some(entry) = st.live.get_mut(pool_guid) {
            for ev in &info.recent_events {
                entry.push_event(ev.clone());
            }
            entry.record_status(info);
        }
    }

    /// Resolve a target identifier (exact canonical GUID, unique >=4-char hex
    /// GUID prefix, or exact pool name) against live pools first, then stopped
    /// pools.
    pub fn resolve_pool(&self, target: &str) -> Option<ResolvedPool> {
        let st = self.inner.read().expect("registry lock");
        let target_trimmed = target.trim();
        if target_trimmed.is_empty() {
            return None;
        }
        let target_lower = target_trimmed.to_ascii_lowercase();

        // 1. Live pools: exact GUID, exact name, or unique >=4-char hex prefix.
        if let Some(entry) = st.live.get(&target_lower) {
            return Some(entry_to_resolved(entry));
        }
        if let Some(entry) = st
            .live
            .values()
            .find(|e| e.pool_name().as_deref() == Some(target_trimmed))
        {
            return Some(entry_to_resolved(entry));
        }
        if is_hex_prefix(&target_lower) {
            let mut matches = st
                .live
                .iter()
                .filter(|(g, _)| g.starts_with(&target_lower))
                .map(|(_, e)| e);
            if let Some(first) = matches.next()
                && matches.next().is_none()
            {
                return Some(entry_to_resolved(first));
            }
        }

        // 2. Stopped pools: exact GUID, exact name, or unique >=4-char hex prefix.
        if let Some(info) = st.stopped.get(&target_lower) {
            return Some(ResolvedPool::Stopped(info.clone()));
        }
        if let Some(info) = st.stopped.values().find(|s| s.pool_name == target_trimmed) {
            return Some(ResolvedPool::Stopped(info.clone()));
        }
        if is_hex_prefix(&target_lower) {
            let mut matches = st
                .stopped
                .iter()
                .filter(|(g, _)| g.starts_with(&target_lower))
                .map(|(_, info)| info);
            if let Some(first) = matches.next()
                && matches.next().is_none()
            {
                return Some(ResolvedPool::Stopped(first.clone()));
            }
        }

        None
    }

    /// Resolve a live pool's control socket path (`pool.sock`) by GUID, prefix, or name.
    pub fn resolve_live_sock(&self, target: &str) -> Option<(String, PathBuf)> {
        match self.resolve_pool(target) {
            Some(ResolvedPool::Live {
                pool_guid,
                sock_path,
                ..
            }) => Some((pool_guid, sock_path)),
            _ => None,
        }
    }

    /// Scan `<run_dir>/pools/` and `<var_dir>/pools/`, spawning or reconnecting
    /// per-pool `Subscribe` subscriber tasks as pools appear, restart, or disappear.
    pub fn reconcile(self: &Arc<Self>) {
        let discovered_stopped = scan_stopped_pools(&self.var_dir);
        let discovered_live = scan_live_pool_dirs(&self.run_dir);

        let mut st = self.inner.write().expect("registry lock");
        st.stopped = discovered_stopped;

        let seen_guids: HashSet<String> = discovered_live.keys().cloned().collect();

        // Remove pools whose runtime directory / socket / meta disappeared.
        let stale_guids: Vec<String> = st
            .live
            .keys()
            .filter(|g| !seen_guids.contains(*g))
            .cloned()
            .collect();
        for guid in stale_guids {
            if let Some(mut entry) = st.live.remove(&guid) {
                log::info!("live pool {guid} disappeared; stopping subscriber");
                let _ = entry.shutdown_tx.send(true);
                if let Some(handle) = entry.task_handle.take() {
                    handle.abort();
                }
            }
        }

        // Add new pools or wake existing subscribers on `boot_id` / `pool.sock` inode change.
        for (guid, disc) in discovered_live {
            if let Some(existing) = st.live.get_mut(&guid) {
                let prev_boot = existing.meta.as_ref().map(|m| m.boot_id);
                let new_boot = disc.meta.as_ref().map(|m| m.boot_id);
                let boot_changed =
                    prev_boot.is_some() && new_boot.is_some() && prev_boot != new_boot;
                let sock_replaced = disc.sock_ino.is_some() && disc.sock_ino != existing.sock_ino;

                existing.meta = disc.meta;
                existing.sock_ino = disc.sock_ino;
                existing.sock_path = disc.sock_path;

                if boot_changed || sock_replaced {
                    log::info!(
                        "pool {guid} worker restart detected (boot {prev_boot:?} -> {new_boot:?}); triggering UDS reconnect"
                    );
                    existing.reconnect_notify.notify_one();
                }
            } else {
                let reconnect_notify = Arc::new(Notify::new());
                let (shutdown_tx, shutdown_rx) = watch::channel(false);
                let task_handle = tokio::spawn(run_pool_subscriber(
                    Arc::clone(self),
                    guid.clone(),
                    Arc::clone(&reconnect_notify),
                    shutdown_rx,
                ));
                log::info!(
                    "discovered live pool {guid} at {}",
                    disc.sock_path.display()
                );
                st.live.insert(
                    guid.clone(),
                    LivePoolEntry {
                        pool_guid: guid,
                        sock_path: disc.sock_path,
                        meta: disc.meta,
                        sock_ino: disc.sock_ino,
                        connected: false,
                        latest_status: None,
                        latest_status_seq: 0,
                        latest_tick: None,
                        latest_tick_seq: 0,
                        frame_seq: 0,
                        events: VecDeque::new(),
                        latest_event_seq: 0,
                        reconnect_notify,
                        shutdown_tx,
                        task_handle: Some(task_handle),
                    },
                );
            }
        }
    }

    /// Gracefully stop all active pool subscriber tasks.
    pub fn shutdown_all(&self) {
        let mut st = self.inner.write().expect("registry lock");
        for (_, mut entry) in std::mem::take(&mut st.live) {
            let _ = entry.shutdown_tx.send(true);
            if let Some(handle) = entry.task_handle.take() {
                handle.abort();
            }
        }
    }

    /// Spawn the background Linux `inotify` + periodic reconcile task.
    pub fn spawn_watcher(
        self: &Arc<Self>,
        reconcile_interval: Duration,
        shutdown_rx: watch::Receiver<bool>,
    ) -> JoinHandle<()> {
        let registry = Arc::clone(self);
        // Arm `inotify` watches BEFORE the initial reconcile so nothing created
        // after `spawn_watcher` returns can slip between scan and watch setup.
        let inotify = match InotifyWatcher::new() {
            Ok(mut w) => {
                w.sync_watches(registry.run_dir(), registry.var_dir());
                Some(w)
            }
            Err(e) => {
                log::warn!("inotify unavailable ({e}); using periodic reconcile fallback only");
                None
            }
        };
        registry.reconcile();
        tokio::spawn(async move {
            run_watcher_loop(registry, inotify, reconcile_interval, shutdown_rx).await;
        })
    }
}

fn entry_to_resolved(entry: &LivePoolEntry) -> ResolvedPool {
    ResolvedPool::Live {
        pool_guid: entry.pool_guid.clone(),
        sock_path: entry.sock_path.clone(),
        status: entry.effective_status().map(Box::new),
        events: entry.events.iter().cloned().collect(),
        latest_event_seq: entry.latest_event_seq,
    }
}

fn is_hex_prefix(s: &str) -> bool {
    s.len() >= 4 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Returns `true` if a stream `?pool=` filter matches `(pool_guid, pool_name)`.
pub fn pool_filter_matches(filter: Option<&str>, pool_guid: &str, pool_name: Option<&str>) -> bool {
    let Some(raw) = filter.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    if pool_guid.eq_ignore_ascii_case(raw) {
        return true;
    }
    if pool_name.is_some_and(|name| name == raw) {
        return true;
    }
    let lower = raw.to_ascii_lowercase();
    is_hex_prefix(&lower) && pool_guid.to_ascii_lowercase().starts_with(&lower)
}

// ---- Filesystem Scanners ---------------------------------------------------

struct DiscoveredLivePool {
    sock_path: PathBuf,
    meta: Option<RuntimeMeta>,
    sock_ino: Option<u64>,
}

fn scan_live_pool_dirs(run_dir: &Path) -> BTreeMap<String, DiscoveredLivePool> {
    let mut out = BTreeMap::new();
    let pools_dir = run_dir.join(POOLS_SUBDIR);
    let Ok(rd) = fs::read_dir(&pools_dir) else {
        return out;
    };

    for entry in rd.flatten() {
        let dir_path = entry.path();
        if !dir_path.is_dir() {
            continue;
        }
        let dir_name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if dir_name.is_empty() || dir_name.starts_with('.') {
            continue;
        }

        let sock_path = dir_path.join(POOL_SOCK_FILENAME);
        let meta_path = dir_path.join(META_JSON_FILENAME);

        let sock_ino = fs::symlink_metadata(&sock_path)
            .ok()
            .filter(|m| m.file_type().is_socket())
            .map(|m| m.ino());

        let meta = fs::read(&meta_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<RuntimeMeta>(&bytes).ok());

        if sock_ino.is_none() && meta.is_none() {
            continue;
        }

        let guid = meta
            .as_ref()
            .map(|m| m.pool_guid.trim().to_ascii_lowercase())
            .filter(|g| !g.is_empty())
            .unwrap_or(dir_name);

        out.insert(
            guid,
            DiscoveredLivePool {
                sock_path,
                meta,
                sock_ino,
            },
        );
    }

    out
}

/// Scan `<var_dir>/pools/*/config.json`, verifying each [`ConfigEnvelope`] via
/// [`ConfigEnvelope::verify`] and [`canonical_meta_hash`].
pub fn scan_stopped_pools(var_dir: &Path) -> BTreeMap<String, StoppedPoolInfo> {
    let mut out = BTreeMap::new();
    let pools_dir = var_dir.join(POOLS_SUBDIR);
    let Ok(rd) = fs::read_dir(&pools_dir) else {
        return out;
    };

    for entry in rd.flatten() {
        let dir_path = entry.path();
        if !dir_path.is_dir() {
            continue;
        }
        let cfg_path = dir_path.join(CONFIG_JSON_FILENAME);
        let bytes = match fs::read(&cfg_path) {
            Ok(b) => b,
            Err(_) => continue,
        };
        let env: ConfigEnvelope = match serde_json::from_slice(&bytes) {
            Ok(e) => e,
            Err(e) => {
                log::warn!("skipping malformed config {}: {e}", cfg_path.display());
                continue;
            }
        };
        let hash_ok = canonical_meta_hash(&env.meta)
            .map(|h| h == env.blob_hash)
            .unwrap_or(false);
        if !hash_ok || !env.verify() {
            log::warn!(
                "skipping config {} that failed ConfigEnvelope / canonical_meta_hash verification",
                cfg_path.display()
            );
            continue;
        }

        let guid = env.meta.array_guid.to_hex();
        let members = env
            .meta
            .members
            .iter()
            .map(|m| StoppedMemberInfo {
                name: m.name.clone(),
                guid: m.guid.to_hex(),
                role: m.role,
                state: m.state,
                usable_bytes: m.effective_usable(),
                slot: m.slot,
                io_offset: m.io_offset,
            })
            .collect();

        out.insert(
            guid.clone(),
            StoppedPoolInfo {
                online: false,
                pool_guid: guid,
                pool_name: env.meta.array_name,
                config_seqno: env.seqno,
                metadata_mode: env.meta.metadata_mode,
                parity_scheme: env.meta.parity_scheme,
                granule_size: env.meta.granule_size,
                region_size: env.meta.region_size,
                members,
                config_path: cfg_path.display().to_string(),
            },
        );
    }

    out
}

// ---- Per-Pool Persistent Protocol v2 Subscriber ----------------------------

async fn run_pool_subscriber(
    registry: Arc<PoolRegistry>,
    pool_guid: String,
    reconnect_notify: Arc<Notify>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut backoff = Duration::from_millis(50);
    let max_backoff = Duration::from_millis(1000);
    let mut since_event_seq: Option<u64> = None;
    let mut last_boot_id: Option<u64> = None;

    loop {
        if *shutdown_rx.borrow() {
            break;
        }

        let (sock_path, observed_boot_id) = {
            let st = registry.inner.read().expect("registry lock");
            let Some(entry) = st.live.get(&pool_guid) else {
                break;
            };
            (
                entry.sock_path.clone(),
                entry.meta.as_ref().map(|m| m.boot_id),
            )
        };

        if observed_boot_id.is_some() && observed_boot_id != last_boot_id {
            since_event_seq = None;
        }

        let connect_fut =
            UdsSubscribeStream::connect(&sock_path, since_event_seq, Some(500), Some(5000));

        let stream_res = tokio::select! {
            biased;
            _ = shutdown_rx.changed() => break,
            res = connect_fut => res,
        };

        let mut stream = match stream_res {
            Ok(s) => s,
            Err(err) => {
                set_pool_connected(&registry, &pool_guid, false);
                match err {
                    ClientError::Connect { .. } => {
                        log::debug!("pool {pool_guid} subscribe connect retry: {err}");
                    }
                    other => {
                        log::warn!("pool {pool_guid} subscribe connect error: {other}");
                    }
                }
                tokio::select! {
                    biased;
                    _ = shutdown_rx.changed() => break,
                    _ = reconnect_notify.notified() => {
                        backoff = Duration::from_millis(50);
                    }
                    _ = tokio::time::sleep(backoff) => {
                        backoff = (backoff * 2).min(max_backoff);
                    }
                }
                continue;
            }
        };

        set_pool_connected(&registry, &pool_guid, true);
        backoff = Duration::from_millis(50);
        if observed_boot_id.is_some() {
            last_boot_id = observed_boot_id;
        }

        loop {
            let frame_res = tokio::select! {
                biased;
                _ = shutdown_rx.changed() => return,
                _ = reconnect_notify.notified() => {
                    log::info!("pool {pool_guid} reconnecting due to runtime update");
                    break;
                }
                res = stream.next_frame() => res,
            };

            match frame_res {
                Ok(Some(frame)) => {
                    let is_done = matches!(frame, StreamFrame::Done { .. });
                    let pool_name = apply_frame(
                        &registry,
                        &pool_guid,
                        &frame,
                        &mut last_boot_id,
                        &mut since_event_seq,
                    );
                    let envelope = PoolStreamEnvelope {
                        pool_guid: pool_guid.clone(),
                        pool_name,
                        frame,
                    };
                    let _ = registry.broadcast_tx.send(envelope);
                    if is_done {
                        set_pool_connected(&registry, &pool_guid, false);
                        break;
                    }
                }
                Ok(None) => {
                    log::info!(
                        "pool {pool_guid} UDS subscribe EOF (worker restarting or stopped); will reconnect"
                    );
                    set_pool_connected(&registry, &pool_guid, false);
                    break;
                }
                Err(err) => {
                    log::warn!("pool {pool_guid} subscribe stream error: {err}");
                    set_pool_connected(&registry, &pool_guid, false);
                    break;
                }
            }
        }

        tokio::select! {
            biased;
            _ = shutdown_rx.changed() => break,
            _ = reconnect_notify.notified() => {
                backoff = Duration::from_millis(50);
            }
            _ = tokio::time::sleep(backoff) => {
                backoff = (backoff * 2).min(max_backoff);
            }
        }
    }
}

fn set_pool_connected(registry: &PoolRegistry, pool_guid: &str, connected: bool) {
    let mut st = registry.inner.write().expect("registry lock");
    if let Some(entry) = st.live.get_mut(pool_guid) {
        entry.connected = connected;
    }
}

fn apply_frame(
    registry: &PoolRegistry,
    pool_guid: &str,
    frame: &StreamFrame,
    last_boot_id: &mut Option<u64>,
    since_event_seq: &mut Option<u64>,
) -> Option<String> {
    let mut st = registry.inner.write().expect("registry lock");
    let entry = st.live.get_mut(pool_guid)?;
    match frame {
        StreamFrame::Snapshot(info) => {
            if info.boot_id != 0 {
                if *last_boot_id != Some(info.boot_id) {
                    *since_event_seq = None;
                }
                *last_boot_id = Some(info.boot_id);
            }
            for ev in &info.recent_events {
                entry.push_event(ev.clone());
                *since_event_seq = Some(since_event_seq.map_or(ev.seq, |cur| cur.max(ev.seq)));
            }
            entry.record_status((**info).clone());
        }
        StreamFrame::MetricsTick(tick) => {
            entry.record_tick(tick.clone());
        }
        StreamFrame::Event(ev) => {
            if ev.boot_id != 0 {
                *last_boot_id = Some(ev.boot_id);
            }
            *since_event_seq = Some(since_event_seq.map_or(ev.seq, |cur| cur.max(ev.seq)));
            entry.push_event(ev.clone());
        }
        StreamFrame::StopPhase { .. } | StreamFrame::Lagged { .. } | StreamFrame::Done { .. } => {}
    }
    entry.pool_name()
}

// ---- Linux `inotify` + `AsyncFd` Watcher -----------------------------------

const INOTIFY_WATCH_MASK: u32 = libc::IN_CREATE
    | libc::IN_DELETE
    | libc::IN_MOVED_TO
    | libc::IN_MOVED_FROM
    | libc::IN_CLOSE_WRITE
    | libc::IN_ATTRIB
    | libc::IN_DELETE_SELF
    | libc::IN_MOVE_SELF;

struct InotifyWatcher {
    fd: AsyncFd<OwnedFd>,
    watches: HashMap<PathBuf, i32>,
}

impl InotifyWatcher {
    fn new() -> io::Result<Self> {
        // Safety: `inotify_init1` is a standard Linux syscall returning a new fd or -1.
        let raw = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
        if raw < 0 {
            return Err(io::Error::last_os_error());
        }
        // Safety: `raw` is a valid, freshly owned file descriptor.
        let owned = unsafe { OwnedFd::from_raw_fd(raw) };
        // Safety: `owned` is a valid, exclusively owned non-blocking inotify fd
        // that remains open for the entire lifetime of `AsyncFd<OwnedFd>`.
        let fd = unsafe { AsyncFd::register(owned)? };
        Ok(Self {
            fd,
            watches: HashMap::new(),
        })
    }

    fn sync_watches(&mut self, run_dir: &Path, var_dir: &Path) {
        let mut desired: HashSet<PathBuf> = HashSet::new();
        collect_watch_dirs(run_dir, &mut desired);
        collect_watch_dirs(var_dir, &mut desired);

        // Remove watches for directories that no longer exist.
        let stale: Vec<(PathBuf, i32)> = self
            .watches
            .iter()
            .filter(|(p, _)| !desired.contains(*p))
            .map(|(p, &wd)| (p.clone(), wd))
            .collect();
        for (path, wd) in stale {
            // Safety: valid inotify fd and watch descriptor.
            unsafe {
                libc::inotify_rm_watch(self.fd.get_ref().as_raw_fd(), wd);
            }
            self.watches.remove(&path);
        }

        // Add watches for any newly created directories.
        for path in desired {
            if self.watches.contains_key(&path) {
                continue;
            }
            let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
                continue;
            };
            // Safety: `cpath` is NUL-terminated and fd is a valid inotify fd.
            let wd = unsafe {
                libc::inotify_add_watch(
                    self.fd.get_ref().as_raw_fd(),
                    cpath.as_ptr(),
                    INOTIFY_WATCH_MASK,
                )
            };
            if wd >= 0 {
                self.watches.insert(path, wd);
            }
        }
    }

    /// Wait asynchronously until `inotify` reports filesystem activity and
    /// drain all pending kernel `inotify_event` records.
    async fn wait_for_change(&self) -> io::Result<()> {
        let mut buf = [0u8; 4096];
        loop {
            let mut guard = self.fd.readable().await?;
            let mut got_any = false;
            loop {
                // Safety: `buf` is a valid writable byte slice; fd is non-blocking.
                let n = unsafe {
                    libc::read(
                        self.fd.get_ref().as_raw_fd(),
                        buf.as_mut_ptr().cast::<libc::c_void>(),
                        buf.len(),
                    )
                };
                if n > 0 {
                    got_any = true;
                    continue;
                }
                if n == 0 {
                    break;
                }
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::WouldBlock {
                    guard.clear_ready();
                    break;
                }
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if got_any {
                return Ok(());
            }
        }
    }
}

fn collect_watch_dirs(base: &Path, out: &mut HashSet<PathBuf>) {
    if !base.is_dir() {
        return;
    }
    out.insert(base.to_path_buf());
    let pools = base.join(POOLS_SUBDIR);
    if !pools.is_dir() {
        return;
    }
    out.insert(pools.clone());
    if let Ok(rd) = fs::read_dir(&pools) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                out.insert(p);
            }
        }
    }
}

async fn run_watcher_loop(
    registry: Arc<PoolRegistry>,
    mut inotify: Option<InotifyWatcher>,
    reconcile_interval: Duration,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut ticker = tokio::time::interval(reconcile_interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Consume the immediate first tick since `spawn_watcher` already reconciled.
    ticker.tick().await;

    loop {
        if *shutdown_rx.borrow() {
            break;
        }

        if let Some(ref mut watcher) = inotify {
            tokio::select! {
                biased;
                _ = shutdown_rx.changed() => break,
                res = watcher.wait_for_change() => {
                    if let Err(e) = res {
                        log::warn!("inotify read error: {e}");
                    }
                    // Register watches on any newly created pool subdirs FIRST,
                    // then reconcile so files created right after mkdir are never missed.
                    watcher.sync_watches(registry.run_dir(), registry.var_dir());
                    registry.reconcile();
                }
                _ = ticker.tick() => {
                    watcher.sync_watches(registry.run_dir(), registry.var_dir());
                    registry.reconcile();
                }
            }
        } else {
            tokio::select! {
                biased;
                _ = shutdown_rx.changed() => break,
                _ = ticker.tick() => {
                    registry.reconcile();
                }
            }
        }
    }

    registry.shutdown_all();
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferraid_common::config_store::CommitPhase;
    use ferraid_common::meta::{
        ARRAY_META_FORMAT_V2, ArrayMeta, DataDiskIdentity, Guid, Hash128, MemberMeta,
    };
    use ferraid_common::meta_region::{MetaGeometry, MetaParams};

    fn sample_v2_meta(name: &str, guid: Guid) -> ArrayMeta {
        let parity_geom =
            MetaGeometry::dedicated_partition(16 << 20, 32 << 20, 16 << 20, MetaParams::default())
                .unwrap();
        ArrayMeta {
            format_version: ARRAY_META_FORMAT_V2,
            metadata_mode: MetadataMode::ParityMeta,
            parity_scheme: ParityScheme::Native,
            array_guid: guid,
            array_name: name.into(),
            granule_size: 4096,
            region_size: 16 << 20,
            members: vec![
                MemberMeta {
                    guid: Guid([0x11; 32]),
                    name: "d0".into(),
                    role: MemberRole::Data,
                    state: MemberState::Ok,
                    usable_bytes: 32 << 20,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: None,
                    identity: Some(DataDiskIdentity {
                        dev_len_bytes: 32 << 20,
                        part_uuid: None,
                        gpt_disk_guid: None,
                        hw_ids: Vec::new(),
                        fs_sig: None,
                        file_hint: Some("/tmp/d0.img".into()),
                    }),
                },
                MemberMeta {
                    guid: Guid([0x22; 32]),
                    name: "p0".into(),
                    role: MemberRole::Parity,
                    state: MemberState::Ok,
                    usable_bytes: 32 << 20,
                    io_offset: 0,
                    slot: None,
                    parity_epoch: 0,
                    tail_geom: Some(parity_geom),
                    identity: None,
                },
            ],
            replacements: Vec::new(),
            lineage: Vec::new(),
        }
    }

    #[test]
    fn scan_stopped_pools_verifies_envelope_and_rejects_tampering() {
        let dir = tempfile::tempdir().unwrap();
        let guid_ok = Guid([0xaa; 32]);
        let guid_bad = Guid([0xbb; 32]);

        let ok_dir = dir.path().join("pools").join(guid_ok.to_hex());
        fs::create_dir_all(&ok_dir).unwrap();
        let env_ok = ConfigEnvelope::new(
            3,
            1,
            CommitPhase::Committed,
            Hash128::ZERO,
            sample_v2_meta("backup", guid_ok),
        )
        .unwrap();
        fs::write(
            ok_dir.join("config.json"),
            serde_json::to_vec_pretty(&env_ok).unwrap(),
        )
        .unwrap();

        let bad_dir = dir.path().join("pools").join(guid_bad.to_hex());
        fs::create_dir_all(&bad_dir).unwrap();
        let mut env_bad = ConfigEnvelope::new(
            1,
            1,
            CommitPhase::Committed,
            Hash128::ZERO,
            sample_v2_meta("tampered", guid_bad),
        )
        .unwrap();
        // Tamper pool name without recomputing `blob_hash`.
        env_bad.meta.array_name = "evil".into();
        fs::write(
            bad_dir.join("config.json"),
            serde_json::to_vec_pretty(&env_bad).unwrap(),
        )
        .unwrap();

        let found = scan_stopped_pools(dir.path());
        assert_eq!(found.len(), 1);
        let info = found.get(&guid_ok.to_hex()).unwrap();
        assert_eq!(info.pool_name, "backup");
        assert_eq!(info.config_seqno, 3);
        assert_eq!(info.members.len(), 2);
        assert!(!found.contains_key(&guid_bad.to_hex()));
    }

    #[test]
    fn pool_stream_envelope_roundtrips_all_variants() {
        let frames = vec![
            StreamFrame::Lagged { skipped_events: 4 },
            StreamFrame::Done {
                exit_code: 0,
                message: Some("ok".into()),
            },
            StreamFrame::MetricsTick(MetricsTick {
                uptime_ms: 1000,
                config_seqno: 2,
                dirty_regions: 1,
                array_totals: ArrayLiveTotals::default(),
                disks: Vec::new(),
                vdevs: Vec::new(),
                ops: Vec::new(),
            }),
        ];
        for frame in frames {
            let env = PoolStreamEnvelope {
                pool_guid: Guid([0xcc; 32]).to_hex(),
                pool_name: Some("tank".into()),
                frame,
            };
            let json = serde_json::to_string(&env).unwrap();
            let back: PoolStreamEnvelope = serde_json::from_str(&json).unwrap();
            assert_eq!(back.pool_guid, env.pool_guid);
            assert_eq!(back.pool_name, env.pool_name);
        }
    }

    fn sample_scrub_op(cursor: u64, total: u64) -> OpProgress {
        use ferraid_common::array::ScrubReport;
        use ferraid_common::array::status::{OpKind, OpUnit, Progress};
        use ferraid_common::rpc::{LiveJobSnapshot, WindowedRate};

        OpProgress {
            snapshot: LiveJobSnapshot::Scrub(ScrubReport {
                progress: Progress {
                    kind: OpKind::Scrub,
                    unit: OpUnit::Granules,
                    cursor,
                    total,
                    done: false,
                },
                clean: cursor,
                repaired_parity: 0,
                repairs: Default::default(),
                aborted: false,
            }),
            elapsed_ms: 1000,
            rate: WindowedRate {
                bytes_per_sec: 4_194_304,
                eta_ms: Some(1000),
            },
            paused: false,
            cancellable: true,
        }
    }

    fn sample_status_info(
        guid: Guid,
        dirty_regions: u64,
        ops: Vec<OpProgress>,
        array_totals: ArrayLiveTotals,
    ) -> StatusInfo {
        use ferraid_common::array::ArrayStats;
        use ferraid_common::rpc::ArrayStatus;

        StatusInfo {
            version: "0.1.0".into(),
            pid: 4242,
            boot_id: 7,
            uptime_secs: 10,
            status: ArrayStatus {
                array_name: "tank".into(),
                array_guid: guid,
                config_seqno: 1,
                state: ArrayState::Healthy,
                stats: ArrayStats::default(),
                dirty_regions,
                members: Vec::new(),
                ops,
                last_rebuild: None,
                last_scrub: None,
                last_verify: None,
                last_recovery: None,
                last_idle_clear: None,
                granule_size: 4096,
                region_size: 65_536,
                parity_cover: 64 << 20,
                metadata_mode: MetadataMode::ParityMeta,
                metadata: MetadataStatus::ParityMeta {
                    placement: "tail_16m".into(),
                    copies: 2,
                },
                parity_scheme: ParityScheme::Native,
                read_only: false,
                intent_degraded: false,
                intent_degraded_members: Vec::new(),
                warnings: Vec::new(),
                config_redundancy_warning: None,
            },
            array_totals,
            disk_os: Vec::new(),
            vdevs: Vec::new(),
            recent_events: Vec::new(),
        }
    }

    #[test]
    fn summary_clears_ops_immediately_when_newer_metrics_tick_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        let registry = PoolRegistry::new(dir.path().join("run"), dir.path().join("var"));
        let guid = Guid([0xdd; 32]);
        let guid_hex = guid.to_hex();

        {
            let (shutdown_tx, _shutdown_rx) = watch::channel(false);
            let mut st = registry.inner.write().unwrap();
            st.live.insert(
                guid_hex.clone(),
                LivePoolEntry {
                    pool_guid: guid_hex.clone(),
                    sock_path: dir.path().join("pool.sock"),
                    meta: None,
                    sock_ino: None,
                    connected: true,
                    latest_status: None,
                    latest_status_seq: 0,
                    latest_tick: None,
                    latest_tick_seq: 0,
                    frame_seq: 0,
                    events: VecDeque::new(),
                    latest_event_seq: 0,
                    reconnect_notify: Arc::new(Notify::new()),
                    shutdown_tx,
                    task_handle: None,
                },
            );
        }

        let mut last_boot_id = None;
        let mut since_event_seq = None;

        // 1. Initial Snapshot carries an active scrub job.
        let snap_totals = ArrayLiveTotals {
            guest_read_iops: 10,
            ..Default::default()
        };
        let snap1 = sample_status_info(guid, 4, vec![sample_scrub_op(50, 100)], snap_totals);
        apply_frame(
            &registry,
            &guid_hex,
            &StreamFrame::Snapshot(Box::new(snap1)),
            &mut last_boot_id,
            &mut since_event_seq,
        );
        let (live, _) = registry.list_pools();
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].ops.len(), 1);
        assert_eq!(live[0].dirty_regions, Some(4));
        assert_eq!(live[0].array_totals, Some(snap_totals));

        // 2. Newer MetricsTick updates active job progress.
        let tick1_totals = ArrayLiveTotals {
            guest_read_iops: 25,
            ..Default::default()
        };
        let tick1 = MetricsTick {
            uptime_ms: 11_000,
            config_seqno: 1,
            dirty_regions: 2,
            array_totals: tick1_totals,
            disks: Vec::new(),
            vdevs: Vec::new(),
            ops: vec![sample_scrub_op(80, 100)],
        };
        apply_frame(
            &registry,
            &guid_hex,
            &StreamFrame::MetricsTick(tick1),
            &mut last_boot_id,
            &mut since_event_seq,
        );
        let (live, _) = registry.list_pools();
        assert_eq!(live[0].ops, vec![sample_scrub_op(80, 100)]);
        assert_eq!(live[0].dirty_regions, Some(2));
        assert_eq!(live[0].array_totals, Some(tick1_totals));

        // 3. Job finishes: newer MetricsTick arrives with `ops: []` BEFORE the
        //    next periodic Snapshot. `summary().ops` MUST clear immediately
        //    instead of falling back to the stale Snapshot's `info.status.ops`.
        let tick2_totals = ArrayLiveTotals {
            guest_read_iops: 30,
            ..Default::default()
        };
        let tick2 = MetricsTick {
            uptime_ms: 11_500,
            config_seqno: 1,
            dirty_regions: 0,
            array_totals: tick2_totals,
            disks: Vec::new(),
            vdevs: Vec::new(),
            ops: Vec::new(),
        };
        apply_frame(
            &registry,
            &guid_hex,
            &StreamFrame::MetricsTick(tick2),
            &mut last_boot_id,
            &mut since_event_seq,
        );
        let (live, _) = registry.list_pools();
        assert!(
            live[0].ops.is_empty(),
            "expected summary().ops to clear immediately on empty MetricsTick, got {:?}",
            live[0].ops
        );
        assert_eq!(live[0].dirty_regions, Some(0));
        assert_eq!(live[0].array_totals, Some(tick2_totals));

        // 4. A subsequent Snapshot with a new job supersedes the older empty
        //    MetricsTick (tick is now older than snapshot).
        let snap2_totals = ArrayLiveTotals {
            guest_read_iops: 40,
            ..Default::default()
        };
        let snap2 = sample_status_info(guid, 3, vec![sample_scrub_op(10, 100)], snap2_totals);
        apply_frame(
            &registry,
            &guid_hex,
            &StreamFrame::Snapshot(Box::new(snap2)),
            &mut last_boot_id,
            &mut since_event_seq,
        );
        let (live, _) = registry.list_pools();
        assert_eq!(live[0].ops, vec![sample_scrub_op(10, 100)]);
        assert_eq!(live[0].dirty_regions, Some(3));
        assert_eq!(live[0].array_totals, Some(snap2_totals));
    }

    #[test]
    fn live_statuses_overlays_newer_metrics_tick_and_respects_config_seqno() {
        use ferraid_common::disk::DiskMetrics;
        use ferraid_common::disk_ref::DiskRef;
        use ferraid_common::rpc::{
            DiskLiveRates, DiskOsSnapshot, DiskTickSample, MemberStatus, VdevStatus, VdevTickSample,
        };

        let dir = tempfile::tempdir().unwrap();
        let registry = PoolRegistry::new(dir.path().join("run"), dir.path().join("var"));
        let guid = Guid([0xee; 32]);
        let guid_hex = guid.to_hex();

        {
            let (shutdown_tx, _shutdown_rx) = watch::channel(false);
            let mut st = registry.inner.write().unwrap();
            st.live.insert(
                guid_hex.clone(),
                LivePoolEntry {
                    pool_guid: guid_hex.clone(),
                    sock_path: dir.path().join("pool.sock"),
                    meta: None,
                    sock_ino: None,
                    connected: true,
                    latest_status: None,
                    latest_status_seq: 0,
                    latest_tick: None,
                    latest_tick_seq: 0,
                    frame_seq: 0,
                    events: VecDeque::new(),
                    latest_event_seq: 0,
                    reconnect_notify: Arc::new(Notify::new()),
                    shutdown_tx,
                    task_handle: None,
                },
            );
        }

        let mut snap = sample_status_info(
            guid,
            5,
            vec![sample_scrub_op(20, 100)],
            ArrayLiveTotals::default(),
        );
        snap.status.config_seqno = 7;
        snap.status.members = vec![MemberStatus {
            name: "d0".into(),
            guid: Guid([0x01; 32]),
            role: MemberRole::Data,
            state: MemberState::Ok,
            dref: DiskRef::Data(0),
            dev_path: "/dev/sda".into(),
            health: DiskHealth::Healthy,
            size_bytes: 1 << 30,
            metrics: DiskMetrics {
                inflight: 1,
                read_errors: 2,
                write_errors: 1,
                intent_errors: 0,
                ..Default::default()
            },
            slot: None,
            io_offset: 0,
            failure_reason: None,
        }];
        snap.disk_os = vec![DiskOsSnapshot::default()];
        snap.vdevs = vec![VdevStatus {
            name: "d0".into(),
            dev_id: 0,
            bdev_path: "/dev/ublkb0".into(),
            symlink_path: None,
            size_bytes: 1 << 30,
            mounts: Vec::new(),
            guest_lat: Default::default(),
            guest_rates: DiskLiveRates::default(),
        }];

        let mut last_boot_id = None;
        let mut since_event_seq = None;
        apply_frame(
            &registry,
            &guid_hex,
            &StreamFrame::Snapshot(Box::new(snap)),
            &mut last_boot_id,
            &mut since_event_seq,
        );

        // Newer tick with matching config_seqno overlays all live fields onto `live_statuses()`.
        let live_rates = DiskLiveRates {
            read_iops: 321,
            write_iops: 123,
            read_bps: 4 << 20,
            write_bps: 2 << 20,
            ..Default::default()
        };
        let tick_totals = ArrayLiveTotals {
            guest_read_iops: 321,
            dev_write_iops: 200,
            ..Default::default()
        };
        apply_frame(
            &registry,
            &guid_hex,
            &StreamFrame::MetricsTick(MetricsTick {
                uptime_ms: 45_000,
                config_seqno: 7,
                dirty_regions: 9,
                array_totals: tick_totals,
                disks: vec![DiskTickSample {
                    member_idx: 0,
                    inflight: 6,
                    rates: live_rates,
                    intent_writes_per_sec: 14,
                    intent_p99_us: Some(850),
                    read_errors: 4,
                    write_errors: 3,
                    intent_errors: 1,
                }],
                vdevs: vec![VdevTickSample {
                    vdev_idx: 0,
                    guest_rates: live_rates,
                }],
                ops: vec![sample_scrub_op(75, 100)],
            }),
            &mut last_boot_id,
            &mut since_event_seq,
        );

        let statuses = registry.live_statuses();
        assert_eq!(statuses.len(), 1);
        let st = &statuses[0];
        assert_eq!(st.uptime_secs, 45);
        assert_eq!(st.status.dirty_regions, 9);
        assert_eq!(st.status.ops, vec![sample_scrub_op(75, 100)]);
        assert_eq!(st.array_totals, tick_totals);
        assert_eq!(st.status.members[0].metrics.inflight, 6);
        assert_eq!(st.status.members[0].metrics.read_errors, 4);
        assert_eq!(st.status.members[0].metrics.write_errors, 3);
        assert_eq!(st.status.members[0].metrics.intent_errors, 1);
        assert_eq!(st.disk_os[0].rates, live_rates);
        assert_eq!(st.disk_os[0].intent_writes_per_sec, 14);
        assert_eq!(st.disk_os[0].intent_p99_us, Some(850));
        assert_eq!(st.vdevs[0].guest_rates, live_rates);

        // Empty ops tick clears ops immediately, and mismatched config_seqno leaves
        // per-member/per-vdev snapshots untouched (does not misapply shifted indices).
        apply_frame(
            &registry,
            &guid_hex,
            &StreamFrame::MetricsTick(MetricsTick {
                uptime_ms: 46_000,
                config_seqno: 8,
                dirty_regions: 0,
                array_totals: ArrayLiveTotals::default(),
                disks: vec![DiskTickSample {
                    member_idx: 0,
                    inflight: 99,
                    rates: DiskLiveRates::default(),
                    intent_writes_per_sec: 999,
                    intent_p99_us: None,
                    read_errors: 99,
                    write_errors: 99,
                    intent_errors: 99,
                }],
                vdevs: Vec::new(),
                ops: Vec::new(),
            }),
            &mut last_boot_id,
            &mut since_event_seq,
        );

        let statuses2 = registry.live_statuses();
        assert_eq!(statuses2[0].status.dirty_regions, 0);
        assert!(statuses2[0].status.ops.is_empty());
        // Mismatched config_seqno kept the snapshot's baseline member/vdev metrics.
        assert_eq!(statuses2[0].status.members[0].metrics.read_errors, 2);
        assert_eq!(statuses2[0].status.members[0].metrics.inflight, 1);
    }
}
